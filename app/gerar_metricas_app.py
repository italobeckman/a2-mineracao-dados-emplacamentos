"""Gera `app/models/metricas.json` a partir dos resultados versionados em `pipeline/resultados/`.

O frontend (aba Métricas) e o backend (cálculo do erro típico nos cards do Panorama
e na aba Prever) consomem exclusivamente este JSON — nenhum número fica fixo no HTML.

Faixas de porte adotadas. A faixa de cada linha usa o volume conhecido no corte
(`unidades_media_6m`, média de t-7 a t-2), e não o valor real do mês: agrupar pelo
próprio alvo cria viés artificial (as linhas de real alto ficam, por construção,
"subestimadas" e as de real baixo "superestimadas"). É o mesmo critério que o backend
usa para escolher a faixa do erro típico. Contagens no teste out/2025–set/2026:
- Pequeno:     até 300 un./mês        (92 modelos, 748 obs.)
- Médio-baixo: 301 a 1.000 un./mês    (27 modelos, 308 obs.)
- Médio-alto:  1.001 a 3.000 un./mês  (28 modelos, 325 obs.)
- Grande:      acima de 3.000 un./mês (29 modelos, 325 obs.)

Justificativa: mantém os três primeiros cortes do `pipeline/src/experimento.py` e
unifica `3.001–10.000` com `acima de 10.000`, pois apenas 1 modelo tem média mensal
acima de 10.000 unidades no período de teste, garantindo tamanho amostral equilibrado
por faixa para a reserva de erro típico.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pipeline.src.metricas import mae, r2, rmse, wmape  # noqa: E402

RESULTADOS_DIR = RAIZ / "pipeline" / "resultados"
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
METADADOS_PATH = MODELS_DIR / "metadados.json"
VEREDITO_PATH = APP_DIR / "dados" / "veredito_grupo.txt"
PAINEL_APP_PATH = APP_DIR / "dados" / "painel_app.csv"
SAIDA_PATH = MODELS_DIR / "metricas.json"

MIN_MESES_ERRO_PROPRIO = 6

# Limites inclusivos no teto: (codigo, nome, min_val, max_val)
FAIXAS_PORTE_DEF: list[tuple[str, str, int, int | None]] = [
    ("pequeno", "Pequeno (até 300/mês)", 0, 300),
    ("medio_baixo", "Médio-baixo (301–1.000/mês)", 301, 1000),
    ("medio_alto", "Médio-alto (1.001–3.000/mês)", 1001, 3000),
    ("grande", "Grande (acima de 3.000/mês)", 3001, None),
]


def classificar_faixa_porte(volume: float) -> tuple[str, str]:
    """Retorna (codigo, nome) da faixa de porte para um volume mensal."""
    for codigo, nome, _, maximo in FAIXAS_PORTE_DEF:
        if maximo is None or volume <= maximo:
            return codigo, nome
    return FAIXAS_PORTE_DEF[-1][0], FAIXAS_PORTE_DEF[-1][1]


def calcular_mape(real: np.ndarray, previsto: np.ndarray) -> float | None:
    """MAPE (%) apenas nos registros com valor real estritamente positivo."""
    mascara = real > 0
    if not np.any(mascara):
        return None
    return float(100.0 * np.mean(np.abs(real[mascara] - previsto[mascara]) / real[mascara]))


def _ler_csv_opcional(caminho: Path) -> pd.DataFrame | None:
    if not caminho.exists():
        return None
    return pd.read_csv(caminho)


def _mapear_mape_por_previsoes() -> dict[tuple[str, str], float]:
    """Calcula MAPE (%) a partir dos CSVs de previsões de teste disponíveis."""
    mapes: dict[tuple[str, str], float] = {}

    prev_base = _ler_csv_opcional(RESULTADOS_DIR / "previsoes_teste.csv")
    if prev_base is not None:
        for (fam, cen), g in prev_base.groupby(["familia", "cenario"]):
            val = calcular_mape(g["unidades"].to_numpy(float), g["previsto"].to_numpy(float))
            if val is not None:
                mapes[(str(fam), str(cen))] = round(val, 2)

    prev_comp = _ler_csv_opcional(RESULTADOS_DIR / "comparacao_previsoes_teste.csv")
    if prev_comp is not None:
        for (fam, cen), g in prev_comp.groupby(["familia", "cenario"]):
            chave = (str(fam), str(cen))
            if chave not in mapes:
                val = calcular_mape(g["unidades"].to_numpy(float), g["previsto"].to_numpy(float))
                if val is not None:
                    mapes[chave] = round(val, 2)

    prev_aj = _ler_csv_opcional(RESULTADOS_DIR / "ajuste_previsoes_teste.csv")
    if prev_aj is not None:
        for fam, g in prev_aj.groupby("familia"):
            val = calcular_mape(g["unidades"].to_numpy(float), g["previsto"].to_numpy(float))
            if val is not None:
                mapes[(str(fam), "B")] = round(val, 2)

    return mapes


def _carregar_wmape_validacao_base() -> dict[tuple[str, str], float]:
    """Recupera WMAPE da validação das escolhas do experimento principal."""
    val_df = _ler_csv_opcional(RESULTADOS_DIR / "validacao.csv")
    escolhas_path = RESULTADOS_DIR / "escolhas.json"
    out: dict[tuple[str, str], float] = {}
    if val_df is None or not escolhas_path.exists():
        return out

    escolhas_raw = json.loads(escolhas_path.read_text(encoding="utf-8"))
    escolhas = escolhas_raw.get("escolhidos", []) if isinstance(escolhas_raw, dict) else escolhas_raw
    for fam, cen, params in escolhas:
        params_str = json.dumps(params, sort_keys=False, ensure_ascii=False)
        sub = val_df[
            (val_df["familia"] == fam)
            & (val_df["cenario"] == cen)
            & (val_df["params"] == params_str)
        ]
        if sub.empty:
            sub = val_df[(val_df["familia"] == fam) & (val_df["cenario"] == cen)].sort_values("WMAPE_%")
        if not sub.empty:
            out[(str(fam), str(cen))] = round(float(sub.iloc[0]["WMAPE_%"]), 2)
    return out


def _coletar_pycaret() -> tuple[list[dict[str, Any]], pd.DataFrame | None, dict[str, Any]]:
    """Lê arquivos `pipeline/resultados/pycaret_*.csv`, se existirem."""
    arquivos = sorted(RESULTADOS_DIR.glob("pycaret_*.csv"))
    if not arquivos:
        return [], None, {}

    modelos_pycaret: list[dict[str, Any]] = []
    df_previsoes_pycaret: pd.DataFrame | None = None

    # Carrega WMAPE de validação oficial do PyCaret a partir de pycaret_comparacao_final.csv
    mapa_val_pyc: dict[tuple[str, str], float] = {}
    comp_final_path = RESULTADOS_DIR / "pycaret_comparacao_final.csv"
    if comp_final_path.exists():
        df_cf = pd.read_csv(comp_final_path)
        for _, r in df_cf[df_cf["origem"] == "PyCaret"].iterrows():
            cen = str(r["cenario"]).strip()
            nome_raw = str(r["modelo"]).strip()
            nome_sem_cen = nome_raw[:-2].strip() if nome_raw.endswith(f" {cen}") else nome_raw
            if pd.notna(r["WMAPE_validacao_%"]):
                mapa_val_pyc[(nome_sem_cen, cen)] = round(float(r["WMAPE_validacao_%"]), 2)
                mapa_val_pyc[(nome_raw, cen)] = round(float(r["WMAPE_validacao_%"]), 2)

    prev_path = RESULTADOS_DIR / "pycaret_previsoes_teste.csv"
    if prev_path.exists():
        df_prev = pd.read_csv(prev_path)
        df_previsoes_pycaret = df_prev
        if {"familia", "cenario"}.issubset(df_prev.columns):
            grupos = list(df_prev.groupby(["familia", "cenario"], sort=False))
        else:
            grupos = [(("PyCaret", "B"), df_prev)]
        for (nome, cen), g in grupos:
            nome_str = str(nome).strip()
            cen_str = str(cen).strip()
            y = g["unidades"].to_numpy(float)
            p = np.clip(g["previsto"].to_numpy(float), 0.0, None)
            m_mape = calcular_mape(y, p)
            modelos_pycaret.append(
                {
                    "modelo": nome_str,
                    "cenario": cen_str,
                    "origem": "pycaret",
                    "n": int(len(g)),
                    "mae": round(mae(y, p), 1),
                    "rmse": round(rmse(y, p), 1),
                    "wmape": round(wmape(y, p), 2),
                    "mape": round(m_mape, 2) if m_mape is not None else None,
                    "r2": round(r2(y, p), 3),
                    "wmape_validacao": mapa_val_pyc.get((nome_str, cen_str)),
                }
            )

    # Monta bloco estruturado de comparação PyCaret × pipeline manual (com bootstrap)
    comparacao_pyc: dict[str, Any] = {}
    boot_path = RESULTADOS_DIR / "pycaret_bootstrap.csv"
    if comp_final_path.exists():
        df_cf = pd.read_csv(comp_final_path)
        comparacao_pyc["tabela"] = [
            {
                "modelo": str(r["modelo"]),
                "origem": str(r["origem"]),
                "cenario": str(r["cenario"]),
                "n": int(r["n"]),
                "mae": round(float(r["MAE"]), 2),
                "rmse": round(float(r["RMSE"]), 2),
                "wmape_teste": round(float(r["WMAPE_%"]), 2),
                "r2_teste": round(float(r["R2"]), 4),
                "wmape_validacao": round(float(r["WMAPE_validacao_%"]), 2),
            }
            for _, r in df_cf.iterrows()
        ]
    if boot_path.exists():
        df_bt = pd.read_csv(boot_path)
        comparacao_pyc["bootstrap"] = [
            {
                "modelo_avaliado": str(r["modelo_avaliado"]),
                "comparado_a": str(r["comparado_a"]),
                "reducao_wmape_pp": round(float(r["reducao_WMAPE_pp"]), 2),
                "ic95_inf_pp": round(float(r["IC_95_inf"]), 2),
                "ic95_sup_pp": round(float(r["IC_95_sup"]), 2),
                "conclusao": str(r["conclusao"]),
            }
            for _, r in df_bt.iterrows()
        ]
        sub_dest = df_bt[
            (df_bt["modelo_avaliado"] == "PyCaret Blend (top 3) B")
            & (df_bt["comparado_a"].str.contains("Ensemble Optuna", na=False))
        ]
        if not sub_dest.empty:
            r0 = sub_dest.iloc[0]
            comparacao_pyc["destaque_ensemble_vs_pycaret"] = {
                "melhor_manual": "Ensemble Optuna (CatBoost + LightGBM + XGBoost)",
                "melhor_pycaret": "PyCaret Blend (top 3) B",
                "reducao_pycaret_vs_ensemble_pp": round(float(r0["reducao_WMAPE_pp"]), 2),
                "ic95_inf_pp": round(float(r0["IC_95_inf"]), 2),
                "ic95_sup_pp": round(float(r0["IC_95_sup"]), 2),
                "conclusao": str(r0["conclusao"]),
            }

    return modelos_pycaret, df_previsoes_pycaret, comparacao_pyc


def montar_metricas() -> dict[str, Any]:
    metadados = (
        json.loads(METADADOS_PATH.read_text(encoding="utf-8"))
        if METADADOS_PATH.exists()
        else {}
    )
    mapes = _mapear_mape_por_previsoes()
    wmape_val_base = _carregar_wmape_validacao_base()

    modelos: list[dict[str, Any]] = []
    chaves_vistas: set[tuple[str, str]] = set()

    # 1. Ajuste fino / Optuna + Ensemble (destaque principal do pipeline manual)
    aj_df = _ler_csv_opcional(RESULTADOS_DIR / "ajuste_teste.csv")
    if aj_df is not None:
        for row in aj_df.itertuples(index=False):
            fam = str(row.familia)
            cen = "B"
            chaves_vistas.add((fam, cen))
            modelos.append(
                {
                    "modelo": fam,
                    "cenario": cen,
                    "origem": "optuna",
                    "n": int(row.n),
                    "mae": round(float(row.MAE), 1),
                    "rmse": round(float(row.RMSE), 1),
                    "wmape": round(float(getattr(row, "_4")), 2),
                    "mape": mapes.get((fam, cen)),
                    "r2": round(float(row.R2), 3),
                    "wmape_validacao": (
                        round(float(getattr(row, "_6")), 2)
                        if pd.notna(getattr(row, "_6"))
                        else None
                    ),
                }
            )

    # 2. Experimento principal (Último valor, Ridge A/B, CatBoost A/B)
    met_df = _ler_csv_opcional(RESULTADOS_DIR / "metricas_teste.csv")
    if met_df is not None:
        for _, row in met_df.iterrows():
            fam = str(row["familia"])
            cen = str(row["cenario"])
            if (fam, cen) in chaves_vistas:
                continue
            chaves_vistas.add((fam, cen))
            origem = "referencia" if fam == "Último valor" else "pipeline_manual"
            modelos.append(
                {
                    "modelo": fam,
                    "cenario": cen,
                    "origem": origem,
                    "n": int(row["n"]),
                    "mae": round(float(row["MAE"]), 1),
                    "rmse": round(float(row["RMSE"]), 1),
                    "wmape": round(float(row["WMAPE_%"]), 2),
                    "mape": mapes.get((fam, cen)),
                    "r2": round(float(row["R2"]), 3),
                    "wmape_validacao": wmape_val_base.get((fam, cen)),
                }
            )

    # 3. Comparação ampla (16 abordagens no cenário B)
    comp_df = _ler_csv_opcional(RESULTADOS_DIR / "comparacao_teste.csv")
    if comp_df is not None:
        for _, row in comp_df.iterrows():
            fam = str(row["familia"])
            cen = "A" if fam == "Último valor" else "B"
            if (fam, cen) in chaves_vistas:
                continue
            chaves_vistas.add((fam, cen))
            origem = "referencia" if fam in ("Último valor", "Média 3 meses") else "comparacao_ampla"
            wm_val = (
                round(float(row["WMAPE_validacao_%"]), 2)
                if pd.notna(row["WMAPE_validacao_%"])
                else None
            )
            modelos.append(
                {
                    "modelo": fam,
                    "cenario": cen,
                    "origem": origem,
                    "n": int(row["n"]),
                    "mae": round(float(row["MAE"]), 1),
                    "rmse": round(float(row["RMSE"]), 1),
                    "wmape": round(float(row["WMAPE_%"]), 2),
                    "mape": mapes.get((fam, cen)),
                    "r2": round(float(row["R2"]), 3),
                    "wmape_validacao": wm_val,
                }
            )

    # 4. PyCaret (quando existir)
    modelos_pycaret, df_prev_pycaret, comparacao_pyc = _coletar_pycaret()
    for item in modelos_pycaret:
        chave = (item["modelo"], item["cenario"])
        if chave not in chaves_vistas:
            chaves_vistas.add(chave)
            modelos.append(item)

    # Ordena por WMAPE no teste (menor primeiro) e marca o escolhido pela validação
    modelos.sort(key=lambda m: m["wmape"])
    com_validacao = [m for m in modelos if m["wmape_validacao"] is not None]
    vencedor_val = (
        min(com_validacao, key=lambda m: m["wmape_validacao"])["modelo"]
        if com_validacao
        else modelos[0]["modelo"]
    )
    for m in modelos:
        m["destaque"] = (m["modelo"] == vencedor_val and m["cenario"] == "B")

    # 5. Ganho sobre a referência "Último valor"
    ref = next((m for m in modelos if m["modelo"] == "Último valor"), None)
    melhor = next((m for m in modelos if m["destaque"]), modelos[0])
    catboost_b = next((m for m in modelos if m["modelo"] == "CatBoost" and m["cenario"] == "B"), None)

    aj_boot = _ler_csv_opcional(RESULTADOS_DIR / "ajuste_bootstrap.csv")
    boot_base = _ler_csv_opcional(RESULTADOS_DIR / "bootstrap_teste.csv")

    ic_melhor_ref = None
    if aj_boot is not None:
        sub = aj_boot[(aj_boot["modelo"] == melhor["modelo"]) & (aj_boot["comparado a"] == "Último valor")]
        if not sub.empty:
            r = sub.iloc[0]
            ic_melhor_ref = {
                "reducao_pp": round(float(r["redução do WMAPE (p.p.)"]), 2),
                "ic95_inf_pp": round(float(r["IC 95% inf."]), 2),
                "ic95_sup_pp": round(float(r["IC 95% sup."]), 2),
                "conclusao": str(r["conclusão"]),
            }

    ganho_sobre_referencia: dict[str, Any] = {}
    if ref is not None:
        red_pp = round(ref["wmape"] - melhor["wmape"], 2)
        red_rel = round(100.0 * (ref["wmape"] - melhor["wmape"]) / ref["wmape"], 1)
        ganho_sobre_referencia = {
            "referencia_modelo": ref["modelo"],
            "referencia_wmape": ref["wmape"],
            "melhor_modelo": melhor["modelo"],
            "melhor_wmape": melhor["wmape"],
            "melhor_wmape_validacao": melhor["wmape_validacao"],
            "reducao_pp": red_pp,
            "reducao_relativa_pct": red_rel,
            "bootstrap": ic_melhor_ref,
        }
        if catboost_b is not None:
            ganho_sobre_referencia["catboost_b_wmape"] = catboost_b["wmape"]
            ganho_sobre_referencia["catboost_b_reducao_pp"] = round(ref["wmape"] - catboost_b["wmape"], 2)

    # 6. Cenário A × B (com × sem socioeconômicos)
    cenario_a_vs_b: list[dict[str, Any]] = []
    for fam in ("CatBoost", "Ridge"):
        ma = next((m for m in modelos if m["modelo"] == fam and m["cenario"] == "A"), None)
        mb = next((m for m in modelos if m["modelo"] == fam and m["cenario"] == "B"), None)
        if ma and mb:
            boot_info = None
            if boot_base is not None:
                sub = boot_base[boot_base["comparação"].str.contains(f"{fam} B melhor que {fam} A", na=False)]
                if not sub.empty:
                    r = sub.iloc[0]
                    boot_info = {
                        "reducao_pp": round(float(r["redução do WMAPE (p.p.)"]), 2),
                        "ic95_inf_pp": round(float(r["IC 95% inferior"]), 2),
                        "ic95_sup_pp": round(float(r["IC 95% superior"]), 2),
                        "conclusao": str(r["conclusão"]),
                    }
            cenario_a_vs_b.append(
                {
                    "familia": fam,
                    "sem_socio_a": {"mae": ma["mae"], "rmse": ma["rmse"], "wmape": ma["wmape"], "r2": ma["r2"]},
                    "com_socio_b": {"mae": mb["mae"], "rmse": mb["rmse"], "wmape": mb["wmape"], "r2": mb["r2"]},
                    "diferenca_wmape_pp": round(ma["wmape"] - mb["wmape"], 2),
                    "bootstrap": boot_info,
                }
            )

    # 7. Previsões detalhadas no teste para gráfico, faixas de porte e MAE por modelo
    # Enquanto o modelo do app for provisório, usa o melhor modelo manual (Ensemble Optuna).
    aj_prev = _ler_csv_opcional(RESULTADOS_DIR / "ajuste_previsoes_teste.csv")
    prev_base = _ler_csv_opcional(RESULTADOS_DIR / "previsoes_teste.csv")

    provisorio = bool(metadados.get("provisorio", True))
    origem_detalhe: str
    df_detalhe: pd.DataFrame

    if (not provisorio) and df_prev_pycaret is not None and "pycaret" in str(metadados.get("origem", "")).lower():
        df_detalhe = df_prev_pycaret.copy()
        origem_detalhe = str(metadados.get("modelo") or "PyCaret")
    elif aj_prev is not None and (aj_prev["familia"] == melhor["modelo"]).any():
        df_detalhe = aj_prev[aj_prev["familia"] == melhor["modelo"]].copy()
        origem_detalhe = melhor["modelo"]
    elif prev_base is not None:
        df_detalhe = prev_base[(prev_base["familia"] == "CatBoost") & (prev_base["cenario"] == "B")].copy()
        origem_detalhe = "CatBoost (Cenário B)"
    else:
        raise RuntimeError("Nenhum arquivo de previsões de teste encontrado em pipeline/resultados/.")

    df_detalhe["marca"] = df_detalhe["marca"].astype(str).str.strip()
    df_detalhe["modelo_base"] = df_detalhe["modelo_base"].astype(str).str.strip()
    df_detalhe["mes"] = df_detalhe["mes"].astype(str).str.strip()
    df_detalhe["unidades"] = df_detalhe["unidades"].astype(float)
    df_detalhe["previsto"] = np.clip(df_detalhe["previsto"].astype(float), 0.0, None)
    df_detalhe["erro_abs"] = (df_detalhe["unidades"] - df_detalhe["previsto"]).abs()

    # Volume conhecido no corte (as-of) para classificar a faixa de porte sem usar o alvo
    painel_app = pd.read_csv(PAINEL_APP_PATH, usecols=["mes", "marca", "modelo_base", "unidades_media_6m"])
    for col in ("mes", "marca", "modelo_base"):
        painel_app[col] = painel_app[col].astype(str).str.strip()
    df_detalhe = df_detalhe.merge(painel_app, on=["mes", "marca", "modelo_base"], how="left", validate="one_to_one")
    if df_detalhe["unidades_media_6m"].isna().any():
        raise RuntimeError("Linhas do teste sem `unidades_media_6m` em painel_app.csv.")

    # Pares previsto × real para o gráfico scatter
    pares_teste = [
        {
            "mes": str(r.mes),
            "marca": str(r.marca),
            "modelo_base": str(r.modelo_base),
            "real": round(float(r.unidades), 1),
            "previsto": round(float(r.previsto), 1),
        }
        for r in df_detalhe.itertuples(index=False)
    ]

    # MAE por modelo de veículo no teste
    por_modelo_df = (
        df_detalhe.groupby(["marca", "modelo_base"], sort=False)
        .agg(
            meses_teste=("mes", "count"),
            media_real=("unidades", "mean"),
            mae=("erro_abs", "mean"),
            media_6m_corte=("unidades_media_6m", "mean"),
            soma_erro=("erro_abs", "sum"),
            soma_real=("unidades", "sum"),
        )
        .reset_index()
    )
    por_modelo_df["wmape"] = 100.0 * por_modelo_df["soma_erro"] / por_modelo_df["soma_real"]

    mae_por_modelo: dict[str, dict[str, Any]] = {}
    for r in por_modelo_df.itertuples(index=False):
        cod_faixa, nome_faixa = classificar_faixa_porte(float(r.media_6m_corte))
        chave = f"{r.marca}|{r.modelo_base}"
        mae_por_modelo[chave] = {
            "marca": str(r.marca),
            "modelo_base": str(r.modelo_base),
            "meses_teste": int(r.meses_teste),
            "media_real": round(float(r.media_real), 1),
            "mae": round(float(r.mae), 1),
            "wmape": round(float(r.wmape), 2),
            "faixa_porte_codigo": cod_faixa,
            "faixa_porte": nome_faixa,
        }

    # Faixas de porte (4 faixas equilibradas, documentadas no cabeçalho)
    faixas_porte: list[dict[str, Any]] = []
    faixa_linha = df_detalhe["unidades_media_6m"].apply(lambda v: classificar_faixa_porte(float(v))[0])
    faixa_modelo = por_modelo_df["media_6m_corte"].apply(lambda v: classificar_faixa_porte(float(v))[0])

    for codigo, nome, minimo, maximo in FAIXAS_PORTE_DEF:
        sub_l = df_detalhe[faixa_linha == codigo]
        sub_m = por_modelo_df[faixa_modelo == codigo]
        y = sub_l["unidades"].to_numpy(float)
        p = sub_l["previsto"].to_numpy(float)
        erros_abs = np.abs(p - y)
        vies = p - y  # previsto - real (negativo = modelo subestima)
        faixas_porte.append(
            {
                "codigo": codigo,
                "faixa": nome,
                "min": minimo,
                "max": maximo,
                "n_modelos": int(len(sub_m)),
                "n_obs": int(len(sub_l)),
                "mae": round(mae(y, p), 1) if len(sub_l) else None,
                "p80_erro": round(float(np.percentile(erros_abs, 80)), 1) if len(sub_l) else None,
                "vies_medio": round(float(np.mean(vies)), 1) if len(sub_l) else None,
                "rmse": round(rmse(y, p), 1) if len(sub_l) else None,
                "wmape": round(wmape(y, p), 2) if len(sub_l) else None,
            }
        )

    # Ranking de modelos (apenas modelos com >= MIN_MESES_ERRO_PROPRIO meses no teste)
    elegiveis_rank = por_modelo_df[por_modelo_df["meses_teste"] >= MIN_MESES_ERRO_PROPRIO].copy()
    menores_erros = [
        {
            "marca": str(r.marca),
            "modelo_base": str(r.modelo_base),
            "meses_teste": int(r.meses_teste),
            "media_real": round(float(r.media_real), 1),
            "mae": round(float(r.mae), 1),
            "wmape": round(float(r.wmape), 2),
        }
        for r in elegiveis_rank.sort_values("wmape").head(10).itertuples(index=False)
    ]
    maiores_erros = [
        {
            "marca": str(r.marca),
            "modelo_base": str(r.modelo_base),
            "meses_teste": int(r.meses_teste),
            "media_real": round(float(r.media_real), 1),
            "mae": round(float(r.mae), 1),
            "wmape": round(float(r.wmape), 2),
        }
        for r in elegiveis_rank.sort_values("wmape", ascending=False).head(10).itertuples(index=False)
    ]

    # Resumo original por faixa de volume de pipeline/resultados/metricas_teste_por_volume.csv
    vol_df = _ler_csv_opcional(RESULTADOS_DIR / "metricas_teste_por_volume.csv")
    faixas_volume_pipeline: list[dict[str, Any]] = []
    if vol_df is not None:
        sub_vol = vol_df[(vol_df["familia"] == "CatBoost") & (vol_df["cenario"] == "B")]
        for _, r in sub_vol.iterrows():
            faixas_volume_pipeline.append(
                {
                    "faixa_volume": str(r["faixa_volume"]),
                    "n": int(r["n"]),
                    "mae": round(float(r["MAE"]), 1),
                    "rmse": round(float(r["RMSE"]), 1),
                    "wmape": round(float(r["WMAPE_%"]), 2),
                }
            )

    veredito_grupo = (
        VEREDITO_PATH.read_text(encoding="utf-8").strip()
        if VEREDITO_PATH.exists()
        else ""
    )

    return {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periodo_teste": f"{df_detalhe['mes'].min()} a {df_detalhe['mes'].max()}",
        "n_teste": int(len(df_detalhe)),
        "pycaret_incluido": bool(modelos_pycaret),
        "modelo_app_provisorio": provisorio,
        "modelo_referencia_detalhes": origem_detalhe,
        "nota_detalhes": (
            f"Gráfico previsto × real, faixas de porte e MAE por modelo calculados a partir de "
            f"{origem_detalhe} (melhor modelo manual enquanto o modelo do app é provisório)."
            if provisorio
            else f"Gráfico previsto × real, faixas de porte e MAE por modelo de {origem_detalhe}."
        ),
        "min_meses_erro_proprio": MIN_MESES_ERRO_PROPRIO,
        "modelos": modelos,
        "comparacao_pycaret_manual": comparacao_pyc,
        "ganho_sobre_referencia": ganho_sobre_referencia,
        "cenario_a_vs_b": cenario_a_vs_b,
        "faixas_porte": faixas_porte,
        "faixas_volume_pipeline": faixas_volume_pipeline,
        "ranking_modelos": {
            "criterio": f"modelos com pelo menos {MIN_MESES_ERRO_PROPRIO} meses no teste",
            "n_modelos_elegiveis": int(len(elegiveis_rank)),
            "menores_erros": menores_erros,
            "maiores_erros": maiores_erros,
        },
        "mae_por_modelo": mae_por_modelo,
        "pares_teste": pares_teste,
        "veredito_grupo": veredito_grupo,
    }


def main() -> None:
    metricas = montar_metricas()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAIDA_PATH.write_text(
        json.dumps(metricas, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    tamanho_kb = SAIDA_PATH.stat().st_size / 1024
    print(f"Métricas salvas em {SAIDA_PATH} ({tamanho_kb:.1f} KB)")
    print(
        f"Modelos na tabela: {len(metricas['modelos'])} | "
        f"PyCaret incluído: {metricas['pycaret_incluido']} | "
        f"Modelos com MAE próprio: {len(metricas['mae_por_modelo'])} | "
        f"Pares teste: {len(metricas['pares_teste'])}"
    )
    for f in metricas["faixas_porte"]:
        print(
            f"  Faixa {f['faixa']}: {f['n_modelos']} modelos, {f['n_obs']} obs., "
            f"MAE={f['mae']}, WMAPE={f['wmape']}%"
        )


if __name__ == "__main__":
    main()
