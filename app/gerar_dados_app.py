"""Gera os recortes de dados usados pela aplicação web Emplacamotors:

1. `app/dados/painel_app.csv`: recorte enxuto do painel completo a partir de 2024-01:
   linhas elegíveis (atributos do corte para a aba Prever) e linhas não elegíveis com
   venda publicada (só para o gráfico da série histórica). A coluna `elegivel` separa as duas.
2. `app/dados/previsoes_teste_app.csv`: previsões da avaliação mês a mês (janela
   expansível em `out/2025–set/2026`) do modelo de referência da aplicação, usado no
   Panorama para garantir paridade exata com a aba Métricas (mesmo modelo, mesmas
   1.706 linhas, sem vazamento temporal).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pipeline.src.dados import ALVO, CATEGORICOS, CENARIOS, TESTE, carregar_painel  # noqa: E402
from pipeline.src.metricas import wmape  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
RESULTADOS_DIR = RAIZ / "pipeline" / "resultados"
MODELS_DIR = APP_DIR / "models"
SAIDA_PAINEL_PADRAO = APP_DIR / "dados" / "painel_app.csv"
SAIDA_PREVISOES_PADRAO = APP_DIR / "dados" / "previsoes_teste_app.csv"

MODELO_MANUAL_PADRAO = "Ensemble (CatBoost + LightGBM + XGBoost)"


def gerar_painel_app(mes_inicio: str = "2024-01", saida: Path = SAIDA_PAINEL_PADRAO) -> Path:
    """Recorta o painel completo e salva o CSV enxuto da aplicação."""
    painel = carregar_painel()
    colunas = ["mes"] + list(CENARIOS["B"]) + [ALVO, "elegivel"]

    # Elegíveis (para previsão) e também meses não elegíveis com venda publicada, só para
    # desenhar a série histórica de carros que acabaram de entrar na seleção.
    filtro = (painel["mes"] >= mes_inicio) & ((painel["elegivel"] == 1) | painel[ALVO].notna())
    recorte = painel.loc[filtro, colunas].copy()

    for col in CATEGORICOS:
        recorte[col] = recorte[col].astype(str).str.strip()

    recorte = recorte.sort_values(["marca", "modelo_base", "mes"]).reset_index(drop=True)

    saida.parent.mkdir(parents=True, exist_ok=True)
    recorte.to_csv(saida, index=False, encoding="utf-8")

    tamanho_kb = saida.stat().st_size / 1024
    sem_alvo = int(recorte[ALVO].isna().sum())
    print(f"Painel do app salvo em {saida}")
    print(
        f"Linhas: {len(recorte)} | Período: {recorte['mes'].min()} a {recorte['mes'].max()} | "
        f"Marcas: {recorte['marca'].nunique()} | Modelos: {recorte['modelo_base'].nunique()} | "
        f"Sem valor real: {sem_alvo} | Tamanho: {tamanho_kb:.1f} KB"
    )
    return saida


def gerar_previsoes_teste_app(
    fonte: str = "auto",
    modelo_manual: str = MODELO_MANUAL_PADRAO,
    saida: Path = SAIDA_PREVISOES_PADRAO,
) -> Path:
    """Gera `app/dados/previsoes_teste_app.csv` com as previsões da avaliação mês a mês.

    Colunas de saída: `mes, marca, modelo_base, unidades, previsto, modelo`.
    - Se `fonte == "pycaret"` (ou `auto` quando `metadados.json` indicar modelo final
      do PyCaret e `pipeline/resultados/pycaret_previsoes_teste.csv` existir), carrega
      as previsões do PyCaret.
    - Caso contrário (inclusive enquanto o modelo do app for provisório), carrega as
      previsões do melhor modelo manual pela validação em `ajuste_previsoes_teste.csv`.
    """
    metadados_path = MODELS_DIR / "metadados.json"
    metadados = (
        json.loads(metadados_path.read_text(encoding="utf-8"))
        if metadados_path.exists()
        else {}
    )
    provisorio = bool(metadados.get("provisorio", True))
    origem_meta = str(metadados.get("origem", "")).lower()

    pycaret_path = RESULTADOS_DIR / "pycaret_previsoes_teste.csv"
    ajuste_path = RESULTADOS_DIR / "ajuste_previsoes_teste.csv"

    usar_pycaret = fonte == "pycaret" or (
        fonte == "auto"
        and (not provisorio)
        and ("pycaret" in origem_meta)
        and pycaret_path.exists()
    )

    if usar_pycaret:
        if not pycaret_path.exists():
            raise FileNotFoundError(f"Arquivo de previsões PyCaret não encontrado: {pycaret_path}")
        df = pd.read_csv(pycaret_path)
        col_mod = next((c for c in ("modelo", "familia", "model") if c in df.columns), None)
        if col_mod:
            nome_escolhido = str(metadados.get("modelo") or df[col_mod].iloc[0])
            if (df[col_mod] == nome_escolhido).any():
                df = df[df[col_mod] == nome_escolhido].copy()
            df["modelo"] = df[col_mod].astype(str).str.strip()
        else:
            df["modelo"] = str(metadados.get("modelo") or "PyCaret")
    else:
        if not ajuste_path.exists():
            raise FileNotFoundError(f"Arquivo de previsões do ajuste não encontrado: {ajuste_path}")
        df_aj = pd.read_csv(ajuste_path)
        df = df_aj[df_aj["familia"] == modelo_manual].copy()
        if df.empty:
            raise ValueError(
                f"Modelo '{modelo_manual}' não encontrado em {ajuste_path}. "
                f"Disponíveis: {df_aj['familia'].unique().tolist()}"
            )
        df["modelo"] = modelo_manual

    df["mes"] = df["mes"].astype(str).str.strip()
    df["marca"] = df["marca"].astype(str).str.strip()
    df["modelo_base"] = df["modelo_base"].astype(str).str.strip()
    df = df[df["mes"].isin(TESTE)].copy()
    df["unidades"] = df["unidades"].astype(float)
    df["previsto"] = np.clip(df["previsto"].astype(float), 0.0, None)

    out = df[["mes", "marca", "modelo_base", "unidades", "previsto", "modelo"]].sort_values(
        ["mes", "marca", "modelo_base"]
    ).reset_index(drop=True)

    saida.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(saida, index=False, encoding="utf-8")

    wm = wmape(out["unidades"].to_numpy(float), out["previsto"].to_numpy(float))
    tamanho_kb = saida.stat().st_size / 1024
    print(f"Previsões de teste do app salvas em {saida}")
    print(
        f"Modelo: {out['modelo'].iloc[0]} | Linhas: {len(out)} | "
        f"Período: {out['mes'].min()} a {out['mes'].max()} | "
        f"WMAPE recalculado: {wm:.2f}% | Tamanho: {tamanho_kb:.1f} KB"
    )

    # Conferência automática contra app/models/metricas.json, se existir
    metricas_path = MODELS_DIR / "metricas.json"
    if metricas_path.exists():
        metricas = json.loads(metricas_path.read_text(encoding="utf-8"))
        destaque = next((m for m in metricas.get("modelos", []) if m.get("destaque")), None)
        if destaque and destaque["modelo"] == out["modelo"].iloc[0]:
            diff = abs(round(wm, 2) - float(destaque["wmape"]))
            print(
                f"Conferência metricas.json: CSV={wm:.2f}% vs destaque={destaque['wmape']:.2f}% "
                f"(diferença={diff:.4f} p.p.)"
            )
            if diff > 0.01:
                raise AssertionError(
                    f"Divergência de WMAPE entre CSV ({wm:.2f}%) e metricas.json ({destaque['wmape']:.2f}%)"
                )

    return saida


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera app/dados/painel_app.csv e app/dados/previsoes_teste_app.csv."
    )
    parser.add_argument(
        "--mes-inicio",
        default="2024-01",
        help="Mês inicial (AAAA-MM) a manter em painel_app.csv (padrão: 2024-01).",
    )
    parser.add_argument(
        "--fonte",
        choices=("auto", "manual", "pycaret"),
        default="auto",
        help="Origem de previsoes_teste_app.csv (padrão: auto).",
    )
    parser.add_argument(
        "--modelo-manual",
        default=MODELO_MANUAL_PADRAO,
        help=f"Nome do modelo em ajuste_previsoes_teste.csv (padrão: {MODELO_MANUAL_PADRAO}).",
    )
    args = parser.parse_args()
    gerar_painel_app(mes_inicio=args.mes_inicio)
    gerar_previsoes_teste_app(fonte=args.fonte, modelo_manual=args.modelo_manual)


if __name__ == "__main__":
    main()
