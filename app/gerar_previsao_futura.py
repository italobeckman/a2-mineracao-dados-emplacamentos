"""Prepara a previsão de meses depois do fim dos dados (out/2026 e nov/2026).

O painel versionado termina em set/2026 porque é o último mês com emplacamentos
coletados. Mesmo assim, os atributos de out/2026 e nov/2026 já podem ser calculados:
o último volume conhecido nesses cortes é o de ago/2026 e o de set/2026 (t−2), e os
indicadores do BCB e da PNAD publicados até o corte estão em `dados_autoo/indicadores.csv`.

1. Reconstrói o painel até `FIM_FUTURO` chamando `scripts/painel_autoo.construir`,
   a mesma função que gerou `painel_reconstrucao.csv`, e confere que todas as linhas
   já existentes saem idênticas antes de usar as novas.
2. Salva em `app/dados/painel_futuro.csv` as linhas elegíveis dos meses futuros, sem alvo.
3. Treina, para cada mês futuro, o mesmo Ensemble do app só com os alvos publicados
   até o corte daquele mês (mesma regra de `pipeline/src/dados.py::separar`) e salva
   `app/models/modelo_futuro_AAAA-MM.pkl`.
4. Grava `app/models/futuro.json` com os meses, cortes, tamanhos de treino e a faixa
   de valores socioeconômicos vista no treino de cada modelo (usada no aviso de
   extrapolação), inclusive a do modelo dos meses do teste.

Precisa das versões da imagem (Python 3.11). Pela raiz do repositório:

    docker run --rm -v "$PWD:/repo" -w /repo <imagem> python app/gerar_previsao_futura.py
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
APP_DIR = RAIZ / "app"
for caminho in (RAIZ, RAIZ / "scripts", APP_DIR):
    if str(caminho) not in sys.path:
        sys.path.insert(0, str(caminho))

import painel_autoo as construtor  # noqa: E402
from pipeline.src.dados import ALVO, CENARIOS, PAINEL, carregar_painel, dataset_modelagem, separar  # noqa: E402
from treinar_modelo_app import ATRIBUTOS, carregar_hiperparametros, treinar_ensemble  # noqa: E402

FIM_FUTURO = "2026-11"
MODO = "reconstrucao"
SOCIOECONOMICOS = ["juros", "renda", "desocupacao"]
SAIDA_PAINEL = APP_DIR / "dados" / "painel_futuro.csv"
SAIDA_META = APP_DIR / "models" / "futuro.json"
CHAVE = ["mes", "marca", "modelo_base"]


def _validador():
    spec = importlib.util.spec_from_file_location("validar", RAIZ / "scripts" / "07_validar_dataset.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def reconstruir_painel(fim: str) -> pd.DataFrame:
    destino = RAIZ / "dados_autoo"
    vendas = construtor.ler_vendas(destino / "alvo.csv", MODO)
    indicadores = construtor.ler_indicadores(destino / "indicadores.csv", MODO)
    evidencias = _validador().evidencias_mercado(destino / "fonte" / "totais_mensais.csv")
    totais = construtor.ler_vendas(
        destino / "painel" / "mercado_publicado.csv", MODO, mercado=True, evidencias_mercado=evidencias
    )
    inicio = min(chave[0] for chave in vendas)
    painel, _ = construtor.construir(vendas, indicadores, totais, inicio, construtor.ler_mes(fim), MODO)
    return pd.DataFrame(painel)


def conferir_igual_ao_versionado(estendido: pd.DataFrame) -> int:
    """As linhas que já existiam precisam sair idênticas; senão o código mudou e paramos."""
    original = pd.read_csv(PAINEL, low_memory=False)
    colunas = CENARIOS["B"][2:] + ["elegivel", ALVO]
    junto = original[CHAVE + colunas].merge(
        estendido[CHAVE + colunas], on=CHAVE, how="left", suffixes=("_o", "_e"), validate="one_to_one"
    )
    for coluna in colunas:
        a = pd.to_numeric(junto[f"{coluna}_o"], errors="coerce")
        b = pd.to_numeric(junto[f"{coluna}_e"], errors="coerce")
        diferentes = ~((a.isna() & b.isna()) | np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True))
        if diferentes.any():
            raise AssertionError(f"Reconstrução difere do painel versionado em {coluna}: {int(diferentes.sum())} linhas")
    return len(original)


def faixa_socio(treino: pd.DataFrame) -> dict:
    return {s: {"min": float(treino[s].min()), "max": float(treino[s].max())} for s in SOCIOECONOMICOS}


def corte_do_mes(mes: str) -> pd.Timestamp:
    return pd.Period(mes, freq="M").to_timestamp() - pd.Timedelta(days=1)


def main() -> None:
    print(f"Reconstruindo o painel até {FIM_FUTURO} com scripts/painel_autoo.py...")
    estendido = reconstruir_painel(FIM_FUTURO)
    n_iguais = conferir_igual_ao_versionado(estendido)
    print(f"  {n_iguais} linhas já existentes conferem com painel_reconstrucao.csv")

    ultimo_mes_dados = pd.read_csv(PAINEL, usecols=["mes"])["mes"].max()
    meses_futuros = sorted(m for m in estendido["mes"].unique() if m > ultimo_mes_dados)
    futuro = estendido[estendido["mes"].isin(meses_futuros) & (estendido["elegivel"] == 1)].copy()
    for coluna in ("marca", "modelo_base"):
        futuro[coluna] = futuro[coluna].astype(str).str.strip()
    extras = [f"{s}_mes_referencia" for s in SOCIOECONOMICOS]
    colunas = ["mes"] + list(CENARIOS["B"]) + [ALVO] + extras
    futuro = futuro[colunas].sort_values(["marca", "modelo_base", "mes"]).reset_index(drop=True)
    if futuro[ALVO].notna().any():
        raise AssertionError("Meses futuros não deveriam ter alvo observado.")
    SAIDA_PAINEL.parent.mkdir(parents=True, exist_ok=True)
    futuro.to_csv(SAIDA_PAINEL, index=False, encoding="utf-8")
    print(f"  {len(futuro)} linhas elegíveis em {meses_futuros} salvas em {SAIDA_PAINEL}")

    dados = dataset_modelagem(carregar_painel())
    # Mesma regra de `separar`: conferida no corte de out/2025, que gerou o .pkl do app (n = 28.450)
    treino_ref, teste_ref = separar(dados, "2025-10")
    corte_ref = corte_do_mes("2025-10")
    if teste_ref["data_corte"].iloc[0] != corte_ref or len(treino_ref) != len(
        dados[(dados["mes"] < "2025-10") & (dados["data_disponibilidade_alvo"] <= corte_ref)]
    ):
        raise AssertionError("Regra de treino diverge de pipeline.src.dados.separar.")

    p_cat, p_lgb, p_xgb = carregar_hiperparametros()
    meses_meta = []
    for mes in meses_futuros:
        corte = corte_do_mes(mes)
        treino = dados[(dados["mes"] < mes) & (dados["data_disponibilidade_alvo"] <= corte)]
        t0 = time.time()
        modelo = treinar_ensemble(treino[ATRIBUTOS].copy(), treino[ALVO].to_numpy(dtype=float), p_cat, p_lgb, p_xgb)
        caminho = APP_DIR / "models" / f"modelo_futuro_{mes}.pkl"
        joblib.dump(modelo, caminho, compress=3)
        linhas_mes = futuro[futuro["mes"] == mes]
        socio = {
            s: {
                "valor": float(linhas_mes[s].iloc[0]),
                "mes_referencia": str(linhas_mes[f"{s}_mes_referencia"].iloc[0]),
            }
            for s in SOCIOECONOMICOS
        }
        meses_meta.append(
            {
                "mes": mes,
                "data_corte": corte.strftime("%Y-%m-%d"),
                "periodo_treino": f"{treino['mes'].min()} a {treino['mes'].max()}",
                "n_treino": int(len(treino)),
                "n_carros": int(len(linhas_mes)),
                "arquivo_modelo": f"app/models/{caminho.name}",
                "tamanho_pkl_mb": round(caminho.stat().st_size / (1024 * 1024), 2),
                "socioeconomicos_publicados": socio,
                "faixa_socioeconomicos_treino": faixa_socio(treino),
            }
        )
        print(
            f"  {mes}: treino {treino['mes'].min()}..{treino['mes'].max()} (n={len(treino)}, corte "
            f"{corte:%Y-%m-%d}) em {time.time() - t0:.1f}s -> {caminho.name}"
        )

    meta = {
        "gerado_em": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "ultimo_mes_com_dados": ultimo_mes_dados,
        "meses": meses_meta,
        # Faixa vista pelo modelo dos meses do teste (app/models/modelo_emplacamentos.pkl, treino até ago/2025)
        "faixa_socioeconomicos_modelo_teste": faixa_socio(treino_ref),
        "nota": (
            "Meses depois do fim dos dados: atributos calculados por scripts/painel_autoo.py com o que "
            "estava publicado no corte; não há valor real para comparar."
        ),
    }
    SAIDA_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Metadados salvos em {SAIDA_META}")


if __name__ == "__main__":
    main()
