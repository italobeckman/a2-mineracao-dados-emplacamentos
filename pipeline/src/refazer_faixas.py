"""Refaz a coluna `faixa_volume` das previsões salvas com o volume conhecido no corte.

Antes, a faixa era o valor real do próprio mês (`unidades`), o que cria um viés artificial
na análise por faixa. `experimento.py`, `ajuste.py` e `comparacao.py` já usam
`volume_no_corte`; este script aplica a mesma regra aos CSVs já gerados, sem retreinar
nada: só a coluna `faixa_volume` muda (as demais são lidas e gravadas como texto) e
`metricas_teste_por_volume.csv` é recalculado.

Uso, na pasta pipeline/:  python -m src.refazer_faixas
"""

import pandas as pd

from .dados import RESULTADOS, carregar_painel, dataset_modelagem
from .experimento import faixa_volume, volume_no_corte
from .metricas import resumo

ARQUIVOS = [
    "previsoes_teste.csv",
    "ajuste_previsoes_teste.csv",
    "comparacao_previsoes_teste.csv",
    "pycaret_previsoes_teste.csv",
]


def main():
    dados = dataset_modelagem(carregar_painel())
    for nome in ARQUIVOS:
        caminho = RESULTADOS / nome
        if not caminho.exists():
            continue
        texto = pd.read_csv(caminho, dtype=str, keep_default_na=False)
        if "faixa_volume" not in texto.columns:
            continue
        antes = texto["faixa_volume"].copy()
        texto["faixa_volume"] = faixa_volume(volume_no_corte(texto, dados)).astype(str)
        texto.to_csv(caminho, index=False)
        print(f"{nome}: {int((antes != texto['faixa_volume']).sum())} de {len(texto)} linhas mudaram de faixa")

    teste = pd.read_csv(RESULTADOS / "previsoes_teste.csv")
    por_volume = resumo(teste, ["familia", "cenario", "faixa_volume"])
    por_volume.to_csv(RESULTADOS / "metricas_teste_por_volume.csv", index=False)
    print(por_volume[por_volume["familia"] == "CatBoost"].to_string(index=False))


if __name__ == "__main__":
    main()
