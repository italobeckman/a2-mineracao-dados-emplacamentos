"""Carregamento do dataset do Grupo 2 e definição dos atributos e das janelas de avaliação.

Cada linha do dataset é um par (modelo de veículo, mês-alvo). O alvo é `unidades`,
o número de emplacamentos do modelo naquele mês. Todos os atributos já foram
calculados "as-of": usam só o que estava publicado até o último dia do mês anterior
ao alvo (coluna `data_corte`).
"""

from pathlib import Path

import pandas as pd

# Pasta a2/ (raiz do projeto) e o painel montado pelos scripts de coleta e integração.
RAIZ = Path(__file__).resolve().parents[2]
PAINEL = RAIZ / "dados_autoo" / "painel" / "painel_reconstrucao.csv"
RESULTADOS = RAIZ / "pipeline" / "resultados"

ALVO = "unidades"

# ----- Grupos de atributos (19 no total) -------------------------------------------
IDENTIFICACAO = ["marca", "modelo_base"]
CALENDARIO = ["mes_do_ano"]
HISTORICO = [
    "unidades_ultimo_disponivel",   # último volume publicado do modelo
    "defasagem_ultimo_disponivel",  # quantos meses antes do alvo é esse último volume
    "unidades_t2",                  # vendas 2 meses antes do alvo
    "unidades_t3",                  # vendas 3 meses antes do alvo
    "unidades_sazonal_t12",         # vendas no mesmo mês do ano anterior
    "unidades_media_3m",            # média de t-4 a t-2
    "unidades_media_6m",            # média de t-7 a t-2
    "unidades_soma_6m",             # soma de t-7 a t-2
    "n_meses_hist_6m",              # meses com dado na janela de 6 meses
]
MERCADO = [
    "mercado_total_ultimo_disponivel",  # último total de veículos leves no Brasil
    "mercado_total_sazonal_t12",        # total do mesmo mês do ano anterior
    "mercado_total_media_3m",           # média do total de t-4 a t-2
    "participacao_recente",             # fatia do modelo no mercado em t-4..t-2
]
SOCIOECONOMICOS = [
    "juros",        # juros médios do financiamento de veículos (% a.m., BCB SGS 25471)
    "renda",        # variação em 12 meses do rendimento médio real (% , PNAD)
    "desocupacao",  # taxa de desocupação (%, PNAD)
]
CATEGORICOS = IDENTIFICACAO

# Cenário A: sem indicadores socioeconômicos. Cenário B: com eles.
# Comparar A e B responde se os indicadores melhoram a previsão.
CENARIOS = {
    "A": IDENTIFICACAO + CALENDARIO + HISTORICO + MERCADO,
    "B": IDENTIFICACAO + CALENDARIO + HISTORICO + MERCADO + SOCIOECONOMICOS,
}

GRUPOS = {
    "Identificação": IDENTIFICACAO,
    "Calendário": CALENDARIO,
    "Histórico do modelo": HISTORICO,
    "Mercado": MERCADO,
    "Socioeconômicos": SOCIOECONOMICOS,
}

CONTROLE = ["mes", "data_corte", "data_disponibilidade_alvo"]


def meses(inicio, fim):
    """Lista de meses 'AAAA-MM' entre inicio e fim, inclusive."""
    return [p.strftime("%Y-%m") for p in pd.period_range(inicio, fim, freq="M")]


# Validação (escolha de hiperparâmetros): set/2024 a ago/2025.
# Teste (resultado final, usado uma única vez): os 12 meses finais, out/2025 a set/2026.
# Set/2025 fica de fora: o resultado de set/2025 só é publicado em ~10/out, depois da
# previsão de out/2025, então usá-lo para escolher hiperparâmetros vazaria informação.
VALIDACAO = meses("2024-09", "2025-08")
TESTE = meses("2025-10", "2026-09")


def carregar_painel(caminho=PAINEL):
    """Painel completo: todas as linhas (modelo, mês), inclusive as inelegíveis."""
    painel = pd.read_csv(caminho, low_memory=False)
    for coluna in ("data_corte", "data_disponibilidade_alvo"):
        painel[coluna] = pd.to_datetime(painel[coluna])
    return painel


def dataset_modelagem(painel):
    """Linhas usadas na modelagem: modelos elegíveis com alvo publicado.

    Elegível = vendeu recentemente e tem histórico mínimo (3 meses com dados e
    300 unidades em 6 meses), regra calculada só com dados disponíveis no corte.
    """
    filtro = (painel["elegivel"] == 1) & painel[ALVO].notna()
    colunas = CONTROLE + CENARIOS["B"] + [ALVO]
    dados = painel.loc[filtro, colunas].reset_index(drop=True)
    for coluna in CATEGORICOS:
        dados[coluna] = dados[coluna].astype(str)
    return dados


def separar(dados, mes):
    """Treino e teste para prever `mes`, sem olhar o futuro.

    Treino: meses anteriores cujo resultado já estava publicado na data de corte.
    Teste: os modelos elegíveis do próprio mês.
    """
    teste = dados[dados["mes"] == mes]
    corte = teste["data_corte"].iloc[0]
    treino = dados[(dados["mes"] < mes) & (dados["data_disponibilidade_alvo"] <= corte)]
    return treino, teste
