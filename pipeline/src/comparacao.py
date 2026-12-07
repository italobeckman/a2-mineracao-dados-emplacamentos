"""Comparação ampla de regressores (cenário B, mesmo protocolo do experimento principal).

Para cada família: grade de hiperparâmetros avaliada na validação (set/2024 a ago/2025,
janela expansível), escolha pelo menor WMAPE e uma única avaliação no teste
(out/2025 a set/2026). Ridge, CatBoost e Último valor vêm de `src.experimento`.

Uso:  python -m src.comparacao          (a partir da pasta pipeline/; rode antes src.experimento)
"""

import json
import time
import warnings

import pandas as pd
from joblib import Parallel, delayed

from .dados import ALVO, CENARIOS, RESULTADOS, TESTE, VALIDACAO, carregar_painel, dataset_modelagem, separar
from .experimento import faixa_volume, volume_no_corte
from .metricas import resumo
from .modelos_extras import GPU, GRADES, criar

CENARIO = "B"
PARALELO = {"SVR": 16}          # SVR é lento e usa 1 núcleo: mais processos
PARALELO_GPU = 3                # processos simultâneos na GPU


def prever_mes(dados, mes, familia, params):
    warnings.filterwarnings("ignore")
    treino, teste = separar(dados, mes)
    atributos = CENARIOS[CENARIO]
    inicio = time.time()
    modelo = criar(familia, atributos, **params).fit(treino[atributos], treino[ALVO].to_numpy(float))
    saida = teste[["mes", "marca", "modelo_base", ALVO]].copy()
    saida["previsto"] = modelo.predict(teste[atributos])
    saida["familia"], saida["cenario"], saida["params"] = familia, CENARIO, json.dumps(params)
    saida["segundos_treino"] = time.time() - inicio
    return saida


def rodar(dados, meses, tarefas):
    """Agrupa as tarefas por tipo de paralelismo (CPU, SVR, GPU)."""
    lotes = []
    grupos = {}
    for familia, params in tarefas:
        n = PARALELO_GPU if familia in GPU else PARALELO.get(familia, 8)
        grupos.setdefault(n, []).append((familia, params))
    for n, lista in grupos.items():
        lotes += Parallel(n_jobs=n)(delayed(prever_mes)(dados, mes, f, p) for f, p in lista for mes in meses)
    return pd.concat(lotes, ignore_index=True)


def main():
    inicio = time.time()
    dados = dataset_modelagem(carregar_painel())

    # 1. Validação de todas as famílias adicionais.
    tarefas = [(f, p) for f, grade in GRADES.items() for p in grade]
    validacao = rodar(dados, VALIDACAO, tarefas)
    tabela = resumo(validacao, ["familia", "params"]).sort_values("WMAPE_%")
    tempos = validacao.groupby(["familia", "params", "mes"])["segundos_treino"].first().groupby(["familia", "params"]).mean()
    tabela = tabela.merge(tempos.rename("segundos_por_treino").reset_index(), on=["familia", "params"])
    tabela.to_csv(RESULTADOS / "comparacao_validacao.csv", index=False)
    print(tabela.to_string(index=False), f"\n({time.time() - inicio:.0f}s)", flush=True)

    # 2. Melhor configuração de cada família -> teste.
    escolhidos = tabela.groupby("familia", sort=False).head(1)
    finais = [(r.familia, json.loads(r.params)) for r in escolhidos.itertuples()]
    teste = rodar(dados, TESTE, finais)

    # 3. Junta com Último valor, Ridge B e CatBoost B do experimento principal.
    principal = pd.read_csv(RESULTADOS / "previsoes_teste.csv")
    principal = principal[(principal["familia"] == "Último valor") | (principal["cenario"] == CENARIO)]
    val_principal = pd.read_csv(RESULTADOS / "validacao.csv")
    val_principal = val_principal[(val_principal["familia"] == "Último valor") | (val_principal["cenario"] == CENARIO)]
    val_principal = val_principal.groupby("familia", sort=False).head(1)

    todos = pd.concat([teste, principal[teste.columns.intersection(principal.columns)]], ignore_index=True)
    todos["faixa_volume"] = faixa_volume(volume_no_corte(todos, dados))
    todos.to_csv(RESULTADOS / "comparacao_previsoes_teste.csv", index=False)

    metricas = resumo(todos, "familia")
    val = pd.concat([escolhidos[["familia", "params", "WMAPE_%", "segundos_por_treino"]],
                     val_principal[["familia", "params", "WMAPE_%"]]], ignore_index=True)
    metricas = metricas.merge(val.rename(columns={"WMAPE_%": "WMAPE_validacao_%"}), on="familia")
    metricas = metricas.sort_values("WMAPE_%")
    metricas.to_csv(RESULTADOS / "comparacao_teste.csv", index=False)
    print(metricas.to_string(index=False), f"\nConcluído em {time.time() - inicio:.0f}s")


if __name__ == "__main__":
    main()
