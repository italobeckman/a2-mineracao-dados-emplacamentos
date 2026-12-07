"""Experimento completo: validação, escolha de hiperparâmetros, teste e importâncias.

Esquema de avaliação (janela expansível, mês a mês):
  para cada mês-alvo M
    treino = todos os meses anteriores cujo resultado já estava publicado no corte de M
    previsão = modelos elegíveis de M
Assim cada previsão é feita como se estivéssemos no último dia do mês anterior a M.

Uso:  python -m src.experimento        (a partir da pasta pipeline/)
"""

import json
import time

import pandas as pd
from joblib import Parallel, delayed

from .dados import ALVO, CENARIOS, RESULTADOS, TESTE, VALIDACAO, carregar_painel, dataset_modelagem, separar
from .metricas import resumo
from .modelos import CatBoost, UltimoValor, criar_ridge

# Hiperparâmetros testados na validação.
GRADE_RIDGE = [{"alpha": a} for a in (0.1, 1, 10, 100, 1000)]
GRADE_CATBOOST = [{"profundidade": d, "taxa": t, "arvores": 600}
                  for d in (4, 6, 8) for t in (0.03, 0.1)]


def construir(familia, cenario, params, threads=4):
    atributos = CENARIOS[cenario]
    if familia == "Último valor":
        return UltimoValor()
    if familia == "Ridge":
        return criar_ridge(atributos, **params)
    return CatBoost(atributos, threads=threads, **params)


def prever_mes(dados, mes, familia, cenario, params):
    """Treina com o passado disponível e prevê os modelos de um mês."""
    treino, teste = separar(dados, mes)
    atributos = CENARIOS[cenario]
    modelo = construir(familia, cenario, params)
    modelo.fit(treino[atributos], treino[ALVO].to_numpy(float))
    saida = teste[["mes", "marca", "modelo_base", ALVO]].copy()
    saida["previsto"] = modelo.predict(teste[atributos])
    saida["familia"], saida["cenario"], saida["params"] = familia, cenario, json.dumps(params)
    saida["linhas_treino"] = len(treino)
    return saida


def rodar(dados, meses, tarefas, n_jobs=8):
    """Executa todas as combinações (tarefa x mês) em paralelo."""
    lotes = Parallel(n_jobs=n_jobs)(
        delayed(prever_mes)(dados, mes, f, c, p) for (f, c, p) in tarefas for mes in meses
    )
    return pd.concat(lotes, ignore_index=True)


def faixa_volume(unidades):
    """Faixa de porte a partir de um volume mensal (use `volume_no_corte`, nunca o alvo)."""
    return pd.cut(unidades, [0, 300, 1000, 3000, 10000, float("inf")],
                  labels=["até 300", "301–1.000", "1.001–3.000", "3.001–10.000", "acima de 10.000"])


def volume_no_corte(previsoes, dados):
    """Média mensal de t-7 a t-2 conhecida no corte de cada linha (`unidades_media_6m`).

    Agrupar o erro pelo próprio valor real do mês cria um viés artificial: as linhas de venda
    alta caem nas faixas de cima e parecem subestimadas, as de venda baixa parecem
    superestimadas. A faixa usa só o que se sabia no corte.
    """
    chave = ["mes", "marca", "modelo_base"]
    ref = dados[chave + ["unidades_media_6m"]].astype({"marca": str, "modelo_base": str})
    junto = previsoes[chave].astype({"marca": str, "modelo_base": str}).merge(ref, on=chave, how="left")
    if junto["unidades_media_6m"].isna().any():
        raise ValueError("Linhas de previsão sem unidades_media_6m no dataset.")
    return junto["unidades_media_6m"].to_numpy()


def main():
    inicio = time.time()
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    dados = dataset_modelagem(carregar_painel())
    print(f"Dataset: {len(dados)} registros, {dados['mes'].nunique()} meses")

    # 1. Validação: todas as combinações de hiperparâmetros, cenários A e B.
    tarefas = [("Último valor", "A", {})]
    tarefas += [("Ridge", c, p) for c in CENARIOS for p in GRADE_RIDGE]
    tarefas += [("CatBoost", c, p) for c in CENARIOS for p in GRADE_CATBOOST]
    validacao = rodar(dados, VALIDACAO, tarefas)
    validacao.to_csv(RESULTADOS / "previsoes_validacao.csv", index=False)
    tabela_val = resumo(validacao, ["familia", "cenario", "params"]).sort_values("WMAPE_%")
    tabela_val.to_csv(RESULTADOS / "validacao.csv", index=False)
    print(tabela_val.to_string(index=False))

    # 2. Escolha: menor WMAPE na validação, por família e cenário.
    escolhas = (tabela_val[tabela_val["familia"] != "Último valor"]
                .groupby(["familia", "cenario"], sort=False).head(1))
    finais = [("Último valor", "A", {})]
    finais += [(r.familia, r.cenario, json.loads(r.params)) for r in escolhas.itertuples()]
    print("Escolhidos:", finais, f"({time.time() - inicio:.0f}s)")

    # 3. Teste: os 12 meses finais, usados uma única vez com os modelos escolhidos.
    teste = rodar(dados, TESTE, finais)
    teste["faixa_volume"] = faixa_volume(volume_no_corte(teste, dados))
    teste.to_csv(RESULTADOS / "previsoes_teste.csv", index=False)
    resumo(teste, ["familia", "cenario"]).to_csv(RESULTADOS / "metricas_teste.csv", index=False)
    resumo(teste, ["familia", "cenario", "mes"]).to_csv(RESULTADOS / "metricas_teste_por_mes.csv", index=False)
    resumo(teste, ["familia", "cenario", "faixa_volume"]).to_csv(
        RESULTADOS / "metricas_teste_por_volume.csv", index=False)
    print(resumo(teste, ["familia", "cenario"]).to_string(index=False))

    # 4. Interpretação: CatBoost do cenário B treinado com todo o histórico até set/2026.
    params_b = next(p for f, c, p in finais if f == "CatBoost" and c == "B")
    final = CatBoost(CENARIOS["B"], threads=-1, **params_b).fit(dados, dados[ALVO].to_numpy(float))
    importancias = (pd.Series(final.importancias(), name="importancia").rename_axis("atributo")
                    .sort_values(ascending=False).reset_index())
    importancias.to_csv(RESULTADOS / "importancias_catboost_B.csv", index=False)

    with open(RESULTADOS / "escolhas.json", "w", encoding="utf-8") as arquivo:
        json.dump({"validacao": VALIDACAO, "teste": TESTE, "escolhidos": finais,
                   "registros": len(dados), "tempo_s": round(time.time() - inicio)},
                  arquivo, ensure_ascii=False, indent=2)
    print(f"Concluído em {time.time() - inicio:.0f}s")


if __name__ == "__main__":
    main()
