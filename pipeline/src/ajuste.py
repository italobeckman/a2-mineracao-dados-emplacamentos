"""Ajuste fino de hiperparâmetros com Optuna (busca bayesiana, amostrador TPE).

O objetivo de cada tentativa é o WMAPE na validação (set/2024 a ago/2025), com a
mesma janela expansível do resto do trabalho: 12 treinos por tentativa, um por mês.
O teste (out/2025 a set/2026) só é usado no fim, uma vez, com o melhor conjunto
de cada modelo. Também avalia um ensemble (média simples dos modelos ajustados).

Uso:  python -m src.ajuste [familia ...] [--final]   (a partir da pasta pipeline/)
      sem argumentos: ajusta todas as famílias e avalia no teste.
"""

import json
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed

from .dados import ALVO, CENARIOS, RESULTADOS, TESTE, VALIDACAO, carregar_painel, dataset_modelagem, separar
from .dispositivo import DISPOSITIVO
from .experimento import faixa_volume, volume_no_corte
from .metricas import resumo, wmape
from .modelos import CatBoost
from .modelos_extras import com_log, preparo_arvores

ATRIBUTOS = CENARIOS["B"]


def catboost(p):
    return CatBoost(ATRIBUTOS, profundidade=p["depth"], taxa=p["learning_rate"], arvores=p["iterations"],
                    threads=2, l2_leaf_reg=p["l2_leaf_reg"], random_strength=p["random_strength"],
                    bagging_temperature=p["bagging_temperature"])


def lightgbm(p):
    from lightgbm import LGBMRegressor
    return com_log(_arvores(LGBMRegressor(n_jobs=2, random_state=42, verbose=-1, subsample_freq=1, **p)))


def xgboost(p):
    from xgboost import XGBRegressor
    return com_log(_arvores(XGBRegressor(tree_method="hist", device=DISPOSITIVO, random_state=42, **p)))


def random_forest(p):
    from sklearn.ensemble import RandomForestRegressor
    return com_log(_arvores(RandomForestRegressor(n_estimators=400, n_jobs=2, random_state=42, **p)))


def _arvores(modelo):
    from sklearn.pipeline import make_pipeline
    return make_pipeline(preparo_arvores(ATRIBUTOS), modelo)


# Espaços de busca: (construtor, função que sorteia os hiperparâmetros, tentativas, processos em paralelo)
ESPACOS = {
    "CatBoost": (catboost, lambda t: {
        "depth": t.suggest_int("depth", 4, 9),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "iterations": t.suggest_int("iterations", 300, 1200, step=100),
        "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
        "random_strength": t.suggest_float("random_strength", 0, 2),
        "bagging_temperature": t.suggest_float("bagging_temperature", 0, 1),
    }, 30, 12),
    "LightGBM": (lightgbm, lambda t: {
        "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "n_estimators": t.suggest_int("n_estimators", 200, 1500, step=100),
        "min_child_samples": t.suggest_int("min_child_samples", 5, 100, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }, 50, 12),
    "XGBoost": (xgboost, lambda t: {
        "max_depth": t.suggest_int("max_depth", 3, 10),
        "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "n_estimators": t.suggest_int("n_estimators", 200, 1500, step=100),
        "min_child_weight": t.suggest_float("min_child_weight", 1, 50, log=True),
        "subsample": t.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }, 40, 4),
    "Random Forest": (random_forest, lambda t: {
        "max_features": t.suggest_float("max_features", 0.2, 1.0),
        "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 30, log=True),
        "max_depth": t.suggest_categorical("max_depth", [None, 12, 20, 30]),
    }, 25, 12),
}


def prever_mes(dados, mes, familia, params):
    warnings.filterwarnings("ignore")
    treino, teste = separar(dados, mes)
    modelo = ESPACOS[familia][0](params).fit(treino[ATRIBUTOS], treino[ALVO].to_numpy(float))
    saida = teste[["mes", "marca", "modelo_base", ALVO]].copy()
    saida["previsto"] = modelo.predict(teste[ATRIBUTOS])
    return saida


def prever(dados, meses, familia, params):
    n = ESPACOS[familia][3]
    partes = Parallel(n_jobs=n)(delayed(prever_mes)(dados, m, familia, params) for m in meses)
    saida = pd.concat(partes, ignore_index=True)
    saida["familia"] = familia + " (Optuna)"
    return saida


def ajustar(dados, familia):
    _, sortear, tentativas, _ = ESPACOS[familia]

    def objetivo(trial):
        p = prever(dados, VALIDACAO, familia, sortear(trial))
        return wmape(p[ALVO].to_numpy(float), p["previsto"].to_numpy(float))

    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    inicio = time.time()
    estudo.optimize(objetivo, n_trials=tentativas)
    historico = estudo.trials_dataframe()
    historico.insert(0, "familia", familia)
    historico.to_csv(RESULTADOS / f"ajuste_tentativas_{familia.replace(' ', '_')}.csv", index=False)
    print(f"{familia}: melhor WMAPE na validação {estudo.best_value:.2f}% em {tentativas} tentativas "
          f"({time.time() - inicio:.0f}s) {estudo.best_params}", flush=True)
    return estudo.best_params, estudo.best_value


def arquivo_melhor(familia):
    return RESULTADOS / f"ajuste_melhor_{familia.replace(' ', '_')}.json"


def main(familias):
    """Ajusta as famílias pedidas; com --final, só junta os melhores e avalia no teste.

    As famílias podem rodar em processos separados ao mesmo tempo (ex.: XGBoost na GPU
    enquanto CatBoost, LightGBM e Random Forest usam a CPU); cada uma grava seu arquivo.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"Dispositivo detectado: {DISPOSITIVO}", flush=True)
    dados = dataset_modelagem(carregar_painel())
    final = "--final" in familias
    for familia in [f for f in familias if f != "--final"]:
        params, valor = ajustar(dados, familia)
        arquivo_melhor(familia).write_text(json.dumps({"params": params, "wmape_validacao": valor},
                                                      ensure_ascii=False, indent=2))
    if not final:
        return
    melhores = {f: json.loads(arquivo_melhor(f).read_text()) for f in ESPACOS if arquivo_melhor(f).exists()}

    # Previsões de validação e teste com os melhores hiperparâmetros de cada família.
    val, tes = [], []
    for familia, info in melhores.items():
        val.append(prever(dados, VALIDACAO, familia, info["params"]))
        tes.append(prever(dados, TESTE, familia, info["params"]))
    val, tes = pd.concat(val, ignore_index=True), pd.concat(tes, ignore_index=True)

    # Ensemble: média simples das previsões dos modelos de boosting ajustados.
    def ensemble(tabela, membros):
        chave = ["mes", "marca", "modelo_base", ALVO]
        sub = tabela[tabela["familia"].isin([m + " (Optuna)" for m in membros])]
        media = sub.groupby(chave, as_index=False)["previsto"].mean()
        media["familia"] = "Ensemble (" + " + ".join(membros) + ")"
        return media

    membros = [f for f in ("CatBoost", "LightGBM", "XGBoost") if f in melhores]
    if len(membros) > 1:
        val = pd.concat([val, ensemble(val, membros)], ignore_index=True)
        tes = pd.concat([tes, ensemble(tes, membros)], ignore_index=True)

    tes["faixa_volume"] = faixa_volume(volume_no_corte(tes, dados))
    val.to_csv(RESULTADOS / "ajuste_previsoes_validacao.csv", index=False)
    tes.to_csv(RESULTADOS / "ajuste_previsoes_teste.csv", index=False)
    tabela = resumo(tes, "familia").merge(
        resumo(val, "familia")[["familia", "WMAPE_%"]].rename(columns={"WMAPE_%": "WMAPE_validacao_%"}), on="familia")
    tabela.sort_values("WMAPE_validacao_%").to_csv(RESULTADOS / "ajuste_teste.csv", index=False)
    print(tabela.sort_values("WMAPE_validacao_%").to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or [*ESPACOS, "--final"])
