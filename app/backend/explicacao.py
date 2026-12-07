"""Peso de cada atributo na previsão (valores SHAP) para o Ensemble do app.

Os três modelos do `VotingRegressor` (CatBoost, LightGBM e XGBoost) foram treinados
com o alvo em log1p. Cada um calcula valores SHAP exatos (TreeSHAP nativo da
biblioteca, sem instalar o pacote `shap`) na escala do log:

    log1p(previsão_k) = base_k + soma_j(phi_kj)

O app usa a média dos três: base = média(base_k) e phi_j = média_k(phi_kj).
Na escala de unidades, cada atributo multiplica a previsão por exp(phi_j); por isso
o efeito é mostrado em porcentagem: (exp(phi_j) − 1) × 100.

Observação: o `VotingRegressor` faz a média das previsões em unidades, e a
decomposição explica a média em log (média geométrica). As duas ficam próximas; a
diferença é devolvida em `previsao_explicada` para conferência.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _nomes_saida(preparo) -> list[str]:
    """Ordem das colunas depois do ColumnTransformer (categóricas, depois numéricas)."""
    nomes: list[str] = []
    for nome, _transf, colunas in preparo.transformers_:
        if nome == "remainder":
            continue
        nomes.extend(list(colunas))
    return nomes


def _shap_catboost(est, X: pd.DataFrame, atributos: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from catboost import Pool

    reg = est.regressor_
    cats = [atributos[i] for i in reg.get_cat_feature_indices()]
    pool = Pool(X[atributos], cat_features=cats)
    # thread_count=1: com todas as threads o CatBoost aloca ~100 MB a mais de RAM (medido em
    # 32 núcleos); com 1 thread são ~36 MB, mesmo resultado e mesmo tempo (~0,2 s por linha).
    threads = 1 if len(X) <= 50 else -1
    valores = np.asarray(
        reg.get_feature_importance(pool, type="ShapValues", thread_count=threads), dtype=float
    )
    return valores[:, :-1], valores[:, -1]


def _shap_pipeline(est, X: pd.DataFrame, atributos: list[str]) -> tuple[np.ndarray, np.ndarray]:
    pipe = est.regressor_
    preparo, modelo = pipe[0], pipe[-1]
    Xt = np.asarray(preparo.transform(X[atributos]), dtype=float)
    nomes = _nomes_saida(preparo)

    nome_classe = type(modelo).__name__
    if nome_classe.startswith("LGBM"):
        valores = np.asarray(modelo.predict(Xt, pred_contrib=True), dtype=float)
    elif nome_classe.startswith("XGB"):
        import xgboost

        valores = np.asarray(
            modelo.get_booster().predict(xgboost.DMatrix(Xt), pred_contribs=True), dtype=float
        )
    else:  # pragma: no cover - só os três boosters do ensemble são suportados
        raise TypeError(f"Modelo sem SHAP nativo: {nome_classe}")

    phi_t, base = valores[:, :-1], valores[:, -1]
    # Reordena para a ordem original de `atributos`
    indice = {nome: i for i, nome in enumerate(nomes)}
    phi = np.column_stack([phi_t[:, indice[a]] for a in atributos])
    return phi, base


def shap_ensemble(modelo, X: pd.DataFrame, atributos: list[str]) -> dict[str, Any]:
    """SHAP médio dos três modelos do ensemble, na escala log1p.

    Retorna `phi` (n × atributos), `base` (n,) e, por modelo, a checagem
    `base + soma(phi) ≈ log1p(previsão)`.
    """
    phis, bases, erros = [], [], {}
    for nome, est in zip(modelo.named_estimators_.keys(), modelo.estimators_):
        if type(est.regressor_).__name__.startswith("CatBoost"):
            phi, base = _shap_catboost(est, X, atributos)
        else:
            phi, base = _shap_pipeline(est, X, atributos)
        log_prev = np.log1p(np.clip(np.asarray(est.predict(X[atributos]), dtype=float), 0.0, None))
        erros[nome] = float(np.max(np.abs(base + phi.sum(axis=1) - log_prev)))
        phis.append(phi)
        bases.append(base)
    return {
        "phi": np.mean(phis, axis=0),
        "base": np.mean(bases, axis=0),
        "erro_reconstrucao_log": erros,
    }


def explicar_linha(modelo, entrada: pd.DataFrame, atributos: list[str]) -> dict[str, Any]:
    """Contribuição de cada atributo para uma única previsão."""
    res = shap_ensemble(modelo, entrada, atributos)
    phi = res["phi"][0]
    base = float(res["base"][0])
    contribuicoes = [
        {
            "atributo": a,
            "phi_log": round(float(p), 5),
            "efeito_pct": round(float(np.expm1(p) * 100.0), 2),
        }
        for a, p in zip(atributos, phi)
    ]
    contribuicoes.sort(key=lambda c: abs(c["phi_log"]), reverse=True)
    return {
        "ponto_de_partida": round(float(np.expm1(base)), 1),
        "previsao_explicada": round(float(np.expm1(base + phi.sum())), 1),
        "contribuicoes": contribuicoes,
    }
