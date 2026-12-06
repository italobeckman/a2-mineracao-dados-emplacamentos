"""Modelos de regressão: referência (último valor), Ridge e CatBoost.

Os dois regressores aprendem log(1 + unidades). As vendas variam de poucas unidades
a mais de 30 mil por mês; no log, um erro de 10% pesa igual para modelos grandes e
pequenos, e a previsão volta para unidades com exp(x) - 1.
"""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .dados import CATEGORICOS

# Atributos de contagem (vendas e totais) recebem log no Ridge, que é linear.
CONTAGENS_PREFIXOS = ("unidades_", "mercado_total_")


class UltimoValor:
    """Referência ingênua: repete o último volume publicado do modelo."""

    nome = "Último valor"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["unidades_ultimo_disponivel"].to_numpy(dtype=float)


def criar_ridge(atributos, alpha):
    """Regressão linear com penalidade L2 (Ridge).

    Pré-processamento:
      - contagens: log(1 + x);
      - numéricos: valores ausentes preenchidos com a mediana do treino + indicador
        de ausência; depois padronização (média 0, desvio 1);
      - marca e modelo: one-hot encoding (modelos novos no teste viram zeros).
    """
    categoricos = [a for a in atributos if a in CATEGORICOS]
    numericos = [a for a in atributos if a not in CATEGORICOS]
    contagens = [a for a in numericos if a.startswith(CONTAGENS_PREFIXOS) and a != "n_meses_hist_6m"]
    outros = [a for a in numericos if a not in contagens]
    imputar = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    preparo = ColumnTransformer([
        ("contagens", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                    imputar(), StandardScaler()), contagens),
        ("numericos", make_pipeline(imputar(), StandardScaler()), outros),
        ("categoricos", OneHotEncoder(handle_unknown="ignore"), categoricos),
    ])
    modelo = make_pipeline(preparo, Ridge(alpha=alpha))
    return TransformedTargetRegressor(modelo, func=np.log1p, inverse_func=np.expm1)


class CatBoost:
    """Gradient boosting de árvores (CatBoost) com alvo em log.

    Trata marca e modelo como categóricos de forma nativa e aceita valores
    ausentes (por exemplo, renda antes de 2015) sem imputação.
    """

    def __init__(self, atributos, profundidade=6, taxa=0.05, arvores=600, semente=42, threads=-1, **extras):
        self.atributos = atributos
        self.modelo = CatBoostRegressor(
            depth=profundidade, learning_rate=taxa, iterations=arvores, loss_function="RMSE",
            random_seed=semente, verbose=False, allow_writing_files=False, thread_count=threads, **extras,
        )

    def fit(self, X, y):
        categoricos = [a for a in self.atributos if a in CATEGORICOS]
        self.modelo.fit(X[self.atributos], np.log1p(y), cat_features=categoricos)
        return self

    def predict(self, X):
        return np.expm1(self.modelo.predict(X[self.atributos])).clip(0)

    def importancias(self):
        return dict(zip(self.atributos, self.modelo.get_feature_importance()))
