"""Regressores adicionais para a comparação ampla (notebook 3).

Todos aprendem log(1 + unidades), como Ridge e CatBoost, e recebem o mesmo
conjunto de atributos. Três famílias de pré-processamento:
  - lineares, KNN, SVR e MLP: contagens em log, ausentes = mediana + indicador,
    padronização; marca e modelo em one-hot (o KNN usa só os numéricos);
  - árvores: marca e modelo como códigos inteiros; ausentes ficam como NaN, que
    todas as implementações usadas aceitam.
XGBoost e a rede neural (PyTorch) rodam na GPU (CUDA) quando disponível.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .dados import CATEGORICOS
from .dispositivo import DISPOSITIVO
from .modelos import CONTAGENS_PREFIXOS


def _colunas(atributos):
    categoricos = [a for a in atributos if a in CATEGORICOS]
    numericos = [a for a in atributos if a not in CATEGORICOS]
    contagens = [a for a in numericos if a.startswith(CONTAGENS_PREFIXOS) and a != "n_meses_hist_6m"]
    outros = [a for a in numericos if a not in contagens]
    return categoricos, contagens, outros


def preparo_escalado(atributos, com_categoricos=True):
    """log nas contagens, mediana + indicador, padronização e (opcional) one-hot."""
    categoricos, contagens, outros = _colunas(atributos)
    imputar = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    partes = [
        ("contagens", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                    imputar(), StandardScaler()), contagens),
        ("numericos", make_pipeline(imputar(), StandardScaler()), outros),
    ]
    if com_categoricos:
        partes.append(("categoricos", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categoricos))
    return ColumnTransformer(partes, sparse_threshold=0)


def preparo_arvores(atributos):
    """Marca e modelo viram códigos inteiros (desconhecido = -1); o resto passa direto."""
    categoricos, contagens, outros = _colunas(atributos)
    return ColumnTransformer([
        ("categoricos", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       encoded_missing_value=-1), categoricos),
        ("numericos", "passthrough", contagens + outros),
    ])


def com_log(modelo):
    return TransformedTargetRegressor(modelo, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


class MediaMovel:
    """Segunda referência ingênua: média das vendas de t-4 a t-2."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["unidades_media_3m"].to_numpy(dtype=float)


class RedeNeural(BaseEstimator, RegressorMixin):
    """MLP em PyTorch: embeddings de marca e modelo + atributos numéricos padronizados."""

    def __init__(self, atributos, ocultas=(256, 128), epocas=60, taxa=2e-3, dropout=0.1, semente=42):
        self.atributos, self.ocultas, self.epocas = atributos, ocultas, epocas
        self.taxa, self.dropout, self.semente = taxa, dropout, semente

    def _matrizes(self, X, ajustar):
        categoricos, _, _ = _colunas(self.atributos)
        numericos = [a for a in self.atributos if a not in categoricos]
        if ajustar:
            self.prep_ = preparo_escalado(numericos, com_categoricos=False).fit(X[numericos])
            self.codigos_ = {c: {v: i + 1 for i, v in enumerate(sorted(X[c].unique()))} for c in categoricos}
        num = self.prep_.transform(X[numericos]).astype(np.float32)
        cat = np.stack([X[c].map(self.codigos_[c]).fillna(0).to_numpy(np.int64) for c in categoricos], axis=1)
        return num, cat

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.manual_seed(self.semente)
        self.dispositivo_ = DISPOSITIVO
        num, cat = self._matrizes(X, ajustar=True)
        tamanhos = [len(self.codigos_[c]) + 1 for c in self.codigos_]
        dims = [min(16, (t + 1) // 2) for t in tamanhos]

        class Rede(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb = nn.ModuleList([nn.Embedding(t, d) for t, d in zip(tamanhos, dims)])
                camadas, entrada = [], num.shape[1] + sum(dims)
                for h in self.ocultas:
                    camadas += [nn.Linear(entrada, h), nn.ReLU(), nn.Dropout(self.dropout)]
                    entrada = h
                s.corpo = nn.Sequential(*camadas, nn.Linear(entrada, 1))

            def forward(s, xn, xc):
                e = [m(xc[:, i]) for i, m in enumerate(s.emb)]
                return s.corpo(torch.cat([xn, *e], dim=1)).squeeze(1)

        self.rede_ = Rede().to(self.dispositivo_)
        xn = torch.tensor(num, device=self.dispositivo_)
        xc = torch.tensor(cat, device=self.dispositivo_)
        alvo = torch.tensor(np.log1p(np.asarray(y, dtype=np.float32)), device=self.dispositivo_)
        otimizador = torch.optim.AdamW(self.rede_.parameters(), lr=self.taxa, weight_decay=1e-4)
        agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=self.epocas)
        gerador = torch.Generator(device="cpu").manual_seed(self.semente)
        self.rede_.train()
        for _ in range(self.epocas):
            ordem = torch.randperm(len(alvo), generator=gerador).to(self.dispositivo_)
            for i in range(0, len(alvo), 512):
                lote = ordem[i:i + 512]
                otimizador.zero_grad()
                perda = nn.functional.mse_loss(self.rede_(xn[lote], xc[lote]), alvo[lote])
                perda.backward()
                otimizador.step()
            agenda.step()
        return self

    def predict(self, X):
        import torch
        num, cat = self._matrizes(X, ajustar=False)
        self.rede_.eval()
        with torch.no_grad():
            saida = self.rede_(torch.tensor(num, device=self.dispositivo_),
                               torch.tensor(cat, device=self.dispositivo_)).cpu().numpy()
        return np.expm1(np.clip(saida, 0, 12))


def criar(familia, atributos, **p):
    """Fábrica dos regressores adicionais. `p` são os hiperparâmetros da grade."""
    if familia == "Média 3 meses":
        return MediaMovel()
    if familia == "Regressão linear":
        return com_log(make_pipeline(preparo_escalado(atributos), LinearRegression()))
    if familia == "Lasso":
        return com_log(make_pipeline(preparo_escalado(atributos), Lasso(alpha=p["alpha"], max_iter=5000)))
    if familia == "ElasticNet":
        return com_log(make_pipeline(preparo_escalado(atributos),
                                     ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=5000)))
    if familia == "KNN":
        numericos = [a for a in atributos if a not in CATEGORICOS]
        return com_log(make_pipeline(preparo_escalado(numericos, com_categoricos=False),
                                     KNeighborsRegressor(n_neighbors=p["k"], weights="distance")))
    if familia == "SVR":
        return com_log(make_pipeline(preparo_escalado(atributos),
                                     SVR(C=p["C"], epsilon=0.05, gamma="scale", cache_size=2000)))
    if familia == "Árvore de decisão":
        return com_log(make_pipeline(preparo_arvores(atributos),
                                     DecisionTreeRegressor(max_depth=p["profundidade"], min_samples_leaf=p["folha"],
                                                           random_state=42)))
    if familia == "Random Forest":
        return com_log(make_pipeline(preparo_arvores(atributos), RandomForestRegressor(
            n_estimators=300, max_features=p["max_features"], min_samples_leaf=p["folha"], n_jobs=4, random_state=42)))
    if familia == "Extra Trees":
        return com_log(make_pipeline(preparo_arvores(atributos), ExtraTreesRegressor(
            n_estimators=300, max_features=p["max_features"], min_samples_leaf=p["folha"], n_jobs=4, random_state=42)))
    if familia == "HistGradientBoosting":
        return com_log(make_pipeline(preparo_arvores(atributos), HistGradientBoostingRegressor(
            learning_rate=p["taxa"], max_leaf_nodes=p["folhas"], max_iter=600, random_state=42)))
    if familia == "XGBoost":
        from xgboost import XGBRegressor
        return com_log(make_pipeline(preparo_arvores(atributos), XGBRegressor(
            n_estimators=600, learning_rate=p["taxa"], max_depth=p["profundidade"], subsample=0.85,
            colsample_bytree=0.85, tree_method="hist", device=DISPOSITIVO, random_state=42)))
    if familia == "LightGBM":
        from lightgbm import LGBMRegressor
        return com_log(make_pipeline(preparo_arvores(atributos), LGBMRegressor(
            n_estimators=600, learning_rate=p["taxa"], num_leaves=p["folhas"], subsample=0.85, subsample_freq=1,
            colsample_bytree=0.85, n_jobs=4, random_state=42, verbose=-1)))
    if familia == "Rede neural (MLP)":
        return RedeNeural(atributos, ocultas=tuple(p["ocultas"]), epocas=p["epocas"])
    raise ValueError(familia)


GRADES = {
    "Média 3 meses": [{}],
    "Regressão linear": [{}],
    "Lasso": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2)],
    "ElasticNet": [{"alpha": a, "l1_ratio": 0.5} for a in (1e-4, 1e-3, 1e-2)],
    "KNN": [{"k": k} for k in (10, 25, 50)],
    "SVR": [{"C": c} for c in (1, 3)],
    "Árvore de decisão": [{"profundidade": d, "folha": 20} for d in (6, 10, 14)],
    "Random Forest": [{"max_features": m, "folha": f} for m in (0.33, 0.6) for f in (1, 5)],
    "Extra Trees": [{"max_features": m, "folha": f} for m in (0.33, 0.6) for f in (1, 5)],
    "HistGradientBoosting": [{"taxa": t, "folhas": l} for t in (0.03, 0.1) for l in (31, 63)],
    "XGBoost": [{"taxa": t, "profundidade": d} for t in (0.03, 0.1) for d in (6, 8)],
    "LightGBM": [{"taxa": t, "folhas": l} for t in (0.03, 0.1) for l in (31, 63)],
    "Rede neural (MLP)": [{"ocultas": o, "epocas": 60} for o in ((128, 64), (256, 128))],
}

# Famílias que usam a GPU rodam em sequência para não disputar a memória da placa.
GPU = {"XGBoost", "Rede neural (MLP)"}
