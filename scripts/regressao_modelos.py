"""Regressores e execução de treinos expansivos com datas de disponibilidade."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial

from catboost import CatBoostRegressor
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Configuracao:
    familia: str
    alvo: str
    peso: float = 0.0
    alpha: float = 10.0
    profundidade: int = 6
    taxa: float = 0.06
    l2: float = 8.0
    arvores: int = 280

    @property
    def codigo(self):
        sufixo = f"a{self.alpha:g}" if self.familia == "ridge" else (
            f"d{self.profundidade}-lr{self.taxa:g}-l2{self.l2:g}-n{self.arvores}"
        )
        return f"{self.familia}-{self.alvo}-p{self.peso:g}-{sufixo}"


PADROES = {familia: Configuracao(familia, "variacao_log") for familia in ("ridge", "catboost")}


def grade(perfil, nivel):
    alvos = ("nivel", "raiz", "log", "variacao_log")
    alphas = (0.1, 1, 10, 100, 1000)
    pesos = (0.0, 0.35) if nivel == "modelo" else (0.0,)
    ridge = [Configuracao("ridge", alvo, peso, alpha=alpha)
             for alvo in alvos for peso in pesos for alpha in alphas]
    estruturas = [
        ("variacao_log", 0.0, 4, 0.08, 4), ("variacao_log", 0.0, 6, 0.06, 8),
        ("variacao_log", 0.35, 5, 0.07, 4), ("variacao_log", 0.35, 7, 0.045, 12),
        ("variacao_log", 0.65, 6, 0.06, 8), ("variacao_log", 0.0, 8, 0.04, 16),
        ("raiz", 0.0, 4, 0.08, 4), ("raiz", 0.0, 6, 0.06, 8), ("raiz", 0.35, 7, 0.045, 12),
        ("nivel", 0.0, 4, 0.08, 4), ("nivel", 0.0, 6, 0.06, 8),
        ("log", 0.0, 4, 0.08, 4), ("log", 0.35, 6, 0.06, 8),
    ]
    if nivel != "modelo":
        estruturas = [(a, 0.0, d, taxa, l2) for a, p, d, taxa, l2 in estruturas if p == 0.0]
        estruturas += [(a, 0.0, 2, 0.06, 4) for a in alvos]
    if perfil == "rapido":
        ridge = [c for c in ridge if c.alpha in (1, 10, 100) and c.peso == 0]
        estruturas = estruturas[:2] + estruturas[-2:]
    arvores = (100,) if perfil == "rapido" else (120, 280, 480)
    catboost = [Configuracao("catboost", alvo, peso, profundidade=profundidade, taxa=taxa, l2=l2, arvores=n)
                for alvo, peso, profundidade, taxa, l2 in estruturas for n in arvores]
    return list(dict.fromkeys([*PADROES.values(), *ridge, *catboost]))


def dados_alvo(y, ultimo, transformacao):
    if transformacao == "nivel":
        return y
    if transformacao == "raiz":
        return np.sqrt(y)
    if transformacao == "log":
        return np.log1p(y)
    return np.log1p(y) - np.log1p(ultimo)


def recuperar_unidades(previsao, ultimo, transformacao):
    if transformacao == "nivel":
        return previsao.clip(0)
    if transformacao == "raiz":
        return previsao.clip(0) ** 2
    if transformacao == "variacao_log":
        previsao = previsao + np.log1p(ultimo)
    return np.expm1(previsao.clip(0, np.log1p(1e9)))


def pesos_treino(ultimo, expoente):
    if expoente == 0:
        return None
    pesos = (1 + ultimo) ** expoente
    return pesos / pesos.mean()


def preparar_atributos(treino, teste, atributos):
    numericos = [a for a in atributos if a != "mes_do_ano" and pd.api.types.is_numeric_dtype(treino[a])]
    categorias = [a for a in atributos if a not in numericos]
    treino, teste = treino[atributos].copy(), teste[atributos].copy()
    for tabela in (treino, teste):
        tabela[numericos] = tabela[numericos].astype(float)
        for nome in categorias:
            tabela[nome] = tabela[nome].astype("object").where(tabela[nome].notna(), "__AUSENTE__").map(str)
    return treino, teste, numericos, categorias


def matrizes_ridge(treino, teste, numericos, categorias):
    treino, teste = treino.copy(), teste.copy()
    contagens = [a for a in numericos if (a.startswith(("unidades_", "mercado_total_", "total_mercado", "ref_"))
                                          or a == "mercado_publicado") and treino[a].dropna().ge(0).all()]
    for tabela in (treino, teste):
        for nome in contagens:
            tabela[nome] = np.log1p(tabela[nome].where(tabela[nome] >= 0))
    preparar = ColumnTransformer([
        ("numericos", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                    StandardScaler()), numericos),
        ("categorias", OneHotEncoder(handle_unknown="ignore"), categorias),
    ], sparse_threshold=1.0)
    return preparar.fit_transform(treino), preparar.transform(teste)


def treinar_lote(treino, teste, atributos, configuracoes, semente, threads):
    x, z, nums, cats = preparar_atributos(treino, teste, atributos)
    y = treino["unidades"].to_numpy()
    ultimo_treino = treino["ref_ultimo"].to_numpy()
    ultimo_teste = teste["ref_ultimo"].to_numpy()
    previsoes = {}
    variantes_ridge = [c for c in configuracoes if c.familia == "ridge"]
    transformar = partial(dados_alvo, y, ultimo_treino)
    if variantes_ridge:
        xr, zr = matrizes_ridge(x, z, nums, cats)
        for c in variantes_ridge:
            modelo = Ridge(alpha=c.alpha, solver="lsqr", tol=1e-5)
            modelo.fit(xr, transformar(c.alvo), sample_weight=pesos_treino(ultimo_treino, c.peso))
            previsoes[c] = recuperar_unidades(modelo.predict(zr), ultimo_teste, c.alvo)
    grupos_catboost = defaultdict(list)
    for c in configuracoes:
        if c.familia == "catboost":
            grupos_catboost[replace(c, arvores=0)].append(c)
    for c, versoes in grupos_catboost.items():
        modelo = CatBoostRegressor(
            iterations=max(v.arvores for v in versoes), depth=c.profundidade, learning_rate=c.taxa,
            l2_leaf_reg=c.l2, loss_function="RMSE", bootstrap_type="Bernoulli", subsample=0.85,
            border_count=48, boosting_type="Plain", has_time=True, one_hot_max_size=24,
            max_ctr_complexity=1, random_seed=semente, thread_count=threads, allow_writing_files=False,
            verbose=False,
        )
        modelo.fit(x, transformar(c.alvo), cat_features=cats, sample_weight=pesos_treino(ultimo_treino, c.peso))
        for v in versoes:
            estimativa = modelo.predict(z, ntree_end=v.arvores, thread_count=threads)
            previsoes[v] = recuperar_unidades(estimativa, ultimo_teste, v.alvo)
    return previsoes


class MotorTemporal:
    def __init__(self, dados, nivel, semente, processos, threads, minimo_treino):
        self.tabelas = dados.tabelas[nivel]
        self.atributos = dados.atributos[nivel]
        self.meses = {h: {mes: grupo for mes, grupo in base.groupby("mes", sort=True)}
                      for h, base in self.tabelas.items()}
        self.inicios = dados.inicios
        self.nivel = nivel
        self.semente = semente
        self.processos = processos
        self.threads = threads
        self.minimo_treino = minimo_treino
        self.cache = defaultdict(dict)
        self.auditoria = {}

    def _mes(self, historico, cenario, mes, configuracoes):
        alvo = self.meses[historico][mes]
        corte = alvo["data_corte"].iloc[0]
        base = self.tabelas[historico]
        treino = base.loc[(base["mes"] >= self.inicios[historico]) & (base["mes"] < mes)
                          & base["unidades"].notna() & (base["data_disponibilidade_alvo"] <= corte)]
        n_meses = treino["mes"].nunique()
        if n_meses < self.minimo_treino:
            raise ValueError(f"Treino {self.nivel}/{historico}/{cenario} de {mes} tem somente {n_meses} meses completos disponíveis.")
        detalhes = {
            "nivel": self.nivel, "historico": historico, "cenario": cenario, "mes": mes,
            "data_corte": corte, "primeiro_mes_treino": treino["mes"].min(),
            "ultimo_mes_treino": treino["mes"].max(), "publicacao_maxima_treino": treino["data_disponibilidade_alvo"].max(),
            "meses_treino": n_meses, "linhas_treino": len(treino), "linhas_previsao": len(alvo),
        }
        estimativas = treinar_lote(treino, alvo, self.atributos[cenario], configuracoes, self.semente, self.threads)
        return mes, estimativas, detalhes

    def prever(self, historico, cenario, meses, configuracoes):
        faltam = {
            mes: [c for c in configuracoes if c not in self.cache[historico, cenario, mes]]
            for mes in meses
        }
        with threadpool_limits(limits=1):
            entregas = Parallel(n_jobs=self.processos, prefer="threads")(
                delayed(self._mes)(historico, cenario, mes, c) for mes, c in faltam.items() if c
            )
        for mes, estimativas, detalhes in entregas:
            self.cache[historico, cenario, mes].update(estimativas)
            self.auditoria[historico, cenario, mes] = detalhes
        return {mes: {c: self.cache[historico, cenario, mes][c] for c in configuracoes} for mes in meses}

    def limpar(self):
        self.cache.clear()
