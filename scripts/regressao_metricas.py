"""Métricas, comparações pareadas e incerteza do teste externo."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from regressao_dados import CHAVE, TESTE


@dataclass(frozen=True)
class Metodo:
    nivel: str
    cenario: str
    historico: str
    familia: str
    tratamento: str

    @property
    def nome(self):
        if self.familia == "referencia":
            return self.tratamento
        return f"{self.cenario}__{self.historico}__{self.familia}__{self.tratamento}"


def elementos_amostra(camadas, meses, nivel):
    if nivel == "modelo":
        return pd.concat([camadas[m][CHAVE + ["data_corte", "data_disponibilidade_alvo", "faixa_volume",
                                              "ref_ultimo", "ref_sazonal", "peso_participacao", "unidades"]]
                          for m in meses], ignore_index=True).rename(columns={"unidades": "real"})
    atributos = ["mes", "data_corte", "data_disponibilidade_alvo", "observados", "elegiveis",
                 "peso_observado", "mercado_publicado", "unidades_observadas"]
    return pd.concat([camadas[m][atributos] for m in meses], ignore_index=True).rename(columns={"unidades_observadas": "real"})


def conferir_previsao(previsao):
    if not np.isfinite(previsao).all() or (previsao < 0).any():
        raise ValueError("Uma previsão contém valores negativos ou não finitos.")


def converter_previsoes(amostra, metodos, nivel):
    registros = []
    for metodo, valores in metodos.items():
        quadro = amostra.assign(metodo=metodo.nome, nivel=nivel)
        estimativas = np.concatenate(list(valores.values()))
        conferir_previsao(estimativas)
        if nivel != "modelo":
            quadro["previsao_universo_elegivel"] = estimativas
            quadro["prev"] = estimativas * quadro["peso_observado"].fillna(0).to_numpy()
        else:
            quadro["prev"] = estimativas
        registros.append(quadro)
    return pd.concat(registros, ignore_index=True)


def totais_por_soma(modelos, amostra_total):
    completos = modelos.groupby(["metodo", "mes"], as_index=False)["prev"].sum()
    completos = completos.rename(columns={"prev": "previsao_universo_elegivel"})
    observados = modelos.loc[modelos["real"].notna()].groupby(["metodo", "mes"], as_index=False)["prev"].sum()
    return (completos.merge(observados, on=["metodo", "mes"], how="left", validate="one_to_one")
            .merge(amostra_total, on="mes", how="left", validate="many_to_one")
            .assign(nivel="total_soma"))


def erros(quadro):
    observados = quadro.loc[quadro["real"].notna()].copy()
    observados["erro"] = observados["prev"] - observados["real"]
    observados["erro_absoluto"] = observados["erro"].abs()
    return observados


def metricas(quadro, chaves=()):
    quadro = erros(quadro)
    if not chaves:
        quadro = quadro.assign(grupo="todos")
        chaves = ("grupo",)
    agregado = quadro.groupby(list(chaves), as_index=False, observed=True).agg(
        meses=("mes", "nunique"), n=("erro", "size"), unidades_reais=("real", "sum"),
        unidades_previstas=("prev", "sum"), erro_absoluto=("erro_absoluto", "sum"), erro=("erro", "sum"),
    )
    agregado["mae"] = agregado["erro_absoluto"] / agregado["n"]
    denominador = agregado["unidades_reais"].replace(0, np.nan)
    agregado["wmape_pct"] = 100 * agregado["erro_absoluto"] / denominador
    agregado["vies_pct"] = 100 * agregado["erro"] / denominador
    return agregado


def erros_temporais(camadas, meses, previsoes, nivel):
    linhas = []
    for mes in meses:
        quadro = camadas[mes]
        if nivel == "modelo":
            real = quadro["unidades"].to_numpy()
            prevista = previsoes[mes]
        else:
            real = quadro["unidades_observadas"].to_numpy()
            prevista = previsoes[mes] * quadro["peso_observado"].fillna(0).to_numpy()
        conferir_previsao(prevista)
        observados = ~np.isnan(real)
        linhas.append({"mes": mes, "n": int(observados.sum()), "unidades_reais": real[observados].sum(),
                       "erro_absoluto": np.abs(prevista[observados] - real[observados]).sum()})
    return linhas


def somar_erros(linhas):
    unidades = sum(i["unidades_reais"] for i in linhas)
    n = sum(i["n"] for i in linhas)
    absoluto = sum(i["erro_absoluto"] for i in linhas)
    if n == 0 or unidades <= 0:
        raise ValueError("A avaliação precisa de alvos observados com volume acumulado positivo.")
    return {"mae": absoluto / n, "wmape_pct": 100 * absoluto / unidades, "n": n, "unidades_reais": unidades}


def planejar_pares(metodos):
    por_nivel = {nivel: {m.nome: m for m in metodos if m.nivel == nivel}
                 for nivel in ("modelo", "total_direto", "total_soma", "total_nacional")}
    for nivel, grupo in por_nivel.items():
        referencias = [m for m in grupo.values() if m.familia == "referencia"]
        for m in grupo.values():
            if m.familia == "referencia":
                continue
            for referencia in referencias:
                yield "contra_referencia", m, referencia
            tratamentos = {
                "hiperparametros": ("ajuste_hiperparametros", "padrao"),
                "hiperparametros_e_calibracao": ("calibracao_adicional", "hiperparametros"),
                "receita_curta_calibrada": ("calibracao_adicional_receita_curta", "receita_curta"),
            }
            if m.tratamento in tratamentos:
                rotulo, controle = tratamentos[m.tratamento]
                yield rotulo, m, grupo[Metodo(nivel, m.cenario, m.historico, m.familia, controle).nome]
            if m.historico == "longo" and m.tratamento == "padrao":
                controle = Metodo(nivel, m.cenario, "curto_atributos_longos", m.familia, "padrao")
                yield "historico_so_janela_de_treino", m, grupo[controle.nome]
            if m.historico == "longo":
                controles = {"padrao": ("historico_configuracao_fixa", "padrao"),
                             "receita_curta": ("historico_configuracao_fixa", "hiperparametros"),
                             "receita_curta_calibrada": ("historico_configuracao_fixa", "hiperparametros_e_calibracao"),
                             "hiperparametros": ("historico_e_reotimizacao", "hiperparametros"),
                             "hiperparametros_e_calibracao": ("historico_e_reotimizacao", "hiperparametros_e_calibracao")}
                rotulo, controle = controles[m.tratamento]
                yield rotulo, m, grupo[Metodo(nivel, m.cenario, "curto", m.familia, controle).nome]
            if m.historico == "curto_atributos_longos":
                controle = Metodo(nivel, m.cenario, "curto", m.familia, "padrao")
                yield "historico_so_recomposicao_atributos", m, grupo[controle.nome]
            if m.cenario == "B":
                rotulo = "macroeconomia_configuracao_fixa" if m.tratamento == "padrao" else "macroeconomia_e_reotimizacao"
                yield rotulo, m, grupo[Metodo(nivel, "A", m.historico, m.familia, m.tratamento).nome]
            if nivel == "total_direto" and m.nome in por_nivel["total_soma"]:
                yield "total_direto_menos_soma", m, por_nivel["total_soma"][m.nome]


def indices_bootstrap(n, sorteios, semente, bloco=3):
    rng = np.random.default_rng(semente)
    iid = rng.integers(0, n, size=(sorteios, n))
    inicios = rng.integers(0, n, size=(sorteios, int(np.ceil(n / bloco)), 1))
    blocos = ((inicios + np.arange(bloco)) % n).reshape(sorteios, -1)[:, :n]
    return {"iid_mes": iid, "bloco_3_meses": blocos}


def diferencas_pareadas(mensais, metodos, sorteios, semente):
    por_metodo = {grupo: quadro.set_index("mes").reindex(TESTE)
                  for grupo, quadro in mensais.groupby(["nivel", "metodo"], sort=False)}
    reamostragens = indices_bootstrap(len(TESTE), sorteios, semente)
    resumo, detalhes = [], []
    for tipo, a, b in planejar_pares(metodos):
        origem = {"comparacao": tipo, "nivel_candidato": a.nivel, "candidato": a.nome,
                  "nivel_referencia": b.nivel, "referencia": b.nome}
        xs, ys = por_metodo[a.nivel, a.nome], por_metodo[b.nivel, b.nome]
        n, y = xs["n"].to_numpy(), xs["unidades_reais"].to_numpy()
        if np.isnan(n).any() or not np.array_equal(n, ys["n"]) or not np.array_equal(y, ys["unidades_reais"]):
            raise ValueError(f"Os métodos {a.nome} e {b.nome} não compartilham a amostra externa.")
        d = xs["erro_absoluto"].to_numpy() - ys["erro_absoluto"].to_numpy()
        info = dict(origem, delta_mae=d.sum() / n.sum(), delta_wmape_pp=100 * d.sum() / y.sum(),
                    meses_menor_erro=int((d < -1e-8).sum()), meses_empate=int((np.abs(d) <= 1e-8).sum()),
                    meses_maior_erro=int((d > 1e-8).sum()), meses=len(TESTE))
        for nome, indices in reamostragens.items():
            numerador = d[indices].sum(axis=1)
            for metrica, erro in (("mae", numerador / n[indices].sum(axis=1)),
                                  ("wmape_pp", 100 * numerador / y[indices].sum(axis=1))):
                baixo, alto = np.quantile(erro, (0.025, 0.975))
                info[f"{metrica}_{nome}_p025"] = baixo
                info[f"{metrica}_{nome}_p975"] = alto
        resumo.append(info)
        for i, mes in enumerate(TESTE):
            detalhes.append(dict(origem, mes=mes, n=n[i], unidades_reais=y[i],
                                 delta_erro_absoluto=d[i], delta_mae=d[i] / n[i],
                                 delta_wmape_pp=100 * d[i] / y[i] if y[i] else np.nan))
    return pd.DataFrame(resumo), pd.DataFrame(detalhes)
