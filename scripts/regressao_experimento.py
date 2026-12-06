"""Validação anterior ao teste, escolhas congeladas e avaliação externa."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from regressao_dados import TESTE, cobertura_externa, meses_validacao
from regressao_metricas import (Metodo, converter_previsoes, diferencas_pareadas, elementos_amostra,
                               erros_temporais, metricas, somar_erros, totais_por_soma)
from regressao_modelos import PADROES, Configuracao, MotorTemporal, grade


HISTORICOS = ("curto", "longo")
CENARIOS = ("A", "B")


@dataclass(frozen=True)
class Receita:
    configuracao: Configuracao
    calibracao: str = "direta"


def serie(meses, quadro, campo):
    return {mes: quadro[mes][campo].to_numpy() for mes in meses}


def previsoes_configuracao(meses, lote, configuracao):
    return {m: lote[m][configuracao] for m in meses}


def calibrar(camadas, previsoes, calibracao, total_referencia):
    if calibracao == "direta":
        return previsoes
    resposta = {}
    for mes, valores in previsoes.items():
        atributos = camadas[mes]
        sazonal = atributos["ref_sazonal"].to_numpy()
        ultimo = atributos["ref_ultimo"].to_numpy()
        if calibracao == "sazonal_25":
            valores = 0.75 * valores + 0.25 * sazonal
        elif calibracao == "sazonal_50":
            valores = 0.50 * valores + 0.50 * sazonal
        elif calibracao == "ultimo_25":
            valores = 0.75 * valores + 0.25 * ultimo
        elif calibracao == "sazonal_com_tendencia_25":
            razao = np.clip(ultimo.sum() / sazonal.sum(), 0.60, 1.70) if sazonal.sum() > 0 else 1.0
            valores = 0.75 * valores + 0.25 * sazonal * razao
        else:
            pesos = atributos["peso_participacao"].to_numpy()
            total = total_referencia[mes][0]
            if calibracao == "participacao_25":
                valores = 0.75 * valores + 0.25 * total * pesos
            elif calibracao == "participacao_por_volume":
                mistura = np.select([ultimo < 100, ultimo < 1000], [0.50, 0.30], default=0.15)
                valores = (1 - mistura) * valores + mistura * total * pesos
            else:
                percentual = 0.5 if calibracao == "reconciliar_50" else 1.0
                distribuicao = valores / valores.sum() if valores.sum() > 0 else pesos
                valores = valores * (1 - percentual) + percentual * total * distribuicao
        resposta[mes] = valores
    return resposta


def calibracoes(nivel):
    comuns = ("direta", "sazonal_25", "sazonal_50", "ultimo_25")
    if nivel == "modelo":
        return comuns + ("sazonal_com_tendencia_25", "participacao_25", "participacao_por_volume",
                         "reconciliar_50", "reconciliar_100")
    return comuns


def referencias(camadas, meses, nivel, total_referencia):
    previsoes = {"ultimo_publicado": serie(meses, camadas, "ref_ultimo"),
                 "sazonal": serie(meses, camadas, "ref_sazonal")}
    if nivel == "modelo":
        previsoes["total_previsto_x_participacao"] = {
            m: total_referencia[m][0] * camadas[m]["peso_participacao"].to_numpy() for m in meses
        }
        previsoes["ultimo_total_x_participacao"] = {
            m: camadas[m]["ref_ultimo"].sum() * camadas[m]["peso_participacao"].to_numpy() for m in meses
        }
    return {Metodo(nivel, "", "", "referencia", nome): p for nome, p in previsoes.items()}


class Experimento:
    def __init__(self, dados, args):
        self.dados = dados
        self.args = args
        self.validacao = meses_validacao(dados, args.meses_validacao)
        self.motores = {nivel: MotorTemporal(dados, nivel, args.semente, args.processos, args.threads, args.minimo_treino)
                        for nivel in ("total_direto", "total_nacional", "modelo")
                        if nivel not in dados.motivos_indisponibilidade}
        self.pesquisa = []
        self.pesquisa_mensal = []
        self.receitas = {}
        self.internas = {}
        self.ajustes = {}

    def ranquear(self, motor, historico, cenario, meses, configuracoes, etapa, mapa_calibracoes=None, total_ref=None):
        lote = motor.prever(historico, cenario, meses, configuracoes)
        camadas = motor.meses[historico]
        metricas_configuracao = {}
        for c in configuracoes:
            bruto = previsoes_configuracao(meses, lote, c)
            alternativas = mapa_calibracoes[c] if mapa_calibracoes is not None else ("direta",)
            for alternativa in alternativas:
                previsao = calibrar(camadas, bruto, alternativa, total_ref)
                por_mes = erros_temporais(camadas, meses, previsao, motor.nivel)
                contexto = {"nivel": motor.nivel, "historico": historico, "cenario": cenario, "familia": c.familia,
                            "etapa": etapa, "configuracao": c.codigo, "calibracao": alternativa}
                resumo = dict(contexto, meses=len(meses), **somar_erros(por_mes))
                self.pesquisa.append(resumo)
                self.pesquisa_mensal.extend(dict(contexto, **mes) for mes in por_mes)
                metricas_configuracao[Receita(c, alternativa)] = resumo["wmape_pct"]
        return metricas_configuracao

    def buscar(self, motor, historico, cenario, total_ref):
        print(f"Validando {motor.nivel} | {historico} | cenário {cenario}", flush=True)
        candidatos = grade(self.args.busca, motor.nivel)
        catboost = [c for c in candidatos if c.familia == "catboost"]
        n_triagem = min(len(self.validacao), 10 if self.args.busca == "completa" else 3)
        idx = np.rint(np.linspace(0, len(self.validacao) - 1, n_triagem)).astype(int)
        meses_triagem = tuple(self.validacao[i] for i in idx)
        primeira = self.ranquear(motor, historico, cenario, meses_triagem, catboost, "triagem_catboost")
        ordenadas = sorted(catboost, key=lambda c: primeira[Receita(c)])
        finalistas = [PADROES["catboost"]]
        for alvo in ("variacao_log", "raiz", "log", "nivel"):
            finalistas.extend(next((c,) for c in ordenadas if c.alvo == alvo) if any(c.alvo == alvo for c in ordenadas) else ())
        finalistas.extend(ordenadas[:6 if self.args.busca == "completa" else 3])
        completas = list(dict.fromkeys([*[c for c in candidatos if c.familia == "ridge"], *finalistas]))
        hiper = self.ranquear(motor, historico, cenario, self.validacao, completas, "hiperparametros")
        escolhidas = {familia: min((c for c in completas if c.familia == familia), key=lambda c: hiper[Receita(c)])
                      for familia in PADROES}
        mapa = {c: calibracoes(motor.nivel) for c in escolhidas.values()}
        ajuste = self.ranquear(motor, historico, cenario, self.validacao, escolhidas.values(), "calibracao", mapa, total_ref)
        for familia, c in escolhidas.items():
            calibrada = min((r for r in ajuste if r.configuracao == c), key=ajuste.get)
            for tratamento, receita in {"padrao": Receita(PADROES[familia]), "hiperparametros": Receita(c),
                                        "hiperparametros_e_calibracao": calibrada}.items():
                self.receitas[Metodo(motor.nivel, cenario, historico, familia, tratamento)] = receita
            if historico == "longo":
                curto = Metodo(motor.nivel, cenario, "curto", familia, "hiperparametros_e_calibracao")
                copiada = self.receitas[curto]
                self.receitas[Metodo(motor.nivel, cenario, historico, familia, "receita_curta")] = Receita(copiada.configuracao)
                self.receitas[Metodo(motor.nivel, cenario, historico, familia, "receita_curta_calibrada")] = copiada
                controle = Metodo(motor.nivel, cenario, "curto_atributos_longos", familia, "padrao")
                self.receitas[controle] = Receita(PADROES[familia])

    def prever_receitas(self, motor, meses, total_ref):
        saida = {}
        for historico in (*HISTORICOS, "curto_atributos_longos"):
            for cenario in CENARIOS:
                metodos = [m for m in self.receitas if m.nivel == motor.nivel and m.historico == historico and m.cenario == cenario]
                configuracoes = list(dict.fromkeys(self.receitas[m].configuracao for m in metodos))
                lote = motor.prever(historico, cenario, meses, configuracoes)
                for m in metodos:
                    receita = self.receitas[m]
                    base = previsoes_configuracao(meses, lote, receita.configuracao)
                    saida[m] = calibrar(motor.meses[historico], base, receita.calibracao, total_ref)
        return saida

    def validar(self):
        referencia_total = None
        for nivel, motor in self.motores.items():
            for cenario in CENARIOS:
                for historico in HISTORICOS:
                    self.buscar(motor, historico, cenario, referencia_total)
            previsoes = self.prever_receitas(motor, self.validacao, referencia_total)
            previsoes.update(referencias(motor.meses["longo"], self.validacao, nivel, referencia_total))
            self.internas[nivel] = previsoes
            camadas = motor.meses["longo"]
            for m, p in previsoes.items():
                base = motor.meses[m.historico] if m.historico else camadas
                linhas = erros_temporais(base, self.validacao, p, nivel)
                self.ajustes[m] = somar_erros(linhas)
            candidatas = [m for m in previsoes if m.historico != "curto_atributos_longos"
                          and m.tratamento not in ("receita_curta", "receita_curta_calibrada")]
            if nivel == "total_direto":
                somente_treinadas = [m for m in candidatas if m.familia != "referencia"]
                self.referencia_total = min(somente_treinadas, key=lambda m: self.ajustes[m]["wmape_pct"])
                referencia_total = previsoes[self.referencia_total]
            motor.limpar()
        return self.referencia_total

    def teste(self):
        referencia_total = None
        saidas = {}
        for nivel, motor in self.motores.items():
            print(f"Executando teste externo | {nivel}", flush=True)
            previsoes = self.prever_receitas(motor, TESTE, referencia_total)
            if nivel == "total_direto":
                referencia_total = previsoes[self.referencia_total]
            previsoes.update(referencias(motor.meses["longo"], TESTE, nivel, referencia_total))
            amostra = elementos_amostra(motor.meses["longo"], TESTE, nivel)
            saidas[nivel] = converter_previsoes(amostra, previsoes, nivel)
            motor.limpar()
        mercado = elementos_amostra(self.motores["total_direto"].meses["longo"], TESTE, "total_direto")
        saidas["total_soma"] = totais_por_soma(saidas["modelo"], mercado)
        return saidas

    def avaliacao_interna(self):
        met = dict(self.ajustes)
        quadro_modelos = elementos_amostra(self.motores["modelo"].meses["longo"], self.validacao, "modelo")
        quadro_totais = elementos_amostra(self.motores["total_direto"].meses["longo"], self.validacao, "total_direto")
        modelos = converter_previsoes(quadro_modelos, self.internas["modelo"], "modelo")
        totais = metricas(totais_por_soma(modelos, quadro_totais), ("metodo",)).set_index("metodo")
        for m in self.internas["modelo"]:
            soma = Metodo("total_soma", m.cenario, m.historico, m.familia, m.tratamento)
            met[soma] = totais.loc[m.nome, ["wmape_pct", "mae", "n", "unidades_reais"]].to_dict()
        filas = []
        for m, erro in met.items():
            receita = self.receitas.get(m)
            if m.nivel == "total_soma":
                receita = self.receitas.get(Metodo("modelo", m.cenario, m.historico, m.familia, m.tratamento))
            filas.append(dict(asdict(m), metodo=m.nome, configuracao=receita.configuracao.codigo if receita else "",
                              calibracao=receita.calibracao if receita else "", **erro))
        return met, pd.DataFrame(filas)

    def tabelas_resultados(self, saidas):
        met, internas = self.avaliacao_interna()
        modelos = saidas["modelo"]
        totais = pd.concat([v for n, v in saidas.items() if n != "modelo"], ignore_index=True)
        geral = pd.concat([metricas(quadro, ("nivel", "metodo")) for quadro in (modelos, totais)], ignore_index=True)
        mensal = pd.concat([metricas(quadro, ("nivel", "metodo", "mes")) for quadro in (modelos, totais)], ignore_index=True)
        diferencas, deltas_mensais = diferencas_pareadas(mensal, met, self.args.bootstrap, self.args.semente)
        tabelas = {
            "previsoes_modelos.csv": modelos, "previsoes_totais.csv": totais, "resultados.csv": geral,
            "resultados_por_mes.csv": mensal, "resultados_por_volume.csv": metricas(modelos, ("metodo", "faixa_volume")),
            "resultados_por_mes_e_volume.csv": metricas(modelos, ("metodo", "mes", "faixa_volume")),
            "resultados_por_modelo.csv": metricas(modelos, ("metodo", "marca", "modelo_base")),
            "diferencas_pareadas.csv": diferencas, "diferencas_pareadas_por_mes.csv": deltas_mensais,
            "validacao_busca.csv": pd.DataFrame(self.pesquisa), "validacao_busca_por_mes.csv": pd.DataFrame(self.pesquisa_mensal),
            "validacao_metodos.csv": internas, "cobertura_universos.csv": cobertura_externa(self.dados),
            "auditoria_treinos.csv": pd.DataFrame([v for motor in self.motores.values() for v in motor.auditoria.values()]),
        }
        escolhas = {}
        for nivel in saidas:
            candidatas = [m for m in met if m.nivel == nivel and m.historico != "curto_atributos_longos"
                          and m.tratamento not in ("receita_curta", "receita_curta_calibrada")]
            indicacao = min(candidatas, key=lambda m: met[m]["wmape_pct"])
            escolhas[nivel] = {"metodo": indicacao.nome, **met[indicacao]}
        return tabelas, escolhas
