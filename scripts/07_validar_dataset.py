"""Gera e valida os painéis AUTOO com cronologia estrita e reconstrução histórica."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import painel_autoo as p


VERSOES = (
    ("estrito", False, "painel.csv", "painel/mercado_mensal.csv"),
    ("estrito", True, "painel/painel_treino_desde_2020.csv", "painel/mercado_mensal_treino_desde_2020.csv"),
    ("reconstrucao", False, "painel/painel_reconstrucao.csv", "painel/mercado_mensal_reconstrucao.csv"),
    ("reconstrucao", True, "painel/painel_reconstrucao_treino_desde_2020.csv",
     "painel/mercado_mensal_reconstrucao_treino_desde_2020.csv"),
)
AMOSTRA = (
    "modo_disponibilidade", "versao", "mes", "marca", "modelo_base", "data_corte", "unidades",
    "data_disponibilidade_alvo", "tipo_data_alvo", "fonte_alvo", "fonte_disponibilidade_alvo",
    "linha_alvo_csv", "situacao_rotulo", "status_amostra", "motivo_inelegibilidade", "unidades_t1",
    "unidades_ultimo_disponivel", "mes_ultimo_disponivel", "data_ultimo_disponivel", "unidades_sazonal_t12",
    "mercado_total_ultimo_disponivel", "mes_mercado_ultimo_disponivel", "data_mercado_ultimo_disponivel",
    "participacao_recente", "meses_participacao_recente",
    *(campo for serie in p.SERIES for campo in (serie, f"{serie}_mes_referencia", f"{serie}_data_publicacao",
                                                f"{serie}_data_disponibilidade", f"{serie}_flags")),
)
PUBLICACOES_EXEMPLO = (
    ("2020-01", "2020-02-04", "Fenabrave", "https://www.fenabrave.org.br/portalv2/Noticia/14709"),
    ("2021-01", "2021-02-02", "Fenabrave", "https://www.fenabrave.org.br/portalv2/Noticia/16721"),
    ("2021-03", "2021-04-06", "Fenabrave", "https://www.fenabrave.org.br/portalv2/Noticia/16928"),
    ("2026-08", "2026-09-02", "Fenabrave", "https://www.fenabrave.org.br/portalv2/Noticia/17489"),
    ("2026-09", "2026-10-04", "AUTOO", "https://www.autoo.com.br/os-50-carros-mais-vendidos-do-brasil-em-setembro-de-2026-veja-o-ranking-completo/"),
)


def exigir(condicao, mensagem):
    if not condicao:
        raise ValueError(mensagem)


def evidencias_mercado(caminho):
    """Só transfere a data de outra fonte quando o total nacional é idêntico."""
    resultado = {}
    if caminho.is_file():
        for _, r in p.campos_csv(caminho, ("mes", "fenabrave_total", "fenabrave_publicado_em")):
            fonte = r.get("fenabrave_fonte_data_url") or r.get("fenabrave_fonte_url", "")
            if r["fenabrave_total"] and r["fenabrave_publicado_em"] and fonte:
                mes = p.ler_mes(r["mes"])
                exigir(mes not in resultado, f"mais de um total externo para {r['mes']}")
                resultado[mes] = (int(r["fenabrave_total"]), r["fenabrave_publicado_em"], fonte)
    return resultado


def atestar(painel, mensal, vendas, indicadores, mercado, inicio, fim, modo):
    chaves = set()
    contagem = Counter()
    alvos_treino = []
    por_mes = defaultdict(list)
    por_linha_macro = {s: {r.linha: r for r in registros} for s, registros in indicadores.items()}
    datas_hist = ["data_ultimo_disponivel", "data_categoria", "data_max_historico_modelo",
                  "data_mercado_ultimo_disponivel", "data_max_historico_mercado"]
    for r in painel:
        mes = p.ler_mes(r["mes"])
        chave = (mes, r["marca"], r["modelo_base"])
        exigir(inicio <= mes <= fim and chave not in chaves, f"chave repetida ou fora do recorte: {chave}")
        chaves.add(chave)
        observacao = vendas.get(chave)
        data = r["data_corte"]
        exigir(data == p.corte(mes), f"corte incorreto: {chave}")
        exigir(all(r[c] is None or r[c] <= data for c in datas_hist), f"atributo posterior ao corte: {chave}")
        exigir(r["unidades_t1"] is None, f"fechamento de t−1 entrou no próprio corte: {chave}")
        exigir(r["unidades"] == (observacao.valor if observacao else None), f"alvo divergente da fonte: {chave}")
        if observacao:
            exigir((r["linha_alvo_csv"], r["fonte_alvo"], r["data_disponibilidade_alvo"]) ==
                   (observacao.linha, observacao.fonte, observacao.disponibilidade), f"rastreio de alvo inválido: {chave}")
        exigir(r["rotulo_observado"] == int(r["unidades"] is not None), f"estado do rótulo inconsistente: {chave}")
        if r["data_disponibilidade_alvo"]:
            exigir(r["data_disponibilidade_alvo"] >= p.deslocar(mes, 1), f"alvo disponível antes do fechamento: {chave}")
        if modo == "estrito":
            exigir(not r["observacoes_historico_modelo_com_data_simulada"], f"histórico simulado em modo estrito: {chave}")
        fontes = {}
        for delta in (-12, -7, -6, -5, -4, -3, -2):
            ref = p.deslocar(mes, delta)
            v = vendas.get((ref, *chave[1:]))
            if ref >= inicio and v is not None and v.disponibilidade and v.disponibilidade <= data:
                fontes[delta] = v.valor
        recentes = [v for atraso, v in fontes.items() if atraso >= -4]
        historico = [v for atraso, v in fontes.items() if atraso >= -7]
        esperado = len(historico) >= p.MESES_OBSERVADOS_MINIMOS and max(recentes, default=0) > 0 and sum(historico) >= p.VOLUME_MINIMO
        exigir(r["elegivel"] == int(esperado), f"seleção incorreta no corte: {chave}")
        exigir(r["unidades_sazonal_t12"] == fontes.get(-12) and r["unidades_t2"] == fontes.get(-2) and
               r["unidades_t3"] == fontes.get(-3), f"defasagem incorreta: {chave}")
        if r["mes_ultimo_disponivel"]:
            ref = p.ler_mes(r["mes_ultimo_disponivel"])
            v = vendas.get((ref, *chave[1:]))
            exigir(inicio <= ref < mes and v and (r["unidades_ultimo_disponivel"], r["data_ultimo_disponivel"]) ==
                   (v.valor, v.disponibilidade), f"rastreio do último valor incorreto: {chave}")
        meses_part = [p.ler_mes(ref) for ref in r["meses_participacao_recente"].split("|") if ref]
        if meses_part:
            m = [mercado[ref] for ref in meses_part]
            v = [vendas[ref, *chave[1:]] for ref in meses_part]
            exigir(len(set(meses_part)) == len(meses_part) and
                   all(inicio <= x.mes < mes and x.disponibilidade <= data for x in [*m, *v]) and
                   r["participacao_recente"] == sum(x.valor for x in v) / sum(x.valor for x in m),
                   f"participação inconsistente: {chave}")
        else:
            exigir(r["participacao_recente"] is None, f"participação sem fonte: {chave}")
        for serie, observacoes in por_linha_macro.items():
            linha = r[f"{serie}_linha_csv"]
            if linha:
                v = observacoes[linha]
                exigir(inicio <= v.mes < mes and v.publicacao <= v.disponibilidade <= data and
                       r[serie] == v.valor and r[f"{serie}_mes_referencia"] == p.mes_iso(v.mes),
                       f"atributo ou rastreio de {serie} incorreto: {chave}")
        contagem[r["status_amostra"]] += 1
        por_mes[mes].append(r)
        if r["elegivel"] and r["rotulo_observado"]:
            alvos_treino.append((mes, r["data_disponibilidade_alvo"]))

    exigir({chave for chave in vendas if inicio <= chave[0] <= fim} <= chaves, "alvos da fonte omitidos")
    exigir([r["mes"] for r in mensal] == [p.mes_iso(m) for m in p.meses_calendario(inicio, fim)], "calendário mensal incompleto")
    for r in mensal:
        mes = p.ler_mes(r["mes"])
        total = mercado.get(mes)
        exigir(r["total_mercado_alvo"] == (total.valor if total else None), f"total do mercado divergente: {mes}")
        linhas = por_mes[mes]
        grupos = Counter(l["status_amostra"] for l in linhas)
        exigir(r["n_elegiveis_com_rotulo"] == grupos["elegivel_com_rotulo"] and
               r["n_elegiveis_sem_rotulo"] == grupos["elegivel_sem_rotulo"], f"contagens divergentes: {mes}")
        if total and total.valor:
            soma = sum(l["unidades"] for l in linhas if l["rotulo_observado"] and l["elegivel"])
            exigir(r["cobertura_elegiveis_mercado"] == soma / total.valor, f"cobertura inválida: {mes}")
        treino = [m for m, d in alvos_treino if m < mes and d and d <= r["data_corte"]]
        exigir(r["n_rotulos_treino_disponiveis"] == len(treino) and
               r["ultimo_mes_rotulo_treino"] == p.mes_iso(max(treino, default=None)), f"contagem as-of de treino divergente: {mes}")
    return contagem


def verificar_csv(caminho, campos, esperado):
    def texto(valor):
        return "" if valor is None else str(valor)

    for atual, referencia in zip_longest(p.campos_csv(caminho, campos), esperado):
        exigir(atual is not None and referencia is not None, f"número de linhas divergente: {caminho}")
        numero, linha = atual
        exigir(linha.keys() == set(campos) and all(linha[c] == texto(referencia.get(c)) for c in campos),
               f"CSV divergente da reconstrução: {caminho}:{numero}")


def amostrar(linhas, versao):
    vistos = set()
    for r in linhas:
        mes_exemplo = r["mes"] in {"2008-01", "2020-01", "2023-12", "2024-04", "2025-10", "2026-09"}
        if mes_exemplo:
            chave = (r["mes"], r["status_amostra"])
            if chave not in vistos:
                vistos.add(chave)
                yield {**r, "versao": versao}


def resumo(painel, mensal, contagem):
    janela = [r for r in mensal if "2025-10" <= r["mes"] <= "2026-09"]
    modelo_mes = {r["mes"] for r in painel if r["elegivel"] and r["rotulo_observado"]}
    cobertura = [r["cobertura_elegiveis_mercado"] for r in janela if r["cobertura_elegiveis_mercado"] is not None]
    return {
        "inicio": mensal[0]["mes"], "fim": mensal[-1]["mes"], "meses": len(mensal), "linhas": len(painel),
        "modelos": len({(r["marca"], r["modelo_base"]) for r in painel}), "amostra": dict(sorted(contagem.items())),
        "primeiro_mes_elegivel_com_rotulo": min(modelo_mes, default=None),
        "primeiro_mes_com_rotulos_treino": next((r["mes"] for r in mensal if r["n_rotulos_treino_disponiveis"]), None),
        "meses_com_elegiveis_com_rotulo": len(modelo_mes),
        "meses_com_elegiveis_com_rotulo_antes_2020": sum(m < "2020-01" for m in modelo_mes),
        "alvos_com_data_simulada": sum("simul" in (r["tipo_data_alvo"] or "") for r in painel),
        "meses_com_denominador": sum(r["total_mercado_alvo"] is not None for r in mensal),
        "meses_totais_publicados_coincidem_com_modelos": sum(r["diferenca_mercado_menos_modelos"] == 0 for r in mensal),
        "meses_soma_rotulos_acima_do_total_publicado": sum((r["diferenca_mercado_menos_modelos"] or 0) < 0 for r in mensal),
        "meses_totais_disponiveis_no_corte": sum(r["mercado_total_ultimo_disponivel"] is not None for r in mensal),
        "teste": {"meses": len(janela), "alvos_elegiveis": sum(r["n_modelos_elegiveis"] for r in janela),
                  "alvos_elegiveis_com_rotulo": sum(r["n_elegiveis_com_rotulo"] for r in janela),
                  "cobertura_min": min(cobertura, default=None), "cobertura_max": max(cobertura, default=None),
                  "meses_com_total_disponivel": sum(r["mercado_total_ultimo_disponivel"] is not None for r in janela),
                  "meses_com_macro_disponivel": {s: sum(r[s] is not None for r in janela) for s in p.SERIES}},
    }


def executar(raiz, fim_opcional, somente_validar):
    destino = raiz / "dados_autoo"
    pasta = destino / "painel"
    alvo, macro, mercado = destino / "alvo.csv", destino / "indicadores.csv", pasta / "mercado_publicado.csv"
    externo = destino / "fonte" / "totais_mensais.csv"
    faltantes = [c for c in (alvo, macro, mercado) if not c.is_file()]
    exigir(not faltantes, "entradas necessárias: " + ", ".join(map(str, faltantes)))
    evidencias = evidencias_mercado(externo)
    relatorio = {"resultado": "validado", "entradas": {}, "versoes": {}}
    for caminho in (alvo, macro, mercado, externo):
        if caminho.is_file():
            relatorio["entradas"][str(caminho.relative_to(raiz))] = hashlib.sha256(caminho.read_bytes()).hexdigest()
    exemplos = []
    for modo in p.MODOS:
        vendas = p.ler_vendas(alvo, modo)
        exigir(bool(vendas), "alvo.csv não contém dados")
        indicadores = p.ler_indicadores(macro, modo)
        totais = p.ler_vendas(mercado, modo, mercado=True, evidencias_mercado=evidencias)
        inicio_original = min(chave[0] for chave in vendas)
        fim = min(max(chave[0] for chave in vendas), p.ler_mes(fim_opcional))
        for variante, desde_2020, nome_painel, nome_mensal in VERSOES:
            if variante != modo:
                continue
            inicio = max(inicio_original, p.ler_mes(p.INICIO_TREINO)) if desde_2020 else inicio_original
            exigir(inicio <= fim, f"recorte vazio desde {p.mes_iso(inicio)} até {p.mes_iso(fim)}")
            painel, mensal = p.construir(vendas, indicadores, totais, inicio, fim, modo)
            contagem = atestar(painel, mensal, vendas, indicadores, totais, inicio, fim, modo)
            relatorio["versoes"][nome_painel] = resumo(painel, mensal, contagem)
            exemplos.extend(amostrar(painel, nome_painel))
            for nome, colunas, dados in ((nome_painel, p.COLUNAS, painel), (nome_mensal, p.COLUNAS_MERCADO, mensal)):
                if somente_validar:
                    verificar_csv(destino / nome, colunas, dados)
                else:
                    p.escrever_csv(destino / nome, colunas, dados)
    if not somente_validar:
        p.escrever_contrato(destino)
        p.escrever_csv(pasta / "exemplos_asof.csv", AMOSTRA, exemplos)
        p.escrever_csv(pasta / "exemplos_datas_publicacao.csv", ("mes_referencia", "data_publicacao", "fonte", "url"),
                       [dict(zip(("mes_referencia", "data_publicacao", "fonte", "url"), linha)) for linha in PUBLICACOES_EXEMPLO])
        (pasta / "validacao.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for nome, r in relatorio["versoes"].items():
        print(f"{nome}: {r['linhas']:,} linhas, {r['meses']} meses; "
              f"primeiro alvo elegível observado em {r['primeiro_mes_elegivel_com_rotulo']}; "
              f"{r['teste']['alvos_elegiveis_com_rotulo']:,} alvos observados na janela de teste")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fim", default=p.FIM_PROJETO, help="último mês-alvo, no formato AAAA-MM")
    parser.add_argument("--validar-apenas", action="store_true", help="compara os CSVs existentes com a reconstrução")
    args = parser.parse_args()
    try:
        executar(args.raiz, args.fim, args.validar_apenas)
    except (OSError, ValueError) as erro:
        sys.exit(str(erro))


if __name__ == "__main__":
    main()
