"""Monta os painéis do AUTOO a partir dos CSVs locais, sem dependências externas."""

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


SERIES = ("juros", "renda", "desocupacao")
CHAVE = ("mes", "marca", "modelo_base")
INICIO_TREINO = "2020-01"
FIM_PROJETO = "2026-09"
MODOS = ("estrito", "reconstrucao")
DIA_FECHAMENTO_SIMULADO = 10
VOLUME_MINIMO = 300
MESES_OBSERVADOS_MINIMOS = 3
BASELINES = {
    "ultimo": ["unidades_ultimo_disponivel"],
    "sazonal": ["unidades_sazonal_t12"],
    "total_x_participacao": ["mercado_total_ultimo_disponivel", "participacao_recente"],
}

# A ordem das colunas também é usada no dicionário e no esquema.
ATRIBUTOS = {
    "marca": ("texto", "Marca canônica identificada no ranking por modelo."),
    "modelo_base": ("texto", "Modelo-base canônico identificado no ranking por modelo."),
    "mes_do_ano": ("inteiro", "Mês do calendário do alvo, entre 1 e 12."),
    "unidades_ultimo_disponivel": ("inteiro", "Volume no mês mais recente com rótulo publicado até o corte."),
    "defasagem_ultimo_disponivel": ("inteiro", "Diferença em meses entre o alvo e a última referência disponível do modelo."),
    "unidades_t2": ("inteiro", "Volume publicado do segundo mês anterior ao alvo, se disponível no corte."),
    "unidades_t3": ("inteiro", "Volume publicado do terceiro mês anterior ao alvo, se disponível no corte."),
    "unidades_sazonal_t12": ("inteiro", "Volume publicado do mesmo mês do ano anterior, se disponível no corte."),
    "unidades_media_3m": ("real", "Média nos meses observados da janela de t−4 a t−2."),
    "unidades_media_6m": ("real", "Média nos meses observados da janela de t−7 a t−2."),
    "n_meses_hist_6m": ("inteiro", "Meses com volume publicado, inclusive zero, entre t−7 e t−2."),
    "unidades_soma_6m": ("inteiro", "Soma dos volumes publicados entre t−7 e t−2."),
    "mercado_total_ultimo_disponivel": ("inteiro", "Último total mensal de veículos leves do AUTOO disponível no corte."),
    "mercado_total_sazonal_t12": ("inteiro", "Total de mercado do mesmo mês do ano anterior publicado até o corte."),
    "mercado_total_media_3m": ("real", "Média do total de mercado nos meses disponíveis entre t−4 e t−2."),
    "participacao_recente": ("real", "Soma de unidades do modelo dividida pela soma do total de veículos leves nos mesmos meses de t−4 a t−2, entre os pares disponíveis."),
}
MACRO = {
    "juros": ("real", "Última taxa de juros de financiamento de veículos elegível (% ao mês)."),
    "renda": ("real", "Última variação em 12 meses do rendimento médio real habitual (%), na mesma base de preços em cada divulgação."),
    "desocupacao": ("real", "Última taxa de desocupação elegível, trimestre móvel da PNAD Contínua (%)."),
}
CONTROLE = {
    "mes": ("mês ISO", "Mês-alvo no formato AAAA-MM."),
    "unidades": ("inteiro", "Unidades observadas no CSV do alvo. Zero publicado é um valor observado."),
    "data_corte": ("data ISO", "Fim do último dia civil anterior ao início do mês-alvo (horário de Brasília)."),
    "data_disponibilidade_alvo": ("data ISO", "Data em que o rótulo desta linha entra no histórico de treino dos cortes posteriores."),
    "tipo_data_alvo": ("texto", "Origem da data de disponibilidade do alvo, incluindo a simulação quando aplicável."),
    "fonte_disponibilidade_alvo": ("texto", "Fonte usada para certificar a disponibilidade do rótulo."),
    "fonte_alvo": ("texto", "Fonte fornecida pela coleta para a observação do alvo."),
    "linha_alvo_csv": ("inteiro", "Linha física da observação no CSV do alvo, contando o cabeçalho."),
    "situacao_rotulo": ("texto", "Situação informada na coleta ou ausência de linha na fonte."),
    "elegivel": ("binário", "Resultado das regras de seleção calculado exclusivamente com o histórico disponível no corte."),
    "motivo_inelegibilidade": ("texto", "Primeira regra de elegibilidade que não foi satisfeita."),
    "rotulo_observado": ("binário", "Indica presença de unidades numéricas no alvo."),
    "status_amostra": ("texto", "Combinação das condições de elegibilidade e de observação do rótulo."),
    "mes_ultimo_disponivel": ("mês ISO", "Mês de referência de unidades_ultimo_disponivel."),
    "data_ultimo_disponivel": ("data ISO", "Disponibilidade de unidades_ultimo_disponivel."),
    "unidades_t1": ("inteiro", "Auditoria do mês imediatamente anterior, preenchido apenas se seu fechamento for observável no corte."),
    "categoria": ("texto", "Última categoria com data de disponibilidade comprovada no corte."),
    "categoria_catalogo_alvo": ("texto", "Categoria fornecida na conciliação do alvo para fins de auditoria retrospectiva."),
    "mes_categoria": ("mês ISO", "Mês de origem da categoria disponível no corte."),
    "data_categoria": ("data ISO", "Data de disponibilidade da categoria utilizada."),
    "data_max_historico_modelo": ("data ISO", "Maior data de disponibilidade entre as observações históricas do modelo acessíveis no corte."),
    "observacoes_historico_modelo_com_data_simulada": ("inteiro", "Observações históricas acessíveis com data de disponibilidade aproximada."),
    "modo_disponibilidade": ("texto", "Cronologia estrita por evidência disponível ou reconstrução contrafactual."),
    "mes_mercado_ultimo_disponivel": ("mês ISO", "Referência do total de mercado mais recente disponível."),
    "data_mercado_ultimo_disponivel": ("data ISO", "Disponibilidade do total de mercado mais recente."),
    "tipo_data_mercado_ultimo_disponivel": ("texto", "Origem da data do total de mercado mais recente."),
    "meses_participacao_recente": ("texto", "Referências comuns de modelo e mercado no cálculo da participação, separadas por barra vertical."),
    "data_max_historico_mercado": ("data ISO", "Maior data de disponibilidade entre os totais históricos de mercado acessíveis no corte."),
}
for serie in SERIES:
    CONTROLE.update({
        f"{serie}_mes_referencia": ("mês ISO", f"Mês de referência do valor de {serie} escolhido no corte."),
        f"{serie}_data_publicacao": ("data ISO", f"Data de publicação informada pela coleta de {serie} para o valor selecionado."),
        f"{serie}_data_disponibilidade": ("data ISO", f"Primeira data elegível para usar o valor de {serie} selecionado."),
        f"{serie}_linha_csv": ("inteiro", f"Linha física do valor de {serie} em indicadores.csv."),
        f"{serie}_flags": ("texto", f"Flags da coleta e da disponibilidade da versão de {serie} utilizada."),
    })

COLUNAS = (*CHAVE, *[nome for nome in CONTROLE if nome != "mes"],
           *[nome for nome in ATRIBUTOS if nome not in CHAVE], *MACRO)
COLUNAS_MERCADO = (
    "mes", "data_corte", "modo_disponibilidade", "total_mercado_alvo", "data_disponibilidade_mercado_alvo",
    "tipo_data_mercado_alvo", "fonte_mercado_alvo", "mercado_total_ultimo_disponivel",
    "mes_mercado_ultimo_disponivel", "data_mercado_ultimo_disponivel", "mercado_total_sazonal_t12",
    "mercado_total_media_3m", "n_modelos_elegiveis", "n_elegiveis_com_rotulo", "n_elegiveis_sem_rotulo",
    "n_inelegiveis_com_rotulo", "n_modelos_rotulados_autoo", "unidades_elegiveis_rotuladas",
    "unidades_rotuladas_autoo", "cobertura_elegiveis_mercado", "cobertura_todos_modelos_mercado",
    "diferenca_mercado_menos_modelos", "n_rotulos_treino_disponiveis", "ultimo_mes_rotulo_treino",
    "n_rotulos_passados_aguardando_publicacao", *SERIES,
)


@dataclass(frozen=True)
class Venda:
    mes: date
    valor: int | None
    disponibilidade: date | None
    tipo_data: str
    fonte_disponibilidade: str
    categoria: str
    data_categoria: date | None
    fonte: str
    linha: int
    situacao: str


@dataclass(frozen=True)
class Indicador:
    mes: date
    valor: float
    publicacao: date
    disponibilidade: date
    flags: str
    linha: int


def mes_iso(mes):
    return mes.isoformat()[:7] if mes else None


def ler_mes(valor):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", valor):
        raise ValueError(f"mês inválido: {valor!r}; use AAAA-MM")
    return date.fromisoformat(f"{valor}-01")


def deslocar(mes, delta):
    ano, indice = divmod(mes.year * 12 + mes.month - 1 + delta, 12)
    return date(ano, indice + 1, 1)


def meses_calendario(inicio, fim):
    while inicio <= fim:
        yield inicio
        inicio = deslocar(inicio, 1)


def corte(mes):
    return mes - timedelta(days=1)


def ler_data(valor):
    return date.fromisoformat(valor[:10]) if valor else None


def campos_csv(caminho, obrigatorias):
    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        cabecalho = leitor.fieldnames or []
        faltantes = set(obrigatorias).difference(cabecalho)
        if faltantes or len(set(cabecalho)) != len(cabecalho):
            raise ValueError(f"{caminho}: cabeçalho inválido (colunas ausentes: {sorted(faltantes)})")
        linha = 2
        for registro in leitor:
            if None in registro or any(valor is None for valor in registro.values()):
                raise ValueError(f"{caminho}:{linha}: quantidade de campos difere do cabeçalho")
            yield linha, {chave: valor.strip() for chave, valor in registro.items()}
            linha = leitor.line_num + 1


def data_venda(mes, registro, modo):
    informada = (registro.get("data_disponibilidade_alvo") or registro.get("data_disponibilidade") or
                 registro.get("data_publicacao") or registro.get("disponivel_em"))
    informada = ler_data(informada)
    mes_seguinte = deslocar(mes, 1)
    tipo = (registro.get("tipo_data") or registro.get("tipo_data_publicacao") or registro.get("disponibilidade") or
            "informada_pela_coleta")
    fonte = registro.get("fonte_disponibilidade_url") or registro.get("fonte_publicacao_url") or ""
    aproximada = "simul" in tipo.lower() or "estim" in tipo.lower()
    if modo == "reconstrucao":
        # Uma republicação tardia não representa o instante hipotético do fechamento original.
        if informada is None or informada >= deslocar(mes, 2):
            return mes_seguinte.replace(day=DIA_FECHAMENTO_SIMULADO), "simulada_dia_10_mes_seguinte", ""
    elif informada is None or aproximada:
        captura = registro.get("coletado_em_utc") or registro.get("data_coleta")
        confirmada = ler_data(captura)
        if confirmada is None or confirmada < mes_seguinte:
            return None, "sem_data_verificavel", ""
        return confirmada, "captura_do_snapshot", ""
    if informada < mes_seguinte:
        raise ValueError("data de disponibilidade anterior ao fechamento do mês completo")
    return informada, tipo, fonte


def ler_vendas(caminho, modo, mercado=False, evidencias_mercado=None):
    resultado = {}
    colunas = ("mes", "unidades") if mercado else (*CHAVE, "unidades")
    for linha, registro in campos_csv(caminho, colunas):
        try:
            mes = ler_mes(registro["mes"])
            chave = mes if mercado else (mes, registro["marca"], registro["modelo_base"])
            if not mercado and (not chave[1] or not chave[2]):
                raise ValueError("marca ou modelo-base em branco")
            if chave in resultado:
                raise ValueError(f"chave repetida: {chave!r}")
            valor = int(registro["unidades"]) if registro["unidades"] else None
            if valor is not None and (valor < 0 or (mercado and valor == 0)):
                raise ValueError("volume inválido")
            referencia = (evidencias_mercado or {}).get(mes)
            if mercado and referencia and valor == referencia[0]:
                registro.update(data_disponibilidade=referencia[1], tipo_data="total_contemporaneo_fenabrave_coincidente",
                                fonte_disponibilidade_url=referencia[2])
            disp, tipo, fonte_disp = data_venda(mes, registro, modo) if valor is not None else (None, "", "")
            fonte = (registro.get("fonte_url") or registro.get("url_fonte") or registro.get("url") or
                     registro.get("fonte", ""))
            if valor is not None and not fonte:
                raise ValueError("valor observado sem fonte (coluna fonte, url_fonte ou url)")
            situacao = registro.get("situacao") or ("publicado" if valor is not None else "celula_vazia")
            resultado[chave] = Venda(mes, valor, disp, tipo, fonte_disp, registro.get("categoria", ""),
                                     ler_data(registro.get("data_disponibilidade_categoria")), fonte, linha, situacao)
        except ValueError as erro:
            raise ValueError(f"{caminho}:{linha}: {erro}") from erro
    return resultado


def ler_indicadores(caminho, modo):
    resultado = {serie: {} for serie in SERIES}
    for linha, registro in campos_csv(caminho, ("serie", "mes_referencia", "data_publicacao", "valor")):
        try:
            serie = registro["serie"].lower()
            if serie not in resultado:
                raise ValueError(f"série desconhecida: {serie!r}")
            mes = ler_mes(registro["mes_referencia"])
            publicacao = ler_data(registro["data_publicacao"])
            numero = registro.get("renda_variacao_12m_pct", "") if serie == "renda" else registro["valor"]
            if not numero or publicacao is None or registro.get("erro_conhecido") == "1":
                continue
            if publicacao < mes:
                raise ValueError("publicação anterior ao início do mês de referência")
            valor = float(numero.replace(",", "."))
            if not isfinite(valor):
                raise ValueError("valor não finito")
            versao = ler_data(registro.get("data_disponibilidade_valor") or registro.get("data_versao") or
                             registro.get("data_revisao"))
            if serie == "renda":
                versao = ler_data(registro.get("data_disponibilidade_renda_variacao")) or versao
            flags = "|".join(f"{campo}={conteudo}" for campo, conteudo in registro.items()
                             if conteudo and any(termo in campo for termo in ("flag", "vintage", "revis", "tipo_data", "data_estimada")))
            # Um valor cuja revisão é explicitamente conhecida só entra após a data dessa versão.
            chaves_revisao = ("revisado", "valor_revisado", "flag_revisado")
            revisado = any(registro.get(campo, "").lower() in {"1", "sim", "true"} for campo in chaves_revisao)
            revisado |= bool(re.search(r"(?:^|[=|;, ])(?:revisado|valor_revisado)(?:$|[|;, ])", flags.lower()))
            sem_evidencia = registro.get("data_estimada") == "1" or registro.get("vintage_verificada") == "0"
            if (revisado and versao is None) or (sem_evidencia and modo == "estrito"):
                coletado = registro.get("data_coleta", "")
                if not coletado and versao is None:
                    continue
                # Uma data de divulgação estimada não basta para datar a versão histórica.
                versao = max(d for d in (versao, ler_data(coletado)) if d is not None)
                flags = f"{flags}|disponibilidade_valor=versao_ou_coleta"
            if modo == "reconstrucao" and sem_evidencia:
                versao = publicacao
                flags = f"{flags}|simulacao_vintage=1"
            disponibilidade = max(publicacao, versao or publicacao)
            chave = (mes, disponibilidade)
            if chave in resultado[serie]:
                raise ValueError(f"versão repetida de {serie} para {chave!r}")
            resultado[serie][chave] = Indicador(mes, valor, publicacao, disponibilidade, flags, linha)
        except ValueError as erro:
            raise ValueError(f"{caminho}:{linha}: {erro}") from erro
    return {serie: sorted(versoes.values(), key=lambda r: (r.mes, r.disponibilidade), reverse=True)
            for serie, versoes in resultado.items()}


def ultimo_indicador(versoes, mes, data, inicio):
    return next((r for r in versoes if inicio <= r.mes < mes and r.disponibilidade <= data), None)


def historico_disponivel(registros, mes, data):
    return {r.mes: r for r in registros if r.mes < mes and r.disponibilidade and r.disponibilidade <= data}


def valor(registro):
    return registro.valor if registro else None


def media(registros):
    return mean(r.valor for r in registros) if registros else None


def janela(historico, mes, n):
    return [historico[ref] for delta in range(-n-1, -1) if (ref := deslocar(mes, delta)) in historico]


def elegibilidade(hist3, hist6):
    if len(hist6) < MESES_OBSERVADOS_MINIMOS:
        return "historico_recente_insuficiente"
    if not any(r.valor > 0 for r in hist3):
        return "sem_atividade_recente_observada"
    if sum(r.valor for r in hist6) < VOLUME_MINIMO:
        return "volume_recente_abaixo_minimo"
    return ""


def atributos_mercado(historico, mes):
    ultimo = max(historico.values(), key=lambda r: r.mes, default=None)
    return {
        "mercado_total_ultimo_disponivel": valor(ultimo),
        "mes_mercado_ultimo_disponivel": mes_iso(ultimo.mes) if ultimo else None,
        "data_mercado_ultimo_disponivel": ultimo.disponibilidade if ultimo else None,
        "tipo_data_mercado_ultimo_disponivel": ultimo.tipo_data if ultimo else None,
        "mercado_total_sazonal_t12": valor(historico.get(deslocar(mes, -12))),
        "mercado_total_media_3m": media(janela(historico, mes, 3)),
        "data_max_historico_mercado": max((r.disponibilidade for r in historico.values()), default=None),
    }


def atributos_modelo(historico, mercado, mes, data):
    ultimos = sorted(historico.values(), key=lambda r: r.mes, reverse=True)
    ultimo = ultimos[0] if ultimos else None
    categoria = next((r for r in ultimos if r.categoria and r.data_categoria and r.data_categoria <= data), None)
    hist3, hist6 = janela(historico, mes, 3), janela(historico, mes, 6)
    pares = [r for r in hist3 if r.mes in mercado]
    motivo = elegibilidade(hist3, hist6)
    return {
        "categoria": categoria.categoria if categoria else None,
        "mes_categoria": mes_iso(categoria.mes) if categoria else None,
        "data_categoria": max(categoria.disponibilidade, categoria.data_categoria) if categoria else None,
        "unidades_ultimo_disponivel": valor(ultimo),
        "mes_ultimo_disponivel": mes_iso(ultimo.mes) if ultimo else None,
        "data_ultimo_disponivel": ultimo.disponibilidade if ultimo else None,
        "defasagem_ultimo_disponivel": (mes.year - ultimo.mes.year) * 12 + mes.month - ultimo.mes.month if ultimo else None,
        "unidades_t1": valor(historico.get(deslocar(mes, -1))),
        "unidades_t2": valor(historico.get(deslocar(mes, -2))),
        "unidades_t3": valor(historico.get(deslocar(mes, -3))),
        "unidades_sazonal_t12": valor(historico.get(deslocar(mes, -12))),
        "unidades_media_3m": media(hist3),
        "unidades_media_6m": media(hist6),
        "n_meses_hist_6m": len(hist6),
        "unidades_soma_6m": sum(r.valor for r in hist6),
        "participacao_recente": sum(r.valor for r in pares) / sum(mercado[r.mes].valor for r in pares) if pares else None,
        "meses_participacao_recente": "|".join(mes_iso(r.mes) for r in pares),
        "data_max_historico_modelo": max((r.disponibilidade for r in ultimos), default=None),
        "observacoes_historico_modelo_com_data_simulada": sum("simul" in r.tipo_data.lower() for r in ultimos),
        "elegivel": int(not motivo),
        "motivo_inelegibilidade": motivo,
    }


def atributos_macro(indicadores, mes, data, inicio):
    atributos = {}
    for serie, versoes in indicadores.items():
        ref = ultimo_indicador(versoes, mes, data, inicio)
        atributos.update({
            serie: valor(ref),
            f"{serie}_mes_referencia": mes_iso(ref.mes) if ref else None,
            f"{serie}_data_publicacao": ref.publicacao if ref else None,
            f"{serie}_data_disponibilidade": ref.disponibilidade if ref else None,
            f"{serie}_linha_csv": ref.linha if ref else None,
            f"{serie}_flags": ref.flags if ref else None,
        })
    return atributos


def rotulo(registro, elegivel):
    observado = registro is not None and registro.valor is not None
    return {
        "unidades": valor(registro),
        "data_disponibilidade_alvo": registro.disponibilidade if registro else None,
        "tipo_data_alvo": registro.tipo_data if registro else None,
        "fonte_disponibilidade_alvo": registro.fonte_disponibilidade if registro else None,
        "fonte_alvo": registro.fonte if registro else None,
        "linha_alvo_csv": registro.linha if registro else None,
        "situacao_rotulo": registro.situacao if registro else "sem_linha_alvo",
        "categoria_catalogo_alvo": registro.categoria if registro else None,
        "rotulo_observado": int(observado),
        "status_amostra": ("elegivel" if elegivel else "inelegivel") + ("_com_rotulo" if observado else "_sem_rotulo"),
    }


def construir(vendas, indicadores, totais, inicio, fim, modo):
    por_modelo = defaultdict(list)
    por_mes = defaultdict(dict)
    primeira_disponibilidade = {}
    for (mes, marca, modelo), registro in vendas.items():
        if inicio <= mes <= fim:
            chave = marca, modelo
            por_mes[mes][chave] = registro
            if registro.disponibilidade:
                por_modelo[chave].append(registro)
                atual = primeira_disponibilidade.get(chave, registro.disponibilidade)
                primeira_disponibilidade[chave] = min(atual, registro.disponibilidade)
    mercado = {mes: r for mes, r in totais.items() if inicio <= mes <= fim}
    painel, mensal = [], []
    anteriores_elegiveis = []
    for mes in meses_calendario(inicio, fim):
        data = corte(mes)
        hist_mercado = historico_disponivel(mercado.values(), mes, data)
        atr_mercado = atributos_mercado(hist_mercado, mes)
        atr_macro = atributos_macro(indicadores, mes, data, inicio)
        observados = por_mes[mes]
        conhecidos = {chave for chave, primeira in primeira_disponibilidade.items() if primeira <= data}
        # Linhas de alvo desconhecidas no corte servem para medir a cobertura ex post.
        # A seleção pode incluir apenas modelos descobertos a tempo, com histórico suficiente.
        chaves = sorted(conhecidos | observados.keys())
        linhas = []
        for marca, modelo in chaves:
            historico = historico_disponivel(por_modelo[marca, modelo], mes, data)
            atr = atributos_modelo(historico, hist_mercado, mes, data)
            linhas.append({"mes": mes_iso(mes), "marca": marca, "modelo_base": modelo, "data_corte": data,
                           "modo_disponibilidade": modo, "mes_do_ano": mes.month, **atr, **atr_mercado, **atr_macro,
                           **rotulo(observados.get((marca, modelo)), atr["elegivel"])})
        alvo_mercado = mercado.get(mes)
        rotulados = [r for r in linhas if r["rotulo_observado"]]
        elegiveis = [r for r in linhas if r["elegivel"]]
        elegiveis_rotulados = [r for r in elegiveis if r["rotulo_observado"]]
        disponiveis = [(referencia, d) for referencia, d in anteriores_elegiveis if d and d <= data]
        soma_rotulos = sum(r["unidades"] for r in rotulados)
        soma_elegiveis = sum(r["unidades"] for r in elegiveis_rotulados)
        total = valor(alvo_mercado)
        mensal.append({
            "mes": mes_iso(mes), "data_corte": data, "modo_disponibilidade": modo, **atr_mercado,
            "total_mercado_alvo": total,
            "data_disponibilidade_mercado_alvo": alvo_mercado.disponibilidade if alvo_mercado else None,
            "tipo_data_mercado_alvo": alvo_mercado.tipo_data if alvo_mercado else None,
            "fonte_mercado_alvo": alvo_mercado.fonte if alvo_mercado else None,
            "n_modelos_elegiveis": len(elegiveis), "n_elegiveis_com_rotulo": len(elegiveis_rotulados),
            "n_elegiveis_sem_rotulo": len(elegiveis) - len(elegiveis_rotulados),
            "n_inelegiveis_com_rotulo": len(rotulados) - len(elegiveis_rotulados),
            "n_modelos_rotulados_autoo": len(rotulados),
            "unidades_elegiveis_rotuladas": soma_elegiveis,
            "unidades_rotuladas_autoo": soma_rotulos,
            "cobertura_elegiveis_mercado": soma_elegiveis / total if total else None,
            "cobertura_todos_modelos_mercado": soma_rotulos / total if total else None,
            "diferenca_mercado_menos_modelos": total - soma_rotulos if total else None,
            "n_rotulos_treino_disponiveis": len(disponiveis),
            "ultimo_mes_rotulo_treino": max((ref for ref, _ in disponiveis), default=None),
            "n_rotulos_passados_aguardando_publicacao": len(anteriores_elegiveis) - len(disponiveis),
            **{serie: atr_macro[serie] for serie in SERIES},
        })
        anteriores_elegiveis.extend((mes_iso(mes), r["data_disponibilidade_alvo"]) for r in elegiveis_rotulados)
        painel.extend(linhas)
    return painel, mensal


def escrever_csv(caminho, campos, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=caminho.parent, delete=False) as arquivo:
        temporario = Path(arquivo.name)
        try:
            escritor = csv.DictWriter(arquivo, fieldnames=campos, extrasaction="ignore", lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(linhas)
        except BaseException:
            temporario.unlink(missing_ok=True)
            raise
    temporario.replace(caminho)


def escrever_contrato(destino):
    rel = destino / "painel"
    rel.mkdir(parents=True, exist_ok=True)
    esquema = {
        "versao": 1,
        "chave": list(CHAVE),
        "alvo": "unidades",
        "A": list(ATRIBUTOS),
        "B": [*ATRIBUTOS, *MACRO],
        "categoricas": ["marca", "modelo_base"],
        "baselines": BASELINES,
        "painel_historico": "painel.csv",
        "painel_treino_desde_2020": "painel/painel_treino_desde_2020.csv",
        "painel_reconstrucao": "painel/painel_reconstrucao.csv",
        "painel_reconstrucao_treino_desde_2020": "painel/painel_reconstrucao_treino_desde_2020.csv",
        "mercado_historico": "painel/mercado_mensal.csv",
        "mercado_treino_desde_2020": "painel/mercado_mensal_treino_desde_2020.csv",
        "mercado_reconstrucao": "painel/mercado_mensal_reconstrucao.csv",
        "mercado_reconstrucao_treino_desde_2020": "painel/mercado_mensal_reconstrucao_treino_desde_2020.csv",
        "inicio_historico_treino": INICIO_TREINO,
        "filtro_treino": "elegivel == 1 AND unidades IS NOT NULL AND mes < mes_previsto AND data_disponibilidade_alvo <= corte_da_previsao",
        "filtro_avaliacao": "elegivel == 1 AND unidades IS NOT NULL no mês-alvo; elegíveis sem rótulo entram nas contagens de cobertura",
        "corte": "último dia civil anterior ao mês-alvo; publicações do dia do corte entram no fim do dia",
        "data_venda_sem_publicacao": {"estrito": "data do snapshot coletado; indisponível sem evidência datada",
                                       "reconstrucao": "dia 10 do mês seguinte, contrafactual"},
        "elegibilidade": {"janela": "t−7 a t−2", "meses_observados_minimos": MESES_OBSERVADOS_MINIMOS,
                          "unidades_minimas": VOLUME_MINIMO, "atividade": "volume positivo em t−4 a t−2"},
    }
    (rel / "esquema.json").write_text(json.dumps(esquema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    definicoes = {**CONTROLE, **ATRIBUTOS, **MACRO}
    lin = []
    for nome in COLUNAS:
        tipo, descricao = definicoes[nome]
        papel = "A e B" if nome in ATRIBUTOS else "B" if nome in MACRO else "controle"
        lin.append({"campo": nome, "tipo": tipo, "papel": papel, "descricao": descricao})
    escrever_csv(destino / "dicionario.csv", ("campo", "tipo", "papel", "descricao"), lin)
