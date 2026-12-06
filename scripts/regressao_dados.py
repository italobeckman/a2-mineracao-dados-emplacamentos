"""Entrada do experimento e universos de previsão e de pontuação."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


CHAVE = ["mes", "marca", "modelo_base"]
ULTIMO = "unidades_ultimo_disponivel"
SAZONAL = "unidades_sazonal_t12"
PARTICIPACAO = "participacao_recente"
MERCADO = "mercado_total_ultimo_disponivel"
TESTE = tuple(pd.period_range("2025-10", "2026-09", freq="M").astype(str))
INICIO_CURTO = "2021-02"


@dataclass
class Dados:
    tabelas: dict[str, dict[str, pd.DataFrame]]
    atributos: dict[str, dict[str, list[str]]]
    inicios: dict[str, str]
    sha256_entradas: dict[str, str]
    motivos_indisponibilidade: dict[str, str]


def ler_csv(caminho):
    with caminho.open(encoding="utf-8-sig") as arquivo:
        cabecalho = arquivo.readline()
    separador = ";" if cabecalho.count(";") > cabecalho.count(",") else ","
    return pd.read_csv(caminho, sep=separador, low_memory=False)


def ler_atributos(caminho):
    esquema = json.loads(caminho.read_text(encoding="utf-8"))
    por_cenario = {cenario: esquema[cenario] for cenario in ("A", "B")}
    reservadas = {"mes", "unidades", "data_corte", "data_disponibilidade_alvo", "status_amostra", "elegivel"}
    for cenario, atributos in por_cenario.items():
        if not isinstance(atributos, list) or not atributos or any(not isinstance(a, str) for a in atributos):
            raise ValueError(f"O esquema {cenario} deve conter uma lista de nomes de atributos.")
        if len(set(atributos)) != len(atributos) or reservadas.intersection(atributos):
            raise ValueError(f"O esquema {cenario} tem atributos duplicados ou reservados.")
    if not set(por_cenario["A"]) < set(por_cenario["B"]):
        raise ValueError("O cenário B deve conter todos os atributos A e ao menos um indicador adicional.")
    return por_cenario, esquema


def colunas_numericas(painel, nomes):
    for nome in nomes:
        valores = pd.to_numeric(painel[nome], errors="raise")
        if np.isinf(valores.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"Valor infinito em {nome}.")
        painel[nome] = valores.astype(float)


def validar_painel(painel, atributos):
    obrigatorias = set(CHAVE + ["unidades", "elegivel", "data_corte", "data_disponibilidade_alvo",
                               ULTIMO, SAZONAL, PARTICIPACAO, MERCADO]) | set(atributos["B"])
    ausentes = sorted(obrigatorias.difference(painel.columns))
    if ausentes:
        raise ValueError(f"Colunas ausentes do painel: {', '.join(ausentes)}")
    if painel[CHAVE].isna().any().any() or painel.duplicated(CHAVE).any():
        raise ValueError("A chave mês, marca e modelo-base deve ser preenchida e única.")
    if not painel["mes"].astype(str).str.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("Os meses devem estar no formato YYYY-MM.")
    elegivel = painel["elegivel"].astype(str).str.strip().str.lower().map(
        {"0": False, "1": True, "0.0": False, "1.0": True, "false": False, "true": True}
    )
    if elegivel.isna().any():
        raise ValueError("A coluna elegivel deve conter apenas valores booleanos.")
    painel = painel.loc[elegivel].copy()
    if painel.empty:
        raise ValueError("O painel não contém observações elegíveis.")
    for nome in ("data_corte", "data_disponibilidade_alvo"):
        painel[nome] = pd.to_datetime(painel[nome], format="%Y-%m-%d", errors="raise")
    corte = painel["data_corte"]
    publicacao = painel["data_disponibilidade_alvo"]
    data_mes = pd.to_datetime(painel["mes"] + "-01", format="%Y-%m-%d")
    if corte.isna().any() or (corte >= data_mes).any() or painel.groupby("mes")["data_corte"].nunique().max() != 1:
        raise ValueError("Cada mês deve ter um único corte anterior ao primeiro dia do mês-alvo.")
    colunas_numericas(painel, ["unidades", ULTIMO, SAZONAL, PARTICIPACAO, MERCADO])
    if (painel[["unidades", ULTIMO, SAZONAL, PARTICIPACAO, MERCADO]] < 0).any().any():
        raise ValueError("Unidades e participações publicadas devem ser não negativas.")
    observado = painel["unidades"].notna()
    if (observado & (publicacao.isna() | (publicacao <= corte))).any():
        raise ValueError("Os alvos observados precisam de disponibilidade posterior ao próprio corte.")
    if not set(TESTE).issubset(painel.loc[observado, "mes"]):
        raise ValueError("A janela externa deve conter alvos elegíveis observados nos 12 meses de out/2025 a set/2026.")
    for nome in atributos["B"]:
        if pd.api.types.is_numeric_dtype(painel[nome]):
            colunas_numericas(painel, [nome])
    return painel.sort_values(CHAVE).reset_index(drop=True)


def preparar_referencias(painel):
    painel["ref_ultimo"] = painel[ULTIMO].fillna(0)
    painel["ref_sazonal"] = painel[SAZONAL].fillna(painel["ref_ultimo"])
    soma_recente = painel.groupby("mes")[PARTICIPACAO].transform("sum")
    principal = painel[PARTICIPACAO].fillna(0).div(soma_recente.where(soma_recente > 0))
    media_recente = painel.get("unidades_media_3m", painel["ref_ultimo"]).fillna(painel["ref_ultimo"])
    soma_media = media_recente.groupby(painel["mes"]).transform("sum")
    alternativa = media_recente.div(soma_media.where(soma_media > 0))
    uniforme = 1 / painel.groupby("mes")["marca"].transform("size")
    painel["peso_participacao"] = principal.fillna(alternativa).fillna(uniforme)
    ultimo = painel["ref_ultimo"]
    painel["faixa_volume"] = np.select([ultimo == 0, ultimo < 100, ultimo < 1000],
                                             ["0", "1–99", "100–999"], default="1000+")


def agregar_totais(painel, atributos):
    grupos = painel.groupby("mes", sort=True)
    totais = grupos.agg(
        data_corte=("data_corte", "first"), data_disponibilidade_alvo=("data_disponibilidade_alvo", "max"),
        elegiveis=("marca", "size"), observados=("unidades", "count"),
        ref_ultimo=("ref_ultimo", "sum"), ref_sazonal=("ref_sazonal", "sum"),
        mercado_publicado=(MERCADO, "first"),
    )
    totais["unidades_observadas"] = grupos["unidades"].sum(min_count=1)
    completos = totais["elegiveis"].eq(totais["observados"])
    totais["unidades"] = totais["unidades_observadas"].where(completos)
    totais["peso_observado"] = painel.loc[painel["unidades"].notna()].groupby("mes")["peso_participacao"].sum()
    totais["cobertura_sazonal"] = grupos[SAZONAL].count().div(totais["elegiveis"])
    totais["mes_calendario"] = totais.index.str[-2:]
    comuns = ["ref_ultimo", "ref_sazonal", "mercado_publicado", "cobertura_sazonal", "elegiveis", "mes_calendario"]
    mercados = [a for a in atributos["A"] if a.startswith(("mercado_", "total_mercado")) and a != MERCADO]
    macro = [a for a in atributos["B"] if a not in atributos["A"]]
    for nome in mercados + macro:
        if grupos[nome].nunique().max() > 1:
            raise ValueError(f"O atributo mensal {nome} tem valores divergentes no mesmo mês.")
        totais[nome] = grupos[nome].first()
    medias = [a for a in ("unidades_media_3m", "unidades_media_6m", "unidades_t2", "unidades_t3") if a in atributos["A"]]
    for nome in medias:
        totais[nome] = grupos[nome].sum(min_count=1)
    comuns += mercados
    comuns += medias
    return totais.reset_index(), {"A": comuns, "B": comuns + macro}


def inicio_longo(painel, mercado, esquema):
    inicio = esquema.get("inicio_treino_longo") or esquema.get("primeiro_mes_aquecido")
    if inicio is None:
        inicio = (pd.Period(mercado["mes"].min(), freq="M") + 13).strftime("%Y-%m")
    candidatas = painel.loc[(painel["mes"] >= inicio) & painel["unidades"].notna(), "mes"]
    if candidatas.empty or candidatas.min() >= INICIO_CURTO:
        raise ValueError("O início longo deve acrescentar meses observados anteriores ao início do treino curto.")
    return candidatas.min()


def preparar_mercado(caminho, painel, atributos_modelos):
    mercado = ler_csv(caminho).rename(columns={"total_mercado_alvo": "unidades",
                                              "data_disponibilidade_mercado_alvo": "data_disponibilidade_alvo"})
    sazonais = ["mercado_total_sazonal_t12", "mercado_total_media_3m"]
    macro = [a for a in atributos_modelos["B"] if a not in atributos_modelos["A"] and a in mercado]
    faltam_macro = set(("juros", "renda", "desocupacao")) - set(macro)
    if faltam_macro:
        raise ValueError(f"Indicadores mensais ausentes ou fora do esquema B: {sorted(faltam_macro)}")
    colunas_numericas(mercado, ["unidades", MERCADO, *sazonais, *macro])
    if mercado["mes"].duplicated().any() or not mercado["mes"].astype(str).str.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("O mercado deve ter mês YYYY-MM único.")
    if (mercado[["unidades", MERCADO, *sazonais]] < 0).any().any():
        raise ValueError("Os totais nacionais devem ser não negativos.")
    observado = mercado["unidades"].notna()
    mercado["data_disponibilidade_alvo"] = pd.to_datetime(mercado["data_disponibilidade_alvo"], format="%Y-%m-%d")
    ultimo_dia = pd.to_datetime(mercado["mes"] + "-01", format="%Y-%m-%d") - pd.Timedelta(days=1)
    cortes_painel = painel.groupby("mes")["data_corte"].first()
    mercado["data_corte"] = mercado["mes"].map(cortes_painel).fillna(ultimo_dia)
    if (observado & (mercado["data_disponibilidade_alvo"].isna()
                    | (mercado["data_disponibilidade_alvo"] <= mercado["data_corte"]))).any():
        raise ValueError("Cada total nacional com alvo observado exige disponibilidade posterior ao corte.")
    mercado["ref_ultimo"] = mercado[MERCADO].fillna(0)
    mercado["ref_sazonal"] = mercado[sazonais[0]].fillna(mercado["ref_ultimo"])
    mercado["mercado_publicado"] = mercado[MERCADO]
    mercado["unidades_observadas"] = mercado["unidades"]
    mercado["observados"] = observado.astype(int)
    mercado["elegiveis"] = 1
    mercado["peso_observado"] = observado.astype(float)
    mercado["mes_calendario"] = mercado["mes"].str[-2:]
    comuns = ["ref_ultimo", "ref_sazonal", sazonais[1], "mes_calendario"]
    return mercado.sort_values("mes").reset_index(drop=True), {"A": comuns, "B": comuns + macro}


def conferir_amostra_externa(longa, curta, nivel):
    chaves = CHAVE + ["unidades", "data_corte", "data_disponibilidade_alvo", "ref_ultimo", "ref_sazonal", "peso_participacao"]
    if nivel != "modelo":
        chaves = ["mes", "unidades_observadas", "data_corte", "data_disponibilidade_alvo", "ref_ultimo", "ref_sazonal",
                  "elegiveis", "observados", "peso_observado"]
    primeiro = longa.loc[longa["mes"].isin(TESTE), chaves].reset_index(drop=True)
    segundo = curta.loc[curta["mes"].isin(TESTE), chaves].reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(primeiro, segundo, check_dtype=False, rtol=1e-10, atol=1e-10)
    except AssertionError as exc:
        raise ValueError(f"Os painéis curto e longo divergem na amostra ou nas referências externas de {nivel}.") from exc


def caminho_padrao(raiz):
    base = raiz / "dados_autoo"
    return {"modelo_longo": base / "painel.csv", "modelo_curto": base / "painel/painel_treino_desde_2020.csv",
            "mercado_longo": base / "painel/mercado_mensal.csv", "mercado_curto": base / "painel/mercado_mensal_treino_desde_2020.csv",
            "esquema": base / "painel/esquema.json"}


def hash_arquivo(caminho):
    with caminho.open("rb") as arquivo:
        return hashlib.file_digest(arquivo, "sha256").hexdigest()


def carregar(raiz: Path, caminhos):
    atributos_modelos, esquema = ler_atributos(caminhos["esquema"])
    tabelas = {nivel: {} for nivel in ("modelo", "total_direto", "total_nacional")}
    for historico in ("curto", "longo"):
        painel = validar_painel(ler_csv(caminhos[f"modelo_{historico}"]), atributos_modelos)
        preparar_referencias(painel)
        tabelas["modelo"][historico] = painel
        totais, atributos_totais = agregar_totais(painel, atributos_modelos)
        mercado, atributos_mercado = preparar_mercado(caminhos[f"mercado_{historico}"], painel, atributos_modelos)
        tabelas["total_direto"][historico] = totais
        tabelas["total_nacional"][historico] = mercado
    for nivel, por_historico in tabelas.items():
        conferir_amostra_externa(por_historico["longo"], por_historico["curto"], nivel)
        por_historico["curto_atributos_longos"] = por_historico["longo"]
    inicios = {"curto": INICIO_CURTO, "curto_atributos_longos": INICIO_CURTO,
               "longo": inicio_longo(tabelas["modelo"]["longo"], tabelas["total_nacional"]["longo"], esquema)}
    atributos = {"modelo": atributos_modelos, "total_direto": atributos_totais, "total_nacional": atributos_mercado}
    hashes = {str(caminho.relative_to(raiz) if caminho.is_relative_to(raiz) else caminho): hash_arquivo(caminho)
              for caminho in caminhos.values()}
    mercado = tabelas["total_nacional"]["longo"]
    externo = mercado.loc[mercado["mes"].isin(TESTE)]
    motivo = {}
    if len(externo) != len(TESTE) or externo["unidades"].isna().any():
        motivo["total_nacional"] = "Faltam alvos nacionais em um ou mais meses externos."
    elif externo[MERCADO].isna().any() or externo[MERCADO].eq(0).any():
        motivo["total_nacional"] = "Falta uma referência nacional publicada e utilizável em um ou mais cortes externos."
    return Dados(tabelas, atributos, inicios, hashes, motivo)


def meses_validacao(dados, quantidade):
    mercado = dados.tabelas["total_nacional"]["longo"].set_index("mes")
    primeiro_corte = mercado.loc[TESTE[0], "data_corte"]
    candidatos = []
    for nivel in ("total_direto", "total_nacional"):
        if nivel in dados.motivos_indisponibilidade:
            continue
        for historico in ("curto", "longo"):
            totais = dados.tabelas[nivel][historico].set_index("mes")
            anteriores = totais.index.to_series().lt(TESTE[0])
            publicados = totais["data_disponibilidade_alvo"].le(primeiro_corte)
            candidatos.append(set(totais.index[anteriores & publicados & totais["unidades_observadas"].notna()]))
    elegiveis = sorted(set.intersection(*candidatos))
    if len(elegiveis) < quantidade:
        raise ValueError("Faltam meses com rótulos disponíveis antes do primeiro corte externo para a validação.")
    return tuple(elegiveis[-quantidade:])


def cobertura_externa(dados):
    painel = dados.tabelas["total_direto"]["longo"]
    mercado = dados.tabelas["total_nacional"]["longo"]
    atributos = ["mes", "unidades", "n_inelegiveis_com_rotulo", "unidades_rotuladas_autoo", "tipo_data_mercado_alvo"]
    nacional = mercado[[a for a in atributos if a in mercado]].rename(columns={"unidades": "total_nacional"})
    cobertura = (painel.loc[painel["mes"].isin(TESTE), ["mes", "data_corte", "elegiveis", "observados",
                                                       "unidades_observadas", "peso_observado", "cobertura_sazonal"]]
                 .rename(columns={"unidades_observadas": "unidades_elegiveis_observadas"})
                 .merge(nacional, on="mes", how="left", validate="one_to_one"))
    cobertura["elegiveis_sem_rotulo"] = cobertura["elegiveis"] - cobertura["observados"]
    cobertura["cobertura_unidades_pct"] = 100 * cobertura["unidades_elegiveis_observadas"] / cobertura["total_nacional"]
    cobertura["unidades_fora_da_amostra"] = cobertura["total_nacional"] - cobertura["unidades_elegiveis_observadas"]
    return cobertura
