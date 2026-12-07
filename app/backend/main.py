"""API FastAPI e servidor do frontend Emplacamotors (previsão de emplacamentos).

Protocolo temporal respeitado em todas as rotas:
- Apenas meses do período de teste (`2025-10` a `2026-09`) são oferecidos e aceitos
  para previsão (`/catalogo`, `/prever`, `/meses`). Meses anteriores permanecem em
  `painel_app.csv` apenas para o gráfico da série histórica real.
- O Panorama (`/catalogo`) usa as previsões da avaliação mês a mês (janela expansível)
  em `app/dados/previsoes_teste_app.csv`, garantindo paridade exata (1.706 linhas e
  mesmo WMAPE) com a aba Métricas (`/metricas`).
- A aba Prever (`/prever`) usa o modelo único serializado (`modelo_emplacamentos.pkl`,
  treinado até ago/2025 com corte em 2025-09-30) para permitir a edição de atributos
  no bloco avançado, e devolve ao lado a previsão da avaliação mês a mês quando existir,
  o peso de cada atributo (SHAP, `explicacao.py`) e as métricas do carro no teste.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from .explicacao import explicar_linha

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELO_PATH = BASE_DIR / "models" / "modelo_emplacamentos.pkl"
METADADOS_PATH = BASE_DIR / "models" / "metadados.json"
METRICAS_PATH = BASE_DIR / "models" / "metricas.json"
PAINEL_PATH = BASE_DIR / "dados" / "painel_app.csv"
PREVISOES_TESTE_PATH = BASE_DIR / "dados" / "previsoes_teste_app.csv"
IMPORTANCIA_PATH = BASE_DIR / "models" / "importancia.json"
FUTURO_META_PATH = BASE_DIR / "models" / "futuro.json"
PAINEL_FUTURO_PATH = BASE_DIR / "dados" / "painel_futuro.csv"
SOCIOECONOMICOS = ["juros", "renda", "desocupacao"]

INICIO_TESTE = "2025-10"
FIM_TESTE = "2026-09"
MESES_TESTE_VALIDOS: list[str] = [
    p.strftime("%Y-%m") for p in pd.period_range(INICIO_TESTE, FIM_TESTE, freq="M")
]
MESES_TESTE_SET: set[str] = set(MESES_TESTE_VALIDOS)


def _carregar_artefatos() -> (
    tuple[Any, dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame, list[str]]
):
    """Carrega modelo, metadados, métricas, painel e previsões mês a mês na inicialização."""
    for caminho, rotulo in (
        (METADADOS_PATH, "metadados"),
        (MODELO_PATH, "modelo"),
        (PAINEL_PATH, "dados do painel"),
        (PREVISOES_TESTE_PATH, "previsões da avaliação mês a mês"),
    ):
        if not caminho.exists():
            raise RuntimeError(f"Arquivo de {rotulo} não encontrado: {caminho}")

    metadados = json.loads(METADADOS_PATH.read_text(encoding="utf-8"))
    atributos = list(metadados.get("atributos") or [])
    if not atributos:
        raise RuntimeError("`metadados.json` precisa conter a lista não vazia `atributos`.")

    metricas = (
        json.loads(METRICAS_PATH.read_text(encoding="utf-8"))
        if METRICAS_PATH.exists()
        else {}
    )

    modelo = joblib.load(MODELO_PATH)

    painel = pd.read_csv(PAINEL_PATH, low_memory=False)
    for col in ("marca", "modelo_base", "mes"):
        if col in painel.columns:
            painel[col] = painel[col].astype(str).str.strip()

    faltando = [col for col in atributos if col not in painel.columns]
    if faltando:
        raise RuntimeError(
            f"Colunas exigidas pelo modelo ausentes em {PAINEL_PATH.name}: {faltando}"
        )

    previsoes_teste = pd.read_csv(PREVISOES_TESTE_PATH, low_memory=False)
    for col in ("mes", "marca", "modelo_base", "modelo"):
        if col in previsoes_teste.columns:
            previsoes_teste[col] = previsoes_teste[col].astype(str).str.strip()

    return modelo, metadados, metricas, painel, previsoes_teste, atributos


def _valor_json(valor: Any) -> Any:
    """Converte tipos NumPy/pandas e NaN em valores nativos serializáveis em JSON."""
    if valor is None:
        return None
    if isinstance(valor, (float, np.floating)):
        v = float(valor)
        # 8 algarismos significativos: arredondar casas decimais zerava a precisão de
        # atributos pequenos (ex.: participacao_recente = 0,0400265 virava 0,04), e o
        # bloco avançado reenviava o valor arredondado, mudando a previsão sem edição.
        return None if (math.isnan(v) or math.isinf(v)) else float(f"{v:.8g}")
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    if pd.isna(valor):
        return None
    return valor


def _faixa_por_volume(volume: float, faixas: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Localiza a faixa de porte correspondente ao volume mensal de referência."""
    if not faixas:
        return None
    for faixa in faixas:
        maximo = faixa.get("max")
        if maximo is None or volume <= float(maximo):
            return faixa
    return faixas[-1]


def _calcular_erro_tipico(
    marca: str,
    modelo_base: str,
    volume_referencia: float,
    metricas: dict[str, Any],
) -> dict[str, Any]:
    """Regra de erro típico do card e da aba Prever.

    - Se o modelo tem >= `min_meses_erro_proprio` (6) meses no teste: MAE do próprio modelo.
    - Caso contrário: MAE da faixa de porte correspondente ao volume de referência.
    """
    min_meses = int(metricas.get("min_meses_erro_proprio", 6))
    mae_modelos = metricas.get("mae_por_modelo") or {}
    faixas = metricas.get("faixas_porte") or []

    # A faixa exibida vem do volume conhecido no corte deste mês (média de t-7 a t-2),
    # nunca da média do carro no teste inteiro, que usaria meses posteriores ao card.
    faixa = _faixa_por_volume(volume_referencia, faixas)
    nome_faixa = faixa.get("faixa") if faixa else None

    info = mae_modelos.get(f"{marca}|{modelo_base}")
    if info and int(info.get("meses_teste", 0)) >= min_meses:
        n_meses = int(info["meses_teste"])
        return {
            "valor": round(float(info["mae"]), 1),
            "tipo": "proprio",
            "meses_teste": n_meses,
            "faixa_porte": nome_faixa,
            "origem": f"erro médio deste carro nos {n_meses} meses do teste",
        }

    if faixa and faixa.get("mae") is not None:
        return {
            "valor": round(float(faixa["mae"]), 1),
            "tipo": "faixa",
            "meses_teste": int(info["meses_teste"]) if info else 0,
            "faixa_porte": nome_faixa,
            "origem": "erro médio de carros desse porte no teste",
        }

    return {
        "valor": None,
        "tipo": "indisponivel",
        "meses_teste": 0,
        "faixa_porte": None,
        "origem": "erro típico indisponível",
    }


def _construir_catalogo(
    previsoes_teste: pd.DataFrame,
    painel: pd.DataFrame,
    metricas: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]], list[str], str, str]:
    """Monta o catálogo do Panorama a partir das previsões da avaliação mês a mês."""
    df_prev = previsoes_teste[previsoes_teste["mes"].isin(MESES_TESTE_SET)].copy()
    if df_prev.empty:
        raise RuntimeError("Nenhuma previsão do período de teste encontrada em previsoes_teste_app.csv.")

    # Lookup no painel para recuperar última venda conhecida (T-2) e média 6m
    lookup_painel: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
    painel_teste = painel[painel["mes"].isin(MESES_TESTE_SET)]
    for row in painel_teste.itertuples(index=False):
        ult = float(row.unidades_ultimo_disponivel) if pd.notna(row.unidades_ultimo_disponivel) else None
        med6 = float(row.unidades_media_6m) if pd.notna(row.unidades_media_6m) else None
        lookup_painel[(str(row.mes), str(row.marca), str(row.modelo_base))] = (ult, med6)

    meses_catalogo = sorted(df_prev["mes"].unique().tolist())
    mes_padrao = meses_catalogo[-1]
    modelo_avaliacao = str(df_prev["modelo"].iloc[0])
    faixas_nomes = [f["faixa"] for f in (metricas.get("faixas_porte") or [])]

    catalogo_por_mes: dict[str, dict[str, Any]] = {}
    previsao_mensal_map: dict[tuple[str, str, str], dict[str, Any]] = {}

    for mes in meses_catalogo:
        sub = df_prev[df_prev["mes"] == mes]
        itens: list[dict[str, Any]] = []
        total_previsto = 0.0
        total_real = 0.0
        n_com_real = 0
        total_ultima_venda = 0.0

        for row in sub.itertuples(index=False):
            marca = str(row.marca)
            modelo_base = str(row.modelo_base)
            previsto = round(max(0.0, float(row.previsto)), 2)
            total_previsto += previsto

            real = round(float(row.unidades), 2) if pd.notna(row.unidades) else None
            if real is not None:
                total_real += real
                n_com_real += 1

            ult_raw, med6_raw = lookup_painel.get((mes, marca, modelo_base), (None, None))
            ultima_venda = round(ult_raw, 2) if ult_raw is not None else None
            if ultima_venda is not None:
                total_ultima_venda += ultima_venda

            if ultima_venda is not None and ultima_venda > 0:
                variacao_abs = round(previsto - ultima_venda, 2)
                variacao_pct = round(100.0 * (previsto - ultima_venda) / ultima_venda, 1)
            else:
                variacao_abs = None
                variacao_pct = None

            vol_ref = med6_raw if med6_raw is not None else (ultima_venda or previsto)
            erro_tipico = _calcular_erro_tipico(marca, modelo_base, vol_ref, metricas)

            previsao_mensal_map[(mes, marca, modelo_base)] = {
                "previsto": previsto,
                "modelo": str(row.modelo),
            }

            itens.append(
                {
                    "marca": marca,
                    "modelo_base": modelo_base,
                    "mes": mes,
                    "previsto": previsto,
                    "real": real,
                    "ultima_venda": ultima_venda,
                    "variacao_abs": variacao_abs,
                    "variacao_pct": variacao_pct,
                    "erro_tipico": erro_tipico,
                    "faixa_porte": erro_tipico.get("faixa_porte"),
                }
            )

        itens.sort(key=lambda item: item["previsto"], reverse=True)
        catalogo_por_mes[mes] = {
            "mes": mes,
            "mes_padrao": mes_padrao,
            "meses_disponiveis": list(reversed(meses_catalogo)),
            "modelo_avaliacao": modelo_avaliacao,
            "total_previsto": round(total_previsto, 1),
            "total_real": round(total_real, 1) if n_com_real > 0 else None,
            "n_com_real": n_com_real,
            "total_ultima_venda": round(total_ultima_venda, 1),
            "n_modelos": len(itens),
            "marcas": sorted({item["marca"] for item in itens}),
            "faixas_porte": faixas_nomes,
            "itens": itens,
        }

    return catalogo_por_mes, previsao_mensal_map, meses_catalogo, mes_padrao, modelo_avaliacao


modelo, METADADOS, METRICAS, PAINEL, PREVISOES_TESTE, ATRIBUTOS = _carregar_artefatos()
(
    CATALOGO_POR_MES,
    PREVISAO_MENSAL_MAP,
    MESES_CATALOGO,
    MES_PADRAO_CATALOGO,
    MODELO_CATALOGO,
) = _construir_catalogo(PREVISOES_TESTE, PAINEL, METRICAS)

IMPORTANCIA: dict[str, Any] = (
    json.loads(IMPORTANCIA_PATH.read_text(encoding="utf-8")) if IMPORTANCIA_PATH.exists() else {}
)


def _desempenho_teste(marca: str, modelo_base: str) -> dict[str, Any] | None:
    """Erro do carro no teste inteiro (avaliação mês a mês), para exibir ao lado da previsão."""
    sub = PREVISOES_TESTE[
        (PREVISOES_TESTE["marca"] == marca) & (PREVISOES_TESTE["modelo_base"] == modelo_base)
    ].sort_values("mes")
    if sub.empty:
        return None
    real = sub["unidades"].to_numpy(dtype=float)
    prev = np.clip(sub["previsto"].to_numpy(dtype=float), 0.0, None)
    erro = prev - real
    soma_real = float(real.sum())
    return {
        "n_meses": int(len(sub)),
        "mae": round(float(np.abs(erro).mean()), 1),
        "wmape": round(100.0 * float(np.abs(erro).sum()) / soma_real, 2) if soma_real > 0 else None,
        "vies_pct": round(100.0 * float(erro.sum()) / soma_real, 2) if soma_real > 0 else None,
        "media_real": round(float(real.mean()), 1),
        "serie": [
            {"mes": str(m), "real": round(float(r), 1), "previsto": round(float(p), 1)}
            for m, r, p in zip(sub["mes"], real, prev)
        ],
    }


_TESTE_GERAL = (METADADOS.get("metricas") or {}).get("teste") or {}
METRICAS_GERAIS_TESTE: dict[str, Any] = {
    "modelo": METADADOS.get("modelo"),
    "wmape_pkl": (METADADOS.get("metricas_pkl_teste") or {}).get("wmape"),
    "mae_pkl": (METADADOS.get("metricas_pkl_teste") or {}).get("mae"),
    "wmape": _TESTE_GERAL.get("wmape"),
    "mae": _TESTE_GERAL.get("mae"),
    "r2": _TESTE_GERAL.get("r2"),
    "referencia_ultimo_valor_wmape": (METRICAS.get("ganho_sobre_referencia") or {}).get("referencia_wmape"),
}

# ---------- Meses depois do fim dos dados (gerados por app/gerar_previsao_futura.py) ----------
# Cada mês futuro tem o seu modelo, treinado só com os alvos publicados até o corte daquele mês.
FUTURO_META: dict[str, Any] = (
    json.loads(FUTURO_META_PATH.read_text(encoding="utf-8")) if FUTURO_META_PATH.exists() else {}
)
MODELOS_FUTUROS: dict[str, Any] = {}
INFO_FUTURO: dict[str, dict[str, Any]] = {}
PAINEL_FUTURO = pd.DataFrame(columns=PAINEL.columns)
if FUTURO_META and PAINEL_FUTURO_PATH.exists():
    PAINEL_FUTURO = pd.read_csv(PAINEL_FUTURO_PATH, low_memory=False)
    for _col in ("marca", "modelo_base", "mes"):
        PAINEL_FUTURO[_col] = PAINEL_FUTURO[_col].astype(str).str.strip()
    for _info in FUTURO_META.get("meses", []):
        MODELOS_FUTUROS[_info["mes"]] = joblib.load(BASE_DIR / "models" / Path(_info["arquivo_modelo"]).name)
        INFO_FUTURO[_info["mes"]] = _info
MESES_FUTUROS: list[str] = sorted(MODELOS_FUTUROS)
MESES_PERMITIDOS: set[str] = MESES_TESTE_SET | set(MESES_FUTUROS)
FAIXA_SOCIO_MODELO_TESTE: dict[str, Any] = FUTURO_META.get("faixa_socioeconomicos_modelo_teste") or {}


def _faixa_socio(mes: str) -> dict[str, Any]:
    """Faixa de juros/renda/desocupação vista no treino do modelo que responde ao mês."""
    if mes in INFO_FUTURO:
        return INFO_FUTURO[mes].get("faixa_socioeconomicos_treino") or {}
    return FAIXA_SOCIO_MODELO_TESTE

# Painel de consulta da aba Prever: meses do teste (com alvo) + meses futuros (sem alvo)
if "elegivel" not in PAINEL.columns:  # painel_app antigo: só tinha linhas elegíveis
    PAINEL["elegivel"] = 1
PAINEL_FUTURO = PAINEL_FUTURO.assign(elegivel=1)  # gerar_previsao_futura.py só grava elegíveis
PAINEL_PREVER = pd.concat(
    [PAINEL, PAINEL_FUTURO[[c for c in PAINEL.columns if c in PAINEL_FUTURO.columns]]],
    ignore_index=True,
)

# Índices de seleção: só meses do teste (2025-10..2026-09) e meses futuros
PAINEL_SELECAO = PAINEL_PREVER[
    PAINEL_PREVER["mes"].isin(MESES_PERMITIDOS) & (PAINEL_PREVER["elegivel"] == 1)
]
MARCAS: list[str] = sorted(PAINEL_SELECAO["marca"].unique().tolist())
MODELOS_POR_MARCA: dict[str, list[str]] = {
    marca: sorted(grupo["modelo_base"].unique().tolist())
    for marca, grupo in PAINEL_SELECAO.groupby("marca", sort=False)
}
MESES_POR_MODELO: dict[tuple[str, str], list[str]] = {
    (marca, modelo_base): sorted(grupo["mes"].unique().tolist())
    for (marca, modelo_base), grupo in PAINEL_SELECAO.groupby(["marca", "modelo_base"], sort=False)
}


def _descricao_modelo(mes: str) -> dict[str, Any]:
    """Qual modelo responde a cada mês na aba Prever."""
    if mes in INFO_FUTURO:
        info = INFO_FUTURO[mes]
        return {
            "tipo_mes": "futuro",
            "nome": METADADOS.get("modelo"),
            "periodo_treino": info["periodo_treino"],
            "data_corte": info["data_corte"],
            "n_treino": info["n_treino"],
        }
    return {
        "tipo_mes": "teste",
        "nome": METADADOS.get("modelo"),
        "periodo_treino": METADADOS.get("periodo_treino"),
        "data_corte": METADADOS.get("data_corte_treino"),
        "n_treino": METADADOS.get("n_treino"),
    }

app = FastAPI(
    title="Emplacamotors — Previsão de Emplacamentos de Veículos",
    description=(
        "API para estimar emplacamentos mensais de veículos leves no Brasil "
        "no período de teste (out/2025–set/2026), sem vazamento temporal."
    ),
    version="2.1.0",
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# Todas as previsões e explicações rodam numa única thread fixa. Uma trava simples não
# basta: o CatBoost cria um pool de threads para cada thread do Python que o chama, e com
# 24 consultas simultâneas vindas de threads diferentes o container chegou a 512 MiB
# (limite do Render gratuito). Com uma thread só, a memória fica perto da de uso sequencial.
EXECUTOR_MODELO = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modelo")

# Domínio aceito no bloco avançado e no cenário socioeconômico (valores fora disso dão 422).
DOMINIO_OVERRIDE: dict[str, tuple[float, float, bool]] = {
    # atributo: (mínimo, máximo, inteiro)
    "mes_do_ano": (1, 12, True),
    "defasagem_ultimo_disponivel": (1, 24, True),
    "n_meses_hist_6m": (0, 6, True),
    "participacao_recente": (0.0, 1.0, False),
    "juros": (0.0, 20.0, False),
    "renda": (-50.0, 50.0, False),
    "desocupacao": (0.0, 50.0, False),
}
CONTAGENS_OVERRIDE = {
    "unidades_ultimo_disponivel", "unidades_t2", "unidades_t3", "unidades_sazonal_t12",
    "unidades_media_3m", "unidades_media_6m", "unidades_soma_6m",
    "mercado_total_ultimo_disponivel", "mercado_total_sazonal_t12", "mercado_total_media_3m",
}


def _validar_override(col: str, val: Any) -> float:
    """Converte e valida um valor editado; levanta HTTP 422 com a regra violada."""
    if col not in ATRIBUTOS or col in ("marca", "modelo_base"):
        raise HTTPException(status_code=422, detail=f"Atributo '{col}' não pode ser editado.")
    if val is None or val == "":
        raise HTTPException(
            status_code=422,
            detail=f"Valor vazio para '{col}'. Use 'Restaurar valores do corte' para voltar ao publicado.",
        )
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Valor inválido para '{col}': {val}") from exc
    if math.isnan(num) or math.isinf(num):
        raise HTTPException(status_code=422, detail=f"Valor não finito para '{col}'.")
    if col in CONTAGENS_OVERRIDE and num < 0:
        raise HTTPException(status_code=422, detail=f"'{col}' não pode ser negativo.")
    if col in DOMINIO_OVERRIDE:
        minimo, maximo, inteiro = DOMINIO_OVERRIDE[col]
        if not (minimo <= num <= maximo):
            raise HTTPException(status_code=422, detail=f"'{col}' deve ficar entre {minimo} e {maximo}.")
        if inteiro and num != int(num):
            raise HTTPException(status_code=422, detail=f"'{col}' deve ser inteiro.")
    return num


class PedidoPrevisao(BaseModel):
    marca: str
    modelo_base: str
    mes: str
    atributos_override: dict[str, float | int | str | None] | None = None

    @field_validator("marca", "modelo_base", "mes")
    @classmethod
    def limpar_texto(cls, valor: str) -> str:
        valor = valor.strip()
        if not valor:
            raise ValueError("Campo obrigatório não pode ficar vazio.")
        return valor


def _validar_mes_teste(mes: str, contexto: str, aceitar_futuro: bool = False) -> None:
    """Recusa com HTTP 422 meses fora do teste (2025-10 a 2026-09); a aba Prever aceita também os futuros."""
    if mes not in MESES_TESTE_SET and not (aceitar_futuro and mes in MESES_FUTUROS):
        extra = f" ou meses futuros {', '.join(MESES_FUTUROS)}" if aceitar_futuro and MESES_FUTUROS else ""
        raise HTTPException(
            status_code=422,
            detail=(
                f"Mês '{mes}' fora do período permitido ({INICIO_TESTE} a {FIM_TESTE}{extra}) "
                f"em {contexto}. Meses anteriores participaram do treino e ficam disponíveis "
                "apenas como série histórica real no gráfico."
            ),
        )


@app.get("/")
def frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend ainda não disponível.")
    return FileResponse(index_path)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelo": METADADOS.get("modelo") or METADADOS.get("nome") or "desconhecido",
        "modelo_catalogo": MODELO_CATALOGO,
        "provisorio": bool(METADADOS.get("provisorio", False)),
        "periodo_treino": METADADOS.get("periodo_treino"),
        "periodo_teste": f"{INICIO_TESTE} a {FIM_TESTE}",
        "registros_painel": int(len(PAINEL)),
        "previsoes_catalogo": int(len(PREVISAO_MENSAL_MAP)),
        "meses_catalogo": len(MESES_CATALOGO),
        "mes_padrao_catalogo": MES_PADRAO_CATALOGO,
        "meses_futuros": MESES_FUTUROS,
    }


@app.get("/sobre")
def sobre():
    return METADADOS


@app.get("/metricas")
def obter_metricas():
    if not METRICAS:
        raise HTTPException(
            status_code=404,
            detail="Arquivo app/models/metricas.json não encontrado.",
        )
    return METRICAS


@app.get("/importancia")
def obter_importancia():
    if not IMPORTANCIA:
        raise HTTPException(
            status_code=404,
            detail="Arquivo app/models/importancia.json não encontrado (rode gerar_importancia_app.py).",
        )
    return IMPORTANCIA


@app.get("/cenario")
def obter_cenario(mes: str = Query(..., min_length=7, max_length=7, description="Mês-alvo AAAA-MM.")):
    """Indicadores socioeconômicos publicados até o corte do mês (iguais para todos os carros)."""
    mes = mes.strip()
    _validar_mes_teste(mes, "GET /cenario", aceitar_futuro=True)
    linhas = PAINEL_PREVER[PAINEL_PREVER["mes"] == mes]
    if linhas.empty:
        raise HTTPException(status_code=404, detail=f"Sem dados para o mês '{mes}'.")
    primeira = linhas.iloc[0]
    corte = (pd.Period(mes, freq="M").to_timestamp() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return {
        "mes": mes,
        "tipo_mes": "futuro" if mes in MESES_FUTUROS else "teste",
        "data_corte": corte,
        "publicados": {s: _valor_json(primeira[s]) for s in SOCIOECONOMICOS},
        "faixa_treino": _faixa_socio(mes),
    }


@app.get("/catalogo")
def obter_catalogo(
    mes: str | None = Query(
        default=None,
        description="Mês do período de teste (2025-10 a 2026-09). Padrão: último mês disponível.",
    ),
):
    mes_alvo = (mes or MES_PADRAO_CATALOGO).strip()
    _validar_mes_teste(mes_alvo, "GET /catalogo")
    dados_mes = CATALOGO_POR_MES.get(mes_alvo)
    if dados_mes is None:
        raise HTTPException(
            status_code=404,
            detail=f"Sem previsões registradas no catálogo para o mês '{mes_alvo}'.",
        )
    return dados_mes


@app.get("/marcas")
def listar_marcas() -> list[str]:
    return MARCAS


@app.get("/modelos")
def listar_modelos(
    marca: str = Query(..., min_length=1, description="Nome da marca do veículo."),
) -> list[str]:
    marca_limpa = marca.strip()
    modelos = MODELOS_POR_MARCA.get(marca_limpa)
    if modelos is None:
        raise HTTPException(
            status_code=404,
            detail=f"Marca '{marca_limpa}' não encontrada no período de teste.",
        )
    return modelos


@app.get("/meses")
def listar_meses(
    marca: str = Query(..., min_length=1, description="Nome da marca do veículo."),
    modelo: str = Query(..., min_length=1, description="Nome do modelo base do veículo."),
) -> list[str]:
    chave = (marca.strip(), modelo.strip())
    meses = MESES_POR_MODELO.get(chave)
    if meses is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Combinação marca='{chave[0]}' e modelo='{chave[1]}' "
                "não encontrada no período de teste."
            ),
        )
    return meses


@app.post("/prever")
def prever(pedido: PedidoPrevisao):
    _validar_mes_teste(pedido.mes, "POST /prever", aceitar_futuro=True)
    modelo_mes = MODELOS_FUTUROS.get(pedido.mes, modelo)

    mascara_modelo = (
        (PAINEL_PREVER["marca"] == pedido.marca)
        & (PAINEL_PREVER["modelo_base"] == pedido.modelo_base)
    )
    linhas_modelo = PAINEL_PREVER.loc[mascara_modelo]
    if linhas_modelo.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Combinação marca='{pedido.marca}' e modelo_base='{pedido.modelo_base}' "
                "não encontrada no painel."
            ),
        )

    linha = linhas_modelo.loc[(linhas_modelo["mes"] == pedido.mes) & (linhas_modelo["elegivel"] == 1)]
    if linha.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Mês '{pedido.mes}' não encontrado para "
                f"{pedido.marca} {pedido.modelo_base}."
            ),
        )

    registro = linha.iloc[[0]].reset_index(drop=True)
    entrada = registro[ATRIBUTOS].copy()
    atributos_originais = {col: _valor_json(entrada.at[0, col]) for col in ATRIBUTOS}

    override_aplicado = False
    for col, val in (pedido.atributos_override or {}).items():
        num = _validar_override(col, val)
        original = registro.at[0, col]
        if pd.isna(original) or abs(float(original) - num) > 1e-12:
            entrada.at[0, col] = num
            override_aplicado = True

    def _calcular() -> tuple[float, float | None, dict[str, Any] | None]:
        bruto_ = float(np.asarray(modelo_mes.predict(entrada), dtype=float).ravel()[0])
        publicado_ = (
            round(max(0.0, float(np.asarray(modelo_mes.predict(registro[ATRIBUTOS]), dtype=float).ravel()[0])), 2)
            if override_aplicado
            else None
        )
        try:
            explicacao_ = explicar_linha(modelo_mes, entrada, ATRIBUTOS)
        except Exception:  # a explicação é complementar; não derruba a previsão
            explicacao_ = None
        return bruto_, publicado_, explicacao_

    try:
        bruto, previsto_publicado, explicacao = EXECUTOR_MODELO.submit(_calcular).result()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Não foi possível calcular a previsão para os atributos selecionados.",
        ) from exc

    previsto = round(max(0.0, bruto), 2)

    valor_real = registro.at[0, "unidades"] if "unidades" in registro.columns else None
    if valor_real is not None and pd.notna(valor_real):
        real: float | None = round(float(valor_real), 2)
        erro_abs: float | None = round(abs(previsto - real), 2)
        erro_pct: float | None = (
            round(100.0 * abs(previsto - real) / real, 2) if real > 0 else None
        )
    else:
        real = None
        erro_abs = None
        erro_pct = None

    ref_ult = registro.at[0, "unidades_ultimo_disponivel"]
    referencia_ultimo_valor = (
        round(float(ref_ult), 2) if ref_ult is not None and pd.notna(ref_ult) else None
    )

    vol_ref = (
        float(registro.at[0, "unidades_media_6m"])
        if pd.notna(registro.at[0, "unidades_media_6m"])
        else (referencia_ultimo_valor or previsto)
    )
    erro_tipico = _calcular_erro_tipico(pedido.marca, pedido.modelo_base, vol_ref, METRICAS)

    # Só linhas elegíveis no corte (regra de scripts/painel_autoo.py::elegibilidade, calculada com
    # o histórico publicado) chegam à seleção; edições do bloco avançado não mudam isso.
    elegivel = bool(int(registro.at[0, "elegivel"])) if "elegivel" in registro.columns else True
    motivos: list[str] = [] if elegivel else ["fora da regra de elegibilidade no corte"]

    # Histórico real (pode incluir meses anteriores ao teste apenas como série real)
    hist_df = (
        linhas_modelo.loc[
            (linhas_modelo["mes"] <= pedido.mes) & linhas_modelo["unidades"].notna(),
            ["mes", "unidades"],
        ]
        .sort_values("mes")
    )
    limite_corte = (pd.Period(pedido.mes, freq="M") - 2).strftime("%Y-%m")
    historico = [
        {
            "mes": str(row.mes),
            "unidades": round(float(row.unidades), 2),
            "publicado_no_corte": str(row.mes) <= limite_corte,
        }
        for row in hist_df.itertuples(index=False)
    ]

    info_mensal = PREVISAO_MENSAL_MAP.get((pedido.mes, pedido.marca, pedido.modelo_base))
    previsao_avaliacao_mensal = info_mensal["previsto"] if info_mensal else None
    modelo_avaliacao_mensal = info_mensal["modelo"] if info_mensal else None

    atributos_usados = {col: _valor_json(entrada.at[0, col]) for col in ATRIBUTOS}

    return {
        "marca": pedido.marca,
        "modelo_base": pedido.modelo_base,
        "mes": pedido.mes,
        "previsto": previsto,
        "previsto_publicado": previsto_publicado,
        "modelo_usado": _descricao_modelo(pedido.mes),
        "socio_fora_da_faixa": [
            s for s in SOCIOECONOMICOS
            if s in (faixa := _faixa_socio(pedido.mes)) and atributos_usados.get(s) is not None
            and not (faixa[s]["min"] <= float(atributos_usados[s]) <= faixa[s]["max"])
        ],
        "previsao_avaliacao_mensal": previsao_avaliacao_mensal,
        "modelo_avaliacao_mensal": modelo_avaliacao_mensal,
        "real": real,
        "erro_abs": erro_abs,
        "erro_pct": erro_pct,
        "referencia_ultimo_valor": referencia_ultimo_valor,
        "erro_tipico": erro_tipico,
        "elegivel": elegivel,
        "motivo_inelegibilidade": "; ".join(motivos) if motivos else None,
        "override_aplicado": override_aplicado,
        "historico": historico,
        "atributos_usados": atributos_usados,
        "atributos_originais": atributos_originais,
        "explicacao": explicacao,
        "desempenho_teste": _desempenho_teste(pedido.marca, pedido.modelo_base),
        "metricas_gerais_teste": METRICAS_GERAIS_TESTE,
    }
