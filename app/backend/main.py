"""API FastAPI e servidor do frontend Emplacamotors (previsão de emplacamentos).

Contrato com o modelo (agnóstico à biblioteca de treino):
- `app/models/modelo_emplacamentos.pkl`: objeto carregável com `joblib.load` que expõe
  `.predict(DataFrame)` recebendo um DataFrame com as colunas listadas em `atributos`.
- `app/models/metadados.json`: JSON com, no mínimo, `atributos`, nome do modelo
  (`modelo` ou `nome`) e flag `provisorio`.
- `app/models/metricas.json`: métricas de avaliação, pares previsto × real, faixas de
  porte e MAE por modelo (gerado por `app/gerar_metricas_app.py`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELO_PATH = BASE_DIR / "models" / "modelo_emplacamentos.pkl"
METADADOS_PATH = BASE_DIR / "models" / "metadados.json"
METRICAS_PATH = BASE_DIR / "models" / "metricas.json"
PAINEL_PATH = BASE_DIR / "dados" / "painel_app.csv"

INICIO_TESTE = "2025-10"
FIM_TESTE = "2026-09"


def _carregar_artefatos() -> tuple[Any, dict[str, Any], dict[str, Any], pd.DataFrame, list[str]]:
    """Carrega modelo, metadados, métricas e painel uma única vez na inicialização."""
    for caminho, rotulo in (
        (METADADOS_PATH, "metadados"),
        (MODELO_PATH, "modelo"),
        (PAINEL_PATH, "dados do painel"),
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

    return modelo, metadados, metricas, painel, atributos


def _valor_json(valor: Any) -> Any:
    """Converte tipos NumPy/pandas e NaN em valores nativos serializáveis em JSON."""
    if valor is None:
        return None
    if isinstance(valor, (float, np.floating)):
        v = float(valor)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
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

    info = mae_modelos.get(f"{marca}|{modelo_base}")
    if info and int(info.get("meses_teste", 0)) >= min_meses:
        n_meses = int(info["meses_teste"])
        return {
            "valor": round(float(info["mae"]), 1),
            "tipo": "proprio",
            "meses_teste": n_meses,
            "faixa_porte": info.get("faixa_porte"),
            "origem": f"erro deste modelo no teste, {n_meses} meses",
        }

    faixa = _faixa_por_volume(volume_referencia, faixas)
    if faixa and faixa.get("mae") is not None:
        return {
            "valor": round(float(faixa["mae"]), 1),
            "tipo": "faixa",
            "meses_teste": int(info["meses_teste"]) if info else 0,
            "faixa_porte": faixa.get("faixa"),
            "origem": "erro típico de carros desse porte",
        }

    return {
        "valor": None,
        "tipo": "indisponivel",
        "meses_teste": 0,
        "faixa_porte": None,
        "origem": "erro típico indisponível",
    }


def _construir_catalogo(
    modelo_obj: Any,
    painel: pd.DataFrame,
    atributos: list[str],
    metricas: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str], str]:
    """Pré-calcula as previsões do Panorama em lote para os meses do período de teste."""
    meses_unicos = sorted(painel["mes"].unique().tolist())
    meses_teste = [m for m in meses_unicos if INICIO_TESTE <= m <= FIM_TESTE]
    if not meses_teste:
        meses_teste = meses_unicos[-12:]
    mes_padrao = meses_teste[-1]

    df_cat = painel[painel["mes"].isin(meses_teste)].copy().reset_index(drop=True)
    preds = np.clip(
        np.asarray(modelo_obj.predict(df_cat[atributos]), dtype=float).ravel(),
        0.0,
        None,
    )
    df_cat["_previsto"] = preds

    catalogo_por_mes: dict[str, dict[str, Any]] = {}
    faixas_nomes = [f["faixa"] for f in (metricas.get("faixas_porte") or [])]

    for mes in meses_teste:
        sub = df_cat[df_cat["mes"] == mes]
        itens: list[dict[str, Any]] = []
        total_previsto = 0.0
        total_real = 0.0
        n_com_real = 0
        total_ultima_venda = 0.0

        for _, row in sub.iterrows():
            marca = str(row["marca"])
            modelo_base = str(row["modelo_base"])
            previsto = round(float(row["_previsto"]), 2)
            total_previsto += previsto

            val_real = row.get("unidades")
            real = round(float(val_real), 2) if pd.notna(val_real) else None
            if real is not None:
                total_real += real
                n_com_real += 1

            val_ult = row.get("unidades_ultimo_disponivel")
            ultima_venda = round(float(val_ult), 2) if pd.notna(val_ult) else None
            if ultima_venda is not None:
                total_ultima_venda += ultima_venda

            if ultima_venda is not None and ultima_venda > 0:
                variacao_abs = round(previsto - ultima_venda, 2)
                variacao_pct = round(100.0 * (previsto - ultima_venda) / ultima_venda, 1)
            else:
                variacao_abs = None
                variacao_pct = None

            vol_ref = (
                float(row["unidades_media_6m"])
                if pd.notna(row.get("unidades_media_6m"))
                else (ultima_venda or previsto)
            )
            erro_tipico = _calcular_erro_tipico(marca, modelo_base, vol_ref, metricas)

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
            "meses_disponiveis": list(reversed(meses_teste)),
            "total_previsto": round(total_previsto, 1),
            "total_real": round(total_real, 1) if n_com_real > 0 else None,
            "n_com_real": n_com_real,
            "total_ultima_venda": round(total_ultima_venda, 1),
            "n_modelos": len(itens),
            "marcas": sorted({item["marca"] for item in itens}),
            "faixas_porte": faixas_nomes,
            "itens": itens,
        }

    return catalogo_por_mes, meses_teste, mes_padrao


modelo, METADADOS, METRICAS, PAINEL, ATRIBUTOS = _carregar_artefatos()
CATALOGO_POR_MES, MESES_CATALOGO, MES_PADRAO_CATALOGO = _construir_catalogo(
    modelo, PAINEL, ATRIBUTOS, METRICAS
)

# Índices pré-calculados para consultas rápidas nas rotas de seleção
MARCAS: list[str] = sorted(PAINEL["marca"].unique().tolist())
MODELOS_POR_MARCA: dict[str, list[str]] = {
    marca: sorted(grupo["modelo_base"].unique().tolist())
    for marca, grupo in PAINEL.groupby("marca", sort=False)
}
MESES_POR_MODELO: dict[tuple[str, str], list[str]] = {
    (marca, modelo_base): sorted(grupo["mes"].unique().tolist())
    for (marca, modelo_base), grupo in PAINEL.groupby(["marca", "modelo_base"], sort=False)
}

app = FastAPI(
    title="Emplacamotors — Previsão de Emplacamentos de Veículos",
    description=(
        "API para estimar emplacamentos mensais de veículos leves no Brasil "
        "a partir do histórico de vendas, mercado e indicadores socioeconômicos."
    ),
    version="2.0.0",
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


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
        "provisorio": bool(METADADOS.get("provisorio", False)),
        "registros_painel": int(len(PAINEL)),
        "meses_catalogo": len(MESES_CATALOGO),
        "mes_padrao_catalogo": MES_PADRAO_CATALOGO,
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


@app.get("/catalogo")
def obter_catalogo(
    mes: str | None = Query(
        default=None,
        description="Mês do período de teste (AAAA-MM). Padrão: último mês disponível.",
    ),
):
    mes_alvo = (mes or MES_PADRAO_CATALOGO).strip()
    dados_mes = CATALOGO_POR_MES.get(mes_alvo)
    if dados_mes is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Mês '{mes_alvo}' fora do catálogo pré-calculado. "
                f"Meses disponíveis: {MESES_CATALOGO[0]} a {MESES_CATALOGO[-1]}."
            ),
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
            detail=f"Marca '{marca_limpa}' não encontrada no painel.",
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
                "não encontrada no painel."
            ),
        )
    return meses


@app.post("/prever")
def prever(pedido: PedidoPrevisao):
    mascara_modelo = (
        (PAINEL["marca"] == pedido.marca)
        & (PAINEL["modelo_base"] == pedido.modelo_base)
    )
    linhas_modelo = PAINEL.loc[mascara_modelo]
    if linhas_modelo.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Combinação marca='{pedido.marca}' e modelo_base='{pedido.modelo_base}' "
                "não encontrada no painel."
            ),
        )

    linha = linhas_modelo.loc[linhas_modelo["mes"] == pedido.mes]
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
    if pedido.atributos_override:
        for col, val in pedido.atributos_override.items():
            if col not in ATRIBUTOS or col in ("marca", "modelo_base"):
                continue
            if val is None or val == "":
                entrada.at[0, col] = np.nan
            else:
                try:
                    num = float(val)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Valor inválido para o atributo '{col}': {val}",
                    ) from exc
                if math.isnan(num) or math.isinf(num):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Valor não finito para o atributo '{col}'.",
                    )
                entrada.at[0, col] = num
            override_aplicado = True

    try:
        bruto = float(np.asarray(modelo.predict(entrada), dtype=float).ravel()[0])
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

    ref_ult = entrada.at[0, "unidades_ultimo_disponivel"] if "unidades_ultimo_disponivel" in entrada.columns else None
    referencia_ultimo_valor = round(float(ref_ult), 2) if ref_ult is not None and pd.notna(ref_ult) else None

    vol_ref = (
        float(entrada.at[0, "unidades_media_6m"])
        if "unidades_media_6m" in entrada.columns and pd.notna(entrada.at[0, "unidades_media_6m"])
        else (referencia_ultimo_valor or previsto)
    )
    erro_tipico = _calcular_erro_tipico(pedido.marca, pedido.modelo_base, vol_ref, METRICAS)

    # Verifica critério de elegibilidade (relevante se o usuário simular valores no bloco avançado)
    n_meses_6m = entrada.at[0, "n_meses_hist_6m"] if "n_meses_hist_6m" in entrada.columns else 6
    soma_6m = entrada.at[0, "unidades_soma_6m"] if "unidades_soma_6m" in entrada.columns else 300
    motivos: list[str] = []
    if pd.notna(n_meses_6m) and float(n_meses_6m) < 3:
        motivos.append("menos de 3 meses de histórico em 6 meses")
    if pd.notna(soma_6m) and float(soma_6m) < 300:
        motivos.append("menos de 300 unidades acumuladas em 6 meses")
    elegivel = len(motivos) == 0

    hist_df = (
        linhas_modelo.loc[
            (linhas_modelo["mes"] <= pedido.mes) & linhas_modelo["unidades"].notna(),
            ["mes", "unidades"],
        ]
        .sort_values("mes")
    )
    historico = [
        {"mes": str(row.mes), "unidades": round(float(row.unidades), 2)}
        for row in hist_df.itertuples(index=False)
    ]

    atributos_usados = {col: _valor_json(entrada.at[0, col]) for col in ATRIBUTOS}

    return {
        "marca": pedido.marca,
        "modelo_base": pedido.modelo_base,
        "mes": pedido.mes,
        "previsto": previsto,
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
    }
