"""API FastAPI e servidor do frontend para previsão de emplacamentos de veículos.

Contrato com o modelo (agnóstico à biblioteca de treino):
- `app/models/modelo_emplacamentos.pkl`: objeto carregável com `joblib.load` que expõe
  `.predict(DataFrame)` recebendo um DataFrame com as colunas listadas em `atributos`.
- `app/models/metadados.json`: JSON com, no mínimo, a lista `atributos` e o nome do
  modelo (`modelo` ou `nome`), além das métricas e metadados exibidos em `/sobre`.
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
PAINEL_PATH = BASE_DIR / "dados" / "painel_app.csv"


def _carregar_artefatos() -> tuple[Any, dict[str, Any], pd.DataFrame, list[str]]:
    """Carrega modelo, metadados e recorte do painel uma única vez na inicialização."""
    if not METADADOS_PATH.exists():
        raise RuntimeError(f"Arquivo de metadados não encontrado: {METADADOS_PATH}")
    if not MODELO_PATH.exists():
        raise RuntimeError(f"Arquivo de modelo não encontrado: {MODELO_PATH}")
    if not PAINEL_PATH.exists():
        raise RuntimeError(f"Arquivo de dados não encontrado: {PAINEL_PATH}")

    metadados = json.loads(METADADOS_PATH.read_text(encoding="utf-8"))
    atributos = list(metadados.get("atributos") or [])
    if not atributos:
        raise RuntimeError("`metadados.json` precisa conter a lista não vazia `atributos`.")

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

    return modelo, metadados, painel, atributos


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


modelo, METADADOS, PAINEL, ATRIBUTOS = _carregar_artefatos()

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
    title="Previsão de Emplacamentos de Veículos",
    description=(
        "API para estimar emplacamentos mensais de veículos leves no Brasil "
        "a partir do histórico de vendas, mercado e indicadores socioeconômicos."
    ),
    version="1.0.0",
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class PedidoPrevisao(BaseModel):
    marca: str
    modelo_base: str
    mes: str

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
    }


@app.get("/sobre")
def sobre():
    return METADADOS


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

    atributos_usados = {
        col: _valor_json(registro.at[0, col])
        for col in ATRIBUTOS
    }

    return {
        "marca": pedido.marca,
        "modelo_base": pedido.modelo_base,
        "mes": pedido.mes,
        "previsto": previsto,
        "real": real,
        "erro_abs": erro_abs,
        "erro_pct": erro_pct,
        "historico": historico,
        "atributos_usados": atributos_usados,
    }
