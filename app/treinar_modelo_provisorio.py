"""Treina um modelo provisório (scikit-learn) para desenvolvimento do app e Docker.

Este script existe apenas enquanto o modelo definitivo (PyCaret / comparação com o
pipeline manual) não está pronto. O backend depende exclusivamente de dois arquivos:
- app/models/modelo_emplacamentos.pkl (qualquer objeto com .predict(DataFrame))
- app/models/metadados.json (com a lista `atributos`, nome do modelo e métricas)

Para trocar pelo modelo final, basta substituir esses dois arquivos respeitando o
mesmo contrato.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Permite importar pipeline.src.* quando executado da raiz ou de app/
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pipeline.src.dados import (  # noqa: E402
    ALVO,
    CATEGORICOS,
    CENARIOS,
    TESTE,
    VALIDACAO,
    carregar_painel,
    dataset_modelagem,
    separar,
)
from pipeline.src.metricas import mae, r2, rmse, wmape  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
MODELO_PATH = MODELS_DIR / "modelo_emplacamentos.pkl"
METADADOS_PATH = MODELS_DIR / "metadados.json"

ATRIBUTOS = list(CENARIOS["B"])
NUMERICOS = [col for col in ATRIBUTOS if col not in CATEGORICOS]
MES_INICIO_TESTE = TESTE[0]  # "2025-10" (corte em 2025-09-30 -> treino até 2025-08)


def construir_pipeline():
    """Pipeline sklearn com alvo em log1p via TransformedTargetRegressor."""
    from sklearn.compose import TransformedTargetRegressor

    preprocessamento = ColumnTransformer(
        transformers=[
            (
                "categoricos",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICOS,
            ),
            (
                "numericos",
                SimpleImputer(strategy="median"),
                NUMERICOS,
            ),
        ],
        remainder="drop",
    )

    estimador = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        random_state=42,
    )

    return TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("preprocessamento", preprocessamento),
                ("estimador", estimador),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def calcular_metricas(real: np.ndarray, previsto: np.ndarray) -> dict:
    """Calcula MAE, RMSE, WMAPE (%) e R² no mesmo formato do pipeline."""
    previsto = np.clip(previsto, 0.0, None)
    return {
        "n": int(len(real)),
        "mae": round(mae(real, previsto), 2),
        "rmse": round(rmse(real, previsto), 2),
        "wmape": round(wmape(real, previsto), 2),
        "r2": round(r2(real, previsto), 4),
    }


def versoes_bibliotecas() -> dict[str, str]:
    """Registra versões relevantes do ambiente usado no treino."""
    versoes = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    for pacote in ("pycaret", "catboost", "xgboost", "lightgbm"):
        try:
            mod = __import__(pacote)
            versoes[pacote] = getattr(mod, "__version__", "instalado")
        except ImportError:
            pass
    return versoes


def main() -> None:
    print("Carregando painel e montando dataset de modelagem (cenário B)...")
    painel = carregar_painel()
    dados = dataset_modelagem(painel)

    pipeline_base = construir_pipeline()

    # 1. Avaliação provisória na validação (treino antes de 2024-09, respeitando corte)
    val_df = dados[dados["mes"].isin(VALIDACAO)].copy()
    corte_val = val_df["data_corte"].min()
    treino_val = dados[
        (dados["mes"] < VALIDACAO[0]) & (dados["data_disponibilidade_alvo"] <= corte_val)
    ]
    modelo_val = clone(pipeline_base)
    modelo_val.fit(treino_val[ATRIBUTOS], treino_val[ALVO].to_numpy(float))
    pred_val = np.asarray(modelo_val.predict(val_df[ATRIBUTOS]), dtype=float)
    metricas_val = calcular_metricas(val_df[ALVO].to_numpy(float), pred_val)
    print(f"Validação ({VALIDACAO[0]}..{VALIDACAO[-1]}): {metricas_val}")

    # 2. Treino do modelo provisório do app respeitando o corte do início do teste (2025-10).
    # `separar(dados, "2025-10")` filtra `mes < "2025-10"` e `data_disponibilidade_alvo <= data_corte`
    # (2025-09-30), deixando set/2025 de fora pois seu alvo só é publicado em outubro.
    treino_app, teste_primeiro_mes = separar(dados, MES_INICIO_TESTE)
    corte_treino = teste_primeiro_mes["data_corte"].iloc[0]
    treino_app = treino_app.copy()
    modelo_app = clone(pipeline_base)
    modelo_app.fit(treino_app[ATRIBUTOS], treino_app[ALVO].to_numpy(float))

    # 3. Avaliação provisória no teste (out/2025..set/2026 — fora da amostra do treino)
    teste_df = dados[dados["mes"].isin(TESTE)].copy()
    pred_teste = np.asarray(modelo_app.predict(teste_df[ATRIBUTOS]), dtype=float)
    metricas_teste = calcular_metricas(teste_df[ALVO].to_numpy(float), pred_teste)
    print(
        f"Treino do .pkl ({treino_app['mes'].min()}..{treino_app['mes'].max()}, "
        f"corte {corte_treino.strftime('%Y-%m-%d')}): n={len(treino_app)}"
    )
    print(f"Teste ({TESTE[0]}..{TESTE[-1]}): {metricas_teste}")

    # 4. Salvar artefatos
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo_app, MODELO_PATH)

    metadados = {
        "provisorio": True,
        "aviso": (
            "Modelo provisório (scikit-learn) usado para desenvolver o app e o Docker "
            "enquanto a etapa de modelagem/comparação no PyCaret está em andamento."
        ),
        "modelo": "HistGradientBoostingRegressor (provisório)",
        "origem": "app/treinar_modelo_provisorio.py (pipeline scikit-learn)",
        "cenario": "B",
        "atributos": ATRIBUTOS,
        "alvo": ALVO,
        "transformacao_alvo": "log1p",
        "periodo_treino": f"{treino_app['mes'].min()} a {treino_app['mes'].max()}",
        "data_corte_treino": corte_treino.strftime("%Y-%m-%d"),
        "n_treino": int(len(treino_app)),
        "hiperparametros": {
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_samples_leaf": 20,
            "random_state": 42,
        },
        "metricas": {
            "validacao": {
                "periodo": f"{VALIDACAO[0]} a {VALIDACAO[-1]}",
                **metricas_val,
            },
            "teste": {
                "periodo": f"{TESTE[0]} a {TESTE[-1]}",
                **metricas_teste,
            },
        },
        "data_treino": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versoes": versoes_bibliotecas(),
    }

    METADADOS_PATH.write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tamanho_kb = MODELO_PATH.stat().st_size / 1024
    print(f"Modelo salvo em {MODELO_PATH} ({tamanho_kb:.1f} KB)")
    print(f"Metadados salvos em {METADADOS_PATH}")


if __name__ == "__main__":
    main()
