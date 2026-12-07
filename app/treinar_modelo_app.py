"""Treina o modelo definitivo do app (`Ensemble Optuna: CatBoost + LightGBM + XGBoost`).

Reaproveita exatamente a arquitetura e os hiperparâmetros do vencedor escolhido na
validação (`notebook_pycaret/05_comparacao_pycaret_manual.ipynb` e
`pipeline/resultados/ajuste_melhor_*.json`), mas treinando com `separar(dados, "2025-10")`
(meses-alvo de 2008-05 a 2025-08, `data_disponibilidade_alvo <= 2025-09-30`, n = 28.450)
para garantir zero vazamento temporal na aba Prever durante o período de teste
(`2025-10` a `2026-09`).

O modelo completo treinado até `2026-09` (30.286 linhas) fica guardado fora da imagem
Docker em `app/models/modelo_emplacamentos_completo.pkl` para uso futuro quando o
painel for atualizado com meses posteriores a set/2026.

Em tempo de inferência, o `.pkl` salvo não depende do PyCaret nem de `pipeline.src.*`.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
import warnings
from pathlib import Path

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils import Bunch
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pipeline.src.dados import (  # noqa: E402
    ALVO,
    CATEGORICOS,
    CENARIOS,
    RESULTADOS,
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
MODELO_COMPLETO_PATH = MODELS_DIR / "modelo_emplacamentos_completo.pkl"
METADADOS_PATH = MODELS_DIR / "metadados.json"

NOME_MODELO = "Ensemble Optuna (CatBoost + LightGBM + XGBoost)"
ATRIBUTOS = list(CENARIOS["B"])
CATEGORICOS_B = [a for a in ATRIBUTOS if a in CATEGORICOS]
NUMERICOS_B = [a for a in ATRIBUTOS if a not in CATEGORICOS]
CONTAGENS = [
    a for a in NUMERICOS_B if a.startswith(("unidades_", "mercado_total_")) and a != "n_meses_hist_6m"
]
OUTROS = [a for a in NUMERICOS_B if a not in CONTAGENS]


def criar_preparo_arvores() -> ColumnTransformer:
    """Pré-processamento idêntico ao notebook 05 (OrdinalEncoder nas categóricas)."""
    return ColumnTransformer(
        [
            (
                "categoricos",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                CATEGORICOS_B,
            ),
            ("numericos", "passthrough", CONTAGENS + OUTROS),
        ]
    )


def carregar_hiperparametros() -> tuple[dict, dict, dict]:
    """Lê os melhores hiperparâmetros do Optuna em `pipeline/resultados/`."""
    p_cat = json.loads((RESULTADOS / "ajuste_melhor_CatBoost.json").read_text(encoding="utf-8"))["params"]
    p_lgb = json.loads((RESULTADOS / "ajuste_melhor_LightGBM.json").read_text(encoding="utf-8"))["params"]
    p_xgb = json.loads((RESULTADOS / "ajuste_melhor_XGBoost.json").read_text(encoding="utf-8"))["params"]
    return p_cat, p_lgb, p_xgb


def treinar_ensemble(X_treino: pd.DataFrame, y_treino: np.ndarray, p_cat: dict, p_lgb: dict, p_xgb: dict) -> VotingRegressor:
    """Treina o Ensemble (CatBoost + LightGBM + XGBoost, alvo em log1p) com os hiperparâmetros do Optuna."""
    est_cat = TransformedTargetRegressor(
        regressor=CatBoostRegressor(
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
            **p_cat,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    ).fit(X_treino, y_treino, cat_features=CATEGORICOS_B)

    est_lgb = TransformedTargetRegressor(
        regressor=make_pipeline(
            criar_preparo_arvores(),
            LGBMRegressor(n_jobs=-1, random_state=42, verbose=-1, subsample_freq=1, **p_lgb),
        ),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    ).fit(X_treino, y_treino)

    est_xgb = TransformedTargetRegressor(
        regressor=make_pipeline(
            criar_preparo_arvores(),
            XGBRegressor(tree_method="hist", device="cpu", random_state=42, **p_xgb),
        ),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    ).fit(X_treino, y_treino)

    modelo_app = VotingRegressor(
        [
            ("catboost", est_cat),
            ("lightgbm", est_lgb),
            ("xgboost", est_xgb),
        ]
    )
    modelo_app.estimators_ = [est_cat, est_lgb, est_xgb]
    modelo_app.named_estimators_ = Bunch(catboost=est_cat, lightgbm=est_lgb, xgboost=est_xgb)
    return modelo_app


def main() -> None:
    print("Carregando painel e aplicando corte temporal de 2025-10 (treino até ago/2025)...")
    dados = dataset_modelagem(carregar_painel())
    treino, teste_primeiro_mes = separar(dados, TESTE[0])
    corte_treino = teste_primeiro_mes["data_corte"].iloc[0]

    X_treino = treino[ATRIBUTOS].copy()
    y_treino = treino[ALVO].to_numpy(dtype=float)

    p_cat, p_lgb, p_xgb = carregar_hiperparametros()

    t0 = time.time()
    modelo_app = treinar_ensemble(X_treino, y_treino, p_cat, p_lgb, p_xgb)
    tempo_fit = time.time() - t0

    # Avaliação do modelo único (.pkl do app) no teste externo (out/2025..set/2026)
    teste_df = dados[dados["mes"].isin(TESTE)].copy()
    y_teste = teste_df[ALVO].to_numpy(dtype=float)
    pred_teste = np.clip(np.asarray(modelo_app.predict(teste_df[ATRIBUTOS]), dtype=float), 0.0, None)
    metricas_pkl_teste = {
        "periodo": f"{TESTE[0]} a {TESTE[-1]}",
        "n": int(len(y_teste)),
        "mae": round(mae(y_teste, pred_teste), 2),
        "rmse": round(rmse(y_teste, pred_teste), 2),
        "wmape": round(wmape(y_teste, pred_teste), 2),
        "r2": round(r2(y_teste, pred_teste), 4),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo_app, MODELO_PATH, compress=3)
    tamanho_mb = MODELO_PATH.stat().st_size / (1024 * 1024)

    # Teste de recarga limpa
    recarregado = joblib.load(MODELO_PATH)
    pred_check = np.clip(recarregado.predict(teste_df[ATRIBUTOS].head(5)), 0.0, None)
    assert np.all(np.isfinite(pred_check)), "Previsões recarregadas contêm NaN/inf!"

    # Lê métricas oficiais da avaliação mês a mês (ajuste_teste.csv e pycaret_comparacao_final.csv)
    aj_teste = pd.read_csv(RESULTADOS / "ajuste_teste.csv")
    row_ens = aj_teste[aj_teste["familia"] == "Ensemble (CatBoost + LightGBM + XGBoost)"].iloc[0]

    pyc_comp = pd.read_csv(RESULTADOS / "pycaret_comparacao_final.csv")
    row_pyc = pyc_comp[pyc_comp["modelo"] == "PyCaret Blend (top 3) B"].iloc[0]

    pyc_boot = pd.read_csv(RESULTADOS / "pycaret_bootstrap.csv")
    row_boot = pyc_boot[
        (pyc_boot["modelo_avaliado"] == "PyCaret Blend (top 3) B")
        & (pyc_boot["comparado_a"].str.contains("Ensemble Optuna", na=False))
    ].iloc[0]

    tamanho_completo_mb = (
        round(MODELO_COMPLETO_PATH.stat().st_size / (1024 * 1024), 2)
        if MODELO_COMPLETO_PATH.exists()
        else None
    )

    versoes = {
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "catboost": catboost.__version__,
        "lightgbm": lightgbm.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }

    metadados = {
        "provisorio": False,
        "modelo": NOME_MODELO,
        "nome": NOME_MODELO,
        "origem": "pipeline_manual_optuna",
        "depende_pycaret": False,
        "tipo_objeto": "sklearn.ensemble.VotingRegressor",
        "cenario": "B",
        "atributos": ATRIBUTOS,
        "categoricos": CATEGORICOS_B,
        "alvo": ALVO,
        "transformacao_alvo": "log1p",
        "periodo_treino": f"{treino['mes'].min()} a {treino['mes'].max()}",
        "data_corte_treino": corte_treino.strftime("%Y-%m-%d"),
        "n_treino": int(len(treino)),
        "hiperparametros": {
            "CatBoost": p_cat,
            "LightGBM": p_lgb,
            "XGBoost": p_xgb,
        },
        "metricas": {
            "validacao": {
                "periodo": f"{VALIDACAO[0]} a {VALIDACAO[-1]}",
                "n": 1565,
                "wmape": round(float(row_ens["WMAPE_validacao_%"]), 2),
            },
            "teste": {
                "periodo": f"{TESTE[0]} a {TESTE[-1]}",
                "n": int(row_ens["n"]),
                "mae": round(float(row_ens["MAE"]), 2),
                "rmse": round(float(row_ens["RMSE"]), 2),
                "wmape": round(float(row_ens["WMAPE_%"]), 2),
                "r2": round(float(row_ens["R2"]), 4),
            },
        },
        "metricas_validacao": {
            "periodo": f"{VALIDACAO[0]} a {VALIDACAO[-1]}",
            "n": 1565,
            "WMAPE_%": round(float(row_ens["WMAPE_validacao_%"]), 4),
        },
        "metricas_teste": {
            "periodo": f"{TESTE[0]} a {TESTE[-1]}",
            "n": int(row_ens["n"]),
            "MAE": round(float(row_ens["MAE"]), 4),
            "RMSE": round(float(row_ens["RMSE"]), 4),
            "WMAPE_%": round(float(row_ens["WMAPE_%"]), 4),
            "R2": round(float(row_ens["R2"]), 6),
        },
        "metricas_pkl_teste": metricas_pkl_teste,
        "melhor_pycaret_referencia": {
            "nome": "PyCaret Blend (top 3) B",
            "WMAPE_validacao_%": round(float(row_pyc["WMAPE_validacao_%"]), 4),
            "WMAPE_teste_%": round(float(row_pyc["WMAPE_%"]), 4),
            "MAE_teste": round(float(row_pyc["MAE"]), 4),
            "RMSE_teste": round(float(row_pyc["RMSE"]), 4),
            "R2_teste": round(float(row_pyc["R2"]), 6),
            "bootstrap_vs_ensemble": {
                "reducao_pycaret_pp": round(float(row_boot["reducao_WMAPE_pp"]), 2),
                "ic95_inf_pp": round(float(row_boot["IC_95_inf"]), 2),
                "ic95_sup_pp": round(float(row_boot["IC_95_sup"]), 2),
                "conclusao": str(row_boot["conclusao"]),
            },
        },
        "criterio_escolha": (
            "Menor WMAPE na validação (janela expansível mês a mês, set/2024–ago/2025) "
            "entre todos os modelos avaliados."
        ),
        "justificativa": (
            "O Ensemble Optuna (CatBoost + LightGBM + XGBoost) obteve o menor WMAPE na "
            "validação (19,89%) entre todos os modelos do pipeline manual e do PyCaret "
            "(melhor PyCaret: Blend top 3 com 20,80%). No teste independente (1.706 previsões), "
            "manteve vantagem consistente (21,57% vs 22,31%; bootstrap pareado por mês: "
            "IC 95% de -1,31 a -0,24 p.p.). Por não depender do PyCaret na inferência, "
            "permite uma imagem Docker muito mais enxuta."
        ),
        "treino_app": {
            "data_treino_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "periodo_dados": f"{treino['mes'].min()} a {treino['mes'].max()}",
            "data_corte": corte_treino.strftime("%Y-%m-%d"),
            "n_registros": int(len(treino)),
            "tempo_treino_s": round(tempo_fit, 1),
            "arquivo_modelo": "app/models/modelo_emplacamentos.pkl",
            "tamanho_pkl_mb": round(tamanho_mb, 2),
        },
        "treino_completo": {
            "periodo_dados": f"{dados['mes'].min()} a {dados['mes'].max()}",
            "n_registros": int(len(dados)),
            "arquivo_modelo": "app/models/modelo_emplacamentos_completo.pkl",
            "tamanho_pkl_mb": tamanho_completo_mb,
            "uso": (
                "Modelo treinado com todo o histórico até set/2026 (fora da imagem Docker); "
                "destinado a prever meses futuros (out/2026+) após regerar o painel completo."
            ),
        },
        "data_treino": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "versoes": versoes,
        "versoes_bibliotecas": versoes,
    }

    METADADOS_PATH.write_text(
        json.dumps(metadados, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Treino do .pkl do app ({treino['mes'].min()}..{treino['mes'].max()}, "
        f"corte {corte_treino.strftime('%Y-%m-%d')}): n={len(treino)} em {tempo_fit:.1f}s"
    )
    print(f"Avaliação do .pkl único no teste (out/2025..set/2026): {metricas_pkl_teste}")
    print(f"Modelo salvo em {MODELO_PATH} ({tamanho_mb:.2f} MB)")
    print(f"Metadados unificados salvos em {METADADOS_PATH}")


if __name__ == "__main__":
    main()
