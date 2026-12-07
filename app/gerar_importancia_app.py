"""Gera `app/models/importancia.json`: peso médio de cada atributo nas previsões.

Usa o modelo do app (`modelo_emplacamentos.pkl`, treinado até ago/2025) sobre as
1.706 linhas do teste (out/2025–set/2026) e calcula a média do |SHAP| de cada
atributo (ver `backend/explicacao.py`). Nenhum dado do teste entra no treino: aqui
só medimos quanto cada atributo move as previsões.

Precisa das mesmas versões de bibliotecas da imagem Docker. Pela raiz do repositório:

    docker run --rm -v "$PWD/app:/app" <imagem> python gerar_importancia_app.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from backend.explicacao import shap_ensemble  # noqa: E402

MODELO_PATH = APP_DIR / "models" / "modelo_emplacamentos.pkl"
METADADOS_PATH = APP_DIR / "models" / "metadados.json"
PAINEL_PATH = APP_DIR / "dados" / "painel_app.csv"
PREVISOES_PATH = APP_DIR / "dados" / "previsoes_teste_app.csv"
SAIDA_PATH = APP_DIR / "models" / "importancia.json"

# Mesmos grupos de `pipeline/src/dados.py::GRUPOS` (copiados porque a imagem do app
# não leva a pasta `pipeline/`).
GRUPOS = {
    "Identificação": ["marca", "modelo_base"],
    "Calendário": ["mes_do_ano"],
    "Histórico do modelo": [
        "unidades_ultimo_disponivel", "defasagem_ultimo_disponivel", "unidades_t2",
        "unidades_t3", "unidades_sazonal_t12", "unidades_media_3m", "unidades_media_6m",
        "unidades_soma_6m", "n_meses_hist_6m",
    ],
    "Mercado": [
        "mercado_total_ultimo_disponivel", "mercado_total_sazonal_t12",
        "mercado_total_media_3m", "participacao_recente",
    ],
    "Socioeconômicos": ["juros", "renda", "desocupacao"],
}


def main() -> None:
    metadados = json.loads(METADADOS_PATH.read_text(encoding="utf-8"))
    atributos = list(metadados["atributos"])
    modelo = joblib.load(MODELO_PATH)

    painel = pd.read_csv(PAINEL_PATH, low_memory=False)
    previsoes = pd.read_csv(PREVISOES_PATH, low_memory=False)
    for df in (painel, previsoes):
        for col in ("mes", "marca", "modelo_base"):
            df[col] = df[col].astype(str).str.strip()
    teste = previsoes[["mes", "marca", "modelo_base"]].merge(
        painel, on=["mes", "marca", "modelo_base"], how="left", validate="one_to_one"
    )
    if len(teste) != len(previsoes):
        raise RuntimeError("Linhas do teste sem atributos no painel do app.")

    res = shap_ensemble(modelo, teste, atributos)
    print("Erro máximo de reconstrução (log):", res["erro_reconstrucao_log"])
    media_abs = np.abs(res["phi"]).mean(axis=0)
    total = float(media_abs.sum())

    itens = [
        {
            "atributo": a,
            "media_abs_shap_log": round(float(v), 5),
            "efeito_tipico_pct": round(float(np.expm1(v) * 100.0), 2),
            "participacao_pct": round(100.0 * float(v) / total, 2),
            "grupo": next((g for g, cols in GRUPOS.items() if a in cols), "Outros"),
        }
        for a, v in zip(atributos, media_abs)
    ]
    itens.sort(key=lambda x: x["media_abs_shap_log"], reverse=True)

    grupos = []
    for g in GRUPOS:
        soma = sum(i["participacao_pct"] for i in itens if i["grupo"] == g)
        grupos.append({"grupo": g, "participacao_pct": round(soma, 2)})
    grupos.sort(key=lambda x: x["participacao_pct"], reverse=True)

    saida = {
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modelo": metadados.get("modelo"),
        "metodo": (
            "Média do |SHAP| (TreeSHAP nativo do CatBoost, LightGBM e XGBoost, média dos três) "
            "na escala log1p, sobre as previsões do modelo do app no teste."
        ),
        "periodo": f"{teste['mes'].min()} a {teste['mes'].max()}",
        "n": int(len(teste)),
        "atributos": itens,
        "grupos": grupos,
    }
    SAIDA_PATH.write_text(json.dumps(saida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Importância salva em {SAIDA_PATH}")
    for i in itens:
        print(f"  {i['atributo']:<34} {i['participacao_pct']:6.2f}%  (efeito típico ±{i['efeito_tipico_pct']:.1f}%)")
    for g in grupos:
        print(f"  [{g['grupo']}] {g['participacao_pct']:.1f}%")


if __name__ == "__main__":
    main()
