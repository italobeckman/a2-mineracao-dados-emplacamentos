"""Métricas de regressão usadas na avaliação."""

import numpy as np
import pandas as pd


def mae(real, previsto):
    """Erro médio absoluto, em unidades (carros por modelo e mês)."""
    return float(np.mean(np.abs(real - previsto)))


def rmse(real, previsto):
    """Raiz do erro quadrático médio: penaliza mais os erros grandes."""
    return float(np.sqrt(np.mean((real - previsto) ** 2)))


def wmape(real, previsto):
    """Erro percentual ponderado: soma dos erros / soma das vendas reais (em %).

    Diferente do MAPE, não explode em modelos de baixo volume e dá a cada
    carro vendido o mesmo peso.
    """
    return float(100 * np.sum(np.abs(real - previsto)) / np.sum(real))


def r2(real, previsto):
    """Coeficiente de determinação: fração da variância explicada (1 = perfeito)."""
    return float(1 - np.sum((real - previsto) ** 2) / np.sum((real - np.mean(real)) ** 2))


def resumo(tabela, por, real="unidades", previsto="previsto"):
    """MAE, RMSE, WMAPE e R² por grupo de uma tabela de previsões."""
    def calcular(g):
        y, p = g[real].to_numpy(float), g[previsto].to_numpy(float)
        return pd.Series({"n": len(g), "MAE": mae(y, p), "RMSE": rmse(y, p),
                          "WMAPE_%": wmape(y, p), "R2": r2(y, p)})
    return tabela.groupby(por, sort=False).apply(calcular, include_groups=False).reset_index()
