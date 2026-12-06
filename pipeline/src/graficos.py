"""Estilo único dos gráficos (notebooks, relatório e slides)."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from .dados import RESULTADOS

FIGURAS = RESULTADOS / "figuras"

# Paleta categórica em ordem fixa; cinza para a referência ingênua.
AZUL, LARANJA, VERDE_AGUA, AMARELO = "#257de0", "#f47230", "#00b894", "#f2a600"
CINZA, TEXTO, TEXTO_2, GRADE = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
CORES = {"Último valor": CINZA, "Ridge": AZUL, "CatBoost": LARANJA}


def aplicar_estilo():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2, "axes.grid": True, "grid.color": GRADE,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "text.color": TEXTO,
        "lines.linewidth": 2, "legend.frameon": False, "axes.axisbelow": True,
    })


def milhar(x, _=None):
    """Formata números no padrão brasileiro: 12.345."""
    return f"{x:,.0f}".replace(",", ".")


def salvar(fig, nome):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / f"{nome}.png", facecolor="white")
    return FIGURAS / f"{nome}.png"


aplicar_estilo()
plt.rcParams["axes.prop_cycle"] = mpl.cycler(color=[AZUL, LARANJA, VERDE_AGUA, AMARELO])
