"""Figuras da proposta, geradas a partir das fontes arquivadas."""

import csv
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter


def caixa(ax, x, y, larg, alt, titulo, texto, cor="#e8f1f4", borda="#578396"):
    ax.add_patch(FancyBboxPatch((x, y), larg, alt, boxstyle="round,pad=0.0,rounding_size=0.10",
                                facecolor=cor, edgecolor=borda, lw=1.1))
    ax.text(x + larg / 2, y + alt - 0.15, titulo, ha="center", va="top", fontsize=8.6, weight="bold", color="#173952")
    ax.text(x + larg / 2, y + alt - 0.43, texto, ha="center", va="top", fontsize=7.6, color="#2b3b47", linespacing=1.25)


def seta(ax, origem, fim):
    ax.annotate("", xy=fim, xytext=origem, arrowprops={"arrowstyle": "-|>", "color": "#526b77", "lw": 1.2})


def gerar_figuras(raiz, destino):
    dados = raiz / "dados_autoo"
    with (dados / "painel/mercado_publicado.csv").open(encoding="utf-8") as arq:
        nacional = {r["mes"]: int(r["unidades"]) for r in csv.DictReader(arq)}
    meses = sorted(m for m in nacional if m <= "2026-09")
    datas = [date.fromisoformat(m + "-01") for m in meses]
    fig, ax = plt.subplots(figsize=(8, 2.0), layout="constrained")
    ax.axvspan(date(2025, 10, 1), date(2026, 9, 1), color="#c66237", alpha=0.16, lw=0)
    ax.plot(datas, [nacional[m] for m in meses], color="#214569", lw=1.4)
    ax.set_ylabel("Mil unidades por mês", fontsize=8.5)
    ax.set_ylim(0, 440000)
    ax.set_xlim(date(2007, 9, 1), date(2026, 12, 31))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:.0f}"))
    ax.tick_params(labelsize=8.5)
    ax.annotate("Pandemia (abr/2020)", xy=(date(2020, 4, 1), nacional["2020-04"]), xytext=(date(2016, 6, 1), 30000),
                fontsize=8, color="#2b3b47", arrowprops={"arrowstyle": "-", "color": "#526b77", "lw": 0.8})
    ax.text(date(2026, 3, 1), 425000, "12 meses\nde teste", fontsize=8, color="#8f4320", ha="center", va="top")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(destino / "fig_mercado.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.1, 2.45))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 10), ylim=(0, 3.1))
    ax.axis("off")
    verde, borda_verde = "#edf4ea", "#6f9163"
    caixa(ax, 0.08, 2.12, 2.05, 0.88, "AUTOO", "emplacamentos por\nmodelo e mês")
    caixa(ax, 0.08, 1.11, 2.05, 0.88, "Banco Central", "juros de financiamento\nde veículos")
    caixa(ax, 0.08, 0.10, 2.05, 0.88, "IBGE (PNAD)", "renda e desocupação")
    caixa(ax, 2.72, 1.84, 2.05, 1.16, "Padronização", "formato longo e nomes\nunificados por\nmodelo-base")
    caixa(ax, 5.36, 1.94, 2.05, 0.96, "Conferência", "boletins mensais\nda Fenabrave", verde, borda_verde)
    caixa(ax, 5.36, 0.22, 2.05, 1.16, "Integração", "só valores publicados\naté a data de corte")
    caixa(ax, 7.97, 1.84, 1.95, 1.16, "Dataset", "1 linha por modelo\ne mês-alvo,\n19 atributos + alvo")
    caixa(ax, 7.97, 0.22, 1.95, 1.16, "Regressão", "treino e teste em\nordem cronológica")
    seta(ax, (2.13, 2.50), (2.72, 2.50))
    ax.annotate("", xy=(5.36, 2.42), xytext=(4.77, 2.42), arrowprops={"arrowstyle": "<|-|>", "color": "#6f9163", "lw": 1.2})
    ax.plot([3.745, 3.745], [1.84, 1.10], color="#526b77", lw=1.2)
    seta(ax, (3.745, 1.10), (5.36, 1.10))
    ax.plot([2.13, 2.42, 2.42], [1.55, 1.55, 0.54], color="#526b77", lw=1.2)
    seta(ax, (2.13, 0.54), (5.36, 0.54))
    ax.plot([7.41, 7.69, 7.69], [0.80, 0.80, 2.42], color="#526b77", lw=1.2)
    seta(ax, (7.69, 2.42), (7.97, 2.42))
    seta(ax, (8.945, 1.84), (8.945, 1.38))
    for formato in ("png", "svg"):
        fig.savefig(destino / f"diagrama_pipeline.{formato}", dpi=200)
    plt.close(fig)
