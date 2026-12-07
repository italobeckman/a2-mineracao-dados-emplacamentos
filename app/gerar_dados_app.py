"""Gera o recorte enxuto do painel de emplacamentos usado pela aplicação web.

Lê `dados_autoo/painel/painel_reconstrucao.csv` (~70 MB), mantém apenas linhas
elegíveis a partir do mês de corte (padrão: 2024-01) e as colunas necessárias
para inferência no cenário B, seleção de (marca, modelo_base, mes) e gráfico de
histórico de emplacamentos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from pipeline.src.dados import ALVO, CATEGORICOS, CENARIOS, carregar_painel  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
SAIDA_PADRAO = APP_DIR / "dados" / "painel_app.csv"


def gerar_painel_app(mes_inicio: str = "2024-01", saida: Path = SAIDA_PADRAO) -> Path:
    """Recorta o painel completo e salva o CSV enxuto da aplicação."""
    painel = carregar_painel()
    colunas = ["mes"] + list(CENARIOS["B"]) + [ALVO]

    filtro = (painel["elegivel"] == 1) & (painel["mes"] >= mes_inicio)
    recorte = painel.loc[filtro, colunas].copy()

    for col in CATEGORICOS:
        recorte[col] = recorte[col].astype(str).str.strip()

    recorte = recorte.sort_values(["marca", "modelo_base", "mes"]).reset_index(drop=True)

    saida.parent.mkdir(parents=True, exist_ok=True)
    recorte.to_csv(saida, index=False, encoding="utf-8")

    tamanho_kb = saida.stat().st_size / 1024
    sem_alvo = int(recorte[ALVO].isna().sum())
    print(f"Painel do app salvo em {saida}")
    print(
        f"Linhas: {len(recorte)} | Período: {recorte['mes'].min()} a {recorte['mes'].max()} | "
        f"Marcas: {recorte['marca'].nunique()} | Modelos: {recorte['modelo_base'].nunique()} | "
        f"Sem valor real: {sem_alvo} | Tamanho: {tamanho_kb:.1f} KB"
    )
    return saida


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera app/dados/painel_app.csv.")
    parser.add_argument(
        "--mes-inicio",
        default="2024-01",
        help="Mês inicial (AAAA-MM) a manter no recorte (padrão: 2024-01).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=SAIDA_PADRAO,
        help=f"Caminho de saída do CSV (padrão: {SAIDA_PADRAO}).",
    )
    args = parser.parse_args()
    gerar_painel_app(mes_inicio=args.mes_inicio, saida=args.saida)


if __name__ == "__main__":
    main()
