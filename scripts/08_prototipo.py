"""Executa a validação temporal, ajuste de hiperparâmetros e avaliação externa da regressão AUTOO."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import catboost
import numpy as np
import pandas as pd
import sklearn

from regressao_dados import TESTE, carregar
from regressao_experimento import Experimento


RAIZ = Path(__file__).resolve().parents[1]


def caminhos_modo(raiz, modo):
    base = raiz / "dados_autoo"
    esquema = json.loads((base / "painel/esquema.json").read_text(encoding="utf-8"))
    if modo == "reconstrucao":
        return {
            "modelo_longo": base / esquema["painel_reconstrucao"],
            "modelo_curto": base / esquema["painel_reconstrucao_treino_desde_2020"],
            "mercado_longo": base / esquema["mercado_reconstrucao"],
            "mercado_curto": base / esquema["mercado_reconstrucao_treino_desde_2020"],
            "esquema": base / "painel/esquema.json",
        }
    return {
        "modelo_longo": base / esquema["painel_historico"],
        "modelo_curto": base / esquema["painel_treino_desde_2020"],
        "mercado_longo": base / esquema["mercado_historico"],
        "mercado_curto": base / esquema["mercado_treino_desde_2020"],
        "esquema": base / "painel/esquema.json",
    }


def escrever_relatorio(destino, dados, exp, tabelas, escolhas, modo, args):
    resultados = tabelas["resultados.csv"]
    diferencas = tabelas["diferencas_pareadas.csv"]
    cobertura = tabelas["cobertura_universos.csv"]
    internas = tabelas["validacao_metodos.csv"]

    linhas = [
        "=== RELATÓRIO DO EXPERIMENTO DE REGRESSÃO E FINE-TUNING (AUTOO) ===",
        f"Modo de disponibilidade: {modo} | Busca: {args.busca} | Meses de validação interna: {len(exp.validacao)} ({exp.validacao[0]} a {exp.validacao[-1]})",
        f"Teste externo: {TESTE[0]} a {TESTE[-1]} ({len(TESTE)} meses)",
        f"Inícios de treino: curto={dados.inicios['curto']} | longo={dados.inicios['longo']}",
        f"Versões: Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}, scikit-learn {sklearn.__version__}, catboost {catboost.__version__}",
        f"Indisponibilidades: {dados.motivos_indisponibilidade or 'nenhuma'}",
        "",
        "=== COBERTURA DA AMOSTRA EXTERNA ===",
        cobertura.to_string(index=False),
        "",
        "=== ESCOLHAS POR VALIDAÇÃO TEMPORAL ANTERIOR AO TESTE ===",
        *[f"  - {nivel}: {info['metodo']} (WMAPE interno={info['wmape_pct']:.3f}%, MAE={info['mae']:.2f})"
          for nivel, info in escolhas.items()],
        "",
        "=== RESULTADOS NO TESTE EXTERNO (POR NÍVEL) ===",
    ]
    for nivel, grupo in resultados.groupby("nivel", sort=False):
        linhas.append(f"\n--- Nível: {nivel} ---")
        linhas.append(grupo.sort_values("wmape_pct").to_string(index=False))

    linhas.append("\n=== PRINCIPAIS DIFERENÇAS PAREADAS (IC 95% BOOTSTRAP) ===")
    foco = diferencas.loc[diferencas["comparacao"].isin([
        "contra_referencia", "macroeconomia_configuracao_fixa", "macroeconomia_e_reotimizacao",
        "historico_configuracao_fixa", "historico_e_reotimizacao", "historico_so_janela_de_treino",
        "ajuste_hiperparametros", "calibracao_adicional", "total_direto_menos_soma",
    ])]
    cols_dif = ["comparacao", "nivel_candidato", "candidato", "referencia",
                "delta_mae", "delta_wmape_pp", "wmape_pp_bloco_3_meses_p025", "wmape_pp_bloco_3_meses_p975",
                "meses_menor_erro", "meses_maior_erro"]
    linhas.append(foco[cols_dif].round(3).to_string(index=False))

    linhas.append("\n=== RESUMO POR FAIXA DE VOLUME (MODELO) ===")
    vol = tabelas["resultados_por_volume.csv"]
    linhas.append(vol.sort_values(["faixa_volume", "wmape_pct"]).round(3).to_string(index=False))

    linhas.append("\n=== VALIDAÇÃO INTERNA (MÉTODOS SELECIONADOS E CONTROLES) ===")
    linhas.append(internas.sort_values(["nivel", "wmape_pct"]).round(3).to_string(index=False))

    texto = "\n".join(linhas) + "\n"
    (destino / "relatorio_regressao.txt").write_text(texto, encoding="utf-8")
    return texto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raiz", nargs="?", type=Path, default=RAIZ)
    parser.add_argument("--modo", choices=("reconstrucao", "estrito"), default="reconstrucao")
    parser.add_argument("--busca", choices=("completa", "rapido"), default="completa")
    parser.add_argument("--meses-validacao", type=int, default=18)
    parser.add_argument("--minimo-treino", type=int, default=12)
    parser.add_argument("--processos", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=4000)
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--destino", type=Path, default=None)
    args = parser.parse_args()

    raiz = args.raiz.resolve()
    destino = args.destino or (raiz / "dados_autoo/regressao")
    destino.mkdir(parents=True, exist_ok=True)

    caminhos = caminhos_modo(raiz, args.modo)
    dados = carregar(raiz, caminhos)
    exp = Experimento(dados, args)
    exp.validar()
    saidas = exp.teste()
    tabelas, escolhas = exp.tabelas_resultados(saidas)

    for nome, df in tabelas.items():
        df.to_csv(destino / nome, index=False, encoding="utf-8", float_format="%.6g")

    resumo = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modo_disponibilidade": args.modo,
        "busca": args.busca,
        "validacao_interna": list(exp.validacao),
        "teste_externo": list(TESTE),
        "inicios": dados.inicios,
        "sha256_entradas": dados.sha256_entradas,
        "motivos_indisponibilidade": dados.motivos_indisponibilidade,
        "escolhas_validacao": escolhas,
        "versoes": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "catboost": catboost.__version__,
        },
    }
    (destino / "resumo_experimento.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    relatorio = escrever_relatorio(destino, dados, exp, tabelas, escolhas, args.modo, args)
    print(relatorio[:4000])
    print(f"Arquivos gravados em {destino}")


if __name__ == "__main__":
    main()
