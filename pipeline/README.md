# A2 · Grupo 2 · Pipeline de regressão

**Tarefa:** prever as unidades emplacadas de cada modelo de veículo leve no Brasil no mês seguinte.
**Grupo 2:** Matheus, Ítalo, Alêcson e Gustavo.

## Conteúdo

| Caminho | O que é |
|---|---|
| `notebooks/01_dados_e_eda.ipynb` | Origem dos dados, atributos, análise exploratória, qualidade e pré-processamento |
| `notebooks/02_modelagem_e_avaliacao.ipynb` | Validação, teste, bootstrap, erro por volume, importância dos atributos e conclusões |
| `notebooks/03_comparacao_modelos.ipynb` | Comparação de 16 regressores, ajuste fino com Optuna e ensemble |
| `src/dados.py` | Carrega o painel, define os 19 atributos, os cenários A/B e as janelas de validação e teste |
| `src/modelos.py` | Último valor (referência), Ridge e CatBoost com seus pré-processamentos |
| `src/metricas.py` | MAE, RMSE, WMAPE e R² |
| `src/experimento.py` | Roda a validação, escolhe os hiperparâmetros, avalia no teste e salva os resultados |
| `src/modelos_extras.py`, `src/comparacao.py` | 13 regressores adicionais (lineares, KNN, SVR, árvores, boosting, MLP em PyTorch) e a comparação |
| `src/ajuste.py` | Ajuste fino com Optuna (CatBoost, LightGBM, XGBoost na GPU, Random Forest) e ensemble |
| `resultados/` | Previsões, métricas (CSV) e figuras (PNG) |
| `relatorio/Relatorio_Tecnico_Grupo2_Regressao.pdf` | Relatório técnico (fonte LaTeX em `relatorio/Relatorio_Tecnico_Grupo2_Regressao.tex`) |
| `apresentacao/Apresentacao_Grupo2_Regressao.pdf` | Slides da apresentação (15 slides, 16:9) |

A coleta e a integração das fontes (AUTOO, Banco Central, IBGE) ficam em `../scripts/`. O dataset resultante é `../dados_autoo/painel/painel_reconstrucao.csv`.

## Resultado principal (teste: out/2025 a set/2026, 1.706 previsões)

| Modelo | MAE (un.) | WMAPE | R² |
|---|---|---|---|
| Último valor (referência) | 442,4 | 26,97% | 0,852 |
| Ridge A / B | 385,2 / 393,8 | 23,48% / 24,00% | 0,894 / 0,892 |
| CatBoost A / B | 368,7 / 358,9 | 22,47% / **21,88%** | 0,899 / 0,906 |

A = sem indicadores socioeconômicos · B = com juros, renda e desocupação.

**Comparação ampla (notebook 3, cenário B).** Árvores e SVR ficaram entre 21,6% e 22,5%, empatados com o CatBoost; lineares, rede neural e KNN ficaram entre 24,0% e 25,4%. Após o Optuna, o modelo escolhido pela validação é o **ensemble** (CatBoost + LightGBM + XGBoost): 19,89% na validação e **21,57% no teste**, empatado com o CatBoost simples (redução de 0,31 p.p., IC 95% de −0,03 a 0,68).

> **Nota:** o WMAPE de 21,76% citado em `../docs/proposta/LEIA-ME.md` vem do protótipo da Entrega 1 (`../scripts/08_prototipo.py`, validação de 18 meses e combinação 75% CatBoost + 25% `total_previsto_x_participacao`). Os resultados finais da Entrega 2 são os desta pasta (`21,88%` no CatBoost B e `21,57%` no ensemble Optuna).

## Como reproduzir

A partir da raiz do repositório:

```bash
python -m venv .venv
.venv/bin/pip install -r pipeline/requirements.txt
cd pipeline
../.venv/bin/python -m src.experimento          # cerca de 4 min (32 núcleos)
../.venv/bin/python -m src.comparacao           # cerca de 40 min (o SVR é o mais lento)
../.venv/bin/python -m src.ajuste               # cerca de 20 min; usa GPU se disponível, senão CPU
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
cd relatorio && latexmk -pdf Relatorio_Tecnico_Grupo2_Regressao.tex   # requer uma distribuição LaTeX
```

A GPU é opcional: `src/dispositivo.py` detecta CUDA automaticamente e cai para CPU quando não há GPU (é possível forçar com `A2_DEVICE=cpu` ou `A2_DEVICE=cuda`). Os resultados versionados do Optuna foram gerados em GPU; em CPU o tempo é maior e os números podem variar levemente.
