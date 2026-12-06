# Mineração de Dados – A2 – Grupo 2: previsão de emplacamentos por modelo

**Grupo 2:** Matheus, Ítalo, Alêcson e Gustavo · **Tarefa:** regressão supervisionada

Previsão dos emplacamentos mensais de veículos leves novos no Brasil, por modelo-base, para o mês seguinte. Os dados vêm de AUTOO, BCB (SGS 25471) e IBGE (PNAD Contínua).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `pipeline/` | **Entrega 2**: código (`src/`), notebooks executados (`notebooks/01–03`), resultados (`resultados/`), relatório técnico (`relatorio/`), slides da apresentação em PDF (`apresentacao/`). Veja `pipeline/README.md`. |
| `dados_autoo/` | Dataset construído pelo grupo: alvo, indicadores, painéis as-of e dicionário de atributos. |
| `dados_externos/` | Séries econômicas e manifestos de coleta (os downloads brutos não estão versionados). |
| `scripts/` | Coleta, conciliação e montagem do painel (entrega 1). |
| `Proposta_Dataset_Grupo2_Regressao.pdf` / `.docx`, `gerar_proposta.py`, `LEIA-ME.md` | **Entrega 1**: proposta de dataset. |

## Resultado principal (teste out/2025–set/2026, nunca usado na escolha)

| Modelo | WMAPE |
|---|---|
| Ensemble ajustado com Optuna (CatBoost + LightGBM + XGBoost) | 21,57% |
| CatBoost (cenário B) | 21,88% |
| Ridge | 24,00% |
| Último valor (referência) | 26,97% |

Dezesseis abordagens foram comparadas. Os modelos de árvore empatam estatisticamente entre si; lineares, KNN e rede neural ficam 2 a 3,5 p.p. atrás.

## Como reproduzir

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r pipeline/requirements.txt
cd pipeline
python -m src.experimento      # experimento principal
python -m src.comparacao       # comparação de 16 modelos
python -m src.ajuste           # ajuste com Optuna + ensemble (XGBoost na GPU)
```
