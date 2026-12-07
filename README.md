# Previsão de Emplacamentos de Veículos — A2 (Grupo 2)

Previsão dos emplacamentos mensais de veículos leves novos no Brasil, por modelo-base, para o mês seguinte, combinando séries históricas do AUTOO com indicadores macroeconômicos do Banco Central (SGS 25471) e do IBGE (PNAD Contínua), com aplicação web em FastAPI e container Docker.

**Grupo 2:** Matheus, Ítalo, Alêcson e Gustavo · **Tarefa:** Regressão supervisionada

- **Docker Hub:** https://hub.docker.com/r/matheusnardi/emplacamentos-veiculos (`matheusnardi/emplacamentos-veiculos`)
- **Aplicação online (Render):** <!-- TODO: link do Render -->

---

## A aplicação

O usuário escolhe **Marca → Modelo → Mês-alvo**; o backend recupera no painel os atributos disponíveis no corte do mês anterior (sem vazamento temporal), calcula a previsão e exibe o comparativo com o valor real e o histórico mensal de emplacamentos.

| Seleção (Marca → Modelo → Mês) | Resultado e histórico com Chart.js |
|---|---|
| ![Tela de seleção de marca, modelo e mês](prints/1_selecao.png) | ![Tela de resultado com previsão, erro e histórico](prints/2_resultado.png) |

*Esquerda: selects encadeados carregados via API (`/marcas`, `/modelos`, `/meses`). Direita: cartão com previsto, real, erro absoluto/percentual e gráfico do histórico de emplacamentos com o ponto previsto.*

### Evidências de container e deploy

<!-- TODO: adicionar prints da etapa 7 — prints/docker_terminal.png, prints/docker_hub.png e prints/render.png -->

---

## O problema e o dataset

- **Alvo (`unidades`):** número de emplacamentos mensais por `(mes, marca, modelo_base)` de veículos leves novos no Brasil.
- **Fontes:**
  - **AUTOO:** emplacamentos mensais por modelo-base (jan/2008 a set/2026: 225 meses, 778 séries conciliadas, 766 com volume positivo; conferência com Fenabrave em 16 meses apresenta WMAPE de 0,136%).
  - **Banco Central (SGS 25471):** taxa média de juros do financiamento de veículos (% a.m.).
  - **IBGE (PNAD Contínua):** variação em 12 meses do rendimento médio real (%) e taxa de desocupação (%).
- **Regra de corte *as-of* (sem vazamento temporal):** todos os atributos de um mês-alvo usam apenas dados publicados até o último dia do mês anterior (`data_corte`). Na avaliação em janela expansível mês a mês, o treino contém exclusivamente meses cujo alvo já havia sido publicado na `data_corte`.
- **Elegibilidade:** entram na modelagem modelos que venderam recentemente e possuem histórico mínimo (pelo menos 3 meses com dado e 300 unidades somadas nos 6 meses anteriores), regra calculada apenas com informações disponíveis no corte.
- **Números do dataset de modelagem** ([`dados_autoo/painel/painel_reconstrucao.csv`](dados_autoo/painel/painel_reconstrucao.csv), filtrado por `elegivel == 1` e `unidades` preenchido):
  - **30.286 registros**, **427 modelos-base**, **53 marcas**, **221 meses-alvo** (mai/2008–set/2026).
  - Com renda e desocupação preenchidas: **17.591 registros** (abr/2015–set/2026).
  - **Validação (escolha de modelos e hiperparâmetros):** set/2024–ago/2025 (**1.565** registros).
  - **Teste (avaliação final, usado uma única vez):** out/2025–set/2026 (**1.706** registros observados, cobrindo 95,2% a 98,3% do mercado). Set/2025 fica fora da validação para evitar vazamento sobre out/2025.

### Os 19 atributos (por grupo)

Definidos em [`pipeline/src/dados.py`](pipeline/src/dados.py). O **Cenário A** utiliza os 16 primeiros atributos (sem indicadores socioeconômicos) e o **Cenário B** utiliza todos os 19.

| Grupo | Qtd. | Atributos | Descrição resumida |
|---|---:|---|---|
| **Identificação** | 2 | `marca`, `modelo_base` | Fabricante e modelo-base conciliado (categóricos) |
| **Calendário** | 1 | `mes_do_ano` | Mês do calendário (1 a 12) |
| **Histórico do modelo** | 9 | `unidades_ultimo_disponivel`, `defasagem_ultimo_disponivel`, `unidades_t2`, `unidades_t3`, `unidades_sazonal_t12`, `unidades_media_3m`, `unidades_media_6m`, `unidades_soma_6m`, `n_meses_hist_6m` | Último volume publicado e sua defasagem, defasagens fixas ($t-2$, $t-3$, $t-12$), médias/soma móveis e contagem de meses com dado |
| **Mercado** | 4 | `mercado_total_ultimo_disponivel`, `mercado_total_sazonal_t12`, `mercado_total_media_3m`, `participacao_recente` | Total de veículos leves no Brasil (último disponível, sazonal $t-12$, média 3m) e fatia recente do modelo |
| **Socioeconômicos** *(Cenário B)* | 3 | `juros`, `renda`, `desocupacao` | Juros do financiamento (% a.m., BCB), variação 12m da renda real (% PNAD) e taxa de desocupação (% PNAD) |

---

## Pipeline

![Diagrama do pipeline de dados e modelagem](diagrama_pipeline.png)

1. **Coleta e conciliação ([`scripts/`](scripts/)):** raspagem e consolidação das séries do AUTOO, BCB e IBGE, validação contra a Fenabrave e geração do painel temporal *as-of* (`painel_reconstrucao.csv`).
2. **Análise exploratória e modelagem manual ([`pipeline/`](pipeline/)):** avaliação em janela expansível mês a mês com métricas MAE, RMSE, WMAPE e R², comparação de 16 regressores, ajuste fino com Optuna e ensemble.
3. **AutoML e comparação (`notebook_pycaret/`):** experimento no PyCaret 3.3.2 sob o mesmo protocolo temporal e comparação estatística (bootstrap pareado em blocos por mês) contra o pipeline manual.
4. **Aplicação web e container ([`app/`](app/)):** API FastAPI servindo inferência sobre um recorte enxuto do painel (`689,6 KB`), frontend HTML/JS puro com Chart.js e empacotamento em Docker compatível com o Render.

---

## Resultados

### Pipeline manual (teste: out/2025–set/2026, 1.706 previsões)

| Modelo | Cenário | MAE (un.) | RMSE (un.) | WMAPE | R² |
|---|---|---:|---:|---:|---:|
| Ensemble ajustado com Optuna (CatBoost + LightGBM + XGBoost) | B | 353,9 | 740,6 | **21,57%** | 0,908 |
| CatBoost | B | 358,9 | 750,4 | **21,88%** | 0,906 |
| CatBoost | A | 368,7 | 775,4 | 22,47% | 0,899 |
| Ridge | A | 385,2 | 797,4 | 23,48% | 0,894 |
| Ridge | B | 393,8 | 803,9 | 24,00% | 0,892 |
| Último valor (referência) | A | 442,4 | 940,7 | 26,97% | 0,852 |

Dezesseis abordagens foram comparadas no cenário B ([`pipeline/README.md`](pipeline/README.md)). Modelos de árvore e SVR ficaram empatados estatisticamente entre 21,6% e 22,5% de WMAPE; modelos lineares, KNN e rede neural (MLP) ficaram 2 a 3,5 p.p. atrás. O ensemble com Optuna atingiu 19,89% na validação e 21,57% no teste (diferença de −0,31 p.p. frente ao CatBoost B, IC 95% de −0,03 a +0,68 — empate estatístico).

> **Nota sobre o protótipo da Entrega 1:** o WMAPE de **21,76%** citado em [`LEIA-ME.md`](LEIA-ME.md) vem do protótipo inicial ([`scripts/08_prototipo.py`](scripts/08_prototipo.py)), que usava validação de 18 meses (mar/2024–ago/2025) e combinação pós-processada (75% CatBoost + 25% `total_previsto_x_participacao`). Os números oficiais da Entrega 2 são os do [`pipeline/`](pipeline/) acima (**21,88%** no CatBoost B e **21,57%** no ensemble Optuna).

### PyCaret × pipeline manual

<!-- TODO: tabela da etapa 3 (comparação no teste: Último valor, Ridge A/B, CatBoost A/B, ensemble Optuna e modelos do PyCaret, com WMAPE de validação e teste) -->

### Modelo da aplicação

<!-- TODO: registrar o modelo escolhido pela validação na etapa 3, suas métricas finais de validação/teste e a atualização dos prints sem o selo provisório -->

Atualmente [`app/models/`](app/models/) contém um modelo provisório (`HistGradientBoostingRegressor` com alvo em `log1p`, marcado com `"provisorio": true`) para validar a API, o frontend e o container Docker enquanto a escolha final da etapa 3 é integrada.

---

## Estrutura do repositório

```text
a2-mineracao-dados-emplacamentos/
├── app/                                 # Aplicação web FastAPI + frontend + Docker
│   ├── backend/main.py                  # API de inferência e seleção encadeada
│   ├── frontend/index.html              # Interface web com Chart.js
│   ├── dados/painel_app.csv             # Recorte enxuto do painel (2024-01–2026-09, 689,6 KB)
│   ├── models/                          # Modelo serializado (.pkl) e metadados.json
│   ├── Dockerfile                       # Imagem Python 3.11-slim (porta configurável via PORT)
│   ├── requirements.txt                 # Dependências fixadas de inferência
│   └── README.md                        # Instruções detalhadas do app e contrato do modelo
├── prints/                              # Capturas de tela da aplicação e do deploy
├── notebook_pycaret/                    # Notebooks de modelagem PyCaret e comparação (etapas 2–3)
├── pipeline/                            # Pipeline manual de regressão (Entrega 2)
│   ├── notebooks/                       # Notebooks 01 (EDA), 02 (modelagem) e 03 (comparação)
│   ├── src/                             # Módulos Python (dados, modelos, métricas, ajuste, dispositivo)
│   ├── resultados/                      # Métricas, previsões (CSV), logs e figuras
│   ├── relatorio/                       # Relatório técnico em PDF e HTML
│   ├── apresentacao/                    # Slides da apresentação em PDF
│   └── README.md
├── scripts/                             # Coleta, conciliação, validação as-of e protótipo (Entrega 1)
├── dados_autoo/                         # Dataset construído pelo grupo (alvo, indicadores, painéis)
├── dados_externos/                      # Séries econômicas e manifestos de coleta
├── Proposta_Dataset_Grupo2_Regressao.*  # Proposta de dataset (Entrega 1, PDF e DOCX)
├── requirements-pycaret.txt             # Dependências do ambiente PyCaret (Python 3.11)
├── diagrama_pipeline.png                # Diagrama do fluxo de dados e modelagem
└── LEIA-ME.md                           # Documentação detalhada da Entrega 1
```

---

## Como reproduzir

### 1. Ambiente PyCaret (Python 3.11)

O PyCaret 3.3.2 requer Python ≤ 3.11 e pandas < 2.2. A partir da raiz do repositório:

```bash
python3.11 -m venv .venv-pycaret311
source .venv-pycaret311/bin/activate
pip install -r requirements-pycaret.txt
```

Ou com `uv`:

```bash
uv venv .venv-pycaret311 --python 3.11
uv pip install --python .venv-pycaret311/bin/python -r requirements-pycaret.txt
```

### 2. Pipeline manual

A partir da raiz do repositório:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r pipeline/requirements.txt
cd pipeline
python -m src.experimento      # experimento principal (validação e teste)
python -m src.comparacao       # comparação de 16 modelos
python -m src.ajuste           # ajuste com Optuna + ensemble
```

**GPU opcional:** o pipeline detecta CUDA automaticamente em [`pipeline/src/dispositivo.py`](pipeline/src/dispositivo.py) e cai para CPU quando não há GPU disponível. Para forçar o dispositivo, defina `A2_DEVICE=cpu` ou `A2_DEVICE=cuda` (ex.: `A2_DEVICE=cpu python -m src.ajuste`). Os resultados versionados do Optuna foram gerados em GPU; em CPU o tempo de execução é maior e os números podem variar levemente.

### 3. Aplicação web local

Com o ambiente de inferência instalado (consulte [`app/README.md`](app/README.md) para detalhes):

```bash
pip install -r app/requirements.txt
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

Acesse `http://localhost:8000` (interface) ou `http://localhost:8000/docs` (Swagger).

### 4. Docker (build e execução local)

A partir da raiz do repositório:

```bash
docker build -t matheusnardi/emplacamentos-veiculos:latest app/
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:latest
```

Para testar a porta dinâmica injetada pelo Render (`PORT`):

```bash
docker run --rm -e PORT=9090 -p 9090:9090 matheusnardi/emplacamentos-veiculos:latest
```

### 5. Executar diretamente do Docker Hub

Sem precisar clonar ou construir a imagem localmente:

```bash
docker pull matheusnardi/emplacamentos-veiculos:latest
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:latest
```

---

## Entregas

- **Entrega 1 (Proposta de Dataset):** [`Proposta_Dataset_Grupo2_Regressao.pdf`](Proposta_Dataset_Grupo2_Regressao.pdf) / [`.docx`](Proposta_Dataset_Grupo2_Regressao.docx), [`LEIA-ME.md`](LEIA-ME.md), [`gerar_proposta.py`](gerar_proposta.py) e [`scripts/`](scripts/).
- **Entrega 2 (Pipeline, Relatório, Apresentação e Aplicação):**
  - Pipeline e notebooks: [`pipeline/README.md`](pipeline/README.md)
  - Relatório técnico: [`pipeline/relatorio/Relatorio_Tecnico_Grupo2_Regressao.pdf`](pipeline/relatorio/Relatorio_Tecnico_Grupo2_Regressao.pdf)
  - Slides da apresentação: [`pipeline/apresentacao/Apresentacao_Grupo2_Regressao.pdf`](pipeline/apresentacao/Apresentacao_Grupo2_Regressao.pdf)
  - Aplicação web e Docker: [`app/README.md`](app/README.md)
