# Aplicação Web — Previsão de Emplacamentos de Veículos

Aplicação FastAPI + frontend HTML/JS puro + container Docker para consultar previsões mensais de emplacamentos de veículos leves no Brasil (Grupo 2 — Mineração de Dados).

O frontend (**Emplacamotors**) oferece três abas sem etapa de build, restritas aos meses do **período de teste (`out/2025–set/2026`)** para evitar avaliação dentro da amostra:

- **Panorama:** grade de cards usando as previsões da **avaliação mês a mês** (`app/dados/previsoes_teste_app.csv`, 1.706 linhas — janela expansível onde cada mês foi previsto por um modelo treinado apenas com o que já estava publicado no corte), garantindo paridade exata de WMAPE e totais com a aba Métricas.
- **Prever:** consulta e simulação por marca/modelo/mês usando o modelo único serializado (`.pkl`, treinado até `ago/2025` com corte em `2025-09-30`), exibindo ao lado a previsão da avaliação mês a mês, a última venda conhecida no corte (T-2), o valor real, o erro típico, o histórico real (desde jan/2024) e o bloco avançado editável.
- **Prever** aceita os 12 meses do teste e também **out/2026 e nov/2026** (previsão além dos dados, sem valor real), e tem um bloco de **cenário socioeconômico** (juros, renda e desocupação) pré-preenchido com os valores publicados até o corte, que pode ser alterado para simular. O resultado mostra a previsão com os valores publicados e com o cenário, e avisa quando um valor sai da faixa vista no treino.
- **Prever** também mostra as **métricas deste carro no teste** (WMAPE, MAE e viés do carro contra o modelo inteiro, com o gráfico real × previsto mês a mês) e o **peso de cada atributo** na previsão (valores SHAP do ensemble; alterna entre "Nesta previsão" e "Média no teste").
- **Métricas:** comparação completa de modelos, importância média dos atributos, cenários A × B, dispersão previsto × real, faixas de porte e rankings vindos de `/metricas`.

> **Nota sobre meses fora do teste:** `/catalogo` recusa com **HTTP 422** qualquer mês fora de `2025-10..2026-09`; `/prever` aceita também `2026-10` e `2026-11`. Meses anteriores ficam em `painel_app.csv` apenas para desenhar a série histórica real.
>
> **Meses futuros (`app/gerar_previsao_futura.py`):** os atributos de out/2026 e nov/2026 são calculados chamando `scripts/painel_autoo.construir`, a mesma função que gerou o painel; o script confere que as 107.404 linhas já existentes saem idênticas antes de usar as novas. Cada mês futuro tem o seu modelo (`models/modelo_futuro_AAAA-MM.pkl`), treinado com os alvos publicados até o corte daquele mês (out/2026: até ago/2026, n = 30.139; nov/2026: até set/2026, n = 30.286). Dez/2026 em diante precisa de novos dados coletados, pois o t−2 ainda não existe no painel.
>
> **Cenário socioeconômico:** o modelo aprendeu associações, não causa e efeito; os três indicadores andam juntos no histórico (juros baixos coincidiram com desocupação alta e com a pandemia), então mexer em um deles pode ter efeito contraintuitivo. O modelo dos meses do teste nunca viu desocupação abaixo de 5,8% no treino, e em 10 dos 12 meses do teste o valor publicado é menor: as árvores tratam como o menor valor visto.

## Estrutura

```text
app/
├── backend/
│   └── main.py                    # API FastAPI e entrega do frontend
├── frontend/
│   ├── index.html                 # Interface web (HTML + JS puro, gráficos em Highcharts)
│   └── vendor/highcharts/         # Highcharts 13.1.1 servido localmente (funciona sem internet; ver LEIA-ME.txt)
├── dados/
│   ├── painel_app.csv             # Recorte enxuto do painel (2024-01 a 2026-09, ~690 KB)
│   └── previsoes_teste_app.csv    # Previsões da avaliação mês a mês no teste (1.706 linhas, ~146 KB)
├── models/
│   ├── modelo_emplacamentos.pkl           # Ensemble definitivo treinado até ago/2025 (5,60 MB; vai na imagem)
│   ├── modelo_emplacamentos_completo.pkl  # Mesmo Ensemble treinado até set/2026 (5,65 MB; fora da imagem)
│   ├── metadados.json                     # Contrato de atributos, hiperparâmetros, métricas e decisão final
│   ├── importancia.json                   # Peso médio (|SHAP|) de cada atributo no teste
│   ├── modelo_futuro_2026-10.pkl          # Ensemble treinado até ago/2026 (corte 30/09/2026)
│   ├── modelo_futuro_2026-11.pkl          # Ensemble treinado até set/2026 (corte 31/10/2026)
│   ├── futuro.json                        # Meses futuros, cortes, treinos e faixas socioeconômicas
│   └── metricas.json                      # Métricas do teste (inclui PyCaret), faixas de porte e scatter (~194 KB)
├── gerar_dados_app.py                     # Gera app/dados/painel_app.csv e app/dados/previsoes_teste_app.csv
├── gerar_metricas_app.py                  # Monta app/models/metricas.json a partir de pipeline/resultados/
├── gerar_importancia_app.py               # Gera app/models/importancia.json (SHAP no teste)
├── gerar_previsao_futura.py               # Atributos e modelos de out/nov 2026
├── validar_app.py                         # Validação ponta a ponta contra o app no ar
├── treinar_modelo_app.py                  # Treina o Ensemble definitivo até ago/2025 (corte 2025-09-30)
├── requirements.txt                       # Dependências enxutas de inferência (sem PyCaret, com xgboost-cpu)
├── Dockerfile                             # Imagem Python 3.11-slim preparada para execução local e Render
└── .dockerignore
```

## Como rodar localmente

### Criando um ambiente virtual Python 3.11 (a partir da raiz do repositório)

```bash
python3.11 -m venv .venv-app
source .venv-app/bin/activate       # Windows: .venv-app\Scripts\activate
pip install -r app/requirements.txt
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

Ou entrando em `app/`:

```bash
cd app
python3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Se você já criou o ambiente PyCaret do repositório (`.venv-pycaret311` com `notebook_pycaret/requirements.txt`), basta ativá-lo, garantir `fastapi` e `uvicorn` instalados e rodar `uvicorn app.backend.main:app --host 0.0.0.0 --port 8000` a partir da raiz.

Acesse `http://localhost:8000` (interface web) ou `http://localhost:8000/docs` (Swagger).

### Regenerar dados, métricas e modelo do app

A partir da raiz do repositório (requer `dados_autoo/painel/painel_reconstrucao.csv` e `pipeline/resultados/`):

```bash
python app/treinar_modelo_app.py
python app/gerar_dados_app.py      # antes das métricas: gerar_metricas_app.py lê app/dados/painel_app.csv
python app/gerar_metricas_app.py
# meses futuros (out/nov 2026): atributos + um modelo por mês, também no container
docker run --rm -v "$PWD:/repo" -w /repo matheusnardi/emplacamentos-veiculos:dev python app/gerar_previsao_futura.py
# importância dos atributos: precisa das versões da imagem (Python 3.11), por isso roda no container
docker run --rm -v "$PWD/app:/app" -w /app matheusnardi/emplacamentos-veiculos:dev python gerar_importancia_app.py
```

As faixas de porte de `metricas.json` são definidas pelo volume conhecido no corte (`unidades_media_6m`), não pelo valor real do mês: agrupar pelo próprio alvo cria um viés artificial (as linhas de venda alta parecem subestimadas e as de venda baixa, superestimadas).

### Modelo completo para meses futuros (`modelo_emplacamentos_completo.pkl`)

O arquivo `app/models/modelo_emplacamentos_completo.pkl` (treinado sobre os **30.286** registros até `set/2026` no notebook 05) fica versionado fora da imagem Docker (listado em `app/.dockerignore`). Ele **não** é usado na avaliação do teste `out/2025–set/2026` para evitar vazamento dentro da amostra; destina-se a prever meses futuros (`out/2026` em diante) quando o painel completo for regerado pelos scripts em `scripts/`.

## Como rodar em Docker

A partir da raiz do repositório:

```bash
docker build -t matheusnardi/emplacamentos-veiculos:dev app/
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:dev
```

Para simular a variável `PORT` injetada pelo Render:

```bash
docker run --rm -e PORT=9090 -p 9090:9090 matheusnardi/emplacamentos-veiculos:dev
```

## Contrato do modelo e troca pelo modelo final

O backend é agnóstico à biblioteca usada no treino e depende **apenas** de dois arquivos em `app/models/`:

1. **`app/models/modelo_emplacamentos.pkl`**
   - Objeto carregável via `joblib.load(...)` (pipeline `scikit-learn`, `TransformedTargetRegressor` ou pipeline salvo pelo PyCaret com `save_model`).
   - Deve expor `.predict(X)` aceitando um `pandas.DataFrame` contendo **exatamente** as colunas listadas em `atributos` (sem colunas de controle como `mes`, `data_corte` ou `data_disponibilidade_alvo`).
   - O retorno de `.predict(X)` pode ser `numpy.ndarray` ou `pandas.Series` (o backend extrai o escalar com `np.asarray(...).ravel()[0]`).

2. **`app/models/metadados.json`**
   - JSON UTF-8 contendo, no mínimo:
     - `"atributos"`: lista ordenada dos nomes de colunas esperadas por `modelo.predict(...)` (todas presentes em `app/dados/painel_app.csv`);
     - `"modelo"` (ou `"nome"`): nome legível do modelo exibido em `/health`, `/sobre` e no rodapé do frontend;
     - `"provisorio"`: `false` no modelo final (quando `true`, o frontend exibe o aviso *Modelo provisório em uso*);
     - `"cenario"`, `"periodo_treino"`, `"metricas"` (`validacao` e `teste` com `mae`, `rmse`, `wmape`, `r2`, `n`), `"hiperparametros"`, `"data_treino"`, `"versoes"`.

### Passo a passo para trocar o modelo provisório pelo final

1. Salve o modelo vencedor em `app/models/modelo_emplacamentos.pkl`:
   - Se for do **PyCaret**: `save_model(modelo_final, "app/models/modelo_emplacamentos")` (o PyCaret acrescenta `.pkl` automaticamente).
   - Se for do **pipeline manual** (CatBoost / scikit-learn / ensemble): `joblib.dump(modelo_final, "app/models/modelo_emplacamentos.pkl")`.
2. Atualize `app/models/metadados.json` com `"provisorio": false`, o nome real do modelo, a lista exata de `"atributos"` (cenário A ou B), hiperparâmetros, métricas de validação/teste e versões das bibliotecas.
3. (Opcional) Se o modelo final **não** depender do PyCaret, remova `pycaret` (e os pacotes de boosting não utilizados) de `app/requirements.txt` para reduzir o tamanho da imagem Docker.
4. Reconstrua a imagem Docker e valide `/health`, `/sobre`, `/prever` e o consumo de RAM (`docker stats --no-stream`):

```bash
docker build -t matheusnardi/emplacamentos-veiculos:latest app/
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:latest
```

## Validar o app

Com o app no ar (local ou Docker), na raiz do repositório:

```bash
python app/validar_app.py http://localhost:8000 .
```

São 29 checagens: rotas, Panorama igual a `app/dados/previsoes_teste_app.csv` (1.706 linhas, WMAPE 21,57%), previsões conhecidas, meses futuros, recusas 422/404 e 54 consultas simultâneas. Em 07/12/2026, na imagem montada de um clone limpo da branch `dev`, passaram as 29, com pico de 328 MiB num container limitado a 512 MiB.

## Rotas da API

| Rota | Método | Descrição |
|---|---|---|
| `/` | `GET` | Página web Emplacamotors (3 abas: Panorama, Prever e Métricas) |
| `/health` | `GET` | Status do serviço, nome do modelo, flag `provisorio` e resumo do catálogo |
| `/sobre` | `GET` | Conteúdo completo de `app/models/metadados.json` |
| `/catalogo?mes=AAAA-MM` | `GET` | Previsões da avaliação mês a mês do Panorama (`2025-10..2026-09`, padrão `2026-09`; `422` fora do teste) |
| `/metricas` | `GET` | Conteúdo completo de `app/models/metricas.json` (tabelas, scatter, faixas de porte) |
| `/cenario?mes=AAAA-MM` | `GET` | Juros, renda e desocupação publicados até o corte do mês e a faixa vista no treino |
| `/importancia` | `GET` | Peso médio de cada atributo no teste (`app/models/importancia.json`) |
| `/marcas` | `GET` | Lista ordenada de marcas com registros no período de teste |
| `/modelos?marca=...` | `GET` | Lista ordenada de modelos base da marca no teste (`404` se inexistente) |
| `/meses?marca=...&modelo=...` | `GET` | Lista ordenada de meses do teste (`2025-10..2026-09`) disponíveis (`404` se inexistente) |
| `/prever` | `POST` | Recebe `{marca, modelo_base, mes, atributos_override?}` (`422` fora do teste e dos meses futuros, ou com atributo desconhecido ou fora do domínio) e retorna previsão do `.pkl`, previsão mês a mês, real, última venda (T-2), erro médio no teste, histórico (com a marcação do que já estava publicado no corte), `explicacao` (SHAP da previsão), `desempenho_teste` (métricas do carro no teste) e `metricas_gerais_teste` |

Exemplo de chamada em `/prever`:

```bash
curl -X POST http://localhost:8000/prever \
  -H "Content-Type: application/json" \
  -d '{"marca":"Volkswagen","modelo_base":"Polo","mes":"2026-06"}'
```

## Medições (modelo definitivo — imagem enxuta)

| Item | Valor medido | Observação |
|---|---|---|
| `app/dados/painel_app.csv` | **689,6 KB** (4.416 linhas) | Recorte elegível de `2024-01` a `2026-09` (original completo: 70 MB) |
| `app/dados/previsoes_teste_app.csv` | **146,2 KB** (1.706 linhas) | Avaliação mês a mês no teste (`WMAPE = 21,57%`, paridade exata com `metricas.json`) |
| `app/models/metricas.json` | **193,6 KB** | 26 modelos (inclui PyCaret), 4 faixas de porte com P80 e viés, 176 modelos com MAE, 1.706 pares |
| `app/models/modelo_emplacamentos.pkl` | **5,60 MB** | `Ensemble Optuna (CatBoost + LightGBM + XGBoost)` treinado até `2025-08` (corte `2025-09-30`) |
| `app/models/modelo_emplacamentos_completo.pkl` | **5,65 MB** | Mesmo Ensemble treinado até `2026-09` (**fora da imagem Docker**, para meses futuros) |
| Imagem `matheusnardi/emplacamentos-veiculos:dev` | **1,36 GB** em disco (**325 MB** comprimido) | Antes com PyCaret + XGBoost/NVIDIA: 3,21 GB / 955 MB comprimido (**−58% disco, −66% comprimido**) |
| RAM em repouso (`docker stats`) | **165,1 MiB** | Limite do plano gratuito do Render: 512 MiB |
| RAM após previsões (`docker stats`) | **182,3 MiB** | Inferência validada com diferença `0,0` frente ao ambiente local |
| Com SHAP e meses futuros (07/12, máquina de 32 núcleos) | **226 MiB** em repouso; **312 MiB** após 20 previsões nos 3 modelos | Na mesma máquina, a versão anterior ficava em 206 MiB após previsões. O SHAP do CatBoost roda com 1 thread (com todas, gastava ~100 MB a mais). Imagem: 1,38 GB em disco |

## Gráficos e design

Os gráficos usam **Highcharts 13.1.1**, servido de `frontend/vendor/highcharts/` (sem CDN, funciona offline). O Highcharts é gratuito para uso educacional (trabalho de curso); uso comercial exige licença ([highcharts.com/education](https://www.highcharts.com/education/)). Cada gráfico tem menu de exportação (PNG, SVG, CSV e tabela de dados), fonte no rodapé e, onde ajuda, botões para trocar o tipo (Linhas/Colunas, Barras/Treemap), no estilo do painel do CIGMA/SEMARH-TO. As cores foram validadas para daltonismo (real × previsto e aumenta × reduz).

As previsões e as explicações SHAP rodam numa única thread fixa (`EXECUTOR_MODELO` em `backend/main.py`): com 54 consultas simultâneas o pico ficou em 319 MiB num container limitado a 512 MiB (antes, chegava ao limite).
