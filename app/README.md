# Aplicação Web — Previsão de Emplacamentos de Veículos

Aplicação FastAPI + frontend HTML/JS puro + container Docker para consultar previsões mensais de emplacamentos de veículos leves no Brasil (Grupo 2 — Mineração de Dados).

O frontend (**Emplacamotors**) oferece três abas sem etapa de build: **Panorama** (grade pré-calculada dos modelos elegíveis no período de teste, com filtros, busca, ordenação, variação e erro típico), **Prever** (consulta por marca/modelo/mês, referência "último valor", gráfico histórico e simulação no bloco avançado) e **Métricas** (comparação completa de modelos, cenários A × B, dispersão previsto × real, faixas de porte e rankings vindos de `/metricas`).

> **Nota sobre meses futuros (ex.: out/2026):** o painel termina em `2026-09` e o backend **não** calcula atributos de meses futuros em tempo de serviço (o que geraria divergência entre treino e inferência). Para prever `out/2026`, é necessário regerar o painel completo com os scripts de coleta e integração em `scripts/` e depois executar `app/gerar_dados_app.py`.

## Estrutura

```text
app/
├── backend/
│   └── main.py                    # API FastAPI e entrega do frontend
├── frontend/
│   └── index.html                 # Interface web (selects encadeados + gráfico Chart.js)
├── dados/
│   └── painel_app.csv             # Recorte enxuto do painel (2024-01 a 2026-09, ~690 KB)
├── models/
│   ├── modelo_emplacamentos.pkl   # Modelo serializado (atualmente provisório)
│   ├── metadados.json             # Contrato de atributos, nome do modelo e métricas
│   └── metricas.json              # Métricas do teste, faixas de porte e pares previsto × real (~190 KB)
├── gerar_dados_app.py             # Script que gera app/dados/painel_app.csv a partir do painel completo
├── gerar_metricas_app.py          # Script que monta app/models/metricas.json a partir de pipeline/resultados/
├── treinar_modelo_provisorio.py   # Treina o modelo provisório (scikit-learn) para desenvolvimento
├── requirements.txt               # Dependências fixadas de inferência (compatíveis com PyCaret 3.3.2)
├── Dockerfile                     # Imagem Python 3.11-slim preparada para execução local e Render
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

Se você já criou o ambiente PyCaret do repositório (`.venv-pycaret311` com `requirements-pycaret.txt`), basta ativá-lo, garantir `fastapi` e `uvicorn` instalados e rodar `uvicorn app.backend.main:app --host 0.0.0.0 --port 8000` a partir da raiz.

Acesse `http://localhost:8000` (interface web) ou `http://localhost:8000/docs` (Swagger).

### Regenerar dados, métricas e modelo provisório

A partir da raiz do repositório (requer `dados_autoo/painel/painel_reconstrucao.csv` e `pipeline/resultados/`):

```bash
python app/gerar_dados_app.py
python app/treinar_modelo_provisorio.py
python app/gerar_metricas_app.py
```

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

## Rotas da API

| Rota | Método | Descrição |
|---|---|---|
| `/` | `GET` | Página web Emplacamotors (3 abas: Panorama, Prever e Métricas) |
| `/health` | `GET` | Status do serviço, nome do modelo, flag `provisorio` e resumo do catálogo |
| `/sobre` | `GET` | Conteúdo completo de `app/models/metadados.json` |
| `/catalogo?mes=AAAA-MM` | `GET` | Previsões pré-calculadas do Panorama (padrão: último mês do teste, `2026-09`) |
| `/metricas` | `GET` | Conteúdo completo de `app/models/metricas.json` (tabelas, scatter, faixas de porte) |
| `/marcas` | `GET` | Lista ordenada de marcas disponíveis no painel |
| `/modelos?marca=...` | `GET` | Lista ordenada de modelos base da marca (`404` se inexistente) |
| `/meses?marca=...&modelo=...` | `GET` | Lista ordenada de meses `AAAA-MM` disponíveis (`404` se inexistente) |
| `/prever` | `POST` | Recebe `{marca, modelo_base, mes, atributos_override?}` e retorna previsão, referência, erro típico, histórico e atributos |

Exemplo de chamada em `/prever`:

```bash
curl -X POST http://localhost:8000/prever \
  -H "Content-Type: application/json" \
  -d '{"marca":"Volkswagen","modelo_base":"Polo","mes":"2026-06"}'
```

## Medições (modelo provisório)

| Item | Valor medido | Observação |
|---|---|---|
| `app/dados/painel_app.csv` | **689,6 KB** (4.416 linhas) | Recorte elegível de `2024-01` a `2026-09` (original completo: 70 MB) |
| `app/models/metricas.json` | **189,9 KB** | 23 modelos na tabela, 4 faixas de porte, 176 modelos com MAE, 1.706 pares previsto × real |
| `app/models/modelo_emplacamentos.pkl` | **877,9 KB** | `HistGradientBoostingRegressor` + `OneHotEncoder` + `log1p` |
| Imagem `matheusnardi/emplacamentos-veiculos:dev` | **3,21 GB** em disco (**955 MB** comprimido) | Inclui `pycaret==3.3.2`, `catboost==1.2.10`, `xgboost==3.2.0` e `lightgbm==4.7.0` |
| RAM em repouso (`docker stats`) | **179,5 MiB** | Com os 12 meses do Panorama pré-calculados; limite gratuito do Render: 512 MiB |
| RAM após previsão (`docker stats`) | **181,1 MiB** | Reavaliar ao substituir pelo modelo final caso carregue PyCaret em runtime |
