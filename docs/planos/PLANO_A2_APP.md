# Plano: PyCaret, comparação com o pipeline manual, app web, Docker e deploy

**Repositório:** fork `Matheus-Nardi/a2-mineracao-dados-emplacamentos` (remoto `origin`); o original do Ítalo é o remoto `upstream`.
**Branch:** `feat/pycaret-app-docker`. Ao final, abrir PR para `italobeckman/a2-mineracao-dados-emplacamentos`.
**Modelos de referência das aulas:** `../14_aula/projeto/` (Dockerfile, backend com pkl do PyCaret) e `../13_trabalho/grupo2_clusterizacao_seeds_13/` (estrutura, README, prints).

## Regras gerais

- **Não alterar o que o Ítalo fez** além do necessário (item 1). Tudo novo entra em pastas novas: `notebook_pycaret/`, `app/`, `prints/`.
- **Sem GPU** na máquina. Nada pode exigir CUDA.
- **Mesmo protocolo de avaliação do pipeline manual** (é o que torna a comparação justa):
  - dataset: `dados_autoo/painel/painel_reconstrucao.csv` filtrado por `pipeline/src/dados.py::dataset_modelagem`;
  - atributos: `CENARIOS["A"]` e `CENARIOS["B"]` de `pipeline/src/dados.py` (19 no B);
  - validação `VALIDACAO` (set/2024–ago/2025) para escolher modelo e hiperparâmetros; teste `TESTE` (out/2025–set/2026) usado **uma única vez**;
  - janela expansível mês a mês com `separar(dados, mes)` (treino só com o que estava publicado no corte);
  - métricas: MAE, RMSE, WMAPE e R² com as fórmulas de `pipeline/src/metricas.py`.
- Commits pequenos, um por item, mensagens em pt-br.

## 0. Ambiente PyCaret (Python 3.11)

O pipeline do Ítalo usa pandas 3.x / Python novo; o PyCaret 3.3.2 exige Python ≤ 3.11 e pandas < 2.2. Usar **dois ambientes**:

- `.venv/` → `pipeline/requirements.txt` (do Ítalo, intocado), para o pipeline manual;
- **PyCaret → reutilizar a venv já existente `../.venv-pycaret311/`** (fora do repositório, em `mineracao/`). Ela já tem Python 3.11, `pycaret==3.3.2`, `pandas==2.1.4`, `numpy==1.26.4`, `scikit-learn==1.4.2`, `lightgbm==4.7.0`, `category-encoders==2.7.0`, `joblib==1.3.2`, `scipy==1.11.4`, `matplotlib==3.7.5`, `six`, `ipykernel`. **Faltam `catboost` e `xgboost`**: instalar com `uv pip install --python ../.venv-pycaret311/bin/python catboost xgboost`, escolhendo versões compatíveis com numpy 1.26 (não atualizar nenhum pacote já instalado; conferir com `pip list` antes e depois). Não criar outra venv.
- Gerar `requirements-pycaret.txt` no repositório com as versões efetivamente usadas (`pip freeze` filtrado), para quem clonar recriar o ambiente. Registrar o kernel Jupyter (`python -m ipykernel install --user --name a2-pycaret311`) e usá-lo nos notebooks novos.
- `metricas.resumo` usa `groupby(...).apply(include_groups=False)`, que não existe no pandas 2.1. No notebook PyCaret, importar só `mae/rmse/wmape/r2` e fazer o agrupamento localmente. Importar `dados.py` deve funcionar; se não funcionar, copiar as constantes necessárias com comentário apontando a origem.

**Aceite:** `import pycaret, catboost, xgboost, pipeline.src.dados` funciona na `../.venv-pycaret311` e o dataset carrega com o mesmo nº de registros do log do Ítalo (`pipeline/resultados/log_experimento.txt`).

## 1. GPU opcional no pipeline manual (manter o suporte do Ítalo)

A GPU **continua suportada**; só deixa de ser obrigatória.

- Criar um ponto único, ex. em `pipeline/src/dados.py` ou novo `pipeline/src/dispositivo.py`: `DISPOSITIVO = os.environ.get("A2_DEVICE") or ("cuda" if <CUDA disponível> else "cpu")`. Detecção de CUDA sem depender do torch, ex.: tentar `xgboost` com `device="cuda"` num ajuste minúsculo dentro de `try/except`, ou checar `torch.cuda.is_available()` se o torch estiver instalado.
- `pipeline/src/ajuste.py:44` e `pipeline/src/modelos_extras.py:179`: `device="cuda"` → `device=DISPOSITIVO`.
- Comportamento: na máquina do Ítalo, com GPU, nada muda (usa `cuda` automaticamente); sem GPU, cai para `cpu`; `A2_DEVICE=cpu|cuda` força.
- Imprimir no log qual dispositivo foi usado.
- O PyTorch em `modelos_extras.py` já cai para CPU.
- Não é preciso rerodar a comparação/Optuna inteiros; basta rodar `python -m src.experimento` (CPU, ~minutos) e confirmar que reproduz `metricas_teste.csv`.

**Aceite:** `src.experimento` roda sem GPU e as métricas batem com as versionadas (tolerância de arredondamento); `ajuste.py`/`modelos_extras.py` importam e escolhem `cpu` nesta máquina. README: os resultados do Optuna foram gerados em GPU; em CPU o tempo é maior e os números podem variar levemente.

## 2. Notebook PyCaret — `notebook_pycaret/04_pycaret_regressao.ipynb`

Estrutura no estilo da Atv12 / aula 14, com markdown explicando cada etapa:

1. Carga do dataset com `dataset_modelagem`, cenário B (rodar também A se o tempo permitir).
2. Divisão: treino = meses-alvo anteriores a set/2024 com alvo publicado até o corte de set/2024; validação = `VALIDACAO`.
3. `setup(data=treino, test_data=validacao, target="unidades", fold_strategy="timeseries", fold=5, data_split_shuffle=False, fold_shuffle=False, categorical_features=["marca","modelo_base"], ignore_features=CONTROLE, transform_target=True, session_id=42)`. O `transform_target` corresponde ao log usado pelo Ítalo; justificar no markdown.
4. `add_metric("wmape", "WMAPE", função, greater_is_better=False)`.
5. `compare_models(sort="WMAPE", n_select=3)` → tabela. Excluir modelos lentos demais (ex.: `svm`, `kr`) se necessário e anotar.
6. `tune_model` no top 3 (`optimize="WMAPE"`), `blend_models` com os ajustados; escolher o melhor **pela validação**.
7. Avaliação no **teste**, mês a mês: para cada mês de `TESTE`, `separar(dados, mes)`, treinar o pipeline escolhido no treino desse mês (reutilizar o `Pipeline` sklearn do PyCaret com `sklearn.base.clone`, ou `create_model` com os mesmos hiperparâmetros) e prever. Salvar `pipeline/resultados/pycaret_previsoes_teste.csv` no mesmo formato de `previsoes_teste.csv`.
8. Gráficos do PyCaret relevantes (`plot_model` residuals, error, feature) salvos em `pipeline/resultados/figuras/pycaret_*.png`.
9. `finalize_model` + `save_model` com todos os dados até set/2026 → `app/models/modelo_emplacamentos.pkl` (**somente se** o PyCaret for o vencedor do item 3; ver lá).

**Aceite:** notebook executado do início ao fim, sem erros, com saídas salvas; CSV de previsões do teste gerado.

## 3. Comparação PyCaret × pipeline manual — `notebook_pycaret/05_comparacao_pycaret_manual.ipynb`

- Tabela única, no teste (1.706 previsões): Último valor, Ridge A/B, CatBoost A/B, ensemble Optuna (de `ajuste_teste.csv`) e o(s) modelo(s) do PyCaret. Colunas: n, MAE, RMSE, WMAPE, R², e WMAPE da validação.
- Conferir que as linhas comparadas são as mesmas (chave `mes, marca, modelo_base`).
- Bootstrap pareado em blocos por mês do PyCaret contra o CatBoost B e contra o ensemble (reaproveitar a lógica de `pipeline/src/comparacao.py`/`ajuste.py`).
- WMAPE por mês e por faixa de volume (`faixa_volume` de `experimento.py`), gráfico de barras.
- Discussão curta: o que o PyCaret automatizou, o que precisou ser feito à mão (corte temporal, elegibilidade, janela expansível), custo de tempo.
- **Escolha do modelo do app:** o melhor **na validação** entre todos (não pelo teste). Registrar a decisão em `app/models/metadados.json` (nome, origem, hiperparâmetros, métricas de validação e teste, data de treino, versões das bibliotecas).
  - Se o vencedor for do PyCaret → `save_model` do item 2.9.
  - Se for do pipeline manual (CatBoost/ensemble) → treinar o estimador com todos os dados até set/2026 e salvar com `joblib` em `app/models/modelo_emplacamentos.pkl`, junto do pré-processamento. Nesse caso a imagem não precisa do PyCaret; ajustar `app/requirements.txt`.

**Aceite:** tabela e gráficos gerados; decisão justificada em markdown e em `metadados.json`.

## 4. Backend — `app/backend/main.py` (FastAPI, estilo aula 14)

O app **não recebe atributos digitados**: o usuário escolhe marca, modelo e mês, e o backend busca a linha no painel.

- `app/dados/painel_app.csv`: subconjunto do painel (linhas elegíveis, colunas do cenário escolhido + `mes`, `unidades`), gerado por `app/gerar_dados_app.py`. O CSV completo tem 70 MB; o recorte deve ficar pequeno (ex.: meses a partir de 2024 e histórico de unidades para o gráfico).
- Rotas:
  - `GET /` → frontend; `GET /health`;
  - `GET /marcas`; `GET /modelos?marca=`; `GET /meses?marca=&modelo=`;
  - `POST /prever` `{marca, modelo_base, mes}` → `{previsto, real (ou null), erro_abs, erro_pct, historico: [{mes, unidades}], atributos_usados}`;
  - `GET /sobre` → conteúdo de `metadados.json` (modelo, métricas).
- Validação com pydantic; 404 para combinação inexistente; carregar o modelo uma vez na inicialização.

**Aceite:** `uvicorn app.backend.main:app` local; todas as rotas respondem; previsão de uma linha de teste igual à do CSV de previsões (tolerância mínima).

## 5. Frontend — `app/frontend/index.html`

- Selects encadeados: marca → modelo → mês.
- Cartão com previsão, valor real (se houver) e erro.
- Gráfico do histórico de emplacamentos com o ponto previsto (Chart.js via cdnjs, versão fixa).
- Rodapé com o modelo usado e WMAPE de teste (via `/sobre`).
- Sem build; HTML + JS puro, como nas aulas.

**Aceite:** fluxo completo no navegador; prints `prints/1_selecao.png`, `prints/2_resultado.png`.

## 6. Docker — `app/Dockerfile`, `app/.dockerignore`, `app/requirements.txt`

- Base no Dockerfile da aula 14: `python:3.10/3.11-slim`, `libgomp1`, `PYTHONDONTWRITEBYTECODE`, `PYTHONUNBUFFERED`, `MPLCONFIGDIR=/tmp/matplotlib`, `EXPOSE 8000`, `CMD uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}` (Render injeta `PORT`).
- `requirements.txt` só com o necessário para inferência, **com as mesmas versões do treino** (lição da Atv13: incluir `six` se o PyCaret for usado).
- Medir tamanho da imagem e RAM em repouso + uma previsão (`docker stats`). Limite do Render gratuito: 512 MB.

**Aceite:** `docker build -t matheusnardi/emplacamentos-veiculos:latest app/` e `docker run -p 8000:8000 ...` funcionando; tamanho e RAM anotados no README.

## 7. Docker Hub e Render

- `docker push matheusnardi/emplacamentos-veiculos:latest` (**o Matheus faz o login/push**, pedir confirmação antes).
- Testar `docker pull` + `run` a partir do Hub.
- Render: Web Service a partir da imagem do Docker Hub (o Matheus cria o serviço).
- Prints: `prints/docker_terminal.png`, `prints/docker_hub.png`, `prints/render.png`.

## 8. Documentação e PR

- `README.md` da raiz: nova seção "Aplicação" (como rodar local, Docker, link do Hub e do Render), nova seção "PyCaret × pipeline manual" com a tabela, estrutura atualizada.
- Corrigir inconsistências encontradas na revisão: `LEIA-ME.md` cita `evidencias/` (inexistente); `pipeline/README.md` usa `cd a2`; explicar que os números de `scripts/08_prototipo.py` (21,76%) são do protótipo da entrega 1 e os do `pipeline/` (21,88%) são os finais.
- **Não** mover pastas do Ítalo (quebraria caminhos dos notebooks). Reorganização maior só se combinada com ele.
- Push da branch no `origin` e PR para `upstream` com resumo das mudanças (**pedir confirmação ao Matheus antes do push/PR**).

## Ordem e pontos de parada

| Item | Para e reporta ao Claude/Matheus? |
|---|---|
| 0–1 | Sim: confirmar que o ambiente funciona e que o experimento reproduz em CPU |
| 2–3 | Sim: mostrar a tabela comparativa e o modelo escolhido antes de construir o app |
| 4–6 | Sim: app rodando no Docker local, com tamanho e RAM |
| 7–8 | Executados com o Matheus (credenciais e PR) |
