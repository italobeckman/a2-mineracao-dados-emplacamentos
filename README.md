<div align="center">

# Emplacamotors

**Previsão de emplacamentos de veículos leves no Brasil, modelo a modelo**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyCaret](https://img.shields.io/badge/PyCaret-3.3.2-1F77B4?logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00?logo=python&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165.2-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-container-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-deploy-46E3B7?logo=render&logoColor=white)

[Resultados](#resultados) · [Demo](#demo) · [Como funciona](#como-funciona) · [Como rodar](#como-rodar)

**Docker Hub:** [matheusnardi/emplacamentos-veiculos](https://hub.docker.com/r/matheusnardi/emplacamentos-veiculos) · **App online (Render):** [emplacamentos-veiculos-latest.onrender.com](https://emplacamentos-veiculos-latest.onrender.com/)

<br />

<img src="prints/panorama.png" alt="Tela principal do Emplacamotors (aba Panorama) mostrando grade de previsões, filtros laterais e totais do mercado selecionado" width="900" />

</div>

---

## O projeto

Montadoras, concessionárias e analistas do setor automotivo acompanham mês a mês o ritmo de emplacamentos de cada modelo no Brasil. O **Emplacamotors** modela essa série como um problema de regressão supervisionada, estimando as unidades emplacadas de cada modelo-base no mês seguinte a partir apenas do que já havia sido publicado até o fechamento do mês anterior.

| Pergunta | Resposta |
|---|---|
| **O que prevê?** | Emplacamentos mensais (`unidades`) por par `(marca, modelo_base)` de veículos leves novos no Brasil |
| **Com quais dados?** | Histórico de emplacamentos (AUTOO), taxa de juros de financiamento (BCB SGS 25471) e renda/desocupação (IBGE PNAD Contínua) |
| **Para quê?** | Comparar abordagens de regressão temporal (pipeline manual e PyCaret) e disponibilizar a inferência numa aplicação web em container |
| **Até quando?** | Painel de jan/2008 a set/2026; teste externo avaliado uma única vez em out/2025–set/2026 |

---

<a id="resultados"></a>
## Resultados

Avaliação no **teste externo (out/2025–set/2026, 1.706 previsões)**, em janela expansível mês a mês, sem usar o teste na escolha de hiperparâmetros. Os detalhes estatísticos estão no [relatório técnico](pipeline/relatorio/Relatorio_Tecnico_Grupo2_Regressao.pdf) e nos notebooks em [`pipeline/notebooks/`](pipeline/notebooks/).

### Pipeline manual

| Modelo | Cenário | MAE (un.) | RMSE (un.) | WMAPE | R² |
|---|---|---:|---:|---:|---:|
| **Ensemble ajustado com Optuna (CatBoost + LightGBM + XGBoost)** | **B** | **353,9** | **740,6** | **21,57%** | **0,908** |
| CatBoost | B | 358,9 | 750,4 | 21,88% | 0,906 |
| CatBoost | A | 368,7 | 775,4 | 22,47% | 0,899 |
| Ridge | A | 385,2 | 797,4 | 23,48% | 0,894 |
| Ridge | B | 393,8 | 803,9 | 24,00% | 0,892 |
| Último valor (referência) | A | 442,4 | 940,7 | 26,97% | 0,852 |

*Cenário A = 16 atributos sem indicadores socioeconômicos · Cenário B = 19 atributos com juros, renda e desocupação.*

- **Ganho sobre a referência:** o ensemble reduz o WMAPE em **5,40 p.p.** frente ao "Último valor" (IC 95%: 1,10 a 11,65 p.p., consistente no bootstrap por mês); o CatBoost B reduz **5,09 p.p.** (IC 95%: 0,87 a 11,28 p.p.). Entre o ensemble e o CatBoost B há empate estatístico (o ensemble reduz o WMAPE em 0,31 p.p., IC 95%: −0,03 a +0,68 p.p.).
- **Com × sem socioeconômicos (B × A):** no CatBoost, incluir juros, renda e desocupação melhora o WMAPE em **0,60 p.p.** de forma consistente (IC 95%: 0,30 a 0,95 p.p.); no Ridge, a diferença é inconclusiva (−0,52 p.p.).
- **Nota sobre a Entrega 1:** o WMAPE de 21,76% citado em [`LEIA-ME.md`](LEIA-ME.md) vem do protótipo inicial ([`scripts/08_prototipo.py`](scripts/08_prototipo.py), validação de 18 meses e pós-processamento). Os números finais do pipeline manual são os da tabela acima.

### PyCaret × pipeline manual

Comparação sobre exatamente as mesmas **1.706 previsões do teste** (`out/2025–set/2026`, janela expansível mês a mês), ordenada pela **validação (`set/2024–ago/2025`, n = 1.565)** — detalhes em [`notebook_pycaret/04_pycaret_regressao.ipynb`](notebook_pycaret/04_pycaret_regressao.ipynb) e [`notebook_pycaret/05_comparacao_pycaret_manual.ipynb`](notebook_pycaret/05_comparacao_pycaret_manual.ipynb).

| Modelo | Origem | Cenário | MAE (un.) | RMSE (un.) | WMAPE teste | R² teste | WMAPE val. |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ensemble Optuna (CatBoost + LightGBM + XGBoost)** | **Pipeline manual (Optuna)** | **B** | **353,88** | **740,57** | **21,57%** | **0,9082** | **19,89%** |
| CatBoost B | Pipeline manual | B | 358,94 | 750,42 | 21,88% | 0,9057 | 20,29% |
| PyCaret Blend (top 3) B | PyCaret | B | 366,05 | 759,21 | 22,31% | 0,9035 | 20,80% |
| PyCaret RandomForestRegressor B | PyCaret | B | 364,76 | 760,41 | 22,23% | 0,9032 | 20,90% |
| Ridge B | Pipeline manual | B | 393,80 | 803,92 | 24,00% | 0,8918 | 21,20% |
| CatBoost A | Pipeline manual | A | 368,71 | 775,39 | 22,47% | 0,8993 | 21,20% |
| PyCaret RandomForestRegressor A | PyCaret | A | 373,79 | 783,97 | 22,78% | 0,8971 | 21,42% |
| Ridge A | Pipeline manual | A | 385,21 | 797,40 | 23,48% | 0,8935 | 21,79% |
| Último valor | Referência | A | 442,41 | 940,72 | 26,97% | 0,8518 | 24,64% |

![Comparação de WMAPE entre PyCaret e pipeline manual](pipeline/resultados/figuras/pycaret_comparacao_wmape.png)

O **Ensemble Optuna** foi escolhido por ter o menor WMAPE na validação (**19,89%** contra **20,80%** do melhor modelo do PyCaret, `PyCaret Blend (top 3) B`) e ficou à frente também no teste (**21,57%** contra **22,31%**; o PyCaret erra 0,74 p.p. a mais, IC 95% de 0,24 a 1,31 p.p. no bootstrap pareado por mês). Os dois fluxos usam o mesmo dataset e o mesmo teste, mas diferem em pré-processamento (o PyCaret usou Yeo-Johnson no alvo, imputação pela média e target encoding), busca de hiperparâmetros e seleção interna (folds por linha, não por mês), então a comparação é entre fluxos de trabalho, não entre algoritmos.

### Modelo da aplicação

- **Escolhido (pela validação):** **Ensemble Optuna (CatBoost + LightGBM + XGBoost)**, Cenário B (`depende_pycaret: false`).
- **Métricas (avaliação mês a mês no Panorama):** WMAPE validação **19,89%**, WMAPE teste **21,57%**, MAE **353,88**, RMSE **740,57**, R² **0,9082** (1.706 previsões).
- **Artefato `.pkl` da aba Prever:** mesmo Ensemble retreinado até `ago/2025` (`data_corte = 2025-09-30`, 28.450 registros, excluindo `set/2025` para evitar vazamento), obtendo WMAPE **22,23%** e R² **0,9008** no teste como modelo único fixo.
- **Imagem Docker enxuta:** como o vencedor não usa PyCaret em inferência (apenas nos notebooks) e usa `xgboost-cpu==3.2.0`, a imagem final caiu de **3,21 GB** (955 MB comprimido) para **1,36 GB** (**325 MB** comprimido), consumindo **165–182 MiB** de RAM na versão original; com a explicação SHAP e os modelos de out/nov 2026, **226 MiB** em repouso e **312 MiB** após previsões (medido localmente; ver `app/README.md`).

### Veredito do grupo

> O modelo é útil: o Ensemble erra cerca de 354 unidades por carro e por mês (WMAPE de 21,6%), 20% menos que repetir o último valor conhecido (27,0%), com diferença confirmada pelo bootstrap. Ele acerta bem as tendências dos carros médios e grandes, mas é conservador: no teste, a soma das previsões ficou 8,2% abaixo do total real. O PyCaret, com o mesmo dataset e o mesmo teste, chegou perto (22,3%), e o pipeline feito à mão ficou à frente por 0,74 p.p. (IC 95% de 0,24 a 1,31). Como os dois fluxos diferem em pré-processamento, busca de hiperparâmetros e seleção, isso compara fluxos de trabalho, não algoritmos.

---

<a id="demo"></a>
## A demo

O **Emplacamotors** tem três abas, sem etapa de build no frontend e com gráficos em Highcharts servido localmente: **Panorama** (as 10 maiores previsões do mês e uma grade de cards com as previsões da avaliação mês a mês no teste `out/2025–set/2026`, com filtros, busca e erro médio de cada carro), **Prever** (marca, modelo e mês do teste ou de out/nov 2026, com cenário de juros, renda e desocupação editável; mostra a previsão, o valor real, o histórico com o que já estava publicado no corte, as métricas do carro no teste e o peso de cada atributo pelo SHAP) e **Métricas** (comparação de modelos, PyCaret × manual, cenários A × B, erro por faixa de porte, importância dos atributos, previsto × real e rankings).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="prints/prever.png" alt="Aba Prever com selects encadeados, cenário socioeconômico, previsão, histórico e peso de cada atributo" width="440" />
      <br />
      <sub><strong>Prever:</strong> previsão, referência "último valor", erro médio no teste, histórico e simulação de cenário.</sub>
    </td>
    <td align="center" width="50%">
      <img src="prints/metricas.png" alt="Aba Métricas com tabela comparativa de modelos, efeito socioeconômico, faixas de porte e gráfico previsto vs. real" width="440" />
      <br />
      <sub><strong>Métricas:</strong> comparação no teste, ganho sobre a referência, cenários A × B, dispersão e rankings.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="prints/celular.png" alt="Visualização responsiva do Emplacamotors em tela de celular com botão Filtros" width="320" />
  <br />
  <sub><strong>Versão móvel (390 px):</strong> filtros recolhidos atrás do botão <em>Filtros</em> e grade adaptada para celular.</sub>
</p>

### Publicação no Docker Hub

<table>
  <tr>
    <td><img src="prints/docker_terminal.png" alt="Terminal com docker images, docker push da tag latest, container emplacamotors rodando e resposta do /health" width="440" /></td>
    <td><img src="prints/docker_hub.png" alt="Página da imagem matheusnardi/emplacamentos-veiculos no Docker Hub com a tag latest" width="440" /></td>
  </tr>
  <tr>
    <td align="center"><sub>Push da imagem e container rodando a partir do Hub</sub></td>
    <td align="center"><sub>Imagem publicada no Docker Hub (≈ 310 MB comprimida)</sub></td>
  </tr>
</table>

### App online no Render

<p align="center">
  <img src="prints/render.png" alt="Emplacamotors rodando no Render a partir da imagem do Docker Hub" width="900" />
  <br />
  <sub>Deploy no Render a partir da imagem do Docker Hub: <a href="https://emplacamentos-veiculos-latest.onrender.com/">emplacamentos-veiculos-latest.onrender.com</a>. No plano gratuito, o primeiro acesso após um período parado pode levar de 30 a 60 segundos.</sub>
</p>

---

<a id="como-funciona"></a>
## Como funciona

![Diagrama do pipeline de dados e modelagem](diagrama_pipeline.png)

- **Os dados:** o alvo vem do **AUTOO** (jan/2008–set/2026: 225 meses, 778 séries conciliadas e 766 com volume positivo), conferido contra a **Fenabrave** em 16 meses (99,8% das unidades correspondidas, WMAPE de 0,136%). Os indicadores macroeconômicos vêm do **Banco Central (SGS 25471)** e do **IBGE (PNAD Contínua)**. O dataset de modelagem ([`dados_autoo/painel/painel_reconstrucao.csv`](dados_autoo/painel/painel_reconstrucao.csv)) soma **30.286 registros**, **427 modelos-base**, **53 marcas** e **221 meses-alvo** (validação: 1.565 registros em set/2024–ago/2025; teste: 1.706 registros observados em out/2025–set/2026, cobrindo 95,2% a 98,3% do mercado). Os 19 atributos estão definidos em [`pipeline/src/dados.py`](pipeline/src/dados.py).
- **Regra de corte *as-of*:** todos os atributos de um mês-alvo usam apenas informações já publicadas até o último dia do mês anterior (`data_corte`), impedindo vazamento de dados futuros tanto nas variáveis quanto no conjunto de treino de cada mês.
- **Seleção dos modelos (elegíveis):** entram na previsão apenas modelos que venderam recentemente e atingiram histórico mínimo (pelo menos 3 meses com dado e 300 unidades somadas nos 6 meses anteriores), critério calculado somente com o que estava disponível no corte.
- **Limitações:** o modelo prevê apenas o mês seguinte e somente para modelos elegíveis; o erro médio agregado no teste fica em torno de 21,6%–21,9% de WMAPE (maior em modelos de baixo volume); renda e desocupação estão ausentes antes de abr/2015; preço por modelo (FIPE) e incentivos fiscais não entram nas variáveis.

---

<a id="como-rodar"></a>
## Como rodar

### Docker Hub (mais rápido)

```bash
docker pull matheusnardi/emplacamentos-veiculos:latest
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:latest
```

Ou construindo a imagem localmente a partir da raiz do repositório:

```bash
docker build -t matheusnardi/emplacamentos-veiculos:dev app/
docker run --rm -p 8000:8000 --name emplacamentos-app matheusnardi/emplacamentos-veiculos:dev
```

Acesse `http://localhost:8000` (interface) ou `http://localhost:8000/docs` (Swagger). Mais detalhes da API e da troca do modelo em [`app/README.md`](app/README.md).

### Ambiente local

**Aplicação web (Python 3.11):**

```bash
python3.11 -m venv .venv-app
source .venv-app/bin/activate
pip install -r app/requirements.txt
uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

**Ambiente PyCaret (notebooks das etapas 2–3, Python 3.11):**

```bash
uv venv .venv-pycaret311 --python 3.11
uv pip install --python .venv-pycaret311/bin/python -r requirements-pycaret.txt
```

**Pipeline manual (Entrega 2):**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r pipeline/requirements.txt
cd pipeline
python -m src.experimento      # experimento principal
python -m src.comparacao       # comparação de 16 modelos
python -m src.ajuste           # ajuste com Optuna + ensemble
```

A GPU é opcional: [`pipeline/src/dispositivo.py`](pipeline/src/dispositivo.py) detecta CUDA automaticamente e cai para CPU sem erro (forçável com `A2_DEVICE=cpu` ou `A2_DEVICE=cuda`).

---

## Estrutura

```text
a2-mineracao-dados-emplacamentos/
├── app/                                 # Aplicação web FastAPI, frontend, modelo, dados recortados e Docker
├── prints/                              # Capturas de tela da aplicação e do deploy
├── notebook_pycaret/                    # Notebooks PyCaret e comparação com o pipeline manual (etapas 2–3)
├── pipeline/                            # Pipeline manual, notebooks 01–03, resultados, relatório e slides
├── scripts/                             # Coleta, conciliação, validação as-of e protótipo (Entrega 1)
├── dados_autoo/                         # Dataset construído pelo grupo (alvo, indicadores, painéis, auditorias)
├── dados_externos/                      # Séries econômicas e manifestos de coleta
├── Proposta_Dataset_Grupo2_Regressao.*  # Proposta de dataset da Entrega 1 (PDF e DOCX)
├── requirements-pycaret.txt             # Dependências fixadas do ambiente PyCaret (Python 3.11)
├── diagrama_pipeline.png                # Diagrama do pipeline de dados e modelagem
└── LEIA-ME.md                           # Documentação detalhada da Entrega 1
```

Documentos principais: [Proposta (PDF)](Proposta_Dataset_Grupo2_Regressao.pdf) · [Entrega 1 (`LEIA-ME.md`)](LEIA-ME.md) · [Pipeline (`pipeline/README.md`)](pipeline/README.md) · [Relatório Técnico (PDF)](pipeline/relatorio/Relatorio_Tecnico_Grupo2_Regressao.pdf) · [Apresentação (PDF)](pipeline/apresentacao/Apresentacao_Grupo2_Regressao.pdf) · [App e Docker (`app/README.md`)](app/README.md).

---

## Autores

**Grupo 2** — Matheus, Ítalo, Alêcson e Gustavo · Mineração de Dados (2026/2)
