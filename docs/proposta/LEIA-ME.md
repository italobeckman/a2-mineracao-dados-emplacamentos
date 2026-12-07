# Mineração de Dados – A2 – Entrega 1: Proposta de Dataset (Grupo 2)

> Documento da Entrega 1, movido para `docs/proposta/`. Os caminhos citados abaixo são relativos à raiz do repositório.

**Grupo 2:** Matheus, Ítalo, Alêcson e Gustavo · **Tarefa:** Regressão supervisionada

Previsão dos emplacamentos mensais de veículos leves novos no Brasil, por modelo-base, para o mês seguinte.

## Conteúdo do pacote

| Caminho | Descrição |
|---|---|
| `Proposta_Dataset_Grupo2_Regressao.pdf` / `.docx` | Proposta de dataset (origem, coleta, atributos e tarefa), com o mesmo conteúdo nos dois formatos. |
| `dados_autoo/alvo.csv` | Série mensal por `(mes, marca, modelo_base)` de jan/2008 a set/2026 (65.460 linhas; 52.245 observações numéricas; 13.215 células vazias). |
| `dados_autoo/indicadores.csv` | Indicadores socioeconômicos em formato longo (`juros` BCB SGS 25471 2000-06–2026-10; `desocupacao` e `renda` PNAD Contínua 2012-03–2026-10; 669 linhas). |
| `dados_autoo/dicionario.csv` | Dicionário completo de atributos, tipos e papéis (cenários A, B e controle). |
| `dados_autoo/painel.csv` e `dados_autoo/painel/` | Painéis temporais as-of em cronologia estrita e reconstrução contrafactual (histórico completo e desde 2020), `esquema.json`, `validacao.json` e exemplos de corte. |
| `dados_autoo/fonte/` | Conciliação de modelos (`conciliacao_autoo.csv`), cobertura anual, comparação por modelo contra Fenabrave (`comparacao_fenabrave.csv`), totais mensais e recuperação da janela Senatran. |
| `dados_autoo/economia/` | Auditoria de temporalidade e comparação com SIDRA (`relatorio_indicadores.txt`). |
| `dados_autoo/regressao/` | Resultados do experimento temporal, busca de hiperparâmetros (18 meses pré-teste), métricas na janela externa out/2025–set/2026 e bootstrap pareado em blocos. |
| `diagrama_pipeline.png`, `diagrama_pipeline.svg`, `fig_mercado.png` | Figuras da proposta (fluxo do pipeline e evolução do mercado). Os relatórios textuais ficam em `dados_autoo/fonte/relatorio_validacao_fonte.txt`, `dados_autoo/economia/relatorio_indicadores.txt` e `dados_autoo/regressao/relatorio_regressao.txt`. |
| `scripts/` (inclui `gerar_proposta.py`) | Pipeline reprodutível e gerador dos documentos finais. |

## Principais números

- **Alvo AUTOO (jan/2008–set/2026):** 225 meses, 778 séries conciliadas (766 com volume positivo); total anual publicado igual à soma mensal em todas as linhas.
- **Conferência com a Fenabrave (16 meses):** 1.417 de 1.485 pares com correspondência (99,8% das unidades), 89,5% idênticos, WMAPE de 0,136% (0,083% sem Sprinter e Daily). As fontes podem ter a mesma origem; não é validação independente.
- **Dataset de modelagem:** `dados_autoo/painel/painel_reconstrucao.csv` filtrado por `elegivel == 1` e `unidades` preenchido: **30.286 registros**, 427 modelos-base, 53 marcas, 221 meses-alvo (mai/2008–set/2026). Com renda e desocupação preenchidas: 17.591 registros (abr/2015–set/2026). As demais linhas do arquivo são inelegíveis ou sem alvo.
- **Teste (out/2025–set/2026):** 1.717 alvos elegíveis, 1.706 observados (95,2% a 98,3% do mercado).
- **Regressão, com métodos escolhidos na validação (mar/2024–ago/2025), antes do teste:** por modelo, `B__longo__catboost__hiperparametros_e_calibracao`, WMAPE **21,76%** (MAE 357,1), que combina 75% CatBoost + 25% `total_previsto_x_participacao`; melhor do cenário A, 21,72% (mesma combinação); CatBoost puro: 22,14% (A) e 22,40% (B); referências: `total_previsto_x_participacao` 22,71% (diferença de −0,95 p.p., IC 95% de −2,76 a +0,31, não conclusiva), `ultimo_publicado` 26,97% e `sazonal` 31,34%. Na soma dos elegíveis, `A__longo__ridge__hiperparametros_e_calibracao` (50% Ridge + 50% sazonal) teve 7,65% contra 8,34% do sazonal (não conclusivo).
- Os menores valores da tabela de teste (21,50% por modelo e 5,76% no total) **não** devem ser citados como desempenho: só são conhecidos depois de olhar o teste.
- **Relação com a Entrega 2 (`pipeline/`):** o WMAPE de **21,76%** acima refere-se ao protótipo da Entrega 1 (`scripts/08_prototipo.py`), que usava validação de 18 meses (mar/2024–ago/2025) e combinação pós-processada (75% CatBoost + 25% `total_previsto_x_participacao`). Os números finais da Entrega 2 estão em `pipeline/` (**21,88%** no CatBoost B e **21,57%** no ensemble Optuna, com validação de 12 meses set/2024–ago/2025).

## Limites conhecidos

- `dados_autoo/painel.csv` (cronologia estrita) tem 7.718 registros utilizáveis desde jun/2021 e os quatro atributos de mercado **totalmente vazios**, pois os totais não têm data de publicação comprovada. Serve para conferência.
- No painel de reconstrução, sem data comprovada, assume-se publicação no dia 10 do mês seguinte (totais de mercado e maior parte das vendas anteriores a 2021).
- Renda e desocupação estão ausentes antes de abr/2015; juros anteriores a 2013 vêm de série refeita retroativamente.
- Preço por modelo (FIPE) e incentivos fiscais estão fora do escopo.

## Como reproduzir

Requisitos: Python 3.11+, `pdftotext` (`poppler`), `google-chrome-stable` ou `chromium`, e `pip install -r scripts/requirements.txt`.

```bash
# 1. Conferir/reconstruir os painéis temporais e validar as invariantes as-of
python scripts/07_validar_dataset.py . --validar-apenas   # ou sem flag para regerar os painéis

# 2. Reproduzir o experimento de regressão (busca rápida ou completa)
PYTHONPATH=scripts python scripts/08_prototipo.py . --modo reconstrucao --busca rapida --meses-validacao 3

# 3. Regerar figuras, DOCX e PDF da proposta
python scripts/gerar_proposta.py --raiz . --destino docs/proposta
```

Para coleta online completa a partir das fontes primárias, consulte `scripts/autoo.py --coletar`, `scripts/autoo_mensal.py`, `scripts/autoo_validacao.py`, `scripts/economia_coleta.py` e `scripts/economia_indicadores.py`.
