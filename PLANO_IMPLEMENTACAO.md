# Plano de implementação da previsão de vendas de veículos leves

O Grupo 2 vai prever quantas unidades novas de cada modelo de automóvel ou comercial leve serão emplacadas no Brasil no mês seguinte. O título proposto é **Previsão de vendas mensais de veículos leves novos no Brasil por modelo com base no histórico de emplacamentos e em indicadores socioeconômicos**. O mês do primeiro emplacamento define o mês da venda para este estudo.

O AUTOO será a fonte principal do alvo, a Fenabrave servirá para conferir os valores publicados e a reconstrução da Senatran ficará disponível para comparação. O dataset próprio do grupo será o painel que integra as séries por modelo, os atributos dos veículos, o histórico de mercado e os indicadores disponíveis na data da previsão.

## Prioridade da entrega

O enunciado pede primeiro a **proposta de dataset**, com origem, coleta, atributos e tarefa de mineração, para entrega até **30/11/2026 às 18h**. Para essa entrega, a prioridade é preservar a versão atual e revisar o PDF e o DOCX com o novo objetivo, as fontes, um exemplo de linha e a avaliação planejada. Identificar no texto o que já foi conferido e o que ainda será implementado. A coleta econômica completa e o treino dos modelos pertencem à execução do projeto. [Enunciado da A2](MD_AULA16_PROPOSTA_DATASET.pdf)

## 1. Preservar a versão Senatran

Criar `historico/backup_senatran_pre_autoo/`. Registrar no manifesto o caminho original, o destino, o tamanho e o SHA-256 de cada arquivo. Manter a estrutura relativa para permitir a restauração. O projeto ocupa cerca de 11 GiB e não está sob controle de versão Git.

| Material atual | Ação prevista |
|---|---|
| `entrega_1_proposta/`, ZIP, PDF, DOCX, diagramas PNG/SVG, `gerar_proposta.py` e `scripts/` | Copiar para o backup antes da primeira edição. Conferir os hashes e a integridade do ZIP. Usar os scripts da raiz como fonte de edição e gerar a cópia da nova entrega ao empacotar. |
| `dados_externos/` e `validacao/`, incluindo os PDFs da Fenabrave | Preservar a versão atual. Reutilizar os PDFs e a comparação por modelo na validação do AUTOO. Usar saídas próprias para os novos relatórios. |
| `senatran_raw/` (9,2 GiB), `senatran_raw_substituidos/`, `processado/`, `verificacao/`, `download.log` e `agregacao.log` | Mantê-los nos caminhos atuais durante a migração. Após validar a nova entrega, mover o material exclusivo do fluxo antigo para o backup no mesmo sistema de arquivos, conservando os nomes. Isso evita duplicar a base bruta. |
| `MD_AULA16_PROPOSTA_DATASET.pdf` e versões anteriores em `historico/` | Manter o enunciado acessível na raiz e preservar o histórico anterior ao novo backup. |

**Recuperação.** Seguir o manifesto para restaurar os caminhos em um diretório de trabalho separado. Conferir os hashes, abrir a proposta anterior e testar a extração do ZIP. O arquivo histórico no mesmo disco atende à reversão da migração.

## 2. Coletar os emplacamentos do AUTOO

1. Coletar as tabelas anuais por modelo para janeiro de 2008 a setembro de 2026. A verificação das URLs encontrou tabelas anuais de 2008 a 2019, anteriores ao recorte original. As URLs anuais de 2002 a 2007 retornaram HTTP 404. O recorte ampliado pode chegar a 225 meses, dos quais 144 antecedem 2020. Conferir quanto desse período tem volume e cobertura suficientes para cada comparação. Preservar o HTML consultado, a URL, a data de coleta e o hash em `dados_externos/autoo/`. Permitir reprocessar as cópias locais. [Primeira tabela encontrada, 2008](https://www.autoo.com.br/emplacamentos/veiculos-mais-vendidos/2008/) · [Tabela de 2024](https://www.autoo.com.br/emplacamentos/veiculos-mais-vendidos/2024/)
2. Converter as colunas mensais em linhas com mês, marca, modelo publicado e unidades. Separar o total anual das colunas mensais. Conferir a cobertura mensal, duplicatas, números negativos e somas mensais nos dois períodos. Registrar revisões quando uma nova coleta mudar os valores.
3. Distinguir zero publicado, célula vazia, modelo fora de comercialização e falha de coleta. Registrar valores incertos como ausentes até esclarecer seu significado. Calcular as defasagens sobre meses consecutivos do calendário.

## 3. Conciliar os modelos e validar o alvo

Usar a tabela atual de modelos como ponto de partida. A conferência preliminar encontrou correspondência direta para **192 dos 216 modelos** e examinou **1.159 pares modelo–mês** com referência da Fenabrave em 15 meses. Nessa amostra, o erro absoluto ponderado pelo volume foi de aproximadamente **0,10%**. Reproduzir essa comparação a partir das cópias coletadas e registrar seu denominador. O resultado descreve os pares comparáveis.

- Revisar os 24 nomes restantes, os modelos encontrados apenas no AUTOO e os agrupamentos divergentes, começando pela Sprinter. Registrar nome de origem, marca, modelo-base, versões agrupadas, decisão e justificativa. Um modelo que não puder ser conciliado deve constar como pendência com o volume afetado.
- Comparar AUTOO e Fenabrave por modelo e mês, incluindo modelos de baixo volume. Informar cobertura em modelos e em unidades, coincidências exatas, maiores diferenças e totais mensais de automóveis e comerciais leves. As fontes podem compartilhar dados de origem. [Informes da Fenabrave](https://www.fenabrave.org.br/Portal/conteudo/emplacamentos)
- Reavaliar dezembro/2023 a abril/2024. Recuperar como alvo as observações sustentadas pela nova fonte. Manter o motivo de exclusão das demais. Os rateios de junho/julho de 2023 e da janela de 2024 pertencem à reconstrução da Senatran.

**Critério para avançar.** O painel tem chave única de marca, modelo-base e mês, cada valor do alvo remete à tabela de origem e o relatório identifica as lacunas e divergências relevantes. Recalcular a quantidade final de modelos, registros e meses elegíveis.

## 4. Integrar os indicadores socioeconômicos

| Variável inicial | Fonte e unidade | Informação representada |
|---|---|---|
| Juros para aquisição de veículos por pessoas físicas | Banco Central, SGS 25471, % ao mês | Custo das novas operações de financiamento |
| Rendimento médio real habitual de todos os trabalhos | IBGE, PNAD Contínua, reais | Poder de compra da população ocupada |
| Taxa de desocupação | IBGE, PNAD Contínua, % | Condições do mercado de trabalho |

Registrar código da série ou tabela, abrangência nacional, unidade, período de referência, data de publicação, valor e data de coleta. As duas séries da PNAD têm divulgação mensal referente a trimestres móveis. Documentar a base de preços do rendimento real e as revisões conhecidas. [Banco Central, série 25471](https://dadosabertos.bcb.gov.br/dataset/25471-taxa-media-mensal-de-juros-das-operacoes-de-credito-com-recursos-livres---pessoas-fisicas---a) · [IBGE, PNAD Contínua](https://ftp.ibge.gov.br/Trabalho_e_Rendimento/Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Mensal/Fasciculos_Indicadores_IBGE/pnadc_202610_Publicacao.pdf)

Fixar uma data de corte para cada previsão e selecionar o último valor de cada série já publicado nessa data. Aplicar a mesma regra aos emplacamentos usados como histórico. Um fechamento de agosto publicado em setembro só pode entrar numa previsão emitida depois da publicação. Registrar a defasagem efetiva e sinalizar meses para os quais só houver valores revisados. Conferir com exemplos que nenhum atributo usa informação posterior ao corte.

## 5. Gerar o dataset e testar o ganho dos indicadores

- Adaptar a montagem do painel em `scripts/08_prototipo.py` para receber o alvo do AUTOO. Gerar as defasagens, médias móveis, participação e atributos de calendário. Rever os filtros de atividade e de volume para que cada previsão use apenas o histórico então disponível. Atualizar `scripts/07_validar_dataset.py` para verificar chaves, calendário, elegibilidade e datas de publicação antes do treino.
- Comparar o **cenário A**, com histórico, mercado, calendário e produto, com o **cenário B**, que acrescenta juros, rendimento e desocupação. Usar os mesmos modelos de regressão, observações e meses de teste. O cenário C da proposta anterior, com preços e incentivos, fica como extensão posterior.
- Avaliar mês a mês de outubro/2025 a setembro/2026, treinando apenas com informação anterior a cada previsão. Comparar com o último valor conhecido, a referência sazonal e a previsão do total distribuída pela participação recente de cada modelo. Avaliar o total de mercado separadamente, usando o mesmo universo de veículos.
- Relatar MAE em unidades e WMAPE no conjunto de modelos e no total mensal. Detalhar resultados por mês e por faixa de volume. Concluir se os indicadores melhoraram a previsão mesmo se o ganho for nulo ou restrito ao total do mercado.
- Medir o efeito da extensão do histórico comparando o treino iniciado em 2020 ao treino com os anos disponíveis desde 2008, avaliados nas mesmas chaves e nos mesmos 12 meses. Avaliar o ajuste dos regressores com seleção cronológica anterior ao teste e confrontar as configurações ajustadas com suas referências. Registrar à parte as limitações de cobertura dos indicadores e das versões históricas das fontes.

## 6. Publicar a nova entrega e concluir a limpeza

Atualizar o gerador da proposta, o diagrama, as figuras e o LEIA-ME. Preparar a nova `entrega_1_proposta/` em uma pasta temporária e gerar o ZIP a partir dela. O pacote deve reunir a proposta, o dicionário de atributos, as instruções de reprodução e os dados e relatórios disponíveis para a etapa entregue. Manter consistentes as cópias finais em PDF e DOCX da raiz e do pacote.

Antes de arquivar os arquivos antigos, extrair o novo ZIP em uma pasta limpa e executar as instruções correspondentes à etapa entregue. Conferir que os comandos encontram seus dados, que PDF e DOCX abrem e que contagens, figuras e métricas coincidem com os relatórios. Só então concluir os movimentos da etapa 1, verificar o manifesto e retirar do fluxo ativo os scripts de reconstrução da frota. A limpeza proposta é por arquivamento, preservando o material necessário para reproduzir a comparação com a Senatran.
