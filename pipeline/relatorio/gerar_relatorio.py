"""Gera o relatório técnico (HTML -> PDF via Chrome headless) a partir de pipeline/resultados/.

Uso (na pasta a2/):  .venv/bin/python pipeline/relatorio/gerar_relatorio.py
"""

import base64
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from src.dados import RAIZ, RESULTADOS, GRUPOS  # noqa: E402
from src.graficos import AZUL, LARANJA, CINZA, TEXTO_2, salvar, FIGURAS  # noqa: E402
from src.metricas import resumo  # noqa: E402


def figura_janela():
    """Esquema da janela expansível: treino cresce, previsão sempre um mês à frente."""
    fig, ax = plt.subplots(figsize=(9, 2.3))
    linhas = [("out/2025", 0), ("nov/2025", 1), ("…", 2), ("set/2026", 3)]
    for rotulo, i in linhas:
        y = 3 - i
        if rotulo == "…":
            ax.text(5, y, "⋮", ha="center", va="center", fontsize=14, color=TEXTO_2)
            continue
        fim = 7 + i * 0.6
        ax.barh(y, fim - 0, left=0, height=0.5, color=AZUL, alpha=0.85)
        ax.barh(y, 0.45, left=fim + 0.05, height=0.5, color="white", edgecolor=CINZA, hatch="///")
        ax.barh(y, 0.5, left=fim + 0.55, height=0.5, color=LARANJA)
        ax.text(fim + 1.15, y, f"prevê {rotulo}", va="center", fontsize=9, color=TEXTO_2)
    ax.text(0.1, 3.55, "treino: mai/2008 até o último mês já publicado", fontsize=8.5, color=TEXTO_2)
    ax.set_xlim(0, 12); ax.set_ylim(-0.6, 4); ax.axis("off")
    ax.set_title("Janela expansível: um novo treino para cada mês previsto", fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, color=AZUL), plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=CINZA, hatch="///"),
               plt.Rectangle((0, 0), 1, 1, color=LARANJA)]
    ax.legend(handles, ["treino", "mês ainda não publicado no corte", "mês previsto"], ncols=3, loc="lower left",
              fontsize=8, bbox_to_anchor=(0, -0.15))
    salvar(fig, "janela_expansivel"); plt.close(fig)


def img(nome, largura="100%"):
    dados = base64.b64encode((FIGURAS / f"{nome}.png").read_bytes()).decode()
    return f'<img src="data:image/png;base64,{dados}" style="width:{largura}">'


def img_arquivo(caminho, largura="100%"):
    dados = base64.b64encode(Path(caminho).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{dados}" style="width:{largura}">'


def br(x, casas=1):
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tabela_html(df):
    return df.to_html(index=False, border=0, classes="t", escape=False)


def main():
    figura_janela()
    teste = pd.read_csv(RESULTADOS / "previsoes_teste.csv")
    teste["modelo"] = teste["familia"].where(teste["familia"] == "Último valor", teste["familia"] + " " + teste["cenario"])
    ordem = ["Último valor", "Ridge A", "Ridge B", "CatBoost A", "CatBoost B"]
    m = resumo(teste, "modelo").set_index("modelo").loc[ordem].reset_index()
    tab_teste = pd.DataFrame({
        "Modelo": m["modelo"], "MAE (un.)": m["MAE"].map(lambda x: br(x)), "RMSE (un.)": m["RMSE"].map(lambda x: br(x)),
        "WMAPE": m["WMAPE_%"].map(lambda x: br(x, 2) + "%"), "R²": m["R2"].map(lambda x: br(x, 3)),
    })
    val = pd.read_csv(RESULTADOS / "validacao.csv")
    val["Modelo"] = val["familia"].where(val["familia"] == "Último valor", val["familia"] + " " + val["cenario"])
    melhores = val.groupby("Modelo", sort=False).head(1).set_index("Modelo").loc[ordem].reset_index()
    tab_val = pd.DataFrame({
        "Modelo": melhores["Modelo"],
        "Hiperparâmetros escolhidos": melhores["params"].str.replace('"', "").str.replace("{", "").str.replace("}", "")
        .str.replace("profundidade", "profundidade").replace("", "—"),
        "WMAPE validação": melhores["WMAPE_%"].map(lambda x: br(x, 2) + "%"),
    })
    boot = pd.read_csv(RESULTADOS / "bootstrap_teste.csv")
    tab_boot = pd.DataFrame({
        "Comparação": boot["comparação"],
        "Redução do WMAPE": boot["redução do WMAPE (p.p.)"].map(lambda x: br(x, 2) + " p.p."),
        "IC 95%": [f"{br(a, 2)} a {br(b, 2)}" for a, b in zip(boot["IC 95% inferior"], boot["IC 95% superior"])],
        "Conclusão": boot["conclusão"],
    })
    comp = pd.read_csv(RESULTADOS / "comparacao_teste.csv")
    tab_comp = pd.DataFrame({
        "Modelo": comp["familia"], "WMAPE validação": comp["WMAPE_validacao_%"].map(lambda x: br(x, 2) + "%"),
        "WMAPE teste": comp["WMAPE_%"].map(lambda x: br(x, 2) + "%"), "MAE": comp["MAE"].map(lambda x: br(x)),
        "R²": comp["R2"].map(lambda x: br(x, 3)),
        "s/treino": comp["segundos_por_treino"].map(lambda x: "—" if pd.isna(x) else br(x, 1)),
    })
    aj = pd.read_csv(RESULTADOS / "ajuste_teste.csv").sort_values("WMAPE_validacao_%")
    tab_aj = pd.DataFrame({
        "Modelo": aj["familia"], "WMAPE validação": aj["WMAPE_validacao_%"].map(lambda x: br(x, 2) + "%"),
        "WMAPE teste": aj["WMAPE_%"].map(lambda x: br(x, 2) + "%"), "MAE": aj["MAE"].map(lambda x: br(x)),
        "R²": aj["R2"].map(lambda x: br(x, 3)),
    })
    dic = pd.read_csv(RAIZ / "dados_autoo/dicionario.csv").set_index("campo")
    tab_atr = pd.DataFrame([{"Grupo": g, "Atributo": f"<code>{a}</code>", "Descrição": dic.loc[a, "descricao"]}
                            for g, lista in GRUPOS.items() for a in lista])

    html = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>Relatório técnico — A2 Grupo 2</title>
<style>
@page {{ size: A4; margin: 18mm 17mm 18mm 17mm; }}
body {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #191919; }}
h1 {{ font-size: 17pt; margin: 0 0 2px; }} h2 {{ font-size: 13pt; margin: 18px 0 6px; border-bottom: 1px solid #ddd; padding-bottom: 3px; }}
h3 {{ font-size: 11pt; margin: 12px 0 4px; }} h2, h3 {{ break-after: avoid; }} tr {{ break-inside: avoid; }}
.sub {{ color: #555; margin-bottom: 14px; }}
table.t {{ border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 6px 0 10px; }}
table.t th {{ text-align: left; background: #f2f4f7; padding: 4px 6px; }} table.t td {{ padding: 3px 6px; border-top: 1px solid #e6e6e6; vertical-align: top; }}
code {{ font-size: 8.5pt; }} figure {{ margin: 8px 0 12px; break-inside: avoid; }} figcaption {{ font-size: 8.5pt; color: #555; }}
.destaque {{ background: #f5f8fd; border-left: 3px solid #257de0; padding: 6px 10px; margin: 8px 0; }}
.quebra {{ break-before: page; }} ul, ol {{ margin: 4px 0 8px; padding-left: 20px; }} li {{ margin: 2px 0; }}
</style></head><body>

<div class="sub">UNITINS · Sistemas de Informação · Mineração de Dados · Avaliação A2</div>
<h1>Previsão de vendas mensais de veículos leves novos no Brasil, por modelo</h1>
<div class="sub">Relatório técnico · Grupo 2: Matheus, Ítalo, Alêcson e Gustavo · Tarefa: Regressão · Dezembro de 2026</div>

<h2>1. Problema</h2>
<p>Prever quantas unidades de cada modelo de automóvel ou comercial leve serão emplacadas no Brasil no mês seguinte. O emplacamento, registro do veículo zero-quilômetro, mede a venda. O alvo é uma quantidade, por isso a tarefa é de <b>regressão supervisionada</b>. A previsão por modelo serve ao planejamento de estoque e produção e permite comparar veículos diferentes.</p>
<p>Também queremos saber se <b>indicadores socioeconômicos</b> (juros, renda e desocupação) melhoram uma previsão que já usa o histórico de vendas.</p>

<h2>2. Dataset</h2>
<p><b>Origem.</b> O dataset foi criado pelo grupo, conforme a proposta aprovada em 01/12/2026, integrando três fontes públicas:</p>
<table class="t"><tr><th>Fonte</th><th>O que fornece</th><th>Período</th></tr>
<tr><td>AUTOO</td><td>Emplacamentos mensais por modelo e total de veículos leves</td><td>jan/2008 a set/2026</td></tr>
<tr><td>Banco Central (SGS 25471)</td><td>Juros médios no financiamento de veículos para pessoas físicas</td><td>jun/2000 a out/2026</td></tr>
<tr><td>IBGE (PNAD Contínua)</td><td>Taxa de desocupação e rendimento médio real</td><td>mar/2012 a out/2026</td></tr></table>
<p>Os boletins da Fenabrave serviram para conferir o AUTOO: 1.417 de 1.485 pares modelo–mês tiveram correspondência (99,8% das unidades), com erro ponderado de 0,14%.</p>
<p><b>Tamanho.</b> O painel integrado tem 107.404 linhas (modelo × mês). A modelagem usa os <b>30.286 registros</b> de modelos elegíveis com alvo publicado: <b>427 modelos</b> de <b>53 marcas</b>, em <b>221 meses</b> (mai/2008 a set/2026). São <b>19 atributos</b> e o alvo <code>unidades</code>. Elegível é o modelo que vendeu recentemente e tem histórico mínimo: 3 meses com dados e 300 unidades nos 6 meses anteriores.</p>
<p><b>Regra temporal.</b> Cada atributo usa só o que estava publicado até o último dia do mês anterior ao alvo (data de corte). Nessa data as vendas do mês anterior ainda não saíram, então o dado mais recente do modelo é o de dois meses antes (t−2).</p>
{tabela_html(tab_atr)}

<h2>3. Pipeline</h2>
<figure>{img_arquivo(RAIZ / "diagrama_pipeline.png")}<figcaption>Figura 1. Etapas de construção do dataset e da modelagem.</figcaption></figure>
<table class="t"><tr><th>Etapa</th><th>Código</th></tr>
<tr><td>Coleta</td><td><code>scripts/autoo.py</code>, <code>autoo_mensal.py</code>, <code>economia_coleta.py</code>, <code>economia_pnad.py</code></td></tr>
<tr><td>Padronização, integração e validação do painel</td><td><code>scripts/painel_autoo.py</code>, <code>economia_indicadores.py</code>, <code>07_validar_dataset.py</code></td></tr>
<tr><td>Análise exploratória e pré-processamento</td><td><code>pipeline/notebooks/01_dados_e_eda.ipynb</code>, <code>pipeline/src/dados.py</code></td></tr>
<tr><td>Modelagem, avaliação e interpretação</td><td><code>pipeline/src/modelos.py</code>, <code>experimento.py</code>, <code>metricas.py</code>, <code>notebooks/02_modelagem_e_avaliacao.ipynb</code></td></tr></table>

<h2>4. Análise exploratória</h2>
<figure>{img("eda_mercado")}<figcaption>Figura 2. O mercado tem ciclos longos: alta até 2012, recessão em 2015–16, choque da pandemia em 2020 e recuperação desde 2023.</figcaption></figure>
<div style="display:flex; gap:10px"><figure style="flex:1">{img("eda_sazonalidade")}<figcaption>Figura 3. Sazonalidade: fevereiro fica cerca de 18% abaixo da média do ano e dezembro, 19% acima.</figcaption></figure>
<figure style="flex:1">{img("eda_distribuicao_alvo")}<figcaption>Figura 4. Alvo muito assimétrico: mediana de 454 unidades, média de 1.586 e máximo de 32.632.</figcaption></figure></div>
<div style="display:flex; gap:10px"><figure style="flex:1.2">{img("eda_correlacao")}<figcaption>Figura 5. Correlação de Spearman com o alvo: o histórico do modelo fica entre 0,86 e 0,95; mercado e indicadores, abaixo de 0,05.</figcaption></figure>
<figure style="flex:0.8">{img("eda_persistencia")}<figcaption>Figura 6. Persistência: o último volume publicado acompanha o alvo de perto.</figcaption></figure></div>
<p><b>Qualidade.</b> Não há chaves duplicadas, alvos negativos nem atributos publicados depois da data de corte. Em nenhum mês a soma dos modelos passa do total de mercado. Valores ausentes: renda e desocupação em 41,9% dos registros, porque a variação da renda em 12 meses só existe desde abr/2015 (no teste não há ausentes); vendas do mesmo mês do ano anterior em 9,2% (modelos recentes); total de mercado de 12 meses antes em 3,1% (primeiro ano da série). Nomes diferentes do mesmo veículo foram unificados em um modelo-base (por exemplo, <i>Haval H6</i> e <i>GWM Haval H6</i>).</p>

<h2>5. Pré-processamento</h2>
<ul>
<li><b>Seleção:</b> só modelos elegíveis com alvo publicado (107.404 → 30.286 linhas); colunas de controle e auditoria ficam de fora.</li>
<li><b>Alvo:</b> os modelos aprendem log(1 + unidades) e a previsão volta com exp(x) − 1. Isso reduz a assimetria e faz um erro de 10% pesar igual em modelos grandes e pequenos.</li>
<li><b>Ridge:</b> log(1 + x) nas contagens; ausentes preenchidos com a mediana do treino e uma coluna indicadora; padronização; one-hot de marca e modelo.</li>
<li><b>CatBoost:</b> marca e modelo como categóricos nativos; ausentes tratados pelo próprio algoritmo.</li>
<li>Todo ajuste de pré-processamento é feito <b>só com o treino</b> de cada mês, dentro de um <code>Pipeline</code> do scikit-learn.</li>
</ul>

<h2>6. Modelos, validação e métricas</h2>
<p><b>Modelos.</b> (1) <b>Último valor</b>, referência que repete o último volume publicado; (2) <b>Ridge</b>, regressão linear com penalidade L2, simples e interpretável, com a penalidade controlando atributos muito correlacionados; (3) <b>CatBoost</b>, <i>gradient boosting</i> de árvores, que capta relações não lineares e interações, como a sazonalidade própria de cada modelo. Cada regressor roda em dois cenários: <b>A</b>, sem indicadores socioeconômicos (16 atributos), e <b>B</b>, com eles (19 atributos).</p>
<figure>{img("janela_expansivel", "85%")}<figcaption>Figura 7. Avaliação em janela expansível: um treino por mês previsto, só com resultados já publicados na data de corte.</figcaption></figure>
<p><b>Divisão temporal.</b> Validação de set/2024 a ago/2025 para escolher os hiperparâmetros. Teste nos 12 meses finais, de out/2025 a set/2026, usado uma única vez. Set/2025 fica fora da validação porque seu resultado só sai depois da previsão de out/2025. Grade: Ridge α ∈ {{0,1; 1; 10; 100; 1000}}; CatBoost profundidade ∈ {{4, 6, 8}} × taxa ∈ {{0,03; 0,1}}, com 600 árvores.</p>
{tabela_html(tab_val)}
<p><b>Métricas.</b> <b>MAE</b> = média de |y − ŷ|, em unidades. <b>RMSE</b> = raiz da média de (y − ŷ)², que pesa mais os erros grandes. <b>WMAPE</b> = Σ|y − ŷ| / Σy, o erro em % das unidades vendidas; é a <b>métrica principal</b> porque, ao contrário do MAPE, não explode em modelos de baixo volume. <b>R²</b> = fração da variância explicada.</p>

<h2>7. Resultados no teste (out/2025 a set/2026, 1.706 previsões)</h2>
{tabela_html(tab_teste)}
<div style="display:flex; gap:10px"><figure style="flex:1">{img("teste_wmape")}<figcaption>Figura 8. WMAPE por modelo no teste.</figcaption></figure>
<figure style="flex:1.2">{img("teste_por_mes")}<figcaption>Figura 9. O ganho se concentra nos meses de virada sazonal (jan–mar/2026).</figcaption></figure></div>
<p><b>Teste de consistência.</b> Bootstrap por mês: os 12 meses do teste foram sorteados com reposição 5.000 vezes. Quando o intervalo de 95% não inclui o zero, a diferença é consistente.</p>
{tabela_html(tab_boot)}
<div style="display:flex; gap:10px"><figure style="flex:1">{img("teste_por_volume")}<figcaption>Figura 10. O erro cai conforme o volume do modelo aumenta (faixa pela média de vendas conhecida no corte, não pelo valor real do mês).</figcaption></figure>
<figure style="flex:1">{img("importancias")}<figcaption>Figura 11. Importância dos atributos do CatBoost B.</figcaption></figure></div>
<figure>{img("teste_exemplos")}<figcaption>Figura 12. Real × previsto nos quatro modelos mais vendidos do teste.</figcaption></figure>

<h2>8. Comparação ampla de regressores e ajuste fino</h2>
<p>Para verificar se outro algoritmo superaria o CatBoost, comparamos <b>16 abordagens</b> no cenário B, com o mesmo protocolo (janela expansível, hiperparâmetros escolhidos na validação, teste usado uma vez): duas referências (último valor e média de 3 meses); quatro lineares (regressão linear, Ridge, Lasso, ElasticNet); KNN; SVR com kernel RBF; árvore de decisão; dois de <i>bagging</i> (Random Forest, Extra Trees); quatro de <i>boosting</i> (HistGradientBoosting, XGBoost, LightGBM, CatBoost); e uma rede neural MLP com <i>embeddings</i> de marca e modelo. O XGBoost e a rede neural rodaram na GPU (CUDA). Para CatBoost e LightGBM a GPU foi mais lenta que a CPU de 32 núcleos com estes dados (cerca de 28 mil linhas por treino). Código: <code>src/modelos_extras.py</code>, <code>src/comparacao.py</code> e <code>notebooks/03_comparacao_modelos.ipynb</code>.</p>
{tabela_html(tab_comp)}
<div style="display:flex; gap:10px"><figure style="flex:1.1">{img("comparacao_wmape")}<figcaption>Figura 13. WMAPE no teste por abordagem, coloridas por grupo.</figcaption></figure>
<figure style="flex:0.9">{img("comparacao_validacao_teste")}<figcaption>Figura 14. Ranking da validação × teste (Spearman 0,89).</figcaption></figure></div>
<p>Os sete modelos baseados em árvores e o SVR ficaram entre 21,6% e 22,5% e <b>não se distinguem do CatBoost</b> no bootstrap (o intervalo de 95% inclui zero em todos). Lineares (24,0% a 24,8%), rede neural (24,9%) e KNN (25,4%) são piores, com o CatBoost à frente por 2 a 3,5 p.p. e intervalo que exclui o zero.</p>
<p><b>Ajuste fino com Optuna.</b> Os quatro melhores tipos (CatBoost, LightGBM, XGBoost e Random Forest) passaram por busca bayesiana (TPE, de 25 a 50 tentativas, cada uma com 12 treinos mensais), com o WMAPE da validação como objetivo; o XGBoost rodou na GPU em paralelo aos demais na CPU. Também avaliamos um <b>ensemble</b>, a média de CatBoost, LightGBM e XGBoost ajustados.</p>
<p><b>PyCaret.</b> O PyCaret não entrou neste pipeline: a validação padrão dele embaralha os dados, e a versão atual não instala com o Python 3.14. Num ambiente separado (Python 3.11, <code>notebook_pycaret/</code>), o PyCaret 3.3.2 foi avaliado com o mesmo teste mês a mês. O melhor modelo dele (Blend de Extra Trees, LightGBM e Random Forest) teve 20,80% na validação e 22,31% no teste, 0,74 p.p. atrás do ensemble (IC 95% de 0,24 a 1,31). Como o PyCaret escolheu modelos com folds por linha e usou outro pré-processamento (Yeo-Johnson no alvo, imputação pela média), a comparação é entre fluxos de trabalho, não entre algoritmos.</p>
{tabela_html(tab_aj)}
<figure>{img("ajuste_optuna", "80%")}<figcaption>Figura 15. Melhor WMAPE de validação a cada tentativa do Optuna.</figcaption></figure>
<p>O Optuna reduziu o erro de validação de todos, mas no teste o ganho foi de no máximo 0,5 p.p., e o CatBoost ajustado piorou 0,34 p.p. (sobreajuste à validação). Pelo protocolo (menor WMAPE de validação), o modelo final é o <b>ensemble</b>, com 19,89% na validação e <b>21,57% no teste</b> (MAE de 354, R² de 0,91). O ensemble reduz o WMAPE em 0,31 p.p. frente ao CatBoost original, com IC 95% de −0,03 a 0,68: empate técnico. Contra o último valor, a redução é de 5,4 p.p. (IC 95% de 1,1 a 11,7).</p>

<h2>9. Interpretação e conclusões</h2>
<ol>
<li><b>Entre os modelos da proposta, o CatBoost com indicadores (B) foi o melhor</b> (e o ensemble ajustado da seção 8, com 21,6%, empata com ele): WMAPE de 21,9% contra 27,0% do último valor (−5,1 p.p., IC 95% de 0,9 a 11,3). O MAE caiu de 442 para 359 unidades e o R² subiu de 0,85 para 0,91. O CatBoost B também superou o Ridge B por 2,1 p.p. (IC 95% de 0,9 a 3,5). O resultado da validação (20,3%) se manteve no teste.</li>
<li><b>O ganho vem da sazonalidade.</b> Em jan e fev/2026 a referência repete nov e dez, meses fortes, e erra 51% e 57%. O CatBoost, que recebe o mês do ano e as vendas de 12 meses antes, erra 24% e 21%. Em meses estáveis a diferença é pequena.</li>
<li><b>Os indicadores socioeconômicos ajudam pouco.</b> No CatBoost, o cenário B reduz o erro em 0,6 p.p. (IC 95% de 0,3 a 1,0): ganho pequeno, mas consistente. No Ridge, o erro sobe 0,5 p.p., resultado inconclusivo. Juros, renda e desocupação somam 7,6% da importância do CatBoost B (método <i>PredictionValuesChange</i>), contra 69% do histórico do próprio modelo; no SHAP do ensemble usado na aplicação, a fatia é de 3,9%. São modelos e métodos diferentes, mas os dois indicam peso pequeno. Como são iguais para todos os modelos de um mês, eles só podem ajustar o nível geral das vendas, e a relação com esse nível é não linear: por isso ajudam o CatBoost e não o Ridge.</li>
<li><b>O algoritmo importa menos que os dados.</b> Entre 16 abordagens e o ajuste com Optuna, todos os bons modelos de árvore ficaram entre 21,5% e 22,5%, estatisticamente empatados. O modelo final (ensemble ajustado, 21,6%) empata com o CatBoost simples. Ganhos maiores devem vir de novos atributos (preço, lançamentos, incentivos) e da correção do viés, não de trocar de algoritmo.</li>
<li><b>Modelos pequenos são os mais difíceis:</b> pela média de vendas conhecida no corte, WMAPE de 40% até 300 unidades por mês, contra 19% acima de 3 mil.</li>
<li><b>Há subestimação sistemática.</b> Somadas por mês, as previsões do CatBoost B erram 9,0% do total (13,6% no último valor), mas ficam 8% abaixo do real. Causas prováveis: o treino em log com erro quadrático aproxima a média geométrica, que fica abaixo da média, e o mercado cresceu 14% no período de teste. O viés já aparecia na validação (−4%), então um fator de correção estimado na validação é a melhoria mais direta.</li>
</ol>
<p><b>Limitações.</b> Modelos recém-lançados, como o VW Tera, têm pouco histórico. Preço (FIPE) e incentivos fiscais não entraram no dataset. Quando a data de publicação das vendas não é conhecida, ela foi aproximada para o dia 10 do mês seguinte: 22.253 dos 30.286 alvos, quase todos (21.833) anteriores a 2021; na validação e no teste são só 23 de 3.401. O resultado é, portanto, um teste sob essa cronologia reconstruída.</p>

<h2>10. Como reproduzir</h2>
<p>Na pasta <code>a2/</code>: <code>python -m venv .venv && .venv/bin/pip install -r pipeline/requirements.txt</code>; depois <code>cd pipeline && ../.venv/bin/python -m src.experimento</code> (cerca de 4 minutos em 32 núcleos), <code>../.venv/bin/python -m src.comparacao</code> (cerca de 40 minutos; o SVR é o mais lento) e <code>../.venv/bin/python -m src.ajuste</code> (cerca de 20 minutos; o XGBoost usa a GPU), e execute os notebooks <code>01</code>, <code>02</code> e <code>03</code>. A coleta online a partir das fontes primárias está em <code>scripts/</code> (ver <code>LEIA-ME.md</code>).</p>
</body></html>"""
    saida_html = AQUI / "relatorio.html"
    saida_html.write_text(html, encoding="utf-8")
    chrome = shutil.which("google-chrome-stable") or shutil.which("chromium") or shutil.which("google-chrome")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={AQUI / 'Relatorio_Tecnico_Grupo2_Regressao.pdf'}", saida_html.as_uri()],
                   check=True, capture_output=True)
    print("PDF gerado:", AQUI / "Relatorio_Tecnico_Grupo2_Regressao.pdf")


if __name__ == "__main__":
    main()
