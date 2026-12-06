"""Gera a proposta em DOCX e PDF com as mesmas tabelas, figuras e fontes."""
import argparse
import csv
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from scripts.figuras_proposta import gerar_figuras

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--raiz", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument("--destino", required=True, type=Path)
args = parser.parse_args()
ROOT = args.raiz.resolve()
destino = args.destino.resolve()
destino.mkdir(exist_ok=True, parents=True)
gerar_figuras(ROOT, destino)
base = "Proposta_Dataset_Grupo2_Regressao"
OUT_DOCX = destino / (base + ".docx")
temporario = tempfile.TemporaryDirectory()
OUT_HTML = Path(temporario.name) / "proposta.html"
HEADER = ["UNITINS · Curso de Sistemas de Informação", "Mineração de Dados · Avaliação A2 · Proposta de dataset",
          "Grupo 2 · Matheus, Ítalo, Alêcson e Gustavo · Tarefa: Regressão"]
TITLE = "Previsão de vendas mensais de veículos leves novos no Brasil, por modelo"
B = []
def h(t): B.append(("h", t))
def p(t): B.append(("p", t))
def table(head, rows, widths=None): B.append(("table", head, rows, widths))
def img(path, cap, w=16): B.append(("img", destino / path, cap, w))
def pt(n): return f"{n:,}".replace(",", ".")
def ptf(x, casas=2): return f"{x:,.{casas}f}".translate(str.maketrans(",.", ".,"))
MES = "jan fev mar abr mai jun jul ago set out nov dez".split()
def mes_pt(m): return f"{MES[int(m[5:]) - 1]}/{m[:4]}"

# ---------- números lidos do painel ----------
usaveis, exemplo = set(), None
with (ROOT / "dados_autoo/painel/painel_reconstrucao.csv").open(encoding="utf-8-sig", newline="") as arq:
    for r in csv.DictReader(arq):
        if r["elegivel"] == "1" and r["unidades"] != "":
            usaveis.add((r["mes"], r["marca"], r["modelo_base"]))
            if r["mes"] == "2024-09" and (r["marca"], r["modelo_base"]) == ("Fiat", "Strada"): exemplo = r
esquema = json.loads((ROOT / "dados_autoo/painel/esquema.json").read_text(encoding="utf-8"))
validacao = json.loads((ROOT / "dados_autoo/painel/validacao.json").read_text(encoding="utf-8"))
assert len(usaveis) == validacao["versoes"]["painel/painel_reconstrucao.csv"]["amostra"]["elegivel_com_rotulo"]
assert len(esquema["A"]) == 16 and len(esquema["B"]) == 19
meses_us = sorted({u[0] for u in usaveis})
n_modelos, n_marcas = len({u[1:] for u in usaveis}), len({u[1] for u in usaveis})
def n(c, casas=0): return ptf(float(exemplo[c]), casas)

h("1. Proposta e justificativa")
p("O grupo criará um dataset próprio para **prever quantas unidades de cada modelo** de veículo leve (automóveis e comerciais leves) serão emplacadas no Brasil no mês seguinte. O emplacamento, registro do veículo zero-quilômetro, é usado como medida da venda.")
p("O tema foi escolhido porque o alvo é um número, o que é adequado à regressão; porque os dados são reais, públicos e atualizados todo mês; e porque a previsão tem uso prático no planejamento de estoque e produção. A previsão por modelo, e não só do total do mercado, gera mais registros para o treinamento e permite comparar veículos diferentes.")

h("2. De onde virão os dados")
table(["Fonte", "O que fornece", "Período"], [
    ["AUTOO", "Emplacamentos mensais por modelo e total de veículos leves", "jan/2008 a set/2026"],
    ["Banco Central (SGS 25471)", "Taxa média de juros na compra de veículos por pessoas físicas", "jun/2000 a out/2026"],
    ["IBGE (PNAD Contínua)", "Taxa de desocupação e rendimento médio real", "mar/2012 a out/2026"],
], [4.4, 8.6, 3.6])
p("Os boletins mensais da Fenabrave serão usados apenas para conferir os valores do AUTOO.")

h("3. Como os dados serão coletados e integrados")
B.append(("ul", [
    "**Coleta:** scripts em Python baixam as tabelas e séries públicas e guardam os arquivos originais.",
    "**Padronização:** as tabelas passam a ter uma linha por modelo e mês, e nomes diferentes do mesmo veículo são unificados (por exemplo, Haval H6 e GWM Haval H6).",
    "**Integração:** vendas, mercado e indicadores são unidos por mês. Cada previsão usa só o que já estava publicado até o último dia do mês anterior, para não incluir informação do futuro. Como as vendas desse mês ainda não saíram, a mais recente é a de dois meses antes do alvo.",
    "**Seleção:** entram os modelos com vendas recentes e histórico mínimo (três meses com dados e 300 unidades em seis meses).",
]))
img("diagrama_pipeline.png", "Figura 1. Etapas de construção do dataset.", 15)
p(f"Uma coleta inicial já confirmou a viabilidade: são **{pt(len(usaveis))} registros**, {n_modelos} modelos de {n_marcas} marcas, de {mes_pt(meses_us[0])} a {mes_pt(meses_us[-1])}. Renda e desocupação só estão disponíveis para os registros a partir de abr/2015.")

h("4. Quais atributos serão incluídos")
p("Cada registro é **um modelo em um mês**. São 19 atributos e o alvo:")
table(["Grupo", "Atributos", "Exemplo: Fiat Strada, set/2024"], [
    ["Identificação (2)", "Marca e modelo", "Fiat, Strada"],
    ["Calendário (1)", "Mês do ano", "9"],
    ["Histórico do modelo (9)", "Vendas há 2, 3 e 12 meses; último valor conhecido e sua defasagem; médias de 3 e 6 meses; soma e número de meses com dados na janela de 6 meses", f"{n('unidades_t2')} há 2 meses; {n('unidades_t3')} há 3; {n('unidades_sazonal_t12')} há 12; média de 3 meses {n('unidades_media_3m', 1)}"],
    ["Mercado (4)", "Total de vendas do mercado (último conhecido, há 12 meses e média de 3 meses) e participação do modelo", f"Total {n('mercado_total_ultimo_disponivel')}; participação {ptf(100 * float(exemplo['participacao_recente']))}%"],
    ["Socioeconômicos (3)", "Juros, variação da renda em 12 meses e desocupação", f"{n('juros', 2)}% ao mês; +{n('renda', 1)}%; {n('desocupacao', 1)}%"],
    ["**Alvo**", "**Unidades emplacadas no mês**, somando todas as versões do modelo e todos os compradores", f"**{n('unidades')}**"],
], [3.6, 7.4, 5.6])

h("5. Tarefa de mineração de dados")
p("**Regressão supervisionada**, pois o alvo é uma quantidade numérica. O grupo pretende usar Ridge e CatBoost e compará-los com uma referência simples, que repete o último valor conhecido. A avaliação será em ordem cronológica, com treino no passado e teste nos 12 meses finais, e usará erro médio absoluto (MAE) e erro percentual ponderado (WMAPE). Também será verificado se os indicadores socioeconômicos melhoram a previsão.")

h("Fontes")
B.append(("ul", [
    "AUTOO: www.autoo.com.br/emplacamentos/",
    "Banco Central, SGS: dadosabertos.bcb.gov.br",
    "IBGE, PNAD Contínua: www.ibge.gov.br e sidra.ibge.gov.br",
    "Fenabrave: www.fenabrave.org.br/Portal/conteudo/emplacamentos",
]))

def add_runs(par, text, size=10.5):
    for i, part in enumerate(re.split(r"\*\*", text)):
        if not part: continue
        for j, sub in enumerate(re.split(r"`", part)):
            if not sub: continue
            r = par.add_run(sub)
            r.bold = (i % 2 == 1)
            r.font.size = Pt(size)
            if j % 2 == 1:
                r.font.name = "DejaVu Sans Mono"
                r.font.size = Pt(size - 1)

doc = Document()
for s in doc.sections:
    s.page_width = Cm(21); s.page_height = Cm(29.7)
    s.top_margin = s.bottom_margin = Cm(2.0); s.left_margin = s.right_margin = Cm(2.2)
st = doc.styles["Normal"]; st.font.name = "Arial"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.15
for name in ("Heading 1", "Heading 2"):
    hs = doc.styles[name]; hs.font.name = "Arial"; hs.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
    hs.element.rPr.rFonts.set(qn("w:ascii"), "Arial"); hs.element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
doc.styles["Heading 1"].font.size = Pt(12.5); doc.styles["Heading 2"].font.size = Pt(11)

for i, line in enumerate(HEADER):
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_after = Pt(0)
    r = par.add_run(line); r.bold = i < 2; r.font.size = Pt(10.5)
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
par.paragraph_format.space_before = Pt(12); par.paragraph_format.space_after = Pt(10)
r = par.add_run(TITLE); r.bold = True; r.font.size = Pt(13.5)

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)

for blk in B:
    k = blk[0]
    if k == "h": doc.add_heading(blk[1], level=1)
    elif k == "h2": doc.add_heading(blk[1], level=2)
    elif k == "p":
        par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; par.paragraph_format.keep_with_next = blk[1].endswith(":"); add_runs(par, blk[1])
    elif k == "ul":
        for it in blk[1]:
            par = doc.add_paragraph(style="List Bullet"); add_runs(par, it)
    elif k == "table":
        head, rows, widths = blk[1], blk[2], blk[3]
        t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        if widths: t.autofit = False
        for j, c in enumerate(head):
            cell = t.rows[0].cells[j]; cell.text = ""; add_runs(cell.paragraphs[0], f"**{c}**", 9.5); shade(cell, "E8ECF3")
        for row in rows:
            cells = t.add_row().cells
            for j, c in enumerate(row): cells[j].text = ""; add_runs(cells[j].paragraphs[0], c, 9.5)
        if widths:
            for row in t.rows:
                for j, w in enumerate(widths): row.cells[j].width = Cm(w)
        for row in t.rows:
            trPr = row._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                for q in cell.paragraphs: q.paragraph_format.space_after = Pt(1); q.paragraph_format.line_spacing = 1.0
        par = doc.add_paragraph(); par.paragraph_format.space_after = Pt(2); par.paragraph_format.line_spacing = 0.7
    elif k == "img":
        par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True; par.paragraph_format.space_after = Pt(1)
        par.add_run().add_picture(str(blk[1]), width=Cm(blk[3]))
        cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(blk[2]); r.italic = True; r.font.size = Pt(9)
doc.save(OUT_DOCX)

# ---------- HTML (para PDF) ----------
def inline(t):
    t = html.escape(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)
parts = []
for blk in B:
    k = blk[0]
    if k == "h": parts.append(f"<h2>{inline(blk[1])}</h2>")
    elif k == "h2": parts.append(f"<h3>{inline(blk[1])}</h3>")
    elif k == "p": parts.append(f"<p{' style=break-after:avoid' if blk[1].endswith(':') else ''}>{inline(blk[1])}</p>")
    elif k == "ul": parts.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in blk[1]) + "</ul>")
    elif k == "table":
        head, rows, widths = blk[1], blk[2], blk[3]
        col = "<colgroup>" + "".join(f'<col style="width:{100 * x / sum(widths):.1f}%">' for x in widths) + "</colgroup>" if widths else ""
        parts.append(f'<table style="break-inside:avoid">' + col + "<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")
    elif k == "img":
        parts.append(f'<figure><img src="{blk[1].as_uri()}" style="width:{blk[3] / 16 * 100:.0f}%"><figcaption>{inline(blk[2])}</figcaption></figure>')
hdr = "".join(f'<div class="hd{" b" if i < 2 else ""}">{html.escape(l)}</div>' for i, l in enumerate(HEADER))
OUT_HTML.write_text(f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>
<style>
@page {{ size: A4; margin: 1.6cm 2cm; }}
body {{ font-family: Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.38; color: #1a1a1a; }}
.hd {{ text-align: center; font-size: 9.8pt; }} .hd.b {{ font-weight: bold; }}
h1 {{ text-align: center; font-size: 13pt; margin: 10pt 0 8pt; }}
h2 {{ font-size: 11.2pt; color: #1F2A44; margin: 9pt 0 4pt; border-bottom: 1px solid #ccd3df; padding-bottom: 1.5pt; }}
h2, h3 {{ break-after: avoid; page-break-after: avoid; }}
h3 {{ font-size: 10pt; color: #1F2A44; margin: 8pt 0 3pt; }}
p {{ text-align: justify; margin: 0 0 4.5pt; }} ul {{ margin: 0 0 5pt; padding-left: 16pt; text-align: left; }} li {{ margin-bottom: 1.5pt; }}
code {{ font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; background: #f3f5f8; padding: 0.5pt 2pt; border-radius: 2pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 4pt 0 6pt; font-size: 9.2pt; line-height: 1.3; }}
tr {{ break-inside: avoid; page-break-inside: avoid; }} thead {{ display: table-header-group; }}
th, td {{ border: 1px solid #b8c0cc; padding: 2.5pt 4.5pt; text-align: left; vertical-align: top; }}
th {{ background: #E8ECF3; }}
figure {{ margin: 7pt 0; text-align: center; page-break-inside: avoid; }} figure img {{ width: 100%; }}
figcaption {{ font-size: 8.5pt; font-style: italic; margin-top: 2.5pt; }}
</style></head><body>{hdr}<h1>{html.escape(TITLE)}</h1>{''.join(parts)}</body></html>""", encoding="utf-8")
navegador = next((shutil.which(cmd) for cmd in ("chromium", "google-chrome-stable", "google-chrome")
                  if shutil.which(cmd)), None)
if not navegador:
    raise SystemExit("Instale Chromium ou Google Chrome para renderizar o PDF.")
pdf = destino / (base + ".pdf")
subprocess.run([navegador, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                "--allow-file-access-from-files", f"--user-data-dir={temporario.name}/chrome",
                f"--print-to-pdf={pdf}", OUT_HTML.as_uri()], check=True, capture_output=True)
if not pdf.is_file():
    raise RuntimeError("O navegador terminou sem criar o PDF.")
temporario.cleanup()
print(OUT_DOCX, pdf, sep="\n")
