"""Extrai a divulgação mensal da PNAD Contínua e conserva a base de cada edição."""

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
import zipfile


MESES = ('janeiro', 'fevereiro', 'março', 'abril', 'maio', 'junho', 'julho',
         'agosto', 'setembro', 'outubro', 'novembro', 'dezembro')
NS = {'x': 'http://www.w3.org/1999/xhtml'}
BRL = r'\d[. ]?\d{3}(?:,\d{2})?'
EXTRAS_2015 = {
    '201503': ('2015-05-07', 'https://agenciadenoticias.ibge.gov.br/agencia-sala-de-imprensa/'
               '2013-agencia-de-noticias/releases/15407-pnad-continua-mostra-desocupacao-de-7-9-no-1-tri-de-2015'),
    '201506': ('2015-08-25', 'https://agenciadenoticias.ibge.gov.br/media/com_mediaibge/'
               'arquivos/d0607d7df455c6e42086d8db70fd89e0.pdf'),
    '201509': ('2015-11-24', 'https://agenciadenoticias.ibge.gov.br/media/com_mediaibge/'
               'arquivos/84c859507d68d9ec3cc9e6238ad6c8b1.pdf'),
    '201512': ('2016-03-15', 'https://agenciadenoticias.ibge.gov.br/media/com_mediaibge/'
               'arquivos/0a1282ddc8189ee1d843ab8726123df5.pdf'),
}


def texto_pdf(caminho, *opcoes):
    return subprocess.check_output(['pdftotext', *opcoes, str(caminho), '-'], encoding='utf-8')


def decimal_br(valor):
    return Decimal(valor.replace('.', '').replace(' ', '').replace(',', '.'))


def mudar_mes(mes, delta):
    ano, numero = map(int, mes.split('-'))
    novo_ano, novo_mes = divmod(ano * 12 + numero - 1 + delta, 12)
    return f'{novo_ano:04d}-{novo_mes + 1:02d}'


def meses_entre(inicio, fim):
    mes = inicio
    while mes <= fim:
        yield mes
        mes = mudar_mes(mes, 1)


def primeiro_grafico(pagina, padrao, altura_maxima=None):
    palavras = pagina.findall('x:word', NS)
    numeros = [(float(w.attrib['xMin']), decimal_br(w.text)) for w in palavras
               if re.fullmatch(padrao, w.text or '')
               and (altura_maxima is None or float(w.attrib['yMin']) < altura_maxima)]
    return [valor for _, valor in sorted(numeros)]


def historico_inicial(caminho):
    paginas = ElementTree.fromstring(texto_pdf(caminho, '-bbox')).findall('.//x:page', NS)
    desocupacao = primeiro_grafico(paginas[3], r'\d{1,2},\d', altura_maxima=315)
    renda = primeiro_grafico(paginas[5], r'\d\.\d{3}')
    meses = list(meses_entre('2012-03', '2015-01'))
    if len(desocupacao) != len(renda) or len(renda) != len(meses):
        raise ValueError('O primeiro fascículo deve ter 35 rótulos em cada gráfico.')
    return dict(zip(meses, zip(desocupacao, renda)))


def data_fasciculo(texto, referencia):
    capa = re.search(r'Publicado em\s*(\d{2}/\d{2}/\d{4})', texto, re.I)
    if not capa:
        raise ValueError(f'Data de capa ausente para {referencia}.')
    data = datetime.strptime(capa[1], '%d/%m/%Y').date()
    interna = re.search(r'Data de divulgação:\s*(\d+) de ([a-zç]+) de (\d{4})', texto, re.I)
    if interna:
        dia, mes, ano = interna.groups()
        data_interna = date(int(ano), MESES.index(mes.lower()) + 1, int(dia))
        if data != data_interna:
            if referencia == '2022-11' and data_interna.isoformat() == '2023-01-19':
                return data_interna.isoformat()
            raise ValueError(f'Datas de divulgação divergentes para {referencia}: {data}, {data_interna}')
    return data.isoformat()


def valores_fasciculo(texto):
    corrido = ' '.join(texto.split())
    taxa = re.search(r'A taxa de desocupação foi estimada em (\d{1,2},\d+)\s*%', corrido, re.I)
    if not taxa:
        taxa = re.search(r'A taxa de desocupação.{0,130}?\d{1,2},\d+\s*%\s*para\s*'
                         r'(\d{1,2},\d+)\s*%', corrido, re.I)
    renda = re.search(r'O rendimento médio (?:mensal )?real habitualmente recebido em todos os '
                      rf'trabalhos.{{0,150}}?R\s*\$\s*({BRL})', corrido, re.I)
    return decimal_br(taxa[1]), decimal_br(renda[1])


def valores_quadro(texto, referencia):
    taxa = re.search(r'^\s*TAXA DE DESOCUPAÇÃO\s+\S+\s+\S+\s+(\d{1,2},\d+)', texto, re.I | re.M)
    rotulo = r'(?:PESSOAS OCUPADAS \(Todos os trabalhos\)|RENDIMENTO TOTAL|Total)'
    renda = re.search(rf'^\s*{rotulo} {{2,}}({BRL}) {{2,}}({BRL}) {{2,}}({BRL})([^\n]*)',
                      texto, re.I | re.M)
    if not taxa or not renda:
        raise ValueError(f'Indicadores ausentes no quadro de {referencia}.')
    anterior, _, atual = map(decimal_br, renda.groups()[:3])
    colunas = re.findall(r'(?<!\S)-?\d+,\d+(?!\S)', renda[4])
    variacao = (decimal_br(colunas[-1]) if len(colunas) >= 2
                else (atual / anterior * 100 - 100).quantize(Decimal('.1')))
    if abs(variacao - (atual / anterior * 100 - 100)) > Decimal('.2'):
        variacao = (atual / anterior * 100 - 100).quantize(Decimal('.1'))
    return decimal_br(taxa[1]), atual, variacao


def variacao_xlsx(caminho):
    """Lê rendimento habitual e variação em 12 meses na aba Quadro Sintético do .xlsx mensal."""
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
          'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    with zipfile.ZipFile(caminho) as z:
        wb = ElementTree.fromstring(z.read('xl/workbook.xml'))
        rels = ElementTree.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rmap = {r.attrib['Id']: r.attrib['Target'] for r in rels}
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            sst = ElementTree.fromstring(z.read('xl/sharedStrings.xml'))
            for si in sst.findall('.//s:si', ns):
                shared.append(''.join(t.text or '' for t in si.findall('.//s:t', ns)))
        target = next(
            (rmap[s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
             for s in wb.findall('.//s:sheet', ns) if s.attrib['name'] == 'Quadro Sintético'),
            None,
        )
        if not target:
            return None, None
        if not target.startswith('xl/'):
            target = 'xl/' + target
        root = ElementTree.fromstring(z.read(target))
        for row in root.findall('.//s:row', ns):
            vals = []
            for c in row.findall('s:c', ns):
                t = c.attrib.get('t')
                v = c.find('s:v', ns)
                if v is not None:
                    vals.append(shared[int(v.text)] if t == 's' else v.text)
            if vals and 'de todos os trabalhos' in ' '.join(vals).lower() and 'massa' not in ' '.join(vals).lower():
                renda = Decimal(str(round(float(vals[5]))))
                var12 = Decimal(str(round(float(vals[-1]), 1)))
                return renda, var12
    return None, None


def ler_pnad(cache, urls):
    quadros = {}
    fasciculos = {}
    for nome in sorted(urls):
        edicao = re.fullmatch(r'pnad/pnadc_(\d{4})(\d{2})([^/]*)\.pdf', nome)
        if not edicao:
            continue
        mes = f'{edicao[1]}-{edicao[2]}'
        destino = quadros if 'quadroSintetico' in nome else fasciculos
        if mes in destino:
            raise ValueError(f'Múltiplas versões para {mes}. Confira as datas e a primeira edição.')
        destino[mes] = (nome, texto_pdf(cache / nome, '-layout'))

    janeiro = fasciculos['2015-01'][0]
    historico = historico_inicial(cache / janeiro)
    registros = {}
    for mes, (taxa, renda) in historico.items():
        if mes == '2015-01':
            continue
        anterior = historico.get(mudar_mes(mes, -12))
        variacao = (renda / anterior[1] * 100 - 100).quantize(Decimal('.1')) if anterior else None
        registros[mes] = (taxa, renda, variacao, '2015-03-12', janeiro, janeiro, 'retroativo_inicial')

    for mes in sorted(fasciculos.keys() | quadros.keys()):
        quadro_nome, quadro_texto = quadros.get(mes, (None, None))
        if mes in fasciculos:
            nome, texto = fasciculos[mes]
            publicacao = data_fasciculo(texto, mes)
            taxa, renda = valores_fasciculo(texto)
        else:
            publicacao, _ = EXTRAS_2015[mes.replace('-', '')]
            nome = quadro_nome
            taxa, renda, _ = valores_quadro(quadro_texto, mes)
        variacao = None
        if quadro_texto:
            try:
                _, renda_quadro, variacao_quadro = valores_quadro(quadro_texto, mes)
            except ValueError:
                renda_quadro, variacao_quadro = None, None
            if renda_quadro == renda:
                variacao = variacao_quadro
        if variacao is None:
            xlsx = cache / f"pnad/pnadc_{mes.replace('-', '')}_mensal.xlsx"
            if xlsx.is_file():
                renda_quadro, variacao_quadro = variacao_xlsx(xlsx)
                if renda_quadro == renda:
                    variacao = variacao_quadro
        if mes == '2015-01':
            variacao = (renda / historico['2014-01'][1] * 100 - 100).quantize(Decimal('.1'))
            quadro_nome = nome
        registros[mes] = (taxa, renda, variacao, publicacao, nome, quadro_nome, 'primeira_divulgacao')
    return registros
