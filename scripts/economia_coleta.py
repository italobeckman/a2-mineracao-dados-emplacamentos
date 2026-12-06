"""Baixa as fontes oficiais para um cache que a montagem pode ler offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urljoin
from zoneinfo import ZoneInfo


RAIZ = Path(__file__).resolve().parents[1]
CACHE = RAIZ / 'dados_externos' / 'economia'
FUSO = ZoneInfo('America/Sao_Paulo')
FTP = ('https://ftp.ibge.gov.br/Trabalho_e_Rendimento/'
       'Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Mensal/')
FASCICULOS = FTP + 'Fasciculos_Indicadores_IBGE/'
QUADROS = FTP + 'Quadro_Sintetico/'
BCB = 'https://www.bcb.gov.br'
ARQUIVO_BCB = BCB + '/api/servico/sitebcb/cronologicodados?'
PARAMETROS_BCB = {'tronco': 'estatisticas', 'guidLista': '46bc5294-a378-48ff-9f67-d38651a5c43a',
                  'ordem': 'DataReferencia desc, Title desc'}
SERIES = {
    'sgs_25471.json': 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.25471/dados?formato=json',
    'sgs_20749.json': 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.20749/dados?formato=json',
    'sidra_6390_5933.json': 'https://apisidra.ibge.gov.br/values/t/6390/n1/1/v/5933/p/all',
    'sidra_6381_4099.json': 'https://apisidra.ibge.gov.br/values/t/6381/n1/1/v/4099/p/all',
}
FONTES_FIXAS = {
    'bcb/nota_200006.asp': BCB + '/htms/infecon/depep/200007/nitj20000803.asp?frame=1',
    'bcb/nota_200007.asp': BCB + '/htms/infecon/depep/200008/nitj20000829.asp?frame=1',
    'bcb/nota_200008.asp': BCB + '/htms/infecon/depep/200009/nitj20000919.asp?frame=1',
    'bcb/nota_metodologica.pdf': BCB + '/content/estatisticas/notas_metodologicas/emprestimos-sfn/notaempr.pdf',
    'ibge_deflatores.pdf': 'https://biblioteca.ibge.gov.br/visualizacao/livros/liv101813.pdf',
    'ibge_errata_deflator_2015.pdf': FTP.replace('Mensal/', 'Nota_Tecnica/')
    + '2015_04_09_pnadc_calculo_dos_deflatores.pdf',
    'ibge_calendario_2015.pdf': FTP.replace('Mensal/', 'Nota_Tecnica/')
    + '2015_07_07_alt_calend_div_pnadc.pdf',
    'pnad/ibge_release_201512.pdf': ('https://agenciadenoticias.ibge.gov.br/media/com_mediaibge/'
                                    'arquivos/0a1282ddc8189ee1d843ab8726123df5.pdf'),
}


def baixar(item, atualizar=False):
    nome, url = item
    caminho = CACHE / nome
    if caminho.exists() and not atualizar:
        return caminho
    for tentativa in range(3):
        try:
            requisicao = Request(url, headers={'User-Agent': 'Mozilla/5.0 (economia-pnad-sgs)'})
            with urlopen(requisicao, timeout=40) as resposta:
                dados = resposta.read()
            if caminho.suffix == '.pdf' and not dados.startswith(b'%PDF'):
                raise ValueError(f'Resposta não é PDF: {url}')
            if caminho.suffix == '.json':
                json.loads(dados)
            break
        except (OSError, ValueError):
            if tentativa == 2:
                raise
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix(caminho.suffix + '.tmp')
    temporario.write_bytes(dados)
    temporario.replace(caminho)
    return caminho


def listar_pdf(caminho):
    html = caminho.read_text(encoding='latin-1')
    return re.findall(r'href="(pnadc_\d{6}[^"/]*\.pdf)"', html, re.IGNORECASE)


def listar_notas_bcb(ano, atualizar):
    url = ARQUIVO_BCB + urlencode(dict(PARAMETROS_BCB, ano=ano))
    caminho = baixar((f'indices/bcb_{ano}.json', url), atualizar)
    itens = json.loads(caminho.read_text(encoding='utf-8'))['conteudo']
    notas = {f'bcb/{item["arquivo"]["Name"]}': urljoin(BCB, item['Url']) for item in itens
             if item['titulo'].startswith('Texto - ') and item.get('arquivo')}
    notas.update({f'bcb/{item["arquivo"]["Name"]}': urljoin(BCB, item['Url']) for item in itens
                  if item['titulo'].startswith('Tabelas - ') and item.get('arquivo')
                  and item['arquivo']['Name'].endswith('.xlsx')})
    return {str(caminho.relative_to(CACHE)): url} | notas


def coletar(atualizar=False):
    agora = datetime.now(FUSO)
    indice = baixar(('ibge_indice.html', FASCICULOS), atualizar)
    edicoes = {f'pnad/{arquivo}': FASCICULOS + arquivo for arquivo in listar_pdf(indice)}
    anos = re.findall(r'href="(20\d\d)/"', indice.read_text(encoding='latin-1'))
    with ThreadPoolExecutor(max_workers=8) as pool:
        indices = [(f'indices/ibge_{ano}.html', FASCICULOS + ano + '/') for ano in anos]
        for ano, caminho in zip(anos, pool.map(lambda item: baixar(item, atualizar), indices)):
            edicoes.update({f'pnad/{arquivo}': f'{FASCICULOS}{ano}/{arquivo}'
                            for arquivo in listar_pdf(caminho)})
        anos_quadros = range(2015, agora.year + 1)
        quadros = [(f'indices/ibge_quadros_{ano}.html', f'{QUADROS}{ano}/') for ano in anos_quadros]
        for (_, url), quadro in zip(quadros, pool.map(lambda item: baixar(item, atualizar), quadros)):
            edicoes.update({f'pnad/{arquivo}': url + arquivo for arquivo in listar_pdf(quadro)})
        fontes = SERIES | FONTES_FIXAS | edicoes
        for notas in pool.map(lambda ano: listar_notas_bcb(ano, atualizar), range(2000, agora.year + 1)):
            fontes.update(notas)
        list(pool.map(lambda item: baixar(item, atualizar and item[0] in SERIES), fontes.items()))
    manifesto = CACHE / 'coleta.json'
    if atualizar or not manifesto.exists():
        manifesto.write_text(json.dumps({'data_coleta': agora.date().isoformat(), 'fontes': fontes},
                                        indent=2, ensure_ascii=False, sort_keys=True) + '\n',
                             encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atualizar', action='store_true', help='atualiza índices e séries da API')
    coletar(parser.parse_args().atualizar)
