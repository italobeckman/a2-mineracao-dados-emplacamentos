"""Arquiva as páginas mensais do AUTOO e confere datas e categorias."""

import argparse
import gzip
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from autoo import BRUTOS, FIM, INICIO, RAIZ, Tabela, csv_gravar, csv_ler, limpar, normal, quantidade, sha


URL = 'https://www.autoo.com.br/emplacamentos/veiculos-mais-vendidos/{mes}/{ano}/'
METADATA = re.compile(r'<meta\s+property="article:published_time"\s+content="([^"]+)"')
CAMPOS = ('mes', 'url', 'url_final', 'coletado_em_utc', 'publicacao', 'http', 'bytes',
          'sha256', 'arquivo', 'resultado')


def meses_do_recorte():
    return [f'{ano}-{mes:02d}' for ano in range(int(INICIO[:4]), int(FIM[:4]) + 1)
            for mes in range(1, 13) if INICIO <= f'{ano}-{mes:02d}' <= FIM]


def ler_mensal(conteudo, mes):
    html = conteudo.decode('latin-1')
    tabela = Tabela()
    tabela.feed(html)
    publicacao = METADATA.search(html)
    if not tabela.linhas or not publicacao:
        raise ValueError('Tabela ou data de publicação ausente.')
    header = [limpar(c['texto']) for c in tabela.linhas[0]]
    nomes = 'janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro'.split()
    ano, num_mes = mes.split('-')
    esperado = f'{nomes[int(num_mes) - 1]}/{ano}'
    if header[:4] != ['Pos.', 'Veículo', 'Categoria', esperado]:
        raise ValueError(f'Colunas inesperadas: {header!r}')
    linhas = []
    for linha in tabela.linhas[1:]:
        veiculo, categoria, unidades = linha[1:4]
        linhas.append((veiculo['href'], limpar(veiculo['texto']), limpar(categoria['texto']),
                       quantidade(limpar(unidades['texto']))))
    data = datetime.fromisoformat(publicacao.group(1))
    if data.date().isoformat() < mes + '-01':
        raise ValueError(f'Data de publicação anterior ao mês informado: {mes} {data}')
    return publicacao.group(1), linhas


def coletar_mensais(brutos):
    pasta = brutos / 'mensal'
    pasta.mkdir(parents=True, exist_ok=True)
    manifesto = brutos / 'manifesto_mensal.csv'
    anteriores = csv_ler(manifesto) if manifesto.exists() else []
    obtidos = {l['mes'] for l in anteriores if l['resultado'] == 'tabela'}

    def buscar(p):
        ano, mes = p.split('-')
        url = URL.format(ano=ano, mes=mes)
        tmp = pasta / f'.{p}.html'
        processo = subprocess.run(
            ['curl', '-sSL', '--retry', '2', '--max-time', '35', '-A', 'Mozilla/5.0',
             '-w', '%{http_code}\t%{url_effective}', url, '-o', str(tmp)],
            capture_output=True, text=True, check=False,
        )
        http, _, final = processo.stdout.partition('\t')
        coleta = datetime.now(timezone.utc).isoformat(timespec='seconds')
        conteudo = tmp.read_bytes() if tmp.exists() else b''
        resumo = sha(conteudo) if processo.returncode == 0 else ''
        publicacao, arquivo, resultado = '', '', 'falha_transporte'
        if not processo.returncode:
            resultado = 'http_sem_tabela'
            if conteudo:
                arquivo = f'mensal/{p}_{resumo}.html.gz'
                (brutos / arquivo).write_bytes(gzip.compress(conteudo, mtime=0))
            if http == '200' and conteudo:
                try:
                    publicacao, _ = ler_mensal(conteudo, p)
                    resultado = 'tabela'
                except ValueError as erro:
                    resultado = str(erro)
        tmp.unlink(missing_ok=True)
        return dict(zip(CAMPOS, (p, url, final, coleta, publicacao, http, len(conteudo), resumo, arquivo, resultado)))

    faltam = sorted(set(meses_do_recorte()).difference(obtidos))
    with ThreadPoolExecutor(max_workers=14) as executor:
        novas = list(executor.map(buscar, faltam))
    csv_gravar(manifesto, CAMPOS, anteriores + novas)


def carregar_mensais(brutos):
    manifesto = brutos / 'manifesto_mensal.csv'
    if not manifesto.exists():
        return {}
    mensal = {}
    for coleta in csv_ler(manifesto):
        if coleta['resultado'] != 'tabela':
            continue
        conteudo = gzip.decompress((brutos / coleta['arquivo']).read_bytes())
        if sha(conteudo) != coleta['sha256']:
            raise ValueError(f"Hash incompatível: {coleta['arquivo']}")
        data, linhas = ler_mensal(conteudo, coleta['mes'])
        indexado = defaultdict(list)
        for href, nome, categoria, unidades in linhas:
            indexado[(href, normal(nome))].append((categoria, unidades))
        mensal[coleta['mes']] = (coleta, data, indexado)
    return mensal


def conferir_mensal(registro, mensal):
    obtido = mensal.get(registro['mes'])
    if not obtido:
        return {}
    coleta, data, indexado = obtido
    chave = registro['link_modelo'], normal(registro['marca_autoo'] + registro['modelo_autoo'])
    candidatos = indexado.get(chave, [])
    auditoria = dict(fonte_mensal_url=coleta['url'], fonte_mensal_sha256=coleta['sha256'],
                     artigo_publicado_em=data, validacao_mensal='sem_par')
    if len(candidatos) == 1:
        categoria, valor = candidatos[0]
        coincide = registro['unidades_publicadas'] is not None and valor == registro['unidades_publicadas']
        auditoria.update(categoria_autoo=categoria, unidades_pagina_mensal=valor,
                         validacao_mensal='coincide' if coincide else 'difere')
    elif candidatos:
        auditoria['validacao_mensal'] = 'pares_ambiguos'
    return auditoria


def categoria_ampla(categoria):
    c = normal(categoria)
    tipos = ('hatch', 'sedã', 'SUV', 'picape', 'monovolume', 'esportivo', 'perua')
    for tipo in tipos:
        if c.startswith(normal(tipo)):
            return tipo
    if c.startswith(('utilitario', 'van', 'furgao', 'furgoneta', 'comercialleve')):
        return 'comercial leve'
    if c.startswith(('cupe', 'conversivel', 'roadster')):
        return 'esportivo'
    return categoria


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raiz', type=Path, default=RAIZ)
    args = ap.parse_args()
    coletar_mensais(args.raiz / BRUTOS)


if __name__ == '__main__':
    main()
