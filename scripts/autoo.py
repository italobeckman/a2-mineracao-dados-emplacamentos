"""Coleta e transforma as tabelas anuais AUTOO de veículos leves."""

import argparse
import csv
import hashlib
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path


RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = Path('dados_externos/autoo')
LEGADO = Path('historico/backup_senatran_pre_autoo')
SAIDA = Path('dados_autoo')
URL = 'https://www.autoo.com.br/emplacamentos/veiculos-mais-vendidos/{ano}/'
MESES = 'Jan Fev Mar Abr Mai Jun Jul Ago Set Out Nov Dez'.split()
INICIO, FIM = '2008-01', '2026-09'


def sha(conteudo):
    return hashlib.sha256(conteudo).hexdigest()


def csv_ler(caminho, delimitador=','):
    with caminho.open(encoding='utf-8-sig', newline='') as arquivo:
        return list(csv.DictReader(arquivo, delimiter=delimitador))


def csv_gravar(caminho, campos, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix('.tmp')
    with temporario.open('w', encoding='utf-8', newline='') as arquivo:
        escritor = csv.DictWriter(arquivo, campos, lineterminator='\n')
        escritor.writeheader()
        escritor.writerows(linhas)
    temporario.replace(caminho)


def normal(nome):
    sem_acentos = unicodedata.normalize('NFKD', nome).encode('ascii', 'ignore').decode()
    return re.sub(r'[^a-z0-9]', '', sem_acentos.lower())


def chave(marca, modelo):
    return normal(marca), normal(modelo)


def limpar(s):
    return ' '.join(s.split())


class Tabela(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ativa = False
        self.linhas = []
        self.linha = None
        self.celula = None

    def handle_starttag(self, tag, atributos):
        attrs = dict(atributos)
        if tag == 'table':
            self.ativa = attrs.get('id') == 'example'
        if not self.ativa:
            return
        if tag == 'tr':
            self.linha = []
        if tag in ('td', 'th'):
            self.celula = {'texto': '', 'attrs': attrs, 'alt': '', 'href': '', 'spans': []}
        if self.celula is None:
            return
        if tag == 'img':
            self.celula['alt'] = attrs.get('alt', '')
        if tag == 'a':
            self.celula['href'] = attrs.get('href', '')
        if tag == 'span':
            self.celula['spans'].append('')
            self.celula['em_span'] = True

    def handle_data(self, data):
        if self.celula is not None:
            self.celula['texto'] += data
            if self.celula.get('em_span'):
                self.celula['spans'][-1] += data

    def handle_endtag(self, tag):
        if tag == 'table':
            self.ativa = False
        if not self.ativa:
            return
        if tag == 'span' and self.celula is not None:
            self.celula['em_span'] = False
        if tag in ('th', 'td') and self.celula is not None:
            self.linha.append(self.celula)
            self.celula = None
        if tag == 'tr' and self.linha:
            self.linhas.append(self.linha)
            self.linha = None


def quantidade(texto):
    if texto == '':
        return None
    if not re.fullmatch(r'-?(?:\d{1,3}(?:\.\d{3})+|\d+)', texto):
        raise ValueError(f'Quantidade inválida: {texto!r}')
    return int(texto.replace('.', ''))


@dataclass
class Modelo:
    linha: int
    marca: str
    modelo: str
    href: str
    valores: list
    ordens: list
    total: int | None


def ler_tabela(conteudo):
    tabela = Tabela()
    tabela.feed(conteudo.decode('latin-1'))
    if not tabela.linhas:
        raise ValueError('Tabela #example ausente')
    cabecalho = [limpar(c['texto']) for c in tabela.linhas[0]]
    if cabecalho != ['Pos.', 'Veículo', *MESES, 'Total']:
        raise ValueError(f'Colunas inesperadas: {cabecalho!r}')
    modelos = []
    for indice, linha in enumerate(tabela.linhas[1:], start=1):
        if len(linha) != len(cabecalho):
            raise ValueError(f'Linha {indice} com {len(linha)} colunas')
        veiculo = linha[1]
        nomes = [limpar(s) for s in veiculo['spans'] if limpar(s)]
        if len(nomes) != 2 or not veiculo['href']:
            raise ValueError(f'Linha {indice} sem identificação: {veiculo!r}')
        valores = [quantidade(limpar(c['texto'])) for c in linha[2:]]
        ordens = [quantidade(c['attrs'].get('data-order', '')) for c in linha[2:]]
        if any(v is not None and o is not None and v != o for v, o in zip(valores, ordens)):
            raise ValueError(f'Linha {indice} diverge de data-order')
        modelos.append(Modelo(indice, *nomes, veiculo['href'], valores[:-1], ordens[:-1], valores[-1]))
    return modelos


CAMPOS_MANIFESTO = ('ano', 'url', 'url_final', 'coletado_em_utc', 'http', 'bytes',
                    'sha256', 'arquivo', 'resultado')


def coletar(brutos, primeiro, ultimo):
    manifesto = brutos / 'manifesto.csv'
    anteriores = csv_ler(manifesto) if manifesto.exists() else []
    pasta = brutos / 'html'
    pasta.mkdir(parents=True, exist_ok=True)

    def buscar(ano):
        url = URL.format(ano=ano)
        temporario = pasta / f'.{ano}.download'
        processo = subprocess.run(
            ['curl', '-sSL', '--retry', '2', '--max-time', '35', '-A', 'Mozilla/5.0',
             '-w', '%{http_code}\t%{url_effective}', url, '-o', str(temporario)],
            capture_output=True, text=True, check=False,
        )
        agora = datetime.now(timezone.utc).isoformat(timespec='seconds')
        http, _, final = processo.stdout.partition('\t')
        conteudo = temporario.read_bytes() if temporario.exists() else b''
        resumo = sha(conteudo) if processo.returncode == 0 else ''
        resultado = 'http_sem_tabela'
        arquivo = ''
        if processo.returncode:
            resultado = 'falha_transporte'
        elif conteudo:
            arquivo = f'html/{ano}_{resumo}.html'
            temporario.replace(brutos / arquivo)
            if http == '200':
                try:
                    modelos = ler_tabela(conteudo)
                    resultado = 'tabela' if modelos else 'tabela_sem_modelos'
                except ValueError:
                    resultado = 'html_sem_tabela_valida'
        temporario.unlink(missing_ok=True)
        return dict(zip(CAMPOS_MANIFESTO, (ano, url, final, agora, http, len(conteudo),
                                         resumo, arquivo, resultado)))

    with ThreadPoolExecutor(max_workers=12) as executor:
        atuais = list(executor.map(buscar, range(primeiro, ultimo + 1)))
    csv_gravar(manifesto, CAMPOS_MANIFESTO, anteriores + atuais)


def carregar_snapshots(brutos):
    versoes = defaultdict(list)
    for coleta in csv_ler(brutos / 'manifesto.csv'):
        if coleta['resultado'] != 'tabela':
            continue
        arquivo = brutos / coleta['arquivo']
        conteudo = arquivo.read_bytes()
        if sha(conteudo) != coleta['sha256']:
            raise ValueError(f'Hash incompatível: {arquivo}')
        versoes[coleta['ano']].append((coleta, ler_tabela(conteudo)))
    return versoes


def resolver_modelos(brutos, legado, versoes):
    antigos = csv_ler(legado / 'entrega_1_proposta/dados/tabela_modelos.csv', ';')
    categorias = {(l['marca'], l['modelo_base']): l['segmento'] for l in antigos}
    indice = {chave(*base): base for base in categorias}
    marcas = {normal(marca): marca for marca, _ in categorias}
    fonte = brutos / 'aliases.csv'
    aliases = {chave(l['marca_autoo'], l['modelo_autoo']): l for l in csv_ler(fonte)} if fonte.exists() else {}
    grupos = {}
    mapa = {}
    for ano, (_, modelos) in versoes.items():
        for modelo in modelos:
            publicada = modelo.marca, modelo.modelo
            k = chave(*publicada)
            regra = aliases.get(k)
            base = (marcas.get(k[0], modelo.marca), modelo.modelo)
            decisao = 'somente_autoo'
            justificativa = 'Identidade publicada preservada como série própria.'
            if k in indice:
                base = indice[k]
                decisao = 'correspondencia_direta'
                justificativa = 'Marca e modelo iguais após remover acentos, pontuação e espaços.'
            ref_legado = base if k in indice else ('', '')
            if regra:
                base = regra['marca_base'], regra['modelo_base']
                ref_legado = regra['marca_legado'], regra['modelo_legado']
                decisao = regra['decisao']
                justificativa = regra['justificativa']
            if chave(*base) in grupos:
                base = grupos[chave(*base)]
            grupos[chave(*base)] = base
            dados = mapa.setdefault(publicada, {
                'marca_autoo': publicada[0], 'modelo_autoo': publicada[1], 'marca': base[0],
                'modelo_base': base[1], 'marca_legado': ref_legado[0], 'modelo_legado': ref_legado[1],
                'categoria': categorias.get(ref_legado, ''), 'decisao': decisao,
                'justificativa': justificativa, 'anos': set(), 'links': set(), 'unidades': 0,
            })
            dados['anos'].add(ano)
            dados['links'].add(modelo.href)
            dados['unidades'] += sum(v or 0 for i, v in enumerate(modelo.valores, start=1)
                                     if f'{ano}-{i:02d}' <= FIM)
    return antigos, mapa


def serializar_mapa(mapa):
    for publicada, dados in sorted(mapa.items()):
        yield dict(dados, anos='|'.join(sorted(dados['anos'])), links='|'.join(sorted(dados['links'])))


def normalizar(versoes, mapa, mensais, destino):
    from autoo_mensal import conferir_mensal

    alvo = defaultdict(list)
    originais, totais, cobertura = [], [], []
    for ano, (coleta, modelos) in sorted(versoes.items()):
        meses_positivos = Counter()
        contagem = Counter((m.marca, m.modelo) for m in modelos)
        for m in modelos:
            dados = mapa[m.marca, m.modelo]
            totais.append(dict(ano=ano, linha=m.linha, marca_autoo=m.marca, modelo_autoo=m.modelo,
                               total_publicado=m.total, soma_12_colunas=sum(v or 0 for v in m.valores),
                               diferenca=None if m.total is None else m.total - sum(v or 0 for v in m.valores),
                               linhas_mesmo_nome=contagem[m.marca, m.modelo], fonte_sha256=coleta['sha256']))
            for i, (v, ordem) in enumerate(zip(m.valores, m.ordens), start=1):
                mes = f'{ano}-{i:02d}'
                if v is not None and v > 0:
                    meses_positivos[mes] += 1
                status = 'celula_vazia' if v is None else 'zero_publicado' if v == 0 else 'publicado'
                if v is not None and v < 0:
                    status = 'valor_negativo'
                if mes > FIM:
                    status = 'fora_do_recorte'
                registro = dict(mes=mes, linha=m.linha, marca_autoo=m.marca, modelo_autoo=m.modelo,
                                link_modelo=m.href, unidades_publicadas=v, data_order=ordem, situacao=status,
                                fonte_sha256=coleta['sha256'], fonte_url=coleta['url'],
                                fonte_mensal_url='', fonte_mensal_sha256='', artigo_publicado_em='',
                                validacao_mensal='', categoria_autoo='', unidades_pagina_mensal=None)
                if v is not None:
                    registro.update(conferir_mensal(registro, mensais))
                originais.append(registro)
                if INICIO <= mes <= FIM:
                    alvo[mes, dados['marca'], dados['modelo_base']].append((registro, dados, coleta))
        cobertura.append(dict(ano=ano, linhas_modelo=len(modelos), nomes_publicados=len(contagem),
                              meses_com_valor_positivo=len(meses_positivos),
                              meses_sem_valor_positivo='|'.join(f'{ano}-{i:02d}' for i in range(1, 13)
                                                               if not meses_positivos[f'{ano}-{i:02d}']),
                              fonte_url=coleta['url'], fonte_sha256=coleta['sha256']))
    csv_gravar(destino / 'celulas_autoo.csv', list(originais[0]), originais)
    csv_gravar(destino / 'totais_publicados.csv', list(totais[0]), totais)
    csv_gravar(destino / 'cobertura_anual.csv', list(cobertura[0]), cobertura)
    return alvo


def montar_alvo(grupos):
    from autoo_mensal import categoria_ampla

    alvo = []
    for (mes, marca, modelo), itens in sorted(grupos.items()):
        registros, dados, coletas = zip(*itens)
        coleta = coletas[0]
        validos = [r['unidades_publicadas'] for r in registros if r['situacao'] in ('publicado', 'zero_publicado')]
        situacao = registros[0]['situacao']
        unidades = validos[0] if validos else None
        if len(registros) > 1:
            origens = {(r['marca_autoo'], r['modelo_autoo']) for r in registros}
            if len(origens) == len(registros) and len(validos) == len(registros):
                unidades, situacao = sum(validos), 'componentes_publicados'
            elif len(origens) == len(registros) and validos:
                situacao = 'componentes_incompletos'
                unidades = None
            elif not validos and len(origens) == len(registros):
                situacao = 'celula_vazia'
            else:
                situacao = 'duplicata_pendente'
                unidades = None
        primeiro = registros[0]
        categorias_publicadas = {r['categoria_autoo'] for r in registros if r['categoria_autoo']}
        categoria_autoo = next(iter(categorias_publicadas)) if len(categorias_publicadas) == 1 else ''
        categoria = dados[0]['categoria'] or categoria_ampla(categoria_autoo)
        data = primeiro['artigo_publicado_em']
        comprovada = (unidades is not None and data[:7] > mes
                       and all(r['validacao_mensal'] == 'coincide' for r in registros))
        data_categoria = data[:10] if comprovada and categoria == categoria_ampla(categoria_autoo) else ''
        qualificacao = ''
        if comprovada:
            ano, mes_num = map(int, mes.split('-'))
            mes_seguinte = f'{ano + (mes_num == 12)}-{mes_num % 12 + 1:02d}'
            qualificacao = 'mes_seguinte' if data[:7] == mes_seguinte else 'publicacao_retrospectiva'
        alvo.append(dict(mes=mes, marca=marca, modelo_base=modelo, unidades=unidades,
                         categoria=categoria, categoria_autoo=categoria_autoo,
                         data_disponibilidade_categoria=data_categoria, fonte='AUTOO', fonte_url=coleta['url'],
                         fonte_sha256=coleta['sha256'], fonte_linhas='|'.join(str(r['linha']) for r in registros),
                         coletado_em_utc=coleta['coletado_em_utc'], disponivel_em=data[:10] if comprovada else '',
                         tipo_data_publicacao='ranking_mensal_autoo' if comprovada else '',
                         fonte_publicacao_url=primeiro['fonte_mensal_url'] if comprovada else '',
                         fonte_publicacao_sha256=primeiro['fonte_mensal_sha256'] if comprovada else '',
                         artigo_publicado_em=data if comprovada else '', disponibilidade=qualificacao,
                         vintage_verificada=0, situacao=situacao))
    return alvo


def comparar_versoes(versoes, destino):
    campos = ('ano', 'marca_autoo', 'modelo_autoo', 'link_modelo', 'ocorrencia', 'periodo',
              'valor_anterior', 'valor_atual', 'estado_anterior', 'estado_atual',
              'coleta_anterior', 'coleta_atual', 'hash_anterior', 'hash_atual')
    alteracoes = []

    def indexar(modelos):
        contagem = Counter()
        indice = {}
        for m in modelos:
            k = m.marca, m.modelo, m.href
            contagem[k] += 1
            for periodo, v in zip([*MESES, 'Total'], [*m.valores, m.total]):
                indice[k + (contagem[k], periodo)] = v
        return indice

    for ano, coletadas in sorted(versoes.items()):
        for (anterior, m1), (atual, m2) in zip(coletadas, coletadas[1:]):
            if anterior['sha256'] == atual['sha256']:
                continue
            modelo1, modelo2 = indexar(m1), indexar(m2)
            for k in sorted(modelo1.keys() | modelo2.keys()):
                v1, v2 = modelo1.get(k), modelo2.get(k)
                e1 = 'ausente' if k not in modelo1 else 'vazio' if v1 is None else 'publicado'
                e2 = 'ausente' if k not in modelo2 else 'vazio' if v2 is None else 'publicado'
                if (v1, e1) != (v2, e2):
                    alteracoes.append(dict(zip(campos, (ano, *k, v1, v2, e1, e2,
                                            anterior['coletado_em_utc'], atual['coletado_em_utc'],
                                            anterior['sha256'], atual['sha256']))))
    csv_gravar(destino / 'revisoes.csv', campos, alteracoes)


def main():
    from autoo_mensal import carregar_mensais

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raiz', type=Path, default=RAIZ)
    parser.add_argument('--coletar', action='store_true')
    parser.add_argument('--primeiro-ano', type=int, default=1990)
    parser.add_argument('--ultimo-ano', type=int, default=2026)
    args = parser.parse_args()
    brutos, legado, saida = (args.raiz / x for x in (BRUTOS, LEGADO, SAIDA))
    if args.coletar:
        coletar(brutos, args.primeiro_ano, args.ultimo_ano)
    snapshots = carregar_snapshots(brutos)
    versoes = {ano: coletadas[-1] for ano, coletadas in snapshots.items()}
    esperados = {str(ano) for ano in range(int(INICIO[:4]), int(FIM[:4]) + 1)}
    if faltam := esperados.difference(versoes):
        raise SystemExit(f'Falha de coleta ou snapshot ausente para {sorted(faltam)}')
    _, mapa = resolver_modelos(brutos, legado, versoes)
    destino = saida / 'fonte'
    mapeamento = list(serializar_mapa(mapa))
    csv_gravar(destino / 'conciliacao_autoo.csv', list(mapeamento[0]), mapeamento)
    alvo = montar_alvo(normalizar(versoes, mapa, carregar_mensais(brutos), destino))
    csv_gravar(saida / 'alvo.csv', list(alvo[0]), alvo)
    comparar_versoes(snapshots, destino)
    print(f'{len(alvo)} linhas de alvo, {len(snapshots)} anos coletados')


if __name__ == '__main__':
    main()
