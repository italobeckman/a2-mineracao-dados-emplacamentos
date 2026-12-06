"""Gera a auditoria agregada, comparação com Fenabrave e recuperação da janela Senatran para o alvo AUTOO."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from autoo import BRUTOS, FIM, INICIO, LEGADO, RAIZ, SAIDA, csv_gravar, csv_ler, normal
from autoo_mensal import carregar_mensais


MESES_PT = {
    'janeiro': 1, 'fevereiro': 2, 'março': 3, 'marco': 3, 'abril': 4,
    'maio': 5, 'junho': 6, 'julho': 7, 'agosto': 8, 'setembro': 9,
    'outubro': 10, 'novembro': 11, 'dezembro': 12,
}

MARCA_FENABRAVE = {
    'GM': 'Chevrolet', 'VW': 'Volkswagen', 'CAOA CHERY': 'Caoa Chery',
    'CHERY': 'Caoa Chery', 'MMC': 'Mitsubishi', 'CITROEN': 'Citroën',
    'M.BENZ': 'Mercedes-Benz', 'MERCEDES-BENZ': 'Mercedes-Benz',
    'VW TRUCK E BUS': 'Volkswagen', 'LAND ROVER': 'Land Rover',
    'CAOA CHANGAN': 'Caoa Changan', 'DODGE': 'Ram',
}

REGRAS_FENABRAVE = [
    (r'^HILUX SW4|^SW4', 'SW4'),
    (r'^(L200|TRITON)', 'Triton/L200'),
    (r'^(K2500|BONGO|UK2500)', 'Bongo'),
    (r'^EX5', 'EX5'),
    (r'^EX2', 'EX2'),
    (r'^DUSTER OROCH|^OROCH', 'Oroch'),
    (r'^C4 ?CACTUS', 'C4 Cactus'),
    (r'^(C3 )?AIRCROSS', 'C3 Aircross'),
    (r'^SPRINTER|^E-?SPRINTER', 'Sprinter'),
    (r'^DAILY', 'Daily'),
    (r'^CITY HATCH', 'City Hatchback'),
    (r'^HB20X', 'HB20'),
    (r'^YARIS SED', 'Yaris Sedan'),
    (r'^YARIS HATCH|^YARIS HB', 'Yaris'),
    (r'^(TIGGO \dX?)', None),
    (r'^(OMODA|JAECOO) (\w+)', None),
    (r'^ECLIPSE', 'Eclipse Cross'),
    (r'^PAJERO', 'Pajero'),
    (r'^F-?150', 'F-150'),
    (r'^V2[12]', 'V21/V22'),
    (r'^KA SED', 'Ka Sedan'),
    (r'^VERSA|^V-DRIVE', 'Versa'),
    (r'^(NEW )?PARTNER|^PARTRAPID', 'Partner'),
    (r'^S10', 'S10'),
    (r'^GRAND SIENA|^SIENA', 'Siena'),
    (r'^ARRIZO', 'Arrizo'),
    (r'^DOBLO', 'Doblò'),
    (r'^TANK', 'Tank 300'),
    (r'^POER', 'Poer'),
    (r'^T CROSS', 'T-Cross'),
    (r'^RANGE ROVER EVOQUE|^EVOQUE', 'Evoque'),
    (r'^320|^330|^SERIE 3', 'Série 3'),
    (r'^FOX/?CROSS FOX', 'Fox/CrossFox'),
    (r'^TUCSON', 'Tucson'),
    (r'^TIGUAN', 'Tiguan'),
    (r'^COOPER', 'Cooper'),
]

NOTICIAS_FENABRAVE = {
    '2026-08': ('2026-09-02', 'https://www.fenabrave.org.br/portalv2/Noticia/17489'),
    '2026-09': ('2026-10-05', 'https://www.fenabrave.org.br/portalv2/Noticia/17490'),
}


def decodificar_2024_01(texto):
    if '\x9e' not in texto:
        return texto
    return ''.join(
        'º' if c == '\x9e' else ' ' if c == '¬' else chr(ord(c) + 29) if c not in ' \n\t\r' and ord(c) < 0x61 else c
        for c in texto
    )


def ler_totais_fenabrave(arquivos_txt):
    totais = {}
    for arq in sorted(arquivos_txt):
        texto = arq.read_text(encoding='utf-8', errors='ignore')
        m_mes = re.search(r'(\d{4})[-_](\d{2})', arq.stem)
        if not m_mes:
            continue
        mes = f'{m_mes.group(1)}-{m_mes.group(2)}'
        bloco = decodificar_2024_01(texto[:texto.find('\x0c')] if '\x0c' in texto else texto)
        a = re.search(r'^\s*A\)?\s+Autos\s+([\d.]+)', bloco, re.M)
        b = re.search(r'^\s*B\)?\s+Com\.\s*Leves\s+([\d.]+)', bloco, re.M)
        ab = re.search(r'^\s*A\+B\s+([\d.]+)', bloco, re.M)
        va = int(a.group(1).replace('.', '')) if a else None
        vb = int(b.group(1).replace('.', '')) if b else None
        vab = int(ab.group(1).replace('.', '')) if ab else (va + vb if va is not None and vb is not None else None)
        if any(v is not None for v in (va, vb, vab)):
            pub, url = NOTICIAS_FENABRAVE.get(mes, ('', ''))
            totais[mes] = dict(
                fenabrave_automoveis=va,
                fenabrave_comerciais_leves=vb,
                fenabrave_total=vab,
                fenabrave_publicado_em=pub,
                fenabrave_fonte_url=url,
            )
    return totais


def ler_ranking_fenabrave(arquivos_txt):
    rankings = {}
    for arq in sorted(arquivos_txt):
        t = arq.read_text(encoding='utf-8', errors='ignore')
        m = re.search(r'Ranking dos emplacamentos em (\w+)/(\d{4})', t)
        if not m:
            continue
        fim = t.find('www.fenabrave', m.end())
        if '\x9e' in t[m.end():m.end() + 400]:
            fim = t.find('ZZZ', m.end())
        bloco = decodificar_2024_01(t[m.end():fim])
        d = {}
        for x in re.finditer(r'(\d+)º\s+(.+?)\s{2,}([\d.]+)(?=\s|$)', bloco):
            nome = x.group(2).strip()
            d[nome] = d.get(nome, 0) + int(x.group(3).replace('.', ''))
        mes = f'{m.group(2)}-{MESES_PT[m.group(1).lower()]:02d}'
        rankings[mes] = d
    return rankings


def gerar_totais_mensais(raiz):
    brutos = raiz / BRUTOS
    saida = raiz / SAIDA
    sgs7384 = {f"{x['data'][6:]}-{x['data'][3:5]}": int(float(x['valor']))
               for x in json.loads((brutos / 'referencias/sgs7384.json').read_text(encoding='utf-8'))}
    sgs7385 = {f"{x['data'][6:]}-{x['data'][3:5]}": int(float(x['valor']))
               for x in json.loads((brutos / 'referencias/sgs7385.json').read_text(encoding='utf-8'))}
    mercado = {r['mes']: int(r['unidades']) for r in csv_ler(saida / 'painel/mercado_publicado.csv')}
    celulas = csv_ler(saida / 'fonte/celulas_autoo.csv')
    por_mes = defaultdict(list)
    for c in celulas:
        if INICIO <= c['mes'] <= FIM and c['situacao'] in ('publicado', 'zero_publicado'):
            por_mes[c['mes']].append(c)

    mensais = carregar_mensais(brutos)
    arquivos_fb = (list((raiz / LEGADO / 'validacao/fenabrave_pdfs').glob('*.txt'))
                   + [brutos / 'referencias/fenabrave_2026-09.txt'])
    fb_totais = ler_totais_fenabrave(arquivos_fb)

    linhas = []
    meses = sorted(m for m in mercado if INICIO <= m <= FIM)
    for mes in meses:
        reg_cel = por_mes.get(mes, [])
        todas_coincidem = bool(reg_cel) and all(r['validacao_mensal'] == 'coincide' for r in reg_cel)
        info_mensal = mensais.get(mes)
        data_mensal = info_mensal[1][:10] if info_mensal else ''
        url_mensal = info_mensal[0]['url'] if info_mensal else ''
        soma_modelos = sum(int(r['unidades_publicadas']) for r in reg_cel) if reg_cel else 0
        b_aut = sgs7384.get(mes)
        b_com = sgs7385.get(mes)
        b_tot = (b_aut + b_com) if b_aut is not None and b_com is not None else None
        fb = fb_totais.get(mes, {})
        linhas.append(dict(
            mes=mes,
            autoo_unidades=mercado[mes],
            autoo_soma_modelos=soma_modelos,
            autoo_disponivel_em=data_mensal if (todas_coincidem and data_mensal) else '',
            autoo_fonte_disponibilidade_url=url_mensal if (todas_coincidem and data_mensal) else '',
            bcb_automoveis=b_aut,
            bcb_comerciais_leves=b_com,
            bcb_total=b_tot,
            fenabrave_automoveis=fb.get('fenabrave_automoveis', ''),
            fenabrave_comerciais_leves=fb.get('fenabrave_comerciais_leves', ''),
            fenabrave_total=fb.get('fenabrave_total', ''),
            fenabrave_publicado_em=fb.get('fenabrave_publicado_em', ''),
            fenabrave_fonte_url=fb.get('fenabrave_fonte_url', ''),
        ))
    campos = list(linhas[0].keys())
    csv_gravar(saida / 'fonte/totais_mensais.csv', campos, linhas)
    return linhas


def comparar_fenabrave(raiz):
    brutos = raiz / BRUTOS
    saida = raiz / SAIDA
    alvo_rows = csv_ler(saida / 'alvo.csv')
    conc = csv_ler(saida / 'fonte/conciliacao_autoo.csv')
    legado_por_modelo = {}
    decisao_por_modelo = {}
    for r in conc:
        k = (r['marca'], r['modelo_base'])
        decisao_por_modelo[k] = r['decisao']
        if r['marca_legado'] and r['modelo_legado']:
            legado_por_modelo[k] = (r['marca_legado'], r['modelo_legado'])
        else:
            legado_por_modelo[k] = k

    # Inclui equivalências conhecidas de famílias na Fenabrave
    familia_extra = {
        ('Fiat', 'Siena'): ('Fiat', 'Siena'),
        ('Fiat', 'Grand Siena'): ('Fiat', 'Siena'),
        ('Hyundai', 'Tucson'): ('Hyundai', 'Tucson'),
        ('Hyundai', 'New Tucson'): ('Hyundai', 'Tucson'),
        ('Volkswagen', 'Tiguan'): ('Volkswagen', 'Tiguan'),
        ('Volkswagen', 'Tiguan Allspace'): ('Volkswagen', 'Tiguan'),
        ('Volkswagen', 'Fox'): ('Volkswagen', 'Fox/CrossFox'),
        ('Volkswagen', 'CrossFox'): ('Volkswagen', 'Fox/CrossFox'),
        ('GWM', 'Haval H6'): ('GWM', 'Haval H6'),
        ('GWM', 'Haval H6 GT'): ('GWM', 'Haval H6'),
        ('Mercedes-Benz', 'Sprinter'): ('Mercedes-Benz', 'Sprinter'),
        ('Mercedes-Benz', 'E-Sprinter'): ('Mercedes-Benz', 'Sprinter'),
    }

    alvo_mes = defaultdict(dict)
    bases = set()
    for r in alvo_rows:
        if r['unidades']:
            k = (r['marca'], r['modelo_base'])
            alvo_mes[r['mes']][k] = int(r['unidades'])
            bases.add(k)

    indice_direto = {(normal(m), normal(b)): (m, b) for m, b in bases}
    por_familia = defaultdict(set)
    for k in bases:
        fam = familia_extra.get(k) or legado_por_modelo.get(k, k)
        por_familia[(normal(fam[0]), normal(fam[1]))].add(k)

    def casar_fenabrave(nome):
        if nome == 'BYD/SONG':
            return sorted(k for k in bases if k[0] == 'BYD' and k[1].startswith('Song')), 'grupo_familia'
        marca, _, mod = nome.partition('/')
        marca = MARCA_FENABRAVE.get(marca, marca)
        regra_usada = 'direto'
        for rx, destino in REGRAS_FENABRAVE:
            m = re.search(rx, mod)
            if m:
                regra_usada = 'familia'
                if destino:
                    mod = destino
                elif mod.startswith('TIGGO'):
                    mod = m.group(1)
                else:
                    marca, mod = m.group(1), m.group(2)
                break
        k_norm = (normal(marca), normal(mod))
        if k_norm in por_familia and len(por_familia[k_norm]) > 1:
            membros = sorted(por_familia[k_norm])
            eh_div = any(decisao_por_modelo.get(k) == 'grupo_divergente' for k in membros)
            return membros, ('grupo_divergente' if eh_div else 'grupo_familia')
        if k_norm in indice_direto:
            k = indice_direto[k_norm]
            dec = decisao_por_modelo.get(k, 'direto')
            return [k], ('grupo_divergente' if dec == 'grupo_divergente' else regra_usada)
        if k_norm in por_familia:
            return sorted(por_familia[k_norm]), 'grupo_familia'
        return [], 'sem_correspondencia'

    arquivos_fb = (list((raiz / LEGADO / 'validacao/fenabrave_pdfs').glob('*.txt'))
                   + [brutos / 'referencias/fenabrave_2026-09.txt'])
    rankings = ler_ranking_fenabrave(arquivos_fb)

    comparacoes = []
    for mes, itens in sorted(rankings.items()):
        agrupado_fb = defaultdict(list)
        for nome_fb, vol_fb in itens.items():
            casados, tipo = casar_fenabrave(nome_fb)
            chave_grupo = tuple(casados) if casados else (nome_fb,)
            agrupado_fb[(chave_grupo, tipo)].append((nome_fb, vol_fb))

        for (chave_grupo, tipo), pares_fb in sorted(agrupado_fb.items(), key=lambda x: -sum(v for _, v in x[1])):
            vol_fb = sum(v for _, v in pares_fb)
            nomes_fb = ' + '.join(n for n, _ in pares_fb)
            if tipo == 'sem_correspondencia':
                vol_autoo = None
                nomes_autoo = ''
            else:
                vol_autoo = sum(alvo_mes[mes].get(k, 0) for k in chave_grupo)
                nomes_autoo = ' + '.join(f'{m} {b}' for m, b in chave_grupo)
            dif = (vol_autoo - vol_fb) if vol_autoo is not None else None
            comparacoes.append(dict(
                mes=mes,
                modelos_fenabrave=nomes_fb,
                modelos_autoo=nomes_autoo,
                tipo_correspondencia=tipo,
                fenabrave=vol_fb,
                autoo=vol_autoo if vol_autoo is not None else '',
                diferenca=dif if dif is not None else '',
                diferenca_abs=abs(dif) if dif is not None else '',
            ))
    csv_gravar(saida / 'fonte/comparacao_fenabrave.csv', list(comparacoes[0].keys()), comparacoes)
    return comparacoes


def analisar_recuperacao_senatran(raiz):
    legado_painel = raiz / LEGADO / 'entrega_1_proposta/dados/painel_modelo_base.csv'
    alvo_rows = csv_ler(raiz / SAIDA / 'alvo.csv')
    autoo_por_mes = defaultdict(list)
    for r in alvo_rows:
        if r['unidades']:
            autoo_por_mes[r['mes']].append(int(r['unidades']))

    senatran_por_mes = defaultdict(lambda: {'validos': 0, 'invalidos': 0, 'vol_valido': 0, 'vol_total': 0})
    if legado_painel.exists():
        for r in csv_ler(legado_painel, ';'):
            m = r['mes']
            q = int(r['emplacamentos']) if r['emplacamentos'] else 0
            if r['alvo_valido'] == '1':
                senatran_por_mes[m]['validos'] += 1
                senatran_por_mes[m]['vol_valido'] += q
            else:
                senatran_por_mes[m]['invalidos'] += 1
            senatran_por_mes[m]['vol_total'] += q

    janela = ['2023-06', '2023-07', '2023-12', '2024-01', '2024-02', '2024-03', '2024-04']
    linhas = []
    for mes in janela:
        s = senatran_por_mes[mes]
        a = autoo_por_mes[mes]
        motivo = ('rateio_frota_senatran_substituido_por_autoo' if mes in ('2023-06', '2023-07')
                  else 'ano_fabricacao_congelado_senatran_recuperado_por_autoo')
        linhas.append(dict(
            mes=mes,
            senatran_alvo_valido=s['validos'],
            senatran_excluidos=s['invalidos'],
            senatran_unidades_validas=s['vol_valido'],
            autoo_modelos_publicados=len(a),
            autoo_unidades_publicadas=sum(a),
            situacao=motivo,
        ))
    csv_gravar(raiz / SAIDA / 'fonte/recuperacao_senatran.csv', list(linhas[0].keys()), linhas)
    return linhas


def escrever_relatorio(raiz, totais, comparacoes, recuperacao):
    saida = raiz / SAIDA
    alvo = csv_ler(saida / 'alvo.csv')
    conc = csv_ler(saida / 'fonte/conciliacao_autoo.csv')
    cobertura = csv_ler(saida / 'fonte/cobertura_anual.csv')
    tot_pub = csv_ler(saida / 'fonte/totais_publicados.csv')
    revisoes = csv_ler(saida / 'fonte/revisoes.csv')
    manifesto = csv_ler(raiz / BRUTOS / 'manifesto.csv')

    obs = [r for r in alvo if r['unidades']]
    vazios = [r for r in alvo if not r['unidades']]
    decisoes = Counter(r['decisao'] for r in conc)
    pareados = [r for r in comparacoes if r['autoo'] != '']
    sem_match = [r for r in comparacoes if r['autoo'] == '']
    comparaveis_sem_div = [r for r in pareados if r['tipo_correspondencia'] != 'grupo_divergente']
    exatos_all = sum(1 for r in pareados if r['diferenca_abs'] == 0)
    exatos_clean = sum(1 for r in comparaveis_sem_div if r['diferenca_abs'] == 0)
    wmape_all = 100 * sum(r['diferenca_abs'] for r in pareados) / sum(r['fenabrave'] for r in pareados)
    wmape_clean = (100 * sum(r['diferenca_abs'] for r in comparaveis_sem_div)
                   / sum(r['fenabrave'] for r in comparaveis_sem_div))

    urls_404 = [r['ano'] for r in manifesto if r['resultado'] != 'tabela']
    n_2008_2019 = sum(1 for r in obs if r['mes'] < '2020-01')
    n_2020_2026 = sum(1 for r in obs if r['mes'] >= '2020-01')

    linhas = [
        '=== RELATÓRIO DE AUDITORIA E VALIDAÇÃO DA FONTE AUTOO ===',
        f'Cobertura temporal: {INICIO} a {FIM} ({len(totais)} meses; {sum(1 for r in totais if r["mes"] < "2020-01")} meses antes de 2020)',
        f'Anos com tabela anual válida: {len(cobertura)} (2008 a 2026); anos sem tabela (HTTP 404/sem tabela): {len(urls_404)} ({urls_404[0]}–{urls_404[-1]})',
        f'Alvo (dados_autoo/alvo.csv): {len(alvo):,} linhas ({len(obs):,} observações numéricas; {len(vazios):,} células vazias)',
        f'  - 2008–2019: {n_2008_2019:,} observações | 2020–2026-09: {n_2020_2026:,} observações',
        f'  - Modelos únicos (marca, modelo_base): {len({(r["marca"], r["modelo_base"]) for r in conc})}',
        f'  - Datas comprovadas por ranking mensal coincidente: {sum(1 for r in obs if r["disponivel_em"]):,}/{len(obs):,}',
        f'  - Diferenças entre Total anual publicado e soma das 12 colunas: {sum(1 for r in tot_pub if r["diferenca"] not in ("0", "", None))}',
        f'  - Revisões entre coletas consecutivas: {len(revisoes)}',
        '',
        '=== CONCILIAÇÃO DE MODELOS ===',
        *[f'  - {k}: {v}' for k, v in sorted(decisoes.items())],
        '',
        '=== COMPARAÇÃO COM FENABRAVE (16 MESES: 15 DO LEGADO + 2026-09) ===',
        f'  - Pares comparados (total): {len(pareados)} | Sem correspondência: {len(sem_match)}',
        f'  - Com grupos divergentes (Sprinter/Daily): exatos={exatos_all}/{len(pareados)} ({100*exatos_all/len(pareados):.1f}%), WMAPE={wmape_all:.3f}%',
        f'  - Sem grupos divergentes: exatos={exatos_clean}/{len(comparaveis_sem_div)} ({100*exatos_clean/len(comparaveis_sem_div):.1f}%), WMAPE={wmape_clean:.3f}%',
        '  - Maiores diferenças (excluindo grupo_divergente):',
        *[f'    {r["mes"]} | {r["modelos_fenabrave"]} vs {r["modelos_autoo"]} | FB={r["fenabrave"]} AUTOO={r["autoo"]} (dif={r["diferenca"]:+d})'
          for r in sorted(comparaveis_sem_div, key=lambda x: -x['diferenca_abs'])[:10]],
        '',
        '=== RECUPERAÇÃO DA JANELA SENATRAN ===',
        *[f'  - {r["mes"]}: Senatran válidos={r["senatran_alvo_valido"]} (excluídos={r["senatran_excluidos"]}) | AUTOO={r["autoo_modelos_publicados"]} modelos, {r["autoo_unidades_publicadas"]:,} unid. ({r["situacao"]})'
          for r in recuperacao],
    ]
    (saida / 'fonte/relatorio_validacao_fonte.txt').write_text('\n'.join(linhas) + '\n', encoding='utf-8')
    print('\n'.join(linhas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raiz', type=Path, default=RAIZ)
    args = parser.parse_args()
    totais = gerar_totais_mensais(args.raiz)
    comparacoes = comparar_fenabrave(args.raiz)
    recuperacao = analisar_recuperacao_senatran(args.raiz)
    escrever_relatorio(args.raiz, totais, comparacoes, recuperacao)


if __name__ == '__main__':
    main()
