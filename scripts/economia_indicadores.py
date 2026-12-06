"""Gera dados_autoo/indicadores.csv e o relatório de cobertura/temporalidade em dados_autoo/economia/."""

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree
import zipfile

from economia_pnad import EXTRAS_2015, ler_pnad, mudar_mes


RAIZ = Path(__file__).resolve().parents[1]
CACHE = RAIZ / 'dados_externos' / 'economia'
SAIDA = RAIZ / 'dados_autoo'
INICIO_NOVA_ESTRUTURA_BCB = '2013-02-26'
INICIO_SERIE_25471 = '2011-03'

CAMPOS = (
    'serie', 'mes_referencia', 'data_publicacao', 'valor', 'unidade',
    'renda_variacao_12m_pct', 'data_disponibilidade_valor', 'data_disponibilidade_renda_variacao',
    'data_coleta', 'vintage_verificada', 'revisado', 'data_estimada', 'erro_conhecido',
    'tipo_data', 'fonte_codigo', 'fonte_arquivo', 'fonte_url', 'observacao',
)


def csv_gravar(caminho, campos, linhas):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_suffix('.tmp')
    with temporario.open('w', encoding='utf-8', newline='') as arq:
        w = csv.DictWriter(arq, fieldnames=campos, lineterminator='\n')
        w.writeheader()
        w.writerows(linhas)
    temporario.replace(caminho)


def ler_datas_notas_bcb(cache):
    """Lê a data exata de publicação das Notas para a Imprensa do BCB (2000-01 a 2026-11)."""
    datas = {}
    bcb_dir = cache / 'bcb'
    for arq in sorted(bcb_dir.glob('*_Texto_de_estatisticas_monetarias_e_de_credito.*')):
        ym = arq.name[:6]
        if arq.suffix == '.txt':
            cab = arq.read_text(encoding='latin-1', errors='ignore')[:800]
        elif arq.suffix == '.pdf':
            cab = subprocess.check_output(['pdftotext', '-f', '1', '-l', '1', str(arq), '-'],
                                          encoding='utf-8', errors='ignore')
        else:
            continue
        m = re.search(r'(\d{1,2})\.(\d{1,2})\.(\d{4})', cab)
        if not m:
            raise ValueError(f'Data ausente na nota BCB {arq.name}')
        pub = date(int(m[3]), int(m[2]), int(m[1])).isoformat()
        datas[f'{ym[:4]}-{ym[4:]}'] = (pub, f'bcb/{arq.name}')
    return datas


def ler_primeira_publicacao_bcb_xlsx(cache):
    """Extrai a taxa anual (SGS 20749) da primeira publicação disponível nos .xlsx (2018-05+)."""
    meses_pt = {'jan': '01', 'fev': '02', 'mar': '03', 'abr': '04', 'mai': '05', 'jun': '06',
                'jul': '07', 'ago': '08', 'set': '09', 'out': '10', 'nov': '11', 'dez': '12'}
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
          'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
    primeiras = {}
    for arq in sorted((cache / 'bcb').glob('*_Tabelas_de_estatisticas_monetarias_e_de_credito.xlsx')):
        with zipfile.ZipFile(arq) as z:
            wb = ElementTree.fromstring(z.read('xl/workbook.xml'))
            rels = ElementTree.fromstring(z.read('xl/_rels/workbook.xml.rels'))
            rmap = {r.attrib['Id']: r.attrib['Target'] for r in rels}
            shared = []
            if 'xl/sharedStrings.xml' in z.namelist():
                sst = ElementTree.fromstring(z.read('xl/sharedStrings.xml'))
                for si in sst.findall('.//s:si', ns):
                    shared.append(''.join(t.text or '' for t in si.findall('.//s:t', ns)))
            smap = {s.attrib['name']: rmap[s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']]
                    for s in wb.findall('.//s:sheet', ns)}
            nome = next((n for n in ('Tab 16', 'Tabela 20') if n in smap), None)
            if not nome:
                continue
            target = smap[nome]
            if not target.startswith('xl/'):
                target = 'xl/' + target
            root = ElementTree.fromstring(z.read(target))
            rows = []
            for row in root.findall('.//s:row', ns):
                vals = {}
                for c in row.findall('s:c', ns):
                    ref = ''.join(ch for ch in c.attrib['r'] if ch.isalpha())
                    t = c.attrib.get('t')
                    v = c.find('s:v', ns)
                    vals[ref] = '' if v is None else (shared[int(v.text)] if t == 's' else v.text)
                rows.append(vals)
        col = None
        for r in rows[:15]:
            for k, v in r.items():
                if v == '20749' or ('aquisi' in str(v).lower() and 've' in str(v).lower()):
                    col = k
                    break
            if col:
                break
        if not col:
            continue
        valores = {}
        ano_atual = None
        for r in rows:
            a, b = r.get('A', '').strip(), r.get('B', '').strip()
            if re.fullmatch(r'20\d\d', a):
                ano_atual = a
            m1 = re.fullmatch(r'([a-z]{3})-(\d{4})', a.lower())
            m2 = meses_pt.get(b.lower().rstrip('* '))
            ym = f'{m1[2]}-{meses_pt[m1[1]]}' if m1 and m1[1] in meses_pt else (f'{ano_atual}-{m2}' if ano_atual and m2 else None)
            if ym and col in r and r[col]:
                try:
                    valores[ym] = round(float(r[col]), 2)
                except ValueError:
                    pass
        if valores:
            ultimo = max(valores)
            primeiras[ultimo] = (valores[ultimo], f'bcb/{arq.name}')
    return primeiras


def construir(raiz):
    cache = raiz / 'dados_externos' / 'economia'
    saida = raiz / 'dados_autoo'
    coleta = json.loads((cache / 'coleta.json').read_text(encoding='utf-8'))
    fontes = coleta['fontes']
    data_coleta = coleta['data_coleta']

    notas_bcb = ler_datas_notas_bcb(cache)
    primeiras_bcb = ler_primeira_publicacao_bcb_xlsx(cache)
    sgs_25471 = json.loads((cache / 'sgs_25471.json').read_text(encoding='utf-8'))
    sgs_20749 = {f"{x['data'][6:]}-{x['data'][3:5]}": float(x['valor'])
                 for x in json.loads((cache / 'sgs_20749.json').read_text(encoding='utf-8'))}

    linhas = []
    # 1. Juros (BCB SGS 25471)
    chaves_notas = sorted(notas_bcb)
    for item in sgs_25471:
        mes_ref = f"{item['data'][6:]}-{item['data'][3:5]}"
        mes_alvo_nota = mudar_mes(mes_ref, 1)
        mes_nota = next((k for k in chaves_notas if k >= mes_alvo_nota), None)
        if mes_nota is None:
            raise KeyError(f'Nota BCB ausente para {mes_ref} (>= {mes_alvo_nota})')
        data_pub, arq_nota = notas_bcb[mes_nota]
        url_nota = fontes.get(arq_nota, '')
        valor = float(item['valor'])
        if mes_ref < INICIO_SERIE_25471:
            vintage = '0'
            revisado = '1'
            disp_valor = data_coleta
            tipo_data = 'serie_encadeada_retroativamente_sem_vintage_original'
            obs = 'Valor anterior a mar/2011; série SGS 25471 criada na Nova Estrutura de Crédito (26/02/2013) e encadeada retroativamente.'
        elif mes_ref <= '2012-12':
            vintage = '0'
            revisado = '1'
            disp_valor = INICIO_NOVA_ESTRUTURA_BCB
            tipo_data = 'serie_nova_estrutura_publicada_2013_02_26'
            obs = 'Publicado retroativamente na estreia da Nova Estrutura de Crédito em 26/02/2013.'
        else:
            vintage = '1'
            revisado = '0'
            disp_valor = data_pub
            tipo_data = 'nota_imprensa_bcb'
            obs = 'Data comprovada pela Nota para a Imprensa de Estatísticas Monetárias e de Crédito.'
            if mes_ref in primeiras_bcb and mes_ref in sgs_20749:
                v_xlsx, arq_xlsx = primeiras_bcb[mes_ref]
                if abs(v_xlsx - sgs_20749[mes_ref]) > 0.11:
                    revisado = '1'
                    obs += f' Diferença de primeira publicação ({v_xlsx:.2f}% vs {sgs_20749[mes_ref]:.2f}% a.a. em {arq_xlsx}).'
        linhas.append(dict(
            serie='juros',
            mes_referencia=mes_ref,
            data_publicacao=data_pub,
            valor=f'{valor:.2f}',
            unidade='% ao mês',
            renda_variacao_12m_pct='',
            data_disponibilidade_valor=disp_valor,
            data_disponibilidade_renda_variacao='',
            data_coleta=data_coleta,
            vintage_verificada=vintage,
            revisado=revisado,
            data_estimada='0',
            erro_conhecido='0',
            tipo_data=tipo_data,
            fonte_codigo='BCB_SGS_25471',
            fonte_arquivo=arq_nota,
            fonte_url=url_nota,
            observacao=obs,
        ))

    # 2 e 3. Desocupação e Renda (PNAD Contínua - primeiras divulgações)
    pnad = ler_pnad(cache, fontes)
    sidra_desoc = {f"{x['D3C'][:4]}-{x['D3C'][4:]}": x['V']
                   for x in json.loads((cache / 'sidra_6381_4099.json').read_text(encoding='utf-8'))[1:]}
    sidra_renda = {f"{x['D3C'][:4]}-{x['D3C'][4:]}": x['V']
                   for x in json.loads((cache / 'sidra_6390_5933.json').read_text(encoding='utf-8'))[1:]}

    revisoes_pnad = []
    for mes_ref, (taxa, renda, variacao, pub, arq_fasc, arq_quadro, origem) in sorted(pnad.items()):
        url_fasc = fontes.get(arq_fasc, '')
        if not url_fasc and mes_ref.replace('-', '') in EXTRAS_2015:
            url_fasc = EXTRAS_2015[mes_ref.replace('-', '')][1]
        eh_retro_inicial = (origem == 'retroativo_inicial')
        obs_base = ('Série histórica inicial do gráfico do primeiro fascículo mensal (publicado em 12/03/2015).'
                    if eh_retro_inicial else 'Primeira divulgação mensal da PNAD Contínua (trimestre móvel encerrado no mês).')

        # Desocupação
        sd = sidra_desoc.get(mes_ref)
        dif_desoc = (abs(float(sd) - float(taxa)) > 0.05) if sd not in (None, '...', '-') else False
        if dif_desoc:
            revisoes_pnad.append(dict(serie='desocupacao', mes_referencia=mes_ref, primeira_divulgacao=str(taxa),
                                      sidra_atual=sd, data_publicacao=pub))
        linhas.append(dict(
            serie='desocupacao',
            mes_referencia=mes_ref,
            data_publicacao=pub,
            valor=str(taxa),
            unidade='%',
            renda_variacao_12m_pct='',
            data_disponibilidade_valor=pub,
            data_disponibilidade_renda_variacao='',
            data_coleta=data_coleta,
            vintage_verificada='1',
            revisado='0',
            data_estimada='0',
            erro_conhecido='0',
            tipo_data=origem,
            fonte_codigo='IBGE_PNADC_MENSAL_FASCICULO',
            fonte_arquivo=arq_fasc,
            fonte_url=url_fasc,
            observacao=obs_base + (f' SIDRA atual={sd}% (reponderação posterior).' if dif_desoc else ''),
        ))

        # Renda real habitual (valor em R$ na base de preços da própria edição + variação em 12 meses na mesma base)
        sr = sidra_renda.get(mes_ref)
        if variacao is None:
            obs_renda = obs_base + ' Variação em 12 meses indisponível na edição.'
        else:
            obs_renda = obs_base + f' Variação em 12m ({variacao}%) calculada na base de preços da própria edição.'
        if sr not in (None, '...', '-'):
            revisoes_pnad.append(dict(serie='renda_nominal_base_edicao', mes_referencia=mes_ref,
                                      primeira_divulgacao=str(renda), sidra_atual=sr, data_publicacao=pub))
        linhas.append(dict(
            serie='renda',
            mes_referencia=mes_ref,
            data_publicacao=pub,
            valor=str(renda),
            unidade='R$ (base da edição)',
            renda_variacao_12m_pct='' if variacao is None else str(variacao),
            data_disponibilidade_valor=pub,
            data_disponibilidade_renda_variacao=pub if variacao is not None else '',
            data_coleta=data_coleta,
            vintage_verificada='1',
            revisado='0',
            data_estimada='0',
            erro_conhecido='0',
            tipo_data=origem,
            fonte_codigo='IBGE_PNADC_MENSAL_QUADRO',
            fonte_arquivo=arq_quadro or arq_fasc,
            fonte_url=fontes.get(arq_quadro, url_fasc),
            observacao=obs_renda,
        ))

    csv_gravar(saida / 'indicadores.csv', CAMPOS, linhas)
    csv_gravar(saida / 'economia/comparacao_sidra_primeira_divulgacao.csv',
               ('serie', 'mes_referencia', 'primeira_divulgacao', 'sidra_atual', 'data_publicacao'),
               revisoes_pnad)

    # Resumo em texto
    por_serie = {}
    for l in linhas:
        s = l['serie']
        por_serie.setdefault(s, []).append(l)
    resumo = [
        '=== RELATÓRIO DE INDICADORES SOCIOECONÔMICOS ===',
        f'Data da coleta em cache: {data_coleta}',
        f'Total de registros em dados_autoo/indicadores.csv: {len(linhas)}',
    ]
    for s in ('juros', 'desocupacao', 'renda'):
        itens = por_serie[s]
        vint_ok = sum(1 for x in itens if x['vintage_verificada'] == '1')
        rev = sum(1 for x in itens if x['revisado'] == '1')
        resumo.append(
            f'- {s}: {len(itens)} meses ({itens[0]["mes_referencia"]} a {itens[-1]["mes_referencia"]}) | '
            f'publicações {itens[0]["data_publicacao"]} a {itens[-1]["data_publicacao"]} | '
            f'vintage_verificada=1: {vint_ok} | revisado=1: {rev}'
        )
    renda_sem_var = [x['mes_referencia'] for x in por_serie['renda'] if not x['renda_variacao_12m_pct']]
    resumo.append(f'- renda sem variação 12m: {renda_sem_var or "nenhum"}')
    resumo.append(
        '- Filtro recomendado (cronologia estrita): usar registros com erro_conhecido==0, '
        'vintage_verificada==1 (ou data_disponibilidade_valor<=data_corte) e, para renda, usar renda_variacao_12m_pct '
        'para não misturar bases de preços de edições diferentes.'
    )
    (saida / 'economia/relatorio_indicadores.txt').write_text('\n'.join(resumo) + '\n', encoding='utf-8')
    print('\n'.join(resumo))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raiz', type=Path, default=RAIZ)
    args = parser.parse_args()
    construir(args.raiz)


if __name__ == '__main__':
    main()
