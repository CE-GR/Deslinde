"""Recuento de alteraciones por muestra, con grupos de genes explícitos.

El lector exige encabezados, leyenda, tamaño de cohorte y comprobación de
las columnas «All genes». Nunca convierte un blanco arbitrario en negativo.
"""
import re

import pandas as pd

from engine.verification.measurements import Component, YES, NO, OPEN


def _center(word):
    return (word['x0'] + word['x1']) / 2


def pathway_pdf_table(page):
    text = page.extract_text() or ''
    title = re.search(r'(?m)^Table\s+\d+\.\s+[^\n]*pathways[^\n]*$', text, re.I)
    cohort = re.search(r'Fraction of affected tumors in (\d+) ([A-Za-z]+) Screen samples', text)
    legend = re.search(r'Mut, mutated; Amp, amplified; Del, deleted; Alt, altered', text)
    if not (title and cohort and legend):
        return None
    words = page.extract_words()
    rules = []
    for edge in sorted(page.edges, key=lambda e: e['top']):
        if edge.get('orientation') == 'h' and edge['x1']-edge['x0'] > page.width*.65:
            if not rules or edge['top']-rules[-1] > 2:
                rules.append(edge['top'])
    if len(rules) != 3:
        return None
    top, bottom, end = rules
    header = [w for w in words if w['bottom'] < top]
    groups = []
    for word in header:
        if word['text'].lower() != 'pathway':
            continue
        names = [w for w in header if abs(w['top']-word['top']) < 1 and w['x1'] < word['x0']]
        if not names:
            return None
        name = max(names, key=lambda w: w['x1'])
        brackets = [e for e in page.edges if e.get('orientation') == 'h'
                    and word['bottom'] <= e['top'] <= word['bottom']+5
                    and e['x0'] <= name['x0'] and e['x1'] >= word['x1']]
        if not brackets:
            return None
        bracket = min(brackets, key=lambda e: e['top'])
        groups.append((name['text'], bracket['x0'], bracket['x1'], bracket['top']))
    groups.sort(key=lambda g: g[1])
    if len(groups) < 2 or len({g[0] for g in groups}) != len(groups):
        return None
    columns, centers, grouping = ['Tumor sample'], [], {}
    id_header = [w for w in header if w['text'] in ('Tumor', 'sample') and w['x1'] < groups[0][1]]
    if len(id_header) != 2:
        return None
    centers.append((min(w['x0'] for w in id_header)+max(w['x1'] for w in id_header))/2)
    for name, left, right, header_top in groups:
        ws = [w for w in header if left <= _center(w) <= right and w['top'] > header_top]
        all_words = [w for w in ws if w['text'] == 'All']
        gene_words = [w for w in ws if w['text'] == 'genes']
        symbols = [w for w in ws if re.fullmatch(r'[A-Z][A-Z0-9]+', w['text'])]
        if len(all_words) != 1 or len(gene_words) != 1 or not symbols or len(ws) != len(symbols)+2:
            return None
        if abs(_center(all_words[0])-_center(gene_words[0])) > 2:
            return None
        for w in sorted(symbols, key=_center) + all_words:
            label = name+'::'+('All genes' if w['text']=='All' else w['text'])
            columns.append(label); centers.append(_center(w)); grouping[label] = name
    if centers != sorted(centers) or len(set(columns)) != len(columns):
        return None
    limits = [-float('inf'), *[(a+b)/2 for a,b in zip(centers,centers[1:])], float('inf')]
    body = [w for w in words if top < w['top'] and w['bottom'] < bottom+1]
    ids = sorted([w for w in body if _center(w) < limits[1]], key=lambda w:w['top'])
    if len(ids) != int(cohort[1]) or len({w['text'] for w in ids}) != len(ids):
        return None
    if any(not re.fullmatch(r'[A-Za-z][\w-]*\d[\w-]*', w['text']) for w in ids):
        return None
    rows = [[w['text']]+['']*(len(columns)-1) for w in ids]
    for w in body:
        matches = [i for i, ident in enumerate(ids) if abs(ident['top']-w['top']) < 1.5]
        if len(matches) != 1:
            return None
        col = next(i for i in range(len(centers)) if limits[i] <= _center(w) < limits[i+1])
        if col == 0:
            continue
        if w['text'] not in ('Mut','Amp','Del','Alt') or rows[matches[0]][col]:
            return None
        rows[matches[0]][col] = w['text']
    df = pd.DataFrame(rows, columns=columns)
    # Every populated gene must agree with the per-sample aggregate. Together
    # with the explicit cohort size and marginal totals this guards alignment.
    for name, *_ in groups:
        genes = [c for c in columns if grouping.get(c)==name and not c.endswith('::All genes')]
        aggregate = name+'::All genes'
        if not df[genes].isin(['','Mut','Amp','Del']).all().all() or not df[aggregate].isin(['','Alt']).all():
            return None
        if not df[genes].ne('').any(axis=1).equals(df[aggregate].eq('Alt')):
            return None
    for j, c in enumerate(columns[1:], 1):
        marginal = [w for w in words if bottom < w['top'] < end and limits[j] <= _center(w) < limits[j+1]
                    and re.fullmatch(r'0?\.\d+|1(?:\.0+)?', w['text'])]
        if len(marginal) != 1:
            return None
        raw = marginal[0]['text']
        tolerance = .5 * 10**-len(raw.partition('.')[2])
        if abs(float(raw)-df[c].ne('').mean()) > tolerance+1e-9:
            return None
    return title.group()+'\n'+cohort.group(), columns, rows, grouping


def pathway_counts(table):
    """Count patient-level ORs; two altered genes are one affected patient."""
    df = table.df
    cohort = re.search(r'Fraction of affected tumors in (\d+) ([A-Za-z]+) Screen samples', table.title_note)
    if not cohort or 'Tumor sample' not in df or df['Tumor sample'].isna().any() or df['Tumor sample'].astype(str).str.strip().eq('').any() or df['Tumor sample'].duplicated().any() or len(df) != int(cohort[1]):
        return None
    result = {}
    for group in dict.fromkeys(table.column_groups.values()):
        genes = [c for c in df if table.column_groups.get(c)==group and not c.endswith('::All genes')]
        aggregate = group+'::All genes'
        if not genes or aggregate not in df or not df[genes].isin(['','Mut','Amp','Del']).all().all() or not df[aggregate].isin(['','Alt']).all():
            return None
        count = df[genes].ne('').sum(axis=1)
        if not count.gt(0).equals(df[aggregate].eq('Alt')):
            return None
        result[group] = {'genes':[c.split('::',1)[1] for c in genes], 'n':len(df),
                         'affected':int(count.gt(0).sum()),
                         'samples':df.loc[count.gt(0),'Tumor sample'].tolist(),
                         'multiple':df.loc[count.gt(1),'Tumor sample'].tolist()}
    return result or None


def pathway_components(text, bundle, source, page_number):
    match = re.match(r'These alterations affected (?P<scope>each of these pathways|pathways) in a majority of tumors \((?P<rates>[^)]+), respectively\)', text)
    if not match:
        return None
    raw = re.findall(r'(\d+(?:\.\d+)?)%', match['rates'])
    pending = lambda msg: [Component('Alteraciones por vía', OPEN, msg, [source])]
    context = ' '.join(bundle.main_pdf.full_text.split())
    # The extractor may remove a journal footer from the end of a sentence.
    # Bind the complete quantitative clause literally, uniquely and on the
    # cited page, rather than requiring an editorial footer to survive.
    anchor = match.group()
    position = context.find(anchor)
    pages = getattr(bundle.main_pdf,'pages',None)
    source_pages = [p for p in pages if p.page==page_number] if pages is not None else []
    if context.count(anchor) != 1 or (pages is not None and (len(source_pages)!=1 or ' '.join(source_pages[0].text.split()).count(anchor)!=1)):
        return pending('No se pudo ligar el pasaje a su contexto original.')
    before = context[max(0,position-1100):position]
    after = context[position:position+len(text)+300]
    names = re.findall(r'([A-Z][A-Z0-9/]+) pathway\s*\(([^)]+)\)', before)
    refs = set(re.findall(r'\bTable\s+(\d+)\b', after))
    if len(names) != len(raw) or len(refs) != 1:
        return pending('Falta la enumeración inequívoca de vías/genes y su referencia a tabla.')
    candidates = [t for t in bundle.tables if '(pathway records)' in t.sheet_or_object
                  and re.match(r'Table\s+'+next(iter(refs))+r'\.',t.title_note)]
    if len(candidates) != 1:
        return pending('No se recuperó una matriz única con la cohorte completa y el resumen de cada vía.')
    table = candidates[0]; counts = pathway_counts(table)
    if counts is None:
        return pending('La matriz presenta filas incompletas, duplicadas o agregados incompatibles.')
    mapping = []
    for name, members in names:
        symbols = set(re.findall(r'\b[A-Z][A-Z0-9]+\b', members))
        keys = [k for k,v in counts.items() if k in name.split('/') and set(v['genes'])==symbols]
        if len(keys) != 1:
            return pending('La lista de genes del pasaje no identifica exactamente una vía de la tabla.')
        mapping.append(keys[0])
    if len(set(mapping)) != len(mapping) or set(mapping) != set(counts):
        return pending('La enumeración no cubre exactamente las vías de la tabla.')
    cite = bundle.registry.register_citation(table.rel_path,table.locator_string)
    parts = []
    for key, value in zip(mapping,raw):
        stats = counts[key]; n,k = stats['n'],stats['affected']; pct = 100*k/n
        tolerance = .5*10**-len(value.partition('.')[2])
        parts.append(Component('Tumores con alteración · '+key, YES if abs(pct-float(value)) <= tolerance+1e-9 else NO,
                               f'{k}/{n} = {pct:.6f}%. OR por paciente sobre {stats["genes"]}; pacientes={stats["samples"]}. Cohorte completa de la matriz; no se cuentan genes como pacientes.',[cite]))
    below = [f'{k}: {v["affected"]}/{v["n"]}' for k,v in counts.items() if 2*v['affected'] <= v['n']]
    explicit_each = match['scope']=='each of these pathways'
    majority_state = NO if below and explicit_each else OPEN if below else YES
    detail = 'Mayoría estricta exige más de la mitad. '
    if below:
        detail += 'No la supera '+', '.join(below)+'. '
        detail += ('El pasaje cuantifica explícitamente «each of these pathways»; ese alcance queda contradicho.' if explicit_each else
                   '«Respectively» permite vincular las cifras, pero no elimina la ambigüedad de si «mayoría» se refiere a cada vía o al conjunto de tumores con vías alteradas. Se señala para revisión, sin convertir esa interpretación en contradicción automática.')
    else:
        detail += 'Todas las vías superan la mitad.'
    parts.append(Component('Alcance de «mayoría»',majority_state,detail,[cite,source]))
    if re.search(r'in all cases but one, mutations within each tumor affected only a single',text):
        exceptions = sorted(set(s for v in counts.values() for s in v['multiple']))
        parts.append(Component('Excepciones a un solo gen alterado por vía', YES if len(exceptions)==1 else NO,
                               f'{len(exceptions)} tumores con más de un gen alterado en la misma vía: {exceptions}. '
                               'Recuento descriptivo; no reproduce la prueba de exclusión mutua.',[cite]))
    complete = bool(re.search(r'mutually exclusive manner\s*\(P\s*<', text))
    parts.append(Component('Alcance inferencial y continuación del pasaje', OPEN,
                           ('La continuación de la afirmación incluye la prueba de exclusión mutua. ' if complete else
                            'El lector no ha ligado una prueba completa de exclusión mutua al pasaje. ') +
                           'El recuento descriptivo no reproduce su valor P: falta un modelo nulo explícito y ejecutable para este contraste.',[source,cite]))
    return parts
