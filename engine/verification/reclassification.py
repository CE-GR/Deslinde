"""Reproduce NRI categórico desde matrices de transición, no desde el NRI impreso.

Las filas son el modelo anterior y las columnas el nuevo. Se conservan los
márgenes y la unidad de observación para evitar intercambiar denominadores.
No reconstruye predicciones, ajuste del modelo ni inferencia con medidas repetidas.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from engine.verification.measurements import Component, YES, OPEN


RISK = r'(?:\d+(?:\.\d+)?\s+to\s+<\d+(?:\.\d+)?%|[≥]\d+(?:\.\d+)?%)'
FIELDS = ['Model', 'Outcome', 'Old category', 'New category', 'Count',
          'Row total', 'Column total', 'Group total', 'Reported NRI', 'Reported P']


def _bins(labels):
    bounds = []
    for label in labels:
        match = re.fullmatch(r'(\d+(?:\.\d+)?) to <(\d+(?:\.\d+)?)%', label)
        if match:
            bounds.append((float(match[1]), float(match[2])))
        elif re.fullmatch(r'≥\d+(?:\.\d+)?%', label):
            bounds.append((float(label[1:-1]), 100.0))
        else:
            return False
    return (2 <= len(bounds) <= 6 and len(set(labels)) == len(labels)
            and bounds[0][0] == 0 and labels[-1].startswith('≥')
            and all(0 <= a < b <= 100 for a, b in bounds)
            and all(a[1] == b[0] for a, b in zip(bounds, bounds[1:])))


def _counts(raw, expected):
    pattern = r'(\d+)(?:\s*\(\d+(?:\.\d+)?\))?'
    matches = list(re.finditer(pattern, raw))
    if len(matches) != expected or re.sub(pattern, '', raw).strip():
        return None
    # Decimal, negative or concatenated counts must never be repaired into ints.
    if any(raw[a.end():b.start()] == '' for a, b in zip(matches, matches[1:])):
        return None
    return [int(m[1]) for m in matches]


def reclassification_pdf_table(page):
    text = page.extract_text() or ''
    lines = [' '.join(line.split()) for line in text.splitlines()]
    title = re.search(r'(?m)^Table\s+\d+\.\s+Reclassification of Risk[^\n]*', text, re.I)
    header = re.search(r'(?m)^Model without (.+?) Model with (.+?)$', text)
    if not title or not header or header[1] != header[2]:
        return None
    # The layout must explicitly put the old model at the left of the new model.
    header_words = [w for w in page.extract_words() if w['text'] in ('without', 'with')]
    if not any(a['x1'] < b['x0'] and abs(a['top']-b['top']) < 2
               for a in header_words if a['text']=='without'
               for b in header_words if b['text']=='with'):
        return None
    header_lines = [line for line in lines if re.fullmatch(RISK+r'(?:\s+'+RISK+r')+ Total at', line)]
    if len(header_lines) != 1:
        return None
    labels = re.findall(RISK, header_lines[0])
    if not _bins(labels):
        return None
    n = len(labels)
    models = []; current = None; group = None; disease = None
    for line in lines:
        if re.match(r'^Model \d+:', line):
            if any(m['name'] == line for m in models):
                return None
            current = {'name': line, 'groups': {}, 'nri': None, 'p': None}
            models.append(current); group = None
        elif current is not None:
            outcome = re.fullmatch(r'Subjects in whom (.+?) (developed|did not develop)', line)
            if outcome:
                if disease is not None and disease != outcome[1]:
                    return None
                disease = outcome[1]
                key = 'event' if outcome[2]=='developed' else 'nonevent'
                if key in current['groups']:
                    return None
                group = {'rows': [], 'margins': None}
                current['groups'][key] = group
            elif re.match(RISK+r' risk\b', line):
                match = re.fullmatch('('+RISK+r') risk (.+)', line)
                if group is None or match is None or group['margins'] is not None:
                    return None
                cells = _counts(match[2], n+1)
                if cells is None or len(group['rows']) >= n or match[1] != labels[len(group['rows'])]:
                    return None
                group['rows'].append(cells)
            elif line.startswith('Total no.'):
                if group is None or group['margins'] is not None:
                    return None
                group['margins'] = _counts(line[len('Total no.'):].strip(), n+1)
            elif line.startswith('Net reclassification improvement'):
                match = re.fullmatch(r'Net reclassification improvement [—–-] % (-?\d+(?:\.\d+)?)', line)
                if match is None or current['nri'] is not None:
                    return None
                current['nri'] = match[1]
            elif line.startswith('P value'):
                match = re.fullmatch(r'P value (0?\.\d+|1(?:\.0+)?)', line)
                if match is None or current['p'] is not None:
                    return None
                current['p'] = match[1]
    if not models:
        return None
    # This format describes repeated person-examinations explicitly. Other units
    # require their own source binding; do not silently call these unique people.
    cohort = re.search(r'(\d+) cases of '+re.escape(disease or '')+r' among (\d+) person-examinations', text)
    if not cohort:
        return None
    expected_events, expected_total = map(int, cohort.groups())
    rows = []
    for model in models:
        if set(model['groups']) != {'event','nonevent'} or model['nri'] is None or model['p'] is None:
            return None
        for key, group in model['groups'].items():
            if len(group['rows']) != n or group['margins'] is None:
                return None
            matrix = np.array([r[:-1] for r in group['rows']], dtype=np.int64)
            row_totals = np.array([r[-1] for r in group['rows']], dtype=np.int64)
            margins = group['margins']; total = margins[-1]
            if (not np.array_equal(matrix.sum(axis=1), row_totals)
                    or matrix.sum(axis=0).tolist() != margins[:-1]
                    or int(matrix.sum()) != total or total <= 0
                    or total != (expected_events if key=='event' else expected_total-expected_events)):
                return None
            for i in range(n):
                for j in range(n):
                    rows.append([model['name'], key, labels[i], labels[j], int(matrix[i,j]),
                                 int(row_totals[i]), margins[j], total, model['nri'], model['p']])
    note = title.group()+'\n'+header.group()+'\n'+cohort.group()
    return note, FIELDS, rows


def reclassification_counts(table):
    """Revalidate a long-form transition matrix before calculating any statistic."""
    df = table.df
    if list(df.columns) != FIELDS or df.empty or df.isna().any().any():
        return None
    cohort = re.search(r'(\d+) cases of .+? among (\d+) person-examinations', table.title_note)
    if not cohort:
        return None
    expected_events, expected_total = map(int, cohort.groups())
    results = []
    for model, sub in df.groupby('Model', sort=False):
        if set(sub['Outcome']) != {'event', 'nonevent'} or not str(model).strip():
            return None
        labels = list(dict.fromkeys(sub['Old category']))
        if not _bins(labels) or list(dict.fromkeys(sub['New category'])) != labels:
            return None
        counts = {}
        for outcome, rows in sub.groupby('Outcome', sort=False):
            if len(rows) != len(labels)**2 or rows.duplicated(['Old category','New category']).any():
                return None
            numbers = rows[['Count','Row total','Column total','Group total']].apply(pd.to_numeric, errors='coerce')
            values = numbers.to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
                return None
            matrix = rows.assign(Count=numbers['Count']).pivot(index='Old category', columns='New category', values='Count').reindex(index=labels,columns=labels).to_numpy()
            if not np.isfinite(matrix).all():
                return None
            n = int(matrix.sum())
            if n <= 0 or n != (expected_events if outcome=='event' else expected_total-expected_events):
                return None
            for column, axis, totals in [('Old category', 1, 'Row total'), ('New category', 0, 'Column total')]:
                for i, label in enumerate(labels):
                    if not numbers.loc[rows[column].eq(label),totals].eq(matrix.sum(axis=axis)[i]).all():
                        return None
            if not numbers['Group total'].eq(n).all():
                return None
            counts[outcome] = {'up': int(np.triu(matrix, 1).sum()), 'down': int(np.tril(matrix, -1).sum()), 'n': n}
        event, control = counts['event'], counts['nonevent']
        nri = (event['up']-event['down'])/event['n'] + (control['down']-control['up'])/control['n']
        # Historical uncorrected normal approximation, for sensitivity analysis
        # ONLY: it does not establish the dependence/variance model of the study.
        variance = (event['up']+event['down'])/event['n']**2 + (control['up']+control['down'])/control['n']**2
        p_conditional = math.erfc(abs(nri)/math.sqrt(2*variance)) if variance else None
        reported = {}
        for col in ('Reported NRI', 'Reported P'):
            if sub[col].nunique() != 1:
                return None
            raw = str(sub[col].iloc[0])
            if not re.fullmatch(r'-?\d+(?:\.\d+)?', raw) or not math.isfinite(float(raw)):
                return None
            reported[col] = raw
        if not -200 <= float(reported['Reported NRI']) <= 200 or not 0 <= float(reported['Reported P']) <= 1:
            return None
        results.append({'model': model, 'categories': labels, **counts, 'nri_percent': 100*nri,
                        'reported_nri': reported['Reported NRI'], 'reported_p': reported['Reported P'],
                        'p_under_uncorrected_normal_approximation': p_conditional,
                        'unit': 'person-examinations'})
    return results


def reclassification_components(text, bundle, source):
    match = re.fullmatch(r'The (.+?) resulted in the appropriate risk reclassification of, at most, (\d+(?:\.\d+)?)% of the subjects\.', text)
    if not match:
        return None
    term = match[1]
    if re.search(r'\b(?:not|never|no)\b', term, re.I):
        return None
    tables = [t for t in bundle.tables if '(reclassification records)' in t.sheet_or_object
              and re.search(r'Model without '+re.escape(term)+r' Model with '+re.escape(term)+r'\b', t.title_note, re.I)]
    pending = lambda msg: [Component('Reclasificación de riesgo', OPEN, msg, [source])]
    if len(tables) != 1:
        return pending('Falta una matriz inequívoca con/sin el predictor, categorías y desenlaces.')
    table = tables[0]; results = reclassification_counts(table)
    if results is None:
        return pending('La matriz de reclasificación tiene celdas, márgenes o denominadores incompatibles.')
    cite = bundle.registry.register_citation(table.rel_path, table.locator_string)
    parts = []
    for result in results:
        e, c = result['event'], result['nonevent']
        raw = result['reported_nri']; tolerance = .5*10**-len(raw.partition('.')[2])
        state = YES if abs(result['nri_percent']-float(raw)) <= tolerance+1e-9 else OPEN
        parts.append(Component('NRI categórico · '+result['model'], state,
            f"100 × [({e['up']}−{e['down']})/{e['n']} + ({c['down']}−{c['up']})/{c['n']}] = {result['nri_percent']:.8f}%. "
            f"NRI publicado {raw}%. Filas=modelo sin predictor; columnas=con predictor; categorías={result['categories']}. "
            'Cálculo desde las transiciones publicadas, con márgenes comprobados. Unidad: person-examinations; no se reconstruyeron los modelos.'
            + (' El resumen de la tabla discrepa; esto no prueba por sí solo que el límite de la frase sea falso.' if state==OPEN else ''), [cite]))
    maximum = max(r['nri_percent'] for r in results)
    parts.append(Component('Alcance de «at most» y unidad de la afirmación', OPEN,
        f'Máximo NRI recalculado {maximum:.8f}% frente a «at most {match[2]}%». '
        'La precisión del límite no está especificada. NRI suma diferencias de proporciones condicionadas al desenlace; '
        'no es el porcentaje de sujetos únicos correctamente reclasificados. La tabla contiene person-examinations '
        'y no identifica las observaciones repetidas por sujeto. Estos cálculos no verifican la afirmación completa.', [source,cite]))
    return parts
