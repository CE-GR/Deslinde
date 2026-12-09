"""Tablas de pacientes sin divisiones verticales: geometría, no transcripción."""
from collections import Counter
import re
import statistics


def clinical_pdf_table(page):
    text = page.extract_text() or ""
    title = re.search(r"(?m)^Table\s+\d+\.\s+.*patients.*$", text, re.I)
    if not title or not re.search(r"Patient\s+ID", text) or not re.search(r"Patient\s+age", text):
        return None
    # Long horizontal rules define header/body/footer boundaries. Reject pages
    # without those explicit boundaries; do not guess rows out of narrative.
    rules = []
    for e in sorted(page.edges, key=lambda e:e['top']):
        if e.get('orientation') == 'h' and e['x1']-e['x0'] > page.width*.6:
            if not rules or e['top']-rules[-1] > 2:
                rules.append(e['top'])
    if len(rules) < 3:
        return None
    words = page.extract_words()
    body = [w for w in words if rules[0]+2 < w['top'] < rules[1]-2]
    lines = []
    for w in sorted(body, key=lambda w:(w['top'],w['x0'])):
        if not lines or abs(w['top']-lines[-1][0]['top']) > 2:
            lines.append([w])
        else:
            lines[-1].append(w)
    lines = [sorted(line,key=lambda w:w['x0']) for line in lines]
    if len(lines) < 3:
        return None
    count = Counter(len(row) for row in lines).most_common(1)[0][0]
    if count < 4 or any(len(row) != count for row in lines):
        return None
    centers = [statistics.median((row[j]['x0']+row[j]['x1'])/2 for row in lines) for j in range(count)]
    limits = [-float('inf'), *[(a+b)/2 for a,b in zip(centers,centers[1:])],float('inf')]
    headers = [[] for _ in centers]
    title_bottom = max(w['bottom'] for w in words if w['text'] in ('Table',))
    for w in words:
        if title_bottom+3 < w['top'] < rules[0]:
            center = (w['x0']+w['x1'])/2
            j = next(i for i in range(count) if limits[i] <= center < limits[i+1])
            headers[j].append(w)
    columns = [' '.join(w['text'] for w in sorted(ws,key=lambda w:(round(w['top']/2),w['x0']))) for ws in headers]
    rows = [[w['text'] for w in row] for row in lines]
    if any(not c for c in columns) or len(set(columns)) != len(columns):
        return None
    if len({r[0] for r in rows}) != len(rows) or not all(re.search(r"\d",r[0]) for r in rows):
        return None
    return title.group(), columns, rows
