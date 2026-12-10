"""Checks scoped to corrections physically included in the submitted folder.

These checks establish local documentary/arithmetic consistency, never reproduce
the original experiment or change a scientific claim's verdict. No network use.
"""
import re
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter


def normalized(text):
    return re.sub(r'\s+', ' ', text).strip().replace('−', '-').replace('–', '-')


def check_local_corrections(bundle):
    records = []
    for pdf in bundle.supplement_pdfs:
        if not pdf.is_correction:
            continue
        for page in pdf.pages:
            text = normalized(page.text)
            correction_cite = bundle.registry.register_citation(pdf.rel_path, f'p.{page.page}')
            # The locus and replacement value come from this local correction.
            match = re.search(r'data for (rs\d+),? the value under Published P Value should read\s+([\d.]+[×x]10-\d+)', text, re.I)
            if match:
                locus, expected = match.groups()
                observations = []
                for source_page in (bundle.main_pdf.pages if bundle.main_pdf else []):
                    source = normalized(source_page.text)
                    # Multi-level PDF headers may interleave adjacent columns.
                    # Still require the published-P header before the unique row.
                    header = re.search(r'Published(?:\s+[A-Za-z]+){0,8}\s+P Value', source, re.I)
                    if not header or header.start() > source.find(locus):
                        continue
                    for row in re.finditer(r'\b'+re.escape(locus)+r'\b(.*?)(?=\brs\d+\b|$)', source):
                        values = re.findall(r'[\d.]+[×x]10-\d+', row.group(1))
                        observations.append((values, bundle.registry.register_citation(bundle.main_pdf.rel_path, f'p.{source_page.page}')))
                consistent = len(observations) == 1 and observations[0][0] == [expected]
                records.append({'kind':'published_value','status':'local_value_matches_correction' if consistent else 'requires_editorial_review',
                    'detail':f'{locus}: la corrección local pide Published P Value = {expected}. '+
                             ('La única fila localizada bajo ese encabezado contiene ese valor; la actualización numérica es compatible con el PDF local. No se reproduce el valor P ni se verifica la figura.' if consistent else
                              'No se pudo establecer una correspondencia única con el valor corregido; no se emite contradicción científica.'),
                    'citations':[correction_cite,*[x[1] for x in observations]], 'expected_value':expected,
                    'observed_values':[x[0] for x in observations], 'changes_claim_verdict':False})
            # Restrict the fold-change check to the table, sheets and columns
            # explicitly named in the correction; do not generalize to all blocks.
            table_match = re.search(r'In Supplementary Table (\d+), for the worksheets labelled (.*?)the column labels',text,re.I)
            columns_match = re.search(r'columns ([A-Z]+) and ([A-Z]+) in each worksheet',text)
            if not table_match or not columns_match or 'reversed' not in text.lower():
                continue
            labels = re.findall(r'[‘\'\"]([^’\'\"]+)[’\'\"]',table_match.group(2))
            if not labels or len(set(labels)) != len(labels):
                continue
            def index(letter):
                result=0
                for c in letter:result=result*26+ord(c)-64
                return result-1
            first,second = map(index, columns_match.groups())
            for label in labels:
                tables=[t for t in bundle.tables if t.source_kind in ('xlsx','xls') and t.sheet_or_object == label and
                    re.search(r'table[_ -]*0*'+table_match.group(1)+r'(?!\d)',t.rel_path,re.I)]
                result={'kind':'column_labels','sheet':label,'status':'requires_editorial_review','citations':[correction_cite],
                        'changes_claim_verdict':False, 'detail':f'{label}: no hay una tabla inequívoca con las columnas y el bloque FC requeridos.'}
                if len(tables)==1 and second==first+1 and tables[0].df.shape[1]>second+1:
                    t=tables[0];names=[re.sub(r'__\d+$','',str(c)) for c in t.df.columns]
                    result['citations'].append(bundle.registry.register_citation(t.rel_path,f'#{label}!{columns_match[1]}{t.header_line}:{get_column_letter(second+2)}{t.header_line+len(t.df)}'))
                    if set(names[first:second+1])=={'early.pathology.mean','late.pathology.mean'} and 'fc' in names[second+1].lower():
                        data=t.df.iloc[:,[first,second,second+1]].apply(pd.to_numeric,errors='coerce')
                        finite=np.isfinite(data.to_numpy()).all(axis=1)
                        valid=finite & (data.iloc[:,0]>0) & (data.iloc[:,1]>0)
                        rows=data.loc[valid]
                        late=0 if names[first]=='late.pathology.mean' else 1
                        agrees=np.abs(np.log2(rows.iloc[:,late]/rows.iloc[:,1-late])-rows.iloc[:,2])<=.01
                        result.update(rows_total=len(data),rows_compared=len(rows),rows_excluded=int((~valid).sum()),rows_matching=int(agrees.sum()),
                                      column_labels=names[first:second+1],tolerance=.01)
                        compatible=len(rows)>=5 and bool(agrees.all())
                        result['status']='local_labels_fc_compatible' if compatible else 'requires_editorial_review'
                        result['detail']=f"{label}: columnas {columns_match[1]}/{columns_match[2]} = {names[first:second+1]}; {int(agrees.sum())}/{len(rows)} filas comparables concuerdan con log2(late/early), tolerancia 0.01; {int((~valid).sum())} filas excluidas (ceros o datos no finitos). Compatibilidad editorial interna, no reproducción del modelo ni de la expresión original."
                records.append(result)
    return records
