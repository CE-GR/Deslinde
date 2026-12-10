"""Auditoría acotada de afirmaciones negativas en registros de alteraciones.

La ausencia de filas en una selección de muestras no prueba ausencia en el
estudio completo. Se conserva ese límite incluso cuando el recuento da cero.
"""
import re

import pandas as pd

from engine.verification.measurements import Component, YES, OPEN


def absence_components(text, bundle, source):
    match = re.fullmatch(r'None of the other ([A-Z]+) genes were found to be genetically altered in our analysis\.',text)
    if not match:
        return None
    family = match[1]
    pending = lambda msg: [Component('Cobertura del hallazgo negativo',OPEN,msg,[source])]
    full = ' '.join(bundle.main_pdf.full_text.split())
    position = full.find(text)
    before = full[max(0,position-1000):position] if position >= 0 else ''
    mentioned = set(re.findall(r'\b'+family+r'\d+[A-Z]*\b',before))
    alterations = [t for t in bundle.tables if {'Gene','Type','Sample','Screen','WTNuc','Context','MutNuc'} <= set(t.df)]
    sample_tables = [t for t in bundle.tables if {'Gene','Screen','NrSamp'} <= set(t.df)]
    if len(mentioned) != 1 or len(alterations) != 1 or len(sample_tables) != 1:
        return pending('Falta identificar el gen excluido, el registro de alteraciones o su cobertura de muestras.')
    excluded = mentioned.pop(); events = alterations[0]; coverage = sample_tables[0]
    if events.rel_path != coverage.rel_path:
        return pending('El registro de alteraciones y el de cobertura proceden de archivos distintos.')
    data = events.df.copy(); cover = coverage.df.copy()
    for df in (data,cover):
        if df[['Gene','Screen']].isna().any().any() or df.Screen.astype(str).str.strip().eq('').any():
            return pending('Hay identificadores o cohortes ausentes.')
        # The repository uses SYMBOL@@identifier. Retain the original ID in
        # citations; normalize only a strictly recognized string structure.
        names = df['Gene'].astype(str).str.strip().str.extract(r'^([^@\s]+)(?:@@\d+)?$',expand=False)
        if names.isna().any():
            return pending('Hay identificadores de genes cuyo formato no se pudo interpretar.')
        df['symbol'] = names
    family_cover = cover[cover.symbol.str.fullmatch(family+r'\d+[A-Z]*') & cover.symbol.ne(excluded)].copy()
    family_cover['NrSamp'] = pd.to_numeric(family_cover.NrSamp,errors='coerce')
    if family_cover.empty or family_cover.NrSamp.isna().any() or (family_cover.NrSamp<0).any() or (family_cover.NrSamp%1!=0).any() or family_cover.duplicated(['symbol','Screen']).any():
        return pending('Cobertura de los genes ausente, duplicada o inválida.')
    if data[['Type','Sample']].isna().any().any() or data.Sample.astype(str).str.strip().eq('').any() or not data.Type.isin(['Mut','Amp','Del']).all():
        return pending('Tipos de alteración o identificadores de muestras incompletos.')
    positive = family_cover[family_cover.NrSamp>0]
    if positive.empty or not set(positive.Screen) <= set(data.Screen):
        return pending('No hay una pantalla con cobertura positiva y registros correspondientes.')
    reports=[]
    for _,row in positive.iterrows():
        observed=data[(data.symbol==row.symbol)&(data.Screen==row.Screen)]
        if observed.Sample.nunique() > row.NrSamp:
            return pending('El número de muestras alteradas supera la cobertura declarada.')
        reports.append({'gene':row.symbol,'screen':str(row.Screen),'covered_samples':int(row.NrSamp),
                        'alteration_rows':len(observed),'affected_samples':observed.Sample.nunique()})
    citations=[bundle.registry.register_citation(t.rel_path,t.locator_string) for t in (events,coverage)]
    present_screens=sorted(set(positive.Screen))
    unmeasured=family_cover[family_cover.NrSamp.eq(0)][['symbol','Screen']].to_dict('records')
    detail=f'Gen excluido por el contexto: {excluded}. Recuento por identificador y pantalla: {reports}. '
    detail+=f'Pantallas con cobertura positiva: {present_screens}; sin cobertura: {unmeasured}. '
    detail+='Un cero solo describe los registros suministrados; no confirma toda la familia biológica ni toda la cohorte del artículo.'
    # A nonzero subset is not a verified part of a negative claim. Its scope
    # still needs adjudication; do not report an unrelated calculation as YES.
    subset_verdict = YES if all(r['affected_samples']==0 for r in reports) else OPEN
    return [Component('Recuento acotado de alteraciones por gen y pantalla',subset_verdict,detail,citations),
            Component('Cobertura del hallazgo negativo',OPEN,
                      'La afirmación abarca «our analysis». Falta demostrar que el archivo cubre todos los genes, muestras, pantallas y tipos de alteración del estudio. Los ceros de una selección no bastan para verificarla.',citations+[source])]
