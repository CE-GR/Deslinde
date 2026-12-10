"""Cálculos sobre pacientes de tablas PDF con cohortes explícitamente acotadas."""
import re
import pandas as pd
import numpy as np
from engine.verification.measurements import Component, YES, OPEN, NO


def total_mutation_coverage(text, tables, registry, source):
    """Diagnose a positive-only table without treating it as the full cohort.

    This operator never verifies or contradicts a population fraction. A named
    population, gene and explicit positive-table title support navigation and
    row counting only; equivalent cohort coverage still needs demonstration.
    """
    total = re.fullmatch(
        r'In total, (\d+) of (\d+) ([A-Za-z][A-Za-z -]{0,40}?) '
        r'\(([\d.]+)%\) analyzed had alterations in ([A-Z][A-Z0-9]+)\.', text)
    if total is None:
        return None
    k, n, population, pct, symbol = total.groups()
    population = population.casefold().rstrip('s')
    eligible = [t for t in tables if t.source_kind == 'pdf_table'
                and re.search(rf'\b{re.escape(population)}s?\b', t.title_note, re.I)
                and re.search(rf'patients with {re.escape(symbol)} mutations\b', t.title_note, re.I)
                and 'Patient ID' in t.df]
    if len(eligible) != 1:
        return None
    table = eligible[0]
    cite = registry.register_citation(table.rel_path, table.locator_string)
    ids = table.df['Patient ID']
    if ids.empty or ids.isna().any() or ids.astype(str).str.strip().eq('').any() or ids.duplicated().any():
        return [Component('Cobertura del recuento total', OPEN,
                          'La tabla candidata tiene identificadores de paciente ausentes o repetidos; no se certifica su recuento.', [source, cite])]
    return [Component('Cobertura del recuento total', OPEN,
                      f'El pasaje declara {k}/{n} ({pct}%). La tabla «{table.title_note}» contiene '
                      f'{len(ids)} identificadores únicos de pacientes con {symbol} mutado: {ids.astype(str).tolist()}. '
                      'Su título describe solo pacientes positivos. No se ha demostrado que cubra toda la población del pasaje '
                      'ni se han ligado los registros del denominador. El recuento de esta tabla no valida ni contradice '
                      'el total declarado, incluso si las cifras coincidieran. Hace falta ligar las cohortes y su cobertura.', [source, cite])]


def km_from_table(table, pages):
    """Reconstruct censoring only when the table footnote explicitly lists it."""
    match=re.match(r'p\.(\d+)\b',table.locator_string)
    page=next((p for p in pages if match and p.page==int(match[1])),None)
    if page is None:
        return None
    note=' '.join(page.text.split())
    alive=re.search(r'patients? (.*?) were alive at last contact',note,re.I)
    if not alive or not re.search(r'date of death or last patient contact',note,re.I):
        return None
    # Start at the last occurrence, avoiding an earlier sentence containing patients.
    raw_ids=re.split(r'\bpatients?\s+',alive[1],flags=re.I)[-1]
    censored=set(re.split(r'\s*(?:,|\band\b)\s*',raw_ids))
    ids=set(table.df['Patient ID'].astype(str))
    if not censored or not censored <= ids or len(ids)!=len(table.df):
        return None
    columns=[c for c in table.df if re.fullmatch(r'Overall survival \(years\)[*#^&]?',c)]
    if len(columns)!=1:
        return None
    raw=table.df[columns[0]].astype(str)
    times=pd.to_numeric(raw,errors='coerce')
    if (times.isna() & ~raw.str.casefold().eq('unknown')).any() or (times.dropna()<0).any():
        return None
    data=table.df.loc[times.notna(),['Patient ID']].copy()
    data['time']=times.dropna()
    data['event']=~data['Patient ID'].isin(censored)
    if data.empty or not np.isfinite(data['time']).all() or not censored <= set(data['Patient ID']):
        return None
    survival=1.;curve=[];median=None
    for time in sorted(data['time'].unique()):
        at_risk=int(data['time'].ge(time).sum())
        deaths=int((data['time'].eq(time)&data['event']).sum())
        survival*=1-deaths/at_risk
        curve.append({'time':float(time),'at_risk':at_risk,'events':deaths,'survival':survival})
        if median is None and survival<=.5:median=float(time)
    return {'median':median,'n':len(data),'censored':sorted(censored),'unknown_followup':int(times.isna().sum()),'curve':curve}


def patient_components(text, tables, registry, source, pages=()):
    coverage = total_mutation_coverage(text, tables, registry, source)
    if coverage is not None:
        return coverage
    age = re.search(r"mean age of ([\d.]+) years for ([A-Z][A-Z0-9]+)-mutated patients", text)
    younger = re.search(r"patients under (\d+) years of age.*?\((\d+) of (\d+)\) had mutations in ([A-Z][A-Z0-9]+)", text, re.I)
    gene = re.search(r"mutations in ([A-Z][A-Z0-9]+) were found",text)
    comparison = re.search(r"mutations in (\d+) of (\d+) secondary GBM patients",text)
    survival=re.search(r'patients with ([A-Z][A-Z0-9]+) mutations.*?median overall survival of ([\d.]+) years',text)
    if not (age or younger or (gene and comparison) or survival):
        return None
    symbol = age[2] if age else younger[4].upper() if younger else survival[1] if survival else gene[1]
    eligible = [t for t in tables if t.source_kind == 'pdf_table' and
                re.search(rf"patients with {re.escape(symbol)} mutations\b", t.title_note, re.I)
                and 'Patient ID' in t.df]
    if len(eligible) != 1:
        return None
    table = eligible[0]
    cite = registry.register_citation(table.rel_path, table.locator_string)
    pending = Component("Comparación completa de cohortes", OPEN,
                        "La tabla contiene solo pacientes con la mutación. Faltan los registros individuales del grupo comparador y la especificación completa de la prueba.", [cite,source])
    if re.search(r"\b(?:not|never|women|men|females?|males?|adjusted|weighted)\b", text, re.I):
        return [pending]
    if survival:
        km=km_from_table(table,pages)
        if km is None or km['median'] is None:
            return [pending]
        tolerance=.5*10**-len(survival[2].partition('.')[2])
        state=YES if abs(float(survival[2])-km['median'])<=tolerance else NO
        part=Component('Supervivencia mediana Kaplan–Meier · pacientes mutados',state,
                       f"Mediana={km['median']:g} años, n={km['n']}; censurados explícitos={km['censored']}; seguimiento desconocido excluido={km['unknown_followup']}. Curva: {km['curve']}. La censura procede de la nota de la tabla; no se reconstruye el grupo sin mutación ni el contraste log-rank.",[cite])
        return [part,pending]
    ages = [c for c in table.df if re.fullmatch(r"Patient age \(years\)[*#^&]?",c)]
    if len(ages) != 1 or table.df['Patient ID'].duplicated().any():
        return [pending]
    values = pd.to_numeric(table.df[ages[0]],errors='coerce')
    if values.isna().any() or not values.between(0,120).all():
        return [pending]
    if age:
        tolerance=.5*10**-len(age[1].partition('.')[2])
        part = Component("Edad media · pacientes mutados tabulados", YES if abs(float(age[1])-values.mean()) <= tolerance else NO,
                         f"Media de {len(values)} edades individuales de la tabla: suma={values.sum():g}, media={values.mean():.4f} años. No se reconstruye el grupo sin mutación.",[cite])
        return [part,pending]
    if younger:
        n=int((values<float(younger[1])).sum())
        return [Component("Pacientes mutados bajo el umbral de edad · tabla", YES if n==int(younger[2]) else NO,
                          f"{n} de {len(values)} pacientes tabulados tienen edad < {younger[1]}; no se valida el denominador general {younger[3]}.",[cite]),pending]
    cols=[c for c in table.df if c.startswith('Secondary ')]
    if len(cols)!=1:
        return [pending]
    statuses=table.df[cols[0]].astype(str).str.lower()
    n=int(statuses.eq('yes').sum())
    return [Component("Pacientes mutados con enfermedad secundaria documentada",YES if n==int(comparison[1]) else OPEN,
                      f"{n} registros Yes; {statuses.eq('unknown').sum()} Unknown. Unknown no se convierte en No. No se valida la frecuencia en el grupo comparador.",[cite]),pending]
