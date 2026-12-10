"""Cruce de individuos entre tablas, con alcance explícito del complemento.

Estar fuera de una cohorte no demuestra pertenecer a otra. Tampoco una etiqueta
de variante demuestra heterocigosis ni origen somático sin registros pareados.
"""
from collections import Counter
import re

from engine.verification.measurements import Component, YES, OPEN
from engine.verification.pathways import pathway_counts


def normalized_ids(values):
    if values.isna().any():return None
    ids=values.astype(str).str.strip().str.upper()
    if not ids.str.fullmatch(r'[A-Z][A-Z0-9_-]*\d[A-Z0-9_-]*').all() or ids.duplicated().any():return None
    return ids


def variant_partition(patients,cohort):
    """Match by ID, never by row order or desired variant counts."""
    if patients.rel_path!=cohort.rel_path or 'Patient ID' not in patients.df:return None
    known=pathway_counts(cohort)
    scope=re.search(r'Fraction of affected tumors in (\d+) ([A-Za-z]+) Screen samples',cohort.title_note)
    gene=re.search(r'patients with ([A-Z][A-Z0-9]+) mutations\b',patients.title_note)
    cols=[c for c in patients.df if re.search(r'\bAmino acid\b',str(c),re.I)]
    if known is None or scope is None or gene is None or len(cols)!=1:return None
    pids=normalized_ids(patients.df['Patient ID']);cids=normalized_ids(cohort.df['Tumor sample'])
    if pids is None or cids is None:return None
    variants=patients.df[cols[0]].astype('string').str.strip()
    if variants.isna().any() or not variants.str.fullmatch(r'[A-Z]\d+[A-Z]').all():return None
    inside=pids.isin(set(cids));outside=~inside
    if not inside.any() or not outside.any():return None
    def entries(mask):
        return [{'patient':str(p),'variant':str(v)} for p,v in zip(pids[mask],variants[mask])]
    return {'gene':gene[1],'known_screen':scope[2],'known_cohort_n':len(cids),
            'inside':entries(inside),'outside':entries(outside),
            'inside_counts':dict(Counter(variants[inside])),
            'outside_counts':dict(Counter(variants[outside])),
            'scope':'Individuos tabulados dentro/fuera de la cohorte enumerada; no se asigna automáticamente otra pantalla.'}


NUMBER_WORDS=dict(zip(('zero','one','two','three','four','five','six','seven','eight','nine','ten'),range(11)))
def integer(raw):return int(raw) if raw.isdigit() else NUMBER_WORDS.get(raw.lower())

def variant_cohort_components(text,bundle,source):
    match=re.match(r'(\w+) GBMs evaluated in our (\w+) Screen were found to have heterozygous somatic ([A-Z]\d+[A-Z]) mutations and an additional (\w+) tumors had a third distinct somatic mutation affecting the same amino acid residue, ([A-Z]\d+[A-Z])',text)
    if not match:return None
    expected=[integer(match[1]),integer(match[4])]
    if None in expected:return None
    pending=lambda msg:[Component('Variantes y pertenencia de cohorte',OPEN,msg,[source])]
    # Require a unique literal source anchor; truncation after the quantitative
    # clause is allowed, but a paraphrase fabricated by a model is not an anchor.
    full=' '.join(bundle.main_pdf.full_text.split())
    if full.count(match.group())!=1:return pending('No se localizó de forma inequívoca el pasaje original.')
    pt=[t for t in bundle.tables if '(patient records)' in t.sheet_or_object]
    ct=[t for t in bundle.tables if '(pathway records)' in t.sheet_or_object]
    if len(pt)!=1 or len(ct)!=1:return pending('Falta una pareja única de tablas de pacientes y cohorte enumerada.')
    result=variant_partition(pt[0],ct[0])
    if result is None:return pending('Identificadores, variantes o cobertura de la cohorte incompletos o incompatibles.')
    before=full[max(0,full.index(match.group())-1300):full.index(match.group())]
    if not re.search(r'\b'+re.escape(result['gene'])+r'\b',before):
        return pending('No se ligó el gen de la tabla al contexto del reclamo.')
    if match[2].casefold()==result['known_screen'].casefold():return pending('El pasaje se refiere a la cohorte interior; esta operación comprueba el complemento.')
    cites=[bundle.registry.register_citation(t.rel_path,t.locator_string) for t in (pt[0],ct[0])]
    parts=[]
    for variant,number in zip((match[3],match[5]),expected):
        count=result['outside_counts'].get(variant,0)
        state=YES if count==number else OPEN
        ids=[r['patient'] for r in result['outside'] if r['variant']==variant]
        parts.append(Component('Conteo tabulado fuera de '+result['known_screen']+' · '+variant,state,
            f'{count} pacientes con {variant}: {ids}. Cruce por ID con los {result["known_cohort_n"]} individuos enumerados de {result["known_screen"]}; '
            f'{len(result["inside"])} mutados tabulados dentro y {len(result["outside"])} fuera. '
            f'La etiqueta {match[2]} no se deduce de estar fuera de {result["known_screen"]}.',cites,'derived_from_results'))
    parts.append(Component('Pantalla, heterocigosis y origen somático',OPEN,
        f'El cruce recupera los conteos, pero la tabla clínica no asigna explícitamente {match[2]} a cada individuo ni contiene genotipos tumor/normal. '
        'Faltan los registros de pertenencia y secuenciación necesarios para comprobar esas condiciones; se conserva el reclamo completo pendiente.',cites+[source]))
    return parts
