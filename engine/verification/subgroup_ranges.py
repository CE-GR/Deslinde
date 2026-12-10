"""Reproduce explicitly named group ranges from individual test decisions.

The optional model proposes only a bounded operation/source/group selection.
Values are always calculated from records. Extra scientific scope remains open.
"""
import hashlib
import json
import re

from engine.verification.measurements import Component, YES, NO, OPEN, SITE_NAMES, _compare

OP = 'range_of_group_sensitivities'
PATTERN = re.compile(r'\bsensitivities(?: of [\w-]+)?\s*\(\s*(\d+(?:\.\d+)?)\s*(?:to|[–−-])\s*(\d+(?:\.\d+)?)%\s*\)\s+to detect\s+(\d+|two|three|four|five|six|seven|eight|nine|ten)\s+cancer types\s*\(([^)]+)\)',re.I)
WORDS = dict(zip(('two','three','four','five','six','seven','eight','nine','ten'),range(2,11)))


def pending(reason, source):
    return [Component('Rango por grupos explícitos',OPEN,reason,[source])]


def prepare_range(text, sources, source_cite, cited_tables=(), explicit_refs=False):
    matches=list(PATTERN.finditer(text))
    if not matches:return None
    if len(matches)!=1:return {'error':'Hay varios rangos; falta separar su alcance.'}
    match=matches[0]
    if float(match[1])>float(match[2]) or not 0<=float(match[1])<=float(match[2])<=100:
        return {'error':'Los límites del rango son inválidos.'}
    # A descriptive subclaim is not a sex-, stage- or covariate-specific result.
    if re.search(r'\b(?:weighted|adjusted|women|men|males?|females?|older|younger|stage|training|validation)\b',text,re.I):
        return {'error':'El rango contiene una restricción de población o ajuste no implementada.'}
    prefix=text[:match.start()].lower().replace('would not affect','')
    if re.search(r'\b(?:not|never|no)\b',prefix):return {'error':'No se interpreta automáticamente la negación del rango.'}
    groups=[s.strip().lower() for s in re.split(r',\s*(?:and\s+)?|\s+and\s+',match[4])]
    count=WORDS.get(match[3].lower(),int(match[3]) if match[3].isdigit() else None)
    if len(groups)!=count or len(set(groups))!=count:
        return {'error':'La lista de grupos no coincide con el número declarado o contiene duplicados.'}
    eligible=[s for s in sources if s.overall and s.result_identity and
              (not explicit_refs or any(t is s.table for _,t in cited_tables))]
    if eligible and all(s.result_identity==eligible[0].result_identity for s in eligible):eligible=eligible[:1]
    if len(eligible)!=1:return {'error':'Falta una tabla única con decisiones completas e IDs válidos por paciente.'}
    src=eligible[0];values=src.overall.percentages();resolved=[]
    assay=re.match(r'sensitivities of ([\w-]+)',match[0],re.I)
    if assay and not re.search(rf'\b{re.escape(assay[1])}\b',src.result_identity[0],re.I):
        return {'error':'La columna de resultados no identifica el ensayo nombrado.'}
    for label in groups:
        found=[g for g in values if label in (g,*SITE_NAMES.get(g,()))]
        if len(found)!=1:return {'error':f'Grupo ausente o ambiguo: {label}.'}
        resolved.append(found[0])
    if len(set(resolved))!=count:return {'error':'Dos nombres designan la misma categoría.'}
    source_id=src.table.rel_path+'#'+src.table.sheet_or_object
    identity_sha=hashlib.sha256(json.dumps(src.result_identity,ensure_ascii=False).encode()).hexdigest()
    return {'operation':OP,'source_id':source_id,'groups':resolved,'claim_quote':match[0],
            'data_identity_sha256':identity_sha,'reported_bounds':[match[1],match[2]],
            'extra_scope':text[:match.start()].strip().lower() not in ('','the') or text[match.end():].strip() not in ('','.'),
            'rates':{g:src.overall.counts[g] for g in resolved},'citations':src.overall.citations}


def proposal_options(plan):
    return {k:plan[k] for k in ('operation','source_id','groups','claim_quote')}


def execute_range(text,sources,source_cite,proposal=None,expected_identity=None,cited_tables=(),explicit_refs=False):
    plan=prepare_range(text,sources,source_cite,cited_tables,explicit_refs)
    if plan is None:return None
    if 'error' in plan:return pending(plan['error'],source_cite)
    if expected_identity is not None and plan['data_identity_sha256']!=expected_identity:
        return pending('Los registros cambiaron desde la propuesta; se debe preparar un plan nuevo.',source_cite)
    if proposal is not None:
        if not isinstance(proposal,dict) or set(proposal)!=set(proposal_options(plan)):
            return pending('Propuesta con estructura o campos no autorizados.',source_cite)
        group_list=proposal['groups'];quote=proposal['claim_quote']
        quoted=' '.join(quote.split()) if isinstance(quote,str) else ''
        valid_groups=(isinstance(group_list,list) and all(isinstance(g,str) for g in group_list)
                      and len(group_list)==len(plan['groups']) and set(group_list)==set(plan['groups']))
        if (proposal['operation']!=plan['operation'] or proposal['source_id']!=plan['source_id'] or not valid_groups
                or not quoted or quoted not in ' '.join(text.split()) or ' '.join(plan['claim_quote'].split()) not in quoted):
            return pending('La propuesta no coincide con la operación, fuente, grupos o cita explícita del reclamo.',source_cite)
    rates={g:100*k/n for g,(k,n) in plan['rates'].items()}
    detail='; '.join(f'{g}: {k}/{n} = {rates[g]:.8f}%' for g,(k,n) in plan['rates'].items())
    detail+='; se recalculan decisiones publicadas por paciente, sin reentrenar el predictor.'
    parts=[_compare('Mínimo de sensibilidad en grupos nombrados',plan['reported_bounds'][0],min(rates.values()),detail,plan['citations']),
           _compare('Máximo de sensibilidad en grupos nombrados',plan['reported_bounds'][1],max(rates.values()),detail,plan['citations'])]
    if plan['extra_scope']:
        parts.append(Component('Alcance adicional del pasaje',OPEN,
            'El rango se calculó. La ponderación, disponibilidad de cribado u otras condiciones fuera del fragmento numérico no quedan establecidas por estas decisiones.',[source_cite]))
    return parts
