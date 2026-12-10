"""Explain observed verification limits without paper-specific profiles or labels.

No decisions, calculations, source acquisition or model inference occur here.
Absence is limited to the ingested manifest. Failed matching never proves that
authors omitted data/methods. Progress and remaining blockers are separate axes.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from engine.verification.measurements import YES, NO, OPEN

PROGRESS = {'verified':'Verificada completa', 'contradicted':'Contradicha',
            'partial':'Pendiente con componentes comprobados', 'unresolved':'Pendiente sin componentes comprobados'}
BLOCKERS = {'input_not_located':'Datos o archivos no localizados en el expediente',
            'statistical_design_unresolved':'Parámetro o diseño estadístico no reconstruido',
            'scope_unresolved':'Alcance o interpretación pendiente',
            'verifier_limit':'Límite de extracción, correspondencia o verificación',
            'none':'Sin bloqueo pendiente de esta afirmación'}
INFERENCE = re.compile(r'\b(?:odds ratio|hazard ratio|adjusted|significant\w*|associated|correlat\w*|regression|binomial|bootstrap|p\s*[<=>≤≥])',re.I)
METHOD = re.compile(r'hipótesis|inferencia|contraste|prueba|reajuste|modelo|bootstrap|correlaciones|\bP\s*[<=>≤≥]',re.I)
SCOPE = re.compile(r'alcance|interpretación|clínic|externa|comparación|cobertura|somático|heterocigosis|similitud',re.I)
NAMED_FILE = re.compile(r'(?<![\w/])([\w.-]+\.(?:csv|tsv|xlsx?|rda|rds|pdf|parquet|h5ad|h5|json))\b',re.I)
STOP = set('the and with were from that this among these those showed found have been into without table figure data result results value values reported study patients patient'.split())


def terms(text):
    return {w.casefold() for w in re.findall(r'[A-Za-z][A-Za-z0-9_]{3,}',str(text))}-STOP


def table_catalogue(bundle):
    return [{'id':f'T{i+1}', 'file':t.rel_path,'locator':t.locator_string,
             'citation':bundle.registry.register_citation(t.rel_path,t.locator_string),
             'columns':list(map(str,t.df.columns)), 'rows':len(t.df),
             'source_sha256':bundle.file_hashes.get(t.rel_path)} for i,t in enumerate(bundle.tables)]


def progress(claim):
    if claim.verdict==YES:return 'verified'
    if claim.verdict==NO:return 'contradicted'
    return 'partial' if any(p.verdict==YES for p in claim.components) else 'unresolved'


def diagnose_claim(bundle, claim, catalogue):
    axis=progress(claim)
    checked=[{'measurement':p.measurement,'evidence_level':p.evidence_level,'citation':p.citations} for p in claim.components if p.verdict==YES]
    pending=[p for p in claim.components if p.verdict==OPEN]
    trace=claim.execution_trace
    query=terms(claim.measurable_core or claim.claim_text)
    candidates=[]
    for table in catalogue:
        matches=[c for c in table['columns'] if query & terms(c)]
        if matches:
            candidates.append({'catalogue_id':table['id'],'file':table['file'],'citation':table['citation'],
                'matching_columns':matches,'status':'schema_navigation_only_not_evidence'})
    candidates.sort(key=lambda t:(-len(t['matching_columns']),t['catalogue_id']))
    candidates=candidates[:3]
    file_queries=[]
    for name in sorted(set(NAMED_FILE.findall(claim.claim_text))):
        matches=[f for f in bundle.file_hashes if Path(f).name.casefold()==name.casefold()]
        file_queries.append({'requested_literal':name,'matches':matches,
                             'status':'present_in_manifest' if matches else 'not_in_ingested_manifest'})
    reasons=[]
    def add(category,code,detail,citations,**extra):
        reasons.append({'category':category,'code':code,'detail':detail,
                        'citations':[c for c in citations if bundle.registry.validate_citation(c)],**extra})
    if claim.verdict==OPEN:
        if not bundle.main_pdf:
            add('input_not_located','no_readable_main_pdf','La ingesta no produjo un manuscrito principal legible.',[claim.source_citation])
        for item in file_queries:
            if not item['matches']:
                add('input_not_located','explicit_filename_not_in_manifest',
                    f"El pasaje nombra «{item['requested_literal']}»; no aparece ese nombre en el manifiesto ingerido. Puede existir fuera del expediente o bajo otro nombre.",[claim.source_citation],file_query=item)
        for part in pending:
            text=part.measurement+' '+part.calculation
            category='statistical_design_unresolved' if METHOD.search(text) else 'scope_unresolved' if SCOPE.search(text) else 'verifier_limit'
            add(category,'unresolved_component',part.measurement+': '+part.calculation,part.citations,
                evidence_basis='Component emitted by an executed verifier; not an expert conclusion about unavailable public evidence.')
        if claim.comparative_clause and not any(r['category']=='scope_unresolved' for r in reasons):
            add('scope_unresolved','unverified_comparative_clause',
                'Cláusula separada por el extractor que sigue sin verificación: «'+claim.comparative_clause+'».',[claim.source_citation])
        marker=INFERENCE.search(claim.claim_text)
        if marker and not any(r['category']=='statistical_design_unresolved' for r in reasons):
            add('statistical_design_unresolved','inferential_result_not_reproduced',
                f'El pasaje contiene «{marker.group()}». Ningún resultado registrado certifica su inferencia completa. La población, variables y especificación necesarias no quedaron vinculadas a una ejecución admisible; esto no demuestra que los autores las omitieran.',
                [claim.source_citation],literal_trigger=marker.group())
        if trace.get('explicit_table_labels') and not trace.get('referenced_tables'):
            labels=', '.join(trace['explicit_table_labels'])
            add('verifier_limit','referenced_table_not_extracted',
                f'Referencia literal a {labels}; la correspondencia del verificador no devolvió una tabla estructurada. Una mención o tabla no extraída no demuestra ausencia del suplemento.',
                [claim.source_citation]+[p['citation'] for p in trace.get('table_reference_pages',[])])
        if not reasons:
            operations=trace.get('operators',[])
            returned=sum(x['status']=='components_returned' for x in operations)
            add('verifier_limit','no_complete_operator_result',
                f"El pasaje «{claim.claim_text[:150]}» quedó sin un resultado completo: {len(operations)} operadores registrados, {returned} devolvieron componentes. Hay {len(catalogue)} tablas estructuradas y {len(bundle.code_files)} archivos de código en el expediente. No se ha demostrado una ausencia de datos.",
                [claim.source_citation])
    categories=list(dict.fromkeys(r['category'] for r in reasons))
    primary=next((key for key in BLOCKERS if key in categories),'none')
    diagnosis={'schema_version':1,'origin':'deterministic_execution_records','progress':axis,'progress_label':PROGRESS[axis],
        'supported_components':checked,'supported_component_levels':dict(Counter(x['evidence_level'] for x in checked)),
        'primary_blocker':primary,'primary_blocker_label':BLOCKERS[primary], 'blocker_categories':categories,'blockers':reasons,
        'file_queries':file_queries,'schema_query_tokens':sorted(query),'schema_candidates':candidates,
        'schema_search_scope':'Column-name tokens in all ingested tables; at most 3 navigation candidates. No semantic identity or evidence is certified by this search.',
        'table_catalogue_count':len(catalogue),'code_file_count':len(bundle.code_files),
        'manifest_sha256':hashlib.sha256(json.dumps(bundle.file_hashes,sort_keys=True).encode()).hexdigest(),
        'uses_development_profiles':False,'changes_verdict':False}
    return diagnosis


def attach_diagnostics(bundle, review):
    catalogue=table_catalogue(bundle)
    review.metrics_snapshot['diagnostic_table_catalogue']=catalogue
    review.metrics_snapshot['diagnostic_manifest']={'files':sorted(bundle.file_hashes),
        'scope':'Files ingested for this run, not a survey of materials available elsewhere.'}
    for claim in review.claims:
        # Preserve original reasoning and numerical decisions for inspection.
        claim.execution_trace.setdefault('original_rationale',claim.rationale)
        diagnosis=diagnose_claim(bundle,claim,catalogue)
        claim.diagnosis=diagnosis
        if claim.verdict!=OPEN:continue
        detail=' '.join(r['detail'] for r in diagnosis['blockers'])
        inspection=(f"Inventario revisado: {diagnosis['table_catalogue_count']} tablas y {diagnosis['code_file_count']} archivos de código. "
                    'La búsqueda por encabezados y la secuencia de operadores se conservan en el registro de esta afirmación.')
        claim.rationale=f"{diagnosis['progress_label']} ({len(diagnosis['supported_components'])}). {detail} {inspection}"


def summarize_diagnostics(reviews):
    progress_counts=Counter();matrix={key:Counter() for key in PROGRESS};memberships=Counter()
    for review in reviews:
        for claim in review.claims:
            d=claim.diagnosis
            if not d:continue
            progress_counts[d['progress']]+=1
            matrix[d['progress']][d['primary_blocker']]+=1
            memberships.update(d['blocker_categories'])
    return {'progress':dict(progress_counts),'progress_labels':PROGRESS,'blocker_labels':BLOCKERS,
        'primary_cross_table':{k:dict(v) for k,v in matrix.items()},'all_blocker_memberships':dict(memberships),
        'primary_assignment_rule':'First observed category in input_not_located, statistical_design_unresolved, scope_unresolved, verifier_limit; display partition only, not an expert causal ranking.',
        'note':'Primary rows partition claims; all blocker memberships can overlap. Supported components include table agreement and bounded calculations, not necessarily reproduction from raw observations.',
        'development_profiles_used':False,'verdicts_modified':False}
