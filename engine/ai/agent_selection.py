"""Cheap eligibility checks, not scientific verdicts or claims of absent data.

No paper IDs or manual per-paper profiles. A tool must have a matching operation
and local input candidates before spending inference. The executor still checks
every proposal independently. These bounded English patterns can miss cases.
"""
from dataclasses import asdict
import re

from engine.verification.measurements import OPEN
from engine.verification.subgroup_ranges import prepare_range, execute_range

METHOD = re.compile(r'\b(?:exact\s+)?binomial\s+(?:test|tests|testing)\b', re.I)
NULL = re.compile(r'\b(?:null (?:hypothesis|probability)|H\s*0|hypothesized probability)\b.{0,100}?(?:\d+(?:\.\d+)?|\.\d+)', re.I)
DIRECTION = re.compile(r'\b(?:two[- ](?:sided|tailed)|alternative.{0,20}(?:greater|less)|(?:greater|less) alternative)\b', re.I)
COUNTS = re.compile(r'\b\d+\s*(?:out of|of|/)\s*\d+\b|\b(?:successes|trials)\s*(?:=|:)\s*\d+\b', re.I)
STOP = set('the and that with from were was for this these those test tests exact binomial patients subjects study results reported observed using used analysis statistical significant value probability null hypothesis alternative sided two'.split())


def anchors(text):
    return {t for t in re.findall(r'[a-z][a-z-]{3,}', text.lower()) if t not in STOP}


def assess_claim(local, claim):
    checks = {}
    operations = []
    plan = prepare_range(claim.claim_text, local.sources, claim.source_citation)
    priority = 2
    if not plan or 'error' in plan:
        checks['calculate_range'] = dict(eligible=False, code='range_not_executable',
            reason=(plan or {}).get('error', 'El pasaje no coincide con el rango de sensibilidades por grupos implementado.'))
    else:
        parts = execute_range(claim.claim_text, local.sources, claim.source_citation)
        resolved = [p for p in parts if p.verdict != OPEN]
        already = all(any(asdict(p) == asdict(old) for old in claim.components) for p in resolved)
        useful = bool(resolved) and (not already or not plan['extra_scope'])
        # If the entire claim can be checked, it can still be useful even if
        # components exist but the whole verdict was left open upstream.
        checks['calculate_range'] = dict(eligible=useful,
            code='range_ready' if useful else 'components_already_checked',
            reason='Hay datos identificados para el ejecutor.' if useful else 'El rango ya tiene los mismos componentes calculados; el alcance restante no lo resuelve esta herramienta.',
            source_id=plan['source_id'], citations=plan['citations'])
        if useful:
            operations.append('calculate_range')
            priority = int(plan['extra_scope'])

    # Inspect only registered local passages with explicit method wording.
    # A binomial method elsewhere in a paper does not make every claim eligible.
    claim_anchors = anchors(claim.claim_text)
    methods = [(sid,p) for sid,p in local.passages.items() if METHOD.search(p['text'])
               and not re.search(r'\b(?:not|no|never|negative)\s+(?:an?\s+)?(?:exact\s+)?binomial',p['text'],re.I)
               and (METHOD.search(claim.claim_text) or len(claim_anchors & anchors(p['text'])) >= 2)]
    # Relevant count/method passages can be separate; relevance is only routing,
    # never permission to pool populations or approve a calculation.
    nearby = [(sid,p) for sid,p in local.passages.items()
              if len(claim_anchors & anchors(p['text'])) >= 2]
    neighbours = []
    ordered = list(local.passages.items())
    method_ids = {sid for sid,_ in methods}
    for i,(sid,p) in enumerate(ordered):
        if sid not in method_ids: continue
        neighbours.extend((nid,np) for nid,np in ordered[max(0,i-2):i+3]
                          if np.get('citation') == p.get('citation'))
    evidence = dict(methods + neighbours + nearby)
    candidates = [{'source_id':sid, 'citation':p.get('citation'), 'text':p['text']} for sid,p in evidence.items()]
    text = '\n'.join(p['text'] for p in candidates)
    missing = []
    if not methods: missing.append('declared_related_binomial_method')
    if not COUNTS.search(text): missing.append('explicit_count_candidates')
    if not NULL.search(text): missing.append('explicit_null_candidate')
    if not DIRECTION.search(text): missing.append('explicit_alternative_candidate')
    eligible = not missing
    # Put one candidate for every required input first. The small local reader
    # uses a bounded initial context; duplicate result sentences must not push
    # the null or direction beyond that window.
    focused = []
    for pattern in (METHOD, COUNTS, NULL, DIRECTION):
        match = next((p['source_id'] for p in candidates if pattern.search(p['text'])), None)
        if match and match not in focused: focused.append(match)
    focused += [p['source_id'] for p in candidates if p['source_id'] not in focused]
    checks['review_binomial'] = dict(eligible=eligible,
        code='binomial_input_candidates' if eligible else 'binomial_inputs_not_located',
        reason='Hay candidatos locales de método, conteos, hipótesis y alternativa; el contrato debe validarlos.' if eligible else 'No se localizaron todos los requisitos en pasajes relacionados con esta afirmación. No demuestra ausencia en el artículo.',
        missing=missing, candidate_citations=list(dict.fromkeys(p['citation'] for p in candidates if p['citation'])))
    if eligible: operations.append('review_binomial')
    return dict(eligible=bool(operations), priority=priority, operations=operations, checks=checks,
                scope='Selección para herramientas actuales; no cambia veredictos ni certifica ausencia de datos.',
                binomial_source_ids=focused if eligible else [])


def select_claims(bundles, reviews, local_factory, max_claims, claim_ids=()):
    requested = set(claim_ids)
    found = set()
    entries, eligible = [], []
    for bundle, review in zip(bundles, reviews):
        local = None
        for claim in review.claims:
            key = f'{bundle.paper_id}:{claim.number}'
            if claim.verdict != OPEN or (requested and key not in requested): continue
            found.add(key)
            if local is None: local = local_factory(bundle)
            assessment = assess_claim(local, claim)
            entry = dict(paper_id=bundle.paper_id, claim_number=claim.number, claim_id=key,
                         claim_citation=claim.source_citation, **assessment)
            entries.append(entry)
            if assessment['eligible']:
                eligible.append((bundle, claim, assessment))
    if requested and found != requested:
        raise ValueError('Requested agent claim IDs are absent or already resolved')
    eligible.sort(key=lambda item: (item[2]['priority'], item[0].paper_id, item[1].number))
    selected = eligible[:max_claims]
    selected_ids = {f'{b.paper_id}:{c.number}' for b,c,_ in selected}
    for entry in entries: entry['selected'] = entry['claim_id'] in selected_ids
    return selected, dict(claims_considered=len(entries), claims_eligible=len(eligible),
                          claims_skipped_incompatible=len(entries)-len(eligible),
                          claims_deferred_by_limit=max(0,len(eligible)-len(selected)),
                          entries=entries)
