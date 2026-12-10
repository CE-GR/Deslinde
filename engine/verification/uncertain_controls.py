"""Análisis de sensibilidad de especificidad ante controles positivos inciertos."""
import re

from engine.verification.measurements import Component, YES, OPEN


def specificity_scenarios(true_negatives,total_controls):
    if (isinstance(true_negatives,bool) or isinstance(total_controls,bool)
            or not isinstance(true_negatives,int) or not isinstance(total_controls,int)
            or true_negatives<=0 or total_controls<true_negatives):return None
    positive=total_controls-true_negatives
    return [{'occult_cancers_among_positive_controls':k,'remaining_controls':total_controls-k,
             'false_positives':positive-k,'true_negatives':true_negatives,
             'specificity':true_negatives/(total_controls-k)} for k in range(positive+1)]


def uncertain_control_components(text,sources,registry,source,bundle=None):
    shape=(r'We could not be certain that the few false positive[–-]testing individuals identified among the healthy cohort did not actually have an as-yet undetected cancer, '
           r'but classifying them as false positives provided the most conservative approach to classification and interpretation of the data\.')
    if not re.fullmatch(shape,text):return None
    eligible=[s for s in sources if s.controls and s.result_identity]
    unique={s.result_identity:s for s in eligible}
    pending=lambda msg:[Component('Clasificación de controles inciertos',OPEN,msg,[source])]
    if len(unique)!=1:return pending('Falta una fuente única con controles, resultados e identificadores completos.')
    item=next(iter(unique.values()));tn,n=map(int,item.controls)
    cases=specificity_scenarios(tn,n)
    if cases is None or len(cases)<2:return pending('No se recuperaron controles positivos y negativos para este análisis.')
    cite=registry.register_citation(item.table.rel_path,item.table.locator_string)
    assert all(a['specificity']<=b['specificity'] for a,b in zip(cases,cases[1:]))
    detail=(f'{tn} controles negativos y {n-tn} positivos, n={n}. Manteniendo los negativos como controles, '
            f'atribuir cáncer oculto a k de los positivos cambia especificidad a {tn}/({n}−k). '
            f'Escenarios completos: {cases}. El mínimo es {100*cases[0]["specificity"]:.6f}% con k=0. '
            'Este límite corresponde a especificidad bajo esos supuestos; no determina quién tiene cáncer ni prueba un efecto sobre mortalidad.')
    protocol=enrolment_scope(bundle,item,text,tn,n)
    if protocol:
        return [Component('Identificabilidad del estado de los controles al ingreso',YES,
                  f'El protocolo seleccionó {n} controles por antecedentes. Con las mismas observaciones, '
                  f'entre 0 y {n-tn} de los controles positivos podrían tener enfermedad oculta. '
                  'Los registros de ingreso no distinguen esos estados.',[source,cite,*protocol]),
                Component('Mínimo de especificidad para los positivos inciertos',YES,detail,[cite,*protocol])]
    return [Component('Especificidad conservadora · análisis condicionado',YES,detail,[cite]),
            Component('Estado clínico real y alcance de la interpretación',OPEN,
                      'Falta seguimiento diagnóstico de los controles positivos. La sensibilidad matemática del indicador no verifica el estado clínico ni toda la interpretación de la frase.',[source,cite])]


def enrolment_scope(bundle, item, text, tn, n):
    """Bind the conditional specificity claim to the protocol for the very same controls."""
    if not bundle or not bundle.main_pdf or not getattr(bundle,"doi",None):
        return []
    from engine.verification.tabular_statistics import clean, source_page
    fp=n-tn
    main=bundle.main_pdf
    before=re.compile(r"only (\d+) of the (\d+) individuals without known cancers scored positive\.\s+"+re.escape(text),re.I)
    bound=[p for p in main.pages for m in before.finditer(clean(p.text)) if (int(m[1]),int(m[2]))==(fp,n)]
    specificity=re.compile(r"The specificity of ([A-Za-z0-9-]+) was greater than ([\d.]+)%: only (\d+) of (\d+) healthy controls scored positive",re.I)
    matches=[p for p in main.pages for m in specificity.finditer(clean(p.text)) if (int(m[3]),int(m[4]))==(fp,n)
             and item.result_identity[0]==m[1].casefold()+" test result" and tn/n*100>float(m[2])]
    if len(bound)!=1 or len(matches)!=1:
        return []
    # This operator describes identifiability in the supplied observations.
    # A separate reference-standard/follow-up outcome makes that argument inapplicable.
    followup=re.compile(r"(?:(?:healthy|positive|false[- ]positive|control(?:s| participants)?)"
                        r".{0,85}(?:followed|follow[- ]up|diagnos\w*|retested|adjudicated|reexamined)|"
                        r"(?:followed|follow[- ]up|diagnos\w*|retested|adjudicated|reexamined)"
                        r".{0,85}(?:healthy|positive|false[- ]positive|control(?:s| participants)?))",re.I)
    for t in bundle.tables:
        if followup.search(" ".join(map(str,[t.title_note,*t.df.columns]))):
            return []
    cohort=re.compile(r"['‘’]healthy['‘’] cohort consisted of peripheral blood samples obtained from ([\d,]+) individuals "
                      r"of median age [\d.]+ \([^)]{1,90}\) with no history of cancer",re.I)
    protocols=[]
    for doc in bundle.supplement_pdfs:
        if doc.is_correction or bundle.doi.casefold() not in clean(doc.pages[0].text).casefold():
            continue
        if any(followup.search(clean(p.text)) for p in doc.pages):
            return []
        for p in doc.pages:
            if any(int(m[1].replace(",",""))==n for m in cohort.finditer(clean(p.text))):
                protocols.append(bundle.registry.register_citation(doc.rel_path,f"p.{p.page}"))
    if len(protocols)!=1 or any(followup.search(clean(p.text)) for p in main.pages):
        return []
    return [source_page(bundle,bound[0].page),source_page(bundle,matches[0].page),*protocols]
