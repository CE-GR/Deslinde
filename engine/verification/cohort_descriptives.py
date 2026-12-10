"""Recuento de cohortes diagnósticas declaradas, con una fila identificada por paciente."""
import re
from collections import Counter
from decimal import Decimal

from engine.verification.measurements import Component, CONTROL, NO, OPEN, YES, _compare, clinical_rows

TEST = r"[A-Za-z][\w-]*"
PCT = r"\d{1,3}(?:\.\d+)?"
STAGE = r"(?:IV|III|II|I)"
SPEC = re.compile(rf"(?:The )?specificity (?:of|for) (?P<test>{TEST}) (?:was|is) (?P<op>greater than|above|at least|[>≥])\s*"
                  rf"(?P<rate>{PCT})%[:,;]\s*(?:only )?(?P<fp>\d+) of (?P<n>\d+) healthy controls (?:scored|tested) positive\.", re.I)
MIX = re.compile(rf"The most common stage at presentation was (?:[\w ]+ \(AJCC\) )?stage ({STAGE}), "
                 rf"accounting for ({PCT})% of patients, with the remaining patients harboring stage "
                 rf"({STAGE}) \(({PCT})%\) or stage ({STAGE}) \(({PCT})%\) disease\.", re.I)
CASES = re.compile(rf"We (?:then )?used ({TEST}) to study (\d+) patients who had been diagnosed with stage "
                   rf"({STAGE}) to ({STAGE}) cancers of the ([a-z]+(?:, [a-z]+)*(?:,? or [a-z]+))\.", re.I)
POSITIVE = re.compile(rf"We (?:then )?used this algorithm \(supplementary materials\) to study the "
                      rf"(\d+) cancer patients with positive ({TEST}) tests\.", re.I)
PATTERNS = (SPEC, MIX, CASES, POSITIVE)
STAGES = ("I", "II", "III", "IV")


def clinical_statement(text):
    return next((m for rx in PATTERNS if (m := rx.fullmatch(text))), None)


def cohort_components(m, sources, bundle, source):
    def pending(msg):
        return [Component("Cobertura de la cohorte", OPEN, msg, [source])]

    pattern = m.re
    if pattern is MIX:
        test = None
    elif pattern is POSITIVE:
        test = m[2]
    else:
        test = m[1]
    # Reject decision-only subsets: the primary roster must identify both populations,
    # patient IDs and (for AJCC claims) the staging system.
    candidates = []
    for s in sources:
        t = s.table
        cols = {str(c).strip().casefold().replace("_", " "): c for c in t.df}
        if (t.truncated or not s.result_identity or not s.controls or not s.overall
                or not ({"patient id", "patient id #", "participant id", "subject id"} & cols.keys())
                or not re.search(r"\bhealthy controls\b", t.title_note, re.I)
                or not re.search(r"\bcancer patients\b", t.title_note, re.I)):
            continue
        if pattern in (CASES, MIX) and ("ajcc stage" not in cols or not s.stage_identity):
            continue
        if test and s.result_identity[0].casefold().replace("_", " ") != test.casefold()+" test result":
            continue
        candidates.append(s)
    identities={(s.result_identity, s.stage_identity if pattern in (CASES, MIX) else ()) for s in candidates}
    if len(identities) != 1:
        return pending("Se necesita un registro clínico único con sujetos identificados y poblaciones declaradas.")
    s = candidates[0]
    cites = [source, *(bundle.registry.register_citation(o.table.rel_path, o.table.locator_string) for o in candidates)]
    tn,n = s.controls
    if pattern is SPEC:
        fp = n-tn
        if n != int(m['n']):
            return pending(f"Denominador publicado {m['n']}, disponibles {n} controles. Revisar cobertura.")
        bound = Decimal(m['rate'])
        observed = Decimal(100*tn)/Decimal(n)
        meets = observed > bound if m['op'].lower() in {"greater than","above",">"} else observed >= bound
        return [Component("Controles positivos", YES if fp == int(m['fp']) else NO,
                          f"{fp} de {n} controles dieron positivo. El pasaje declara {m['fp']}.", cites),
                Component("Especificidad", YES if meets else NO,
                          f"{tn}/{n} = {observed:.6f}%. Límite declarado {m['op']} {bound}%.", cites)]
    stage_counts = Counter(row[2] for row in s.stage_identity[1]) if s.stage_identity else Counter()
    if pattern is CASES:
        lo,hi = STAGES.index(m[3].upper()),STAGES.index(m[4].upper())
        sites = re.split(r",\s*(?:or\s+)?|\s+or\s+",m[5].lower())
        actual_sites = {row[1] for row in s.stage_identity[1]}
        total = sum(stage_counts.values())
        if not lo<=hi or set(sites)!=actual_sites or set(stage_counts)!=set(STAGES[lo:hi+1]):
            return pending("La lista de diagnósticos o estadios no identifica la cohorte clínica completa.")
        return [Component("Pacientes con diagnóstico y estadio declarados", YES if total==int(m[2]) else OPEN,
                          f"{total} IDs únicos con decisión del ensayo. Por estadio {dict(stage_counts)}. "
                          f"Sitios observados: {', '.join(sorted(actual_sites))}. El pasaje declara {m[2]}.", cites)]
    if pattern is MIX:
        named = [m[i].upper() for i in (1,3,5)]
        if len(set(named))!=3 or set(named)!=set(stage_counts):
            return pending("Los estadios enumerados no cubren exactamente el registro de casos.")
        total = sum(stage_counts.values())
        # Confirm denominator against an independently stated whole cohort in this manuscript.
        declarations = [(x,p.page) for p in bundle.main_pdf.pages
                        for x in CASES.finditer(" ".join(p.text.split()))
                        if x[1].casefold()+" test result" == s.result_identity[0].casefold()]
        actual_sites={row[1] for row in s.stage_identity[1]}
        declarations=[(x,page) for x,page in declarations
                      if set(re.split(r",\s*(?:or\s+)?|\s+or\s+", x[5].lower()))==actual_sites
                      and set(STAGES[STAGES.index(x[3].upper()):STAGES.index(x[4].upper())+1])==set(stage_counts)]
        if {int(x[2]) for x,_ in declarations}!={total}:
            return pending("Falta un denominador total independiente que coincida con los IDs de pacientes.")
        scope_cite=bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{declarations[0][1]}")
        cites=list(dict.fromkeys([*cites,scope_cite]))
        parts = [_compare("Fracción de pacientes · estadio "+stage,m[index],
                          100*stage_counts[stage]/total,f"{stage_counts[stage]}/{total} pacientes.",cites)
                 for stage,index in zip(named,(2,4,6))]
        unique_max=all(stage_counts[named[0]]>stage_counts[k] for k in named[1:])
        parts.append(Component("Estadio más frecuente", YES if unique_max else NO,
                               f"Distribución completa: {dict(stage_counts)}.",cites))
        return parts
    positive = {pid for pid,group,call in s.result_identity[1]
                if group not in CONTROL and call in {"positive","pos","1"}}
    linked = []
    for t in bundle.tables:
        if (t.truncated or not re.search(r"\blocali[sz]ation results\b",t.title_note,re.I)
                or not re.search(r"\b"+re.escape(test)+r"\b",t.title_note,re.I)):
            continue
        cols = {str(c).strip().casefold().replace("_"," "):c for c in t.df}
        ids = next((cols[k] for k in ("patient id #","patient id","subject id") if k in cols), None)
        predictors = [v for k,v in cols.items() if k.endswith(" probability")]
        if ids is None or not predictors:
            return pending("Faltan identificadores o columnas de predicción en la tabla de localización.")
        rows = clinical_rows(t,ids,predictors)
        if rows is None or rows[predictors].isna().any().any():
            return pending("Hay resultados individuales ausentes en la tabla de localización.")
        members=rows[ids].astype("string").str.strip().str.strip("†‡").str.strip().str.casefold()
        if members.isna().any() or members.eq("").any() or members.duplicated().any() or set(members)!=positive:
            return pending("Hay IDs ausentes, repetidos o discordantes entre los resultados y los casos positivos.")
        linked.append(t)
    if len(linked)!=1:
        return pending("Los identificadores de pacientes positivos deben coincidir con los de una única tabla de predicciones.")
    refs=[*cites,bundle.registry.register_citation(linked[0].rel_path,linked[0].locator_string)]
    return [Component("Pacientes positivos con resultado del algoritmo", YES if len(positive)==int(m[1]) else NO,
                      f"{len(positive)} pacientes positivos. Coinciden sus IDs, sin duplicados, en el registro clínico "
                      f"y en el resultado de localización. El pasaje declara {m[1]}.",refs)]
