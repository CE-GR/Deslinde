"""Reproduce una cola binomial sobre las decisiones publicadas, con método y población explícitos."""
import math
import re

from scipy.stats import binom
from engine.verification.tabular_statistics import clean
from engine.verification.measurements import Component, OPEN, YES, NO

NIR = re.compile(r"One-sided p-values for the obtained accuracy were calculated assuming a binomial "
                 r"with success probability equal to the no-information rate \(NIR\), taken to be the "
                 r"largest class percentage in the data", re.I)
TAIL = re.compile(r"probability that an accuracy as high as the one obtained, or even higher, could be "
                  r"obtained when assuming a binomial with a success probability equal to the NIR", re.I)
ROSTER = re.compile(r"classification calls obtained in an average round of 10-fold cross[- ]?"
                    r"validation \(CV\) are listed for each of the ([\d,]+) normal individuals and the "
                    r"([\d,]+) cancer patients in table (S\d+)\.", re.I)
THRESHOLD = re.compile(r"P\s*<\s*10[−-](\d+)\s+one-sided binomial test",re.I)


def accuracy_bound(successes, n, largest, exponent):
    if not (0<=successes<=n and 0<largest<n and exponent>0):
        return None
    log_p=float(binom.logsf(successes-1,n,largest/n))
    if not math.isfinite(log_p):  # Never compare a numerical underflow to a published bound.
        return None
    return math.exp(log_p), log_p < -exponent*math.log(10)


def declared_accuracy(text, sources, bundle, source):
    bounds=list(THRESHOLD.finditer(text))
    if len(bounds)!=1 or not getattr(bundle,'supplement_pdfs',None):
        return None
    detection=bool(re.fullmatch(r"The median sensitivity of [\w-]+ among the \w+ cancer types evaluated was "
                    r"\d+% \(P < 10[−-]\d+ one-sided binomial test\) and ranged from \d+% in \w+ cancers "
                    r"to \d+% in \w+ cancers \(Fig\. [\w.]+\)\.",text))
    rank=1 if "to a single organ in a median" in text else 2 if "to two anatomic sites in a median" in text else 0
    if not detection and not (rank and "localize the source" in text):
        return None
    label=bounds[0].group().rsplit(" one-sided",1)[0]
    def pending(msg,cites):
        return Component(label,OPEN,msg,cites)
    parts=[]
    # Both pieces of the method must come from the SAME supplement for this paper.
    matched=[]
    for doc in bundle.supplement_pdfs:
        if doc.is_correction or not bundle.doi or bundle.doi.lower() not in clean(doc.pages[0].text).lower():
            continue
        specs=[p for p in doc.pages if NIR.search(clean(p.text)) and TAIL.search(clean(p.text))]
        rosters=[(m,p) for p in doc.pages for m in ROSTER.finditer(clean(p.text))]
        if len(specs)==len(rosters)==1:
            matched.append((doc,specs[0],*rosters[0]))
    if len(matched)!=1:
        return None
    doc,method,roster,protocol=matched[0]
    cites=[source,*[bundle.registry.register_citation(doc.rel_path,f"p.{p.page}") for p in (method,protocol)]]
    nctrl,ncase=[int(x.replace(",","")) for x in roster.group(1,2)]
    eligible=[s for s in sources if s.overall and s.controls and s.result_identity and not s.table.truncated
              and s.table.sheet_or_object.casefold()=="table "+roster[3].lower()]
    if len(eligible)!=1:
        return pending("Falta el registro de decisiones identificado en el suplemento.",cites)
    assay=eligible[0]
    tn,nc=assay.controls
    tp=sum(k for k,n in assay.overall.counts.values())
    cases=sum(n for k,n in assay.overall.counts.values())
    cites+=assay.overall.citations
    if (nctrl,ncase)!=(nc,cases) or len(assay.result_identity[1])!=nc+cases:
        return pending("El número de casos o controles identificados difiere del método.",cites)
    if detection:
        if not re.search(r"median sensitivity of "+re.escape(assay.result_identity[0].removesuffix(" test result"))+r" among",text,re.I):
            return None
        low=high=tn+tp
        n=cases+nc
        largest=max(cases,nc)
        method_pages=[p for p in doc.pages if re.search(
            r"One-sided p-values for the obtained accuracy were calculated assuming a binomial",clean(p.text),re.I)]
        if len(method_pages)!=1:
            return pending("Falta el método que define la hipótesis nula.",cites)
        cite_method=bundle.registry.register_citation(doc.rel_path,f"p.{method_pages[0].page}")
        cites.append(cite_method)
    else:
        protocol_text=clean(protocol.text)
        ref=re.search(r"calls obtained in an average round of 10-fold CV.{0,160}?are listed in table (S\d+)\.",protocol_text,re.I)
        if not ref or "only on the cancer samples that were correctly classified as cancer" not in protocol_text:
            return pending("Falta la población de localización o la tabla de decisiones en el método.",cites)
        locs=[s for s in sources if rank in s.localization and not s.table.truncated
              and s.table.sheet_or_object.casefold()=="table "+ref[1].lower()]
        if len(locs)!=1:
            return pending("Falta una única tabla de predicciones del rango evaluado.",cites)
        loc=locs[0]; rates=loc.localization[rank]
        cites+=rates.citations
        # Link actual individual identities, not just matching population counts.
        id_cols=[c for c in loc.table.df if str(c).strip().lower() in ('patient id #','patient id','sample id')]
        if len(id_cols)!=1:
            return pending("Faltan identificadores unívocos para enlazar las predicciones.",cites)
        ids=set(loc.table.df[id_cols[0]].dropna().astype(str).str.strip().str.strip('†‡').str.strip().str.casefold())
        positive={pid for pid,grp,call in assay.result_identity[1] if grp not in ('normal','healthy','control','benign','negative')
                  and call in ('positive','pos','1')}
        n=sum(count for k,count in rates.counts.values())
        if ids!=positive or n!=tp:
            return pending("La cohorte de predicción no coincide por individuo con los positivos del ensayo.",cites)
        largest=max(count for k,count in rates.counts.values())
        low=sum(k for k,count in rates.counts.values())
        high=sum(k for k,count in loc.localization_upper.get(rank,rates).counts.values())
        protocol_text=clean(protocol.text)
        predictors=re.search(r"For the prediction of the cancer type, we used the same ([\d]+) features "
                             r"\(mutation omega score and levels of eight proteins\) plus patient gender and "
                             r"the other ([\d]+) proteins evaluated in this study",protocol_text,re.I)
        if not predictors or int(predictors[1])!=9 or int(predictors[2])!=31:
            return pending("La lista completa de predictores del modelo no se localizó.",cites)
        cites.append(bundle.registry.register_citation(doc.rel_path,f"p.{protocol.page}"))
        parts.append(Component("Información usada para localizar el tumor",YES,
            "El método declara los 9 predictores de CancerSEEK, género y 31 proteínas adicionales. "
            "No incluye edad, estadio ni diagnósticos clínicos en la lista de entradas.",cites.copy()))

    answers=[accuracy_bound(k,n,largest,int(bounds[0][1])) for k in (low,high)]
    if None in answers:
        return pending("No se pudo evaluar de manera finita la cola binomial.",cites)
    a,b=answers
    detail=(f"Aciertos {low}–{high} de {n}. Nula declarada por los autores (clase más frecuente) "
            f"{largest}/{n}. Cola superior exacta P[X ≥ aciertos] entre {b[0]:.10g} y {a[0]:.10g}. "
            "La prueba usa aciertos individuales de la ronda publicada; la mediana entre tipos se reproduce aparte.")
    detail += (" El suplemento define P para la exactitud global frente a la NIR. "
               "La afirmación atribuye P a una mediana entre tipos tumorales. "
               "Falta un contraste para esa mediana.")
    statistic = pending(label + ". " + detail, list(dict.fromkeys(cites)))
    return parts + [statistic] if parts else statistic
