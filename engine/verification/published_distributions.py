"""Contrasta proporciones de una figura y tablas de frecuencia contra sus denominadores."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

import pandas as pd

from engine.verification.simulated_design import N, number
from engine.verification.tabular_statistics import clean, data_citation
from engine.verification.measurements import Component, YES, NO, OPEN

PERCENT = r"\d{1,3}(?:\.\d+)?"
PROFILE = re.compile(rf"Overall, among the (\d+) participants at risk, ({PERCENT})% had a low genotype score, "
                     rf"({PERCENT})% had a medium score, and ({PERCENT})% had a high score\.")
BANDS = re.compile(r"Panel ([A-Z]) shows the \d+-year cumulative incidence of type 2 diabetes grouped according "
                   r"to whether the genotype score was low \(≤(\d+), \d+ cases of diabetes among \d+ participants "
                   r"at risk\), medium \((\d+) to (\d+), \d+ cases among \d+ at risk\), or high "
                   r"\(≥(\d+), \d+ cases among \d+ at risk\)\. $",re.I)
STAGE_SUMMARY = re.compile(rf"The number of samples per stage for each of the ({N}) tumou?r types "
                           rf"is summarized in (?:supplementary )?table S?\d+\.",re.I)


def caption_profiles(page):
    # Work from contiguous caption prose, including pages otherwise classified as methods.
    body=clean(page.text)
    for match in PROFILE.finditer(body):
        prefix=body[:match.start()]
        bands=BANDS.search(prefix)
        if not bands:
            continue
        labels=re.findall(r"\bFigure (\d+)\. ",prefix[:bands.start()],re.I)
        if labels:
            yield match,bands,labels[-1]


def profile_parts(profile, bundle, src):
    match,bands,figure=profile
    def pending(reason):
        return [Component("Distribución de participantes",OPEN,reason,[src])]
    panel=figure+bands[1].lower()
    cols=["genotype_score_min","genotype_score_max","participants_at_risk"]
    tables=[t for t in bundle.tables if t.source_kind=="csv" and t.rel_path.startswith("data/")
            and re.search(r"(?:^|[_-])fig(?:ure)?[_-]?"+re.escape(panel)+r"(?:[_-]|$)",Path(t.rel_path).stem,re.I)
            and set(cols)<=set(t.df.columns)]
    doclines=[i for i,line in enumerate(bundle.readme_text.splitlines(),1)
              if re.search(r"\bfigure\s+"+re.escape(panel)+r"\b",line,re.I)
              and re.search(r"\b(?:counts|extract|csv)",line,re.I)]
    if len(tables)!=1 or tables[0].truncated or not doclines:
        return pending("Falta la tabla de recuentos con procedencia explícita del panel publicado.")
    t=tables[0]
    df=t.df[cols].apply(pd.to_numeric,errors="coerce").sort_values(cols[0])
    if (len(df)!=3 or df.isna().any().any() or not (df%1==0).all().all() or (df<0).any().any()
            or (df[cols[1]]<df[cols[0]]).any() or not df[cols[2]].gt(0).all()):
        return pending("Se requieren tres estratos completos con límites y recuentos enteros.")
    lower,upper,counts=[list(map(int,df[k])) for k in cols]
    bounds=tuple(map(int,bands.groups()[1:]))
    if (upper[0],lower[1],upper[1],lower[2])!=bounds or any(a+1!=b for a,b in zip(upper,lower[1:])):
        return pending("Los límites del panel y los estratos del archivo no identifican la misma población.")
    total=sum(counts)
    if total!=int(match[1]):
        return pending(f"Los estratos suman {total} participantes y el pasaje declara {match[1]}.")
    cites=[src,data_citation(bundle,t),bundle.registry.register_citation("README.md",f":L{doclines[0]}")]
    parts=[]
    for i,(k,printed) in enumerate(zip(counts,match.groups()[1:])):
        actual=Decimal(100*k)/total
        target=Decimal(printed)
        half=Decimal(1).scaleb(target.as_tuple().exponent)/2
        dist=abs(target-actual)
        parts.append(Component(f"Fracción en el intervalo {lower[i]}–{upper[i]}",
                               YES if dist<half else NO if dist>half else OPEN,
                               f"{k}/{total} = {actual:.5f}%. Publicado {printed}%.",cites,"derived_from_results"))
    return parts


def stage_summary(match,sources,cited,bundle,src):
    def pending(reason):
        return [Component("Recuento cruzado por tipo y estadio",OPEN,reason,[src])]
    if len(cited)!=1:
        return pending("No hay una tabla de resumen única para la cita.")
    _,table=cited[0]
    cols=["tumor type","ajcc stage","patients (n)"]
    fields=table.df.rename(columns=lambda k:str(k).strip().lower())
    if table.truncated or fields.columns.duplicated().any() or not set(cols)<=set(fields):
        return pending("Se requieren el tipo tumoral, el estadio AJCC y el conteo por estrato.")
    rosters=[s for s in sources if s.stage_identity and not s.table.truncated and s.table is not table
             and re.search(r"clinical characteristics of (?:the )?cancer patients",s.table.title_note,re.I)
             and "ajcc stage" in {str(c).lower().strip() for c in s.table.df}]
    if len(rosters)!=1:
        return pending("Falta un registro clínico único de pacientes con estadio AJCC.")
    raw=rosters[0].stage_identity[1]
    if len({row[0] for row in raw})!=len(raw):
        return pending("El registro contiene identificadores de paciente repetidos.")
    actual=Counter((site,stage) for _,site,stage,_ in raw)
    expected={}
    totals={}
    site=None
    roman=["I","II","III","IV"]
    for name,stage,count in fields[cols].itertuples(index=False,name=None):
        if not pd.isna(name):
            site=str(name).strip().casefold()
        if not site:
            return pending("Hay una fila sin grupo identificable.")
        try:
            n=Decimal(str(count))
        except InvalidOperation:
            return pending("Hay recuentos no numéricos.")
        if not n.is_finite() or n<0 or n!=n.to_integral_value():
            return pending("Hay recuentos ausentes o fraccionarios.")
        stage=str(stage).strip().upper()
        if stage in roman and (site,stage) not in expected:
            expected[site,stage]=int(n)
        elif (m:=re.fullmatch(r"(IV|III|II|I)[–-](IV|III|II|I)",stage)) and site not in totals:
            totals[site]=(set(roman[roman.index(m[1]):roman.index(m[2])+1]),int(n))
        else:
            return pending("Hay estratos duplicados, sin etiqueta o con notas ambiguas.")
    sites={k[0] for k in actual}
    if sites!=set(totals) or {k[0] for k in expected}!=sites or len(sites)!=number(match[1].lower()):
        return pending("El conjunto de tipos tumorales del pasaje, la tabla y los microdatos difiere.")
    if sum(n for _,n in totals.values())!=len(raw):
        return pending("El número de pacientes identificados difiere del total de los subtotales impresos.")
    parts=[]
    cites=[src,data_citation(bundle,table),data_citation(bundle,rosters[0].table)]
    for site in sorted(sites):
        stages,total=totals[site]
        if {k[1] for k in expected if k[0]==site}!=stages or any(k[1] not in stages for k in actual if k[0]==site):
            return pending("El resumen omite un estadio o su subtotal cubre un intervalo distinto.")
        observed={s:actual[site,s] for s in roman if s in stages}
        declared={s:expected[site,s] for s in observed}
        ok=observed==declared and sum(observed.values())==total
        parts.append(Component(f"Pacientes por estadio · {site}",YES if ok else NO,
                    f"IDs individuales por estadio {observed}. Conteos impresos {declared}, subtotal {total}.",cites))
    return parts
