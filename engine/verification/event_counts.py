"""Distribuciones de eventos por muestra en dos tablas enlazadas por identificador."""
from collections import Counter, defaultdict
from decimal import Decimal
import re

from engine.verification.tabular_statistics import data_citation
from engine.verification.measurements import Component, YES, NO, OPEN, clinical_rows

COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
N = r"(?:[1-9]\d*|one|two|three|four|five)"
P = r"(?:100|[1-9]?\d)(?:\.\d+)?"
FREQUENCIES = re.compile(
    rf"(?:In practice, )?(?:(?P<comparison>the panel performed considerably better), detecting|"
    rf"(?:the panel|we) detected) at least (?P<lo>{N}) mutations? in (?P<p1>{P})%, "
    rf"(?P<eq>{N}) mutations? in (?P<p2>{P})%, and more than (?P<gt>{N}) mutations? in "
    rf"(?P<p3>{P})% of the (?P<n>\d+) (?:cancers|tumors) evaluated in our study "
    r"\((?:[^()]{0,100}?[;,:] (?:and )?)?table S?\d+\)\.", re.I)
NEGATIVE = {"no mutations detected", "no mutation detected", "no mutations identified"}
NO_SPECIMEN = {"not applicable","not available"}


def number(raw):
    return int(raw) if raw.isdigit() else COUNT_WORDS[raw.lower()]


def column(table, *names):
    hits=[c for c in table.df if str(c).strip().casefold().rstrip("* #") in names]
    return hits[0] if len(hits)==1 else None


def code(value):
    return str(value).strip().strip("†‡").strip().casefold()


def record_counts(match, cited_tables, bundle, src):
    cites=[src]
    def pending(reason):
        return [Component("Distribución de eventos por muestra",OPEN,reason,cites.copy())]
    if len(cited_tables)!=1:
        return pending("Falta una tabla única de eventos citada por el pasaje.")
    _, events=cited_tables[0]
    if not re.search(r"\bmutations identified in primary tumou?rs\b", events.title_note, re.I):
        return pending("La tabla citada no identifica el tipo de muestra ni de evento.")
    cites.append(data_citation(bundle,events))
    ledger=[]
    for t in bundle.tables:
        if t.rel_path!=events.rel_path or not re.search(r"\bclinical characteristics of (?:the )?cancer patients\b",t.title_note,re.I):
            continue
        cols=[column(t,c) for c in ("patient id","primary tumor sample id","tumor type")]
        if None not in cols:
            ledger.append((t,cols))
    if len(ledger)!=1:
        return pending("Se requiere un único registro clínico que identifique individuos y muestras primarias.")
    roster, rcols=ledger[0]
    cites.append(data_citation(bundle,roster))
    ecols=[column(events,c) for c in ("patient id","sample id","tumor type","mutation identified in tumor tissue")]
    if None in ecols or events.truncated or roster.truncated:
        return pending("Faltan campos de identidad o hay una tabla truncada.")
    r=clinical_rows(roster,rcols[0],rcols[1:])
    e=clinical_rows(events,ecols[0],ecols[1:])
    if r is None or e is None or r[rcols].isna().any().any() or e[ecols].isna().any().any():
        return pending("Hay filas incompletas o notas que no se pueden separar del registro.")
    population={}
    subjects=set()
    samples=set()
    for pid,sid,site in r[rcols].itertuples(index=False,name=None):
        pid,sid,site=map(code,(pid,sid,site))
        if sid in NO_SPECIMEN:
            continue
        if not all((pid,sid,site)) or pid in subjects or sid in samples or site in {"normal","control","healthy"}:
            return pending("La unidad de observación o la asignación del espécimen tumoral es ambigua.")
        population[pid,sid]=site
        subjects.add(pid)
        samples.add(sid)
    n=len(population)
    if n != int(match['n']) or not n:
        return pending("El número de especímenes identificados difiere del denominador publicado.")
    by_sample=defaultdict(set)
    notation={}
    for pid,sid,site,event in e[ecols].itertuples(index=False,name=None):
        pid,sid,site,event=map(code,(pid,sid,site,event))
        if population.get((pid,sid))!=site or not event or event in NO_SPECIMEN|{"na","unknown","not tested","n/a"}:
            return pending("Un registro de eventos carece de una muestra, diagnóstico o decisión identificable.")
        if event not in NEGATIVE:
            site_ids=re.findall(r"\b([cg])\.([*\d-][\w+*>_-]*)",event,re.I)
            gene=event.split()[0]
            if len(site_ids)!=1 or not re.fullmatch(r"[a-z][\w.-]*",gene):
                return pending("La anotación no identifica una variante o una observación negativa explícita.")
            system,position=site_ids[0]
            if notation.setdefault((pid,sid,gene),system)!=system:
                return pending("Un mismo gen y muestra usan dos sistemas de coordenadas sin mapa de equivalencia.")
            event=f"{gene} {system}.{position}"
        if event in by_sample[pid,sid]:
            return pending("Hay filas de eventos duplicadas y su unidad es ambigua.")
        by_sample[pid,sid].add(event)
    if any(variants & NEGATIVE and len(variants)!=1 for variants in by_sample.values()):
        return pending("Una misma muestra presenta anotaciones incompatibles.")
    counts=Counter(len(variants-NEGATIVE) for variants in by_sample.values())
    missing=n-len(by_sample)
    results=[]
    conditions=[("Al menos", "lo","p1",lambda x,k:x>=k),("Exactamente","eq","p2",lambda x,k:x==k),
                ("Más de","gt","p3",lambda x,k:x>k)]
    for name,threshold,pct,meets in conditions:
        k=number(match[threshold])
        num=sum(v for x,v in counts.items() if meets(x,k))
        rate=Decimal(100*num)/n
        reported=Decimal(match[pct])
        half=Decimal(1).scaleb(reported.as_tuple().exponent)/2
        distance=abs(rate-reported)
        state=YES if distance<half else OPEN
        if distance>half and (not missing or (name!="Exactamente" and rate>reported+half)):
            state=NO
        detail=(f"{num}/{n} = {rate:.4f}% en la tabla de eventos. Publicado {reported}%. "
                f"Distribución de recuentos por espécimen con registro: {dict(sorted(counts.items()))}.")
        if missing:
            detail+=f" {missing} especímenes del registro clínico sin fila en la tabla de eventos."
        results.append(Component(f"{name} {k} mutaciones registradas",state,detail,cites.copy(),"derived_from_results"))
    if missing:
        results.append(Component("Cobertura del registro de eventos",OPEN,
            f"{len(by_sample)} de {n} tumores tienen alguna anotación. Faltan las llamadas o negativos explícitos de los demás.",cites.copy()))
    if match["comparison"]:
        results.append(Component("Comparación con el rendimiento esperado",OPEN,
                                 "Falta reproducir la estimación comparadora del pasaje anterior.",[src]))
    return results
