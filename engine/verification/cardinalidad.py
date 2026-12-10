"""Lee tablas de cardinalidades y contrasta los valores distintos con los registros."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

import numpy as np
import pandas as pd

from engine.verification.tabular_statistics import SAMPLE_N, clean, data_citation, source_page
from engine.verification.measurements import Component, NO, OPEN, YES

HEADER = re.compile(r"Number of (?:(possible)|(distinct observed|observed distinct|unique observed)) values", re.I)
SCOPE = re.compile(r"Although (\d+) different (?P<units>[a-z]+) were simulated, in some cases the output "
                   r"variables of different (?P=units) (?:(?:might|can) coincide|coincide|coincided)\.", re.I)
ID = re.compile(r"[a-zA-Z][\w-]{0,30}")
LABEL = re.compile(r"[A-Za-z][A-Za-z ()/-]{0,80}")


@dataclass
class Cardinalities:
    page: int
    label: str
    text: str
    rows: list
    sample_size: int
    possible: bool
    output_statement: str = ""


def cardinality_tables(page):
    lines = [clean(x) for x in page.raw_text.splitlines() if x.strip()]
    for i, line in enumerate(lines):
        h = HEADER.fullmatch(line)
        if (not h or i < 4 or lines[i-1].lower() != "input or output variable"
                or lines[i-2].lower() not in {"mathematical representation", "variable id", "variable"}
                or not re.fullmatch(r"Table \d+", lines[i-4], re.I)
                or not lines[i-3].endswith(".")):
            continue
        pos, rows = i+1, []
        while (pos+2 < len(lines) and ID.fullmatch(lines[pos]) and
               LABEL.fullmatch(lines[pos+1]) and re.fullmatch(r"[1-9]\d*",lines[pos+2])):
            rows.append((lines[pos], lines[pos+1], int(lines[pos+2])))
            pos += 3
        # A qualifying caption/footnote or an unparsed row is not a complete table.
        remainder = " ".join(lines[pos:])
        remainder = re.sub(r"^Following the classical mathematical convention,[^.]*\. ", "", remainder, flags=re.I)
        scope = SCOPE.match(remainder)
        if not scope or len(rows)<2 or len({key.casefold() for key,_,_ in rows}) != len(rows):
            continue
        yield Cardinalities(page.page,lines[i-4],f"{lines[i-4]}. {lines[i-3]}",rows,int(scope[1]),bool(h[1]),scope[0])


def check_cardinalities(claim, bundle, src):
    def pending(message, cites):
        return [Component("Recuento de valores distintos",OPEN,message,cites)]

    sizes = [(int(m[1] or m[2]),p.page) for p in bundle.main_pdf.pages
             for m in SAMPLE_N.finditer(clean(p.text))]
    if {n for n,_ in sizes} != {claim.sample_size}:
        return pending("El tamaño de esta tabla debe concordar con la muestra completa declarada.",[src])
    fields = [k.casefold() for k,_,_ in claim.rows]
    tables = [t for t in bundle.tables if t.source_kind in {"csv","xlsx","xls"} and t.rel_path.startswith("data/")
              and set(fields) <= {str(c).casefold() for c in t.df}]
    if len(tables)!=1:
        return pending("Se requiere un registro único con las mismas variables de entrada y de salida.",[src])
    table=tables[0]
    cites=[src,data_citation(bundle,table),source_page(bundle,sizes[0][1])]
    cols=[str(c).casefold() for c in table.df]
    if table.truncated or len(table.df)!=claim.sample_size or any(cols.count(k)!=1 for k in fields):
        return pending("El registro está incompleto o sus encabezados son ambiguos.",cites)
    parts=[]
    for (key,name,expected),field in zip(claim.rows,fields):
        values=table.df.iloc[:,cols.index(field)]
        try:
            numeric = {Decimal(str(v)) for v in values}
        except (ValueError, InvalidOperation):
            return pending("Hay valores no numéricos en una variable de la simulación.",cites)
        if not all(v.is_finite() for v in numeric):
            return pending("Hay valores ausentes o no finitos en los registros.",cites)
        actual=len(numeric)
        verdict=YES if actual==expected else NO
        detail=f"{actual} valores distintos en {len(values)} registros. Publicado {expected}."
        if actual!=expected and claim.possible:
            verdict=OPEN
            # Sensitivity analysis at the modal stored precision, never evidence of author intent.
            precisions=[max(0,-Decimal(str(v)).normalize().as_tuple().exponent) for v in values]
            decimal_places=max(set(precisions),key=lambda d:(precisions.count(d),d))
            if decimal_places<max(precisions):
                rounded=len({round(v,decimal_places) for v in numeric})
                detail+=f" A la precisión más frecuente ({decimal_places} decimales) hay {rounded}."
            detail+=" Falta precisar la convención del recuento publicado."
        parts.append(Component(f"{claim.label} · {key} ({name})",verdict,detail,cites))
    return parts


def repeated_outputs(claim, bundle, src):
    """Compare full output tuples across distinct complete input configurations."""
    def pending(reason):
        return [Component("Salidas compartidas entre diseños", OPEN, reason, [src])]

    page = next(p for p in bundle.main_pdf.pages if p.page == claim.page)
    convention = ("Following the classical mathematical convention, we use X to denote input variables "
                  "and y to denote output variables.")
    if convention.casefold() not in clean(page.text).casefold():
        return pending("El diccionario no identifica qué columnas representan entradas y salidas.")
    fields = [key.casefold() for key,_,_ in claim.rows]
    ins = [k for k in fields if re.fullmatch(r"x\d+",k)]
    outs = [k for k in fields if re.fullmatch(r"y\d+",k)]
    sizes = {int(m[1] or m[2]) for p in bundle.main_pdf.pages for m in SAMPLE_N.finditer(clean(p.text))}
    if not ins or not outs or len(ins)+len(outs)!=len(fields) or sizes!={claim.sample_size}:
        return pending("Falta el tamaño de muestra o la asignación completa de columnas.")
    matches = [t for t in bundle.tables if t.source_kind in {"csv","xlsx","xls"} and t.rel_path.startswith("data/")
               and set(fields) <= {str(c).casefold() for c in t.df}]
    if len(matches)!=1 or matches[0].truncated:
        return pending("Se necesita una única tabla completa de simulaciones.")
    t=matches[0]
    data=t.df.rename(columns=lambda c:str(c).casefold())
    if data.columns.duplicated().any() or len(data)!=claim.sample_size:
        return pending("Hay nombres de variable ambiguos o falta parte de la muestra.")
    values=data[fields].apply(pd.to_numeric,errors="coerce")
    if not np.isfinite(values.to_numpy()).all() or values.duplicated(ins).any():
        return pending("Hay valores ausentes o configuraciones de entrada repetidas.")
    unique=len(values[outs].drop_duplicates())
    tied=values.duplicated(outs,keep=False)
    detail=f"{len(values)} configuraciones de entrada distintas y {unique} combinaciones de salida. "
    if tied.any():
        first=values.loc[tied,outs].iloc[0]
        witness=values.loc[values[outs].eq(first).all(axis=1),ins+outs].iloc[:2]
        detail+=f"Dos diseños con idénticos resultados: {witness.to_dict(orient='records')}."
    status = YES if tied.any() else NO
    if not tied.any() and re.search(r"\b(?:might|can) coincide\b",claim.output_statement,re.I):
        status = OPEN
        detail += "No hay coincidencias observadas para evaluar la posibilidad mencionada."
    return [Component("Salidas compartidas entre diseños", status,detail,
                      [src,data_citation(bundle,t)])]
