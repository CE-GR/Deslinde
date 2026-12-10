"""Comprueba conteos factoriales publicados contra las configuraciones individuales."""
from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from engine.verification.tabular_statistics import clean, data_citation, source_page
from engine.verification.measurements import Component, NO, OPEN, YES

NUMBERS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1,13)))
N = r"(?:\d+|" + "|".join(NUMBERS) + r")"
PRODUCT = r"(\d+)\s*[×*∗]\s*(\d+)\s*[×*∗]\s*(\d+)\s*[×*∗]\s*(\d+)"
DESIGN = re.compile(rf"(?:Thus, )?considering ({N}) building forms and ({N}) glazing area variations with "
                    rf"({N}) glazing area distributions each, for ({N}) orientations, we obtained "
                    rf"{PRODUCT}\s*=\s*(\d+) building samples\.", re.I)
TOTAL = re.compile(rf"(?:Therefore, )?in total we studied {PRODUCT}\s*\+\s*(\d+)\s*[×*∗]\s*(\d+)\s*=\s*(\d+) buildings\.", re.I)
ADDITIONAL = re.compile(rf"In addition, we considered ({N}) building forms for (?:the )?({N}) orientations without glazing\.",re.I)
ABSTRACT = re.compile(r"Extensive simulations on (\d+) diverse residential buildings show that\b",re.I)
GEOMETRY = ("relative compactness","surface area","wall area","roof area","overall height")
AXES = ("glazing area","glazing area distribution","orientation")


def number(s):
    return int(s) if s.isdigit() else NUMBERS[s.lower()]


@dataclass
class DesignData:
    levels: tuple
    glazed: int
    zero: int
    citations: list


def design_data(bundle):
    """Resolve physical variables from the article's dictionary before counting levels."""
    schemas=[]
    for p in bundle.main_pdf.pages:
        lines=[clean(x) for x in p.raw_text.splitlines() if x.strip()]
        names={}; repeated=False
        for i, label in enumerate(lines):
            if (label.lower() in (*GEOMETRY,*AXES) and i>0 and i+1<len(lines)
                    and re.fullmatch(r"[a-zA-Z]\w*",lines[i-1]) and lines[i+1].isdigit()):
                key=label.lower()
                if key in names: repeated=True
                names[key]=lines[i-1]
        if set(names)==set((*GEOMETRY,*AXES)) and not repeated and len(set(names.values()))==len(names):
            schemas.append((names,p.page))
    if len(schemas)!=1:
        return None
    names,page=schemas[0]
    cols=[names[k] for k in (*GEOMETRY,*AXES)]
    eligible=[t for t in bundle.tables if t.rel_path.startswith("data/") and t.source_kind in {"xlsx","csv"}
              and set(cols)<=set(t.df.columns)]
    if len(eligible)!=1 or eligible[0].truncated:
        return None
    table=eligible[0]
    frame=table.df[cols].apply(pd.to_numeric,errors="coerce")
    if frame.empty or not np.isfinite(frame).all().all() or frame.duplicated().any():
        return None
    area,distribution,orientation=[names[k] for k in AXES]
    positive=frame.loc[frame[area]>0]
    zero=frame.loc[frame[area]==0]
    if positive.empty or zero.empty or len(positive)+len(zero)!=len(frame):
        return None
    forms = list(cols[:len(GEOMETRY)])
    levels=(len(positive[forms].drop_duplicates()),positive[area].nunique(),
            positive[distribution].nunique(),positive[orientation].nunique())
    # With unique tuples equality to the product implies complete Cartesian coverage.
    if (np.prod(levels)!=len(positive) or zero[distribution].nunique()!=1
            or not set(zero[distribution]).isdisjoint(positive[distribution])
            or set(zero[orientation])!=set(positive[orientation])
            or set(zero[forms].itertuples(index=False,name=None))!=set(positive[forms].itertuples(index=False,name=None))
            or len(zero)!=levels[0]*levels[3]):
        return None
    return DesignData(levels,len(positive),len(zero),[source_page(bundle,page),data_citation(bundle,table)])


def design_statement(text):
    return DESIGN.fullmatch(text) or TOTAL.fullmatch(text) or ADDITIONAL.fullmatch(text) or ABSTRACT.match(text)


def design_components(m, text, page, bundle, src):
    data=design_data(bundle)
    if data is None:
        return [Component("Recuento del diseño",OPEN,"Falta una cuadrícula completa y única de configuraciones con variables identificables.",[src])]
    cites=[src,*data.citations]
    detail=(f"Configuraciones distintas con área positiva: {data.levels} = {data.glazed}. "
            f"Área cero: {data.zero}. Total de filas únicas: {data.glazed+data.zero}.")
    if m.re is ADDITIONAL:
        forms, orientations = number(m[1]), number(m[2])
        observed = (data.levels[0], data.levels[3])
        ok = (forms, orientations) == observed and forms * orientations == data.zero
        return [Component("Diseños sin acristalamiento", YES if ok else NO,
                          f"{observed[0]} geometrías × {observed[1]} orientaciones, "
                          f"{data.zero} combinaciones únicas con área cero.", cites)]
    if m.re is ABSTRACT:
        return [Component("Tamaño de la muestra simulada",YES if int(m[1])==data.glazed+data.zero else OPEN,detail,cites),
                Component("Rendimiento predictivo",OPEN,"Falta reproducir el ajuste y el error fuera de muestra.",[src])]
    if m.re is TOTAL:
        # The terms of a sum have no meaning without the preceding design and zero-area condition.
        body=clean(page.text)
        offset=body.find(text)
        prefix=body[:offset].strip() if offset>=0 and body.count(text)==1 else ""
        sentences=re.split(r"(?<=[.?!])\s+",prefix)
        prev=DESIGN.fullmatch(sentences[-2]) if len(sentences)>=2 else None
        zero=ADDITIONAL.fullmatch(sentences[-1])
        if not prev or not zero:
            return [Component("Alcance de los sumandos",OPEN,"Falta identificar los factores y la condición adicional en las dos frases anteriores.",[src])]
        levels=tuple(map(int,m.groups()[:4]))
        clean_scope=(tuple(number(x) for x in prev.groups()[:4])==data.levels
                     and tuple(map(int,prev.groups()[4:8]))==data.levels and int(prev[9])==data.glazed
                     and (number(zero[1]),number(zero[2]))==(data.levels[0],data.levels[3]))
        if not clean_scope:
            return [Component("Alcance de los sumandos",OPEN,"Las condiciones declaradas previamente difieren de los registros tabulares.",cites)]
        ok=(levels==data.levels and (int(m[5]),int(m[6]))==(data.levels[0],data.levels[3])
            and int(m[7])==data.glazed+data.zero)
    else:
        ok=(tuple(number(x) for x in m.groups()[:4])==data.levels and
            tuple(map(int,m.groups()[4:8]))==data.levels and int(m[9])==data.glazed)
    return [Component("Configuraciones y aritmética del diseño factorial",YES if ok else NO,detail,cites)]

RECIPROCAL_AREA = re.compile(
    r"We remark that the surface area is inversely proportional to RC in this study because of the assumption "
    r"we made when performing the building simulations; hence, we do not elaborate further on discussing both variables\.", re.I)
CUBE_DESIGN = re.compile(r"Taking the elementary cube \(([\d.]+) × ([\d.]+) × ([\d.]+)\) we generated "
                         r"(\d+) building forms where each building form is composed of (\d+) elements "
                         r"\(elementary cubes\)\..*?All the buildings have the same volume, which is ([\d.]+) m3", re.I)


def constant_volume_components(bundle, src):
    from decimal import Decimal
    from openpyxl import load_workbook

    def pending(reason):
        return [Component("Proporcionalidad a volumen constante", OPEN, reason, [src])]

    specs = [(m,p.page) for p in bundle.main_pdf.pages for m in CUBE_DESIGN.finditer(clean(p.raw_text))]
    if len(specs) != 1:
        return pending("Falta una especificación unívoca del número, las dimensiones de los cubos y el volumen común.")
    spec, method_page = specs[0]
    sides = [Decimal(v) for v in spec.group(1,2,3)]
    volume = Decimal(spec[6])
    if min(sides)<=0 or len(set(sides))!=1 or sides[0]**3 * int(spec[5]) != volume:
        return pending("El volumen calculado con los cubos difiere del volumen declarado.")
    design = design_data(bundle)
    if design is None or int(spec[4]) != design.levels[0]:
        return pending("Los registros no cubren el diseño factorial y todas las geometrías declaradas.")
    keys = []
    for page in bundle.main_pdf.pages:
        lines = [clean(line) for line in page.raw_text.splitlines() if line.strip()]
        labels = [k for k, v in enumerate(lines) if v.lower() in {"relative compactness", "surface area"}]
        if len(labels)==2 and all(k and re.fullmatch(r"[A-Za-z]\d+",lines[k-1]) for k in labels):
            keys.append({lines[k].lower():lines[k-1] for k in labels})
    if len(keys)!=1 or len(keys[0])!=2:
        return pending("Falta el diccionario de compacidad y área.")
    rc, area = [keys[0][k] for k in ("relative compactness", "surface area")]
    tables = [t for t in bundle.tables if t.rel_path.startswith("data/") and t.source_kind=="xlsx"
              and {rc,area}<=set(t.df)]
    if len(tables)!=1 or tables[0].truncated:
        return pending("Falta un libro completo que declare la precisión de las mediciones.")
    t=tables[0]
    wb=load_workbook(bundle.folder/t.rel_path,read_only=True,data_only=True)
    try:
        sheet=wb[t.sheet_or_object]
        header=next(sheet.iter_rows(min_row=t.header_line,max_row=t.header_line,values_only=True))
        if header.count(rc)!=1 or header.count(area)!=1:
            return pending("Las coordenadas de las variables son ambiguas.")
        records=[]
        for row in sheet.iter_rows(min_row=t.header_line+1,max_row=t.header_line+len(t.df)):
            x,y=row[header.index(rc)],row[header.index(area)]
            if (not isinstance(x.value,(int,float)) or not isinstance(y.value,(int,float))
                    or not re.fullmatch(r"0\.0+",x.number_format) or min(x.value,y.value)<=0):
                return pending("Falta una precisión decimal declarada para cada medición de compacidad.")
            records.append((Decimal(str(x.value)),Decimal(str(y.value)),len(x.number_format)-2))
    finally:
        wb.close()
    if len(records)!=design.glazed+design.zero or len({r[1] for r in records})!=int(spec[4]):
        return pending("El número de mediciones o de áreas no coincide con el diseño.")
    # The area of a cube of equal volume supplies K independently of the observed X and Y.
    # Compare K^3 = 216 V^2 to the open rounding interval, using exact decimals.
    cube_area_cubed = 216 * volume**2
    for compactness,surface,places in records:
        half = Decimal(1).scaleb(-places)/2
        if ((compactness-half)*surface)**3 >= cube_area_cubed or ((compactness+half)*surface)**3 <= cube_area_cubed:
            return pending("Una medición está fuera de la proporción inversa a la precisión documentada, o en el límite de redondeo.")
    return [Component("Relación área–compacidad en los diseños simulados", YES,
                      f"Volumen común {volume} m³. Para cada una de las {len(records)} filas y las {spec[4]} formas, "
                      "el cociente entre el área del cubo de igual volumen y el área medida reproduce la compacidad "
                      "con la precisión declarada por cada celda. Se comprobó la relación en los diseños simulados.",
                      list(dict.fromkeys([src,source_page(bundle,method_page),*design.citations])))]
