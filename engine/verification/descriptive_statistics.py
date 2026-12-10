"""Recálculo de medias, desviaciones y correlaciones de datos x/y por grupo."""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_EVEN
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from engine.verification.measurements import Component, YES, OPEN, NO

HEADING = re.compile(r"(?im)^\s*(?:abstract|introduction|background|methods|results|discussion|conclusions?|references)\s*$")
CAPTION = re.compile(r"(?im)^[ \t]*(?:fig(?:ure)?\.?)[ \t]+(\d+[a-z]?)[.:][ \t]+")
FORMULA = re.compile(
    r"(?<!\w)(?P<name>[xy][\s\u0304\u033f\u035e]*[\u0304\u033f\u035e]|mean[ _]+[xy]|[xy][ _]+mean|sd[ _]?[xy]|[xy][ _]sd|pearson(?:['’]s)?\s+(?:r|correlation))"
    r"\s*=\s*(?P<value>[+−-]?(?:\d+\.\d+|\d+|\.\d+))(?![\w.]\d|\w)", re.I)
GENERIC = {"dataset","data","values","table","results","dataset1","points","file","long","datafile","samples"}
NUMBER = {"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10}


@dataclass
class Caption:
    figure: str
    text: str
    start: int
    end: int


def captions(text):
    found = []
    for match in CAPTION.finditer(text):
        stop = re.search(r"\n\s*\n", text[match.end():])
        end = match.end() + stop.start() if stop else len(text)
        for boundary in (HEADING.search(text, match.end(), end), CAPTION.search(text, match.end(), end)):
            if boundary:
                end = min(end, boundary.start())
        fragment = " ".join(text[match.start():end].split())
        if len(fragment) < 1800 and FORMULA.search(fragment):
            found.append(Caption(match[1], fragment, match.start(), end))
    return found


def normalized(text):
    return unicodedata.normalize("NFKC",text).casefold()


def _linked_tables(bundle, page, cap):
    # Only the caption and sentences referring to this exact figure can identify
    # a dataset. Never choose a table by how closely its numbers match.
    scope = [cap.text]
    rest = page.text[:cap.start] + "\n\n" + page.text[cap.end:]
    for paragraph in re.split(r"\n\s*\n", rest):
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(paragraph.split())):
            figures = re.findall(r"\bfig(?:ure)?\.?\s+(\d+[a-z]?)\b", sent, re.I)
            if figures == [cap.figure] and len(sent) < 650:
                scope.append(sent)
    linked = []
    for table in bundle.tables:
        names = [Path(table.rel_path).stem, table.sheet_or_object]
        # Treat each stem as an entire identifier, not a common substring.
        aliases = [normalized(n) for n in names if len(n)>=4 and normalized(n) not in GENERIC and not re.fullmatch(r"(?:table|sheet)\s*s?\d+",n,re.I)]
        if any(re.search(r"(?<!\w)"+re.escape(alias)+r"(?!\w)", normalized(s)) for alias in aliases for s in scope):
            linked.append(table)
    return linked


def _metric(token):
    name = normalized(token)
    if name.startswith("pearson"):
        return "r"
    axis = "x" if "x" in name else "y"
    return ("sd_" if "sd" in name else "mean_") + axis


def _convention(values, reported, rule):
    unit = Decimal(1).scaleb(reported.as_tuple().exponent)
    for value in values:
        # Recover exact decimal boundaries obscured only by floating-point
        # arithmetic (e.g. Pearson r = -0.9999999999999999 for two points).
        boundary = float(Decimal(str(value)).quantize(unit, rounding=ROUND_HALF_EVEN))
        if abs(value - boundary) <= 4 * abs(np.spacing(value)):
            value = boundary
        if Decimal(str(value)).quantize(unit, rounding=rule) != reported:
            return False
    return True


def audit_caption(bundle, page, cap, source):
    def pending(reason):
        return [Component(f"Figura {cap.figure}", OPEN, reason, [source])]
    tables = _linked_tables(bundle,page,cap)
    if len(tables)!=1:
        return pending("No se pudo asociar inequívocamente esta figura con una tabla local por su nombre o una referencia del manuscrito.")
    table = tables[0]
    cite = bundle.registry.register_citation(table.rel_path,table.locator_string)
    cols = {normalized(str(c)):c for c in table.df.columns}
    group_cols = [cols[g] for g in ("dataset","group","series") if g in cols]
    if not {"x","y"} <= cols.keys() or len(group_cols)!=1:
        return pending("La tabla vinculada necesita columnas x, y y una única columna de grupo.")
    df = table.df[[group_cols[0],cols["x"],cols["y"]]].copy()
    df.columns = ["group","x","y"]
    df[["x","y"]] = df[["x","y"]].apply(pd.to_numeric,errors="coerce")
    if df.isna().any().any() or not np.isfinite(df[["x","y"]]).all().all():
        return pending("Hay coordenadas o identificadores ausentes o inválidos. Se requiere resolver el denominador.")
    groups=df.groupby("group",observed=True)
    sizes=groups.size()
    if len(sizes)<2 or sizes.min()<2:
        return pending("Se necesitan dos o más grupos con al menos dos observaciones cada uno.")
    expected=re.search(r"\b(\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:datasets|groups|series)\b",cap.text,re.I)
    if expected:
        number=expected[1].lower()
        if len(sizes)!=(int(number) if number.isdigit() else NUMBER[number]):
            return pending(f"El pasaje declara {number} grupos y el archivo contiene {len(sizes)}.")
    group_values = {}
    for name, frame in groups:
        x,y=frame.x,frame.y
        group_values[str(name)] = {"mean_x":x.mean(),"mean_y":y.mean(),"sd_x":x.std(),"sd_y":y.std(),
                                   "r": x.corr(y) if x.nunique()>1 and y.nunique()>1 else float("nan")}
    # A whole caption is resolvable only when the recognized grammar accounts
    # for its full assertion, population and named table.
    residual = FORMULA.sub("STAT", cap.text[CAPTION.match(cap.text).end():])
    aliases = [re.escape(n) for n in (Path(table.rel_path).stem, table.sheet_or_object) if n]
    names = "(?:" + "|".join(aliases) + ")"
    count = r"(?:[0-9]+|two|three|four|five|six|seven|eight|nine|ten)"
    complete = re.fullmatch(
        rf"(?:in (?:the )?{names}(?: dataset| data)?,? )?(?:all )?{count} (?:groups|datasets|series) "
        rf"(?:in (?:the )?{names}(?: dataset| data)? )?(?:each )?(?:have|had|show) "
        r"(?:the following (?:statistics|values):? )?STAT(?:(?:,? and |, )STAT)*[.]?",
        residual, re.I,
    ) and re.search(rf"(?<!\w){names}(?!\w)", residual, re.I)
    parts=[]
    for match in FORMULA.finditer(cap.text):
        key=_metric(match["name"])
        declared=Decimal(match["value"].replace("−","-"))
        vals=[float(d[key]) for d in group_values.values()]
        if not all(np.isfinite(vals)):
            parts.append(Component(match.group(),OPEN,"Estadístico indefinido en al menos un grupo.",[source,cite]))
            continue
        rounded=_convention(vals,declared,ROUND_HALF_EVEN)
        truncated=_convention(vals,declared,ROUND_DOWN)
        rule=normalized(cap.text)
        desc=(f"{len(vals)} grupos, {len(df)} filas. Mínimo {min(vals):.7g}, máximo {max(vals):.7g}. "
              f"Todos coinciden por redondeo al par: {'sí' if rounded else 'no'}. Por truncamiento: {'sí' if truncated else 'no'}.")
        if key.startswith("sd"):
            desc+=" DE muestral (n−1)."
        status=YES if rounded and truncated else OPEN
        if complete and not rounded and not truncated and not key.startswith("sd"):
            status = NO
        if key.startswith("sd") and "sample" not in rule and status == YES:
            axis = key[-1]
            population = [float(frame[axis].std(ddof=0)) for _,frame in groups]
            if not (_convention(population, declared, ROUND_HALF_EVEN) and _convention(population, declared, ROUND_DOWN)):
                status = OPEN
                desc += " La elección del denominador cambia la comparación."
        if re.search(r"\btruncated to (?:[0-9]+|two|three) decimal places\b",rule) and not re.search(r"\b(?:not|never)\b",rule):
            status=YES if truncated else NO
        # An undocumented SD estimator or incomplete set of groups does not
        # establish a contradiction with the study.
        if status==NO and (not expected or key.startswith("sd") and "sample" not in rule):
            status=OPEN
        parts.append(Component(f"{match['name'].strip()} = {declared} · grupos disponibles",status,desc,[source,cite]))
    # These scalar checks cover only the explicit measurements in the caption.
    if not complete:
        parts.append(Component("Alcance de la figura",OPEN,"Quedan por comprobar las características gráficas y la correspondencia completa de los grupos publicados.",[source,cite]))
    return parts


def paired_model_components(text, tables, registry, source):
    """Concordancia documental de ambas variantes del mismo modelo en una sola fila."""
    if not re.search(r"\b(?:c[ -]statistic|auc)\b", text, re.I):
        return None
    number = r"(0?\.\d+|1\.0+)"
    pair = re.search(number + r"\s+without\s+(?:the\s+)?[\w -]{0,35}?score\s+and\s+" + number + r"\s+with\s+(?:the\s+)?(?:[\w-]+\s+)?score\b", text, re.I)
    if not pair:
        return None
    metric = "c_statistic" if re.search(r"\bc[ -]statistic\b",text,re.I) else "auc"
    options = []
    for table in tables:
        cols={str(c).strip().lower():c for c in table.df.columns}
        keys=("model", metric+"_without_score", metric+"_with_score")
        if not all(k in cols for k in keys):
            continue
        for offset, (_, row) in enumerate(table.df.iterrows(),1):
            try:
                values=[float(row[cols[k]]) for k in keys[1:]]
            except (TypeError, ValueError):
                continue
            if not all(np.isfinite(values)):
                continue
            if all(abs(Decimal(str(val))-Decimal(raw)) <= Decimal(1).scaleb(Decimal(raw).as_tuple().exponent)/2
                   for val,raw in zip(values,pair.groups())):
                label=str(row[cols["model"]])
                loc=table.locator_string
                if table.source_kind=="csv":
                    # Only claim a physical row when the file has one header and
                    # exactly one physical line per data record.
                    if registry.line_counts.get(table.rel_path)==len(table.df)+1:
                        loc=f":L{offset+1}"
                cite=registry.register_citation(table.rel_path,loc)
                options.append((label,values,cite))
    if len(options)!=1:
        return [Component("Par de puntuaciones del modelo",OPEN,"Se necesita una fila única que contenga ambas variantes.",[source])]
    label,values,cite=options[0]
    parts=[Component(f"Concordancia tabular · {tag}", YES, f"Fila «{label}», {metric} {tag}: {val}.", [source,cite], "table_agreement")
           for tag,val in zip(("sin puntuación","con puntuación"),values)]
    parts.append(Component("Reproducción del modelo",OPEN,"La pareja coincide con la tabla resumen. La identificación completa de covariables y el reajuste requieren información adicional.",[source,cite]))
    return parts
