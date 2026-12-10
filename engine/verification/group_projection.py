"""Reproduce medias de un índice lineal desde observaciones y coeficientes publicados."""
from dataclasses import dataclass
from decimal import Decimal
import re

from engine.verification.tabular_statistics import clean, data_citation, source_page
from engine.ingestion import ocr_pdf_page
from engine.verification.measurements import Component, NO, OPEN, YES

# Historical decimal separators are recognized only inside a numeric slot.
NUM = r"\d+(?:[.·°:\-]\d+)?"
SIGN = r"[+−—-]"
TERM = rf"\s*({SIGN})\s*\(({NUM})\)\s*\(({NUM})\)"
EXPRESSION = re.compile(rf"(?P<base>{NUM})(?P<terms>(?:{TERM}){{1,12}})\s*=\s*"
                        rf"(?P<sign>{SIGN})?\s*(?P<result>{NUM})\s*(?P<unit>[a-z]{{1,5}})\b", re.I)
GROUP = r"[a-z][a-z-]*"
LEAD = re.compile(rf"If\s*in this expression we substitute the values observed in ({GROUP}) "
                  r"(?:plants|samples|specimens), the mean, as found from the values in "
                  r"(Table [A-Z\d]+), is\s+", re.I)
SECOND = re.compile(rf"[.,;\s]+for ({GROUP}), (?:on the contrary, )?we have\s+", re.I)
GAP = re.compile(rf"The difference between the (?:average values|means) of the compound measurements "
                 rf"(?:being thus|was|is) ({NUM}) ([a-z]+)\.", re.I)
CAPTION = re.compile(r"observed means for two (?:species|groups) and their difference \(([a-z]+)\.?\)", re.I)
HEADER = re.compile(rf"({GROUP})\s+({GROUP})\s+Difference(?:\s*\([^()]*\))?", re.I)
ROW = re.compile(rf"([A-Za-z][A-Za-z -]*?)(?:\s+\([^()]+\))?\s+({NUM})\s+({NUM})\s+"
                 rf"(?:{SIGN}\s*)?{NUM}")
COUNT = r"(?:\d+|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|one hundred)"
WORDS = dict(zip("ten twenty thirty forty fifty sixty seventy eighty ninety".split(),range(10,100,10)))
WORDS["one hundred"] = 100


def decimal(raw):
    return Decimal(re.sub(r"[·°:\-]", ".", raw))


def sign(raw):
    return -1 if raw and raw != "+" else 1


@dataclass
class Equation:
    means: tuple
    weights: tuple
    result: Decimal
    unit: str

    @classmethod
    def read(cls, match):
        terms = re.findall(TERM, match["terms"])
        means = (decimal(match["base"]), *(decimal(v) for _, v, _ in terms))
        weights = (Decimal(1), *(sign(s) * decimal(w) for s, _, w in terms))
        return cls(means, weights, sign(match["sign"]) * decimal(match["result"]), match["unit"].lower())


def equations(text):
    a = LEAD.match(text)
    if not a:
        return None
    b = EXPRESSION.match(text, a.end())
    c = SECOND.match(text, b.end()) if b else None
    d = EXPRESSION.match(text, c.end()) if c else None
    if not d or text[d.end():].strip() != ".":
        return None
    return (a[1].lower(), c[1].lower()), a[2], (Equation.read(b), Equation.read(d))


def rounded_result(value, printed):
    half = Decimal(1).scaleb(printed.as_tuple().exponent) / 2
    diff = abs(value - printed)
    return YES if diff < half else OPEN if diff == half else NO


def definition(bundle, groups, label):
    # Resolve the cited experiment and its denominator independently of the scores.
    method = re.compile(rf"\b{re.escape(label)} shows measurements of (?:the \w+ of )?({COUNT}) "
                        r"(?:plants|samples|specimens) each of the two (?:species|groups) ([^,;.]{0,60}"
                        r"(?:\.[^,;]{0,30})?)", re.I)
    sizes = []
    for page in bundle.main_pdf.pages:
        for m in method.finditer(clean(page.text)):
            halves = re.split(r"\s+and\s+", m[2], flags=re.I)
            if len(halves) != 2 or any(not re.search(r"\b"+re.escape(g)+r"\s*$", part, re.I)
                                       for g, part in zip(groups, halves)):
                continue
            token = m[1].lower()
            sizes.append((int(token) if token.isdigit() else WORDS[token], page.page))
    schemas = []
    for page in bundle.main_pdf.pages:
        lines = page.text.splitlines()
        for i, line in enumerate(lines):
            cap = CAPTION.search(line)
            if not cap:
                continue
            tail = [line.strip() for line in lines[i+1:] if line.strip()]
            head = HEADER.fullmatch(tail[0]) if tail else None
            if not head or set(s.casefold() for s in head.groups()) != set(groups):
                continue
            items = []
            for line in tail[1:]:
                row = ROW.fullmatch(line)
                if not row:
                    break
                by_group = {g.casefold(): decimal(v) for g, v in zip(head.groups(), row.group(2,3))}
                items.append((clean(row[1]).casefold(), tuple(by_group[g] for g in groups)))
            if items:
                schemas.append((items, cap[1].lower(), page.page))
    if len(sizes) == len(schemas) == 1:
        return *sizes[0], *schemas[0]
    return None


def concordant_scan(page, bundle, eqs, unit):
    if not page.ocr_used:
        return all(e.unit == unit for e in eqs), ""
    alternate = ocr_pdf_page(bundle.folder/bundle.main_pdf.rel_path, page.page,
                             scanned=True, block_reading=True)
    flat = clean(alternate)
    start = LEAD.search(flat)
    m1 = EXPRESSION.match(flat, start.end()) if start else None
    mid = SECOND.match(flat, m1.end()) if m1 else None
    m2 = EXPRESSION.match(flat, mid.end()) if mid else None
    if not m2:
        return False, alternate
    for a, b in zip(eqs, (Equation.read(m1), Equation.read(m2))):
        if (a.means, a.weights, a.result) != (b.means, b.weights, b.result) or a.result.as_tuple() != b.result.as_tuple():
            return False, alternate
        # Require at least one legible reading of the declared unit on each equation.
        # Permit only the open-c glyph error when a second reading resolves cm.
        units = {a.unit,b.unit}
        if units != {unit} and not (unit == "cm" and units == {"cm","om"}):
            return False, alternate
    return True, alternate


def declared_weights(page, alternate, first_variable, weights):
    """Check the coefficients independently of the two reported substitutions."""
    signed = r"[+−-]?\d+(?:\.\d+)?"
    vector = re.compile(rf"\b(?:Index|Score) weights in variable order:\s*"
                        rf"({signed}(?:,\s*{signed})+)\.(?=\s|$)",re.I)
    printed = vector.findall(page.text)
    if printed:
        return (len(printed)==1 and (not page.ocr_used or vector.findall(alternate)==printed)
                and tuple(Decimal(x.strip().replace("−","-")) for x in printed[0].split(","))==weights)
    heading = re.compile(r"with the coefficients of our compound, we have\s*\n",re.I)
    unity = r"coefficient of "+re.escape(first_variable)+r" to be unity"
    row = re.compile(rf"({NUM})((?:{TERM}){{1,12}})\s*=")
    def other_products(body):
        head = heading.search(body)
        if not head or not re.search(unity,clean(body),re.I):
            return {}
        found = {}
        for line in body[head.end():].lstrip().splitlines():
            if not line.strip():
                break
            m=row.match(line.strip())
            if m:
                values = tuple(sign(s)*decimal(w) for s,_,w in re.findall(TERM,m[2]))
                found.setdefault(decimal(m[1]),set()).add((Decimal(1),*values))
        return found
    primary = other_products(page.text)
    secondary = other_products(alternate) if page.ocr_used else primary
    shared = {v for base,values in primary.items() for v in values & secondary.get(base,set())}
    return shared=={weights}


@dataclass
class Projection:
    parts: list
    scores: list
    alternate: str = ""
    unit: str = ""
    group_size: int = 0
    within_ss: Decimal = Decimal(0)
    scope_page: int = 0
    dimensions: int = 0


def reproduce(text, page, bundle, source):
    groups, label, eqs = equations(text)
    cites = [source]

    def pending(message):
        return Projection([Component("Medias de la proyección lineal", OPEN, message, cites.copy())], [])

    if not page.ocr_used and re.search(r"\d[-°:]\d", text):
        return pending("El separador numérico admite más de una lectura.")
    scope = definition(bundle, groups, label)
    if len(set(groups)) != 2 or not scope:
        return pending("Se necesita la población por grupo y una tabla inequívoca de variables ordenadas con unidad.")
    n, scope_page, schema, unit, table_page = scope
    cites.extend(source_page(bundle,p) for p in (scope_page, table_page))
    if n < 2 or eqs[0].weights != eqs[1].weights or len(schema) != len(eqs[0].weights):
        return pending("La misma proyección debe identificar todas las variables en ambos grupos.")
    features = [key for key,_ in schema]
    def field(key):
        return re.sub(r"[_\s-]+", " ", str(key).strip().casefold())
    candidates = []
    for table in bundle.tables:
        if not table.rel_path.startswith("data/") or table.source_kind not in ("csv","xlsx","xls"):
            continue
        keys = [field(c) for c in table.df]
        group_cols = [c for c in table.df if field(c) in {"species","group","group name"}]
        if all(k in keys for k in features) and group_cols:
            candidates.append((table, keys, group_cols))
    if len(candidates) != 1:
        return pending("Falta una tabla única con observaciones individuales y los campos nombrados.")
    table, keys, group_cols = candidates[0]
    cites.append(data_citation(bundle,table))
    if table.truncated or len(group_cols)!=1 or len(set(features)) != len(features) or any(keys.count(k)!=1 for k in features):
        return pending("Hay truncación, encabezados ambiguos o variables repetidas.")
    labels = table.df[group_cols[0]].astype("string").str.strip().str.casefold()
    if labels.isna().any() or labels.eq("").any():
        return pending("Hay observaciones sin grupo identificado.")
    scans_ok, alternate = concordant_scan(page, bundle, eqs, unit)
    if not scans_ok:
        return pending("Falta confirmar los operandos, signos o unidades de las dos expresiones en la página.")
    if not declared_weights(page,alternate,features[0],eqs[0].weights):
        return pending("No se pudieron confirmar los coeficientes en una especificación o aplicación independiente del artículo.")
    parts, scores = [], []
    within_ss = Decimal(0)
    for i, (group, eq) in enumerate(zip(groups, eqs)):
        allowed = [x for x in labels.unique() if x == group or re.fullmatch(r"[a-z]+[- ]"+re.escape(group),x)]
        if len(allowed) != 1:
            return pending("La etiqueta de grupo no se resuelve de forma única en las observaciones.")
        records = table.df.loc[labels.eq(allowed[0]),[table.df.columns[keys.index(k)] for k in features]]
        if len(records)!=n or records.isna().any().any():
            return pending("Faltan mediciones o el tamaño de los grupos difiere del tamaño documentado.")
        try:
            values = [tuple(Decimal(str(v)) for v in row) for row in records.itertuples(index=False,name=None)]
        except ArithmeticError:
            return pending("Las variables del índice incluyen entradas no numéricas.")
        if not all(v.is_finite() for row in values for v in row):
            return pending("Hay valores no finitos.")
        means = [sum(col)/n for col in zip(*values)]
        if any(rounded_result(a, printed) != YES or rounded_result(a, schema[j][1][i]) != YES
               for j,(a,printed) in enumerate(zip(means,eq.means))):
            return pending("Las medias por variable del registro y las de la tabla o la sustitución no concuerdan.")
        individual = [sum(v*w for v,w in zip(row,eq.weights)) for row in values]
        score = sum(individual)/n
        within_ss += sum((x-score)**2 for x in individual)
        substituted = sum(v*w for v,w in zip(eq.means,eq.weights))
        states = {rounded_result(x,eq.result) for x in (score,substituted)}
        verdict = states.pop() if len(states)==1 else OPEN
        detail = (f"{n} registros de {group}. Variables {', '.join(features)}. "
                  f"Pesos publicados {', '.join(map(str,eq.weights))}. Media de las proyecciones individuales "
                  f"{score:f} {unit}. Sustitución de las medias impresas {substituted:f}. Publicado {eq.result} {unit}.")
        if page.ocr_used:
            detail += " Las dos lecturas OCR coinciden en los números y signos."
        parts.append(Component(f"Media del índice · {group}", verdict, detail, cites.copy()))
        scores.append(score)
    return Projection(parts,scores,alternate,unit,n,within_ss,scope_page,len(features))


def difference(match, projection, page, source):
    if projection is None or len(projection.scores)!=2 or any(p.verdict!=YES for p in projection.parts):
        return [Component("Diferencia entre medias", OPEN, "Faltan las dos medias de la misma proyección reproducidas en el pasaje anterior.", [source])]
    unit = match[2].lower()
    if unit != projection.unit:
        return [Component("Diferencia entre medias", OPEN, "La unidad difiere de la de las medias.", [source])]
    if page.ocr_used:
        readings = list(GAP.finditer(clean(projection.alternate)))
        if len(readings)!=1 or readings[0][2].lower()!=unit or decimal(readings[0][1])!=decimal(match[1]):
            return [Component("Diferencia entre medias",OPEN,"La segunda lectura de la diferencia es ambigua.",[source])]
    a, b = projection.scores
    observed = abs(a-b)
    return [Component("Diferencia entre medias",rounded_result(observed,decimal(match[1])),
                      f"|{a} − ({b})| = {observed:f} {unit}. Publicado {decimal(match[1])} {unit}.",
                      list(dict.fromkeys([source,*projection.parts[0].citations])))]


DF_CLAIM = re.compile(rf"Since ({COUNT}) (?:plants|specimens|samples) of each (?:species|group) were used "
                      r"these sums contain (\d+) degrees of freedom", re.I)
WITHIN = re.compile(r"The sums of squares and products of deviations from the (?:specific|group) means "
                    r"are shown in Table [A-Z0-9]+\. $",re.I)
SE_CLAIM = re.compile(rf"For means of ({COUNT}) the same average difference has the standard error "
                      rf"({NUM}) ([a-z]+)\., or only about one-([a-z]+|\d+(?:st|nd|rd|th)) of its value\.",re.I)
VAR_METHOD = re.compile(rf"The average variance of the two (?:species|groups) in respect of the compound measurements "
                        rf"may be estimated by dividing this value \(({NUM})\) by (\d+); the variance of the difference "
                        rf"between two means of ({COUNT}) (?:plants|specimens|samples) each, by dividing again by ({NUM})\.",re.I)
ORDINALS = dict(zip("tenth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split(),
                    range(10,100,10)))


def word_number(raw):
    return int(raw) if raw.isdigit() else WORDS[raw.lower()]


def df_passages(page):
    body=clean(page.text)
    for m in DF_CLAIM.finditer(body):
        if WITHIN.search(body[:m.start()]) and re.match(r"(?:\.(?:\s|$)|, We may represent\b)",body[m.end():]):
            yield m


def dispersion_components(text, projection, page, bundle, src):
    def pending(reason):
        return [Component("Dispersión dentro de los grupos",OPEN,reason,[src])]
    if (projection is None or len(projection.scores)!=2 or projection.group_size<2
            or any(p.verdict!=YES for p in projection.parts)):
        return pending("Faltan observaciones completas de ambos grupos vinculadas a las mediciones del artículo.")
    cites=list(dict.fromkeys([src,*projection.parts[0].citations]))
    n=projection.group_size
    df=DF_CLAIM.fullmatch(text)
    if df:
        if page.page!=projection.scope_page:
            return pending("La cohorte de las sumas de cuadrados no se identifica en esta página.")
        if page.ocr_used:
            second=clean(ocr_pdf_page(bundle.folder/bundle.main_pdf.rel_path,page.page,scanned=True,single_column=True))
            if second.count(text+".")!=1:
                return pending("La segunda lectura no confirma la cifra o el final de la afirmación.")
        observed=2*(n-1)
        ok=word_number(df[1])==n and observed==int(df[2])
        return [Component("Grados de libertad dentro de los grupos", YES if ok else NO,
                 f"Dos grupos con {n} observaciones completas cada uno. Tras centrar cada grupo, "
                 f"({n}−1) + ({n}−1) = {observed}, publicado {df[2]}.",cites)]
    m=SE_CLAIM.fullmatch(text)
    primary=clean(page.text)
    if not m or primary.count(text)!=1:
        return pending("La comparación de errores no se localizó de forma única.")
    methods=list(VAR_METHOD.finditer(primary[:primary.index(text)]))
    if len(methods)!=1 or not GAP.search(primary[:methods[0].start()]):
        return pending("Falta la especificación del divisor y de la diferencia entre las dos medias.")
    method=methods[0]
    denom=int(method[2])
    # Under the declared fitted-index analysis N−1−p is the residual df.
    # This is not the ordinary fixed-score pooled denominator N−2.
    if (denom<=0 or denom!=2*n-1-projection.dimensions or word_number(method[3])!=n
            or 2*decimal(method[4])!=n or word_number(m[1])!=n or m[3].lower()!=projection.unit):
        return pending("El tamaño por grupo, los dos divisores o la unidad no corresponden al diseño reproducido.")
    if page.ocr_used:
        second=clean(projection.alternate.replace("|"," "))
        other=list(VAR_METHOD.finditer(second))
        target=list(SE_CLAIM.finditer(second))
        if (len(other)!=1 or len(target)!=1 or method.groups()!=other[0].groups() or
                any(target[0][k]!=m[k] for k in (1,2,4)) or
                not(target[0][3]==m[3] or (m[3]=="cm" and target[0][3]=="em"))):
            return pending("Las lecturas OCR no concuerdan en los divisores o en el error estándar.")
    ordinal=m[4].lower()
    divisor=int(re.match(r"\d+",ordinal)[0]) if ordinal[0].isdigit() else ORDINALS.get(ordinal)
    if not divisor:
        return pending("La fracción aproximada de la diferencia no se puede interpretar.")
    empirical=(projection.within_ss/denom/decimal(method[4])).sqrt()
    printed_method=(decimal(method[1])/denom/decimal(method[4])).sqrt()
    if empirical<=0 or rounded_result(printed_method,decimal(m[2]))!=rounded_result(empirical,decimal(m[2])):
        return pending("La precisión del cálculo desde observaciones y desde la suma impresa no permite decidir.")
    ratio=abs(projection.scores[0]-projection.scores[1])/empirical
    return [Component("Error estándar de la diferencia",rounded_result(empirical,decimal(m[2])),
                      f"Suma intragrupo desde registros = {projection.within_ss}. Con los divisores "
                      f"{denom} y {method[4]}, error estándar {empirical:.8f} {projection.unit}. "
                      f"Con la suma publicada resulta {printed_method:.8f}. Publicado {decimal(m[2])}.",cites),
            Component("Tamaño relativo del error estándar",YES if abs(ratio-divisor)<Decimal("0.5") else OPEN,
                      f"La diferencia entre medias equivale a {ratio:.5f} errores estándar. "
                      f"El pasaje indica aproximadamente {divisor}.",cites)]

VAR_CONTRAST = re.compile(
    r"The sampling variance of this compound is found by multiplying the variances of the three species "
    r"by (\d+), (\d+) and (\d+), adding them together and dividing by (\d+), "
    rf"since each mean is based on ({COUNT}) plants\.", re.I)
CONTRAST_RATIO = re.compile(r"adding the means with coefficients in the ratio "
                            r"(\d+)\s*:\s*([−-]?\d+)\s*:\s*([−-]?\d+) would be zero",re.I)


def three_group_variance(text, page, bundle, src):
    import numpy as np
    import pandas as pd

    def pending(message):
        return [Component("Varianza de un contraste de medias",OPEN,message,[src])]

    m=VAR_CONTRAST.fullmatch(text)
    prior=clean(page.text).partition(text)[0]
    ratios=list(CONTRAST_RATIO.finditer(prior))
    if len(ratios)!=1 or page.page<3 or clean(page.text).count(text)!=1:
        return pending("Falta identificar el contraste declarado antes de la afirmación.")
    ratio=tuple(int(x.replace("−","-")) for x in ratios[0].groups())
    if sum(ratio)!=0 or not all(ratio):
        return pending("Los coeficientes publicados no definen un contraste entre las tres medias.")
    method=bundle.main_pdf.pages[page.page-2]
    prev=bundle.main_pdf.pages[page.page-3]
    scope=clean(prev.text+" "+method.text)
    # The method spans a page break. Match each group to its signed coefficient in prose.
    order=re.search(r"four times the mean.{0,120}?sepal length for [A-Za-z]+\. (\w+) plus once the mean "
                    r"sepal length for [A-Za-z]+\. (\w+) minus five times the value for [A-Za-z]+\. (\w+)\.",scope,re.I)
    if not order or not re.search(r"solutions which, when multiplied by 100, are",clean(method.text),re.I):
        return pending("Faltan la especificación de la proyección y su escala.")
    groups=tuple(s.casefold() for s in order.groups())
    weighted=clean(method.text)
    for group, factor in zip(groups,("16","one","25")):
        if not re.search(r"for [A-Za-z]+\. "+re.escape(group)+r" by "+factor+r"\b",weighted,re.I):
            return pending("No se pudo vincular la ponderación de dispersión a cada especie.")
    target=word_number(m[5])
    schema=["sepal length","sepal breadth","petal length","petal breadth"]
    alt=ocr_pdf_page(bundle.folder/bundle.main_pdf.rel_path,page.page,scanned=True,block_reading=True) if page.ocr_used else page.text
    # Strip only marginal noise between lines, never digits inside the declared quantities.
    if (len(list(CONTRAST_RATIO.finditer(clean(alt))))!=1
            or not any(r.groups()==ratios[0].groups() for r in CONTRAST_RATIO.finditer(clean(alt)))
            or not re.search(r"variances of the three species by "+m[1]+", "+m[2]+" and "+m[3]+", adding them together",alt)
            or not re.search(r"dividing by "+m[4]+", since each mean is based on "+m[5]+" plants",alt)):
        return pending("Las dos lecturas del escaneo no confirman los factores o el denominador.")
    # Ordered rows anchor coefficient order to the preceding table of group means.
    rows=[]
    for line in alt.splitlines():
        row=re.search(r"\b[ILJ][.,]\s+("+"|".join(map(re.escape,groups))+r")\s+([~−—-]?)\s*(\d+[.·-]\d+)\s",line,re.I)
        if row:
            mean=decimal(row[3]) * (-1 if row[2] else 1)
            rows.append((row[1].casefold(),mean))
    if [g for g,_ in rows]!=list(groups):
        return pending("Falta la tabla ordenada con las tres medias de la proyección.")
    def field(c):
        return str(c).lower().replace("_"," ").replace("width","breadth").strip()
    tables=[t for t in bundle.tables if t.source_kind in {"csv","xlsx"} and t.rel_path.startswith("data/")
            and set(schema+["species"])<={field(c) for c in t.df}]
    if len(tables)!=1 or tables[0].truncated:
        return pending("Falta una tabla única y completa de medidas por individuo.")
    table=tables[0]; df=table.df.rename(columns=field)
    if df.columns.duplicated().any() or df["species"].isna().any():
        return pending("Hay cabeceras ambiguas u observaciones sin especie.")
    species=df.species.astype(str).str.lower().str.replace(r"^iris[- ]","",regex=True)
    if set(species)!=set(groups):
        return pending("Las especies del registro difieren de la tabla.")
    samples=[df.loc[species.eq(g),schema].apply(pd.to_numeric,errors="coerce").to_numpy(dtype=float) for g in groups]
    sizes={len(x) for x in samples}
    if len(sizes)!=1 or min(sizes)<2 or any(not np.isfinite(x).all() for x in samples):
        return pending("No hay tres muestras completas del mismo tamaño.")
    n=sizes.pop()
    if any(not re.search(r"\b"+re.escape(g)+r"[.,]\s*"+re.escape(m[5])+r" plants",weighted,re.I) for g in groups):
        return pending("La tabla de origen no confirma los tres tamaños declarados.")
    a=np.array([4,1,-5])
    means=np.array([x.mean(axis=0) for x in samples])
    scatter=sum(k*k*((x-mu).T@(x-mu)) for k,x,mu in zip(a,samples,means))
    if np.linalg.matrix_rank(scatter)<len(schema):
        return pending("La proyección no se identifica a partir de la matriz de dispersión.")
    coefficients=100*np.linalg.solve(scatter,a@means)
    scores=[x@coefficients for x in samples]
    if any(rounded_result(Decimal(str(s.mean())),printed)!=YES for s,(_,printed) in zip(scores,rows)):
        return pending("La proyección recalculada no reproduce las tres medias publicadas.")
    variances=np.array([s.var(ddof=1) for s in scores])
    factors=np.square(ratio)
    calculated=float(factors@variances/n)
    agrees=list(map(int,m.group(1,2,3)))==factors.tolist() and n==target==int(m[4])
    cites=list(dict.fromkeys([src,source_page(bundle,prev.page),source_page(bundle,method.page),data_citation(bundle,table)]))
    return [Component("Varianza estimada del contraste entre las tres especies", YES if agrees else NO,
             f"Orden {groups}, {n} observaciones por especie. Medias de la proyección reproducidas en la tabla. "
             f"Coeficientes del contraste {ratio}, factores de varianza {factors.tolist()}, varianzas muestrales "
             f"{variances.round(8).tolist()}. La suma ponderada dividida por {n} da {calculated:.8f} "
             "bajo la aproximación entre muestras del artículo.",cites)]
