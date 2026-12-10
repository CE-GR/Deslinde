"""Contrastes descriptivos con estrato, unidad de análisis y denominadores explícitos."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median

import pandas as pd

from engine.ingestion import PaperBundle, TableArtifact

YES = "Verificado"
NO = "Contradicho"
OPEN = "No se puede evaluar"
STAGE = re.compile(r"\bstage\s+(IV|III|II|I|[1-4])\b", re.I)
PCT = re.compile(r"(?<![\d.])([0-9]+(?:\.\d+)?)\s*%")
P_VALUE = re.compile(r"\bP\s*(?:<=|>=|[=<>≤≥])\s*(?:\d+(?:\.\d+)?|\.\d+)(?:(?:[eE]|\^|(?=[−-]))[−+\-]?\d+|[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?", re.I)
ROMAN = dict(zip("1234", ("I", "II", "III", "IV")))
SITE_NAMES = {"esophagus": ("esophageal", "oesophageal"), "stomach": ("gastric",),
              "ovary": ("ovarian",), "pancreas": ("pancreatic",), "colorectum": ("colorectal",)}
CONTROL = {"normal", "control", "healthy", "benign", "negative"}


@dataclass
class Component:
    measurement: str
    verdict: str
    calculation: str
    citations: list[str]
    evidence_level: str = "calculation"


def enforce_verified_trace(claim, registry):
    """Gate the whole claim at each promotion path. Keep partial evidence visible."""
    if claim.verdict != YES:
        return
    operators = claim.execution_trace.get("operators", [])
    has_operation = any(step.get("status") == "components_returned" and
                        step.get("operator") and step.get("component_count", 0) > 0
                        for step in operators)
    def located(citation):
        if citation not in registry.anchors or not registry.validate_citation(citation):
            return False
        # A registered file without a page, line, sheet range or object is not a locator.
        resource = citation.partition(" | ")[2].removesuffix("]")
        return bool(re.search(r" p\.\s*\d+|:L\d+|#[^!]+![A-Za-z]+\d+|#[^!]+!R\d+-R\d+|#.+ \(\d+ rows\)", resource))

    if not claim.components or not has_operation:
        reason = "Falta el componente calculado o el registro del operador que lo produjo."
    elif any(part.evidence_level not in {"calculation", "derived_from_results"}
             for part in claim.components):
        reason = "Se comprobó concordancia documental. Falta reproducir la medición atribuida a la fuente original."
    elif (not located(claim.source_citation) or
          any(part.verdict != YES or not part.measurement.strip() or not part.calculation.strip()
              or not part.citations or not all(located(c) for c in part.citations)
              or not any(c != claim.source_citation for c in part.citations)
              for part in claim.components)):
        reason = "Falta una operación respaldada por entradas localizadas y un resultado para cada componente."
    else:
        return
    claim.verdict = OPEN
    claim.execution_trace["verification_blocker"] = reason
    claim.components.append(Component("Reproducción pendiente", OPEN, reason, [claim.source_citation]))
    ocr_note = claim.rationale.partition("(Nota:")[2]
    claim.rationale = reason + (" (Nota:" + ocr_note if ocr_note else "")


@dataclass
class Rates:
    """Cada grupo guarda éxitos y total de observaciones admisibles."""
    counts: dict[str, tuple[int, int]]
    citations: list[str]

    def percentages(self):
        return {g: 100 * k / n for g, (k, n) in self.counts.items()}

    def evidence(self):
        return ", ".join(f"{g} {k}/{n}" for g, (k, n) in self.counts.items())


@dataclass
class DiagnosticSource:
    table: TableArtifact
    stages: dict[str, Rates] = field(default_factory=dict)
    localization: dict[int, Rates] = field(default_factory=dict)
    stage_identity: tuple = ()
    overall: Rates | None = None
    localization_upper: dict[int, Rates] = field(default_factory=dict)
    controls: tuple[int, int] | None = None  # true negatives, all controls
    result_identity: tuple = ()


def _column(cols, options):
    return next((cols[name] for name in options if name in cols), None)


def _rates(correct, groups, citations):
    agg = correct.groupby(groups).agg(["sum", "size"])
    return Rates({str(k): (int(row["sum"]), int(row["size"])) for k, row in agg.iterrows()}, citations)


def clinical_rows(table, identity, fields):
    """Separate explicit footnotes from observations without losing unknowns."""
    active = table.df[fields].notna().any(axis=1)
    excluded = table.df.loc[~active & table.df.notna().any(axis=1)]
    if not excluded.empty:
        notes = excluded[identity].astype("string").str.strip()
        is_note = notes.str.match(r"(?i)^(?:(?:NA|NOS):|[*†‡]\s*(?:Coordinates\b|Previously\b|Note\b))", na=False)
        if not is_note.all():
            return None  # An ID without measurements is still a missing record.
    return table.df.loc[active]


def _grouping_source(bundle):
    if not bundle.main_pdf:
        return None
    for page in bundle.main_pdf.pages:
        text = " ".join(page.text.split())
        match = re.search(r"\b(?:we\s+(?:therefore\s+)?grouped|we\s+combined)\s+(?:together\s+)?(?:patients\s+with\s+)?(?:esophageal and gastric|gastric and esophageal)\s+cancers\b", text, re.I)
        if match:
            return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page.page}", match.group())
    return None


def diagnostic_sources(bundle: PaperBundle):
    sources = []
    for table in bundle.tables:
        cols = {str(c).lower().strip().replace("_", " "): c for c in table.df.columns}
        truth = _column(cols, ("tumor type", "cancer type", "diagnosis", "true label", "y true"))
        id_col = _column(cols, ("patient id #", "patient id", "subject id", "participant id", "sample id"))
        stage = _column(cols, ("ajcc stage", "tumor stage", "clinical stage", "stage"))
        result = next((v for k, v in cols.items() if k == "test result" or k.endswith(" test result")), None)
        first = _column(cols, ("most likely prediction", "top 1 prediction"))
        second = _column(cols, ("second most likely prediction", "top 2 prediction"))
        prob_cols = {k.removesuffix(" probability").removesuffix(" rf"): v for k,v in cols.items() if k.endswith(" probability")}
        if truth is None or id_col is None or not (result or first or prob_cols):
            continue
        # Drop blank/footer lines, but never silently remove an incomplete data row.
        df = clinical_rows(table, id_col, [truth, *[c for c in (stage, result, first, second, *prob_cols.values()) if c]])
        if df is None:
            continue
        ids = df[id_col].astype("string").str.strip().str.strip("†‡").str.strip().str.casefold()
        if df.empty or ids.isna().any() or ids.eq("").any() or ids.duplicated().any() or df[truth].isna().any():
            continue
        cite = bundle.registry.register_citation(table.rel_path, table.locator_string)
        source = DiagnosticSource(table)
        group = df[truth].astype(str).str.strip().str.lower()
        if result:
            all_calls = df[result].astype("string").str.strip().str.lower()
            if all_calls.isin(["positive", "negative", "pos", "neg", "1", "0"]).all():
                controls = all_calls[group.isin(CONTROL)]
                cases_mask = ~group.isin(CONTROL)
                if cases_mask.any():
                    source.overall = _rates(all_calls[cases_mask].isin(["positive", "pos", "1"]), group[cases_mask], [cite])
                if len(controls):
                    source.controls = (int(controls.isin(["negative", "neg", "0"]).sum()), len(controls))
                source.result_identity = (str(result).lower(), tuple(sorted(zip(ids, group, all_calls))))
        if stage and result:
            cases = df[~group.isin(CONTROL)]
            strata = cases[stage].astype("string").str.strip().str.upper().replace(ROMAN)
            calls = cases[result].astype("string").str.strip().str.lower()
            if (strata.isin(["I","II","III","IV"]).all()
                    and calls.isin(["positive","negative","pos","neg","1","0"]).all()):
                source.stage_identity = (str(result).lower(), tuple(sorted(zip(
                    ids.loc[cases.index], group.loc[cases.index], strata, calls
                ))))
                source.overall = _rates(calls.isin(["positive", "pos", "1"]), group.loc[cases.index], [cite])
                for key, indices in strata.groupby(strata).groups.items():
                    source.stages[key] = _rates(calls.loc[indices].isin(["positive","pos","1"]), group.loc[indices], [cite])
        if first or prob_cols:
            pred1 = df[first].astype("string").str.strip().str.lower() if first else None
            labels = set(prob_cols) if prob_cols else set(pred1.dropna())
            cites = [cite]
            if {"esophagus", "stomach"} & set(group) and "upper gi" in labels:
                page = _grouping_source(bundle)
                if not page:
                    sources.append(source)
                    continue
                group = group.replace({"esophagus": "upper gi", "stomach": "upper gi"})
                cites.append(page)
            if set(group) == labels:
                if pred1 is not None and pred1.isin(labels).all():
                    correct = pred1.eq(group)
                    source.localization[1] = _rates(correct, group, cites)
                    if second:
                        pred2 = df[second].astype("string").str.strip().str.lower()
                        if pred2.isin(labels).all() and not pred1.eq(pred2).any():
                            source.localization[2] = _rates(correct | pred2.eq(group), group, cites)
                elif first is None and len(prob_cols) >= 2:
                    scores = df[list(prob_cols.values())].apply(pd.to_numeric, errors="coerce")
                    if scores.notna().all().all() and ((scores >= 0) & (scores <= 1)).all().all():
                        own = pd.Series([scores.at[i, prob_cols[g]] for i,g in group.items()], index=group.index)
                        for rank in (1, 2):
                            source.localization[rank] = _rates(scores.ge(own, axis=0).sum(axis=1) <= rank, group, cites)
                            source.localization_upper[rank] = _rates(scores.gt(own, axis=0).sum(axis=1) < rank, group, cites)
        sources.append(source)
    return sources


def _compare(label, raw, computed, detail, citations):
    decimals = len(raw.partition(".")[2])
    same = abs(float(raw) - computed) <= .5 * 10 ** -decimals + 1e-9
    return Component(f"{label} ({raw}%)", YES if same else NO, f"{computed:.2f}%. {detail}", citations)


def _pending(label, reason, cites):
    return Component(label, OPEN, reason, cites)


def _stage_parts(text, stages, source_cite):
    parts = []
    measured_medians = {}
    # Bind percentages within the same clause. Cross-clause matching permits
    # accidental swaps when different stages have similar rates.
    clauses = re.split(r"[,;]|\band\s+(?=(?:lowest|highest|lower|higher|stage|\d))", text, flags=re.I)
    stages_named = [ROMAN.get(m.upper(), m.upper()) for m in STAGE.findall(text)]
    for clause in clauses:
        percentages = PCT.findall(clause)
        if not percentages:
            continue
        named = [ROMAN.get(m.upper(), m.upper()) for m in STAGE.findall(clause)]
        stage = named[0] if len(named)==1 else (stages_named[0] if len(set(stages_named))==1 else None)
        rates = stages.get(stage)
        if rates is None or len(percentages) != 1:
            parts.append(_pending(clause.strip(), "Se requiere una correspondencia inequívoca entre estadio, cifra y tabla.", [source_cite]))
            continue
        raw = percentages[0]
        values = rates.percentages()
        extremum = re.search(r"\b(highest|lowest)\b", clause, re.I)
        if set(values) != set().union(*(r.counts for r in stages.values())):
            parts.append(_pending(clause.strip(), "Faltan denominadores para una o más categorías de este estadio.", rates.citations))
            continue
        if extremum:
            sites = [site for site in values if any(re.search(rf"\b{re.escape(alias)}\b", clause, re.I) for alias in (site,*SITE_NAMES.get(site,())))]
            if len(sites) != 1:
                parts.append(_pending(clause.strip(), "No se identificó el grupo del extremo.", rates.citations))
                continue
            site = sites[0]
            label = f"Sensibilidad {'máxima' if extremum[1].lower()=='highest' else 'mínima'} · estadio {stage} · {site}"
            target = (max if extremum[1].lower()=="highest" else min)(values.values())
            part = _compare(label, raw, values[site], rates.evidence(), rates.citations)
            if values[site] != target:
                part.verdict = NO
                part.calculation += f". El extremo entre grupos es {target:.2f}%."
            parts.append(part)
        elif re.search(r"\bmedian\b", text, re.I) and len(values)>1:
            value = median(values.values())
            parts.append(_compare(f"Mediana entre grupos · estadio {stage}", raw, value, rates.evidence(), rates.citations))
            if re.search(r"\b(?:lower|higher)\b", clause, re.I):
                if measured_medians:
                    lower = bool(re.search(r"\blower\b", clause, re.I))
                    correct = all(value < previous if lower else value > previous for previous in measured_medians.values())
                    detail = ", ".join(f"{s}={v:.2f}%" for s, v in measured_medians.items())
                    parts.append(Component(f"Orden descriptivo · estadio {stage}", YES if correct else NO,
                                           f"{stage}={value:.2f}% frente a {detail}. Comparación de tasas observadas; no prueba de significancia.", rates.citations))
                else:
                    parts.append(_pending("Comparación entre estadios", "Falta el estadio de referencia de la comparación.", rates.citations))
            if re.search(r"\bsimilar\b", clause, re.I):
                differences = ", ".join(f"{stage} frente a {s}: {abs(value-v):.2f} puntos porcentuales" for s,v in measured_medians.items())
                parts.append(_pending("Similitud entre estadios", (differences + ". " if differences else "") + "El pasaje no especifica un margen de similitud o equivalencia; no se certifica esa interpretación.", rates.citations))
            measured_medians[stage] = value
        else:
            parts.append(_pending(clause.strip(), "El alcance o la agregación del porcentaje no están determinados.", rates.citations))
        if re.search(r"\bmost common stage\b", clause, re.I):
            totals = {s: sum(n for _,n in r.counts.values()) for s,r in stages.items()}
            parts.append(Component(f"Estadio más frecuente · {stage}", YES if totals[stage] == max(totals.values()) else NO, str(totals), rates.citations))
    if re.search(r"\bsimilar\b", text, re.I) and not any(p.measurement == "Similitud entre estadios" for p in parts):
        parts.append(_pending("Similitud entre estadios", "El pasaje no especifica un margen de equivalencia.", [source_cite]))
    if re.search(r"\b(?:lower|higher)\b", text, re.I) and not any(p.measurement.startswith("Orden descriptivo") for p in parts):
        parts.append(_pending("Comparación entre estadios", "Se reproducen las tasas; queda por establecer el contraste entre los estadios.", [source_cite]))
    return parts


def pooled_components(text, sources, source_cite, cited_tables=(), explicit_refs=False, context_text=""):
    """Sensibilidad global y especificidad del mismo conjunto de decisiones.

No usa una mediana por tipos para respaldar una tasa global ni reentrena el
modelo que produjo las llamadas. Average performance requiere contexto ROC
explícito del manuscrito que identifique la cohorte completa.
"""
    if not (re.search(r"\bspecificity\b", text, re.I) and PCT.search(text)
            and re.search(r"\b(?:average|overall|pooled)\s+(?:\w+\s+){0,2}(?:performance|sensitivity)\b", text, re.I)):
        return None
    pending = lambda reason: [_pending("Sensibilidad global y especificidad", reason, [source_cite])]
    cleaned = re.sub(r"\s*\((?:table|fig(?:ure)?)\.?\s+S?\d+[A-Z]?\)", "", text, flags=re.I).strip()
    match = re.fullmatch(
        r"(?:The red point on the curve indicates the test[’']s average performance|"
        r"The (?:overall|pooled) sensitivity (?:was|is))\s*\(?([0-9]+(?:\.[0-9]+)?)%\)? "
        r"at\s*(>=|>|≥)?\s*([0-9]+(?:\.[0-9]+)?)% specificity[.]?", cleaned, re.I)
    if not match:
        return pending("La frase incluye condiciones o agregaciones no cubiertas por el recálculo global.")
    if "average performance" in text.lower() and not (
            re.search(r"\b(?:ROC|receiver operating characteristic)\b", context_text, re.I)
            and re.search(r"\b(?:entire|whole) cohort\b", context_text, re.I)):
        return pending("Average performance no define por sí solo la agregación; falta el contexto ROC de la cohorte completa.")
    eligible = [s for s in sources if s.overall and s.controls and s.result_identity
                and (not explicit_refs or any(t is s.table for _, t in cited_tables))]
    if eligible and all(s.result_identity == eligible[0].result_identity for s in eligible):
        eligible = eligible[:1]
    if len(eligible) != 1:
        return pending("Se necesita una tabla única con decisiones completas por paciente para casos y controles del mismo ensayo.")
    src = eligible[0]
    tp = sum(k for k, _ in src.overall.counts.values())
    cases = sum(n for _, n in src.overall.counts.values())
    tn, controls = src.controls
    sensitivity, specificity = 100*tp/cases, 100*tn/controls
    cite = src.overall.citations
    parts = [_compare("Sensibilidad global · decisiones publicadas", match[1], sensitivity,
                      f"{tp}/{cases} casos positivos. Se agrupan sujetos, no se promedian los porcentajes por tipo. " + src.overall.evidence(), cite)]
    bound, operator = float(match[3]), match[2]
    if operator:
        passed = specificity > bound if operator == ">" else specificity >= bound
        parts.append(Component(f"Especificidad {operator}{match[3]}%", YES if passed else NO,
                               f"{tn}/{controls} controles negativos = {specificity:.4f}%; {controls-tn} falsos positivos. Desigualdad aplicada sin tolerancia de redondeo.", cite))
    else:
        parts.append(_compare("Especificidad", match[3], specificity, f"{tn}/{controls} controles negativos.", cite))
    for part in parts:
        part.calculation += " Se recalculan métricas de las clasificaciones suministradas; no se reentrena el modelo, rehace la validación cruzada ni comprueba la posición gráfica del punto."
    return parts


def scoped_components(text, sources, source_cite, cited_tables, explicit_refs):
    """None delegates to existing verifiers. An unresolved scoped claim cannot fall back to a number match."""
    is_stage = bool(STAGE.search(text) and re.search(r"\bsensitiv(?:ity|ities)\b", text, re.I))
    is_loc = bool(re.search(r"\blocali[sz]\w*\b", text, re.I) and PCT.search(text))
    is_range = bool(re.search(r"median sensitivity", text, re.I) and re.search(r"ranged? from", text, re.I) and PCT.search(text))
    if not (is_stage or is_loc or is_range):
        return None
    eligible = [s for s in sources if s.stages] if is_stage or is_range else [s for s in sources if s.localization]
    if explicit_refs:
        eligible = [s for s in eligible if any(t is s.table for _, t in cited_tables)]
    if (is_stage or is_range) and eligible and all(s.stage_identity == eligible[0].stage_identity for s in eligible):
        eligible = eligible[:1]  # Same subjects, strata, assay and outcomes in repeated supplements.
    if len(eligible) != 1:
        return [_pending("Medición por grupo", "Falta una tabla única con sujetos, grupos y resultados compatibles, o la regla documentada de agrupación.", [source_cite])]
    src = eligible[0]
    if re.search(r"\b(?:not|never|at least|at most|greater than|less than|exceeded|weighted|adjusted|training|validation|external|women|men|male|female|older|younger|subcohort|placebo|randomized)\b", text, re.I):
        return [_pending("Población o ajuste específico", "La restricción del pasaje requiere otro cálculo.", [source_cite])]
    if is_range and not is_stage:
        rates = src.overall
        pair = re.search(r"ranged? from ([0-9.]+)% in ([a-z-]+) cancers? to ([0-9.]+)% in ([a-z-]+) cancers?", text, re.I)
        middle = re.search(r"median sensitivity[^%;]{0,120}?\bwas ([0-9.]+)%", text, re.I)
        if not pair or not middle or len(PCT.findall(text)) != 3 or rates is None:
            return [_pending("Mediana y rango", "No se pudo emparejar cada porcentaje con su grupo.", [source_cite])]
        values = rates.percentages()
        parts = [_compare("Mediana entre tipos", middle[1], median(values.values()), rates.evidence(), rates.citations)]
        for (raw, label), target in zip(((pair[1], pair[2]), (pair[3], pair[4])), (max, min) if float(pair[1]) >= float(pair[3]) else (min, max)):
            sites = [g for g in values if label.lower() in (g, *SITE_NAMES.get(g, ()))]
            if len(sites) != 1:
                parts.append(_pending(label, "No se identificó la categoría declarada.", rates.citations))
                continue
            group = sites[0]
            part = _compare("Extremo · " + group, raw, values[group], rates.evidence(), rates.citations)
            if values[group] != target(values.values()):
                part.verdict = NO
                part.calculation += f" El extremo real es {target(values.values()):.2f}%."
            parts.append(part)
        return parts
    if is_stage:
        named_sites = {g for r in src.stages.values() for g in r.counts if any(
            re.search(rf"\b{re.escape(alias)}\b", text, re.I) for alias in (g, *SITE_NAMES.get(g, ())))}
        if named_sites and re.search(r"\bmedian\b", text, re.I):
            return [_pending("Mediana para una población específica", "El pasaje nombra un subgrupo; se necesita determinar el conjunto exacto de grupos.", [source_cite])]
        parts = _stage_parts(text, src.stages, source_cite)
        if not parts:
            return [_pending("Estadio", "Sin porcentaje vinculable.", [source_cite])]
        if re.search(r"\b(?:but|although|because|predicts?|improv\w*|mortality|survival|significan\w*|caus\w*|compared|associated)\b", text, re.I):
            parts.append(_pending("Alcance adicional del pasaje", "Solo se recalcularon las tasas descriptivas.", [source_cite]))
        return parts
    ranks = []
    if re.search(r"\b(?:single|one)\s+(?:anatomic\s+)?(?:organ|site)|\btop[- ]?1\b", text, re.I):
        ranks.append(1)
    if re.search(r"\btwo\s+(?:anatomic\s+)?(?:organ|site)|\btop[- ]?2\b", text, re.I):
        ranks.append(2)
    raw = PCT.findall(text)
    if len(ranks)!=1 or len(raw)!=1 or ranks[0] not in src.localization or not re.search(r"\bmedian\b",text,re.I):
        return [_pending("Localización", "Se requiere rango de predicción, mediana entre categorías y porcentaje inequívocos.", [source_cite])]
    rates = src.localization[ranks[0]]
    if ranks[0] in src.localization_upper:
        upper = median(src.localization_upper[ranks[0]].percentages().values())
        low = median(rates.percentages().values())
        if low != upper:
            return [_pending(f"Localización Top-{ranks[0]}", f"Los empates permiten medianas de {low:.2f}% a {upper:.2f}%.", rates.citations)]
    part = _compare(f"Localización Top-{ranks[0]} · mediana de {len(rates.counts)} categorías", raw[0],
                     median(rates.percentages().values()), rates.evidence(), rates.citations)
    parts = [part]
    if re.search(r"without.*?information|independent of|after adjusting", text, re.I):
        parts.append(_pending("Información utilizada por el modelo", "La tabla de predicciones no documenta todos los predictores utilizados.", [source_cite]))
    return parts
