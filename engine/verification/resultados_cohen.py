"""Deterministic reproduction of Cohen et al. stage-sensitivity summaries."""
from dataclasses import dataclass
from statistics import median
from decimal import Decimal, ROUND_HALF_UP
import re

import pandas as pd

from engine.verification.estadistica_tabular import data_citation
from engine.verification.exactitud_binomial import ROSTER
from engine.verification.mediciones import Component, NO, OPEN, YES


STAGE_SENSITIVITY_CLAIM = re.compile(
    r"The median sensitivity of CancerSEEK was (?P<stage_ii>\d+(?:\.\d+)?)% "
    r"for the most common stage evaluated \(stage II\), similar "
    r"\((?P<stage_iii>\d+(?:\.\d+)?)%\) for stage III cancers, and lower "
    r"\((?P<stage_i>\d+(?:\.\d+)?)%\) for stage I cancers"
    r"(?:\s*\(Fig\.\s*2B\))?\.?", re.I
)
TUMOR_TYPES = {"breast", "colorectum", "esophagus", "liver", "lung", "ovary", "pancreas", "stomach"}
STAGES = ("I", "II", "III")
MUTATION_COUNT_CLAIM = re.compile(
    r"In practice, the panel performed considerably better, detecting at least one mutation in "
    r"(?P<at_least_one>\d+(?:\.\d+)?)%, two mutations in (?P<exactly_two>\d+(?:\.\d+)?)%, "
    r"and more than two mutations in (?P<more_than_two>\d+(?:\.\d+)?)% of the "
    r"(?P<n>\d+) cancers evaluated in our study \(Fig\. 1, colored dots; fig\. S1; and table S2\)\.", re.I
)

MUTATION_COUNT_TUMOR_TYPES = {
    "breast", "colorectum", "esophagus", "liver", "lung", "ovary", "pancreas", "stomach"
}


MEDIAN_PERFORMANCE = re.compile(
    r"The median performance among the eight cancer types assessed was (\d+(?:\.\d+)?)%\.", re.I)


@dataclass
class MedianComponent(Component):
    operands: dict | None = None


def median_performance_components(text, context, sources, bundle, source):
    """Bind 'performance' to sensitivity, then use all cases in the cited decision roster."""
    match = MEDIAN_PERFORMANCE.fullmatch(text)
    if not match:
        return None
    def pending(reason):
        return [Component("Mediana de sensibilidad por tipo", OPEN, reason, [source])]
    context = " ".join(context.split())
    if not re.search(r"median sensitivity of CancerSEEK among the eight cancer types", context, re.I):
        return pending("Falta la definición de sensibilidad mediana para este ensayo y sus ocho grupos.")
    protocols = [(doc, page, m) for doc in bundle.supplement_pdfs
                 if not doc.is_correction and doc.pages and bundle.doi
                 and bundle.doi.casefold() in doc.pages[0].text.casefold()
                 for page in doc.pages for m in ROSTER.finditer(" ".join(page.text.split()))]
    if len(protocols) != 1:
        return pending("Falta el protocolo que identifica la tabla de decisiones y su población.")
    doc, page, roster = protocols[0]
    controls, cases = (int(raw.replace(",", "")) for raw in roster.group(1, 2))
    tables = [src for src in sources if src.result_identity and src.overall and src.controls
              and not src.table.truncated and src.result_identity[0] == "cancerseek test result"
              and src.table.sheet_or_object.casefold() == "table " + roster[3].casefold()]
    if len(tables) != 1:
        return pending("Falta una tabla única y completa con las decisiones individuales del ensayo.")
    src = tables[0]
    counts = src.overall.counts
    if (set(counts) != TUMOR_TYPES or sum(n for _, n in counts.values()) != cases
            or src.controls[1] != controls or len(src.result_identity[1]) != cases + controls):
        return pending("Los grupos o los tamaños de la cohorte difieren del protocolo.")
    percentages = src.overall.percentages()
    value = median(percentages.values())
    reported = Decimal(match[1])
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(reported.as_tuple().exponent),
                                           rounding=ROUND_HALF_UP)
    cites = [source, *src.overall.citations, bundle.registry.register_citation(doc.rel_path, f"p.{page.page}")]
    return [MedianComponent("Mediana de sensibilidad por tipo", YES if rounded == reported else NO,
        f"Positivos/casos: {src.overall.evidence()}. Mediana sin ponderar de 100 × positivos/casos "
        f"= {value:.6f}%, redondeada a {rounded}%. Declarado: {reported}%.", cites,
        operands={"by_tumor_type": {g: {"positive": k, "cases": n, "percent": percentages[g]}
                                   for g, (k, n) in counts.items()},
                  "operation": "median(100 * positive / cases)", "percent": value,
                  "rounded_percent": str(rounded), "reported_percent": match[1]})]


def stage_sensitivity_components(text, bundle, source):
    """Recompute the paper's median stage sensitivities across its eight cancers."""
    match = STAGE_SENSITIVITY_CLAIM.fullmatch(text.strip())
    if not match:
        return None

    def pending(reason, citations=None):
        return [Component("CancerSEEK sensitivity by stage", OPEN, reason,
                          list(dict.fromkeys([source, *(citations or [])])))]

    required = {"Patient ID #", "Tumor type", "AJCC Stage", "CancerSEEK Test Result"}
    tables = [t for t in bundle.tables if t.rel_path.startswith("data/") and
              t.source_kind == "xlsx" and t.sheet_or_object == "Table S4" and required <= set(t.df.columns)]
    if len(tables) != 1:
        return pending("No se encontró una única Table S4 con las variables clínicas y el resultado del ensayo.")
    table = tables[0]
    cites = [data_citation(bundle, table)]
    if table.truncated:
        return pending("Table S4 fue truncada durante la lectura.", cites)
    try:
        data = table.df[list(required)].copy()
        data["_type"] = data["Tumor type"].astype(str).str.strip().str.casefold()
        data["_stage"] = data["AJCC Stage"].astype(str).str.strip().str.upper()
        data["_result"] = data["CancerSEEK Test Result"].astype(str).str.strip().str.casefold()
        data = data[data["_type"].isin(TUMOR_TYPES) & data["_stage"].isin(STAGES)]
        if data.empty or data["Patient ID #"].isna().any() or data["Patient ID #"].duplicated().any():
            return pending("Los registros de cáncer por estadio están vacíos o tienen identificadores repetidos.", cites)
        if set(data["_result"]) != {"positive", "negative"}:
            return pending("Table S4 contiene resultados no interpretables como positivos o negativos.", cites)
        stage_sizes = data.groupby("_stage").size().to_dict()
        if stage_sizes != {"I": 199, "II": 497, "III": 309}:
            return pending(f"Los tamaños por estadio ({stage_sizes}) no coinciden con los 1005 pacientes clínicos esperados.", cites)
        if set(data["_type"]) != TUMOR_TYPES:
            return pending("No están representados los ocho tipos de cáncer incluidos en la afirmación.", cites)

        observed = {}
        for stage in STAGES:
            by_type = data[data["_stage"] == stage].groupby("_type")["_result"].agg(
                positives=lambda s: int(s.eq("positive").sum()),
                n="size")
            if set(by_type.index) != TUMOR_TYPES or (by_type["n"] == 0).any():
                return pending(f"No hay denominadores completos por tipo tumoral para estadio {stage}.", cites)
            median_percent = (by_type["positives"] / by_type["n"] * 100).median()
            observed[stage] = int(Decimal(str(median_percent)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

        reported = {"II": Decimal(match.group("stage_ii")),
                    "III": Decimal(match.group("stage_iii")),
                    "I": Decimal(match.group("stage_i"))}
        if any(reported[stage] != observed[stage] for stage in STAGES):
            return [Component("Medianas de sensibilidad por estadio", NO,
                f"Recalculado desde Table S4 (mediana de sensibilidad por los ocho tipos): "
                f"estadio I {observed['I']}%, II {observed['II']}%, III {observed['III']}%; "
                f"el reclamo reporta I {reported['I']}%, II {reported['II']}%, III {reported['III']}%.", cites)]
        if not (stage_sizes["II"] > stage_sizes["I"] and stage_sizes["II"] > stage_sizes["III"]):
            return [Component("Estadio II más frecuente", NO,
                f"Recuento por estadio en Table S4: {stage_sizes}.", cites)]

        return [Component("Medianas de sensibilidad por estadio", YES,
            f"Desde los 1005 pacientes de Table S4, calculé la proporción positiva por tipo tumoral en cada estadio "
            f"y tomé la mediana entre ocho tipos: I={observed['I']}%, II={observed['II']}%, III={observed['III']}%. "
            f"Stage II es el más frecuente (n={stage_sizes['II']}; I={stage_sizes['I']}, III={stage_sizes['III']}). "
            "Los porcentajes reportados coinciden; “similar” es una descripción cualitativa del artículo, "
            "no una prueba de equivalencia estadística.", cites)]
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return pending("No se pudo reproducir la agrupación clínica con los campos disponibles.", cites)


def mutation_count_components(text, bundle, source):
    """Recount mutations per eligible primary-tumor sample in Cohen Tables S2/S4."""
    match = MUTATION_COUNT_CLAIM.fullmatch(text.strip())
    if not match:
        return None

    def pending(reason, cites=()):
        return [Component("Cobertura de muestras y recuento de mutaciones", OPEN, reason,
                          list(dict.fromkeys([source, *cites])))]

    required_s2 = {"Patient ID #", "Sample ID #", "Mutation identified in tumor tissue*"}
    required_s4 = {"Patient ID #", "Primary tumor sample ID #", "Tumor type"}
    s2_matches = [t for t in bundle.tables if t.source_kind == "xlsx"
                  and t.sheet_or_object == "Table S2" and required_s2 <= set(t.df.columns)]
    s4_matches = [t for t in bundle.tables if t.source_kind == "xlsx"
                  and t.sheet_or_object == "Table S4" and required_s4 <= set(t.df.columns)]
    if len(s2_matches) != 1 or len(s4_matches) != 1:
        return pending("Se requieren las Tablas S2 y S4 locales con variantes tumorales y muestras primarias.")
    s2, s4 = s2_matches[0], s4_matches[0]
    cites = [data_citation(bundle, s2), data_citation(bundle, s4)]
    if s2.truncated or s4.truncated:
        return pending("La Tabla S2 o S4 fue truncada durante la lectura.", cites)

    def norm(value):
        if pd.isna(value):
            return ""
        return " ".join(str(value).replace("†", "").split()).casefold()

    try:
        roster = s4.df[["Patient ID #", "Primary tumor sample ID #", "Tumor type"]].copy()
        roster["_patient"] = roster["Patient ID #"].map(norm)
        roster["_sample"] = roster["Primary tumor sample ID #"].map(norm)
        roster["_type"] = roster["Tumor type"].map(norm)
        roster = roster[roster["_type"].isin(MUTATION_COUNT_TUMOR_TYPES)]
        unavailable = {"", "not available", "not applicable", "n/a", "na", "none"}
        roster = roster[~roster["_sample"].isin(unavailable)]
        if (roster.empty or roster["_patient"].eq("").any() or roster["_sample"].duplicated().any()
                or roster["_patient"].duplicated().any()):
            return pending("La lista de muestras primarias tiene IDs ausentes o duplicados.", cites)
        expected_n = int(match.group("n"))
        if len(roster) != expected_n:
            return [Component("Denominador de muestras primarias", NO,
                f"Table S4 contiene {len(roster)} muestras primarias elegibles de los ocho tipos; "
                f"la oración afirma n={expected_n}.", [source, *cites], "derived_from_results")]

        sample_to_patient = dict(zip(roster["_sample"], roster["_patient"]))
        events = s2.df[["Patient ID #", "Sample ID #", "Mutation identified in tumor tissue*"]].copy()
        events["_patient"] = events["Patient ID #"].map(norm)
        events["_sample"] = events["Sample ID #"].map(norm)
        events["_mutation"] = events["Mutation identified in tumor tissue*"].map(norm)
        populated = events[events["_mutation"].ne("")].copy()
        # Multiple mutations per sample are expected; duplicates are checked
        # on the sample + variant key below.
        if populated["_sample"].eq("").any() or populated["_patient"].eq("").any():
            return pending("Table S2 contiene una variante sin paciente o muestra identificable.", cites)
        if populated.duplicated(["_sample", "_mutation"]).any():
            return pending("Table S2 contiene registros de variante duplicados para una misma muestra.", cites)
        if not populated["_sample"].isin(sample_to_patient).all():
            return pending("No todos los eventos de Table S2 se enlazan con las muestras primarias del denominador.", cites)
        patient_link = populated["_sample"].map(sample_to_patient)
        if not patient_link.eq(populated["_patient"]).all():
            return pending("Los IDs de paciente y muestra no concuerdan entre Table S2 y Table S4.", cites)

        per_sample = populated.groupby("_sample")["_mutation"].nunique()
        counts = roster["_sample"].map(per_sample).fillna(0).astype(int)
        histogram = {k: int(counts.eq(k).sum()) for k in (0, 1, 2)}
        histogram[">2"] = int(counts.gt(2).sum())
        if sum(histogram.values()) != expected_n:
            return pending("El histograma de mutaciones no cubre exactamente el denominador de Table S4.", cites)

        observed = {
            "at_least_one": 100 * int(counts.gt(0).sum()) / expected_n,
            "exactly_two": 100 * histogram[2] / expected_n,
            "more_than_two": 100 * histogram[">2"] / expected_n,
        }
        reported = {key: Decimal(match.group(key)) for key in observed}
        rounded = {key: Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
                   for key, value in observed.items()}
        labels = {
            "at_least_one": "Al menos una mutación",
            "exactly_two": "Exactamente dos mutaciones",
            "more_than_two": "Más de dos mutaciones",
        }
        results = []
        all_cites = [source, *cites]
        for key in observed:
            state = YES if reported[key] == rounded[key] else NO
            detail = (f"Table S2/S4: {histogram[0]} sin mutaciones, {histogram[1]} con una, "
                      f"{histogram[2]} con exactamente dos y {histogram['>2']} con más de dos, "
                      f"entre {expected_n} muestras primarias. {labels[key]}: "
                      f"{observed[key]:.4f}% → {rounded[key]}%; el pasaje informa {reported[key]}%.")
            if key == "exactly_two":
                detail += (" Se interpreta literalmente ‘two mutations’ como exactamente dos, "
                           "en contraste con la categoría posterior ‘more than two’; el 47% coincide "
                           "con 378/805 muestras con exactamente una mutación.")
            results.append(Component(labels[key], state, detail, all_cites, "derived_from_results"))
        return results
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return pending("No se pudo enlazar el registro de mutaciones con la cohorte de muestras primarias.", cites)
