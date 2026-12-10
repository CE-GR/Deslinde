"""Checks Tsanas et al. out-of-sample error summaries against Tables 5–7."""
from decimal import Decimal
import re

import pdfplumber

from engine.verification.estadistica_tabular import data_citation
from engine.verification.mediciones import Component, NO, OPEN, YES
from engine.verification.resultados_tabulares import _dataset


MAE_CLAIM = re.compile(
    r"Extensive simulations on 768 diverse residential buildings show that we can predict HL and CL "
    r"with low mean absolute error deviations from the ground truth which is established using Ecotect "
    r"\(0\.51 and 1\.42, respectively\)\.", re.I
)
RF_SUPERIORITY_CLAIM = re.compile(
    r"The RF massively outperformed IRLS in finding an accurate functional relationship between the input "
    r"and output variables\.", re.I
)
PAIR = re.compile(r"(\d+(?:\.\d+)?)\s*±\s*\d+(?:\.\d+)?", re.I)


def _error_tables(layout_text):
    """Extract y1/y2 IRLS and RF means for MAE, MSE and MRE from their layout rows."""
    text = re.sub(r"-\s*\n\s*", "", str(layout_text or ""))
    compact = re.sub(r"\s+", "", text).casefold()
    if not all(token in compact for token in
               ("table5", "outofsamplemae", "table6", "outofsamplemse", "table7", "outofsamplemre")):
        return None
    rows = {metric: {} for metric in ("MAE", "MSE", "MRE")}
    for line in text.splitlines():
        match = re.match(r"^\s*y([12])\s+(.*)$", line, re.I)
        if not match:
            continue
        label, rest = match.group(1), match.group(2)
        means = [Decimal(m.group(1)) for m in PAIR.finditer(rest)]
        if len(means) == 4:
            if label in rows["MAE"] or label in rows["MRE"]:
                return None
            rows["MAE"][label] = tuple(means[:2])
            rows["MRE"][label] = tuple(means[2:])
        elif len(means) == 2:
            if label in rows["MSE"]:
                return None
            rows["MSE"][label] = tuple(means)
    if any(set(rows[k]) != {"1", "2"} for k in rows):
        return None
    return rows


def _locate(bundle):
    if not bundle.main_pdf:
        return None
    found = []
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            for page in pdf.pages:
                layout = page.extract_text(layout=True) or ""
                parsed = _error_tables(layout)
                if parsed:
                    found.append((page.page_number, parsed))
    except (OSError, ValueError):
        return None
    return found if len(found) == 1 else None


def mae_summary_components(text, bundle, source):
    if not MAE_CLAIM.fullmatch(text.strip()):
        return None

    def pending(reason, cites=None):
        return [Component("MAE reportado para HL y CL", OPEN, reason,
                          list(dict.fromkeys([source, *(cites or [])])))]
    data = _dataset(bundle)
    located = _locate(bundle)
    if not data or not located:
        return pending("No se encontró un archivo completo de 768 filas o las Tablas 5–7 no se pudieron leer.")
    table, data_frame = data
    page_number, rows = located[0]
    citations = [data_citation(bundle, table),
                 bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page_number} Table 5 · out-of-sample MAE")]
    mapping_pages = [p for p in bundle.main_pdf.pages if
                     re.search(r"\by1\b.{0,100}Heating Load", p.text, re.I | re.S) and
                     re.search(r"\by2\b.{0,100}Cooling Load", p.text, re.I | re.S)]
    if len(mapping_pages) != 1:
        return pending("No se vincularon y1/y2 inequívocamente con heating/cooling load.", citations)
    citations.append(bundle.registry.register_citation(bundle.main_pdf.rel_path,
                                                        f"p.{mapping_pages[0].page} Table 1 · output variables"))
    if (rows["MAE"]["1"][1] != Decimal("0.51") or
            rows["MAE"]["2"][1] != Decimal("1.42")):
        return [Component("Errores MAE de RF", NO,
            f"Table 5 da RF MAE y1={rows['MAE']['1'][1]} y2={rows['MAE']['2'][1]}, "
            "distinto de 0.51 y 1.42 en la afirmación.", citations)]
    cites_ecotect = [p for p in bundle.main_pdf.pages if "Ecotect" in p.text and
                     ("ground truth" in p.text.lower() or "actual values" in p.text.lower())]
    if not cites_ecotect:
        return pending("No se localizó en el artículo la identificación de Ecotect como referencia de los resultados.", citations)
    citations.append(bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{cites_ecotect[0].page} ground-truth description"))
    return [Component("MAE reportado para HL y CL", YES,
        f"El conjunto citado contiene {len(data_frame)} filas. La Table 5 reporta MAE RF "
        f"y1={rows['MAE']['1'][1]} y y2={rows['MAE']['2'][1]}; Table 1 identifica y1 como Heating Load y y2 como Cooling Load. "
        "Los valores del resumen coinciden con el MAE fuera de muestra de la tabla. Se cotejó el resultado publicado; "
        "no se volvieron a entrenar los modelos ni a repetir los 100 ciclos de validación cruzada.", citations, "reported_result_crosscheck")]


def rf_superiority_components(text, bundle, source):
    if not RF_SUPERIORITY_CLAIM.fullmatch(text.strip()):
        return None

    def pending(reason, cites=None):
        return [Component("Errores fuera de muestra de RF frente a IRLS", OPEN, reason,
                          list(dict.fromkeys([source, *(cites or [])])))]
    located = _locate(bundle)
    if not located:
        return pending("No se extrajeron de forma unívoca las Tablas 5–7.")
    page_number, rows = located[0]
    citations = [source, *[bundle.registry.register_citation(bundle.main_pdf.rel_path,
                f"p.{page_number} Table {n} · out-of-sample error") for n in (5, 6, 7)]]
    details = []
    for metric in ("MAE", "MSE", "MRE"):
        for target in ("1", "2"):
            irls, rf = rows[metric][target]
            if rf >= irls:
                return [Component("Errores fuera de muestra de RF frente a IRLS", NO,
                    f"{metric} en y{target}: IRLS={irls}, RF={rf}; RF no presenta menor error.", citations)]
            reduction = (Decimal(1) - rf / irls) * 100
            details.append(f"{metric} y{target}: {irls}→{rf} ({reduction:.1f}% menor)")
    return [Component("Errores fuera de muestra de RF frente a IRLS", YES,
        "En las tres métricas fuera de muestra y ambos resultados, RF tiene menor error que IRLS: "
        + "; ".join(details) + ". Las tablas describen 10-fold cross-validation repetida 100 veces. "
        "Esto confirma la comparación reportada, no reejecuta los modelos ni asigna una prueba de significancia nueva.", citations, "reported_result_crosscheck")]
