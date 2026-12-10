"""Cross-checks the reported Meigs discrimination results against Table 3.

This checks that the abstract's C statistics and reported P values agree with
the paper's Table 3 and the packaged transcription. It does not refit the
prediction models or recalculate the nonparametric comparison.
"""
from decimal import Decimal, InvalidOperation
import re

import pdfplumber

from engine.verification.measurements import Component, NO, OPEN, YES


DISCRIMINATION_CLAIM = re.compile(
    r"^(?:In a model adjusted for (?P<adjustment>.+?), )?The C statistic was "
    r"(?P<without>0\.\d+) without the genotype score and "
    r"(?P<with>0\.\d+) with the score \(P\s*=\s*(?P<p>0\.\d+)\)\.$",
    re.I,
)
SEX_ODDS_CLAIM = re.compile(
    r"^The sex-adjusted odds ratio for diabetes was (?P<or>\d+(?:\.\d+)?) per risk allele "
    r"\(95% confidence interval, (?P<low>\d+(?:\.\d+)?) to (?P<high>\d+(?:\.\d+)?)\)\.$",
    re.I,
)


def _decimal(value):
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _model_hint(adjustment):
    if not adjustment:
        return None
    text = re.sub(r"\s+", " ", adjustment).casefold()
    if "self-reported family history" in text:
        return "sex and self-reported family history"
    if "body-mass index" in text and "triglyceride" in text:
        return "clinical risk factors"
    if text.strip() == "sex":
        return "sex"
    return None


def discrimination_table_components(text, bundle, source):
    """Verify exact reported C-statistic/P-value concordance with paper Table 3."""
    match = DISCRIMINATION_CLAIM.fullmatch(text.strip())
    if not match:
        return None

    def pending(reason, citations=None):
        return [Component(
            "Concordancia de resultados de discriminación con Table 3", OPEN,
            reason, list(dict.fromkeys([source, *(citations or [])])),
            evidence_level="reported_result_crosscheck",
        )]

    tables = [tb for tb in bundle.tables
              if tb.rel_path.endswith("data/table_3_model_discrimination.csv")]
    if len(tables) != 1 or bundle.main_pdf is None:
        return pending("No está disponible una Table 3 local única junto al artículo fuente.")
    table = tables[0]
    needed = {"model", "c_statistic_without_score", "c_statistic_with_score", "p_value_for_difference"}
    if not needed.issubset(set(table.df.columns)) or table.truncated:
        return pending("La transcripción local de Table 3 no tiene el esquema completo esperado.")

    expected = {
        "c_statistic_without_score": _decimal(match.group("without")),
        "c_statistic_with_score": _decimal(match.group("with")),
        "p_value_for_difference": _decimal(match.group("p")),
    }
    hint = _model_hint(match.group("adjustment"))
    if match.group("adjustment") and hint is None:
        return pending("La descripción del ajuste no se pudo vincular de forma segura a un modelo de Table 3.")
    rows = []
    for idx, row in table.df.iterrows():
        model = str(row["model"]).strip().casefold()
        if hint and hint not in model:
            continue
        if not hint and (
            _decimal(row["c_statistic_without_score"]) != expected["c_statistic_without_score"] or
            _decimal(row["c_statistic_with_score"]) != expected["c_statistic_with_score"]
        ):
            continue
        rows.append((idx, row, model))
    if len(rows) != 1:
        return pending("El texto no se vinculó a una fila única de Table 3.")

    idx, row, model = rows[0]
    actual = {key: _decimal(row[key]) for key in expected}
    if any(value is None for value in expected.values()) or any(value is None for value in actual.values()):
        return pending("Una cifra de la afirmación o de Table 3 no se pudo leer como valor decimal.")

    pdf_pages = []
    for page in bundle.main_pdf.pages:
        page_text = re.sub(r"\s+", " ", page.text).casefold()
        is_table3 = "table 3. risk of incident type 2 diabetes" in page_text or "table 3. (continued.)" in page_text
        if not is_table3:
            continue
        if all(str(v).casefold() in page_text for v in actual.values()):
            # Require the row's distinguishing label on the same printed table page.
            label_terms = ("family history" if "family history" in model else
                           "clinical risk factors" if "clinical risk factors" in model else "model 1")
            if label_terms in page_text:
                pdf_pages.append(page.page)

    if len(pdf_pages) != 1:
        return pending("La fila no se corroboró de forma única en el texto extraído de Table 3 del PDF.")

    csv_row_number = idx + table.header_line + 1
    citations = [source,
                 bundle.registry.register_citation(bundle.main_pdf.rel_path,
                                                   f"p.{pdf_pages[0]} Table 3"),
                 bundle.registry.register_citation(table.rel_path, f":L{csv_row_number}")]
    differences = [key for key in expected if expected[key] != actual[key]]
    if differences:
        details = ", ".join(f"{key}: claim={expected[key]}, Table 3={actual[key]}" for key in differences)
        return [Component(
            "Concordancia de resultados de discriminación con Table 3", NO,
            f"La fila «{row['model']}» contiene cifras distintas de la afirmación: {details}.",
            citations, evidence_level="reported_result_crosscheck",
        )]
    return [Component(
        "Concordancia de resultados de discriminación con Table 3", YES,
        f"La fila «{row['model']}» coincide en ambos C-statistics ({actual['c_statistic_without_score']}, "
        f"{actual['c_statistic_with_score']}) y P={actual['p_value_for_difference']}. "
        "Verifica consistencia del resultado publicado entre el texto y Table 3; no se reajustaron "
        "los modelos ni se volvió a calcular el contraste porque el bundle no incluye los registros individuales.",
        citations, evidence_level="reported_result_crosscheck",
    )]


def meigs_discrimination_reported_p_is_table_checked(text, components):
    """Avoid duplicating a generic P blocker after exact Table 3 concordance.

    This means the stated P value matches the published table; it does not mean
    the underlying statistical comparison was independently recalculated.
    """
    return bool(
        DISCRIMINATION_CLAIM.fullmatch(text.strip())
        and any(part.measurement == "Concordancia de resultados de discriminación con Table 3"
                and part.verdict == YES for part in (components or ()))
    )


def meigs_sex_odds_table_components(text, bundle, source):
    """Cross-check the abstract's sex-adjusted genotype-score OR against Table 3.

    This verifies agreement with the published model row only. The patient-level
    records and model specification needed to refit the pooled logistic model
    are not part of the bundle.
    """
    match = SEX_ODDS_CLAIM.fullmatch(text.strip())
    if not match:
        return None

    def pending(reason, citations=None):
        return [Component(
            "Concordancia del OR ajustado con Table 3", OPEN, reason,
            list(dict.fromkeys([source, *(citations or [])])),
            evidence_level="reported_result_crosscheck",
        )]

    if bundle.main_pdf is None:
        return pending("No está disponible el PDF para cotejar el OR con Table 3.")

    candidates = []
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            for page in pdf.pages:
                tables = []
                for table in page.extract_tables():
                    if not table:
                        continue
                    title = " ".join(str(cell or "") for row in table[:2] for cell in row)
                    if re.search(r"Table\s*3\.\s*Risk of Incident Type 2 Diabetes", title, re.I):
                        tables.append(table)
                if len(tables) != 1:
                    continue
                table = tables[0]
                rows = [re.sub(r"\s+", " ", " ".join(str(cell or "").strip() for cell in row)).strip()
                        for row in table]
                model_starts = [i for i, row in enumerate(rows)
                                if re.search(r"Model 1: adjusted for sex", row, re.I)]
                model2_starts = [i for i, row in enumerate(rows)
                                 if re.search(r"Model 2: adjusted for sex and self-reported family history", row, re.I)]
                if len(model_starts) != 1 or len(model2_starts) != 1 or model2_starts[0] <= model_starts[0]:
                    continue
                block = rows[model_starts[0]:model2_starts[0]]
                genotype_sections = [i for i, row in enumerate(block)
                                     if re.fullmatch(r"Genotype score", row, re.I)]
                if len(genotype_sections) != 1:
                    continue
                i = genotype_sections[0]
                following = block[i + 1:i + 4]
                odds = [re.fullmatch(r"Odds ratio\s+—\s+(\d+(?:\.\d+)?)", row, re.I) for row in following]
                cis = [re.fullmatch(r"95% CI\s+—\s+(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)", row, re.I) for row in following]
                odds = [m for m in odds if m]
                cis = [m for m in cis if m]
                if len(odds) == 1 and len(cis) == 1:
                    candidates.append((page.page_number, odds[0].group(1), cis[0].group(1), cis[0].group(2)))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return pending("No se pudo extraer la estructura de Table 3 de forma reproducible.")

    if len(candidates) != 1:
        return pending("El OR no se pudo vincular a una fila única del modelo 1 (ajustado por sexo) de Table 3.")
    page, table_or, table_low, table_high = candidates[0]
    citation = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page} Table 3 · Model 1, genotype score")
    reported = tuple(_decimal(match.group(k)) for k in ("or", "low", "high"))
    published = tuple(_decimal(v) for v in (table_or, table_low, table_high))
    if any(v is None for v in (*reported, *published)):
        return pending("Una cifra del OR o de su intervalo no se pudo leer de forma inequívoca.", [citation])
    if reported != published:
        return [Component(
            "Concordancia del OR ajustado con Table 3", NO,
            f"El resumen declara OR/IC {reported}; Table 3, Model 1 (ajustado por sexo), declara {published}.",
            [source, citation], evidence_level="reported_result_crosscheck",
        )]
    return [Component(
        "Concordancia del OR ajustado con Table 3", YES,
        f"El resumen y la fila de Table 3, Model 1 (ajustado por sexo), coinciden: OR={table_or}, IC 95% {table_low}–{table_high}. "
        "Esto comprueba consistencia del resultado publicado; no se reajustó la regresión logística agrupada ni se recalculó su incertidumbre.",
        [source, citation], evidence_level="reported_result_crosscheck",
    )]
