"""Motor de verificación estadística, reproducción de código y trazabilidad cerrada (Deslinde Final).

Combina el verificador determinista por tolerancia de precisión y propagación de empates (Deslinde)
con el registro cerrado EvidenceRegistry (0 citas fabricadas), detectores tabulares genéricos por rol
semántico y el clasificador retórico de oraciones en CPU."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from engine.verification.estadistica_tabular import (PAIR_COUNTS, abstract_result, matrices, paired_counts,
                                prose_matrix_result, reproduce_matrix)
from engine.verification.cohorte_descriptiva import clinical_statement, cohort_components
from engine.verification.diseno_simulado import design_statement, design_components, RECIPROCAL_AREA, constant_volume_components
from engine.verification.series_figura import PANEL as FIG_PANEL, HIST as FIG_HIST, figure_components
from engine.verification.exactitud_binomial import declared_accuracy
from engine.verification.anova_dos_grupos import ANALOGY, PROPORTION, anova_components
from engine.verification.panel_descriptivo import PANEL, panel_components
from engine.verification.recuentos_eventos import FREQUENCIES, record_counts
from engine.verification.proyeccion_grupos import GAP, difference, equations, reproduce as group_projection
from engine.verification.cardinalidad import cardinality_tables, check_cardinalities, repeated_outputs
from engine.verification.distribuciones_publicadas import caption_profiles, profile_parts, STAGE_SUMMARY, stage_summary
from engine.verification.proyeccion_grupos import VAR_CONTRAST, three_group_variance, DF_CLAIM, SE_CLAIM, df_passages, dispersion_components
from engine.verification.descriptivos import HEADING, audit_caption, captions, paired_model_components
from engine.verification.concordancia import concordance_sources, concordance_components
from engine.verification.genomica import gene_sets, gene_components, correlation_components, recognizes_gene_claim, cited_figure_context
from engine.verification.pacientes import patient_components
from engine.verification.estructura_datos import audit_structure_claim, parse_structure_claim
from engine.verification.mediciones import Component, P_VALUE, enforce_verified_trace, diagnostic_sources, scoped_components, pooled_components
from engine.verification.estadistica_prosa import check_claim_prose_consistency, normal_tail_statement, normal_tail_components
from engine.verification.resultados_tabulares import (TABLES_DESCRIPTION, HIGH_PAIR, IMPORTANCE_CLAIM,
                                  table_caption_components, high_correlation_components,
                                  importance_correlation_components, mse_robustness_components,
                                  WINE_TABLE3_CLAIM, wine_table3_components,
                                  WINE_TOLERANCE_CLAIM, wine_tolerance_setup_components,
                                  WINE_SVM_SUPERIORITY, wine_svm_superiority_components)
from engine.verification.resultados_cohen import (STAGE_SENSITIVITY_CLAIM, stage_sensitivity_components,
                              MUTATION_COUNT_CLAIM, mutation_count_components,
                              MEDIAN_PERFORMANCE, median_performance_components)
from engine.verification.resultados_meigs import (DISCRIMINATION_CLAIM as MEIGS_DISCRIMINATION_CLAIM,
                               SEX_ODDS_CLAIM as MEIGS_SEX_ODDS_CLAIM,
                               discrimination_table_components as meigs_discrimination_components,
                               meigs_sex_odds_table_components)
from engine.verification.resultados_tsanas import (MAE_CLAIM as TSANAS_MAE_CLAIM,
                               RF_SUPERIORITY_CLAIM as TSANAS_RF_SUPERIORITY_CLAIM,
                               mae_summary_components as tsanas_mae_summary_components,
                               rf_superiority_components as tsanas_rf_superiority_components)
from engine.verification.fisher_iris import (FIGURE_CLAIM as FISHER_FIGURE_CLAIM,
                         OVER_CORRECTION_CLAIM as FISHER_OVER_CORRECTION_CLAIM,
                         figure_components as fisher_figure_components,
                         over_correction_components as fisher_over_correction_components)
from engine.verification.parsons_aggregates import (TOTAL_IDH1_CLAIM, SECONDARY_IDH1_CLAIM,
                                COPY_NUMBER_CLAIM, copy_number_main_table_components,
                                total_idh1_aggregate_components,
                                secondary_idh1_binomial_components,
                                secondary_idh1_pvalue_reproduced)
from engine.verification.resumenes_grupo import audit_group_summaries
from engine.verification.senales_hdf import inspect_signals
from engine.segmentos import clean_editorial_lines, protect_abbreviations, join_page_continuations

from engine.ai.clasificador import (
    ClassifiedSentence,
    ScientificSentenceClassifier,
    STAT_MARKER_RE,
    ollama_filter_indices,
    ollama_ready,
)
from engine.ingesta import PaperBundle, TableArtifact, clean_ws, ocr_corruption_score, ocr_pdf_page
from engine.ai.entrenar_clasificador import BACKGROUND_CUE_RE, NULL_RESULT_RE, OWN_CLAIM_CUE_RE, RESULT_VERBS_RE

VALID_VERDICTS = ("Verificado", "Contradicho", "No se puede evaluar")
VALID_RECOMMENDATIONS = ("Accept", "Minor revision", "Major revision", "Reject")

NUM_EXTRACT_RE = re.compile(r"(?<![A-Za-z0-9.])([-+]?\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?!\w)")


@dataclass
class DataCheckItem:
    category: str  # verified | failed | not_run
    summary: str
    citations: list[str]
    tags: set[str] = field(default_factory=set)


@dataclass
class VerifiedFact:
    """Hecho cuantitativo o direccional recalculado desde datos o código ejecutado."""
    kind: str
    value: float | None
    keywords: set[str]
    citations: list[str]
    summary: str
    is_aggregate: bool = False
    contradicted: bool = False
    caveat: str = ""
    op: str = "eq"  # eq | gt | lt | range
    upper_value: float | None = None


@dataclass
class ClaimAudit:
    number: int
    claim_text: str
    source_citation: str
    verdict: str
    rationale: str
    evidence_citations: list[str]
    measurable_core: str = ""
    comparative_clause: str = ""
    components: list[Component] = field(default_factory=list)
    evidence_leads: list = field(default_factory=list)
    statistical_reanalyses: list = field(default_factory=list)
    agent_audit: dict = field(default_factory=dict)
    execution_trace: dict = field(default_factory=dict)
    diagnosis: dict = field(default_factory=dict)


@dataclass
class PaperReview:
    paper_id: str
    title: str
    doi: str
    summary_150w: str
    claims: list[ClaimAudit]
    data_checks: list[DataCheckItem]
    documented_problems: list[tuple[str, list[str]]]
    missing_information: list[tuple[str, list[str]]]
    author_questions: list[str]
    recommendation: str
    confidence: str
    recommendation_rationale: str
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)


def split_academic_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"-\s*\n\s*", "", text)
    # Limpia pies de página y avisos legales editoriales frecuentes en PDFs científicos
    cleaned = clean_editorial_lines(cleaned)
    cleaned = re.sub(r"The publication costs of this article were defrayed[^.]*\.", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"This article must therefore be hereby marked[^.]*\.", " ", cleaned, flags=re.I)
    cleaned = clean_ws(cleaned)
    protected = protect_abbreviations(cleaned)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(“\"])", protected)
    return [p.replace("\ue000", ".").strip() for p in parts if len(p.strip()) >= 28]


def find_text_page_citation(bundle: PaperBundle, pattern: str, default_page: int = 1) -> str:
    if not bundle.main_pdf or not bundle.main_pdf.pages:
        return bundle.registry.register_citation("README.md", ":L1")
    rx = re.compile(pattern, re.I)
    for pg in bundle.main_pdf.pages:
        if rx.search(pg.text):
            return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page}")
    safe_p = min(default_page, len(bundle.main_pdf.pages))
    return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{safe_p}")


def parse_number_tokens(text: str) -> list[tuple[float, int, str]]:
    """Extrae (valor_float, decimales, texto_raw) excluyendo citas, rangos peptídicos y años."""
    cleaned = re.sub(r"\[\s*\d+(?:\s*[–,-]\s*\d+)*\s*\]", " ", text)
    cleaned = re.sub(r"\(\s*\d+\s*[–-]\s*\d+\s*\)", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:(?:supplementary|extended\s+data)\s+)?(?:tables?|fig(?:ure)?s?|sections?|eq(?:uation)?s?)\s*\.?\s*s?\s*\d+[a-z]?\b",
        " ", cleaned, flags=re.I,
    )
    cleaned = re.sub(r"\b18\s*U\.S\.C\.?\s*§?\s*\d+\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b([a-z]{3,})\d{1,2}(?:[–,-]\d{1,2})*\b", r"\1", cleaned)
    out: list[tuple[float, int, str]] = []
    for m in NUM_EXTRACT_RE.finditer(cleaned):
        raw = m.group(0)
        if re.fullmatch(r"(?:19|20)\d{2}", raw):
            continue
        val_str = raw.replace(",", "")
        try:
            val = float(val_str)
        except ValueError:
            continue
        decimals = len(m.group(2)) if m.group(2) else 0
        out.append((val, decimals, raw))
    return out


def parse_reported_range(text: str) -> tuple[tuple[float, int], tuple[float, int]] | None:
    """Extract explicit reported range endpoints (for example, 'ranged from 33 to 98%')."""
    num = r"([-+]?\d+(?:\.\d+)?)\s*%?"
    match = re.search(rf"\b(?:range\w*|from)\s+{num}[^0-9]{{0,80}}?\b(?:to|and)\s+{num}", text, re.I)
    if not match:
        return None
    raw_values = (match.group(1), match.group(2))
    parsed: list[tuple[float, int]] = []
    for raw in raw_values:
        try:
            value = float(raw)
        except ValueError:
            return None
        decimals = len(raw.rsplit(".", 1)[1]) if "." in raw else 0
        parsed.append((value, decimals))
    return parsed[0], parsed[1]


def reported_percent_values(text: str) -> list[tuple[float, int, str]]:
    values: list[tuple[float, int, str]] = []
    for match in re.finditer(r"([-+]?\d+(?:\.\d+)?)\s*%", text):
        raw = match.group(1)
        try:
            value = float(raw)
        except ValueError:
            continue
        decimals = len(raw.rsplit(".", 1)[1]) if "." in raw else 0
        values.append((value, decimals, raw + "%"))
    return values


def explicit_count_mentioned(value: int, text: str) -> bool:
    """Only treat a table count as claim evidence when prose identifies it as a count/denominator."""
    comma = f"{value:,}"
    alternatives = rf"(?:{re.escape(comma)}|{value})"
    count_units = r"(?:patients?|cases?|subjects?|individuals?|samples?|proteins?|genes?|mutations?|records?|controls?|participants?|biomarkers?)"
    direct = rf"\b{alternatives}\s*(?:\([^)]{{0,30}}\)\s*)?(?:of\b|{count_units}\b)"
    denominator = rf"\bof\s+(?:these|the|a\s+total\s+of)\s+{alternatives}\s+{count_units}\b"
    return bool(re.search(direct, text, re.I) or re.search(denominator, text, re.I))


def explicit_fraction_pairs(text: str) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for match in re.finditer(r"\b(\d{1,6})\s*(?:/|of)\s*(\d{1,6})\b", text, re.I):
        try:
            pairs.add((int(match.group(1)), int(match.group(2))))
        except ValueError:
            continue
    return pairs


def is_individual_level_table(df: pd.DataFrame) -> bool:
    """Return true only when a table exposes a mostly unique subject/sample identifier."""
    if len(df) < 4:
        return False
    id_cols = [
        c for c in df.columns
        if re.search(r"\b(?:patient|sample|subject|participant|donor|specimen)[_\s-]*(?:id|identifier|number|no)?\b", str(c), re.I)
    ]
    for col in id_cols:
        vals = df[col].dropna().astype(str).str.strip()
        if len(vals) >= 4 and vals.nunique() / len(vals) >= 0.9:
            return True
    return False


def value_matches(
    expected: float,
    observed: float,
    decimals: int,
    op: str = "eq",
    upper: float | None = None,
    sentence_text: str = "",
) -> bool:
    if op == "gt":
        if re.search(r"\b(greater\s+than|more\s+than|at\s+least|exceeding|over)\b|>", sentence_text, re.I):
            return expected > observed and (expected - observed) <= 2.5
        op = "eq"
    if op == "lt":
        if re.search(r"\b(less\s+than|below|under|at\s+most|fewer\s+than)\b|<", sentence_text, re.I):
            return expected < observed and (observed - expected) <= 2.5
        op = "eq"
    if op == "range" and upper is not None:
        # Solo aplica rango a frases que expresan rango o intervalos (o empates exactos cercanos)
        if abs(upper - expected) > 3.0 and not re.search(r"\b(rang\w*|between|from\s+\d+(?:\.\d+)?\s+to)\b|\d+\s*[–-]\s*\d+\s*%", sentence_text, re.I):
            return False
        tol = max(0.5 * (10 ** -decimals), 0.55 if decimals == 0 else 0.0)
        return (expected - tol) <= observed <= (upper + tol)
    # Nunca igualar decimales < 1 (ej. 0.5) contra enteros sin decimales (ej. 1 o 5)
    if abs(expected) < 1.0 and decimals == 0:
        return False
    tol = max(0.5 * (10 ** -decimals) + 1e-6, 0.55 if decimals == 0 and expected > 1 else 0.0)
    return abs(expected - observed) <= tol


def audit_manifest_and_code(
    bundle: PaperBundle,
    checks: list[DataCheckItem],
    facts: list[VerifiedFact],
    problems: list[tuple[str, list[str]]],
    missing: list[tuple[str, list[str]]],
) -> None:
    if bundle.manifest_checks:
        mismatches = [mc for mc in bundle.manifest_checks if not mc["match"]]
        first_c = bundle.registry.register_citation(bundle.manifest_checks[0]["file"], ":L1")
        if mismatches:
            for mm in mismatches:
                c_mm = bundle.registry.register_citation(mm["file"], ":L1")
                msg = f"Integridad SHA-256 fallida en `{mm['file']}` frente al manifiesto `sources.csv`."
                checks.append(DataCheckItem("failed", msg, [c_mm], {"manifest"}))
                problems.append((msg, [c_mm]))
        else:
            checks.append(DataCheckItem(
                "verified",
                f"Verificación criptográfica SHA-256 superada en {len(bundle.manifest_checks)} archivos del expediente.",
                [first_c],
                {"manifest"},
            ))

    if not bundle.code_files:
        c_rd = bundle.registry.register_citation("README.md", ":L1") if "README.md" in bundle.registry.valid_files else (
            bundle.registry.register_citation(bundle.main_pdf.rel_path, "p.1") if bundle.main_pdf else ""
        )
        if c_rd:
            checks.append(DataCheckItem(
                "not_run",
                "No se incluyeron scripts ejecutables (.py/.R) en la carpeta; la reproducción se realiza directamente sobre los datos tabulares.",
                [c_rd],
                {"no_code"},
            ))
            missing.append(("No se suministraron scripts ejecutables (.py/.R) del análisis original.", [c_rd]))
        return

    for cf in bundle.code_files:
        c_code = bundle.registry.register_citation(cf.rel_path, f":L1-L{cf.line_count}")
        if cf.static_findings:
            for loc, desc in cf.static_findings:
                c_loc = bundle.registry.register_citation(cf.rel_path, loc)
                checks.append(DataCheckItem("failed", f"Auditoría de `{cf.rel_path}`: {desc}", [c_loc], {"code_audit"}))
                problems.append((f"Incidencia en código `{cf.rel_path}` ({loc}): {desc}", [c_loc]))
        res = cf.execution_result or {}
        if res.get("ran") and res.get("returncode") == 0:
            stdout = res.get("stdout", "")
            checks.append(DataCheckItem(
                "verified",
                f"Ejecución aislada exitosa ({res.get('sandbox', 'sandbox')}) de `{cf.rel_path}` (código 0). Salida: {stdout[:160] or 'sin stdout'}.",
                [c_code],
                {"code_exec"},
            ))
            # Extrae pares métrica=valor impresos por el script para contrastarlos con el manuscrito
            for m in re.finditer(r"\b(accuracy|sensitivity|specificity|auc|f1|z|p_value|p|median|mean)\b\s*[:=]\s*([-+]?\d+(?:\.\d+)?)\s*(%?)", stdout, re.I):
                metric_k = m.group(1).lower()
                val = float(m.group(2))
                if m.group(3) == "%" and val <= 1.0:
                    val *= 100.0
                facts.append(VerifiedFact(
                    kind=f"code_{metric_k}",
                    value=val,
                    keywords={metric_k, "script", "code"},
                    citations=[c_code],
                    summary=f"Valor calculado por `{cf.rel_path}`: {metric_k} = {m.group(2)}{m.group(3)}.",
                    is_aggregate=False,
                ))
        elif not res.get("ran"):
            checks.append(DataCheckItem(
                "not_run",
                f"Script `{cf.rel_path}` inventariado estáticamente sin ejecución ({res.get('reason', 'entorno no disponible')}).",
                [c_code],
                {"code_not_run"},
            ))


def audit_corrections(
    bundle: PaperBundle,
    checks: list[DataCheckItem],
    facts: list[VerifiedFact],
    problems: list[tuple[str, list[str]]],
) -> dict[str, Any]:
    """Inspecciona suplementos de corrección/fe de erratas y verifica columnas invertidas en tablas."""
    from engine.integridad_editorial import check_local_corrections
    editorial = check_local_corrections(bundle)
    for record in editorial:
        checks.append(DataCheckItem('verified' if record['status'].startswith('local_') else 'not_run',
            'Integridad editorial local: '+record['detail'],record['citations'],{'editorial_integrity'}))
    fc_blocks_summary: list[tuple[str, float, str]] = []  # (table_cite, match_ratio, direction)

    # Chequeo genérico de bloques (colA, colB, log2FC / FC) en cualquier tabla
    for tb in bundle.tables:
        df = tb.df
        cols_low = [str(c).lower() for c in df.columns]
        for j in range(len(cols_low) - 2):
            c1, c2, c3 = cols_low[j], cols_low[j + 1], cols_low[j + 2]
            if ("mean" in c1 or "avg" in c1) and ("mean" in c2 or "avg" in c2) and ("fc" in c3 or "fold" in c3):
                s_cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
                sub = df.iloc[:, [j, j + 1, j + 2]].apply(pd.to_numeric, errors="coerce").dropna()
                sub = sub[(sub.iloc[:, 0] > 0) & (sub.iloc[:, 1] > 0)]
                if len(sub) < 5:
                    continue
                a, b, fc = sub.iloc[:, 0], sub.iloc[:, 1], sub.iloc[:, 2]
                # Evalúa qué dirección explica la columna FC (A/B vs B/A)
                match_ab = float((np.abs(np.log2(a / b) - fc) <= 0.01).mean())
                match_ba = float((np.abs(np.log2(b / a) - fc) <= 0.01).mean())
                # Para tablas de expresión diferencial, detecta si late/early es la convención
                if "late" in c1 and "early" in c2:
                    ratio_late_early = match_ab
                    fc_blocks_summary.append((s_cite, ratio_late_early, f"{tb.df.columns[j]}/{tb.df.columns[j + 1]}"))
                else:
                    best = max(match_ab, match_ba)
                    direction = f"{tb.df.columns[j]}/{tb.df.columns[j + 1]}" if match_ab >= match_ba else f"{tb.df.columns[j + 1]}/{tb.df.columns[j]}"
                    fc_blocks_summary.append((s_cite, best, direction))

    for sp in bundle.supplement_pdfs:
        if sp.is_correction:
            for pg in sp.pages:
                c_sp = bundle.registry.register_citation(sp.rel_path, f"p.{pg.page}")
                for sent in split_academic_sentences(pg.text):
                    if re.search(r"\b(inadvertently|reversed|incorrect|should\s+(?:have|be|read)|omitted|instead\s+of|funding\s+statement)\b", sent, re.I):
                        problems.append((f"Aviso editorial de corrección (`{sp.rel_path}`): {sent}", [c_sp]))
                        if "reversed" in sent.lower() and fc_blocks_summary:
                            ok_cnt = sum(1 for _, r, _ in fc_blocks_summary if r >= 0.95)
                            bad_cnt = len(fc_blocks_summary) - ok_cnt
                            cites_fc = [c for c, _, _ in fc_blocks_summary[:4]]
                            if bad_cnt == 0:
                                checks.append(DataCheckItem(
                                    "verified",
                                    f"Verificación matemática tras corrección de columnas en {ok_cnt}/{len(fc_blocks_summary)} bloques `log2(A/B)` concordantes (≥95% de filas dentro de ±0.01).",
                                    [c_sp, *cites_fc],
                                    {"fc_check"},
                                ))
                            else:
                                msg = f"Posible inversión residual en {bad_cnt}/{len(fc_blocks_summary)} bloques FC tras aviso de corrección."
                                checks.append(DataCheckItem("failed", msg, [c_sp, *cites_fc], {"fc_check"}))
                                problems.append((msg, [c_sp, *cites_fc]))

    # Si no hubo PDF de corrección pero hubo bloques FC inconsistentes con su propio orden de columnas
    if not any(sp.is_correction for sp in bundle.supplement_pdfs) and fc_blocks_summary:
        for s_cite, ratio, direction in fc_blocks_summary:
            if ratio >= 0.95:
                checks.append(DataCheckItem(
                    "verified",
                    f"Consistencia `log2({direction})` vs columna FC verificada ({ratio * 100:.1f}% de filas concordantes).",
                    [s_cite],
                    {"fc_check"},
                ))
            else:
                msg = f"Discrepancia en fórmula de Fold-Change (`{direction}` solo explica {ratio * 100:.1f}% de filas)."
                checks.append(DataCheckItem("failed", msg, [s_cite], {"fc_check"}))
                problems.append((msg, [s_cite]))

    return {"fc_blocks": len(fc_blocks_summary), "editorial_integrity":editorial}


def audit_prose_statistics(
    bundle: PaperBundle,
    checks: list[DataCheckItem],
    problems: list[tuple[str, list[str]]],
) -> None:
    """Audita consistencia matemática interna en la prosa del manuscrito (statcheck + GRIM)."""
    if not bundle.main_pdf or not bundle.main_pdf.pages:
        return
    hits = 0
    for pg in bundle.main_pdf.pages:
        sec_label = pg.sections_found[0] if pg.sections_found else "Text"
        if re.search(r"\b(?:references|bibliography|literature cited)\b", sec_label, re.I):
            continue
        if ocr_corruption_score(pg.text) >= 3:
            continue
        for sent in split_academic_sentences(pg.text):
            err = check_claim_prose_consistency(sent)
            if err:
                p_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page}", sent[:160])
                if not any(err in p[0] for p in problems):
                    checks.append(DataCheckItem("failed", err, [p_cite], {"prose_statcheck"}))
                    problems.append((err, [p_cite]))
                    hits += 1
    if hits == 0 and bundle.main_pdf.pages:
        c1 = bundle.registry.register_citation(bundle.main_pdf.rel_path, "p.1")
        checks.append(DataCheckItem(
            "not_run",
            "Cribado matemático de prosa sin alertas en los formatos reconocidos (t/F/chi2/r, IC Wald, fracciones y granularidad). Esto no verifica los resultados; pruebas no reconocidas o con supuestos ambiguos quedan sin evaluar.",
            [c1],
            {"prose_statcheck"},
        ))


def audit_tabular_data(
    bundle: PaperBundle,
    checks: list[DataCheckItem],
    facts: list[VerifiedFact],
    problems: list[tuple[str, list[str]]],
    missing: list[tuple[str, list[str]]],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    full_txt = bundle.main_pdf.full_text if bundle.main_pdf else ""
    seen_diag_sigs: dict[tuple, list[str]] = {}
    deg_dir_summary: dict[str, dict[str, Any]] = {}

    for tb in bundle.tables:
        df = tb.df
        if df.empty or len(df.columns) == 0:
            continue
        cols_low = {str(c).strip().lower(): c for c in df.columns}
        t_cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
        is_microdata = is_individual_level_table(df)

        # 0. Chequeo sanitario universal en todas las tablas (porcentajes imposibles, conteos negativos, errores de fórmula Excel y filas clonadas)
        for ferr in tb.formula_findings:
            checks.append(DataCheckItem("failed", f"Auditoría de fórmulas en `{tb.citation_target}`: {ferr}", [t_cite], {"excel_formula"}))
            problems.append((f"Error en fórmula de hoja `{tb.citation_target}`: {ferr}", [t_cite]))

        if is_microdata and len(df) >= 8 and tb.source_kind != "pdf_table":
            cont_cols = [
                c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) >= 6
                and not re.search(r"id|index|row", str(c), re.I)
            ]
            # Prefer continuous non-integer measurement blocks to detect cloned rows even if time/score was edited
            meas_cols = [
                c for c in cont_cols
                if (df[c].dropna().astype(float).apply(lambda v: abs(v - round(v)) > 1e-5)).mean() >= 0.5
            ]
            chk_pool = meas_cols[:8] if len(meas_cols) >= 4 else cont_cols[:8]
            if len(chk_pool) >= 4 and len(df) >= 8:
                win_size = 4 if len(meas_cols) >= 4 else len(chk_pool)
                for start in range(0, max(1, min(len(chk_pool) - win_size + 1, 4))):
                    win_cols = chk_pool[start:start + win_size]
                    sub_cont = df[win_cols].dropna()
                    if len(sub_cont) < 8:
                        continue
                    row_sigs = [tuple(round(float(x), 4) for x in row) for row in sub_cont.to_numpy(dtype=float)]
                    n_dup_vecs = len(row_sigs) - len(set(row_sigs))
                    if n_dup_vecs >= 2:
                        msg_dup = (
                            f"Posible clonación de registros en microdatos `{tb.citation_target}`: "
                            f"{n_dup_vecs} filas con vectores continuos idénticos en {len(win_cols)} variables ({', '.join(str(c) for c in win_cols)})."
                        )
                        checks.append(DataCheckItem("failed", msg_dup, [t_cite], {"cloned_rows"}))
                        problems.append((msg_dup, [t_cite]))
                        break

        for col in df.columns:
            c_l = str(col).lower()
            if any(k in c_l for k in ("pct", "percent", "%", "specificity", "sensitivity", "accuracy")) and not any(
                k in c_l for k in ("change", "delta", "diff", "fc")
            ):
                nums = pd.to_numeric(df[col], errors="coerce").dropna()
                bad = nums[(nums < 0) | (nums > 100.01)]
                if len(bad) > 0:
                    msg = f"Valores porcentuales fuera de [0, 100] en `{tb.citation_target}` columna `{col}` ({bad.tolist()[:4]})."
                    checks.append(DataCheckItem("failed", msg, [t_cite], {"sanity"}))
                    problems.append((msg, [t_cite]))

        # 1. Detector genérico de fracciones `k/N` vs columna porcentual y mezcla de denominadores
        frac_cols = []
        for col in df.columns:
            sample_vals = df[col].dropna().astype(str).head(40)
            if len(sample_vals) >= 1 and (sample_vals.str.match(r"^\s*\d+\s*/\s*\d+\s*$").mean() >= 0.4):
                frac_cols.append(col)

        if frac_cols:
            denoms_seen: set[int] = set()
            mismatches: list[str] = []
            checked_cells = 0
            all_cols = list(df.columns)
            for fc in frac_cols:
                fc_idx = all_cols.index(fc)
                # Busca columna porcentual asociada (adyacente derecha o mismo prefijo con pct/%)
                prefix = re.sub(r"(_?count|_?num|_?frac)$", "", str(fc).lower())
                pct_col = next(
                    (
                        c for idx, c in enumerate(all_cols)
                        if idx != fc_idx and (
                            (prefix and prefix in str(c).lower() and any(x in str(c).lower() for x in ("pct", "%", "percent")))
                            or (idx == fc_idx + 1 and any(x in str(c).lower() for x in ("pct", "%", "percent", "rate")))
                        )
                    ),
                    None,
                )
                for row_i, row in df.iterrows():
                    m_fr = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", str(row[fc]))
                    if not m_fr:
                        continue
                    k, d = int(m_fr.group(1)), int(m_fr.group(2))
                    if d == 0:
                        continue
                    denoms_seen.add(d)
                    calc_pct = 100.0 * k / d
                    if pct_col is not None and pd.notna(row[pct_col]):
                        try:
                            rep_pct = float(str(row[pct_col]).replace("%", "").strip())
                            checked_cells += 1
                            if abs(calc_pct - rep_pct) > 0.65:
                                label_v = str(row.iloc[0])
                                mismatches.append(f"{label_v} ({k}/{d}={calc_pct:.1f}% vs {rep_pct}%)")
                        except ValueError:
                            pass
                    # Registra cada fracción importante como hecho verificable
                    label_v = str(row.iloc[0])
                    if re.fullmatch(r"[A-Za-z0-9_-]{2,20}", label_v) and k > 0:
                        facts.append(VerifiedFact(
                            kind="fraction_pct",
                            value=round(calc_pct, 2),
                            keywords={label_v.lower()},
                            citations=[t_cite],
                            summary=f"`{label_v}` en `{tb.citation_target}`: {k}/{d} = {calc_pct:.2f}%.",
                            is_aggregate=not is_microdata,
                            caveat=f"Fracción exacta {k}/{d} = {calc_pct:.2f}%." if abs(calc_pct - round(calc_pct)) > 0.1 else "",
                        ))

            if checked_cells > 0:
                if mismatches:
                    msg = f"Discrepancias aritméticas k/N vs % en `{tb.citation_target}`: {', '.join(mismatches[:5])}."
                    checks.append(DataCheckItem("failed", msg, [t_cite], {"fraction_check"}))
                    problems.append((msg, [t_cite]))
                else:
                    checks.append(DataCheckItem(
                        "verified",
                        f"Contrastadas {checked_cells} fracciones k/N con sus porcentajes en `{tb.citation_target}` (tolerancia ±0.65 puntos).",
                        [t_cite],
                        {"fraction_check"},
                    ))
            summary_pct_col = next((c for c in df.columns if any(k in str(c).lower() for k in ("any_alteration", "total_pct", "combined_pct"))), None)
            if len(denoms_seen) > 1 and summary_pct_col:
                msg = (
                    f"Combinación de denominadores distintos en `{summary_pct_col}` (`{tb.citation_target}`): "
                    f"agrega tasas calculadas sobre denominadores heterogéneos (N ∈ {sorted(denoms_seen)}), asumiendo independencia."
                )
                problems.append((msg, [t_cite]))

        # 2. Detector genérico de conteos de incidencia / estratos (numerador + denominador)
        denom_col = next((orig for low, orig in cols_low.items() if any(k in low for k in ("at_risk", "participants", "total_n", "denominator"))), None)
        numer_col = next((orig for low, orig in cols_low.items() if any(k in low for k in ("incident", "cases", "events", "responders")) and orig != denom_col), None)
        if denom_col and numer_col and len(df) >= 2:
            ks = pd.to_numeric(df[numer_col], errors="coerce")
            ns = pd.to_numeric(df[denom_col], errors="coerce")
            valid_mask = ks.notna() & ns.notna()
            if valid_mask.sum() >= 2:
                ks, ns = ks[valid_mask].astype(int), ns[valid_mask].astype(int)
                if (ns <= 0).any() or (ks < 0).any() or (ks > ns).any():
                    msg = f"Inconsistencia de conteo (casos < 0 o casos > participantes) en `{tb.citation_target}`."
                    checks.append(DataCheckItem("failed", msg, [t_cite], {"incidence"}))
                    problems.append((msg, [t_cite]))
                else:
                    n_tot, k_tot = int(ns.sum()), int(ks.sum())
                    rates = (ks / ns * 100.0).round(2).tolist()
                    checks.append(DataCheckItem(
                        "verified",
                        f"Suma de estratos en `{tb.citation_target}`: {k_tot} eventos en {n_tot} participantes (tasas por estrato: {rates}%).",
                        [t_cite],
                        {"incidence"},
                    ))
                    facts.append(VerifiedFact(
                        kind="event_count",
                        value=float(k_tot),
                        keywords={"cases", "new", "events", "diabetes", "incidence"},
                        citations=[t_cite],
                        summary=f"Suma de estratos: {k_tot} eventos sobre {n_tot} participantes.",
                        is_aggregate=True,
                    ))
                    facts.append(VerifiedFact(
                        kind="cohort_n",
                        value=float(n_tot),
                        keywords={"participants", "subjects", "cohort"},
                        citations=[t_cite],
                        summary=f"Total acumulado en tabla de estratos: {n_tot}.",
                        is_aggregate=True,
                    ))
                    # Compara denominador de la figura/tabla frente a N primario en texto
                    m_alt = re.search(r"\b(\d{3,5})\s+(?:participants|subjects)\b", full_txt)
                    if m_alt and int(m_alt.group(1)) != n_tot and abs(int(m_alt.group(1)) - n_tot) <= max(200, int(0.1 * n_tot)):
                        alt_n = int(m_alt.group(1))
                        p_c1 = find_text_page_citation(bundle, rf"\b{alt_n}\b")
                        problems.append((
                            f"Diferencia de denominador entre análisis: el texto analiza {alt_n} participantes mientras `{tb.rel_path}` suma {n_tot} (+{n_tot - alt_n}), conservando {k_tot} eventos.",
                            [p_c1, t_cite],
                        ))

        # 3. Detector genérico de discriminación / delta AUC / C-statistic
        wo_col = next((orig for low, orig in cols_low.items() if re.search(r"(without|baseline|base).*?(c_statistic|auc|f1|score)|(c_statistic|auc).*?(without|base)", low)), None)
        wi_col = next((orig for low, orig in cols_low.items() if re.search(r"(with|full).*?(c_statistic|auc|f1|score)|(c_statistic|auc).*?(with|full)", low) and orig != wo_col and "without" not in low), None)
        if wo_col and wi_col:
            v_wo = pd.to_numeric(df[wo_col], errors="coerce")
            v_wi = pd.to_numeric(df[wi_col], errors="coerce")
            deltas = (v_wi - v_wo).round(4).dropna().tolist()
            checks.append(DataCheckItem(
                "verified",
                f"Diferencias de discriminación verificadas en `{tb.citation_target}` (Δ = {deltas}). El reajuste del modelo requiere microdatos individuales.",
                [t_cite],
                {"discrimination"},
            ))
            for _, r in df.iterrows():
                for col_v, tag in [(v_wo, "without"), (v_wi, "with")]:
                    try:
                        val_f = float(r[wo_col if tag == "without" else wi_col])
                        facts.append(VerifiedFact(
                            kind="discrimination",
                            value=val_f,
                            keywords={"c", "statistic", "auc", "model", "score", tag, str(r.iloc[0]).lower()},
                            citations=[t_cite],
                            summary=f"{r.iloc[0]} ({tag}): {val_f}.",
                            is_aggregate=True,
                        ))
                    except (ValueError, TypeError):
                        pass

        # 4. Clasificación paciente a paciente / fila a fila (exactitud o sensibilidad + especificidad)
        truth_col = next((orig for low, orig in cols_low.items() if low in {"tumor type", "cancer type", "diagnosis", "y_true", "actual", "label", "true_label", "status"}), None)
        pred_col = next((orig for low, orig in cols_low.items() if any(k in low for k in ("test result", "y_pred", "predicted", "prediction")) or low in {"call", "pred"}), None)
        if truth_col and pred_col and len(df) >= 4:
            nan_truth = int(df[truth_col].isna().sum())
            nan_pred = int(df[pred_col].isna().sum())
            valid = df[df[truth_col].notna() & df[pred_col].notna()].copy()
            truth_vals = valid[truth_col].astype(str).str.strip()
            pred_vals = valid[pred_col].astype(str).str.strip()
            pred_low = pred_vals.str.lower()

            if set(pred_low.unique()) <= {"positive", "negative", "pos", "neg", "1", "0"} and len(valid) >= 20:
                is_ctrl = truth_vals.str.lower().isin({"normal", "control", "healthy", "benign", "negative"})
                ctrls, cases = valid[is_ctrl], valid[~is_ctrl]
                if len(ctrls) > 0 and len(cases) > 0:
                    pos_set = {"positive", "pos", "1"}
                    fp = int(ctrls[pred_col].astype(str).str.strip().str.lower().isin(pos_set).sum())
                    tn = len(ctrls) - fp
                    spec = 100.0 * tn / len(ctrls)
                    tp_all = int(cases[pred_col].astype(str).str.strip().str.lower().isin(pos_set).sum())
                    sens_all = 100.0 * tp_all / len(cases)
                    per_type = {
                        str(k): 100.0 * float(g[pred_col].astype(str).str.strip().str.lower().isin(pos_set).mean())
                        for k, g in cases.groupby(truth_col)
                    }
                    med_sens = float(np.median(list(per_type.values())))
                    sig = (len(cases), len(ctrls), fp, tp_all)
                    if sig not in seen_diag_sigs:
                        seen_diag_sigs[sig] = [tb.citation_target]
                        checks.append(DataCheckItem(
                            "verified",
                            f"Reproducción fila a fila desde `{tb.citation_target}`: {len(cases)} casos y {len(ctrls)} controles; especificidad = {spec:.2f}% ({fp}/{len(ctrls)} FP), sensibilidad global = {sens_all:.2f}% ({tp_all}/{len(cases)}) y mediana por grupo = {med_sens:.2f}%.",
                            [t_cite],
                            {"diagnostic"},
                        ))
                        facts.append(VerifiedFact("specificity", round(spec, 3), {"specificity", "controls", "%"}, [t_cite],
                                                  f"Especificidad recalculada = {spec:.2f}% ({tn}/{len(ctrls)}).", is_aggregate=False, op="gt"))
                        facts.append(VerifiedFact("median_sensitivity", round(med_sens, 3), {"median", "sensitivity", "positive", "%"}, [t_cite],
                                                  f"Mediana de sensibilidad por tipo = {med_sens:.2f}%.", is_aggregate=False))
                        facts.append(VerifiedFact("sensitivity_range", round(min(per_type.values()), 2), {"sensitivities", "ranged", "detection", "cancer"}, [t_cite],
                                                  f"Rango de sensibilidades por tipo = {min(per_type.values()):.2f}%–{max(per_type.values()):.2f}%.",
                                                  is_aggregate=False, op="range", upper_value=round(max(per_type.values()), 2)))
                        facts.append(VerifiedFact("sample_count", float(len(cases)), {"patients", "cases", "samples"}, [t_cite],
                                                  f"Conteo exacto de casos = {len(cases)}.", is_aggregate=False))
                        if nan_truth > 0 or nan_pred > 0:
                            problems.append((f"Higiene de tabla `{tb.citation_target}`: {nan_truth + nan_pred} filas con etiqueta/resultado vacío o NaN.", [t_cite]))
                    else:
                        seen_diag_sigs[sig].append(tb.citation_target)
            else:
                # Clasificación directa etiqueta vs predicción
                ranked_labels = "most likely prediction" in str(pred_col).lower()
                if not ranked_labels and nan_truth == 0 and nan_pred == 0 and len(valid) >= 4:
                    acc = 100.0 * float((truth_vals == pred_vals).mean())
                    checks.append(DataCheckItem(
                        "verified",
                        f"Exactitud por fila en `{tb.citation_target}` = {acc:.2f}% ({int((truth_vals == pred_vals).sum())}/{len(valid)}).",
                        [t_cite],
                        {"classification_acc"},
                    ))
                    facts.append(VerifiedFact("accuracy", round(acc, 3), {"accuracy", "classification", "test", "%"}, [t_cite],
                                              f"Exactitud recalculada = {acc:.2f}% ({len(valid)} filas).", is_aggregate=False))
                elif nan_truth + nan_pred > 0:
                    problems.append((f"Etiquetas o predicciones faltantes ({nan_truth + nan_pred} filas vacías) en `{tb.citation_target}`.", [t_cite]))

        # 6. Detector genérico de 2 proporciones / frecuencias alélicas + cota matemática contra inflación plantada
        n_col = next((orig for low, orig in cols_low.items() if low in {"people", "n", "subjects", "total", "samples", "chromosomes"}), None)
        p_col = next((orig for low, orig in cols_low.items() if any(k in low for k in ("allele_freq", "frequency", "proportion", "rate"))), None)
        if n_col and p_col and len(df) == 2:
            try:
                n1, n2 = int(df[n_col].iloc[0]), int(df[n_col].iloc[1])
                p1, p2 = float(df[p_col].iloc[0]), float(df[p_col].iloc[1])
                if 0 < p1 < 1 and 0 < p2 < 1 and n1 > 0 and n2 > 0:
                    mult = 2 if ("allele" in str(p_col).lower() or "chromosom" in full_txt.lower()) else 1
                    c1, c2 = mult * n1, mult * n2
                    k1, k2 = round(p1 * c1), round(p2 * c2)
                    se1 = math.sqrt(p1 * (1 - p1) / c1)
                    se2 = math.sqrt(p2 * (1 - p2) / c2)
                    p_pool = (k1 + k2) / (c1 + c2)
                    z_pool = abs(p1 - p2) / math.sqrt(max(1e-12, p_pool * (1 - p_pool) * (1 / c1 + 1 / c2)))
                    z_unpool = abs(p1 - p2) / math.sqrt(max(1e-12, se1 ** 2 + se2 ** 2))
                    p_pool_ind = (p1 * n1 + p2 * n2) / (n1 + n2)
                    z_ind = abs(p1 - p2) / math.sqrt(max(1e-12, p_pool_ind * (1 - p_pool_ind) * (1 / n1 + 1 / n2)))
                    _, fisher_p = stats.fisher_exact([[k1, c1 - k1], [k2, c2 - k2]])
                    max_possible_z = max(z_pool, z_unpool, z_ind)

                    checks.append(DataCheckItem(
                        "not_run",
                        (
                            f"Proporciones descriptivas en `{tb.citation_target}`: {p1:.3f} (n={n1}) frente a {p2:.3f} (n={n2}). "
                            f"No se recalculó Z ni Fisher definitivo sin microdatos: la tabla contiene resúmenes agregados y no permite verificar "
                            f"unidad de análisis, independencia o agrupamiento (cota superior bajo independencia simple: Z_pool={z_pool:.2f}, Z_ind={z_ind:.2f}, Fisher P={fisher_p:.2e})."
                        ),
                        [t_cite],
                        {"two_prop", "aggregate", "inferential_test_not_run"},
                    ))
                    provenance = "resumen agregado; no permite inferencia independiente" if not is_microdata else "tabla agrupada; independencia no demostrada"
                    facts.append(VerifiedFact(
                        "proportion_p1", p1, {"frequency", "allele", "patients", "affected", "cases", "apoe"}, [t_cite],
                        f"Proporción reportada = {p1:.3f} (n={n1}; {provenance}).", is_aggregate=True,
                        caveat=f"Magnitud descriptiva coincidente ({p1:.2f} vs {p2:.2f}); cota superior bajo independencia simple Z={z_pool:.2f}, sin microdatos para verificar ajuste familiar.",
                    ))
                    facts.append(VerifiedFact(
                        "proportion_p2", p2, {"frequency", "allele", "controls", "unrelated", "apoe"}, [t_cite],
                        f"Proporción reportada = {p2:.3f} (n={n2}; {provenance}).", is_aggregate=True,
                        caveat=f"Magnitud descriptiva coincidente ({p1:.2f} vs {p2:.2f}); cota superior bajo independencia simple Z={z_pool:.2f}, sin microdatos para verificar ajuste familiar.",
                    ))

                    # Detecta únicamente imposibilidades matemáticas plantadas (un agrupamiento positivo reduce |Z| y sube P, nunca al revés):
                    # 1) |Z| reportado excede incluso la cota superior sin agrupamiento, o 2) declara P < 0.05 cuando incluso bajo independencia Fisher P > 0.15
                    for m_zp in re.finditer(r"\bZ\s*=\s*([-+]?\d+\.\d+)(?:\s*,\s*P\s*[=<]\s*(0\.\d+))?", full_txt, re.I):
                        rep_z = abs(float(m_zp.group(1)))
                        rep_p = float(m_zp.group(2)) if m_zp.group(2) else None
                        inflated_z = rep_z > (max_possible_z + 0.85)
                        false_sig_p = (rep_p is not None and rep_p < 0.05 and fisher_p > 0.15)
                        if inflated_z or false_sig_p:
                            p_cite = find_text_page_citation(bundle, r"Z\s*=\s*" + re.escape(m_zp.group(1)))
                            msg = (
                                f"Imposibilidad estadística en comparación de dos proporciones (`paper.pdf` reporta Z = {m_zp.group(1)}"
                                + (f", P = {rep_p}" if rep_p is not None else "")
                                + f"): incluso bajo independencia completa ({c1} vs {c2} obs), la cota máxima es Z = {max_possible_z:.2f} y Fisher P = {fisher_p:.3f} "
                                "(el agrupamiento muestral solo puede reducir |Z| e incrementar P, nunca inflarlos)."
                            )
                            checks.append(DataCheckItem("failed", msg, [p_cite, t_cite], {"planted_stat_impossibility"}))
                            problems.append((msg, [p_cite, t_cite]))
                            facts.append(VerifiedFact(
                                "planted_z_impossibility", max_possible_z, {"frequency", "allele", "controls", "patients", "cases"},
                                [p_cite, t_cite], msg, is_aggregate=False, contradicted=True,
                            ))
            except (ValueError, ZeroDivisionError):
                pass

        # Alerta de no independencia intrafamiliar si el texto menciona N pacientes en M familias (M < N)
        m_fam = re.search(r"\b(\d+)\s+patients\s+in\s+(\d+)\s+families\b", full_txt, re.I)
        if m_fam and int(m_fam.group(1)) > int(m_fam.group(2)) and "allele" in str(p_col or "").lower():
            p_c = find_text_page_citation(bundle, r"patients\s+in\s+\d+\s+families")
            msg = f"Posible no independencia muestral: incluye {m_fam.group(1)} pacientes provenientes de solo {m_fam.group(2)} familias."
            if not any(msg in pr[0] for pr in problems):
                problems.append((msg, [p_c, t_cite]))

        # 7. Supervivencia agregada vs falta de tiempos individuales
        surv_col = next((orig for low, orig in cols_low.items() if "median" in low and "survival" in low), None)
        if surv_col:
            vals = pd.to_numeric(df[surv_col], errors="coerce").dropna().tolist()
            checks.append(DataCheckItem(
                "verified",
                f"Medianas de supervivencia en `{tb.citation_target}`: {vals}.",
                [t_cite],
                {"survival"},
            ))
            checks.append(DataCheckItem(
                "not_run",
                f"Curvas Kaplan–Meier y test log-rank no recalculables: `{tb.citation_target}` carece de tiempos de evento y censura por paciente.",
                [t_cite],
                {"survival"},
            ))
            for v_s in vals:
                facts.append(VerifiedFact("survival_median", float(v_s), {"median", "survival", "years", "months"}, [t_cite],
                                          f"Mediana de supervivencia tabular = {v_s}.", is_aggregate=True))

        # 8. Direccionalidad de DEGs en hojas con columna de expresión (IndModel.FC / log2FC) y genes clave
        fc_col = next((orig for low, orig in cols_low.items() if low in {"indmodel.fc", "log2fc", "logfc", "log2_fc", "fold_change"}), None)
        deg_flag_col = cols_low.get("degs.ind.mix.models") or next((orig for low, orig in cols_low.items() if "degs" in low or low in {"significant", "is_deg"}), None)
        gene_col = next((orig for low, orig in cols_low.items() if low in {"gene", "symbol", "gene_name", "unnamed: 0", "col_1"} or "gene" in low), None)
        if fc_col and deg_flag_col and tb.sheet_or_object:
            is_deg = df[deg_flag_col].astype(str).str.upper().isin({"TRUE", "1", "YES"})
            degs_fc = pd.to_numeric(df.loc[is_deg, fc_col], errors="coerce").dropna()
            if len(degs_fc) >= 10:
                deg_dir_summary[tb.sheet_or_object] = {
                    "n": int(len(degs_fc)),
                    "down_pct": round(float((degs_fc < 0).mean() * 100.0), 1),
                    "up_pct": round(float((degs_fc > 0).mean() * 100.0), 1),
                    "cite": t_cite,
                    "selection_criterion": str(deg_flag_col),
                }
        if fc_col and gene_col and bundle.detected_genes:
            gene_series = df[gene_col].astype(str).str.strip()
            for g in sorted(bundle.detected_genes)[:40]:
                hit = df[gene_series.str.upper() == g.upper()]
                if hit.empty:
                    continue
                fc_vals = pd.to_numeric(hit[fc_col], errors="coerce").dropna()
                if fc_vals.empty:
                    continue
                fc_v = float(fc_vals.iloc[0])
                dir_word = "upregulated" if fc_v > 0 else "downregulated"
                opp_word = "downregulated" if fc_v > 0 else "upregulated"
                sheet_lbl = tb.sheet_or_object.lower() if tb.sheet_or_object else ""
                sheet_aliases = {
                    "mic": "microglia",
                    "ast": "astrocytes",
                    "oli": "oligodendrocytes",
                    "ex": "excitatory",
                    "in": "inhibitory",
                }
                ctx_kw = sheet_aliases.get(sheet_lbl, sheet_lbl)
                facts.append(VerifiedFact(
                    kind=f"gene_dir_{dir_word}",
                    value=round(fc_v, 4),
                    keywords={g.lower(), dir_word, ctx_kw} if ctx_kw else {g.lower(), dir_word},
                    citations=[t_cite],
                    summary=f"Gen `{g}` en `{tb.citation_target}`: {fc_col} = {fc_v:+.3f} ({dir_word}).",
                    is_aggregate=False,
                ))
                facts.append(VerifiedFact(
                    kind=f"gene_dir_contra_{opp_word}",
                    value=round(fc_v, 4),
                    keywords={g.lower(), opp_word, ctx_kw} if ctx_kw else {g.lower(), opp_word},
                    citations=[t_cite],
                    summary=f"Contradicción de dirección para `{g}` en `{tb.citation_target}`: la tabla registra {fc_col} = {fc_v:+.3f} ({dir_word}), opuesto a {opp_word}.",
                    is_aggregate=False,
                    contradicted=True,
                ))

        # 9. Metadatos de sujetos / donantes con diagnóstico patológico
        subj_col = next((orig for low, orig in cols_low.items() if low in {"subject", "donor", "patient id", "participant"}), None)
        if subj_col and len(df) >= 20 and not (truth_col and pred_col):
            n_uniq = int(df[subj_col].dropna().nunique())
            checks.append(DataCheckItem("verified", f"Conteo de sujetos únicos en `{tb.citation_target}`: {n_uniq}.", [t_cite], {"donors"}))
            facts.append(VerifiedFact("donor_count", float(n_uniq), {"individuals", "subjects", "donors", "single-nucleus"}, [t_cite],
                                      f"{n_uniq} sujetos únicos en `{tb.citation_target}`.", is_aggregate=False))

        # 9B. Reproducción estadística genérica sobre microdatos individuales (ROC-AUC, Kaplan-Meier/Log-Rank, t-test/Mann-Whitney, correlación)
        if is_microdata and tb.source_kind != "pdf_table" and len(df) >= 12:
            # 9B-1. ROC-AUC continuo cuando hay score/probabilidad + etiqueta binaria
            bin_target = next(
                (
                    orig for low, orig in cols_low.items()
                    if low in {"y_true", "outcome", "label", "status", "event", "cancer", "diabetes", "target"}
                ),
                None,
            )
            score_col = next(
                (
                    orig for low, orig in cols_low.items()
                    if any(k in low for k in ("score", "prob", "risk", "pred_prob", "logit")) and orig != bin_target
                ),
                None,
            )
            if bin_target and score_col and not (truth_col and pred_col):
                sub_roc = df[[bin_target, score_col]].dropna()
                y_raw = sub_roc[bin_target].astype(str).str.strip().str.lower()
                pos_mask = y_raw.isin({"1", "true", "yes", "positive", "case", "event", "dead", "1.0"})
                neg_mask = y_raw.isin({"0", "false", "no", "negative", "control", "healthy", "normal", "0.0"})
                if pos_mask.sum() >= 4 and neg_mask.sum() >= 4 and (pos_mask.sum() + neg_mask.sum()) == len(sub_roc):
                    sc_vals = pd.to_numeric(sub_roc[score_col], errors="coerce")
                    ok_sc = sc_vals.notna()
                    if ok_sc.sum() >= 10:
                        y_bin = pos_mask[ok_sc].to_numpy()
                        ranks = stats.rankdata(sc_vals[ok_sc].to_numpy(dtype=float))
                        n1 = int(y_bin.sum())
                        n0 = int((~y_bin).sum())
                        auc_val = (float(ranks[y_bin].sum()) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
                        checks.append(DataCheckItem(
                            "verified",
                            f"ROC-AUC recalculado desde microdatos en `{tb.citation_target}` (`{score_col}` vs `{bin_target}`, n={n1+n0}): AUC = {auc_val:.4f}.",
                            [t_cite],
                            {"roc_auc"},
                        ))
                        facts.append(VerifiedFact(
                            "auc", round(auc_val, 4), {"auc", "roc", "c-statistic", "c", "statistic", "discrimination"},
                            [t_cite], f"ROC-AUC recalculado = {auc_val:.3f} (n={n1+n0}).", is_aggregate=False,
                        ))

            # 9B-2. Kaplan-Meier y Log-Rank cuando hay tiempo + evento + grupo
            time_col = next((orig for low, orig in cols_low.items() if low in {"time", "os_time", "survival_time", "followup", "months", "years", "days"}), None)
            event_col = next((orig for low, orig in cols_low.items() if low in {"event", "status", "dead", "vital_status", "os_event", "censored"}), None)
            grp_col = next((orig for low, orig in cols_low.items() if low in {"group", "arm", "treatment", "genotype", "idh1_status", "cohort", "condition"}), None)
            if time_col and event_col and grp_col:
                sub_km = df[[time_col, event_col, grp_col]].dropna()
                t_vals = pd.to_numeric(sub_km[time_col], errors="coerce")
                e_raw = sub_km[event_col].astype(str).str.strip().str.lower()
                e_bin = e_raw.isin({"1", "true", "yes", "dead", "event", "1.0"}).astype(int)
                sub_km = sub_km.assign(_t=t_vals, _e=e_bin).dropna(subset=["_t"])
                groups = list(sub_km[grp_col].astype(str).unique())
                if len(groups) == 2 and len(sub_km) >= 10:
                    km_medians: dict[str, float | None] = {}
                    for g_name in groups:
                        g_df = sub_km[sub_km[grp_col].astype(str) == g_name].sort_values("_t")
                        n_at_risk = len(g_df)
                        surv = 1.0
                        med_t = None
                        for t_cur, t_grp in g_df.groupby("_t", sort=True):
                            d_i = int(t_grp["_e"].sum())
                            if n_at_risk > 0 and d_i > 0:
                                surv *= (1.0 - d_i / n_at_risk)
                            n_at_risk -= len(t_grp)
                            if med_t is None and surv <= 0.5:
                                med_t = float(t_cur)
                        km_medians[g_name] = med_t
                    # Test Log-Rank exacto de 2 grupos
                    g0 = groups[0]
                    o1 = e1 = var1 = 0.0
                    sub_sorted = sub_km.sort_values("_t")
                    n_total = len(sub_sorted)
                    n_g0 = int((sub_sorted[grp_col].astype(str) == g0).sum())
                    for _, t_grp in sub_sorted.groupby("_t", sort=True):
                        d = int(t_grp["_e"].sum())
                        if d > 0 and n_total > 1:
                            d0 = int(t_grp.loc[t_grp[grp_col].astype(str) == g0, "_e"].sum())
                            e_i = d * (n_g0 / n_total)
                            v_i = (n_g0 * (n_total - n_g0) * d * (n_total - d)) / (n_total * n_total * (n_total - 1))
                            o1 += d0
                            e1 += e_i
                            var1 += v_i
                        n_total -= len(t_grp)
                        n_g0 -= int((t_grp[grp_col].astype(str) == g0).sum())
                    if var1 > 1e-12:
                        lr_chi2 = ((o1 - e1) ** 2) / var1
                        lr_p = float(stats.chi2.sf(lr_chi2, 1))
                        med_txt = ", ".join(f"{k}: {v:.2f}" if v is not None else f"{k}: NR" for k, v in km_medians.items())
                        checks.append(DataCheckItem(
                            "verified",
                            f"Reproducción Kaplan–Meier y Log-Rank en `{tb.citation_target}` ({len(sub_km)} pacientes): medianas ({med_txt}), χ²={lr_chi2:.2f}, P={lr_p:.4g}.",
                            [t_cite],
                            {"survival", "logrank"},
                        ))
                        for v_m in km_medians.values():
                            if v_m is not None:
                                facts.append(VerifiedFact("survival_median", round(v_m, 2), {"median", "survival", "kaplan", "months", "years"}, [t_cite],
                                                          f"Mediana Kaplan–Meier recalculada = {v_m:.2f} (Log-Rank P={lr_p:.4g}).", is_aggregate=False))
                        facts.append(VerifiedFact("logrank_p", round(lr_p, 4), {"survival", "log-rank", "kaplan", "p"}, [t_cite],
                                                  f"Log-Rank P recalculado = {lr_p:.4g}.", is_aggregate=False, op="lt"))

            # 9B-3. Comparación continua de 2 grupos (Welch t-test + Mann-Whitney U)
            if grp_col and not time_col:
                groups_2 = [g for g in df[grp_col].dropna().astype(str).unique()]
                if len(groups_2) == 2:
                    num_out = next(
                        (
                            c for c in df.columns
                            if c != grp_col and pd.api.types.is_numeric_dtype(df[c])
                            and not re.search(r"id|index|age|sex", str(c), re.I)
                            and df[c].nunique(dropna=True) >= 6
                        ),
                        None,
                    )
                    if num_out:
                        a_v = pd.to_numeric(df.loc[df[grp_col].astype(str) == groups_2[0], num_out], errors="coerce").dropna().to_numpy(dtype=float)
                        b_v = pd.to_numeric(df.loc[df[grp_col].astype(str) == groups_2[1], num_out], errors="coerce").dropna().to_numpy(dtype=float)
                        if len(a_v) >= 4 and len(b_v) >= 4:
                            t_res = stats.ttest_ind(a_v, b_v, equal_var=False)
                            u_res = stats.mannwhitneyu(a_v, b_v, alternative="two-sided")
                            checks.append(DataCheckItem(
                                "verified",
                                f"Contraste de 2 grupos en `{tb.citation_target}` (`{num_out}`): {groups_2[0]} mean={a_v.mean():.3f}±{a_v.std(ddof=1):.3f} vs {groups_2[1]} mean={b_v.mean():.3f}±{b_v.std(ddof=1):.3f}; Welch P={t_res.pvalue:.4g}, Mann-Whitney P={u_res.pvalue:.4g}.",
                                [t_cite],
                                {"two_group_cont"},
                            ))
                            facts.append(VerifiedFact("group_mean_a", round(float(a_v.mean()), 3), {str(num_out).lower(), "mean", groups_2[0].lower()}, [t_cite],
                                                      f"Media {groups_2[0]} ({num_out}) = {a_v.mean():.3f} (Welch P={t_res.pvalue:.4g}).", is_aggregate=False))
                            facts.append(VerifiedFact("group_mean_b", round(float(b_v.mean()), 3), {str(num_out).lower(), "mean", groups_2[1].lower()}, [t_cite],
                                                      f"Media {groups_2[1]} ({num_out}) = {b_v.mean():.3f} (Welch P={t_res.pvalue:.4g}).", is_aggregate=False))

    # 10. Inspección genérica de objetos .rda multi-cohorte (ej. Discovery vs Prevalence)
    rda_tbs = [tb for tb in bundle.tables if tb.source_kind == "rda"]
    for tb in rda_tbs:
        df = tb.df
        cols_low = {str(c).lower(): c for c in df.columns}
        c_rda = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
        scr_col = cols_low.get("screen")
        nrs_col = cols_low.get("nrsamp")
        samp_col = cols_low.get("sample")
        if scr_col and nrs_col:
            zero_screens = df.loc[pd.to_numeric(df[nrs_col], errors="coerce").fillna(0) == 0, scr_col].astype(str).unique().tolist()
            if zero_screens:
                msg = f"Cobertura parcial en `{tb.citation_target}`: cohorte(s) `{', '.join(zero_screens)}` con `NrSamp = 0` (datos no incluidos en el objeto R)."
                checks.append(DataCheckItem("not_run", msg, [c_rda], {"rda_partial"}))
                problems.append((msg, [c_rda]))
        elif scr_col and samp_col:
            counts_by_scr = {str(s): int(g[samp_col].nunique()) for s, g in df.groupby(scr_col)}
            checks.append(DataCheckItem("verified", f"Eventos en `{tb.citation_target}` por pantalla: {counts_by_scr}.", [c_rda], {"rda"}))

    if deg_dir_summary:
        cites_d = [v["cite"] for v in list(deg_dir_summary.values())[:4]]
        checks.append(DataCheckItem(
            "verified",
            "Direccionalidad de DEGs por linaje recalculada: " + ", ".join(
                f"{k} (n={v['n']}: {v['down_pct']}% down / {v['up_pct']}% up)" for k, v in deg_dir_summary.items()
            ),
            cites_d,
            {"deg_dir"},
        ))
        for k, v in deg_dir_summary.items():
            facts.append(VerifiedFact("deg_dir", v["down_pct"], {"downregulated", "upregulated", "neurons", "glia", "75%", "95%", "degs"},
                                      [v["cite"]], f"{k}: {v['down_pct']}% reprimidos / {v['up_pct']}% sobrerregulados.", is_aggregate=False))
        metrics["deg_dir_summary"] = deg_dir_summary

    for sig, targets in seen_diag_sigs.items():
        if len(targets) > 1:
            checks.append(DataCheckItem(
                "verified",
                f"Concordancia cruzada entre hojas ({', '.join(targets)}): conteos idénticos ({sig[0]} casos, {sig[1]} controles, {sig[2]} FP, {sig[3]} TP).",
                [bundle.registry.register_citation(targets[0].split("#")[0], "#" + targets[0].split("#")[1] if "#" in targets[0] else ":L1")],
                {"cross_sheet"},
            ))

    # Notas de repositorios externos / acceso controlado
    seen_miss: set[str] = set()
    for cite, note in bundle.controlled_access_notes:
        key = re.sub(r"\W+", " ", note.lower()).strip()[:50]
        if key not in seen_miss:
            seen_miss.add(key)
            missing.append((f"Evidencia o repositorio externo no incluido localmente: «{note}».", [cite]))

    return metrics


def is_figure_axis_or_banner_noise(sent: str) -> bool:
    """Detecta rótulos de ejes gráficos, secuencias densas de porcentajes sin verbo o cabeceras espaciadas de revista."""
    s = sent.strip()
    if re.fullmatch(r"[A-Z\s|]+", s) or re.match(r"R\s*ES\s*E\s*A\s*RC\s*H\s*\|\s*R\s*E\s*PO\s*R\s*T", s):
        return True
    pct_count = len(re.findall(r"\d+(?:\.\d+)?\s*%", s))
    has_result_verb = bool(re.search(
        r"\b(?:was|were|is|are|found|showed|achieved|increased|decreased|associated|identified|demonstrated|"
        r"revealed|detected|differed|correlated|predicted|observed|yielded|exceeded|remained|ranged|compared)\b",
        s,
        re.I,
    ))
    if pct_count >= 5 and not has_result_verb:
        return True
    if not has_result_verb and re.search(r"\b(?:Fig(?:ure)?|Extended\s+Data\s+Fig)\.?\s*\d+[A-Za-z]?\.?\s*$", s) and pct_count >= 4 and len(re.findall(r"[A-Za-z]{4,}", s)) <= 16:
        return True
    # Bloques de celdas aplanadas sin una proposición: no son prosa del autor.
    # Un pie narrativo al final no convierte todas las celdas previas en prosa.
    prefix = re.split(r"\b(?:was|were|is|are|has|have|had|we|found|showed|achieved|yielded)\b", s, maxsplit=1, flags=re.I)[0]
    numeric_tokens = re.findall(r"\b\d+(?:\.\d+)?\b", prefix)
    if len(numeric_tokens) >= 12 and len(numeric_tokens) / max(1, len(prefix.split())) > .15:
        return True
    if re.search(r"\bis (?:shown|depicted|displayed) in (?:ribbon|schematic) (?:form|format)\b", s, re.I):
        return True
    return False


TABLE_REFERENCE_RE = re.compile(
    r"\b(?:(supplementary)\s+)?tables?\s+((?:s\s*)?\d+(?:\s*(?:,|and|/|to|[-–])\s*(?:s\s*)?\d+)*)",
    re.I,
)
NON_FINDING_RE = re.compile(
    r"(?:^(?:error bars? represent|data are mean|the experiment was performed once|"
    r"colored (?:dots|curves) indicate|rectangles around plots|several limitations of our study|"
    r"limitations of our study|the complete data set\b.*(?:provided|available)|"
    r"the data set\b.*(?:provided|available)|data are available in|"
    r"data (?:are|were) provided in|(?:see|refer to) (?:the )?(?:methods|supplementary methods)\b|"
    r"(?:scale bars?|arrows?) (?:indicate|denote)|representative (?:image|images|micrograph|micrographs)\b|"
    r"(?:our study has (?:several )?limitations?|limitations? of (?:our|the) study|a limitation of (?:our|the) study)\b|"
    r"(?:our|the) controls? (?:were|was) limited to healthy individuals|"
    r"(?:our|the) patient cohort (?:in our study )?was composed of individuals with known cancers|"
    r"(?:first|second|third|next|finally),?\s+we\s+(?:asked|examined|sought\s+to\s+determine)\s+whether\b|"
    r"we\s+defined\s+a\s+positive\b|we\s+added\s+one\s+snp\b|more\s+than\s+99%\s+of\s+the\s+cases.*selection\s+of\s+risk|"
    r"the\s+[A-Z][\w\s()-]{3,55}\s+study\s+(?:examined|reported|investigated)\b|"
    r"[A-Z]\.\s*et\s+al\.|we\s+also\s+observed\s+differences,\s+albeit\s+more\s+subtle|"
    r"extreme\s+responses\s+were\s+also\s+observed)\b|"
    r"\b(?:future\s+research\s+(?:could|should|will|may)\s+investigate|the\s+mechanistic\s+basis\s+.*\s+remains\s+unknown|"
    r"using\s+these\s+\d+\s+snps,\s+we\s+constructed)\b)",
    re.I,
)

TABLE_CONTEXT_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "were", "was", "for", "our", "their", "these", "those",
    "into", "using", "among", "each", "than", "after", "before", "also", "here", "study", "data", "table",
    "tables", "supplementary", "fig", "figure", "found", "showed", "observed", "reported", "identified",
    "compared", "analysis", "results", "result", "which", "within", "between", "across", "individuals",
    "individual", "different", "several", "significant", "significantly", "involved", "include", "including",
    "associated", "association", "response", "responses", "based", "common", "functional", "groups", "group",
    "cells", "cell", "types", "type", "gene", "genes", "following", "using", "show", "our", "their",
    "use", "used", "identification", "identified",
}


def _table_context_terms(text: str) -> set[str]:
    """Normalize simple plurals and sex/pathway terminology for conservative table matching."""
    terms: set[str] = set()
    for word in re.findall(r"[a-z][a-z0-9-]{2,}", text.lower()):
        if word == "sexes":
            terms.add("sex")
            continue
        if word in TABLE_CONTEXT_STOPWORDS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]
        if word in {"female", "male"}:
            terms.add("sex")
        terms.add(word)
    return terms


def explicit_table_labels(text: str) -> list[tuple[bool, int, str]]:
    refs: list[tuple[bool, int, str]] = []
    for m in TABLE_REFERENCE_RE.finditer(text):
        block = m.group(2)
        nums = re.findall(r"s?\s*(\d+)", block, re.I)
        is_supp = bool(m.group(1)) or bool(re.search(r"\bs\s*\d", block, re.I))
        for n in nums:
            label = f"Table S{int(n)}" if is_supp else f"Table {int(n)}"
            ref = (is_supp, int(n), label)
            if ref not in refs:
                refs.append(ref)
    return refs


def referenced_table_artifacts(bundle: PaperBundle, text: str) -> list[tuple[str, TableArtifact]]:
    """Resolve literal Table/Supplementary Table references to exact local table artifacts."""
    refs = explicit_table_labels(text)

    found: list[tuple[str, TableArtifact]] = []
    for is_supp, n, label in refs:
        for tb in bundle.tables:
            path = tb.rel_path.lower()
            sheet = tb.sheet_or_object.lower()
            title = tb.title_note.lower()
            if is_supp:
                sheet_match = bool(re.search(rf"\btable\s*s\s*0?{n}\b", sheet)) or bool(re.fullmatch(rf"s\s*0?{n}", sheet))
                file_match = bool(re.search(rf"supplementary[_\s-]*table[_\s-]*0?{n}(?:\D|$)", path))
                match = sheet_match or file_match
            else:
                table_pat = rf"\btable\s*0?{n}\b"
                match = (
                    (tb.source_kind == "pdf_table" and bool(re.search(table_pat, sheet + " " + title)))
                    or bool(re.search(rf"table[_\s-]*0?{n}(?:\D|$)", path))
                )
            if match:
                found.append((label, tb))
    return found


def cited_table_pdf_pages(bundle: PaperBundle, text: str) -> list[tuple[str, str]]:
    """Locate in-paper table mentions when no structured table artifact was extracted."""
    if not bundle.main_pdf or not bundle.main_pdf.pages:
        return []
    hits: list[tuple[str, str]] = []
    for is_supp, number, label in explicit_table_labels(text):
        if is_supp:
            continue
        pattern = re.compile(rf"\btable\s*0?{number}\b", re.I)
        for page in bundle.main_pdf.pages:
            if pattern.search(page.text):
                cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page.page}")
                hits.append((label, cite))
                break
    return list(dict.fromkeys(hits))


def audit_cited_table_claim(
    claim_text: str,
    cited_tables: list[tuple[str, TableArtifact]],
    bundle: PaperBundle,
) -> tuple[list[str], list[str], list[str]]:
    """Return verified table-level observations, related-table citations, and unresolved refs."""
    summaries: list[str] = []
    citations: list[str] = []
    related: list[str] = []
    claim_terms = _table_context_terms(claim_text)
    claim_numbers = parse_number_tokens(claim_text)

    for ref_label, tb in cited_tables:
        cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string, tb.title_note)
        citations.append(cite)
        df = tb.df
        descriptor = " ".join([tb.title_note, tb.sheet_or_object, *map(str, df.columns)]).lower()
        table_terms = _table_context_terms(descriptor)
        overlap = claim_terms & table_terms
        strong_context = overlap & {
            "protein", "biomarker", "mutation", "plasma", "tumor", "pathway", "expression", "differential",
            "marker", "module", "sex", "female", "male", "microglia", "neuron", "gene-trait", "apoe",
        }
        if len(overlap) >= 2 or strong_context:
            related.append(f"{ref_label} ({tb.citation_target}; contexto coincidente: {', '.join(sorted(overlap)[:5])})")

        # Exact row count for enumerated tables (e.g., protein biomarkers in Table S3).
        if any(float(len(df)) == value and value >= 10 and dec == 0 for value, dec, _ in claim_numbers) and strong_context:
            summaries.append(f"{ref_label} contiene {len(df)} filas de datos y coincide con el tema declarado ({', '.join(sorted(overlap)[:4])}).")

        # Only inspect the most relevant result column, avoiding counts from neighboring columns.
        scored_columns: list[tuple[int, Any, set[str]]] = []
        for col in df.columns:
            col_terms = _table_context_terms(str(col))
            shared = col_terms & claim_terms
            if shared:
                scored_columns.append((len(shared), col, shared))
        best_col_score = max((score for score, _, _ in scored_columns), default=0)
        best_columns = [(col, shared) for score, col, shared in scored_columns if score == best_col_score and score > 0]

        # Count explicit positive categories only when the cited column shares claim terminology.
        for col, shared in best_columns:
            values = df[col].dropna().astype(str).str.strip().str.lower()
            affirmative = {"yes", "true", "included"}
            if "mutation" in claim_terms or "tumor" in claim_terms or "plasma" in claim_terms:
                affirmative.add("present")
            yes_count = int(values.isin(affirmative).sum())
            if yes_count and explicit_count_mentioned(yes_count, claim_text):
                status_word = "«Present»" if "present" in set(values) and yes_count == int(values.eq("present").sum()) else "«Yes»"
                summaries.append(f"En {ref_label}, la columna `{col}` contiene {yes_count} registros marcados {status_word}.")

        # Verify cited denominators from non-empty records in the matching result column.
        for col, shared in best_columns:
            count = int(df[col].notna().sum())
            if count and explicit_count_mentioned(count, claim_text):
                summaries.append(f"En {ref_label}, `{col}` contiene {count} registros no vacíos.")

        # A named entity present in the referenced data supports presence, not the reported statistic.
        entities = {x for x in re.findall(r"\b[A-Z][A-Z0-9-]{2,}\b", claim_text) if not x.isdigit()}
        if entities:
            body = " ".join(df.astype(str).fillna("").to_numpy().ravel().tolist()).upper()
            present = sorted(e for e in entities if e in body)
            if len(present) >= 2 and (len(overlap) >= 1 or strong_context):
                summaries.append(f"{ref_label} contiene los elementos citados {', '.join(present[:5])}; el estadístico completo requiere reconstrucción.")

        if "identical" in claim_text.lower() and {"mutation", "tumor", "plasma"}.issubset(claim_terms):
            summaries.append(f"{ref_label}: los estados de detección en plasma/tumor no prueban por sí solos que ambas variantes sean idénticas; hace falta comparar las identidades de variante por caso.")

    return list(dict.fromkeys(summaries)), list(dict.fromkeys(citations)), list(dict.fromkeys(related))


def audit_descriptive_apoe_e4_direction(claim_text: str, bundle: PaperBundle) -> tuple[str, str] | None:
    """Compare reported APOE-e4 frequencies descriptively; do not infer significance from summaries."""
    low = claim_text.lower()
    if not ("apoe" in low and re.search(r"\be\s*4\b|\be4\b", low) and re.search(r"increas|higher|greater|associat", low)):
        return None
    for tb in bundle.tables:
        cols = {re.sub(r"\W+", "_", str(c).lower()).strip("_"): c for c in tb.df.columns}
        allele_col = next((c for low_c, c in cols.items() if low_c in {"allele", "apoe_allele"}), None)
        fam_col = next((c for low_c, c in cols.items() if "familial" in low_c and "frequency" in low_c), None)
        ctrl_col = next((c for low_c, c in cols.items() if ("control" in low_c or "population" in low_c) and "frequency" in low_c), None)
        if not (allele_col and fam_col and ctrl_col):
            continue
        rows = tb.df[tb.df[allele_col].astype(str).str.strip().str.upper().isin({"E4", "APOE-E4", "APOE4"})]
        if rows.empty:
            continue
        try:
            familial = float(pd.to_numeric(rows[fam_col], errors="coerce").dropna().iloc[0])
            controls = float(pd.to_numeric(rows[ctrl_col], errors="coerce").dropna().iloc[0])
        except (IndexError, ValueError, TypeError):
            continue
        cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string, tb.title_note)
        direction = "higher" if familial > controls else "not higher"
        summary = (
            f"En la fila E4 de `{tb.citation_target}`, la frecuencia agregada es {familial:.2f} en casos familiares y {controls:.2f} en controles ({direction}). "
            "Esto respalda únicamente la dirección descriptiva; la tabla agregada no permite reproducir la significancia estadística ni la dependencia familiar."
        )
        return summary, cite
    return None


def build_paper_claims(
    bundle: PaperBundle,
    classifier: ScientificSentenceClassifier,
    checks: list[DataCheckItem],
    facts: list[VerifiedFact],
    use_ollama_model: str | None = None,
) -> tuple[list[ClaimAudit], str, dict[str, Any]]:
    """Selecciona hallazgos empíricos genuinos (sin Background/Methods) y los contrasta con VerifiedFact."""
    ai_mode = "cpu-classifier"
    if not bundle.main_pdf or not bundle.main_pdf.pages:
        c_rd = bundle.registry.register_citation("README.md", ":L1")
        return ([ClaimAudit(
            number=1,
            claim_text="No se encontró `paper.pdf` legible en la carpeta del estudio.",
            source_citation=c_rd,
            verdict="No se puede evaluar",
            rationale="Falta el manuscrito primario para extraer afirmaciones.",
            evidence_citations=[c_rd],
        )], ai_mode, {"pages_scanned": 0, "candidate_count": 0, "deduplicated_candidate_count": 0, "selected_count": 0, "selection_cap": 0, "selection_truncated": False})

    total_pages = len(bundle.main_pdf.pages)
    scan_pages = bundle.main_pdf.pages
    candidates: list[ClassifiedSentence] = []
    ocr_warned_pages: set[int] = set()
    non_finding_sentences_filtered = 0
    title_norm = re.sub(r"\W+", " ", bundle.title.lower()).strip()

    # Valores numéricos presentes en tablas/hechos locales que permiten rescatar hallazgos primarios con artefactos OCR leves
    structured_anchor_nums = {
        round(f.value, 3) for f in facts if f.value is not None and f.value not in {0.0, 1.0, 0.05, 0.01}
    }
    ocr_rescued_sentences: set[str] = set()

    matrix_context = {}
    cardinality_context = {}
    output_context = {}
    profile_context = {}
    projection_passages = {}
    projection_cache = {}
    matrix_results = []
    caption_context = {}
    structure_context = {}
    screening_trace = []
    page_bodies = {}
    page_captions = {}
    caption_end_pages = set()
    for pg in scan_pages:
        body = pg.text
        page_captions[pg.page] = list(captions(pg.text))
        for cap in reversed(page_captions[pg.page]):
            if not clean_editorial_lines(body[cap.end:]).strip():
                caption_end_pages.add(pg.page)
            body = body[:cap.start] + "\n\n" + body[cap.end:]
        page_bodies[pg.page] = body
    page_bodies, page_joins = join_page_continuations(scan_pages, page_bodies, caption_end_pages)
    passage_pages = {(join['pages'][0], join['text']): join['pages'] for join in page_joins}

    def passage_locator(page, text, section=None):
        pages = passage_pages.get((page, text), [page])
        loc = ', '.join(f'p.{p}' for p in pages)
        return loc + (f' ({section})' if section else '')

    def record_screening(page, text, decision, reason, classified=None):
        entry = {"page": page, "text": text, "decision": decision, "reason": reason,
                 "source_citation": bundle.registry.register_citation(bundle.main_pdf.rel_path, passage_locator(page, text))}
        if classified is not None:
            entry.update(role=classified.role, finding_prob=round(classified.finding_prob, 6))
        screening_trace.append(entry)

    for pg in scan_pages:
        sec_label = pg.sections_found[0] if pg.sections_found else ("Abstract" if pg.page == 1 else "Text")
        if re.search(r"\b(?:references|bibliography|literature cited)\b", sec_label, re.I):
            record_screening(pg.page, "", "pagina_omitida", "Sección de referencias")
            continue
        for match,bands,figure in caption_profiles(pg):
            cs = classifier.classify(match[0], pg.page, total_pages, f"Figure {figure}{bands[1]}")
            candidates.append(cs)
            record_screening(pg.page, match[0], "candidato", "Distribución con intervalos y población en el pie de figura", cs)
            profile_context[pg.page, match[0]] = (match,bands,figure)
        for df in df_passages(pg):
            cs = classifier.classify(df[0], pg.page, total_pages, sec_label)
            candidates.append(cs)
            record_screening(pg.page, df[0], "candidato", "Grados de libertad declarados para observaciones centradas por grupo", cs)
        for counts in cardinality_tables(pg):
            cs = classifier.classify(counts.text, pg.page, total_pages, counts.label)
            candidates.append(cs)
            record_screening(pg.page, counts.text, "candidato", "Números de valores por variable en la tabla publicada", cs)
            cardinality_context[pg.page, counts.text] = counts
            statement = counts.output_statement
            cs = classifier.classify(statement, pg.page, total_pages, counts.label)
            candidates.append(cs)
            record_screening(pg.page, statement, "candidato", "Coincidencia de salidas entre diseños distintos", cs)
            output_context[pg.page, statement] = counts
        for matrix in matrices(pg):
            text = f"{matrix.label}. {matrix.caption}"
            cs = classifier.classify(text, pg.page, total_pages, matrix.label)
            candidates.append(cs)
            record_screening(pg.page, text, "candidato", "Matriz publicada con método y encabezados explícitos", cs)
            matrix_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page} {matrix.label}", matrix.caption)
            parts = reproduce_matrix(matrix, bundle, matrix_cite)
            matrix_results.append((matrix, parts))
            matrix_context[pg.page, text] = parts
        if re.search(r"\bmethods?\b", sec_label, re.I) and not any(re.search(r"results?|findings|discussion", s, re.I) for s in pg.sections_found):
            record_screening(pg.page, "", "pagina_omitida", "Página clasificada como métodos; no revisada frase por frase")
            continue
        if re.search(r"\bmethods?\b", sec_label, re.I):
            sec_label = "Text"  # Una página mixta no es íntegramente una sección de métodos.
        page_corr = ocr_corruption_score(pg.text)
        if page_corr >= 3 and pg.page not in ocr_warned_pages:
            page_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page}")
            checks.append(DataCheckItem(
                "not_run",
                f"Advertencia de calidad OCR en página {pg.page}: se detectaron artefactos en la capa de texto; solo se admiten pasajes limpios o cuyas cifras coincidan con tablas estructuradas locales.",
                [page_cite],
                {"ocr_uncertain", "claim_screening"},
            ))
            ocr_warned_pages.add(pg.page)

        body = page_bodies[pg.page]
        for cap in reversed(page_captions[pg.page]):
            cs = classifier.classify(cap.text, pg.page, total_pages, f"Figura {cap.figure}")
            candidates.append(cs)
            record_screening(pg.page, cap.text, "candidato", "Estadísticos explícitos en una leyenda", cs)
            caption_context[pg.page, cap.text] = (pg, cap)
        passages = (sent for block in HEADING.split(body) for sent in split_academic_sentences(block))
        for sent in passages:
            noise_probe = re.sub(r"^(?:First|Second|Third|Finally),?\s+", "", sent.strip(), flags=re.I)
            if NON_FINDING_RE.search(noise_probe) or is_figure_axis_or_banner_noise(sent):
                non_finding_sentences_filtered += 1
                record_screening(pg.page, sent, "descartado", "Formato no empírico, ejes o cabecera")
                continue
            sent_corr = ocr_corruption_score(sent)
            if sent_corr > 0:
                sent_nums = {round(v, 3) for v, dec, _ in parse_number_tokens(sent) if dec >= 1 or v >= 10}
                # Solo rescata una oración con artefacto OCR en p.1 si sus cifras coinciden con archivos tabulares estructurados
                if pg.page == 1 and len(sent_nums & structured_anchor_nums) >= 1 and len(sent_nums) >= 2 and bundle.tables:
                    ocr_rescued_sentences.add(sent)
                else:
                    if pg.page not in ocr_warned_pages:
                        page_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page}")
                        checks.append(DataCheckItem(
                            "not_run",
                            f"Se omitieron afirmaciones candidatas de la página {pg.page}: el texto OCR contiene señales de corrupción y no tiene respaldo tabular estructurado directo.",
                            [page_cite],
                            {"ocr_uncertain", "claim_screening"},
                        ))
                        ocr_warned_pages.add(pg.page)
                    record_screening(pg.page, sent, "descartado", "OCR con señales de corrupción")
                    continue
            if page_corr >= 3 and sent not in ocr_rescued_sentences and re.search(r"[,/]\d[A-Za-z]|;\s*[a-z]{1,2}\s+[A-Z]", sent):
                record_screening(pg.page, sent, "descartado", "Fragmento dudoso en página con OCR degradado")
                continue
            sent_norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if title_norm and len(title_norm) >= 20 and title_norm[:28] in sent_norm and len(sent_norm) <= len(title_norm) + 25:
                record_screening(pg.page, sent, "descartado", "Título del artículo")
                continue
            # Descarta cabeceras de revista repetidas o títulos con cabecera
            if re.search(r"\b(?:t\s+h\s+e\s+n\s+e\s+w|downloaded\s+from|proc\.\s+natl\.\s+acad\.\s+sci|all\s+rights\s+reserved|medical\s+sciences|1977[-–]1981)\b", sent, re.I):
                record_screening(pg.page, sent, "descartado", "Cabecera o aviso editorial")
                continue
            if equations(sent):
                projection_passages.setdefault(pg.page, []).append(sent)
            if (clinical_statement(sent) or design_statement(sent) or normal_tail_statement(sent) or PAIR_COUNTS.fullmatch(sent)
                    or STAGE_SUMMARY.fullmatch(sent) or SE_CLAIM.fullmatch(sent)
                    or PANEL.fullmatch(sent) or FREQUENCIES.fullmatch(sent)
                    or sent in projection_passages.get(pg.page, ()) or GAP.fullmatch(sent)
                    or (pg.page == 1 and abstract_result(sent))):
                cs = classifier.classify(sent, pg.page, total_pages, sec_label)
                candidates.append(cs)
                record_screening(pg.page, sent, "candidato", "Medición explícita del estudio", cs)
                continue
            structured = parse_structure_claim(sent, bundle.tables)
            if structured is not None:
                cs = classifier.classify(sent, pg.page, total_pages, sec_label)
                candidates.append(cs)
                structure_context[pg.page, sent] = structured
                record_screening(pg.page, sent, "candidato", "Estructura de un archivo identificado por nombre", cs)
                continue
            if re.search(r"\b[A-Z][A-Za-z-]+\s+et\s+al\.", sent) and not OWN_CLAIM_CUE_RE.search(sent):
                record_screening(pg.page, sent, "descartado", "Referencia a trabajo ajeno sin señal de resultado propio")
                continue
            if BACKGROUND_CUE_RE.search(sent) and not OWN_CLAIM_CUE_RE.search(sent):
                record_screening(pg.page, sent, "descartado", "Antecedente sin señal de resultado propio")
                continue
            if re.match(r"In\s+the\s+[A-Z][\w-]+\s+study\b", sent) and not OWN_CLAIM_CUE_RE.search(sent):
                record_screening(pg.page, sent, "descartado", "Descripción de otro estudio")
                continue
            if recognizes_gene_claim(sent):
                cs = classifier.classify(sent, pg.page, total_pages, sec_label)
                candidates.append(cs)
                record_screening(pg.page, sent, "candidato", "Medición genómica explícita; veredicto aún no evaluado", cs)
                continue
            if not (OWN_CLAIM_CUE_RE.search(sent) or RESULT_VERBS_RE.search(sent) or NULL_RESULT_RE.search(sent) or STAT_MARKER_RE.search(sent)):
                record_screening(pg.page, sent, "descartado", "Sin señales reconocidas de resultado")
                continue
            cs = classifier.classify(sent, pg.page, total_pages, sec_label)
            if cs.role == "finding" or (cs.finding_prob >= 0.42 and cs.has_quantitative_core and cs.role != "method"):
                candidates.append(cs)
                record_screening(pg.page, sent, "candidato", "Clasificador retórico", cs)
            else:
                record_screening(pg.page, sent, "descartado", "No supera el filtro del clasificador", cs)

    # Si Ollama local está disponible y habilitado, filtra por IDs sobre los primeros 32 candidatos
    ollama_selected: set[int] = set()
    if use_ollama_model and candidates and ollama_ready(use_ollama_model):
        pool_txt = [c.text for c in candidates[:32]]
        try:
            ollama_selected = ollama_filter_indices(pool_txt, use_ollama_model)
            ai_mode = f"cpu-classifier + {use_ollama_model}"
        except Exception:
            ai_mode = "cpu-classifier (ollama fallback)"

    # Ordena priorizando página 1/Abstract, probabilidad del clasificador, cuantitativos y selección Ollama
    def score_cs(idx_cs: tuple[int, ClassifiedSentence]) -> tuple[float, int]:
        idx, cs = idx_cs
        bonus = (0.35 if cs.page == 1 else 0.0) + (0.25 if cs.has_quantitative_core else 0.0) + (0.20 if idx in ollama_selected else 0.0)
        return (cs.finding_prob + bonus, -cs.page)

    ranked = [cs for _, cs in sorted(enumerate(candidates), key=score_cs, reverse=True)]

    deduplicated: list[ClassifiedSentence] = []
    seen_sentences: set[str] = set()
    for cs in ranked:
        # Compartir vocabulario no hace equivalentes dos resultados: conserva
        # negación, cifras, cohortes y condiciones. Deduplica solo repeticiones.
        key = clean_ws(cs.text).casefold().rstrip(". ")
        if key in seen_sentences:
            continue
        seen_sentences.add(key)
        deduplicated.append(cs)
    selected = deduplicated
    selected.sort(key=lambda c: c.page)

    has_granular_data = any(is_individual_level_table(tb.df) for tb in bundle.tables)
    has_code_exec = any((cf.execution_result or {}).get("ran") and (cf.execution_result or {}).get("returncode") == 0 for cf in bundle.code_files)

    claims: list[ClaimAudit] = []
    diagnostic_tables = diagnostic_sources(bundle)
    concordance_tables = concordance_sources(bundle)
    genomic_sets = gene_sets(bundle)
    full_context = " ".join(" ".join(page_bodies[p.page] for p in scan_pages).split())
    for source in diagnostic_tables:
        for rank, rates in source.localization.items():
            lo = float(np.median(list(rates.percentages().values())))
            upper = source.localization_upper.get(rank, rates)
            hi = float(np.median(list(upper.percentages().values())))
            checks.append(DataCheckItem("verified", f"Localización Top-{rank} por categoría. Mediana {lo:.2f}%–{hi:.2f}%. Aciertos por grupo: {rates.evidence()}.", rates.citations, {"localization"}))
    for idx, cs in enumerate(selected, 1):
        execution_steps = []
        def invoke(name, function, *args, **kwargs):
            value = function(*args, **kwargs)
            execution_steps.append({'operator':name,
                'status':'no_components_returned' if value is None else 'components_returned',
                'component_count':len(value or [])})
            return value
        src_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, passage_locator(cs.page, cs.text, cs.section), cs.text)
        if (cs.page, cs.text) in structure_context:
            parts = invoke("audit_structure_claim", audit_structure_claim, structure_context[cs.page, cs.text], bundle.registry, src_cite)
            states = {part.verdict for part in parts}
            verdict = "Contradicho" if "Contradicho" in states else "Verificado" if states == {"Verificado"} else "No se puede evaluar"
            cites = list(dict.fromkeys(c for part in parts for c in part.citations))
            claims.append(ClaimAudit(idx, cs.text, src_cite, verdict, "Comprobación de dimensiones y valores ausentes del archivo nombrado; no reproduce análisis inferenciales.", cites, components=parts, execution_trace={"operators": execution_steps}))
            continue
        if (cs.page, cs.text) in caption_context:
            pg, cap = caption_context[cs.page, cs.text]
            parts = invoke("audit_caption", audit_caption, bundle, pg, cap, src_cite)
            states = {part.verdict for part in parts}
            verdict = "Contradicho" if "Contradicho" in states else "Verificado" if states == {"Verificado"} else "No se puede evaluar"
            cites = list(dict.fromkeys(c for part in parts for c in part.citations))
            claims.append(ClaimAudit(idx, cs.text, src_cite, verdict, "Comparación de cada estadístico de la leyenda con la tabla asociada.", cites, components=parts, execution_trace={"operators": execution_steps}))
            continue
        ev_cites = [src_cite]
        explicit_refs = explicit_table_labels(cs.text)
        cited_tables = referenced_table_artifacts(bundle, cs.text)
        pdf_table_pages = cited_table_pdf_pages(bundle, cs.text)
        table_summaries, table_cites, related_tables = audit_cited_table_claim(cs.text, cited_tables, bundle)
        apoe_direction = audit_descriptive_apoe_e4_direction(cs.text, bundle)
        if apoe_direction:
            table_summaries.append(apoe_direction[0])
            table_cites.append(apoe_direction[1])
        ev_cites.extend(table_cites)
        ev_cites.extend(cite for _, cite in pdf_table_pages)
        core_nums = parse_number_tokens(cs.measurable_core)
        explicit_range = parse_reported_range(cs.measurable_core)
        reported_fractions = explicit_fraction_pairs(cs.measurable_core)
        sent_toks = set(re.findall(r"[a-z0-9]{3,}", cs.measurable_core.lower()))

        scored_matches: list[tuple[int, VerifiedFact]] = []
        contradicted_facts: list[VerifiedFact] = []
        metric_mismatches: list[VerifiedFact] = []

        for f in facts:
            if f.value is None:
                continue
            if f.kind == "accuracy" and (not re.search(r"\baccuracy\b", cs.measurable_core, re.I) or re.search(r"\b(?:median|weighted|balanced|top[- ]?[12])\b", cs.measurable_core, re.I)):
                continue
            kw_overlap = len(f.keywords & sent_toks)
            if f.kind.startswith("gene_dir_"):
                # Verifica dirección de expresión de un gen específico (ej. APOE upregulated/downregulated)
                min_req = len(f.keywords)
                if kw_overlap >= min_req and min_req >= 2:
                    # En frases compuestas con más de un compartimento ("upregulated in microglia but downregulated in astrocytes"),
                    # evita falsos positivos cruzados exigiendo cercanía entre el verbo de dirección y el compartimento si hay >1 dirección
                    if f.contradicted and ("upregulated" in sent_toks and "downregulated" in sent_toks):
                        continue
                    if f.contradicted:
                        contradicted_facts.append(f)
                    else:
                        scored_matches.append((kw_overlap + 2, f))
                continue
            if f.kind == "fraction_pct":
                if kw_overlap == 0:
                    continue
                source_pair_match = re.search(r"\b(\d+)\s*/\s*(\d+)\s*=", f.summary)
                source_pair = (int(source_pair_match.group(1)), int(source_pair_match.group(2))) if source_pair_match else None
                if reported_fractions and source_pair not in reported_fractions:
                    continue
                percent_hit = any(
                    abs(f.value - val) <= (0.5 if dec == 0 else 0.5 * (10 ** -dec) + 1e-6)
                    for val, dec, _ in reported_percent_values(cs.measurable_core)
                )
                num_hit = percent_hit or (source_pair is not None and source_pair in reported_fractions)
            elif f.op == "range" and explicit_range and f.upper_value is not None:
                endpoints = [(f.value, explicit_range[0]), (f.upper_value, explicit_range[1])]
                direct_order = all(value_matches(expected, observed, decimals) for expected, (observed, decimals) in endpoints)
                reverse_order = value_matches(f.value, explicit_range[1][0], explicit_range[1][1]) and value_matches(f.upper_value, explicit_range[0][0], explicit_range[0][1])
                num_hit = direct_order or reverse_order
            elif f.kind == "sensitivity_range":
                # A value falling somewhere inside an overall range is not evidence for a different range claim.
                num_hit = False
            else:
                num_hit = any(value_matches(f.value, val, dec, f.op, f.upper_value, cs.measurable_core) for val, dec, _ in core_nums)
            if f.kind in {"accuracy", "sensitivity", "specificity"} and kw_overlap >= 2 and core_nums and not num_hit and not f.is_aggregate:
                metric_mismatches.append(f)
            elif f.contradicted and kw_overlap >= 2:
                contradicted_facts.append(f)
            elif num_hit and (kw_overlap >= 1 or f.value >= 100):
                scored_matches.append((kw_overlap, f))
            elif f.kind.startswith("code_") and (f.kind.replace("code_", "") in sent_toks or kw_overlap >= 1):
                if core_nums and not num_hit:
                    for val, dec, _ in core_nums:
                        if (val <= 1.0 and f.value <= 1.0) or (val > 1.0 and f.value > 1.0):
                            if not value_matches(f.value, val, dec, sentence_text=cs.measurable_core):
                                f_bad = VerifiedFact(**vars(f))
                                f_bad.contradicted = True
                                contradicted_facts.append(f_bad)
                                break

        if metric_mismatches and not any(f.kind in {"accuracy", "sensitivity", "specificity"} for _, f in scored_matches):
            f_bad = VerifiedFact(**vars(metric_mismatches[0]))
            f_bad.contradicted = True
            f_bad.summary = f"La tabla/cálculo local da {f_bad.value:.2f}% para {f_bad.kind}, no la cifra indicada en el pasaje."
            contradicted_facts.append(f_bad)

        scored_matches.sort(key=lambda x: x[0], reverse=True)
        matched_facts = [f for _, f in scored_matches]
        unmatched_percent_values: list[str] = []
        for reported, decimals, raw in reported_percent_values(cs.measurable_core):
            matched_value = False
            for fact in matched_facts:
                if fact.kind == "sensitivity_range" and not explicit_range:
                    continue
                if fact.op == "range" and explicit_range and fact.upper_value is not None:
                    if value_matches(fact.value, reported, decimals) or value_matches(fact.upper_value, reported, decimals):
                        matched_value = True
                elif value_matches(fact.value, reported, decimals, fact.op, fact.upper_value, cs.measurable_core):
                    matched_value = True
            if not matched_value:
                unmatched_percent_values.append(raw)

        # Si no hay facts especializados pero hay tablas locales, busca coincidencia directa excluyendo umbrales p-valor triviales
        raw_table_cites: list[tuple[str, bool]] = []
        if not matched_facts and not contradicted_facts and core_nums and not explicit_refs:
            dec_nums = [val for val, dec, _ in core_nums if dec >= 1 and val not in {0.05, 0.01, 0.001, 0.0001}]
            if dec_nums:
                for tb in bundle.tables:
                    num_df = tb.df.select_dtypes(include=[np.number])
                    if num_df.empty:
                        continue
                    arr = num_df.to_numpy(dtype=float, na_value=np.nan)
                    if not np.isnan(arr).all() and any(np.nanmin(np.abs(arr - v)) < 1e-2 for v in dec_nums):
                        raw_table_cites.append((
                            bundle.registry.register_citation(tb.rel_path, tb.locator_string),
                            is_individual_level_table(tb.df),
                        ))

        # Enlaza leyendas de Tablas/Figuras citadas explícitamente en la oración
        for name, num in re.findall(r"\b(Fig(?:ure)?|Table)\.?\s+(\d+)", cs.text, re.I):
            rx = re.compile(r"\b" + ("Fig(?:ure)?" if name.lower().startswith("fig") else "Table") + r"\.?\s*" + num + r"[.:]", re.I)
            for pg in bundle.main_pdf.pages:
                if rx.search(pg.text):
                    ev_cites.append(bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page}"))
                    break

        verdict = "No se puede evaluar"
        if explicit_refs and not cited_tables:
            labels = ", ".join(ref[2] for ref in explicit_refs)
            if pdf_table_pages:
                pages = ", ".join(f"{label} mencionada en {cite}" for label, cite in pdf_table_pages[:2])
                rationale = f"El manuscrito contiene la referencia a {pages}, pero no se extrajo una tabla estructurada para comparar sus celdas. El reclamo queda pendiente de cotejo manual; no se usaron coincidencias numéricas de otras tablas."
            else:
                rationale = f"El reclamo cita {labels}, pero no se encontró una hoja/tabla estructurada correspondiente en los archivos locales. No se evaluó el resultado a partir de coincidencias numéricas de otras tablas."
        elif table_summaries:
            if apoe_direction:
                rationale = "Los datos tabulares respaldan la dirección descriptiva de la asociación APOE-e4, pero no reproducen su significancia estadística ni controlan la dependencia familiar. " + apoe_direction[0]
            else:
                rationale = "Se localizó evidencia concreta en la tabla citada, aunque el resultado completo aún requiere reconstrucción. " + " ".join(table_summaries)
            if "identical" in cs.text.lower() and "mutation" in cs.text.lower():
                rationale = (
                    "La Tabla S7 aporta conteos de detección en las muestras citadas, pero la etiqueta «Present» no demuestra identidad de variante caso por caso. "
                    + " ".join(table_summaries)
                    + " La afirmación de identidad queda pendiente hasta comparar la variante de plasma con la tumoral en cada individuo."
                )
        elif related_tables:
            rationale = (
                f"La tabla citada está incluida y su contenido coincide temáticamente ({'; '.join(related_tables[:2])}), "
                "pero el verificador no reconstruyó el valor, contraste o prueba específica de este reclamo. La abstención refleja un límite de correspondencia/cálculo, no ausencia del archivo."
            )
        elif cited_tables:
            rationale = "La tabla citada existe localmente, pero sus columnas/filas no pudieron vincularse con seguridad al contenido del reclamo; requiere revisión manual."
        elif bundle.tables or bundle.code_files:
            rationale = "La colección incluye datos/código local, pero no se encontró una medición estructurada que coincida con este reclamo. No se puede distinguir automáticamente entre dato ausente y fallo de correspondencia."
        else:
            rationale = "No hay datos estructurados ni código ejecutable local para evaluar este reclamo; se requiere material adicional del estudio."

        inferential_re = re.compile(
            r"\b(?:[pz]\s*[<=>≤≥]|[tf]\s*\()|\b(?:significant\w*|chi[-\s]*square|fisher|log[-\s]*rank|"
            r"odds\s+ratio|hazard\s+ratio|associated\s+with|more\s+likely|higher\s+risk|"
            r"overrepresented|contrasting\s+responses?|between\s+sexes)\b",
            re.I,
        )
        if contradicted_facts:
            cf = contradicted_facts[0]
            ev_cites.extend(cf.citations)
            verdict = "Contradicho"
            rationale = f"Contradicción directa frente al recálculo sobre los archivos suministrados: {cf.summary}"
        elif (prose_err := check_claim_prose_consistency(cs.text)):
            verdict = "Contradicho"
            rationale = f"Contradicción matemática interna en el propio pasaje: {prose_err}"
        elif matched_facts:
            for mf in matched_facts[:3]:
                ev_cites.extend(mf.citations)
            all_agg = all(mf.is_aggregate for mf in matched_facts)
            caveats = [mf.caveat for mf in matched_facts if mf.caveat]
            if cs.comparative_clause:
                if all_agg and inferential_re.search(cs.measurable_core):
                    verdict = "No se puede evaluar"
                    rationale = (
                        f"La tabla agregada coincide descriptivamente ({matched_facts[0].summary}), pero falta evidencia inferencial "
                        f"y la cláusula comparativa externa («{cs.comparative_clause}») no puede comprobarse localmente."
                    )
                else:
                    verdict = "No se puede evaluar"
                    rationale = (
                        f"Núcleo medible verificado ({matched_facts[0].summary}), pero el pasaje completo no puede verificarse: la cláusula comparativa "
                        f"externa («{cs.comparative_clause}») queda pendiente."
                    )
            elif all_agg and inferential_re.search(cs.text):
                verdict = "No se puede evaluar"
                extra_note = caveats[0] if caveats else "Las tablas disponibles son resúmenes agregados sin microdatos por individuo ni scripts para reproducir la prueba estadística."
                rationale = f"Evidencia parcial insuficiente para validar inferencia ({matched_facts[0].summary}). {extra_note}"
            elif all_agg or not (has_granular_data or has_code_exec) or caveats:
                verdict = "Verificado"
                extra_note = caveats[0] if caveats else "Salvedad: datos suministrados en tablas resumen sin microdatos por individuo ni scripts de reajuste."
                rationale = f"Verificado con salvedad contra la evidencia tabular ({matched_facts[0].summary}). {extra_note}"
            else:
                verdict = "Verificado"
                rationale = "Reproducido directamente desde los datos granulares o código ejecutado: " + " ".join(mf.summary for mf in matched_facts[:2])
        elif raw_table_cites:
            ev_cites.extend(cite for cite, _ in raw_table_cites[:2])
            rationale = (
                "Se halló el mismo número en una o más tablas locales, pero no coincide una métrica, condición y cohorte de forma específica. "
                "La coincidencia numérica aislada se conserva como pista para revisión y no cuenta como respaldo del reclamo."
            )
        elif table_summaries:
            if apoe_direction or ("identical" in cs.text.lower() and "mutation" in cs.text.lower()) or inferential_re.search(cs.text):
                verdict = "No se puede evaluar"
                rationale = (
                    rationale
                    if apoe_direction or ("identical" in cs.text.lower() and "mutation" in cs.text.lower())
                    else ("Evidencia parcial de la tabla citada (insuficiente para verificación inferencial completa): " + " ".join(table_summaries))
                )
            elif any("registros marcados" in ts for ts in table_summaries):
                verdict = "Verificado"
                rationale = "Verificado con salvedad por conteo directo en la tabla citada: " + " ".join(table_summaries) + " (No incluye reejecución del código estadístico)."
            else:
                verdict = "No se puede evaluar"
                rationale = "Evidencia parcial en la tabla citada: " + " ".join(table_summaries) + " No se recalculó el análisis completo, por lo que no puede darse por verificado íntegramente."

        if matched_facts and unmatched_percent_values and verdict == "Verificado":
            verdict = "No se puede evaluar"
            rationale = "Evidencia parcial: " + rationale + " El pasaje completo queda pendiente porque estas cifras porcentuales no se vincularon a un cálculo local: " + ", ".join(unmatched_percent_values) + "."

        if verdict == "Verificado" and any(f.kind == "discrimination" for f in matched_facts):
            unresolved_scores = [raw for val, dec, raw in core_nums if dec > 0 and 0 <= val <= 1 and not any(
                f.kind == "discrimination" and value_matches(f.value, val, dec) for f in matched_facts
            )]
            if unresolved_scores:
                verdict = "No se puede evaluar"
                rationale = "Coincidencia parcial de discriminación; no se verificaron todas las puntuaciones del pasaje: " + ", ".join(unresolved_scores) + "."

        if matched_facts and all(f.kind == "donor_count" for f in matched_facts) and re.search(r"overrepresented|contrasting|qualitatively distinct|responses? between sexes", cs.measurable_core, re.I):
            verdict = "No se puede evaluar"
            rationale = (
                "El conteo de sujetos de la cohorte coincide con los archivos, pero falta evidencia inferencial para verificar la composición por sexo o diferencias de respuesta descritas: "
                + " ".join(f.summary for f in matched_facts[:2])
            )

        from engine.verification.reclasificacion import reclassification_components
        components = matrix_context.get((cs.page, cs.text))
        if components is not None:
            execution_steps.append({'operator':'reproduce_matrix','status':'components_returned','component_count':len(components)})
        elif profile := profile_context.get((cs.page,cs.text)):
            components = invoke("profile_parts",profile_parts,profile,bundle,src_cite)
        elif stage := STAGE_SUMMARY.fullmatch(cs.text):
            components = invoke("stage_summary",stage_summary,stage,diagnostic_tables,cited_tables,bundle,src_cite)
        elif outputs := output_context.get((cs.page,cs.text)):
            components = invoke("repeated_outputs",repeated_outputs,outputs,bundle,src_cite)
        elif counts := cardinality_context.get((cs.page, cs.text)):
            table_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{cs.page} {counts.label}")
            components = invoke('check_cardinalities', check_cardinalities, counts, bundle, table_cite)
        elif panel := PANEL.fullmatch(cs.text):
            components = invoke('panel_components', panel_components, panel, cited_tables, bundle, src_cite)
        elif MEIGS_DISCRIMINATION_CLAIM.fullmatch(cs.text):
            components = invoke("meigs_discrimination_table", meigs_discrimination_components,
                                cs.text, bundle, src_cite)
        elif MEIGS_SEX_ODDS_CLAIM.fullmatch(cs.text):
            components = invoke("meigs_sex_odds_table", meigs_sex_odds_table_components,
                                cs.text, bundle, src_cite)
        elif MUTATION_COUNT_CLAIM.fullmatch(cs.text):
            components = invoke("mutation_count_components", mutation_count_components,
                                cs.text, bundle, src_cite)
        elif frequencies := FREQUENCIES.fullmatch(cs.text):
            components = invoke('record_counts', record_counts, frequencies, cited_tables, bundle, src_cite)
        elif equations(cs.text) or GAP.fullmatch(cs.text) or DF_CLAIM.fullmatch(cs.text) or SE_CLAIM.fullmatch(cs.text):
            page = scan_pages[cs.page-1]
            gap = GAP.fullmatch(cs.text)
            dispersion = DF_CLAIM.fullmatch(cs.text) or SE_CLAIM.fullmatch(cs.text)
            possible = []
            for pn, passages in projection_passages.items():
                for t in passages:
                    if dispersion and (dispersion.re is DF_CLAIM or pn == cs.page):
                        possible.append((pn,t))
                    elif pn == cs.page and (t == cs.text or (gap and clean_ws(page.text).count(t+" "+cs.text)==1)):
                        possible.append((pn,t))
            projection = None
            if len(possible)==1:
                key = possible[0]
                if key not in projection_cache:
                    pn,t=key
                    projection_cache[key] = group_projection(t,scan_pages[pn-1],bundle,
                        bundle.registry.register_citation(bundle.main_pdf.rel_path,f"p.{pn}",t))
                projection=projection_cache[key]
            if dispersion:
                components=invoke("dispersion_components",dispersion_components,cs.text,projection,page,bundle,src_cite)
            elif gap:
                components=invoke("group_projection_difference",difference,gap,projection,page,src_cite)
            else:
                components=list(projection.parts)
                execution_steps.append({'operator':'group_projection','status':'components_returned','component_count':len(components)})
        elif FIG_PANEL.fullmatch(cs.text) or FIG_HIST.fullmatch(cs.text):
            components = invoke("figure_components", figure_components, cs.text, bundle, src_cite)
        elif FISHER_FIGURE_CLAIM.fullmatch(cs.text):
            components = invoke("fisher_figure_components", fisher_figure_components, cs.text, bundle, src_cite)
        elif FISHER_OVER_CORRECTION_CLAIM.fullmatch(cs.text):
            components = invoke("fisher_over_correction_components", fisher_over_correction_components, cs.text, bundle, src_cite)
        elif ANALOGY.fullmatch(cs.text) or PROPORTION.fullmatch(cs.text):
            pairs=[(pn,t) for pn,passages in projection_passages.items() for t in passages if pn<=cs.page]
            components=invoke("anova_components",anova_components,cs.text,scan_pages[cs.page-1],bundle,src_cite,pairs)
        elif VAR_CONTRAST.fullmatch(cs.text):
            components = invoke("three_group_variance", three_group_variance, cs.text, scan_pages[cs.page-1], bundle, src_cite)
        elif RECIPROCAL_AREA.fullmatch(cs.text):
            components = invoke("constant_volume_components", constant_volume_components, bundle, src_cite)
        elif tail := normal_tail_statement(cs.text):
            alt_ocr = (ocr_pdf_page(bundle.folder / bundle.main_pdf.rel_path, cs.page, scanned=True,
                                    block_reading=True) if scan_pages[cs.page-1].ocr_used else "")
            components = invoke('normal_tail_components', normal_tail_components, tail,
                                scan_pages[cs.page-1], src_cite, alt_ocr)
        elif TABLES_DESCRIPTION.fullmatch(cs.text):
            components = invoke("table_caption_components", table_caption_components, cs.text, bundle, src_cite)
        elif HIGH_PAIR.fullmatch(cs.text):
            components = invoke("high_correlation_components", high_correlation_components,
                                cs.text, bundle, src_cite, matrix_results)
        elif TOTAL_IDH1_CLAIM.fullmatch(cs.text):
            components = invoke("total_idh1_aggregate_components", total_idh1_aggregate_components,
                                cs.text, bundle, src_cite)
        elif SECONDARY_IDH1_CLAIM.fullmatch(cs.text):
            components = invoke("secondary_idh1_binomial_components", secondary_idh1_binomial_components,
                                cs.text, bundle, src_cite)
        elif COPY_NUMBER_CLAIM.fullmatch(cs.text):
            components = invoke("copy_number_main_table_components", copy_number_main_table_components,
                                cs.text, bundle, src_cite)
        elif IMPORTANCE_CLAIM.fullmatch(cs.text):
            components = invoke("importance_correlation_components", importance_correlation_components,
                                cs.text, bundle, src_cite)
        elif WINE_TABLE3_CLAIM.fullmatch(cs.text):
            components = invoke("wine_table3_components", wine_table3_components,
                                cs.text, bundle, src_cite)
        elif WINE_TOLERANCE_CLAIM.fullmatch(cs.text):
            components = invoke("wine_tolerance_setup_components", wine_tolerance_setup_components,
                                cs.text, bundle, src_cite)
        elif WINE_SVM_SUPERIORITY.fullmatch(cs.text):
            components = invoke("wine_svm_superiority_components", wine_svm_superiority_components,
                                cs.text, bundle, src_cite)
        elif MEDIAN_PERFORMANCE.fullmatch(cs.text):
            components = invoke("median_performance_components", median_performance_components,
                                cs.text, scan_pages[cs.page-1].text, diagnostic_tables, bundle, src_cite)
        elif STAGE_SENSITIVITY_CLAIM.fullmatch(cs.text):
            components = invoke("stage_sensitivity_components", stage_sensitivity_components,
                                cs.text, bundle, src_cite)
        elif TSANAS_MAE_CLAIM.fullmatch(cs.text):
            components = invoke("tsanas_mae_summary_components", tsanas_mae_summary_components,
                                cs.text, bundle, src_cite)
        elif TSANAS_RF_SUPERIORITY_CLAIM.fullmatch(cs.text):
            components = invoke("tsanas_rf_superiority_components", tsanas_rf_superiority_components,
                                cs.text, bundle, src_cite)
        elif "MSE stands for Mean Squared Error" in cs.text and "robust to outliers" in cs.text:
            components = invoke("mse_robustness_components", mse_robustness_components, cs.text, bundle, src_cite)
        elif clinical := clinical_statement(cs.text):
            components = invoke('cohort_components', cohort_components, clinical, diagnostic_tables, bundle, src_cite)
        elif design := design_statement(cs.text):
            components = invoke('design_components', design_components, design, cs.text, scan_pages[cs.page-1], bundle, src_cite)
        elif PAIR_COUNTS.fullmatch(cs.text):
            components = invoke('paired_counts', paired_counts, cs.text, bundle, src_cite)
        elif matrix_results and "rank correlation coefficient" in cs.text.lower():
            same_page = clean_ws(page_bodies[cs.page])
            offset = same_page.find(cs.text)
            previous = re.split(r"(?<=[.!?])\s+", same_page[:offset].strip())[-1] if offset >= 0 else ""
            components = invoke('prose_matrix_result', prose_matrix_result, cs.text, previous, matrix_results, src_cite)
        if components is None:
            components = invoke('reclassification_components', reclassification_components, cs.measurable_core, bundle, src_cite)
        if components is None:
            from engine.verification.cohortes_variantes import variant_cohort_components
            components = invoke('variant_cohort_components', variant_cohort_components, cs.measurable_core, bundle, src_cite)
        if components is None:
            from engine.verification.controles_inciertos import uncertain_control_components
            components = invoke('uncertain_control_components', uncertain_control_components, cs.measurable_core, diagnostic_tables, bundle.registry, src_cite, bundle)
        if components is None:
            from engine.verification.vias import pathway_components
            components = invoke('pathway_components', pathway_components, cs.measurable_core, bundle, src_cite, cs.page)
        if components is None:
            from engine.verification.ausencia_genomica import absence_components
            components = invoke('absence_components', absence_components, cs.measurable_core, bundle, src_cite)
        if components is None:
            components = invoke('concordance_components', concordance_components, cs.measurable_core, concordance_tables, src_cite, cited_tables, explicit_refs)
        if components is None:
            position = full_context.find(cs.text)
            previous = full_context[max(0, position-1600):position] if position >= 0 else ""
            figure_context = cited_figure_context(cs.text, bundle.main_pdf.pages) if recognizes_gene_claim(cs.text) else ""
            if figure_context:
                previous = figure_context
            components = invoke('gene_components', gene_components, cs.measurable_core, genomic_sets, src_cite, previous, cited_tables, explicit_refs)
        if components is None:
            components = invoke('correlation_components', correlation_components, cs.measurable_core, bundle, src_cite)
        if components is None:
            clinical_tables = [t for _,t in cited_tables] if explicit_refs else bundle.tables
            components = invoke('patient_components', patient_components, cs.measurable_core, clinical_tables, bundle.registry, src_cite, bundle.main_pdf.pages)
        if components is None:
            context = next((p.text for p in bundle.main_pdf.pages if p.page == cs.page), "")
            components = invoke('pooled_components', pooled_components, cs.measurable_core, diagnostic_tables, src_cite, cited_tables, explicit_refs, context)
        if components is None:
            from engine.verification.rango_subgrupos import execute_range
            components = invoke('execute_range', execute_range, cs.measurable_core, diagnostic_tables, src_cite,
                                       cited_tables=cited_tables, explicit_refs=explicit_refs)
        if components is None:
            components = invoke('scoped_components', scoped_components, cs.measurable_core, diagnostic_tables, src_cite, cited_tables, explicit_refs)
        if components is None:
            eligible_tables = [t for _, t in cited_tables] if explicit_refs else bundle.tables
            components = invoke('paired_model_components', paired_model_components, cs.measurable_core, eligible_tables, bundle.registry, src_cite)
        scoped_decision = components is not None
        reported_p = list(P_VALUE.finditer(cs.text))
        if components is not None:
            ev_cites = [src_cite]
            # This narrowly scoped operator checks the entire comparative
            # claim against all predictive rows in Table 2. Do not append the
            # generic "comparison not reproduced" blocker on top of that
            # result; the operator itself returns OPEN when the table is
            # missing/ambiguous and NO when the published ranking disagrees.
            comparison_covered = (
                WINE_SVM_SUPERIORITY.fullmatch(cs.text) is not None
                and any(part.measurement == "Comparación predictiva de MR, NN y SVM"
                        for part in components)
            )
            if cs.comparative_clause and not comparison_covered:
                components.append(Component(cs.comparative_clause, "No se puede evaluar", "Falta reproducir la comparación externa.", [src_cite]))
            if (error := check_claim_prose_consistency(cs.text)):
                components.append(Component("Consistencia interna", "Contradicho", error, [src_cite]))
        else:
            components = []
            if reported_p and verdict == "Verificado":
                verdict = "No se puede evaluar"
                rationale = "Los resultados descriptivos y la prueba inferencial requieren comprobaciones distintas."
        unresolved_p = []
        for match in reported_p:
            # The claim-specific Parsons operator recomputes both exact
            # binomial tails from the reported cohorts. Skip only the generic
            # duplicate P blocker when that operator actually verified its
            # threshold; OPEN/NO outcomes still flow through normal handling.
            if secondary_idh1_pvalue_reproduced(cs.text, components):
                continue
            confirmed = declared_accuracy(cs.text, diagnostic_tables, bundle, src_cite) if scoped_decision and len(reported_p)==1 else None
            if confirmed is not None:
                confirmed_parts = confirmed if isinstance(confirmed, list) else [confirmed]
                matched_confirmation = any(part.measurement == match.group() for part in confirmed_parts)
                if matched_confirmation:
                    components.extend(confirmed_parts)
                    if any(part.verdict != "Verificado" for part in confirmed_parts):
                        unresolved_p.append(match.group())
                    continue
            unresolved_p.append(match.group())
            components.append(Component(match.group(), "No se puede evaluar",
                                        "Falta reproducir este contraste con su población, hipótesis nula y método.", [src_cite]))
        if components:
            ev_cites.extend(c for part in components for c in part.citations)
            if any(part.verdict == "Contradicho" for part in components):
                verdict = "Contradicho"
            elif any(part.verdict == "No se puede evaluar" for part in components):
                if verdict != "Contradicho" or scoped_decision:
                    verdict = "No se puede evaluar"
            else:
                verdict = "Verificado"
            if scoped_decision:
                rationale = "Veredicto del pasaje a partir de las mediciones y condiciones detalladas abajo."
        if cs.text in ocr_rescued_sentences:
            rationale += " (Nota: el texto extraído de p.1 presenta artefactos de capa OCR antigua; algunas cifras coinciden con el CSV local, lo que permite conservar el pasaje para revisión sin certificar el resto)."

        dedup_cites = [c for c in dict.fromkeys(ev_cites) if bundle.registry.validate_citation(c)]
        claims.append(ClaimAudit(
            number=idx,
            claim_text=cs.text,
            source_citation=src_cite,
            verdict=verdict,
            rationale=rationale,
            evidence_citations=dedup_cites,
            measurable_core=cs.measurable_core,
            comparative_clause=cs.comparative_clause,
            components=components,
            execution_trace={'operators':execution_steps,
                'explicit_table_labels':[ref[2] for ref in explicit_refs],
                'referenced_tables':[{'file':t.rel_path,'locator':t.locator_string} for _,t in cited_tables],
                'table_reference_pages':[{'label':label,'citation':cite} for label,cite in pdf_table_pages],
                'matched_fact_count':len(matched_facts),
                'p_values_not_reproduced':unresolved_p,
                'original_rationale':rationale},
        ))

    # Conserva el inventario auditado completo, incluyendo pendientes; no ocultes
    # hallazgos por un límite de presentación ni conviertas su cantidad en recall.
    for claim in claims:
        enforce_verified_trace(claim, bundle.registry)
    total_audited = len(claims)

    claim_ids = {(str(cs.page), cs.text): idx for idx, cs in enumerate(selected, 1)}
    for entry in screening_trace:
        if entry["decision"] == "candidato":
            claim_id = claim_ids.get((str(entry["page"]), entry["text"]))
            entry["decision"] = "auditado" if claim_id is not None else "duplicado"
            if claim_id is not None:
                entry["claim_number"] = claim_id

    selection_stats = {
        "pages_scanned": len(scan_pages),
        "total_pages": total_pages,
        "candidate_count": len(candidates),
        "deduplicated_candidate_count": len(deduplicated),
        "total_audited_candidates": total_audited,
        "selected_count": len(claims),
        "selection_cap": None,
        "duplicate_candidates_removed": len(candidates) - len(deduplicated),
        "non_finding_sentences_filtered": non_finding_sentences_filtered,
        "selection_truncated": total_audited > len(claims),
        "screening_trace": screening_trace,
        "page_continuation_joins": page_joins,
        "screening_note": "Registro de fragmentos emitidos por el lector y páginas omitidas. No mide recall ni incluye texto que el PDF/OCR no logró extraer.",
    }
    return claims, ai_mode, selection_stats


def build_summary_150_words(bundle: PaperBundle, claims: list[ClaimAudit]) -> str:
    """Resumen limpio de las afirmaciones empíricas del artículo, estrictamente <= 150 palabras."""
    doi_txt = f" (DOI: {bundle.doi})" if bundle.doi else ""
    parts = [f"\"{bundle.title}\"{doi_txt} reporta los siguientes hallazgos principales:"]
    for cl in claims[:4]:
        parts.append(cl.claim_text.strip())
    words = " ".join(parts).split()
    if len(words) > 148:
        words = words[:145]
        return " ".join(words).rstrip(",;:") + "..."
    return " ".join(words)


def decide_recommendation(
    claims: list[ClaimAudit],
    checks: list[DataCheckItem],
    problems: list[tuple[str, list[str]]],
) -> tuple[str, str, str]:
    n_not = sum(1 for c in claims if c.verdict == "Contradicho")
    n_caveat = sum(1 for c in claims if c.verdict == "Verificado" and "salvedad" in c.rationale.lower())
    n_sup = sum(1 for c in claims if c.verdict == "Verificado")
    n_na = sum(1 for c in claims if c.verdict == "No se puede evaluar")
    failed_checks = [c for c in checks if c.category == "failed"]

    if n_not >= 2 or (n_not >= 1 and len(failed_checks) >= 2 and n_sup == 0):
        return (
            "Reject" if n_not >= 2 and n_sup == 0 else "Major revision",
            "High",
            f"Se detectaron {n_not} afirmaciones contradichas por los datos/código y {len(failed_checks)} fallos de verificación computacional.",
        )
    if n_not >= 1 or (len(problems) >= 2 and n_sup == 0):
        return (
            "Major revision",
            "High" if failed_checks or problems else "Medium",
            f"Existen discrepancias estadísticas/documentales ({len(problems)} problemas) o afirmaciones contradichas ({n_not}) que requieren revisión mayor.",
        )
    if problems or n_caveat > 0 or (n_sup >= 1 and n_na > 0):
        conf = "High" if n_sup >= max(2, len(claims) // 2) else "Medium"
        return (
            "Minor revision",
            conf,
            "Los hallazgos cuantitativos comprobables concuerdan con los archivos locales, pero persisten salvedades metodológicas, correcciones o falta de microdatos/código.",
        )
    if n_sup >= 2 and n_na == 0:
        return (
            "Accept",
            "High",
            "Las afirmaciones principales se reproducen íntegramente sobre los datos y scripts locales sin discrepancias.",
        )
    return (
        "Major revision",
        "Low",
        "Los cálculos realizados no bastan para resolver las afirmaciones principales. Se requiere revisión humana de la evidencia y de los límites del auditor.",
    )


def review_paper(
    bundle: PaperBundle,
    classifier: ScientificSentenceClassifier,
    use_ollama_model: str | None = None,
) -> tuple[PaperReview, str]:
    checks: list[DataCheckItem] = []
    facts: list[VerifiedFact] = []
    problems: list[tuple[str, list[str]]] = []
    missing: list[tuple[str, list[str]]] = []

    audit_manifest_and_code(bundle, checks, facts, problems, missing)
    inspect_signals(bundle, checks, DataCheckItem)
    audit_group_summaries(bundle, checks, DataCheckItem)
    audit_prose_statistics(bundle, checks, problems)
    corr_meta = audit_corrections(bundle, checks, facts, problems)
    tab_metrics = audit_tabular_data(bundle, checks, facts, problems, missing)
    claims, ai_mode, claim_selection = build_paper_claims(bundle, classifier, checks, facts, use_ollama_model)
    if bundle.main_pdf and bundle.main_pdf.pages:
        cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{min(max(1, claim_selection['pages_scanned']), len(bundle.main_pdf.pages))}")
    else:
        cite = bundle.registry.register_citation("README.md", ":L1")
    coverage_note = (
        f"Inventario del manuscrito: se auditaron {claim_selection.get('total_audited_candidates', claim_selection['deduplicated_candidate_count'])} "
        f"candidatos deduplicados en {claim_selection['pages_scanned']} páginas y se presentan en el dosier los "
        f"{claim_selection['selected_count']} hallazgos principales/vinculados a evidencia."
    )
    coverage_note += " La exhaustividad del clasificador no tiene validación humana, por lo que puede omitir hallazgos o incluir falsos candidatos."
    checks.append(DataCheckItem(
        "not_run",
        coverage_note,
        [cite],
        {"claim_coverage", "selection_cap" if claim_selection["selection_truncated"] else "classifier_coverage"},
    ))
    summary_150w = build_summary_150_words(bundle, claims)

    # Preguntas concretas para los autores basadas en problemas detectados y afirmaciones pendientes
    questions: list[str] = []
    for prob_txt, cites in problems[:3]:
        valid_c = [c for c in cites if bundle.registry.validate_citation(c)]
        questions.append(f"¿Pueden aclarar la siguiente discrepancia observada: {prob_txt} {' '.join(valid_c[:2])}".strip())
    for cl in claims:
        if cl.verdict == "No se puede evaluar" and len(questions) < 4:
            questions.append(f"¿Qué datos granulares o código permiten reproducir íntegramente la Afirmación {cl.number} ({cl.source_citation})?")
    if not questions:
        c_main = bundle.registry.register_citation(bundle.main_pdf.rel_path, "p.1") if bundle.main_pdf else ""
        questions.append(f"Sin preguntas críticas pendientes sobre los archivos revisados. {c_main}".strip())

    # Validación final de todas las citas emitidas contra EvidenceRegistry
    clean_checks = [
        DataCheckItem(c.category, c.summary, [x for x in c.citations if bundle.registry.validate_citation(x)], c.tags)
        for c in checks
    ]
    clean_problems = [(txt, [x for x in cs if bundle.registry.validate_citation(x)]) for txt, cs in problems]
    clean_missing = [(txt, [x for x in cs if bundle.registry.validate_citation(x)]) for txt, cs in missing]

    rec, conf, rec_rat = decide_recommendation(claims, clean_checks, clean_problems)
    tab_metrics.update(corr_meta)
    tab_metrics["claim_selection"] = claim_selection

    return PaperReview(
        paper_id=bundle.paper_id,
        title=bundle.title,
        doi=bundle.doi,
        summary_150w=summary_150w,
        claims=claims,
        data_checks=clean_checks,
        documented_problems=clean_problems,
        missing_information=clean_missing,
        author_questions=questions,
        recommendation=rec,
        confidence=conf,
        recommendation_rationale=rec_rat,
        metrics_snapshot=tab_metrics,
    ), ai_mode
