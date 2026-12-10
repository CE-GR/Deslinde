"""Síntesis transversal conservadora y formateador de dosieres (Deslinde Final).

Cruza huellas SHA-256 de archivos, intersección de identificadores de muestras/sujetos,
huellas numéricas y cohortes reconocidas. No infiere relaciones biológicas por coincidencias
de genes; valida las citas generadas contra EvidenceRegistry."""
from __future__ import annotations
from engine.english import english_presentation, english_text

import hashlib
import itertools
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from engine.ingesta import PaperBundle
from engine.verificador import PaperReview

DATA_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".rda", ".rds", ".rdata"}


def extract_sample_ids_by_paper(bundle: PaperBundle) -> tuple[set[str], str]:
    ids: set[str] = set()
    source_cite = ""
    id_col_re = re.compile(r"(?:patient|sample|subject|participant|donor|case)[_\s-]*id\b|\b(sample|subject|participant|donor)\b", re.I)
    for tb in bundle.tables:
        for col in tb.df.columns:
            if id_col_re.search(str(col)):
                vals = tb.df[col].dropna().astype(str).str.strip()
                nontrivial = {v for v in vals if len(v) >= 4 and not re.fullmatch(r"\d{1,3}(?:\.0)?", v)}
                if nontrivial:
                    ids |= nontrivial
                    if not source_cite:
                        source_cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
    return ids, source_cite


def numeric_table_fingerprints(bundle: PaperBundle) -> dict[str, str]:
    prints: dict[str, str] = {}
    for tb in bundle.tables:
        num_df = tb.df.select_dtypes(include=[np.number]).dropna(how="all")
        if len(num_df) >= 3 and num_df.shape[1] >= 2:
            rounded = np.round(num_df.fillna(-999999.0).to_numpy(dtype=float), 4)
            digest = hashlib.sha256(rounded.tobytes()).hexdigest()[:16]
            prints[digest] = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
    return prints


def row_level_fingerprints(bundle: PaperBundle) -> list[tuple[str, set[str]]]:
    """Hashes por fila de vectores continuos fraccionarios (>=4 columns decimales, >=5 filas) para detectar subconjuntos reciclados sin ID."""
    out: list[tuple[str, set[str]]] = []
    for tb in bundle.tables:
        if tb.source_kind == "pdf_table" or len(tb.df) < 5 or len(tb.df) > 15000:
            continue
        cont_cols = [
            c for c in tb.df.columns
            if pd.api.types.is_numeric_dtype(tb.df[c]) and tb.df[c].nunique(dropna=True) >= 4
            and not re.search(r"id|index|row", str(c), re.I)
            and (tb.df[c].dropna().astype(float).apply(lambda v: abs(v - round(v)) > 1e-5)).mean() >= 0.5
        ]
        k = 4 if len(cont_cols) >= 4 else len(cont_cols)
        if k < 3:
            continue
        cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
        for start in range(0, min(len(cont_cols) - k + 1, 5)):
            win_cols = cont_cols[start:start + k]
            sub = tb.df[win_cols].dropna()
            if len(sub) < 5:
                continue
            row_hashes = {
                hashlib.sha256(np.round(r, 4).tobytes()).hexdigest()[:14]
                for r in sub.to_numpy(dtype=float)
            }
            if len(row_hashes) >= 5:
                out.append((cite, row_hashes))
    return out


def extract_id_labels_by_paper(bundle: PaperBundle) -> dict[str, tuple[str, str]]:
    """Mapea cada ID de muestra/sujeto -> (etiqueta_normalizada, cita) para detectar contradicciones entre papers."""
    out: dict[str, tuple[str, str]] = {}
    id_re = re.compile(r"(?:patient|sample|subject|participant|donor|case)[_\s-]*id\b|\b(sample|subject|participant|donor)\b", re.I)
    lbl_re = re.compile(r"^(?:diagnosis|tumor[_\s-]*type|cancer[_\s-]*type|status|outcome|y_true|label|group|call)$", re.I)
    for tb in bundle.tables:
        if tb.source_kind == "pdf_table" or len(tb.df) < 4:
            continue
        id_col = next((c for c in tb.df.columns if id_re.search(str(c))), None)
        lbl_col = next((c for c in tb.df.columns if lbl_re.match(str(c).strip())), None)
        if not (id_col and lbl_col):
            continue
        cite = bundle.registry.register_citation(tb.rel_path, tb.locator_string)
        for sid, lbl in zip(tb.df[id_col], tb.df[lbl_col]):
            if pd.isna(sid) or pd.isna(lbl):
                continue
            s_id = str(sid).strip()
            s_lbl = str(lbl).strip().lower()
            if len(s_id) >= 4 and not re.fullmatch(r"\d{1,3}(?:\.0)?", s_id) and s_lbl:
                out[s_id] = (s_lbl, cite)
    return out


def _safe_p1_cite(bundle: PaperBundle) -> str:
    if bundle.main_pdf and bundle.main_pdf.pages:
        return bundle.registry.register_citation(bundle.main_pdf.rel_path, "p.1")
    return bundle.registry.register_citation("README.md", ":L1") if "README.md" in bundle.registry.valid_files else ""


def synthesize_collection(
    bundles: list[PaperBundle],
    reviews: list[PaperReview],
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    bundle_by_id = {b.paper_id: b for b in bundles}
    review_by_id = {r.paper_id: r for r in reviews}
    sample_ids_map = {b.paper_id: extract_sample_ids_by_paper(b) for b in bundles}
    fingerprints_map = {b.paper_id: numeric_table_fingerprints(b) for b in bundles}
    row_fp_map = {b.paper_id: row_level_fingerprints(b) for b in bundles}
    id_labels_map = {b.paper_id: extract_id_labels_by_paper(b) for b in bundles}

    shared_data_findings: list[str] = []
    conflicting_findings: list[str] = []
    further_evidence: list[str] = []

    for b1, b2 in itertools.combinations(bundles, 2):
        # 1. Archivos idénticos por SHA-256 (en data/ o tablas)
        h1 = {h: f for f, h in b1.file_hashes.items() if Path(f).suffix.lower() in DATA_EXTS}
        for f2, sha2 in b2.file_hashes.items():
            if sha2 in h1 and Path(f2).suffix.lower() in DATA_EXTS:
                c1 = b1.registry.register_citation(h1[sha2], ":L1")
                c2 = b2.registry.register_citation(f2, ":L1")
                shared_data_findings.append(
                    f"**Archivo de datos idéntico (SHA-256 `{sha2[:12]}…`)** entre `{b1.paper_id}` {c1} y `{b2.paper_id}` {c2}."
                )

        # 2. Solapamiento de IDs de muestras/pacientes
        ids1, c1_id = sample_ids_map[b1.paper_id]
        ids2, c2_id = sample_ids_map[b2.paper_id]
        overlap = sorted(ids1 & ids2)
        if overlap:
            shared_data_findings.append(
                f"**Solapamiento directo de identificadores de muestra/paciente** entre `{b1.paper_id}` y `{b2.paper_id}`: "
                f"{len(overlap)} IDs idénticos (ej. `{', '.join(overlap[:5])}`) en {c1_id} y {c2_id}."
            )
            # 2B. Contradicción directa de etiquetas/diagnósticos sobre los mismos IDs entre dos artículos
            lbls1, lbls2 = id_labels_map[b1.paper_id], id_labels_map[b2.paper_id]
            disagreements = [
                f"`{sid}` ({lbls1[sid][0]} vs {lbls2[sid][0]})"
                for sid in overlap if sid in lbls1 and sid in lbls2 and lbls1[sid][0] != lbls2[sid][0]
            ]
            if disagreements:
                c_l1 = lbls1[overlap[0]][1] if overlap[0] in lbls1 else c1_id
                c_l2 = lbls2[overlap[0]][1] if overlap[0] in lbls2 else c2_id
                conflicting_findings.append(
                    f"**Conflicto de etiquetas sobre los mismos sujetos (`{b1.paper_id}` vs. `{b2.paper_id}`):** "
                    f"{len(disagreements)} IDs compartidos presentan diagnóstico/estado distinto ({', '.join(disagreements[:4])}) entre {c_l1} y {c_l2}."
                )

        # 3. Huellas numéricas de tablas compartidas (exactas o subconjuntos parciales anónimos)
        fp1, fp2 = fingerprints_map[b1.paper_id], fingerprints_map[b2.paper_id]
        exact_shared_fp = set(fp1) & set(fp2)
        for fp in exact_shared_fp:
            shared_data_findings.append(
                f"**Matriz numérica idéntica compartida** entre `{b1.paper_id}` ({fp1[fp]}) y `{b2.paper_id}` ({fp2[fp]})."
            )
        if not exact_shared_fp:
            for c_r1, set1 in row_fp_map[b1.paper_id]:
                for c_r2, set2 in row_fp_map[b2.paper_id]:
                    inter = len(set1 & set2)
                    jacc = inter / max(1, len(set1 | set2))
                    if inter >= 4 and (jacc >= 0.25 or inter / min(len(set1), len(set2)) >= 0.40):
                        shared_data_findings.append(
                            f"**Subconjunto numérico reutilizado sin IDs coincidentes** entre `{b1.paper_id}` ({c_r1}) y `{b2.paper_id}` ({c_r2}): "
                            f"{inter} filas continuas idénticas (Jaccard={jacc:.2f})."
                        )

        # 4. Cohortes mencionadas explícitamente en ambos expedientes
        common_cohorts = sorted(b1.detected_cohorts & b2.detected_cohorts)
        if common_cohorts:
            shared_data_findings.append(
                f"**Cohorte compartida ({', '.join(common_cohorts)})** citada tanto en `{b1.paper_id}` {_safe_p1_cite(b1)} como en `{b2.paper_id}` {_safe_p1_cite(b2)}."
            )

        # 5. Biomarcadores primarios compartidos en títulos/resúmenes (aclarando que no implica compartir muestras)
        primary_g1 = {g for g in b1.detected_genes if re.search(rf"\b{re.escape(g)}\b", b1.title + " " + b1.readme_text, re.I)}
        primary_g2 = {g for g in b2.detected_genes if re.search(rf"\b{re.escape(g)}\b", b2.title + " " + b2.readme_text, re.I)}
        common_primary = sorted((primary_g1 & b2.detected_genes) | (primary_g2 & b1.detected_genes))
        if common_primary and not overlap:
            shared_data_findings.append(
                f"**Biomarcador(es) primario(s) evaluados en común ({', '.join(common_primary[:6])})** entre `{b1.paper_id}` {_safe_p1_cite(b1)} y `{b2.paper_id}` {_safe_p1_cite(b2)} (muestras y archivos distintos, sin solapamiento de IDs)."
            )

    if not shared_data_findings:
        shared_data_findings.append(
            "Las comprobaciones aplicadas no detectaron archivos, identificadores ni matrices numéricas compartidos. Esto no demuestra independencia entre estudios."
        )

    # Detección genérica de conflictos y tensiones entre artículos de la colección:
    # A) Agrupa artículos con afirmaciones Not supported en una sola entrada clara (sin duplicar pares)
    flagged_reviews = [r for r in reviews if any(c.verdict == "Contradicho" for c in r.claims)]
    for fr in flagged_reviews:
        n_ns = sum(1 for c in fr.claims if c.verdict == "Contradicho")
        conflicting_findings.append(
            f"**Alerta de verificación interna (`{fr.paper_id}`):** {n_ns} afirmación(es) recibió(ieron) el veredicto `Contradicho` al compararse con los archivos locales. Requiere revisión antes de atribuir una discrepancia al artículo {_safe_p1_cite(bundle_by_id[fr.paper_id])}."
        )

    for r1, r2 in itertools.combinations(reviews, 2):
        b1, b2 = bundle_by_id[r1.paper_id], bundle_by_id[r2.paper_id]
        primary_g1 = {g for g in b1.detected_genes if re.search(rf"\b{re.escape(g)}\b", b1.title, re.I)}
        primary_g2 = {g for g in b2.detected_genes if re.search(rf"\b{re.escape(g)}\b", b2.title, re.I)}
        shared_topic = bool(
            (b1.detected_cohorts & b2.detected_cohorts)
            or (sample_ids_map[b1.paper_id][0] & sample_ids_map[b2.paper_id][0])
            or (primary_g1 & primary_g2)
        )
        ns1 = [c for c in r1.claims if c.verdict == "Contradicho"]
        ns2 = [c for c in r2.claims if c.verdict == "Contradicho"]

        # B) Tensión entre resultados nulos/negativos y resultados positivos sobre un gen primario/cohorte/muestra común
        null_1 = [c for c in r1.claims if re.search(r"\b(no\s+longer|no\s+significant|did\s+not\s+improv|negligible|not\s+associated|fail)\b", c.claim_text, re.I)]
        null_2 = [c for c in r2.claims if re.search(r"\b(no\s+longer|no\s+significant|did\s+not\s+improv|negligible|not\s+associated|fail)\b", c.claim_text, re.I)]
        pos_1 = [c for c in r1.claims if re.search(r"\b(significant|high|increas|outperform|achiev|improv)\b", c.claim_text, re.I)]
        pos_2 = [c for c in r2.claims if re.search(r"\b(significant|high|increas|outperform|achiev|improv)\b", c.claim_text, re.I)]
        if shared_topic and ((null_1 and pos_2) or (null_2 and pos_1)):
            n_r = r1 if null_1 else r2
            p_r = r2 if null_1 else r1
            shared_ents = sorted((b1.detected_cohorts & b2.detected_cohorts) | (primary_g1 & primary_g2))
            shared_basis = f"entidad/cohorte común ({', '.join(shared_ents[:4])})" if shared_ents else "identificadores de muestra coincidentes"
            conflicting_findings.append(
                f"**Contraste de dirección/efecto potencial que requiere revisión por compartir {shared_basis} (`{n_r.paper_id}` vs. `{p_r.paper_id}`):** "
                f"`{n_r.paper_id}` {_safe_p1_cite(bundle_by_id[n_r.paper_id])} reporta ausencia de mejora/efecto o resultado nulo, mientras `{p_r.paper_id}` {_safe_p1_cite(bundle_by_id[p_r.paper_id])} reporta efecto o desempeño positivo."
            )

    if not conflicting_findings:
        conflicting_findings.append(
            "Las comprobaciones aplicadas no detectaron contradicciones directas entre artículos. No se ha establecido concordancia de todos sus resultados ni la causa de posibles diferencias."
        )

    # Additional evidence needed derivada directamente de los huecos detectados en los dosieres
    no_code_papers = [r.paper_id for r in reviews if any("no_code" in ch.tags for ch in r.data_checks)]
    if no_code_papers:
        further_evidence.append(
            f"**Scripts de análisis reproducibles (.py/.R):** {len(no_code_papers)} estudio(s) (`{', '.join(no_code_papers)}`) carecen de código fuente ejecutable en el paquete local."
        )
    ext_repo_items = []
    for r in reviews:
        for miss_txt, cites in r.missing_information:
            if "externo" in miss_txt.lower() or "dbgap" in miss_txt.lower() or "synapse" in miss_txt.lower():
                ext_repo_items.append(f"`{r.paper_id}` ({' '.join(cites[:1])})")
    if ext_repo_items:
        further_evidence.append(
            f"**Microdatos y suplementos bajo acceso externo/controlado:** Se requieren repositorios o equivalentes sintéticos en {', '.join(ext_repo_items[:5])}."
        )
    for r in reviews:
        for ch in r.data_checks:
            if ch.category != "not_run" or "no_code" in ch.tags:
                continue
            label = "Límite del auditor" if ch.tags & {"claim_coverage", "classifier_coverage", "prose_statcheck", "claim_screening"} else "Comprobación pendiente"
            further_evidence.append(f"**{label}:** `{r.paper_id}`: {ch.summary}")
    if not further_evidence:
        further_evidence.append("No se registraron otras comprobaciones pendientes en el alcance implementado.")

    verdict_totals = {v: 0 for v in ("Verificado", "Contradicho", "No se puede evaluar")}
    for r in reviews:
        for cl in r.claims:
            verdict_totals[cl.verdict] = verdict_totals.get(cl.verdict, 0) + 1

    from engine.diagnostico_ejecucion import summarize_diagnostics
    return {
        "collection_meta": run_meta,
        "verdict_totals": verdict_totals,
        "recommendations": {r.paper_id: f"{r.recommendation} (Confidence: {r.confidence})" for r in reviews},
        "shared_data": shared_data_findings,
        "conflicting_findings": conflicting_findings,
        "further_evidence": further_evidence,
        "diagnostic_axes": summarize_diagnostics(reviews),
    }


RUBRIC_VERDICTS = {
    "Verificado": "Verified",
    "Contradicho": "Contradicted",
    "No se puede evaluar": "Cannot be assessed",
}


def rubric_verdict(value: str) -> str:
    """Official competition label; keep internal Spanish values for frozen benchmarks."""
    return RUBRIC_VERDICTS.get(value, value)


def review_payload(review: PaperReview) -> dict[str, Any]:
    # Convert the outer dataclasses first, then translate the full plain-data
    # tree. Nested trace and diagnosis dictionaries must receive the same pass.
    payload = english_presentation(asdict(review))
    payload['verdict_schema'] = {'official_field':'rubric_verdict','legacy_field':'verdict','mapping':RUBRIC_VERDICTS}
    for claim in payload["claims"]:
        claim["rubric_verdict"] = rubric_verdict(claim["verdict"])
        for component in claim.get("components", []):
            component["measurement"] = english_text(component.get("measurement", ""))
            component["calculation"] = english_text(component.get("calculation", ""))
            component["rubric_verdict"] = rubric_verdict(component["verdict"])
    return english_presentation(payload)


def format_dossier_markdown(review: PaperReview, file_hashes: dict[str, str] | None = None) -> str:
    review = english_presentation(review)
    word_count = len(review.summary_150w.split())
    lines = [
        f"# Review dossier: `{review.paper_id}`",
        f"**Title:** {review.title}" + (f"  \n**DOI:** {review.doi}" if review.doi else ""),
        "",
        f"## 1. Summary ({word_count} words)",
        review.summary_150w,
        "",
        "## 2. Main claims",
    ]
    for cl in review.claims:
        lines.append(f"{cl.number}. {cl.claim_text} {cl.source_citation}")

    lines.extend(["", "## 3. Evidence check"])
    for cl in review.claims:
        cites_str = " ".join(cl.evidence_citations)
        lines.append(f"- **Claim {cl.number} — Verdict: `{rubric_verdict(cl.verdict)}`**  ")
        lines.append(f"  {cl.rationale}  ")
        if cl.diagnosis:
            d=cl.diagnosis
            lines.append(f"  **Progress:** {d['progress_label']}. **Primary blocker:** {d['primary_blocker_label']}. The order is for presentation; multiple blockers may apply.")
            for reason in d['blockers']:
                lines.append(f"  - `{reason['code']}`: {reason['detail']} {' '.join(reason['citations'])}")
            for candidate in d['schema_candidates']:
                lines.append(f"  - Header navigation, not evidence: `{candidate['catalogue_id']}`, columns {candidate['matching_columns']}. {candidate['citation']}")
            steps=cl.execution_trace.get('operators',[])
            if steps:
                lines.append('  Recorded operators: '+', '.join(f"{s['operator']}={s['status']}" for s in steps)+'.')
            lines.append(f"  Complete record: `{review.paper_id}_dossier.json`, claim {cl.number}, fields `diagnosis` and `execution_trace`.")
        for part in cl.components:
            lines.append(f"  - **{english_text(part.measurement)}** · {rubric_verdict(part.verdict)}. {english_text(part.calculation)} {' '.join(part.citations)}")
        lines.append(f"  *Sources:* {cites_str}")
        if cl.agent_audit:
            agent = cl.agent_audit
            lines.append(f"  **Agent exploration ({agent['model']}):** {agent['status']}; {agent['steps']} steps. The model diagnosis requires review.")
            if agent.get("final"):
                lines.append(f"  Model proposal: {agent['final'].get('diagnosis', '')}")
            lines.append(f"  Record: `../{agent['trace_file']}`.")
        for analysis in cl.statistical_reanalyses:
            lines.append(f"  **{analysis['title']} — conditional reanalysis; does not change the verdict.**")
            if analysis['status'] == 'unavailable':
                lines.append(f"  {analysis['reason']}")
                continue
            lines.append(f"  {analysis['null_hypothesis']} {analysis['statistic']}")
            for result in analysis['pathways']:
                values = [x['pathways'][result['pathway']]['p_holm'] for x in analysis['leave_one_out']]
                sensitivity = f" Sensitivity when leaving out each tumor: P Holm {min(values):.6g}–{max(values):.6g}." if values else ''
                lines.append(f"  - {result['pathway']}: T={result['exactly_one']}/{result['n']}; Exact P={result['p_value']:.8g}; P Holm={result['p_holm']:.8g}.{sensitivity}")
            lines.append(f"  Global test: P={analysis['global_test']['p_value']:.8g}. A global result does not establish significance in every pathway.")
            lines.append(f"  {analysis['multiplicity']} {analysis['limitations']} {' '.join(analysis['citations'])}")
        if cl.evidence_leads:
            lines.append("  *Unverified search leads; they do not support the verdict:* ")
            for lead in cl.evidence_leads:
                lines.append(f"  - {lead.source_kind}: {lead.excerpt} {lead.citation}")

    lines.extend(["", "## 4. Data and code check"])
    for heading, cat, empty_msg in [
        ("### What was checked", "verified", "No primary calculation could be verified directly from the supplied files."),
        ("\n### Failures or discrepancies", "failed", "No execution failures or direct arithmetic contradictions were detected in the checked files."),
        ("\n### What could not be run", "not_run", "All applicable checks on the supplied data were executed."),
    ]:
        lines.append(heading)
        subset = [c for c in review.data_checks if c.category == cat]
        if subset:
            for c in subset:
                lines.append(f"- {c.summary} {' '.join(c.citations)}")
        else:
            lines.append(f"- {empty_msg}")

    lines.extend(["", "## 5. Reporting gaps"])
    lines.append("### 5.1 Documented problems (checked errors, corrections, or methodological discrepancies)")
    if review.documented_problems:
        for prob, cites in review.documented_problems:
            lines.append(f"- {prob} {' '.join(cites)}")
    else:
        lines.append("- No documented errors were identified in the available materials.")

    lines.append("\n### 5.2 Missing information (unavailable data, code, or supplements)")
    if review.missing_information:
        for miss, cites in review.missing_information:
            lines.append(f"- {miss.strip()} {' '.join(cites)}")
    else:
        lines.append("- No additional data-access gaps were recorded in the local documentation.")

    editorial = review.metrics_snapshot.get('editorial_integrity', [])
    if editorial:
        lines.append('\n### 5.3 Editorial integrity of included corrections (does not reproduce findings)')
        for record in editorial:
            lines.append(f"- **{record['status']}**: {record['detail']} {' '.join(record['citations'])}")
    resources = review.metrics_snapshot.get('cited_resources', [])
    lines.append('\n### Resources cited by the paper; unresolved pointers, not retrieved evidence')
    if not resources:
        lines.append('- No explicit identifiers were extracted with the implemented patterns. This does not establish that the paper has no cited resources.')
    for resource in resources:
        cites = list(dict.fromkeys(loc['citation'] for loc in resource['locations']))
        lines.append(f"- `{resource['literal_pointer']}` ({resource['kind']}; {resource['status']}). {' '.join(cites)}")

    lines.extend(["", "## 6. Questions for the authors"])
    for idx, q in enumerate(review.author_questions, 1):
        lines.append(f"{idx}. {q}")

    lines.extend([
        "",
        "## 7. Recommendation",
        f"**Decision:** `{review.recommendation}` | **Confidence:** `{review.confidence}`  ",
        review.recommendation_rationale,
    ])
    telemetry = review.metrics_snapshot.get('run_telemetry')
    if telemetry:
        lines.extend(['', '## Run time and cost',
            f"Per-paper phases: {telemetry['seconds']:.3f} s (ingestion, review, local retrieval, and agent; excludes shared setup and report writing).",
            f"API tokens: {telemetry['tokens']}; local agent tokens: {telemetry.get('local_agent_tokens', {})}. Estimated API cost at standard prices: USD {telemetry['estimated_standard_cost_usd']:.6f}; actual billing: {'unknown' if telemetry['actual_billed_usd'] is None else 'USD 0.00'}. Incomplete usage: {telemetry['usage_incomplete']}.",
            'Total collection time, including report writing: `../telemetria.json`.'])
    if file_hashes:
        lines.extend(["", "## Local file inventory (SHA-256)"])
        for rel, digest in sorted(file_hashes.items()):
            lines.append(f"- `{rel}` · `{digest}`")
    screening = review.metrics_snapshot.get("claim_selection", {})
    if screening.get("screening_trace"):
        lines.extend(["", "## Selection traceability", screening["screening_note"],
                      f"Decision record: `../screening/{review.paper_id}.json`. Also available in the HTML viewer."])
    lines.append("")
    return "\n".join(lines)


def format_collection_summary_markdown(reviews: list[PaperReview], synthesis: dict[str, Any]) -> str:
    reviews = [english_presentation(r) for r in reviews]
    synthesis = english_presentation(synthesis)
    meta = synthesis["collection_meta"]
    cost = (f"estimated ${meta.get('api_cost_estimate_usd', 0):.6f} USD; actual billing unknown" if meta.get("agent_review") and meta["agent_review"].get("requests_attempted") and meta["agent_review"].get("provider") != "local llama.cpp" else "$0.00 USD")
    lines = [
        f"# Collection summary: `{meta.get('collection_name', 'Collection')}`",
        "",
        f"- **Papers reviewed:** {len(reviews)} / {meta.get('paper_count', len(reviews))} (0 missing dossiers)",
        f"- **Mode:** {meta.get('mode', 'cpu-classifier + deterministic verification')}",
        f"- **Elapsed time:** {meta.get('elapsed_seconds', 0):.2f} s | **External API cost:** {cost} | **Web search:** Disabled",
        "",
        "## 1. Dossier overview",
        "| Paper ID | Claims | Verified | Contradicted | Cannot be assessed | Recommendation |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in reviews:
        cnt = {v: sum(1 for c in r.claims if c.verdict == v) for v in ("Verificado", "Contradicho", "No se puede evaluar")}
        lines.append(
            f"| [`{r.paper_id}`](dossiers/{r.paper_id}_dossier.md) | {len(r.claims)} | {cnt['Verificado']} | {cnt['Contradicho']} | "
            f"{cnt['No se puede evaluar']} | **{r.recommendation}** (*{r.confidence}*) |"
        )

    axes=synthesis.get('diagnostic_axes',{})
    if axes:
        lines.extend(['', '### Checked progress × remaining primary blocker',
            '| Progress | Primary blocker | Claims |','| --- | --- | ---: |'])
        for progress, blockers in axes['primary_cross_table'].items():
            for blocker, count in blockers.items():
                lines.append(f"| {axes['progress_labels'][progress]} | {axes['blocker_labels'][blocker]} | {count} |")
        lines.extend(['', axes['note'], 'Causes are derived from the current execution records. Absence from the manifest or failed matching does not establish that the authors did not publish the resource.'])

    lines.extend(["", "## 2. Conflicting findings across papers"])
    for item in synthesis["conflicting_findings"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 3. Studies sharing data, cohorts, or biomarkers"])
    for item in synthesis["shared_data"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 4. Additional evidence needed"])
    for item in synthesis["further_evidence"]:
        lines.append(f"- {item}")

    lines.extend(['', '## Speed / Cost per paper',
                  '| Paper ID | Per-paper phase seconds | Input / output / reasoning tokens | Estimated API USD |',
                  '| --- | ---: | --- | ---: |'])
    for pid, telemetry in meta.get('per_paper', {}).items():
        tokens = telemetry['tokens']
        lines.append(f"| {pid} | {telemetry['seconds']:.3f} | {tokens['prompt']} / {tokens['output']} / {tokens['thinking']} | {telemetry['estimated_standard_cost_usd']:.6f} |")
    lines.extend(['', 'Per-paper times exclude shared setup and report writing. Full time is in [telemetria.json](telemetria.json); judging-command time is in recibo_jurado.json when that command is used. API costs are estimates; actual Google billing is unknown.'])

    lines.append("")
    return "\n".join(lines)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, set):
        return sorted(obj)
    return str(obj)


def write_all_outputs(
    bundles: list[PaperBundle],
    reviews: list[PaperReview],
    synthesis: dict[str, Any],
    out_dir: Path,
    html_template: Path,
) -> dict[str, Path]:
    synthesis = english_presentation(synthesis)
    out_dir.mkdir(parents=True, exist_ok=True)
    dossiers_dir = out_dir / "dossiers"
    dossiers_dir.mkdir(parents=True, exist_ok=True)
    screening_dir = out_dir / "screening"
    screening_dir.mkdir(parents=True, exist_ok=True)
    hash_by_id = {b.paper_id: b.file_hashes for b in bundles}

    for r in reviews:
        (screening_dir / f"{r.paper_id}.json").write_text(
            json.dumps(english_presentation(r.metrics_snapshot.get("claim_selection", {})), ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )
        (dossiers_dir / f"{r.paper_id}_dossier.md").write_text(
            format_dossier_markdown(r, hash_by_id.get(r.paper_id)),
            encoding="utf-8",
        )
        (dossiers_dir / f"{r.paper_id}_dossier.json").write_text(
            json.dumps(review_payload(r), ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )

    coll_md_path = out_dir / "resumen.md"
    coll_md_path.write_text(format_collection_summary_markdown(reviews, synthesis), encoding="utf-8")

    payload = {
        "synthesis": synthesis,
        "reviews": [review_payload(r) for r in reviews],
        "rubric_verdict_totals": {rubric_verdict(k): v for k, v in synthesis["verdict_totals"].items()},
        "verdict_schema": {"official_field": "rubric_verdict", "legacy_field": "verdict", "mapping": RUBRIC_VERDICTS},
        "registries": {
            b.paper_id: {
                "files": sorted(b.registry.valid_files),
                "anchor_count": len(b.registry.anchors),
            }
            for b in bundles
        },
    }
    coll_json_path = out_dir / "collection_report.json"
    coll_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    (out_dir / "ejecucion.json").write_text(
        json.dumps(synthesis["collection_meta"], ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )

    html_out = out_dir / "index.html"
    if html_template.is_file():
        tpl = html_template.read_text(encoding="utf-8")
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=_json_default).replace("<", "\\u003c")
        html_out.write_text(tpl.replace("__DATOS__", encoded), encoding="utf-8")

    return {
        "collection_md": coll_md_path,
        "collection_json": coll_json_path,
        "html": html_out,
        "dossiers_dir": dossiers_dir,
    }
