#!/usr/bin/env python3
"""Deslinde Final · Sistema reproducible offline de revisión científica y verificación computacional."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
from importlib.util import find_spec
import json
import os
import platform
import sys
import time
import webbrowser
from pathlib import Path

from motor.rutas import RAIZ, RECUPERACION

from motor.ia.clasificador import ScientificSentenceClassifier, ollama_ready
from motor.coleccion import synthesize_collection, write_all_outputs
from motor.ingesta import ingest_collection
from motor.verificador import review_paper
from motor.verificacion.exclusividad_exacta import attach_exact_analyses
from motor.recursos_citados import discover_resources


def execution_provenance() -> dict:
    """Identify the actual local engine, model and dependency versions per run."""
    root = RAIZ
    files = sorted((root / "motor").rglob("*.py")) + [root / name for name in
            ("ejecutar_jurado.py", "deslinde.py", "herramientas/iniciar_qwen_vl_8b.py", "plantillas/informe.html",
             "modelos/clasificador/modelo_oraciones.npz", "modelos/clasificador/modelo_oraciones.json", "requirements.txt")]
    dependencies = {}
    for name in ("numpy", "scipy", "pandas", "openpyxl", "xlrd", "rdata", "pdfplumber", "reportlab", "onnxruntime", "tokenizers"):
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = "not installed"
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependencies,
        "engine_sha256": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()},
    }


def run_collection_audit(
    collection_path: Path,
    out_dir: Path,
    ollama_model: str | None = None,
    require_ollama: bool = False,
    evidence_retriever: str | None = None,
    agent_config: dict | None = None,
) -> tuple[dict, dict[str, Path]]:
    t0 = time.monotonic()
    provenance = execution_provenance()
    classifier = ScientificSentenceClassifier()

    active_ollama: str | None = None
    if ollama_model:
        if ollama_ready(ollama_model):
            active_ollama = ollama_model
        elif require_ollama:
            raise RuntimeError(f"Ollama local no tiene disponible el modelo '{ollama_model}' en 127.0.0.1:11434.")

    bundles, meta = ingest_collection(collection_path)
    ingestion_seconds = round(time.monotonic() - t0, 3)
    reviews = []
    modes_used: dict[str, str] = {}
    review_seconds: dict[str, float] = {}
    for b in bundles:
        paper_started = time.monotonic()
        rev, mode = review_paper(b, classifier, active_ollama)
        attach_exact_analyses(b, rev)
        reviews.append(rev)
        modes_used[b.paper_id] = mode
        review_seconds[b.paper_id] = round(time.monotonic() - paper_started, 3)

    retrieval_meta = None
    if evidence_retriever:
        from motor.ia.pistas_evidencia import add_evidence_leads
        retrieval_meta = add_evidence_leads(bundles, reviews, evidence_retriever)

    agent_meta = None
    agent_status = "disabled"
    local_agent = agent_config is not None and agent_config.get('provider') == 'qwen'
    if agent_config is not None and not local_agent and not os.environ.get('GEMINI_API_KEY', '').strip():
        agent_status = "skipped_missing_key"
    elif agent_config is not None:
        from motor.ia.agente_gemini import run_agent_reviews
        agent_meta = run_agent_reviews(bundles, reviews, out_dir, **agent_config)
        agent_status = agent_meta["status"]
        from motor.verificador import decide_recommendation
        for review in reviews:
            review.recommendation, review.confidence, review.recommendation_rationale = decide_recommendation(
                review.claims, review.data_checks, review.documented_problems)

    resources = discover_resources(bundles)
    from motor.diagnostico_ejecucion import attach_diagnostics
    for bundle, review in zip(bundles, reviews):
        started_diagnostics = time.monotonic()
        attach_diagnostics(bundle, review)
        review_seconds[review.paper_id] += time.monotonic() - started_diagnostics
    resources_by_id = {p['paper_id']: p['resources'] for p in resources['papers']}
    per_paper = {}
    for review in reviews:
        pid = review.paper_id
        usage = (agent_meta or {}).get('per_paper', {}).get(pid, {})
        phases = {'ingestion_seconds':meta.get('per_paper_ingestion_seconds', {}).get(pid,0),
                  'review_seconds':review_seconds[pid],
                  'retrieval_seconds':(retrieval_meta or {}).get('per_paper_seconds', {}).get(pid,0),
                  'agent_seconds':usage.get('seconds',0)}
        telemetry = {**phases, 'seconds':round(sum(phases.values()),6),
            'requests_attempted':usage.get('requests_attempted',0),
            'tokens':usage.get('tokens',{'prompt':0,'output':0,'thinking':0}) if not local_agent else {'prompt':0,'output':0,'thinking':0},
            'local_agent_tokens':usage.get('tokens',{}) if local_agent else {},
            'estimated_standard_cost_usd':round(usage.get('estimated_standard_cost_usd',0),8),
            'actual_billed_usd':None if usage.get('requests_attempted') and not local_agent else 0.0,
            'usage_incomplete':usage.get('usage_incomplete',False),
            'timing_scope':'Measured ingestion, review, retrieval and agent phases; excludes shared setup and report serialization.'}
        per_paper[pid] = telemetry
        review.metrics_snapshot['run_telemetry'] = telemetry
        review.metrics_snapshot['cited_resources'] = resources_by_id.get(pid,[])
    elapsed = round(time.monotonic() - t0, 2)
    meta.update({
        "elapsed_seconds": elapsed,
        "api_cost_usd": None if agent_meta and agent_meta["requests_attempted"] and not local_agent else 0.0,
        "api_cost_estimate_usd": agent_meta["estimated_standard_cost_usd"] if agent_meta else 0.0,
        "api_cost_note": "Standard token-rate estimate; actual billing unknown." if agent_meta and agent_meta["requests_attempted"] and not local_agent else "No external API calls.",
        "agent_review": agent_meta,
        "agent_status": agent_status,
        "classifier_activity": {"model":classifier.meta.get('model_type','trained scientific sentence classifier'),
                                "architecture":classifier.arch,"device":"CPU","provider":"local NumPy",
                                "inference_calls":classifier.inference_calls,"used":classifier.inference_calls>0},
        "per_paper": per_paper,
        "web_search": "disabled",
        "mode": (f"cpu-classifier + {active_ollama}" if active_ollama else "cpu-classifier + deterministic statistical verification") + (f" + retrieval ({evidence_retriever})" if evidence_retriever else "") + (f" + {agent_meta['provider']} agent ({agent_meta['model_requested']}; {agent_status})" if agent_meta else ""),
        "per_paper_modes": modes_used,
        "ingestion_and_model_seconds": ingestion_seconds,
        "per_paper_review_seconds": review_seconds,
        "timing_scope": "elapsed_seconds excludes report serialization; per_paper_review_seconds excludes ingestion and optional retrieval",
        "provenance": provenance,
        "engine_unchanged_during_run": provenance["engine_sha256"] == execution_provenance()["engine_sha256"],
        "evidence_retrieval": retrieval_meta,
    })

    synthesis = synthesize_collection(bundles, reviews, meta)
    template = RAIZ / "plantillas" / "informe.html"
    writing_started = time.monotonic()
    paths = write_all_outputs(bundles, reviews, synthesis, out_dir, template)
    (out_dir / "recursos_citados.json").write_text(
        json.dumps(resources, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta['report_writing_seconds'] = round(time.monotonic()-writing_started,6)
    meta['total_seconds_including_reports'] = round(time.monotonic()-t0,6)
    meta['total_timing_scope'] = 'Function entry through report serialization; excludes module imports and writing this telemetry receipt.'
    # This generated receipt is authoritative for timing through serialization.
    (out_dir/'telemetria.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    return {"meta": meta, "synthesis": synthesis, "reviews": reviews}, paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deslinde Final: revisa colecciones científicas offline, recalcula datos/código y emite dosieres con trazabilidad verificada."
    )
    parser.add_argument("--coleccion", type=Path, help="Carpeta con artículos científicos o carpeta de un estudio individual.")
    parser.add_argument("--salida", type=Path, default=RAIZ / "output", help="Directorio de salida para dosieres e informe.")
    parser.add_argument("--modelo", default=None, help="Modelo opcional en Ollama local (ej. qwen2.5:1.5b) para filtrar oraciones.")
    parser.add_argument("--ia", action="store_true", help="Exigir que Ollama local esté activo con --modelo.")
    parser.add_argument("--sin-ia", action="store_true", help="Usar únicamente el clasificador ligero en CPU + verificador determinista.")
    parser.add_argument("--json", action="store_true", help="Imprimir resumen JSON por stdout.")
    parser.add_argument("--agente", choices=["auto", "none", "gemini"], default="auto", help="Auto activa Gemini solo con GEMINI_API_KEY; sin clave conserva el modo local.")
    parser.add_argument("--gemini-modelo", default=None, help="Modelo Gemini; por defecto GEMINI_MODEL o gemini-3-flash-preview.")
    parser.add_argument("--agente-max-reclamos", type=int, default=5)
    parser.add_argument("--agente-max-pasos", type=int, default=4)
    parser.add_argument("--agente-max-llamadas", type=int, default=12)
    parser.add_argument("--agente-presupuesto-usd", type=float, default=1.0, help="Límite local por tarifa estimada; no configura facturación.")
    parser.add_argument("--agente-reclamo", action="append", default=[], help="ID exacto paper_id:numero; repetible, para un piloto fijo.")
    parser.add_argument("--recuperador", choices=["auto", "none", "bm25", "minilm", "crossencoder", "hybrid", "qasper"], default="auto",
                        help="Pistas locales sin modificar veredictos. Auto usa QASPER solo con validación aprobada; si no, crossencoder instalado o BM25. None desactiva.")
    args = parser.parse_args()

    if args.coleccion:
        model_opt = None if args.sin_ia else args.modelo
        if args.ia and not model_opt:
            parser.error("--ia requiere indicar --modelo (ej. --modelo qwen2.5:1.5b).")
        agent_config = None
        if args.agente == "gemini" or (args.agente == "auto" and not args.sin_ia and os.environ.get('GEMINI_API_KEY','').strip()):
            if args.sin_ia and args.agente == 'gemini':
                parser.error("--sin-ia y --agente gemini son opciones incompatibles.")
            if not 1 <= args.agente_max_reclamos <= 1000 or not 1 <= args.agente_max_pasos <= 8:
                parser.error("Usa entre 1 y 1000 reclamos y entre 1 y 8 pasos por reclamo.")
            agent_config=dict(model=args.gemini_modelo,max_claims=args.agente_max_reclamos,
                              max_steps=args.agente_max_pasos,max_calls=args.agente_max_llamadas,
                              max_estimated_usd=args.agente_presupuesto_usd,claim_ids=args.agente_reclamo)
        retriever = args.recuperador
        if retriever == "auto":
            folder = RECUPERACION / "crossencoder"
            retriever = "crossencoder" if (folder / "model.onnx").is_file() and (folder / "tokenizer.json").is_file() and find_spec("onnxruntime") and find_spec("tokenizers") else "bm25"
            if retriever == "crossencoder":
                from motor.ia.lector_adaptado import approved_default
                if approved_default():
                    retriever = "qasper"
        if retriever == "none":
            retriever = None
        result, paths = run_collection_audit(args.coleccion, args.salida, model_opt, require_ollama=args.ia, evidence_retriever=retriever, agent_config=agent_config)
        if args.json:
            print(json.dumps(result["meta"], ensure_ascii=False, indent=2))
        else:
            print(f"Revisión completada en {result['meta']['total_seconds_including_reports']:.3f} s ({result['meta']['paper_count']} artículos).")
            for pid, t in result['meta']['per_paper'].items():
                print(f"{pid}: {t['seconds']:.3f} s de fases propias; tokens {t['tokens']}; API estimada USD {t['estimated_standard_cost_usd']:.6f}.")
            print(f"Resumen: {paths['collection_md'].resolve()}")
            print(f"Visor HTML: {paths['html'].resolve()}")
        return

    default_html = args.salida / "index.html"
    if default_html.is_file():
        print(f"Visor existente: {default_html.resolve()}")
        webbrowser.open(default_html.as_uri())
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Error en Deslinde Final: {exc}")
