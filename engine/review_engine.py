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

from engine.paths import RAIZ, RECUPERACION

from engine.ai.sentence_classifier import ScientificSentenceClassifier, ollama_ready
from engine.collection import synthesize_collection, write_all_outputs
from engine.ingestion import ingest_collection
from engine.verifier import review_paper
from engine.verification.exact_exclusivity import attach_exact_analyses
from engine.cited_resources import discover_resources


def execution_provenance() -> dict:
    """Identify the actual local engine, model and dependency versions per run."""
    root = RAIZ
    files = sorted((root / "engine").rglob("*.py")) + [root / name for name in
            ("review.py", "deslinde_cli.py", "tools/start_qwen_vl_8b.py", "templates/review_report.html",
             "models/classifier/sentence_classifier.npz", "models/classifier/sentence_classifier.json", "requirements.txt")]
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
        from engine.ai.evidence_leads import add_evidence_leads
        retrieval_meta = add_evidence_leads(bundles, reviews, evidence_retriever)

    agent_meta = None
    agent_status = "disabled"
    local_agent = agent_config is not None and agent_config.get('provider') == 'qwen'
    if agent_config is not None and not local_agent and not os.environ.get('GEMINI_API_KEY', '').strip():
        agent_status = "skipped_missing_key"
    elif agent_config is not None:
        from engine.ai.gemini_agent import run_agent_reviews
        agent_meta = run_agent_reviews(bundles, reviews, out_dir, **agent_config)
        agent_status = agent_meta["status"]
        from engine.verifier import decide_recommendation
        for review in reviews:
            review.recommendation, review.confidence, review.recommendation_rationale = decide_recommendation(
                review.claims, review.data_checks, review.documented_problems)

    resources = discover_resources(bundles)
    from engine.run_diagnostics import attach_diagnostics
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
    template = RAIZ / "templates" / "review_report.html"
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
        description="Deslinde: review scientific collections offline, recalculate results, and produce traceable dossiers."
    )
    parser.add_argument('--collection', dest='coleccion', metavar='PATH', type=Path, help="A collection directory or an individual paper folder.")
    parser.add_argument('--output', dest='salida', metavar='PATH', type=Path, default=RAIZ / "output", help="Output directory for dossiers and reports.")
    parser.add_argument('--model', dest='modelo', metavar='MODEL', default=None, help="Optional local Ollama model (e.g. qwen2.5:1.5b) for sentence selection.")
    parser.add_argument('--require-ollama', dest='ia', action="store_true", help="Require local Ollama to be running with --model.")
    parser.add_argument('--no-llm', dest='sin_ia', action="store_true", help="Use the lightweight CPU classifier and deterministic verifier without an LLM.")
    parser.add_argument("--json", action="store_true", help="Print the JSON summary to stdout.")
    parser.add_argument('--agent', dest='agente', choices=["auto", "none", "gemini"], default="auto", help="Auto enables Gemini only with GEMINI_API_KEY; otherwise stays local.")
    parser.add_argument('--gemini-model', dest='gemini_modelo', metavar='MODEL', default=None, help="Gemini model; defaults to GEMINI_MODEL or gemini-3-flash-preview.")
    parser.add_argument('--agent-max-claims', dest='agente_max_reclamos', metavar='N', type=int, default=5)
    parser.add_argument('--agent-max-steps', dest='agente_max_pasos', metavar='N', type=int, default=4)
    parser.add_argument('--agent-max-calls', dest='agente_max_llamadas', metavar='N', type=int, default=12)
    parser.add_argument('--agent-budget-usd', dest='agente_presupuesto_usd', metavar='USD', type=float, default=1.0, help="Local limit based on estimated prices; does not configure provider billing.")
    parser.add_argument('--agent-claim', dest='agente_reclamo', metavar='PAPER_ID:NUMBER', action="append", default=[], help="Exact paper_id:number; repeatable for a fixed pilot.")
    parser.add_argument('--retriever', dest='recuperador', choices=["auto", "none", "bm25", "minilm", "crossencoder", "hybrid", "qasper"], default="auto",
                        help="Local leads without changing verdicts. Auto uses QASPER only after approval; otherwise the installed Cross-Encoder or BM25. None disables retrieval.")
    legacy_flags = {
        "--coleccion":"--collection", "--salida":"--output", "--modelo":"--model",
        "--ia":"--require-ollama", "--sin-ia":"--no-llm", "--agente":"--agent",
        "--gemini-modelo":"--gemini-model", "--agente-max-reclamos":"--agent-max-claims",
        "--agente-max-pasos":"--agent-max-steps", "--agente-max-llamadas":"--agent-max-calls",
        "--agente-presupuesto-usd":"--agent-budget-usd", "--agente-reclamo":"--agent-claim",
        "--recuperador":"--retriever",
    }
    normalized = []
    for token in sys.argv[1:]:
        flag, sep, value = token.partition("=")
        normalized.append(legacy_flags.get(flag, flag) + (sep + value if sep else ""))
    args = parser.parse_args(normalized)

    if args.coleccion:
        model_opt = None if args.sin_ia else args.modelo
        if args.ia and not model_opt:
            parser.error("--require-ollama requires --model (e.g. --model qwen2.5:1.5b).")
        agent_config = None
        if args.agente == "gemini" or (args.agente == "auto" and not args.sin_ia and os.environ.get('GEMINI_API_KEY','').strip()):
            if args.sin_ia and args.agente == 'gemini':
                parser.error("--no-llm and --agent gemini are incompatible.")
            if not 1 <= args.agente_max_reclamos <= 1000 or not 1 <= args.agente_max_pasos <= 8:
                parser.error("Use 1–1,000 claims and 1–8 steps per claim.")
            agent_config=dict(model=args.gemini_modelo,max_claims=args.agente_max_reclamos,
                              max_steps=args.agente_max_pasos,max_calls=args.agente_max_llamadas,
                              max_estimated_usd=args.agente_presupuesto_usd,claim_ids=args.agente_reclamo)
        retriever = args.recuperador
        if retriever == "auto":
            folder = RECUPERACION / "crossencoder"
            retriever = "crossencoder" if (folder / "model.onnx").is_file() and (folder / "tokenizer.json").is_file() and find_spec("onnxruntime") and find_spec("tokenizers") else "bm25"
            if retriever == "crossencoder":
                from engine.ai.adapted_reader import approved_default
                if approved_default():
                    retriever = "qasper"
        if retriever == "none":
            retriever = None
        result, paths = run_collection_audit(args.coleccion, args.salida, model_opt, require_ollama=args.ia, evidence_retriever=retriever, agent_config=agent_config)
        if args.json:
            print(json.dumps(result["meta"], ensure_ascii=False, indent=2))
        else:
            print(f"Review completed in {result['meta']['total_seconds_including_reports']:.3f} s ({result['meta']['paper_count']} papers).")
            for pid, t in result['meta']['per_paper'].items():
                print(f"{pid}: {t['seconds']:.3f} s of per-paper phases; tokens {t['tokens']}; Estimated API cost USD {t['estimated_standard_cost_usd']:.6f}.")
            print(f"Summary: {paths['collection_md'].resolve()}")
            print(f"HTML viewer: {paths['html'].resolve()}")
        return

    default_html = args.salida / "index.html"
    if default_html.is_file():
        print(f"Existing viewer: {default_html.resolve()}")
        webbrowser.open(default_html.as_uri())
    else:
        parser.print_help()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from engine.english import english_text
        sys.exit(f"Deslinde error: {english_text(str(exc))}")
