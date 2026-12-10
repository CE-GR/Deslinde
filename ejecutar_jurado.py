#!/usr/bin/env python3
"""Single-command judging entry point; local by default, Gemini when configured."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description="Deslinde: local scientific review with frozen weights and official verdict labels.")
    parser.add_argument('--input', dest='entrada', metavar='PATH', type=Path, required=True, help="A paper or collection folder in the competition format.")
    parser.add_argument('--output', dest='salida', metavar='PATH', type=Path, default=Path("output/jurado"))
    parser.add_argument('--retriever', dest='pistas', choices=["none", "bm25", "minilm", "crossencoder"], default="crossencoder", help="Local retrieval for unresolved claims; does not decide verdicts. Defaults to Cross-Encoder.")
    parser.add_argument('--agent', dest='agente', choices=['auto','none','gemini','qwen'], default='auto', help='Auto uses Gemini only when GEMINI_API_KEY is set. None selects local mode.')
    parser.add_argument('--gemini-model', dest='gemini_modelo', metavar='MODEL', default=None)
    parser.add_argument('--agent-max-claims', dest='agente_max_reclamos', metavar='N', type=int, default=5)
    parser.add_argument('--agent-max-calls', dest='agente_max_llamadas', metavar='N', type=int, default=12)
    parser.add_argument('--agent-budget-usd', dest='agente_presupuesto_usd', metavar='USD', type=float, default=1.0)
    legacy_flags = {
        "--entrada":"--input", "--salida":"--output", "--pistas":"--retriever",
        "--agente":"--agent", "--gemini-modelo":"--gemini-model",
        "--agente-max-reclamos":"--agent-max-claims", "--agente-max-llamadas":"--agent-max-calls",
        "--agente-presupuesto-usd":"--agent-budget-usd",
    }
    normalized = []
    for token in sys.argv[1:]:
        flag, sep, value = token.partition("=")
        normalized.append(legacy_flags.get(flag, flag) + (sep + value if sep else ""))
    args = parser.parse_args(normalized)
    if not 1 <= args.agente_max_reclamos <= 1000 or args.agente_max_llamadas < 1 or args.agente_presupuesto_usd <= 0:
        parser.error('Claim, call, and budget limits must be positive; maximum 1,000 claims.')
    root = Path(__file__).resolve().parent
    if not args.entrada.is_dir():
        parser.error("--input must be an existing directory.")
    incoming, outgoing = args.entrada.resolve(), args.salida.resolve()
    if outgoing == incoming or incoming in outgoing.parents or outgoing in incoming.parents:
        parser.error("The output directory must be separate from the input directory.")
    if outgoing.exists() and any(outgoing.iterdir()):
        parser.error("The output contains files; use a new directory to preserve each run.")
    classifier_dir = root / "modelos" / "clasificador"
    lock_path = classifier_dir / "modelo_jurado.sha256.json"
    if not lock_path.is_file():
        parser.error("Missing modelo_jurado.sha256.json; download the complete package.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for name in ("modelo_oraciones.json", "modelo_oraciones.npz"):
        path = classifier_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != lock.get(name):
            parser.error(f"Missing or modified model: {name}. Restore the weights from this release.")
    if args.pistas in ('minilm','crossencoder'):
        from importlib.util import find_spec
        if not find_spec('onnxruntime') or not find_spec('tokenizers'):
            parser.error('The retriever requires requirements-recuperador.txt; use --retriever bm25 for lightweight mode.')
        model_dir=root/'modelos/recuperacion'/args.pistas
        manifest_path=root/'modelos/recuperacion/manifest.json'
        if not manifest_path.is_file():parser.error('The local model manifest is missing.')
        manifest=json.loads(manifest_path.read_text())
        for name in ('model.onnx','tokenizer.json'):
            path=model_dir/name
            suffix=f'modelos/recuperacion/{args.pistas}/{name}'
            expected=[entry['sha256'] for entry in manifest['files'] if entry['file']==suffix]
            if len(expected)!=1 or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected[0]:
                parser.error(f'Missing or modified local model: {suffix}.')
    print('AI classifier: trained logistic regression, NumPy inference on CPU.',flush=True)
    model_names={'minilm':'sentence-transformers/all-MiniLM-L6-v2','crossencoder':'cross-encoder/ms-marco-MiniLM-L6-v2'}
    if args.pistas in model_names:
        print(f'AI retriever: {model_names[args.pistas]} · local ONNX on CPU.',flush=True)
    else:
        print(f'Retrieval: {args.pistas}; no neural retrieval model.',flush=True)
    print('Qwen: '+('requested; compatibility will be checked before loading the model.' if args.agente=='qwen' else 'not requested.'),flush=True)
    requested_agent=args.agente=='gemini' or (args.agente=='auto' and bool(os.environ.get('GEMINI_API_KEY','').strip()))
    print('Gemini: '+('requested; each attempt will be recorded.' if requested_agent and os.environ.get('GEMINI_API_KEY','').strip()
                       else 'no key: continuing locally.' if requested_agent else 'disabled.'),flush=True)
    print("Deslinde: loading weights and reviewing local files…", flush=True)
    started = time.monotonic()
    from motor.revision import run_collection_audit
    use_agent = args.agente == 'gemini' or (args.agente == 'auto' and bool(os.environ.get('GEMINI_API_KEY','').strip()))
    config = dict(model=args.gemini_modelo,max_claims=args.agente_max_reclamos,max_calls=args.agente_max_llamadas,
                  max_estimated_usd=args.agente_presupuesto_usd) if use_agent else None
    if args.agente == 'qwen':
        config = dict(provider='qwen',max_claims=args.agente_max_reclamos,max_calls=args.agente_max_llamadas,manage_qwen_server=True)
    result, paths = run_collection_audit(incoming, outgoing, evidence_retriever=None if args.pistas == "none" else args.pistas, agent_config=config)
    counts = result["synthesis"]["verdict_totals"]
    wall = round(time.monotonic()-started, 3)
    receipt = {
        "entrypoint": Path(sys.argv[0]).name, "retriever": args.pistas,
        "wall_seconds_including_imports_and_report_writing": wall,
        "api_cost_usd": result['meta']['api_cost_usd'],
        "api_cost_estimate_usd": result['meta']['api_cost_estimate_usd'],
        "api_provider": 'Google Gemini API' if result['meta']['agent_review'] and result['meta']['agent_review']['requests_attempted'] and args.agente!='qwen' else None,
        "agent_status": result['meta']['agent_status'],
        "models": {'classifier':result['meta']['classifier_activity'],
                   'retrieval':(result['meta']['evidence_retrieval'] or {}).get('neural_inference',{}),
                   'gemini':{'status':result['meta']['agent_status'] if args.agente!='qwen' else 'disabled','requests_attempted':sum(t['requests_attempted'] for t in result['meta']['per_paper'].values()) if args.agente!='qwen' else 0},
                   'qwen':({'status':result['meta']['agent_status'], **result['meta']['agent_review']} if args.agente=='qwen' else {'status':'not_requested','requests_attempted':0})},
        "per_paper": result['meta']['per_paper'],
        "cost_scope": "External API charges only; local electricity and hardware are not priced.",
        "model_hashes": lock,
        "report_sha256": hashlib.sha256(paths["collection_json"].read_bytes()).hexdigest(),
        "paper_count": len(result["reviews"]),
        "whole_claims": sum(counts.values()),
        "verdicts": {"Verified": counts.get("Verificado",0), "Contradicted": counts.get("Contradicho",0), "Cannot be assessed": counts.get("No se puede evaluar",0)},
    }
    (outgoing/"recibo_jurado.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt["verdicts"], ensure_ascii=False), flush=True)
    print(f"AI classifier: {receipt['models']['classifier']['inference_calls']} actual inferences.")
    for model in receipt['models']['retrieval'].values():
        print(f"{model['model']}: {model['onnx_batches']} ONNX batches, {model['sequences_scored']} sequences, {model['input_tokens']} local tokens; {model['inference_seconds']:.3f} s of inference.")
    if args.agente=='qwen':
        q=receipt['models']['qwen']
        print(f"Qwen: {q['requests_attempted']} local calls; tokens {q['tokens']}; {q['claims_attempted']} claims processed; {q['claims_with_verdict_change']} verdict changes. Status: {q['status']}.",flush=True)
    for pid, t in receipt['per_paper'].items():
        print(f"{pid}: {t['seconds']:.3f} s of per-paper phases; API tokens {t['tokens']}; Estimated API cost USD {t['estimated_standard_cost_usd']:.6f}.")
    print(f"Total time: {wall:.3f} s. Estimated API cost: USD {receipt['api_cost_estimate_usd']:.6f}.\nViewer: {paths['html']}\nSummary: {paths['collection_md']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        from motor.english import english_text
        sys.exit(f"Deslinde error: {english_text(str(exc))}")
