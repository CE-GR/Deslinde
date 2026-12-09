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
    parser = argparse.ArgumentParser(description="Deslinde: auditoría local con pesos congelados y etiquetas oficiales.")
    parser.add_argument("--entrada", type=Path, required=True, help="Una carpeta de artículo o colección en el formato del concurso.")
    parser.add_argument("--salida", type=Path, default=Path("output/jurado"))
    parser.add_argument("--pistas", choices=["none", "bm25", "minilm", "crossencoder"], default="crossencoder", help="Recuperación local para pendientes; no decide veredictos. Esta instalación usa Cross-Encoder por defecto.")
    parser.add_argument('--agente', choices=['auto','none','gemini','qwen'], default='auto', help='Auto usa Gemini solo si GEMINI_API_KEY está definida. None fuerza modo local.')
    parser.add_argument('--gemini-modelo', default=None)
    parser.add_argument('--agente-max-reclamos', type=int, default=5)
    parser.add_argument('--agente-max-llamadas', type=int, default=12)
    parser.add_argument('--agente-presupuesto-usd', type=float, default=1.0)
    args = parser.parse_args()
    if not 1 <= args.agente_max_reclamos <= 1000 or args.agente_max_llamadas < 1 or args.agente_presupuesto_usd <= 0:
        parser.error('Los límites de reclamos, llamadas y presupuesto deben ser positivos; máximo 1000 reclamos.')
    root = Path(__file__).resolve().parent
    if not args.entrada.is_dir():
        parser.error("--entrada debe ser una carpeta existente.")
    incoming, outgoing = args.entrada.resolve(), args.salida.resolve()
    if outgoing == incoming or incoming in outgoing.parents or outgoing in incoming.parents:
        parser.error("La salida debe quedar separada de la carpeta de entrada.")
    if outgoing.exists() and any(outgoing.iterdir()):
        parser.error("La salida contiene archivos; usa una carpeta nueva para conservar cada ejecución.")
    classifier_dir = root / "modelos" / "clasificador"
    lock_path = classifier_dir / "modelo_jurado.sha256.json"
    if not lock_path.is_file():
        parser.error("Falta modelo_jurado.sha256.json; descarga el paquete completo.")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for name in ("modelo_oraciones.json", "modelo_oraciones.npz"):
        path = classifier_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != lock.get(name):
            parser.error(f"Modelo ausente o modificado: {name}. Restaura los pesos de esta entrega.")
    if args.pistas in ('minilm','crossencoder'):
        from importlib.util import find_spec
        if not find_spec('onnxruntime') or not find_spec('tokenizers'):
            parser.error('El recuperador necesita requirements-recuperador.txt; usa --pistas bm25 para modo ligero.')
        model_dir=root/'modelos/recuperacion'/args.pistas
        manifest_path=root/'modelos/recuperacion/manifest.json'
        if not manifest_path.is_file():parser.error('Falta el manifiesto de los modelos locales.')
        manifest=json.loads(manifest_path.read_text())
        for name in ('model.onnx','tokenizer.json'):
            path=model_dir/name
            suffix=f'modelos/recuperacion/{args.pistas}/{name}'
            expected=[entry['sha256'] for entry in manifest['files'] if entry['file']==suffix]
            if len(expected)!=1 or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected[0]:
                parser.error(f'Modelo local ausente o modificado: {suffix}.')
    print('Clasificador IA: regresión logística entrenada, inferencia NumPy en CPU.',flush=True)
    model_names={'minilm':'sentence-transformers/all-MiniLM-L6-v2','crossencoder':'cross-encoder/ms-marco-MiniLM-L6-v2'}
    if args.pistas in model_names:
        print(f'Recuperador IA: {model_names[args.pistas]} · ONNX local en CPU.',flush=True)
    else:
        print(f'Recuperación: {args.pistas}; sin modelo neuronal de recuperación.',flush=True)
    print('Qwen: '+('solicitado; se comprobará compatibilidad antes de cargar el modelo.' if args.agente=='qwen' else 'no solicitado.'),flush=True)
    requested_agent=args.agente=='gemini' or (args.agente=='auto' and bool(os.environ.get('GEMINI_API_KEY','').strip()))
    print('Gemini: '+('solicitado; se registrará el resultado de cada intento.' if requested_agent and os.environ.get('GEMINI_API_KEY','').strip()
                       else 'sin clave: continúa local.' if requested_agent else 'desactivado.'),flush=True)
    print("Deslinde: cargando pesos y revisando archivos locales…", flush=True)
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
        "entrypoint": "ejecutar_jurado.py", "retriever": args.pistas,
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
    print(f"Clasificador IA: {receipt['models']['classifier']['inference_calls']} inferencias reales.")
    for model in receipt['models']['retrieval'].values():
        print(f"{model['model']}: {model['onnx_batches']} lotes ONNX, {model['sequences_scored']} secuencias, {model['input_tokens']} tokens locales; {model['inference_seconds']:.3f} s de inferencia.")
    if args.agente=='qwen':
        q=receipt['models']['qwen']
        print(f"Qwen: {q['requests_attempted']} llamadas locales; tokens {q['tokens']}; {q['claims_attempted']} reclamos atendidos; {q['claims_with_verdict_change']} cambios de veredicto. Estado: {q['status']}.",flush=True)
    for pid, t in receipt['per_paper'].items():
        print(f"{pid}: {t['seconds']:.3f} s de fases propias; tokens API {t['tokens']}; API estimada USD {t['estimated_standard_cost_usd']:.6f}.")
    print(f"Tiempo completo: {wall:.3f} s. API estimada: USD {receipt['api_cost_estimate_usd']:.6f}.\nVisor: {paths['html']}\nResumen: {paths['collection_md']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(f"Error en Deslinde: {exc}")
