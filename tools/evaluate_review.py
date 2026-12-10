"""Score a supplied reviewer kit against a frozen run without executing ZIP code.

Preserves the supplied labels. Metrics describe agreement with that reference;
the tool does not certify the reference quality or reviewer blinding.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import io
import json
from pathlib import Path
from zipfile import ZipFile


LABELS = ("Verificado", "Contradicho", "No se puede evaluar")
LABEL_DISPLAY = {"Verificado": "Verified", "Contradicho": "Contradicted", "No se puede evaluar": "Cannot be assessed"}
PROJECT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def indexed(rows, label):
    result = {}
    for row in rows:
        key = row.get("claim_id", "").strip()
        if not key or key in result:
            raise ValueError(f"{label}: empty or duplicate claim_id: {key!r}")
        result[key] = row
    return result


def validate(reference, original, predictions, inventory, evidence):
    ref, base = indexed(reference, "Reference"), indexed(original, "Run")
    pred, ev = indexed(predictions, "Predictions"), indexed(evidence, "Reviewer evidence")
    if not ref or not (ref.keys() == base.keys() == pred.keys() == ev.keys()):
        raise ValueError("All four lists must contain exactly the same claims.")
    if not inventory:
        raise ValueError("The supplied inventory is empty.")
    for key in ref:
        for column in ("paper_id", "claim_text", "source_citation"):
            if ref[key].get(column) != base[key].get(column):
                raise ValueError(f"Incompatible run: {key}, field {column}.")
        if ref[key]["adjudicated_verdict"] not in LABELS or pred[key]["model_verdict"] not in LABELS:
            raise ValueError(f"Unrecognized verdict: {key}")
        if ev[key]["adjudicated_verdict"] != ref[key]["adjudicated_verdict"]:
            raise ValueError(f"Evidence and label disagree: {key}")
    seen = set()
    for row in inventory:
        required = ("paper_id", "id_humano", "texto_del_hallazgo", "fuente", "matched_claim_id")
        if any(not row.get(k, "").strip() for k in required):
            raise ValueError("Incomplete inventory.")
        key = (row["paper_id"], row["id_humano"])
        if key in seen:
            raise ValueError(f"Duplicate finding: {key}")
        seen.add(key)
        match = row["matched_claim_id"]
        if match != "OMITIDO" and (match not in ref or ref[match]["paper_id"] != row["paper_id"]):
            raise ValueError(f"Unknown or cross-paper match: {key} -> {match}")


def metrics(reference, predictions, inventory):
    ref = indexed(reference, "Reference")
    pred = indexed(predictions, "Predictions")
    pairs = Counter((row["adjudicated_verdict"], pred[key]["model_verdict"]) for key, row in ref.items())
    per_label = {}
    for label in LABELS:
        tp = pairs[label, label]
        predicted = sum(pairs[g, label] for g in LABELS)
        total = sum(pairs[label, p] for p in LABELS)
        per_label[label] = {"true_positive": tp, "predicted": predicted, "reference": total,
                            "precision": tp / predicted if predicted else None,
                            "recall": tp / total if total else None,
                            "f1": 2 * tp / (predicted + total) if predicted + total else None}
    hits = sum(r["matched_claim_id"] != "OMITIDO" for r in inventory)
    distinct = {r["matched_claim_id"] for r in inventory} - {"OMITIDO"}
    by_paper = defaultdict(lambda: {"matched": 0, "total": 0})
    for row in inventory:
        by_paper[row["paper_id"]]["total"] += 1
        by_paper[row["paper_id"]]["matched"] += row["matched_claim_id"] != "OMITIDO"
    f1 = [v["f1"] for v in per_label.values() if v["f1"] is not None]
    return {
        "claims_scored": len(ref),
        "inventory": {"matched": hits, "total": len(inventory), "recall": hits / len(inventory) if inventory else None,
                      "distinct_matched_claims": len(distinct), "by_paper": dict(by_paper)},
        "reference_distribution": dict(Counter(r["adjudicated_verdict"] for r in reference)),
        "prediction_distribution": dict(Counter(r["model_verdict"] for r in predictions)),
        "accuracy": sum(pairs[l, l] for l in LABELS) / len(ref),
        "always_pending_accuracy": sum(r["adjudicated_verdict"] == LABELS[2] for r in reference) / len(ref),
        "macro_f1": sum(f1) / len(f1), "per_label": per_label,
        "confusion": {g: {p: pairs[g, p] for p in LABELS} for g in LABELS},
        "disagreements": [{"claim_id": k, "reference": v["adjudicated_verdict"], "prediction": pred[k]["model_verdict"]}
                          for k, v in ref.items() if v["adjudicated_verdict"] != pred[k]["model_verdict"]],
    }


def score_archive(archive, benchmark, destination):
    zip_bytes = archive.read_bytes()
    names = (
        "hojas_para_llenar/claims_to_annotate.csv", "hojas_para_llenar/inventario_adjudicado.csv",
        "hojas_para_llenar/inventario_revisor_1.csv", "hojas_para_llenar/inventario_revisor_2.csv",
        "hojas_para_llenar/omitted_findings_log.csv", "evidencia_veredictos.csv", "score_local.py",
    )
    with ZipFile(io.BytesIO(zip_bytes)) as z:
        for name in names:
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 10_000_000:
                raise ValueError(f"Missing, duplicate, or oversized archive member: {name}")
        contents = {name: z.read(name) for name in names}
    reference = csv_rows(contents[names[0]])
    inventory = csv_rows(contents[names[1]])
    evidence = csv_rows(contents["evidencia_veredictos.csv"])
    prediction_bytes = (benchmark / "model_predictions.csv").read_bytes()
    predictions = csv_rows(prediction_bytes)
    original_bytes = (benchmark / "claims_to_annotate.csv").read_bytes()
    validate(reference, csv_rows(original_bytes), predictions, inventory, evidence)
    manifest_bytes = (benchmark / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    report_path = benchmark.parent / "collection_report.json"
    report_bytes = report_path.read_bytes()
    if digest(report_bytes) != manifest["collection_report_sha256"]:
        raise ValueError("The manifest does not match the run report.")
    report = json.loads(report_bytes)
    saved = {f"{r['paper_id']}:{c['number']}": c for r in report["reviews"] for c in r["claims"]}
    for row in predictions:
        key = row["claim_id"]
        if key not in saved or row["model_verdict"] != saved[key]["verdict"]:
            raise ValueError(f"Prediction differs from the frozen report: {key}")
    for row in reference:
        if row["claim_text"] != saved[row["claim_id"]]["claim_text"]:
            raise ValueError("Reference text differs from the report.")
    result = {
        "status": "exploratory_single_reviewer_not_fully_blind",
        "provenance_note": "According to the supplied description: one reviewer, and the inventory was created after seeing the claims. Reviewer identity, expertise, and independence are not certified.",
        "identity_check": f"{len(reference)} IDs, claim text, and citations matched",
        "reviewer_sheets_filled": [bool(csv_rows(contents[name])) for name in names[2:4]],
        "hashes": {"archive": digest(zip_bytes), "predictions": digest(prediction_bytes),
                   "benchmark_manifest": digest(manifest_bytes), "collection_report": digest(report_bytes),
                   "evaluator": digest(Path(__file__).read_bytes())},
        "labels_changed": False, "archive_code_executed": False,
        "metrics": metrics(reference, predictions, inventory),
    }
    # Never overwrite a previous review or label set. Use a new output folder.
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in contents.items():
        path = destination / "received" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (destination / "model_predictions.csv").write_bytes(prediction_bytes)
    (destination / "run_manifest.json").write_bytes(manifest_bytes)
    (destination / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    render_report(result, destination / "review_report.html")
    return result


def render_report(result, path):
    m = result["metrics"]
    esc = html.escape
    inv = m["inventory"]
    p = m["per_label"]["Verificado"]
    body = ["<h1>Deslinde · Reviewer adjudication</h1>",
            "<p>Exploratory comparison with the labels supplied in the ZIP. One reviewer; blinding was incomplete. This does not certify scientific accuracy.</p>",
            f"<p><b>Inventory recall: {inv['matched']}/{inv['total']} ({inv['recall']:.1%})</b>. {inv['distinct_matched_claims']} distinct claims matched to the inventory.</p>",
            f"<p>Verified: {p['true_positive']}/{p['predicted']} matches the reference. It recovers {p['true_positive']}/{p['reference']} of the reference positives. The positive sample is too small to generalize.</p>",
            f"<p>Verdict agreement: {m['accuracy']:.1%}. Always-pending baseline: {m['always_pending_accuracy']:.1%}. F1 macro: {m['macro_f1']:.3f}.</p>",
            "<h2>Inventory by paper</h2><table><tr><th>Paper</th><th>Matched</th></tr>"]
    for paper, count in inv["by_paper"].items():
        body.append(f"<tr><td>{esc(paper)}</td><td>{count['matched']}/{count['total']}</td></tr>")
    body.append("</table><h2>Confusion matrix</h2><p>Rows: supplied reference. Columns: Deslinde.</p><table><tr><th>Reference</th>" + "".join(f"<th>{esc(LABEL_DISPLAY[l])}</th>" for l in LABELS) + "</tr>")
    for label, values in m["confusion"].items():
        body.append(f"<tr><th>{esc(LABEL_DISPLAY[label])}</th>" + "".join(f"<td>{values[l]}</td>" for l in LABELS) + "</tr>")
    body.extend(["</table><h2>Disagreements to review</h2><ul>"])
    for d in m["disagreements"]:
        body.append(f"<li>{esc(d['claim_id'])}: reference {esc(LABEL_DISPLAY.get(d['reference'], d['reference']))}; system {esc(LABEL_DISPLAY.get(d['prediction'], d['prediction']))}.</li>")
    body.append('</ul><p><a href="metrics.json">Full metrics and hashes</a> · <a href="received/evidencia_veredictos.csv">Reviewer evidence</a></p>')
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Deslinde Review</title><style>body{font:17px/1.6 system-ui;max-width:1050px;margin:40px auto;padding:0 24px;color:#172534}table{border-collapse:collapse;width:100%}td,th{border:1px solid #c7d1da;padding:10px;text-align:left}th{background:#eef3f7}h1,h2{line-height:1.2}</style><main>' + "\n".join(body) + "</main></html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--benchmark", type=Path, default=PROJECT / "output/benchmark-current")
    parser.add_argument("--output", dest="output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score_archive(args.archive, args.benchmark, args.output)
    except (ValueError, KeyError, FileExistsError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
