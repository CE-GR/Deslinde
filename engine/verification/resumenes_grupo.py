"""Contraste numérico de tablas Min/Max/Mean con archivos de observaciones por grupo."""
from decimal import Decimal
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from engine.verification.estadistica_tabular import NUM, data_citation


def grouped_headers(lines, i):
    if i < 1 or not re.fullmatch(r"\s*(?:\(units\)|units)\s+(?:min\s+max\s+mean\s*){2}", lines[i], re.I):
        return None
    headings = re.split(r"\s{2,}", lines[i - 1].strip())
    if len(headings) != 3 or headings[0].lower() not in {"attribute", "variable"}:
        return None
    # Match the horizontal positions of both group labels to their Min column.
    starts = [m.start() for m in re.finditer(r"\bmin\b", lines[i], re.I)]
    offsets = [lines[i-1].find(g) for g in headings[1:]]
    if any(abs(pos-col) > 2 for pos, col in zip(offsets, starts)):
        return None
    return headings[1:]


def match_tables(labels, tables, docs):
    if len(tables) != len(labels):
        return None
    bound = []
    for label in labels:
        # Group suffix in the file name, e.g. orchard-north.csv and "North orchard".
        found = []
        for t in tables:
            parts = re.fullmatch(r"(.+)[_-]([a-z]+)", Path(t.rel_path).stem.casefold())
            if parts and parts[2] in label.casefold().split():
                found.append((t, parts[1], parts[2]))
        if len(found) != 1:
            return None
        bound.append(found[0])
    if bound[0][0] is bound[1][0] or bound[0][1] != bound[1][1]:
        return None
    for path, doc in docs.items():
        if Path(path).stem.casefold() == bound[0][1]:
            for i,line in enumerate(doc.splitlines(),1):
                if re.search(r"\bdatasets?\b",line,re.I) and all(
                        re.search(r"\b"+re.escape(g)+r"\b",line,re.I) for _,_,g in bound):
                    return [item[0] for item in bound], path, i
    return None


def compare_row(row, tables):
    fields = re.split(r"\s{2,}", row.strip())
    if len(fields) != 7 or not all(re.fullmatch(NUM, v) for v in fields[1:]):
        return None
    name = fields[0].partition(" (")[0].strip().casefold()
    cells = []
    for idx, t in enumerate(tables):
        cols = [c for c in t.df if str(c).casefold() == name]
        if len(cols) != 1 or t.truncated:
            return None
        col = pd.to_numeric(t.df[cols[0]], errors="coerce")
        if col.empty or not np.isfinite(col).all():
            return None
        for j,(metric, val) in enumerate(zip(("min","max","mean"),(col.min(),col.max(),col.mean()))):
            printed = Decimal(fields[1+3*idx+j].replace("−","-"))
            half_unit = float(Decimal(1).scaleb(printed.as_tuple().exponent))/2
            cells.append((t, name, metric, val, printed, abs(float(printed)-val) <= half_unit + 1e-12))
    return cells


def audit_group_summaries(bundle, checks, item):
    tables = [t for t in bundle.tables if t.rel_path.startswith("data/") and t.source_kind=="csv"]
    if not bundle.main_pdf or len(tables) != 2:
        return
    for pg in bundle.main_pdf.pages:
        if not all(re.search(r"(?im)^\s*"+word+r"\s*$", pg.raw_text) for word in ("Min","Max","Mean")):
            continue
        try:
            layout = subprocess.check_output(["pdftotext","-f",str(pg.page),"-l",str(pg.page),"-layout",
                                              str(bundle.folder/bundle.main_pdf.rel_path),"-"],timeout=15)
        except (OSError,subprocess.SubprocessError):
            continue
        lines = layout.decode("utf-8","replace").splitlines()
        for i in range(1,len(lines)):
            labels = grouped_headers(lines,i)
            linked = match_tables(labels,tables,bundle.doc_files) if labels else None
            if not linked:
                continue
            ordered, doc, line = linked
            # Require a title immediately above this header and a clean end to the table.
            title = [s.strip() for s in lines[max(0,i-6):i-1] if s.strip()]
            if len(title)<2 or not re.fullmatch(r"Table \d+",title[-2],re.I):
                continue
            rows = []
            for line_text in lines[i+1:]:
                if not line_text.strip():
                    break
                cells = compare_row(line_text, ordered)
                if cells is None:
                    rows = []
                    break
                rows.append(cells)
            if len(rows)<2 or len({r[0][1] for r in rows}) != len(rows):
                continue
            source = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{pg.page} {title[-2]}")
            cites = [source, bundle.registry.register_citation(doc, f":L{line}"),
                     *(data_citation(bundle,t) for t in ordered)]
            for cells in rows:
                misses = [f"{t.rel_path} {metric} {v:.8g} (publicado {d})"
                          for t,_,metric,v,d,ok in cells if not ok]
                text = (f"{title[-2]}, fila {cells[0][1]}. Mínimo, máximo y media de los registros por grupo: "
                        f"{6-len(misses)}/6 coinciden a la precisión impresa.")
                if misses:
                    text += " Diferencias frente a estos archivos: " + ", ".join(misses) + ". Revisar redondeo y versión."
                checks.append(item("failed" if misses else "verified", text, cites, {"group_descriptives"}))
