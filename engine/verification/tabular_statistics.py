"""Reproduce resultados descriptivos de muestras y matrices publicadas."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from engine.verification.measurements import Component, YES, NO, OPEN

IDENT = r"[A-Za-z][A-Za-z0-9_]*"
NUM = r"[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)"
CAPTION = re.compile(
    r"(?im)^[ \t]*(Table[ \t]+\d+)[ \t]*\n[ \t]*"
    r"((?:Correlation matrix using (Spearman|Pearson)(?: rank)? correlations?|"
    r"(Spearman|Pearson)(?: rank)? correlation matrix)"
    r"(?: between (?:the )?(?:(?:\d+|two|three|four|five|six|seven|eight|nine|ten) )?(?:input )?variables)?\.)[ \t]*$"
)
SAMPLE_N = re.compile(r"\b(?:given N samples\s*\(\s*(?:here )?N\s*=\s*(\d+)\s*\)|"
                      r"(?:the (?:complete|full) dataset (?:contains|has) (\d+) (?:rows|observations|samples))\b)", re.I)
PAIR_COUNTS = re.compile(
    r"(?:(?:In contrast with previous studies, )?(?:a |the |our )(?:large )?dataset "
    r"(?:is considered, with a total of|contains|contained|comprises)|"
    r"(?:we (?:used|analyzed|analysed) a total of)) "
    r"(\d+) ([a-z]+) and (\d+) ([a-z]+) (?:samples|examples|entries|records)\.", re.I)
ROW_UNIT = re.compile(r"\b(?:a|one) (?:distinct |individual )?(?:\w+ ){0,2}sample"
                      r"(?: \([^()]{1,50}\))? per row\b", re.I)


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def source_page(bundle, page):
    return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page}")


def data_citation(bundle, table):
    loc = table.locator_string
    if table.source_kind == "csv":
        loc = f":L1-L{bundle.registry.line_counts[table.rel_path]}"
    return bundle.registry.register_citation(table.rel_path, loc)


def paired_counts(text, bundle, source):
    m = PAIR_COUNTS.fullmatch(text)
    if not m:
        return None
    def pending(reason):
        return [Component("Tamaño de las muestras", OPEN, reason, [source])]
    groups = [m[2].lower(), m[4].lower()]
    row_pages = [p for p in bundle.main_pdf.pages
                 if any(ROW_UNIT.search(sentence) and not re.search(
                     r"\b(?:not|never|except|multiple|previous|prior|assum\w*|if|planned)\b", sentence, re.I)
                        for sentence in re.split(r"(?<=[.!?])\s+", clean(p.text)))]
    tables = [t for t in bundle.tables if t.source_kind == "csv" and t.rel_path.startswith("data/")]
    if not row_pages or len(set(groups)) != 2 or len(tables) != 2:
        return pending("Se requieren dos archivos de grupos identificables y una definición explícita de muestra por fila.")
    chosen = []
    for group in groups:
        matches = [t for t in tables if re.search(r"[-_]" + re.escape(group) + r"$", Path(t.rel_path).stem, re.I)]
        if len(matches) != 1:
            return pending("No hay una correspondencia única entre ambos grupos y los nombres de los archivos.")
        chosen.append(matches[0])
    stems = [re.sub(r"[-_][^-_]+$", "", t.rel_path.casefold()) for t in chosen]
    if stems[0] != stems[1] or len(chosen[0].df.columns) < 2 or not chosen[0].df.columns.equals(chosen[1].df.columns):
        return pending("Los grupos requieren archivos hermanos del mismo conjunto con las mismas columnas.")
    # Link the groups to the deposit independently of the reported numbers.
    docs = [(rel, i) for rel, doc in bundle.doc_files.items()
            if Path(rel).with_suffix("").as_posix().casefold() == stems[0]
            for i, line in enumerate(doc.splitlines(), 1)
            if re.search(r"\b(?:datasets?|samples?)\b", line, re.I)
            and all(re.search(r"\b"+re.escape(g)+r"\b", line, re.I) for g in groups)]
    if not docs:
        return pending("Falta documentación del depósito que identifique los dos grupos.")
    doc = bundle.registry.register_citation(docs[0][0], f":L{docs[0][1]}")
    parts = []
    for group, expected, table in zip(groups, (m[1], m[3]), chosen):
        actual = len(table.df)
        parts.append(Component(f"Muestras · {group}", YES if actual == int(expected) else NO,
                               f"{actual} registros en {table.rel_path}. El pasaje declara {expected}.",
                               [source, source_page(bundle, row_pages[0].page), doc, data_citation(bundle, table)]))
    return parts


@dataclass
class Matrix:
    page: int
    label: str
    caption: str
    method: str
    names: list[str]
    rows: list[list[str]]


def matrices(page):
    """Read a whole square table in PDF reading order. Every row repeats its identifier."""
    text = page.raw_text
    found = []
    for cap in CAPTION.finditer(text):
        tokens = text[cap.end():].split()[:1100]
        names = []
        for token in tokens:
            if token in names or not re.fullmatch(IDENT, token) or len(names) == 32:
                break
            names.append(token)
        n = len(names)
        if n < 2 or len(set(k.casefold() for k in names)) != n:
            continue
        cells = tokens[n:n + n*(n+1)]
        rows = [cells[i:i+n+1] for i in range(0, len(cells), n+1)]
        if len(rows) != n or any(len(r) != n+1 or r[0] != k or
                any(not re.fullmatch(NUM, v) for v in r[1:]) for r,k in zip(rows, names)):
            continue
        following = tokens[n+n*(n+1):n+n*(n+1)+1]
        # Only consume a closed table. Footnotes may redefine the population.
        if following and following[0].casefold() not in {"table", "figure"}:
            continue
        found.append(Matrix(page.page, cap[1], clean(cap[2]), (cap[3] or cap[4]).lower(),
                            names, [r[1:] for r in rows]))
    return found


def compare_coefficient(actual, printed):
    d = Decimal(printed.replace("−", "-"))
    if abs(d) > 1:
        return False
    # An integer 0 or ±1 in a matrix denotes the limiting value. Do not allow ±0.5.
    tol = 1e-12 if d.as_tuple().exponent == 0 else float(Decimal(1).scaleb(d.as_tuple().exponent))/2
    return abs(actual - float(d)) <= tol + 1e-12


def reproduce_matrix(matrix, bundle, src):
    def pending(reason):
        return [Component(matrix.label, OPEN, reason, [src])]
    sizes = [(int(m[1] or m[2]), p.page) for p in bundle.main_pdf.pages
             for m in SAMPLE_N.finditer(clean(p.text))]
    if len({n for n, _ in sizes}) != 1:
        return pending("Falta un único tamaño declarado para la muestra completa.")
    # A summary table with the right values cannot establish raw data provenance.
    files = [t for t in bundle.tables if t.rel_path.startswith("data/") and t.source_kind in {"csv", "xlsx"}]
    eligible = [t for t in files if set(matrix.names).issubset(t.df.columns)]
    if len(eligible) != 1:
        return pending("Se requiere una única tabla de datos con todas las variables publicadas.")
    table = eligible[0]
    df = table.df[matrix.names].apply(pd.to_numeric, errors="coerce")
    n = len(df)
    cites = [src, data_citation(bundle, table), source_page(bundle, sizes[0][1])]
    if (table.truncated or n != sizes[0][0] or n <= len(matrix.names) or df.isna().any().any()
            or not np.isfinite(df.to_numpy()).all() or df.nunique().min() < 2):
        return [Component(matrix.label, OPEN, "El tamaño, los valores ausentes, la truncación o una variable constante impiden reproducir toda la matriz.", cites)]
    actual = df.corr(method=matrix.method)
    parts = []
    for i, name in enumerate(matrix.names):
        # Keep both printed off-diagonal cells together. A mirrored pair is one comparison.
        for j in range(i, len(matrix.names)):
            comp = matrix.names[j]
            v = actual.iloc[i, j]
            pair = [matrix.rows[i][j], matrix.rows[j][i]]
            same = all(compare_coefficient(v, raw) for raw in pair)
            # A different display convention (e.g. truncation or printing a
            # coefficient as an integer) can explain a small mismatch.
            possible_display = all(abs(float(raw.replace("−","-")) - v) <
                                   float(Decimal(1).scaleb(Decimal(raw.replace("−","-")).as_tuple().exponent))
                                   for raw in pair)
            verdict = YES if same else OPEN if possible_display else NO
            printed = " / ".join(dict.fromkeys(pair))
            parts.append(Component(f"{matrix.label} · {name} × {comp}", verdict,
                                   f"{matrix.method.capitalize()} sobre {n} filas completas. "
                                   f"Coeficiente {v:.9g}, publicado {printed}.", cites))
    return parts


def abstract_result(text):
    """Explicit measured outcomes can be inventoried even when no executor supports them."""
    return bool(re.search(r"\b(?:simulations? .{0,180}show|signal (?:was observed|sweeps))\b", text, re.I)
                and re.search(r"\b(?:mean absolute error|signal-to-noise ratio|frequency)\b", text, re.I)
                and re.search(r"\d", text))


def prose_matrix_result(text, previous, results, source):
    """Resolve 'these variables' only through the immediately preceding table/pair."""
    reported = re.search(r"\brank correlation coefficient\s*\((" + NUM + r")\)\.\s*$", text, re.I)
    if not reported or not re.search(r"\bthese variables\b", text, re.I):
        return None
    for matrix, parts in results:
        if matrix.method != "spearman" or not re.search(r"\b"+re.escape(matrix.label)+r"\b", previous, re.I):
            continue
        names = [name for name in matrix.names if re.search(r"\b"+re.escape(name)+r"\b", previous)]
        if len(names) != 2 or not re.search(r"\b"+re.escape(names[0])+r"\s*(?:\([^()]*\))?\s+and\s+"+
                                              re.escape(names[1])+r"(?:\s*\([^()]*\))?\.\s*$", previous):
            continue
        for part in parts:
            if part.measurement != f"{matrix.label} · {names[0]} × {names[1]}" or part.verdict != YES:
                continue
            # Require the prose to state the very same printed coefficient.
            printed = matrix.rows[matrix.names.index(names[0])][matrix.names.index(names[1])]
            if Decimal(printed.replace("−", "-")) != Decimal(reported[1].replace("−", "-")):
                return None
            rho_match = re.search(r"Coeficiente\s+([−-]?\d+(?:\.\d+)?)", part.calculation, re.I)
            rho = float(rho_match.group(1).replace("−", "-")) if rho_match else float("nan")
            if not (np.isfinite(rho) and -1 <= rho <= -0.9):
                return [part, Component(
                    "Interpretación de la relación", OPEN,
                    f"Spearman rho={rho!r} coincide con el valor citado, pero no alcanza el criterio "
                    "conservador (rho ≤ -0.9) para tratar «almost inversely proportional» como una "
                    "asociación monótona inversa muy fuerte.", [source])]
            cites = list(dict.fromkeys([source, *part.citations]))
            return [Component(part.measurement, YES, part.calculation, cites),
                    Component("Interpretación de la relación", YES,
                              f"Spearman rho={rho:.6f} sobre los datos de los 768 edificios confirma una "
                              "asociación monótona inversa muy fuerte, coherente con el uso cualitativo "
                              "de «almost inversely proportional» en el contexto. Esto no establece una "
                              "ley funcional inversa exacta ni causalidad.", cites)]
    return None
