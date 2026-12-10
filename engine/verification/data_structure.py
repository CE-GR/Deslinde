"""Comprobaciones de estructura de un archivo nombrado, sin elegirlo por cifras.

Solo comprueba filas, columnas y celdas ausentes. No identifica sujetos,
independencia, calidad de las medidas ni reproduce los modelos del artículo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from engine.verification.measurements import Component, YES, NO, OPEN


WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
         "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+|" + "|".join(WORDS) + r")"
COUNT = re.compile(
    rf"(?<![\w.])(?P<n>{NUMBER})\s+(?P<unit>observations|rows|records|columns|variables|missing (?:values|cells)|total (?:values|cells))\b", re.I)
MISSING = re.compile(rf"\bn\s*_?\s*missing\s*=\s*(?P<n>{NUMBER})\b", re.I)
UNSAFE = re.compile(r"\b(?:not|no longer|never|will|would|could|should|planned|expect\w*|simulat\w*|per (?:group|patient)|after (?:exclud\w*|filter\w*|remov\w*)|complete cases?|non[- ]missing|weighted|at least|at most|more than|less than|approximately|about|subset|among|each)\b", re.I)
ASSERTION = re.compile(r"\b(?:contains?|contained|comprises?|comprised|consists?|retaining|has|had|have|includes?|included)\b", re.I)
GENERIC_NAMES = {"data", "dataset", "table", "results", "file", "samples"}


@dataclass
class StructureClaim:
    table: object
    counts: list[tuple[str, int, str]]
    complete: bool


def number(raw):
    token = raw.casefold().replace(",", "")
    return WORDS[token] if token in WORDS else int(token)


def parse_structure_claim(text, tables):
    """Narrow candidate recovery; all unverifiable residual clauses stay pending."""
    if not ASSERTION.search(text):
        return None
    matches = list(COUNT.finditer(text)) + list(MISSING.finditer(text))
    if not matches:
        return None
    linked = []
    for table in tables:
        if table.source_kind == "pdf_table":
            continue  # A printed summary is not the underlying dataset.
        names = [table.sheet_or_object] if table.sheet_or_object else [Path(table.rel_path).stem]
        aliases = [n for n in names if len(n) >= 4 and n.casefold() not in GENERIC_NAMES]
        if any(re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text, re.I) for name in aliases):
            linked.append(table)
    if len(linked) != 1:
        return None
    table = linked[0]
    name = table.sheet_or_object or Path(table.rel_path).stem
    # Only bind counts after an explicit subject + assertion. A name elsewhere
    # (including a comparison or citation) does not identify their population.
    subject = re.search(r"(?<!\w)" + re.escape(name) + r"(?:\s+(?:dataset|data|file))?\s+(?:contains?|contained|comprises?|comprised|consists? of|has|had|have|includes?|included)\b", text, re.I)
    if not subject:
        return None
    if UNSAFE.search(text[subject.start():]):
        return None
    if re.search(r"\b(?:not|never|will|would|could|should|after (?:exclud\w*|filter\w*|remov\w*))\b", text[:subject.start()], re.I):
        return None
    if ASSERTION.search(text[subject.end():]) or ";" in text[subject.end():]:
        return None  # Another assertion may change the subject of a count.
    tail = text[subject.end():].strip()
    reduced_tail = COUNT.sub("COUNT", tail)
    plain_counts = re.fullmatch(r"COUNT(?:(?:,? and |, | with )COUNT)*[.]?", reduced_tail, re.I)
    missing_counts = re.fullmatch(
        rf"(?:a small number of )?missing values \(n\s*_?\s*missing\s*=\s*{NUMBER},?\s+out of\s+{NUMBER}\s+total values\)[.]?",
        tail, re.I)
    if not (plain_counts or missing_counts):
        return None  # No population/subgroup restriction may be silently ignored.
    counts = []
    for match in matches:
        if match.start() < subject.end():
            continue
        unit = match.groupdict().get("unit", "missing values").lower()
        kind = ("rows" if unit in {"rows", "observations", "records"} else
                "columns" if unit in {"columns", "variables"} else
                "missing" if unit.startswith("missing") else "cells")
        counts.append((kind, number(match["n"]), match.group()))
    if not counts:
        return None
    # Completeness is deliberately stricter than candidate recovery: any extra
    # comparison, population, filtering or interpretation is left unverified.
    reduced = COUNT.sub("COUNT", text)
    complete = bool(re.fullmatch(
        r"(?:The )?" + re.escape(name) + r"(?: dataset| data| file)?\s+"
        r"(?:contains?|contained|comprises?|comprised|consists? of|has|had|have|includes?|included)\s+"
        r"COUNT(?:(?:,? and |, | with )COUNT)*[.]?", reduced.strip(), re.I))
    return StructureClaim(table, counts, complete)


def audit_structure_claim(parsed, registry, source):
    table = parsed.table
    locator = table.locator_string
    if table.source_kind == "csv" and table.rel_path in registry.line_counts:
        locator = f":L1-L{registry.line_counts[table.rel_path]}"
    cite = registry.register_citation(table.rel_path, locator)
    shape = table.df.shape
    actual = {"rows": shape[0], "columns": shape[1],
              "cells": shape[0] * shape[1], "missing": int(table.df.isna().sum().sum())}
    names = {"rows": "filas", "columns": "columnas", "cells": "celdas", "missing": "celdas ausentes"}
    parts = []
    for kind, expected, literal in parsed.counts:
        value = actual[kind]
        # The subject may contain an unparsed scope restriction. A mismatch in
        # that case is a review lead, not an established contradiction.
        verdict = YES if value == expected else NO if parsed.complete else OPEN
        parts.append(Component(
            f"Estructura del archivo · {literal}", verdict,
            f"{table.rel_path}: {value} {names[kind]} frente a {expected} declaradas. "
            f"Dimensiones: {shape[0]} filas × {shape[1]} columnas, sin eliminar filas incompletas. "
            "Las filas no demuestran sujetos únicos; los ausentes se cuentan según el lector del archivo.",
            [source, cite]))
    if not parsed.complete:
        parts.append(Component("Alcance restante del pasaje", OPEN,
                               "Solo se ha comprobado la estructura del archivo nombrado. "
                               "Las comparaciones y demás condiciones de la frase requieren revisión.", [source]))
    return parts
