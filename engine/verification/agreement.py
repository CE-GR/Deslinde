"""Concordancia de variantes por paciente, con significado documentado del estado.

Una columna Present/Not detected solo se interpreta como concordancia si el
título define plasma frente a tumor y cada fila identifica paciente y variante.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import pandas as pd
from openpyxl.utils import get_column_letter

from engine.verification.measurements import Component, Rates, SITE_NAMES, YES, NO, OPEN, _compare, clinical_rows


@dataclass
class ConcordanceSource:
    table: object
    rates: Rates


def concordance_sources(bundle):
    sources = []
    for table in bundle.tables:
        title = table.title_note
        if not (re.search(r"\bconcordance\b", title, re.I)
                and re.search(r"\bmutations?\b", title, re.I)
                and re.search(r"\bplasma\b", title, re.I)
                and re.search(r"\bprimary tumou?rs?\b", title, re.I)):
            continue
        if re.search(r"\b(?:not|unrelated|independent cohorts)\b", title, re.I):
            continue
        cols = {str(c).lower().strip().replace("_", " ").rstrip("*"): c for c in table.df.columns}
        def column(*names):
            return next((cols[n] for n in names if n in cols), None)
        pid = column("patient id #", "patient id", "subject id")
        site = column("tumor type", "cancer type", "diagnosis")
        variant = column("mutation identified in plasma", "plasma mutation")
        status = column("mutation identified in tumor tissue", "tumor mutation status")
        if any(c is None for c in (pid, site, variant, status)):
            continue
        # Notes may fill only the ID column. Never drop a partly populated
        # observation to make the denominator or the percentage agree.
        records = clinical_rows(table, pid, [site, variant, status])
        if records is None:
            continue
        df = records[[pid, site, variant, status]].copy()
        if df.empty or df.isna().any().any():
            continue
        clean = df.astype(str).apply(lambda s: s.str.strip().str.casefold())
        ids = clean[pid].str.strip("†‡").str.strip()
        if ids.eq("").any() or ids.duplicated().any() or clean.eq("").any().any():
            continue
        if not clean[status].isin(["present", "not detected"]).all():
            continue
        # Require a concrete variant, not merely a gene name or Positive.
        if not clean[variant].str.contains(r"\b[pcg]\.\S+", regex=True).all():
            continue
        data_cite = bundle.registry.register_citation(table.rel_path, table.locator_string)
        context_cite = data_cite
        if table.source_kind in {"xlsx", "xls"} and table.header_line > 1:
            context_cite = bundle.registry.register_citation(
                table.rel_path, f"#{table.sheet_or_object}!A1:{get_column_letter(len(table.df.columns))}{table.header_line}", title)
        grouped = clean[status].eq("present").groupby(clean[site]).agg(["sum", "size"])
        rates = Rates({str(g): (int(r["sum"]), int(r["size"])) for g, r in grouped.iterrows()},
                      list(dict.fromkeys([context_cite, data_cite])))
        sources.append(ConcordanceSource(table, rates))
    return sources


def concordance_components(text, sources, source_cite, cited_tables=(), explicit_refs=False):
    recognized = (re.search(r"\bplasma\b", text, re.I) and re.search(r"\btumou?r\b", text, re.I)
                  and re.search(r"\b(?:concordance|identical)\b", text, re.I))
    if not recognized:
        return None
    pending = lambda reason: [Component("Concordancia de variantes", OPEN, reason, [source_cite])]
    eligible = [s for s in sources if not explicit_refs or any(t is s.table for _, t in cited_tables)]
    if len(eligible) != 1:
        return pending("Se necesita una tabla única que documente concordancia de variantes, con pacientes únicos y resultados completos.")
    rates = eligible[0].rates
    cleaned = re.sub(r"\s*\((?:table|supplementary table)\s+S?\d+\)", "", text, flags=re.I).strip()
    number = r"\d+(?:\.\d+)?"
    count = re.fullmatch(
        rf"(?:We (?:found|observed) that )?[Tt]he mutation in (?:the )?plasma was identical to (?:a|the) mutation "
        rf"(?:found )?in (?:the )?primary tumou?r of (?:the )?same (?:individual|patient) in (\d+) "
        rf"\(({number})%\) of (?:these |the )?(\d+) (?:cases|patients)[.]?", cleaned, re.I)
    if count:
        k = sum(a for a, _ in rates.counts.values())
        n = sum(b for _, b in rates.counts.values())
        if n != int(count[3]):
            return pending(f"La cohorte publicada tiene {count[3]} casos; la tabla vinculada tiene {n}. No se establece equivalencia del denominador.")
        hits = Component("Pacientes con variante concordante", YES if k == int(count[1]) else NO,
                         f"{k}/{n} pacientes. Present se interpreta mediante el título, la variante de plasma y el estado tumoral de la misma fila. " + rates.evidence(), rates.citations)
        return [hits, _compare("Concordancia global", count[2], 100*k/n, rates.evidence(), rates.citations)]
    span = re.fullmatch(
        rf"(?:This |The )?concordance between (?:the )?plasma and (?:the )?primary tumou?r was evident in all "
        rf"(\d+|two|three|four|five|six|seven|eight|nine|ten) cancer types, and ranged from ({number})% in "
        rf"([a-z]+(?: and [a-z]+)*) cancers? to ({number})% in ([a-z]+(?: and [a-z]+)*) cancers?[.]?", cleaned, re.I)
    if not span:
        return pending("Hay evidencia tabular de concordancia, pero el alcance completo de la frase no corresponde a un conteo o rango reconocido.")
    names = dict(zip(("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), range(2, 11)))
    expected = int(span[1]) if span[1].isdigit() else names[span[1].lower()]
    if len(rates.counts) != expected:
        return pending(f"La tabla contiene {len(rates.counts)} tipos frente a {expected} declarados; revisar la población.")
    parts = [Component("Tipos con concordancia observada", YES if all(k > 0 for k, _ in rates.counts.values()) else NO,
                       f"{len(rates.counts)} categorías. " + rates.evidence(), rates.citations)]
    values = rates.percentages()
    extremes = (max, min) if float(span[2]) >= float(span[4]) else (min, max)
    for (raw, labels), extreme in zip(((span[2], span[3]), (span[4], span[5])), extremes):
        for label in re.split(r" and ", labels.lower()):
            sites = [g for g in values if label in (g, *SITE_NAMES.get(g, ()))]
            if len(sites) != 1:
                parts.append(Component(label, OPEN, "No se identificó inequívocamente el tipo de cáncer.", rates.citations))
                continue
            site = sites[0]
            part = _compare("Concordancia · " + site, raw, values[site], rates.evidence(), rates.citations)
            if values[site] != extreme(values.values()):
                part.verdict = NO
                part.calculation += f" El extremo real es {extreme(values.values()):.2f}%."
            parts.append(part)
    return parts
