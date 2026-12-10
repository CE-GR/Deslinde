"""Auditoría de conjuntos de genes y resúmenes de correlación documentados.

Los conteos se recalculan de las filas; no se presenta un indicador de DEG o
una mediana publicada como reproducción de su modelo estadístico de origen.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
import re

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter

from engine.verification.measurements import Component, YES, NO, OPEN

CELL_NAMES = {"Ex": "excitatory neurons", "In": "inhibitory neurons",
              "Ast": "astrocytes", "Oli": "oligodendrocytes",
              "Opc": "oligodendrocyte progenitor cells", "Mic": "microglia"}


@dataclass
class GeneSet:
    table: object
    cell: str
    contrast: str
    genes: dict
    citations: list


def _contrast(label):
    label = label.lower().strip()
    if re.fullmatch(r"no-pathology vs (?:ad-)?pathology differential expression", label):
        return "pathology"
    if re.fullmatch(r"no-pathology vs early-pathology differential expression", label):
        return "early"
    if re.fullmatch(r"early-pathology vs late-pathology differential expression", label):
        return "late"
    return None


def gene_sets(bundle):
    """Only combined-model flags with an explicit contrast and cell legend."""
    legends = {}
    for t in bundle.tables:
        if {"Table tabs", "Explanation"} <= set(t.df):
            for _, row in t.df.iterrows():
                cell = str(row["Table tabs"])
                description = str(row["Explanation"]).lower()
                if cell in CELL_NAMES and CELL_NAMES[cell] in description:
                    legends[t.rel_path, cell] = bundle.registry.register_citation(t.rel_path, t.locator_string)
    result = []
    for t in bundle.tables:
        cell = t.sheet_or_object
        if (t.rel_path, cell) not in legends:
            continue
        cols = list(t.df)
        for flag in cols:
            if not re.fullmatch(r"DEGs\.Ind\.Mix\.models(?:__\d+)?", flag):
                continue
            suffix = flag.removeprefix("DEGs.Ind.Mix.models")
            fc = "IndModel.FC" + suffix
            contrast = _contrast(t.column_groups.get(flag, ""))
            block = [c for c in cols if t.column_groups.get(c) == t.column_groups.get(flag)]
            if contrast is None or not block or fc not in block:
                continue
            gene = block[0]
            df = t.df[[gene, flag, fc]]
            df = df[df.notna().any(axis=1)]
            if df.empty or df[gene].isna().any() or df[gene].astype(str).str.strip().eq("").any() or df[gene].duplicated().any():
                continue
            flags = df[flag].astype(str).str.lower()
            if not flags.isin(["true", "false", "1", "0"]).all():
                continue
            selected = df[flags.isin(["true", "1"])]
            effect = pd.to_numeric(selected[fc], errors="coerce")
            if selected.empty or not np.isfinite(effect).all() or effect.eq(0).any():
                continue
            cite = bundle.registry.register_citation(t.rel_path, t.locator_string)
            header = bundle.registry.register_citation(t.rel_path, f"#{cell}!A1:{get_column_letter(len(cols))}{t.header_line}")
            result.append(GeneSet(t, cell, contrast, dict(zip(selected[gene], effect)),
                                  [cite, header, legends[t.rel_path, cell]]))
    return result


def recognizes_gene_claim(text):
    """Candidate recovery depends on the measurement's form, never its value."""
    return bool((re.search(r"\b(?:DEGs|differentially expressed genes)\b", text, re.I)
                 and re.search(r"\d[\d,]*(?:\.\d+)?\s*(?:%|unique)", text))
                or re.search(r"median correlations?", text, re.I))


def _pct(label, raw, count, total, citations):
    value = 100 * count / total
    tol = .5 * 10 ** -len(raw.partition(".")[2])
    delta = abs(value-float(raw))
    state = YES if delta <= tol + 1e-9 else OPEN if delta < 1 else NO
    detail = f"{count}/{total} = {value:.4f}%. Se cuentan genes con el indicador combinado DEGs.Ind.Mix.models; no se reestima el modelo de expresión."
    if state == OPEN:
        detail += " La cifra publicada no coincide con el redondeo convencional; revisar su convención y definición."
    return Component(label, state, detail, citations, "derived_from_results")


def _scope(text, context):
    # Resolve the comparison from nearby preceding words, not the percentage.
    patterns = [("early", r"(?:early-pathology (?:and|versus|vs\.?)[ -]+no-pathology|no-pathology (?:and|versus|vs\.?)[ -]+early-pathology)"),
                ("late", r"(?:late-pathology (?:and|versus|vs\.?)[ -]+early-pathology|early-pathology (?:and|versus|vs\.?)[ -]+late-pathology)"),
                ("pathology", r"AD-pathology")]
    for snippet in (text, context):
        hits = [(m.end(), key) for key,pat in patterns for m in re.finditer(pat,snippet,re.I)]
        if hits:
            return max(hits)[1]
    return None


def cited_figure_context(text, pages):
    """Use a uniquely cited figure's caption when prose reading order is broken."""
    figures = set(re.findall(r"\bFig(?:ure)?\.?\s+(\d+)[a-z]?", text, re.I))
    if len(figures) != 1:
        return ""
    number = figures.pop()
    matches = []
    for page in pages:
        normalized = " ".join(page.text.split())
        for m in re.finditer(rf"\bFig(?:ure)?\.?\s+{number}\s*[|:]", normalized, re.I):
            caption = normalized[m.end():m.end()+1800]
            end = re.search(r"\bFig(?:ure)?\.?\s+\d+\s*[|:]",caption,re.I)
            if end:caption=caption[:end.start()]
            # Multiple contrasts in a caption do not specify the subpanel.
            if re.search(r"early-pathology|late-pathology",caption,re.I):
                continue
            if re.search(r"AD-pathology/mean gene expression in no-pathology|AD-pathology versus no-pathology",caption,re.I):
                matches.append(caption)
    return matches[0] if len(matches)==1 else ""


def gene_components(text, sources, source_cite, context="", cited_tables=(), explicit_refs=False):
    if not re.search(r"\b(?:DEGs|differentially expressed genes)\b", text, re.I) or not re.search(r"\d", text):
        return None
    if not recognizes_gene_claim(text):
        return None
    pending = lambda reason: [Component("Conjunto de genes", OPEN, reason, [source_cite])]
    if re.search(r"\b(?:previous|prior|not|never|hypothetical|would|simulated)\b", text, re.I):
        return pending("El pasaje incluye negación, otra fuente o una condición no cubierta por el conteo.")
    contrast = _scope(text, context)
    candidates = [s for s in sources if s.contrast == contrast and
                  (not explicit_refs or any(t is s.table for _, t in cited_tables))]
    files = {s.table.rel_path for s in candidates}
    if len(files) != 1 or {s.cell for s in candidates} != set(CELL_NAMES) or len(candidates) != len(CELL_NAMES):
        return pending("Falta un conjunto único y completo de tipos celulares con contraste y criterio combinado documentados.")
    groups = {s.cell: s for s in candidates}
    citations = list(dict.fromkeys(c for s in candidates for c in s.citations))
    sets = {k: set(s.genes) for k, s in groups.items()}
    union = set.union(*sets.values())
    count = re.search(r"identified ([\d,]+) unique differentially expressed genes", text, re.I)
    if count:
        expected = int(count[1].replace(",", ""))
        parts = [Component("Genes diferenciales únicos · " + contrast, YES if len(union) == expected else NO,
                           f"Unión sin duplicados: {len(union)} genes. Conteos por tipo: " +
                           ", ".join(f"{k}={len(v)}" for k,v in sets.items()) +
                           ". Se reproduce el conteo de resultados tabulados, no la detección estadística desde RNA-seq.", citations, "derived_from_results")]
        # The comparison and identification are the only supported operations.
        cleaned = re.sub(r"\([^)]*\)", "", text)
        cleaned = re.sub(r"^[A-Za-z -]*analysis of gene expression\s+(?=We compared)", "", cleaned)
        if not re.fullmatch(r"We compared levels of gene expression in cells isolated from AD-pathology versus no-pathology individuals by cell type\s*,? and identified [\d,]+ unique differentially expressed genes\s*that implicated all major cell types\s*\.?", cleaned, re.I):
            parts.append(Component("Alcance restante", OPEN, "Solo se verificó el conteo de genes únicos del contraste identificado.", [source_cite]))
        return parts
    specific = re.search(r"(?:DEGs|genes)\s*\((\d+(?:\.\d+)?)%\).*?perturbed (?:either |only )?in neurons.*?or in a single glial cell type", text, re.I)
    if specific:
        shape = (r"(?:The vast majority of DEGs \([\d.]+%\) were perturbed only in neurons or in a single glial cell type, which indicates that these perturbations are strongly cell-type specific(?: \(Fig\. \d+[a-z]?\))?"
                 r"|Both up- and downregulated DEGs were highly cell-type specific, with nearly all genes \([\d.]+%\) perturbed either in neurons \(excitatory and inhibitory\) or in a single glial cell type)\.")
        if not re.fullmatch(shape, text):
            return pending("Se identificó una proporción de especificidad celular, pero quedan condiciones adicionales sin resolver.")
        neural = sets["Ex"] | sets["In"]
        glial = [sets[c] for c in ("Ast", "Oli", "Opc", "Mic")]
        isolated = sum((g in neural and not any(g in s for s in glial)) or
                       (g not in neural and sum(g in s for s in glial) == 1) for g in union)
        part = _pct("Especificidad por tipo celular · " + contrast, specific[1], isolated, len(union), citations)
        part.calculation += " Se permite compartir un gen entre neuronas excitatorias e inhibitorias, pero no con glía."
        return [part]
    directions = re.search(r"(\d+(?:\.\d+)?)% of DEGs in excitatory and (\d+(?:\.\d+)?)% in inhibitory neurons were downregulated", text, re.I)
    if directions:
        parts = []
        for cell, raw in zip(("Ex", "In"), directions.groups()):
            g = groups[cell]
            parts.append(_pct("Genes reprimidos · " + CELL_NAMES[cell], raw, sum(v < 0 for v in g.genes.values()), len(g.genes), g.citations))
        span = re.search(r"oligodendrocytes, astrocytes, and microglia were upregulated\s*\((\d+)[–−-](\d+)%\)", text)
        if span:
            values = {k: 100*sum(v > 0 for v in groups[k].genes.values())/len(groups[k].genes) for k in ("Oli", "Ast", "Mic")}
            # A published integer range can be outward-rounded; report the
            # convention rather than replacing it with arbitrary tolerance.
            ok = int(span[1]) == np.floor(min(values.values())) and int(span[2]) == np.ceil(max(values.values()))
            parts.append(Component("Rango de genes activados en glía", YES if ok else OPEN,
                                   f"{values}; intervalo entero exterior [{int(np.floor(min(values.values())))}, {int(np.ceil(max(values.values())))}]. Conteo sobre indicadores combinados publicados.", citations, "derived_from_results"))
        else:
            parts.append(Component("Alcance restante", OPEN, "No se reconoció toda la comparación entre tipos celulares.", [source_cite]))
        return parts
    return pending("Se recuperó el hallazgo cuantitativo; su operación completa aún no está implementada.")


def correlation_components(text, bundle, source_cite):
    if not re.search(r"median correlations?", text, re.I):
        return None
    pending = lambda msg: Component("Reproducción de correlaciones", OPEN, msg, [source_cite])
    sex = re.findall(r"\b(females?|males?)\b", text.lower())
    sexes = {"female" if s.startswith("female") else "male" for s in sex}
    tables = [t for t in bundle.tables if {"median.female", "median.male", "cell.type"} <= set(t.df)]
    if len(sexes) != 1 or len(tables) != 1:
        return [pending("Falta una tabla única con sexo, tipo celular y rasgo identificables.")]
    sex = sexes.pop()
    table = tables[0]
    cite = bundle.registry.register_citation(table.rel_path, table.locator_string)
    parts = []
    matched = {}
    cells = [(m.start(), k) for k,v in CELL_NAMES.items() for m in re.finditer(re.escape(v), text, re.I)]
    cells.sort()
    number = r"[−-]?(?:\d+\.\d+|\d+)"
    patterns = re.compile(rf"({number})\s*(?:\((?:neurofibrillary tangle burden \()?\s*(NFT|tangles|amyloid|plaques)\)?\)|,\s*(amyloid))", re.I)
    for match in patterns.finditer(text):
        before = [c for pos,c in cells if pos < match.start()]
        if not before:
            continue
        cell = before[-1]
        trait = (match[2] or match[3]).lower()
        trait = "plaq_n" if trait == "plaques" else trait
        labels = table.df.iloc[:,0].astype(str).str.replace(r"\.\d+$", "", regex=True)
        rows = table.df[labels.eq(trait) & table.df['cell.type'].eq(cell)]
        raw = match[1].replace("−", "-")
        if len(rows) != 1:
            parts.append(pending(f"Combinación ambigua o ausente: {sex}/{cell}/{trait}.")); continue
        value = pd.to_numeric(rows['median.'+sex], errors='coerce').iloc[0]
        if not np.isfinite(value):
            parts.append(pending(f"Valor ausente: {sex}/{cell}/{trait}.")); continue
        matched[(sex, cell, trait)] = float(value)
        unit = Decimal(1).scaleb(Decimal(raw).as_tuple().exponent)
        nearest = abs(value-float(raw)) <= float(unit)/2 + 1e-10
        truncated = Decimal(str(value)).quantize(unit, rounding=ROUND_DOWN) == Decimal(raw)
        parts.append(Component(f"Concordancia tabular · {sex}/{cell}/{trait}", YES if nearest or truncated else OPEN,
                               f"Tabla={value:.9f}; texto={raw}. Redondeo convencional={'sí' if nearest else 'no'}; truncamiento={'sí' if truncated else 'no'}. No se reejecutó el bootstrap.", [cite], "table_agreement"))
    interpretation = None
    # These closed, descriptive statements are fully determined by the cited
    # published medians. This is a result-table crosscheck, not a re-estimation
    # of the gene-level correlations or the bootstrap.
    if (sex == "male" and "global transcriptional activation in oligodendrocytes" in text.lower()
            and "positive correlation shifts" in text.lower()):
        traits = ("nft", "tangles", "amyloid", "plaq_n")
        vals = [matched.get(("male", "Oli", trait)) for trait in traits]
        if all(v is not None and v > 0 for v in vals) and all(p.verdict == YES for p in parts):
            interpretation = Component(
                "Dirección de las medianas · activación en oligodendrocitos",
                YES,
                "Las cuatro medianas publicadas para varones y oligodendrocitos "
                f"(NFT, tangles, amyloid, plaques) son {vals}; todas son positivas, "
                "en concordancia con la descripción de cambios positivos. Se cotejó la tabla publicada; "
                "no se reestimaron las correlaciones ni el bootstrap.", [cite], "table_agreement")
    elif (sex == "female" and "global downregulation" in text.lower()
            and "both excitatory neurons" in text.lower() and "inhibitory neurons" in text.lower()):
        vals = [matched.get(("female", cell, "amyloid")) for cell in ("Ex", "In")]
        if all(v is not None and v < 0 for v in vals) and all(p.verdict == YES for p in parts):
            interpretation = Component(
                "Dirección de las medianas · neuronas femeninas",
                YES,
                f"Las medianas publicadas para amyloid en Ex/In son {vals}; ambas son negativas, "
                "en concordancia con la descripción de downregulation. Se cotejó la tabla publicada; "
                "no se reestimaron las correlaciones ni el bootstrap.", [cite], "table_agreement")
    elif (sex == "male" and "qualitatively similar but much less pronounced response" in text.lower()
            and ("Ex", "amyloid") in [(cell, trait) for _, cell, trait in matched]):
        male = matched.get(("male", "Ex", "amyloid"))
        labels = table.df.iloc[:, 0].astype(str).str.replace(r"\.\d+$", "", regex=True)
        female_rows = table.df[labels.eq("amyloid") & table.df["cell.type"].eq("Ex")]
        female = pd.to_numeric(female_rows["median.female"], errors="coerce").iloc[0] if len(female_rows) == 1 else np.nan
        if (male is not None and np.isfinite(female) and male < 0 and female < 0
                and abs(male) < abs(female) and all(p.verdict == YES for p in parts)):
            interpretation = Component(
                "Comparación de medianas · respuesta masculina menos pronunciada",
                YES,
                f"Para amyloid en neuronas Ex, la mediana publicada es {female:.9f} en mujeres y "
                f"{male:.9f} en varones: conserva el signo negativo y su magnitud es menor en varones. "
                "Se cotejó la tabla publicada; no se reestimaron las correlaciones ni el bootstrap.",
                [cite], "table_agreement")
    if interpretation is not None:
        parts.append(interpretation)
    else:
        parts.append(pending("La tabla contiene medianas bootstrap ya calculadas. Faltan las correlaciones por gen y los datos/semilla de remuestreo para reproducirlas; la interpretación biológica también queda pendiente."))
    return parts
