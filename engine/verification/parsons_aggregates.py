"""Reconcile published Parsons IDH1 cohort totals from local primary materials."""
from decimal import Decimal, ROUND_HALF_UP
import re

from engine.verification.tabular_statistics import data_citation
from engine.verification.measurements import Component, NO, OPEN, YES
from scipy.stats import binom, binomtest


TOTAL_IDH1_CLAIM = re.compile(
    r"In total, (?P<mutated>\d+) of (?P<total>\d+) GBMs "
    r"\((?P<pct>\d+(?:\.\d+)?)%\) analyzed had alterations in IDH1\.", re.I
)

_OTHER_COHORT = re.compile(
    r"In addition to the Discovery and Prevalence Screen samples, (?P<n>\d+) other GBMs "
    r"were analyzed for IDH1 mutations, revealing (?P<k>\d+|six) tumors with somatic mutations "
    r"affecting R132\.", re.I
)

SECONDARY_IDH1_CLAIM = re.compile(
    r"Second, mutations in IDH1 were found in nearly all of the patients with secondary GBMs "
    r"\(mutations in (?P<k>\d+) of (?P<n>\d+) secondary GBM patients, as compared to "
    r"(?P<base_k>\d+) of (?P<base_n>\d+) patients with primary GBMs, P < "
    r"(?P<p>\d+(?:\.\d+)?), binomial test\)\.", re.I
)

COPY_NUMBER_CLAIM = re.compile(
    r"We identified a total of (?P<amplifications>[\d,]+) amplifications "
    r"\(table S5\) and (?P<deletions>[\d,]+) homozygous deletions "
    r"\(table S6\) in the (?P<n>\d+) samples used in the Discovery Screen "
    r"\(Table 1\)\.", re.I
)


def copy_number_main_table_components(text, bundle, source):
    """Cross-check the claim against the article's Table 1 summary.

    This verifies internal agreement of the reported aggregate and its sum; it
    does not reconstruct the event lists in the unavailable Tables S5/S6.
    """
    claim = COPY_NUMBER_CLAIM.fullmatch(text.strip())
    if not claim:
        return None

    def pending(reason, citations=()):
        return [Component("Concordancia de copy number con Table 1", OPEN, reason,
                          list(dict.fromkeys([source, *citations])),
                          "reported_table_concordance")]

    pages = []
    for page in bundle.main_pdf.pages:
        text_norm = re.sub(r"\s+", " ", page.text).strip()
        if (re.search(r"Table\s+1\s*\.\s*Summary of genomic analyses", text_norm, re.I)
                and re.search(r"Copy number analysis", text_norm, re.I)):
            pages.append((page, text_norm))
    if len(pages) != 1:
        return pending("No se pudo localizar una única Table 1 con su sección de copy number.")

    page, page_text = pages[0]
    start = re.search(r"Copy number analysis", page_text, re.I)
    section = page_text[start.end():]
    labels = {
        "total": r"Number of copy number alterations identified\s*\(n\s*=\s*(?P<n>[\d,]+)\s*samples\)\s*(?P<value>[\d,]+)",
        "amplifications": r"\bAmplifications\s+(?P<value>[\d,]+)",
        "deletions": r"\bHomozygous deletions\s+(?P<value>[\d,]+)",
    }
    found = {}
    for key, pattern in labels.items():
        matches = list(re.finditer(pattern, section, re.I))
        if len(matches) != 1:
            return pending(f"La fila {key} de Table 1 no se identificó de forma única.")
        found[key] = matches[0].groupdict()

    n = int(claim.group("n").replace(",", ""))
    amp = int(claim.group("amplifications").replace(",", ""))
    dele = int(claim.group("deletions").replace(",", ""))
    table_n = int(found["total"]["n"].replace(",", ""))
    table_total = int(found["total"]["value"].replace(",", ""))
    table_amp = int(found["amplifications"]["value"].replace(",", ""))
    table_dele = int(found["deletions"]["value"].replace(",", ""))
    cite = bundle.registry.register_citation(bundle.main_pdf.rel_path,
                                              f"p.{page.page} Table 1 · Copy number analysis")
    cites = list(dict.fromkeys([source, cite]))
    if (n, amp, dele) != (table_n, table_amp, table_dele) or table_amp + table_dele != table_total:
        return [Component(
            "Concordancia de copy number con Table 1", NO,
            f"El pasaje informa {amp} amplificaciones y {dele} deleciones en n={n}; "
            f"Table 1 informa {table_amp}, {table_dele} y total {table_total} en n={table_n}. "
            f"Suma de la tabla: {table_amp}+{table_dele}={table_amp + table_dele}.",
            cites, "reported_table_concordance")]

    return [Component(
        "Concordancia de copy number con Table 1", YES,
        f"Table 1 informa {table_amp} amplificaciones, {table_dele} deleciones y "
        f"{table_total} alteraciones en los mismos {table_n} tumores; "
        f"{table_amp}+{table_dele}={table_total}. El resumen publicado coincide con el pasaje. "
        "Esto verifica la concordancia del agregado en el artículo, pero no reconstruye ni recontó "
        "los eventos individuales de las Tables S5/S6, ausentes del paquete.",
        cites, "reported_table_concordance")]


def secondary_idh1_pvalue_reproduced(text, components):
    """Whether the claim-specific operator has already checked its P bound.

    The generic P-value fallback must not add a second, unresolved copy of the
    same test after this operator has recomputed both possible tails.
    """
    return bool(
        SECONDARY_IDH1_CLAIM.fullmatch(text.strip())
        and any(part.measurement == "Enriquecimiento binomial IDH1"
                and part.verdict == YES for part in (components or ()))
    )


def total_idh1_aggregate_components(text, bundle, source):
    """Check the combined count as a sum of explicitly disjoint reported cohorts.

    This is an aggregate reconciliation, not a patient-level reconstruction of
    the missing additional cohort. The distinction is included in the result.
    """
    claim = TOTAL_IDH1_CLAIM.fullmatch(text.strip())
    if not claim:
        return None

    def pending(reason, cites=()):
        return [Component("Reconciliación agregada de IDH1", OPEN, reason,
                          list(dict.fromkeys([source, *cites])))]

    tables = [t for t in bundle.tables
              if t.rel_path == "data/table_2_frequently_altered_genes.csv"
              and t.source_kind == "csv"
              and {"gene", "point_mutation_tumor_count"} <= set(t.df.columns)]
    if len(tables) != 1:
        return pending("Falta la Tabla 2 local con el conteo de mutaciones del Prevalence Screen.")
    table = tables[0]
    rows = table.df[table.df["gene"].astype(str).str.strip().str.upper().eq("IDH1")]
    table_cite = data_citation(bundle, table)
    if len(rows) != 1:
        return pending("La Tabla 2 no contiene una única fila IDH1.", [table_cite])
    point = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*",
                         str(rows.iloc[0]["point_mutation_tumor_count"]))
    if not point:
        return pending("El conteo IDH1 de la Tabla 2 no tiene la forma k/n.", [table_cite])
    prevalence_k, prevalence_n = map(int, point.groups())

    other_matches = []
    for page in bundle.main_pdf.pages:
        normalized = re.sub(r"\s+([,.;:])", r"\1", " ".join(page.text.split()))
        match = _OTHER_COHORT.search(normalized)
        if match:
            other_matches.append((page, match))
    if len(other_matches) != 1:
        return pending("No se identificó de forma única en el artículo el conteo del grupo adicional de 44.",
                       [table_cite])
    page, other = other_matches[0]
    other_n = int(other.group("n"))
    other_k = {"six": 6}.get(other.group("k").casefold(), None)
    if other_k is None:
        other_k = int(other.group("k"))
    other_cite = bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page.page}")

    calculated_k = prevalence_k + other_k
    calculated_n = prevalence_n + other_n
    calculated_pct = Decimal(100 * calculated_k) / Decimal(calculated_n)
    printed_pct = Decimal(claim.group("pct"))
    unit = Decimal(1).scaleb(printed_pct.as_tuple().exponent)
    rounded_pct = calculated_pct.quantize(unit, rounding=ROUND_HALF_UP)
    expected_k, expected_n = int(claim.group("mutated")), int(claim.group("total"))
    all_cites = [source, table_cite, other_cite]

    if (expected_k, expected_n, printed_pct) != (calculated_k, calculated_n, rounded_pct):
        return [Component(
            "Reconciliación agregada de IDH1", NO,
            f"La suma de los agregados publicados es {prevalence_k}+{other_k}="
            f"{calculated_k} de {prevalence_n}+{other_n}={calculated_n} ({calculated_pct:.4f}%, "
            f"redondeado {rounded_pct}%). El pasaje afirma {expected_k}/{expected_n} ({printed_pct}%).",
            all_cites, "derived_from_results")]

    return [Component(
        "Reconciliación agregada de IDH1", YES,
        f"La Tabla 2 informa {prevalence_k}/{prevalence_n} IDH1-mutados en el Prevalence Screen; "
        f"el texto identifica {other_k}/{other_n} en una cohorte adicional y disjunta. "
        f"Suma: {calculated_k}/{calculated_n} = {calculated_pct:.4f}%, que redondea a {rounded_pct}%. "
        "Se reconciliaron estadísticas agregadas del artículo; no se rehizo la llamada IDH1 por paciente "
        "en los 44 casos adicionales.",
        all_cites, "derived_from_results")]


def secondary_idh1_binomial_components(text, bundle, source):
    """Recompute the stated binomial bound from the two published cohort rates."""
    claim = SECONDARY_IDH1_CLAIM.fullmatch(text.strip())
    if not claim:
        return None

    def pending(reason, cites=()):
        return [Component("Enriquecimiento binomial IDH1", OPEN, reason,
                          list(dict.fromkeys([source, *cites])))]

    mutated, n_secondary, primary_mutated, n_primary = map(
        int, (claim.group("k"), claim.group("n"), claim.group("base_k"), claim.group("base_n")))
    threshold = float(claim.group("p"))
    if min(mutated, primary_mutated) < 0 or min(n_secondary, n_primary) <= 0 \
            or mutated > n_secondary or primary_mutated > n_primary or not (0 < threshold < 1):
        return pending("Los agregados publicados no forman dos proporciones válidas.")

    tables = [t for t in bundle.tables if t.source_kind == "pdf_table"
              and re.search(r"patients with IDH1 mutations\b", t.title_note, re.I)
              and {"Patient ID", "Secondary GBM^"} <= set(t.df.columns)]
    if len(tables) != 1:
        return pending("Falta la Tabla 4 única con IDs IDH1 y estado de GBM secundario.")
    table = tables[0]
    ids = table.df["Patient ID"].astype(str).str.strip()
    statuses = table.df["Secondary GBM^"].astype(str).str.strip().str.casefold()
    cite_table = bundle.registry.register_citation(table.rel_path, table.locator_string)
    if ids.empty or ids.eq("").any() or ids.duplicated().any() \
            or not statuses.isin({"yes", "no", "unknown"}).all():
        return pending("La Tabla 4 tiene IDs repetidos/vacíos o estados secundarios no interpretables.",
                       [cite_table])
    observed_secondary = int(statuses.eq("yes").sum())
    if observed_secondary != mutated:
        return [Component("Enriquecimiento binomial IDH1", NO,
                          f"Tabla 4: {observed_secondary} IDs IDH1 con GBM secundario; el pasaje informa {mutated}/{n_secondary}.",
                          [source, cite_table], "derived_from_results")]

    p0 = primary_mutated / n_primary
    p_one = float(binom.sf(mutated - 1, n_secondary, p0))
    p_two = float(binomtest(mutated, n_secondary, p0, alternative="two-sided").pvalue)
    table_cite = bundle.registry.register_citation(table.rel_path, table.locator_string)
    state = YES if max(p_one, p_two) < threshold else NO
    return [Component(
        "Enriquecimiento binomial IDH1", state,
        f"La Tabla 4 confirma {mutated} casos mutados con GBM secundario; los agregados publicados son "
        f"{mutated}/{n_secondary} frente a {primary_mutated}/{n_primary}. Usando la tasa primaria "
        f"p₀={primary_mutated}/{n_primary} como el referente declarado por la comparación, la prueba "
        f"binomial exacta da P unilateral={p_one:.6g} y bilateral={p_two:.6g}; ambos se comparan con "
        f"el límite publicado {threshold:g}. Se recalculó desde agregados publicados, no desde la cohorte "
        "individual completa; el paper no distingue la cola de la prueba.",
        [source, cite_table], "derived_from_results")]
