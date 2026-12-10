"""Exact conditional exclusivity, with integer dynamic programming.

Null: each gene's k positive labels are an independent uniform k-subset of
the n labelled samples. Gene margins are fixed, sample burdens are not.
Statistic T: samples with exactly one alteration (CoMEt, equation 3).
We use the inclusive exact tail, not CoMEt's mid-P score or its search/MCMC.
https://doi.org/10.1186/s13059-015-0700-7

This is a new, explicitly conditional analysis, NEVER a reproduction of an
unspecified original test. It cannot change a claim's verdict/components.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb, prod
from numbers import Integral
import re

from engine.verification.pathways import pathway_counts


class ExactBudgetExceeded(ValueError):
    """No result is emitted when exact computation exceeds its declared scope."""


def _int(value, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(label + ' must be an integer')
    return int(value)


def _allocations(histogram, remaining):
    """Ways of placing the next gene into occupancy classes, with weights."""
    if len(histogram) == 1:
        if 0 <= remaining <= histogram[0]:
            yield (remaining,), comb(histogram[0], remaining)
        return
    low = max(0, remaining - sum(histogram[1:]))
    for first in range(low, min(histogram[0], remaining) + 1):
        for rest, weight in _allocations(histogram[1:], remaining-first):
            yield (first,) + rest, comb(histogram[0], first) * weight


@lru_cache(maxsize=512)
def _distribution(n, margins, max_states, max_transitions):
    states = {(n,): 1}
    transitions = 0
    # h[j] = number of samples carrying exactly j of the processed genes.
    # Future independent columns depend on this histogram, not gene labels.
    for margin in margins:
        next_states = defaultdict(int)
        for hist, count in states.items():
            for take, weight in _allocations(hist, margin):
                transitions += 1
                if transitions > max_transitions:
                    raise ExactBudgetExceeded('transition budget exceeded')
                updated = (hist[0]-take[0],) + tuple(
                    hist[j]-take[j]+take[j-1] for j in range(1, len(hist))
                ) + (take[-1],)
                next_states[updated] += count * weight
                if len(next_states) > max_states:
                    raise ExactBudgetExceeded('state budget exceeded')
        states = next_states
    distribution = defaultdict(int)
    for hist, weight in states.items():
        distribution[hist[1]] += weight
    denominator = prod(comb(n, k) for k in margins)
    if sum(distribution.values()) != denominator:
        raise ArithmeticError('exact mass conservation failed')
    return tuple(sorted(distribution.items())), denominator


def exact_distribution(n, margins, *, max_states=100_000, max_transitions=2_000_000):
    n = _int(n, 'n')
    margins = tuple(_int(k, 'margin') for k in margins)
    max_states = _int(max_states, 'max_states')
    max_transitions = _int(max_transitions, 'max_transitions')
    if n < 1 or len(margins) < 2 or any(k < 0 or k > n for k in margins):
        raise ValueError('invalid cohort or gene margins')
    if max_states < 1 or max_transitions < 1:
        raise ValueError('budgets must be positive')
    if n > 200 or len(margins) > 8:
        raise ExactBudgetExceeded('exact scope: at most 200 samples and 8 genes per set')
    counts, denominator = _distribution(n, tuple(sorted(margins)), max_states, max_transitions)
    return dict(counts), denominator


def _matrix(rows):
    rows = [tuple(row) for row in rows]
    if not rows or len(rows[0]) < 2 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('a rectangular sample-by-gene matrix is required')
    if any(not isinstance(v, (Integral, bool)) or v not in (0, 1) for row in rows for v in row):
        raise ValueError('matrix must contain explicit binary observations, without missing values')
    return rows


def exclusivity_test(rows):
    rows = _matrix(rows)
    n = len(rows)
    margins = [sum(row[j] for row in rows) for j in range(len(rows[0]))]
    observed = sum(sum(row) == 1 for row in rows)
    distribution, denominator = exact_distribution(n, margins)
    numerator = sum(weight for t, weight in distribution.items() if t >= observed)
    p = Fraction(numerator, denominator)
    return {'n': n, 'margins': margins, 'exactly_one': observed,
            'multiple': sum(sum(row) > 1 for row in rows),
            'expected_exactly_one': float(Fraction(sum(t*w for t,w in distribution.items()), denominator)),
            'tail_assignments': numerator, 'all_assignments': denominator,
            'p_numerator': p.numerator, 'p_denominator': p.denominator, 'p_value': float(p),
            'null_distribution': [{'exactly_one': t, 'assignments': weight} for t,weight in distribution.items()]}


def _p(result):
    return Fraction(result['p_numerator'], result['p_denominator'])


def holm(p_values):
    """Holm step-down adjusted P; the entire prespecified family stays in."""
    p_values = [Fraction(p) for p in p_values]
    if any(p < 0 or p > 1 for p in p_values):
        raise ValueError('invalid P value')
    result = [Fraction(1)] * len(p_values)
    running = Fraction(0)
    for rank, index in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        running = max(running, min(Fraction(1), (len(p_values)-rank)*p_values[index]))
        result[index] = running
    return result


def global_test(results):
    """Sum of T, conditional on independent columns in disjoint gene sets.

    Caller must ensure sets are disjoint. This is a global test; it does not
    assert significance in every pathway, nor adjust exploratory selection.
    """
    distribution = {0: 1}
    denominator, observed = 1, 0
    for result in results:
        updated = defaultdict(int)
        for a, count in distribution.items():
            for row in result['null_distribution']:
                updated[a+row['exactly_one']] += count*row['assignments']
        distribution = updated
        denominator *= result['all_assignments']
        observed += result['exactly_one']
    p = Fraction(sum(w for t,w in distribution.items() if t >= observed), denominator)
    return {'statistic': 'sum of exactly-one counts across disjoint pathways',
            'observed': observed, 'p_numerator': p.numerator, 'p_denominator': p.denominator,
            'p_value': float(p)}


def analyze_pathways(table):
    counts = pathway_counts(table)
    if counts is None:
        raise ValueError('incomplete or inconsistent pathway table')
    # No double use of a gene in the joint null; identifier collisions also
    # preclude an unambiguous leave-one-subject-out analysis.
    genes = [gene for group in counts.values() for gene in group['genes']]
    ids = table.df['Tumor sample'].astype(str).str.strip().str.upper().tolist()
    if len(genes) != len(set(genes)) or len(ids) != len(set(ids)):
        raise ValueError('overlapping genes or ambiguous sample identifiers')
    matrices, results = {}, []
    for group, data in counts.items():
        columns = [group+'::'+g for g in data['genes']]
        matrix = table.df[columns].ne('').astype(int).values.tolist()
        matrices[group] = matrix
        result = exclusivity_test(matrix)
        result.update({'pathway': group, 'genes': data['genes']})
        results.append(result)
    for result, adjusted in zip(results, holm([_p(r) for r in results])):
        result['p_holm'] = float(adjusted)
        result['p_holm_fraction'] = str(adjusted)
    sensitivity = []
    if len(ids) > 1:
        for index, sample in enumerate(ids):
            deleted = [exclusivity_test(matrix[:index]+matrix[index+1:]) for matrix in matrices.values()]
            adjusted = holm([_p(r) for r in deleted])
            sensitivity.append({'omitted_sample': sample,
                                'pathways': {group: {'p_value': r['p_value'], 'p_holm': float(p)}
                                             for group,r,p in zip(matrices,deleted,adjusted)},
                                'global_p_value': global_test(deleted)['p_value']})
    return {
        'status': 'conditional_reanalysis',
        'title': 'Exclusión mutua: prueba exacta y sensibilidad por tumor',
        'method': 'Programación dinámica de histogramas de ocupación; cola exacta inclusiva T ≥ observado (ecuación 3 de CoMEt); enteros y fracciones racionales.',
        'method_reference': 'https://doi.org/10.1186/s13059-015-0700-7',
        'null_hypothesis': 'Para cada gen se fija su número de tumores alterados. Sus etiquetas se distribuyen uniformemente entre los tumores, independientemente de los demás genes.',
        'statistic': 'T = número de tumores con exactamente un gen alterado dentro de la vía. Se incluyen empates en la cola.',
        'multiplicity': 'Holm sobre todas las vías de esta tabla; no corrige otras vías que los autores pudieran haber explorado. El contraste global se muestra por separado.',
        'limitations': 'No se conoce la prueba original. Este reanálisis no verifica ni contradice su P. Supone intercambiabilidad de tumores y no conserva su carga mutacional total. No se excluyen tumores para obtener significación. La eliminación de cada tumor es una sensibilidad, no un intervalo de confianza.',
        'changes_verdict': False, 'sample_ids': ids,
        'pathways': results, 'global_test': global_test(results),
        'leave_one_out': sensitivity,
    }


def attach_exact_analyses(bundle, review):
    """Bind the literal claim, its cited page and a unique local table."""
    if bundle.main_pdf is None:
        return
    full = ' '.join(bundle.main_pdf.full_text.split())
    cache = {}
    for claim in review.claims:
        text = ' '.join(claim.claim_text.split())
        refs = set(re.findall(r'\bTable\s+(\d+)\b', text))
        if not re.search(r'\bmutually exclusive\b', text, re.I) or len(refs) != 1 or full.count(text) != 1:
            continue
        pages = [p for p in bundle.main_pdf.pages if text in ' '.join(p.text.split())]
        if len(pages) != 1 or not re.search(r'\bpaper\.pdf p\.'+str(pages[0].page)+r'\b', claim.source_citation):
            continue
        tables = [t for t in bundle.tables if t.rel_path == 'paper.pdf'
                  and '(pathway records)' in t.sheet_or_object
                  and re.match(r'Table\s+'+next(iter(refs))+r'\.', t.title_note)]
        if len(tables) != 1:
            continue
        table = tables[0]
        citation = bundle.registry.register_citation(table.rel_path, table.locator_string)
        if not bundle.registry.validate_citation(citation):
            continue
        if citation not in cache:
            try:
                cache[citation] = analyze_pathways(table)
            except (ValueError, ArithmeticError) as exc:
                cache[citation] = {'status': 'unavailable', 'title': 'Prueba exacta no ejecutada',
                                   'reason': str(exc), 'changes_verdict': False}
        claim.statistical_reanalyses.append({**cache[citation], 'citations': [citation, claim.source_citation]})
