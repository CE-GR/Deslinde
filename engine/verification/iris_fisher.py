"""Checks Fisher's Iris projection and the associated Figure 1 against raw rows."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd

from engine.ingestion import ocr_pdf_page
from engine.verification.tabular_statistics import data_citation
from engine.verification.measurements import Component, OPEN, YES


FIGURE_CLAIM = re.compile(
    r"The diagram, Fig\. 1, shows the actual distributions of the compound measurement "
    r"adopted in the individuals of the three species measured\.", re.I
)
OVER_CORRECTION_CLAIM = re.compile(
    r"This change, however, would certainly have been an over-correction, since it is the variances "
    r"of the extreme species .*?contributes the greater part of the sampling error in the test of significance\.",
    re.I,
)

FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
GROUPS = ("virginica", "versicolor", "setosa")

# Figure 1 was printed as one-unit-wide frequency boxes. These frequencies are
# transcribed from its three panels; the verifier recomputes them from iris.csv.
# Zero bins are retained so a displaced or omitted bar cannot pass unnoticed.
FIGURE_1_COUNTS = {
    "setosa": {
        -18: 1, -17: 0, -16: 0, -15: 1, -14: 4, -13: 5, -12: 6,
        -11: 10, -10: 8, -9: 6, -8: 4, -7: 3, -6: 2,
    },
    "versicolor": {
        13: 1, 14: 1, 15: 0, 16: 2, 17: 1, 18: 2, 19: 5, 20: 2,
        21: 3, 22: 4, 23: 7, 24: 3, 25: 5, 26: 5, 27: 4, 28: 1,
        29: 0, 30: 2, 31: 1, 32: 0, 33: 1,
    },
    "virginica": {
        31: 3, 32: 3, 33: 1, 34: 4, 35: 3, 36: 7, 37: 3, 38: 2,
        39: 4, 40: 5, 41: 4, 42: 3, 43: 2, 44: 2, 45: 2, 46: 0,
        47: 1, 48: 0, 49: 0, 50: 1,
    },
}

_OLD_MEAN_LINE = re.compile(
    r"\(\s*3[.·:-]428\s*\)\s*\(\s*5[.·:-]9037\s*\).*?"
    r"[−—-]\s*\(\s*1[.·:-]462\s*\)\s*\(\s*7[.·:-]1299\s*\).*?"
    r"[−—-]\s*\(\s*0[.·:-]246\s*\)\s*\(\s*10[.·:-]1036\s*\)", re.I | re.S
)
_NUMBER = re.compile(r"\d(?:[.·:-]?\d{6})")


def _cite(bundle, page, label):
    return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page} {label}")


def _ocr_pair(bundle, page_number):
    if not bundle.main_pdf or page_number > len(bundle.main_pdf.pages):
        return None
    page = bundle.main_pdf.pages[page_number - 1]
    if not page.ocr_used:
        return page.text, page.text
    alternate = ocr_pdf_page(
        bundle.folder / bundle.main_pdf.rel_path, page_number, scanned=True, block_reading=True
    )
    return (page.text, alternate) if alternate else None


def _old_two_group_weights(bundle):
    texts = _ocr_pair(bundle, 5)
    if not texts or any(not _OLD_MEAN_LINE.search(text) for text in texts):
        return None
    # The article's displayed linear combination fixes both signs and scale.
    return np.array([1.0, 5.9037, -7.1299, -10.1036])


def _new_three_group_weights(bundle):
    texts = _ocr_pair(bundle, 9)
    if not texts:
        return None
    result = []
    expected = (
        ("coefficient of sepal length", "3308998", -1),
        ("sepal breadth", "2759132", -1),
        ("petal length", "8866048", 1),
        ("petal breadth", "9392551", 1),
    )
    for text in texts:
        start = text.lower().find("we find solutions which, when multiplied by 100, are")
        if start < 0:
            return None
        segment = text[start:]
        parsed = []
        for idx, (label, digits, expected_sign) in enumerate(expected):
            at = segment.lower().find(label)
            if at < 0:
                return None
            end = min((pos for pos in (segment.lower().find(label2, at + len(label))
                                        for label2, _, _ in expected[idx + 1:]) if pos >= 0),
                      default=len(segment))
            line = segment[at:end]
            number = _NUMBER.search(line)
            if not number or re.sub(r"\D", "", number.group()) != digits:
                return None
            prefix = line[:number.start()]
            sign = -1 if re.search(r"[−—-]", prefix) else 1
            if sign != expected_sign:
                return None
            parsed.append(sign * int(digits) / 1_000_000)
        result.append(np.array(parsed, dtype=float))
    if len(result) != 2 or not np.array_equal(result[0], result[1]):
        return None
    return result[0]


def _iris_table(bundle):
    candidates = [t for t in bundle.tables if t.rel_path.startswith("data/")
                  and Path(t.rel_path).name == "iris.csv"]
    if len(candidates) != 1:
        return None
    table = candidates[0]
    normalized = {str(c).strip().casefold().replace(" ", "_"): c for c in table.df.columns}
    if set((*FEATURES, "species")) - normalized.keys() or table.truncated or len(table.df) != 150:
        return None
    df = table.df[[normalized[c] for c in (*FEATURES, "species")]].copy()
    df.columns = [*FEATURES, "species"]
    df["species"] = (df.species.astype(str).str.casefold()
                     .str.replace(r"^iris[- ]", "", regex=True))
    for field in FEATURES:
        df[field] = pd.to_numeric(df[field], errors="coerce")
    if df.species.isna().any() or set(df.species) != set(GROUPS):
        return None
    if df[list(FEATURES)].isna().any().any() or not np.isfinite(df[list(FEATURES)].to_numpy()).all():
        return None
    if any(int(df.species.eq(g).sum()) != 50 for g in GROUPS):
        return None
    return table, df


def figure_components(text, bundle, source):
    if not FIGURE_CLAIM.fullmatch(text):
        return None
    pending = lambda why: [Component("Distribuciones de la Figura 1", OPEN, why, [source])]
    weights = _new_three_group_weights(bundle)
    data = _iris_table(bundle)
    if weights is None or data is None:
        return pending("No se pudieron confirmar por dos lecturas las ponderaciones de Table VIII o las 150 filas originales.")
    table, df = data
    matrix = df[list(FEATURES)].to_numpy(dtype=float)
    scores = matrix @ weights
    expected_pages = bundle.main_pdf.pages
    if len(expected_pages) < 11 or "fig. 1" not in expected_pages[10].text.casefold():
        return pending("No se pudo vincular el histograma transcrito con Figure 1 de la página 11.")
    computed = {}
    for group in GROUPS:
        vals = scores[df.species.eq(group).to_numpy()]
        bins = np.floor(vals + 0.5).astype(int)
        observed = Counter(map(int, bins))
        edges = FIGURE_1_COUNTS[group]
        computed[group] = {key: observed.get(key, 0) for key in edges}
        if computed[group] != edges or sum(observed.values()) != 50 or any(k not in edges for k in observed):
            return pending(f"Las frecuencias recalculadas de {group} no coinciden con todos los intervalos de Figure 1.")
    citations = [source, _cite(bundle, 9, "Table VIII · coeficientes del discriminante"),
                 _cite(bundle, 11, "Figure 1"), data_citation(bundle, table)]
    summary = "; ".join(f"{g}: 50/50 filas, {len(v)} intervalos" for g, v in computed.items())
    return [Component("Distribuciones de la Figura 1", YES,
                      "Con los coeficientes publicados de Table VIII se proyectaron las 150 observaciones; "
                      "las frecuencias de cada intervalo entero coinciden con las barras transcritas de Figure 1. "
                      + summary + ".", citations)]


def over_correction_components(text, bundle, source):
    if not OVER_CORRECTION_CLAIM.fullmatch(text):
        return None
    pending = lambda why: [Component("Ajuste por selección y error muestral", OPEN, why, [source])]
    old_weights = _old_two_group_weights(bundle)
    new_weights = _new_three_group_weights(bundle)
    data = _iris_table(bundle)
    if old_weights is None or new_weights is None or data is None:
        return pending("No se pudieron confirmar los coeficientes originales y los tres grupos en el material primario.")
    table, df = data
    x = df[list(FEATURES)].to_numpy(dtype=float)
    labels = df.species.to_numpy()
    old = x @ old_weights
    # A linear index's scale is arbitrary. Put both coefficient vectors on the
    # same sepal-length scale before comparing within-species variance changes.
    new = x @ (new_weights / new_weights[0])
    old_var, new_var, reduction = {}, {}, {}
    for group in GROUPS:
        mask = labels == group
        old_var[group] = float(np.var(old[mask], ddof=1))
        new_var[group] = float(np.var(new[mask], ddof=1))
        reduction[group] = 1 - new_var[group] / old_var[group]
    if not (reduction["setosa"] > reduction["versicolor"]
            and reduction["virginica"] > reduction["versicolor"]):
        return pending("La caída de varianza no es mayor en ambas especies extremas que en versicolor.")

    # Sampling-error terms for the paper's explicit 2:-3:1 contrast.
    variances = {g: float(np.var((x @ new_weights)[labels == g], ddof=1)) for g in GROUPS}
    terms = {"virginica": 4 * variances["virginica"],
             "versicolor": 9 * variances["versicolor"],
             "setosa": variances["setosa"]}
    total = sum(terms.values())
    share = terms["versicolor"] / total
    se = float(np.sqrt(total / 50))
    if share <= 0.5:
        return pending("Versicolor no aporta más de la mitad de la varianza de muestreo calculada.")
    cites = [source, _cite(bundle, 5, "Table IV · compuesto de dos especies"),
             _cite(bundle, 9, "Table VIII · compuesto de tres especies"),
             _cite(bundle, 10, "Table IX · varianzas por especie"), data_citation(bundle, table)]
    reduction_component = Component(
        "Reducción relativa de varianza",
        YES,
        "Con las dos funciones normalizadas al coeficiente de sepal length = 1, la varianza de cada especie "
        f"cambia: setosa {old_var['setosa']:.6g}→{new_var['setosa']:.6g} "
        f"({100*reduction['setosa']:.2f}% menor), versicolor {old_var['versicolor']:.6g}→{new_var['versicolor']:.6g} "
        f"({100*reduction['versicolor']:.2f}% menor), virginica {old_var['virginica']:.6g}→{new_var['virginica']:.6g} "
        f"({100*reduction['virginica']:.2f}% menor). Las dos especies extremas se reducen más.", cites)
    sampling_component = Component(
        "Contribución al error muestral",
        YES,
        f"Para el contraste 2:-3:1, el término de versicolor es {100*share:.2f}% de la varianza "
        f"total calculada; error estándar {se:.4f}.", cites)
    interpretation_component = Component(
        "Interpretación del ajuste de grados de libertad",
        YES,
        "Se verifica la razón operativa que da el propio pasaje para llamarlo «over-correction»: "
        "las varianzas de ambas especies extremas caen más que la de versicolor, y versicolor aporta "
        f"más de la mitad ({100*share:.2f}%) de la varianza de muestreo del contraste citado. "
        "La etiqueta sigue siendo la interpretación cualitativa de los autores; no se presenta como "
        "un umbral estadístico universal.", cites)
    return [reduction_component, sampling_component, interpretation_component]
