"""Chequeos internos de formatos explícitos; no reproducen el estudio.

Las comprobaciones P usan discrepancias amplias y el intervalo de redondeo
del estadístico. Abstención ante ajustes/remuestreo o proporciones ponderadas.
Referencias: scipy.stats.{t,f,chi2,pearsonr}; no se infiere un test por su P.
"""
from __future__ import annotations

import math
import re

from scipy import stats

NUM = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?(?!\w|\.\d|[-+^⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺])"
OP = r"<=|>=|[=<>≤≥]"
P_PART = rf"[,;]\s*p\s*({OP})\s*({NUM})"
NONPARAMETRIC_OR_ADJUSTED = re.compile(
    r"\b(?:adjusted\s+p|p[- ]values?\s+(?:were\s+)?adjusted|corrected\s+p|"
    r"Bonferroni|Holm|Hochberg|FDR|false\s+discovery|permutation|randomization|"
    r"bootstrap|Spearman|Kendall|multiplicity)\b", re.I,
)
NON_INTEGER_PROPORTION = re.compile(
    r"\b(?:weighted|adjusted|estimated|approximately|about|roughly|imputed|"
    r"model[- ]based|survey|Kaplan|survival|average|mean|bootstrap)\b", re.I,
)


def _rounded_bounds(raw: str) -> tuple[float, float]:
    mantissa, _, exponent = raw.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    half = 0.5 * 10.0 ** (int(exponent or 0) - decimals)
    value = float(raw)
    return value - half, value + half


def _p_mismatch(op: str, reported: float, bounds: tuple[float, float], desc: str) -> str | None:
    lo, hi = bounds
    if not 0 <= reported <= 1:
        return None  # La factibilidad de desigualdades se comprueba por separado.
    # Deliberadamente no certifica diferencias pequeñas ni significancia marginal.
    if op in {"=", "<", "<=", "≤"} and reported < .01 and lo > .10:
        return f"Inconsistencia statcheck en {desc}: P calculado entre {lo:.4g} y {hi:.4g}, frente a P {op} {reported}."
    if op in {"=", ">", ">=", "≥"} and reported > .20 and hi < .01:
        return f"Inconsistencia statcheck en {desc}: P calculado entre {lo:.4g} y {hi:.4g}, frente a P {op} {reported}."
    return None


def _t_p_bounds(low: float, high: float, df: float, text: str) -> tuple[float, float]:
    max_abs = max(abs(low), abs(high))
    min_abs = 0 if low <= 0 <= high else min(abs(low), abs(high))
    p_low, p_high = float(2 * stats.t.sf(max_abs, df)), float(2 * stats.t.sf(min_abs, df))
    if re.search(r"two[- ](?:sided|tailed)|bilateral", text, re.I):
        return p_low, p_high
    # Sin alternativa explícita, admite ambas direcciones unilaterales también.
    return p_low / 2, max(p_high, 1 - p_low / 2)


def check_claim_prose_consistency(text: str) -> str | None:
    """Primera inconsistencia detectable; None NO significa verificación.

    Requiere notación local explícita de estadístico/gl/P. Los IC de ratios
    solo se convierten a P si se identifica el método Wald en el pasaje.
    """
    text = text.replace("−", "-")
    superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
    text = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "10^" + m.group(1).translate(superscripts), text)
    # PDFs a menudo aplanan el exponente: P < 10−47. Solo normaliza
    # expresiones de P, nunca identificadores como IL-10 o restas generales.
    text = re.sub(
        rf"(\bp\s*(?:{OP})\s*)(?:(\d+(?:\.\d+)?)\s*[×x*·]\s*)?10\s*(?:\^\s*\{{?\s*([-+]?\d+)\s*\}}?|([-+]\d+))",
        lambda m: m.group(1) + (m.group(2) or "1") + "e" + (m.group(3) or m.group(4)),
        text, flags=re.I,
    )
    text = re.sub(rf"(\bp\s*(?:{OP})\s*)({NUM})\s*%", lambda m: m.group(1) + str(float(m.group(2)) / 100), text, flags=re.I)
    can_compare_p = not NONPARAMETRIC_OR_ADJUSTED.search(text)
    for pm in re.finditer(rf"\bp\s*({OP})\s*({NUM})", text, re.I):
        op, value = pm.group(1), float(pm.group(2))
        impossible = ((op == "=" and not 0 <= value <= 1)
                      or (op == "<" and value <= 0) or (op in {"<=", "≤"} and value < 0)
                      or (op == ">" and value >= 1) or (op in {">=", "≥"} and value > 1))
        if impossible:
            return f"Valor P imposible: P {op} {value}; ninguna probabilidad entre 0 y 1 cumple la expresión."

    # Intervalos explícitamente identificados: no asume que cualquier paréntesis
    # sea un IC al 95%, ni que bootstrap/perfil/exacto sea un intervalo Wald.
    ci_re = re.compile(
        rf"\b(?:OR|HR|RR|odds\s+ratio|hazard\s+ratio|relative\s+risk)\b\s*(?:was|=|of|:)?\s*"
        rf"({NUM})\s*\(\s*(\d+)\s*%\s*(?:confidence\s+interval|CI)[,:\s]+"
        rf"({NUM})\s*(?:to|[-–,])\s*({NUM})(?:\s*{P_PART})?\s*\)", re.I,
    )
    for m in ci_re.finditer(text):
        estimate, level, low, high = map(float, m.group(1, 2, 3, 4))
        if estimate <= 0 or low < 0 or high < low:
            return f"Intervalo de ratio inválido: estimación {estimate}, IC [{low}, {high}]."
        # Fuera de un IC puede ser válido con métodos de sesgo/remuestreo.
        is_wald = bool(re.search(r"\bWald\b", text, re.I))
        if is_wald and (estimate < low * .98 or estimate > high * 1.02):
            return f"Intervalo Wald inconsistente con la estimación: {estimate} fuera de [{low}, {high}]."
        if is_wald and level == 95 and low > 0 and high > low and m.group(5) and can_compare_p:
            se = (math.log(high) - math.log(low)) / (2 * stats.norm.ppf(.975))
            p = float(2 * stats.norm.sf(abs(math.log(estimate)) / se))
            if err := _p_mismatch(m.group(5), float(m.group(6)), (p, p), "IC 95% Wald (aproximación logarítmica)"):
                return err

    patterns = {
        "t": rf"\bt\s*\(\s*({NUM})\s*\)\s*=\s*({NUM})\s*{P_PART}",
        "F": rf"\bF\s*\(\s*({NUM})\s*,\s*({NUM})\s*\)\s*=\s*({NUM})\s*{P_PART}",
        "chi2": rf"(?:χ\s*[²2]|chi[-\s]*squared?|chi2)\s*\(\s*({NUM})(?:\s*[,;]\s*N\s*=\s*\d+)?\s*\)\s*=\s*({NUM})\s*{P_PART}",
        "r": rf"\br\s*\(\s*({NUM})\s*\)\s*=\s*({NUM})(?:\s*{P_PART})?",
    }
    for kind, pattern in patterns.items():
        for m in re.finditer(pattern, text, re.I):
            groups = m.groups()
            dfs = [float(v) for v in groups[:2 if kind == "F" else 1]]
            raw, op, p_raw = groups[-3:]
            val = float(raw)
            if kind in {"F", "chi2"} and val < 0 or kind == "r" and abs(val) > 1:
                return f"Estadístico {kind} matemáticamente imposible: {val}."
            if any(df <= 0 for df in dfs):
                return f"Grados de libertad imposibles en {kind}: {dfs}."
            if not p_raw or not can_compare_p:
                continue
            low, high = _rounded_bounds(raw)
            desc = f"{kind}({', '.join(groups[:len(dfs)])})={raw}"
            if kind == "t":
                bounds = _t_p_bounds(low, high, dfs[0], text)
            elif kind == "F":
                bounds = float(stats.f.sf(max(0, high), *dfs)), float(stats.f.sf(max(0, low), *dfs))
            elif kind == "chi2":
                bounds = float(stats.chi2.sf(max(0, high), dfs[0])), float(stats.chi2.sf(max(0, low), dfs[0]))
            else:
                def transform(r):
                    return math.copysign(math.inf, r) if abs(r) >= 1 else r * math.sqrt(dfs[0] / (1 - r*r))
                bounds = _t_p_bounds(transform(max(-1, low)), transform(min(1, high)), dfs[0], text)
            if err := _p_mismatch(op, float(p_raw), bounds, desc):
                return err

    # Solo conteos simples: ponderaciones/estimaciones no tienen granularidad 1/N.
    if NON_INTEGER_PROPORTION.search(text):
        return None
    for m in re.finditer(r"\b(\d{1,7})\s*(?:of|/)\s*(\d{1,7})\b[^.()]{0,40}?\(\s*(\d+(?:\.\d+)?)\s*%\s*\)", text, re.I):
        k, n = int(m.group(1)), int(m.group(2))
        if n == 0 or k > n:
            return f"Fracción de conteos imposible: {k}/{n}."
        lo, hi = _rounded_bounds(m.group(3))
        pct = 100 * k / n
        if not lo - 1e-9 <= pct <= hi + 1e-9:
            return f"Error aritmético interno en prosa: {k}/{n} = {pct:.5g}%, no {m.group(3)}%."

    units = r"patients|subjects|cases|controls|samples|individuals|participants|trials|runs|experiments|firms|schools|plots|specimens|observations|respondents|students|items|animals|mice|rats|colonies"
    for m in re.finditer(rf"\b(\d+(?:\.\d+)?)\s*%\s+of\s+(?:the\s+)?(\d+)\s+(?:{units})\b", text, re.I):
        n = int(m.group(2))
        if 5 <= n <= 80:
            low, high = _rounded_bounds(m.group(1))
            if math.ceil(max(0, low) * n / 100 - 1e-9) > math.floor(min(100, high) * n / 100 + 1e-9):
                return f"Inconsistencia GRIM de proporción simple: {m.group(1)}% de N={n} no admite conteo entero con el redondeo reportado."
    return None


# Exceedance probabilities for explicitly standardized ratios. Historical OCR
# often represents a raised decimal dot by a hyphen. Mark this reading as conditional.
_FREQ_COUNT = {"a":1, "one":1, "two":2, "three":3, "four":4, "five":5,
               "six":6, "seven":7, "eight":8, "nine":9, "ten":10}
_FREQ_NUMBER = r"(?:"+"|".join(_FREQ_COUNT)+r"|\d+)"
_FREQ = rf"(once|{_FREQ_NUMBER} times?) in ({_FREQ_NUMBER}) (million|thousand)"
_RATIO = r"(\d{1,2}[.·⋅-]\d{2,8})"
_NORMAL_RATES = re.compile(
    r"(?:The table of the (?:standard )?normal distribution(?: \([^)]{1,90}\))? shows that a ratio|"
    r"For the standard normal distribution, a ratio) "+_RATIO+r" is exceeded "+_FREQ+
    r", and "+_RATIO+r" (?:only )?"+_FREQ+r" trials\.",re.I)


def normal_tail_statement(text):
    return _NORMAL_RATES.fullmatch(text)


def normal_tail_components(match, page, source, alternate_ocr=""):
    from engine.verification.measurements import Component, YES, NO, OPEN

    def parse_n(value):
        return int(value) if value.isdigit() else _FREQ_COUNT[value]

    raw = match.group().lower()
    previous = " ".join(page.text.split()).partition(match.group())[0]
    if "standard normal distribution" not in raw and not re.search(
            r"ratio to the standard(?: deviation)? as estimated is [\d.·⋅-]+[.]\s*$", previous,re.I):
        return [Component("Distribución de referencia",OPEN,
                          "Falta establecer que el cociente se expresa en unidades de desviación estándar.",[source])]
    # On scanned pages the first OCR alone is not evidence of a numerical
    # contradiction. A second, independently segmented OCR pass must recover
    # the same two ratios and their stated frequencies before comparing them.
    confirmed = not page.ocr_used
    if page.ocr_used and alternate_ocr:
        alt = " ".join(alternate_ocr.split()).casefold()
        ratio1, freq1, den1, scale1, ratio2, freq2, den2, scale2 = (
            match[i].casefold() for i in range(1, 9)
        )
        def ratio_pattern(token):
            return re.escape(token).replace(r"\-", r"[.·⋅:-]")
        first = (ratio_pattern(ratio1) + r"\s+is exceeded\s+" + re.escape(freq1)
                 + r"\s+in\s+" + re.escape(den1) + r"\s+" + re.escape(scale1))
        second = (ratio_pattern(ratio2) + r"\s+only\s+" + re.escape(freq2)
                  + r"\s+in\s+" + re.escape(den2) + r"\s+" + re.escape(scale2))
        confirmed = bool(re.search(first, alt) and re.search(second, alt))

    parts=[]
    for start in (1,5):
        token, freq, multiple, scale = (match[i].lower() for i in range(start,start+4))
        ambiguous = "-" in token
        if ambiguous and not page.ocr_used:
            return [Component("Lectura del cociente",OPEN,"El guion del texto admite varias interpretaciones.",[source])]
        value = float(re.sub(r"[·⋅-]",".",token))
        num = 1 if freq=="once" else parse_n(freq.split()[0])
        den = parse_n(multiple)*(1_000_000 if scale=="million" else 1000)
        if not 0<num<den or not 0<value<15:
            return [Component("Frecuencia publicada",OPEN,"Cociente o frecuencia fuera del intervalo compatible.",[source])]
        expected_z=float(stats.norm.isf(num/den))
        tolerance=0.5*10**-(len(token)-re.search(r"[.·⋅-]",token).end())
        matches = abs(expected_z-value)<=tolerance+1e-12
        calc=(f"Cola superior normal estándar para z={value}: {stats.norm.sf(value)*den:.7g} "
              f"excedencias por {den:,} ensayos, frente a {num} en el pasaje. "
              f"Cuantil correspondiente a la frecuencia declarada: {expected_z:.8g}.")
        verdict=YES if matches else NO
        if page.ocr_used and not confirmed:
            verdict=OPEN
            calc+=f" Texto OCR «{token}». La comparación queda condicionada a la transcripción de cifras y frecuencias."
        elif page.ocr_used:
            calc += " La cifra y su frecuencia coinciden en dos lecturas OCR independientes del escaneo."
        parts.append(Component(f"Probabilidad de excedencia · {token}", verdict, calc, [source]))
    return parts
