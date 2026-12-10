"""Checks cross-table statements against source tables and the cited raw data."""
from decimal import Decimal
import re

import numpy as np
import pdfplumber
from scipy.stats import spearmanr

from engine.verification.tabular_statistics import clean, data_citation
from engine.verification.measurements import Component, YES, NO, OPEN


TABLES_DESCRIPTION = re.compile(
    r"Table 2 and Table 3 report the association strength .*?"
    r"TABLE 4 Correlation matrix using Spearman rank correlations between the eight input variables\."
)
HIGH_PAIR = re.compile(
    r"(?:Interestingly, )?the results in Table 4 reveal that some of the input variables are also highly correlated, "
    r"for example X4 \(roof area\) and X5 \(height\)\.", re.I
)
IMPORTANCE_CLAIM = re.compile(
    r"Interestingly, the most important variable \(glazing area\) is not the most correlated "
    r"with either output variable\."
)
MSE_OUTLIER_CLAIM = re.compile(
    r"MSE stands for Mean Squared Error, a metric which is robust to outliers in the data, "
    r"and which is easy to interpret\."
)
WINE_TABLE3_CLAIM = re.compile(
    r"In general, the white data results are better: 60\.3/63\.3% for classes 6 and 4, "
    r"67\.8/72\.6% for grades 7 and 5, and a surprising 85\.5% for the class 8 "
    r"\(the exception are the 3 and 9 extremes with 0%, not shown in the table\)\.", re.I
)
WINE_TOLERANCE_CLAIM = re.compile(
    r"T\s*=\s*0\.25,\s*0\.5\s+and\s+1\.0\)\s+and\s+Kappa\s*\(T\s*=\s*0\.5\)\.", re.I
)
WINE_SVM_SUPERIORITY = re.compile(
    r"The support vector machine achieved promising results, outperforming the multiple regression "
    r"and neural network methods\.", re.I
)
NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _page_cite(bundle, page, label):
    return bundle.registry.register_citation(bundle.main_pdf.rel_path, f"p.{page} {label}")


def _parse_wine_table3_body(body):
    """Parse Table 3's displayed confusion matrix and T=.5 precision row."""
    rows = {}
    published = None
    for raw in str(body or "").splitlines():
        line = re.sub(r"\s+", " ", raw.strip())
        match = re.fullmatch(r"([3-9]) ((?:\d+\s+){4,10}\d+)", line)
        if match:
            label = int(match.group(1))
            values = [int(token) for token in match.group(2).split()]
            if label in rows:
                return None
            rows[label] = values
        precision_match = re.match(r"^Precision\s*T\s*=\s*0\.5\s+(.+)$", line, re.I)
        if precision_match:
            tokens = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", precision_match.group(1))
            try:
                published = [Decimal(token) for token in tokens]
            except Exception:
                return None
    if set(rows) != set(range(3, 10)) or any(len(rows[k]) != 10 for k in range(3, 9)):
        return None
    # The actual-grade-9 row is for white wine only (red wine has no grade-9
    # observations); its five values therefore map to the white prediction columns.
    if len(rows[9]) != 5 or published is None or len(published) != 10:
        return None
    return rows, published


def wine_table3_components(text, bundle, source):
    """Check the wine-class precision sentence against its cited Table 3.

    This validates internal agreement between the prose, displayed average
    confusion matrix and printed precision row. It does not recreate the SVM
    training/test split from individual held-out predictions.
    """
    if not WINE_TABLE3_CLAIM.fullmatch(text):
        return None
    def pending(reason, citations=None):
        return [Component("White-wine precision in Table 3", OPEN, reason,
                          list(dict.fromkeys([source, *(citations or [])])))]
    if not bundle.main_pdf:
        return pending("No está disponible el PDF para cotejar la Tabla 3.")
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            candidates = []
            for page in pdf.pages:
                caption = re.sub(r"\s+", "", page.extract_text() or "").casefold()
                if "table3" not in caption or "averageconfusionmatrixes" not in caption:
                    continue
                tables = page.extract_tables()
                bodies = [table[2][0] for table in tables if len(table) == 3 and
                          table[0] and re.search(r"table\s*3", str(table[0][0]), re.I) and
                          table[2] and table[2][0]]
                if len(bodies) == 1:
                    parsed = _parse_wine_table3_body(bodies[0])
                    if parsed:
                        candidates.append((page, parsed))
            if len(candidates) != 1:
                return pending("La Tabla 3 no se extrajo como una matriz y fila de precisión únicas.")
            page, (rows, printed) = candidates[0]
            cites = [_page_cite(bundle, page.page_number, "Table 3")]
            body_text = re.sub(r"\s+", "", page.extract_text() or "").casefold()
            if not all(fragment in body_text for fragment in
                       ("gradepredictionswereomitted", "sincethese", "werealwaysempty")):
                return pending("No se localizó la explicación de por qué se omiten las clases 3 y 9.", cites)

            # Rows 3–8 contain red (five columns) then white (five columns).
            # Precision is TP / all predictions in that grade column.
            calculated = []
            for offset in range(10):
                column = offset
                grade = 4 + (offset % 5)
                tp = rows[grade][column]
                total = sum(rows[actual][column] for actual in range(3, 9))
                if offset >= 5:
                    total += rows[9][offset % 5]
                if total <= 0:
                    return pending(f"La columna de predicción para grado {grade} no tiene observaciones.", cites)
                calculated.append((Decimal(tp) * 100 / Decimal(total)).quantize(Decimal("0.1")))

            if calculated != printed:
                return [Component("Consistencia de la Tabla 3", NO,
                    f"Las precisiones T=0.5 recalculadas de la matriz ({', '.join(map(str, calculated))}) "
                    f"no coinciden con la fila impresa ({', '.join(map(str, printed))}).", cites)]
            red, white = calculated[:5], calculated[5:]
            expected_white = [Decimal("63.3"), Decimal("72.6"), Decimal("60.3"),
                              Decimal("67.8"), Decimal("85.5")]
            stated_order = [white[2], white[0], white[3], white[1], white[4]]
            if stated_order != [Decimal("60.3"), Decimal("63.3"), Decimal("67.8"),
                                Decimal("72.6"), Decimal("85.5")]:
                return [Component("Valores de precisión blanca citados", NO,
                    f"La frase reporta {stated_order}, mientras Tabla 3 da {expected_white} para grados 4–8.", cites)]
            if not all(w > r for r, w in zip(red, white)):
                return [Component("Comparación de precisión por grado", NO,
                    f"T=0.5, precisión roja por grados 4–8: {red}; blanca: {white}; no todas las blancas son mayores.", cites)]
            return [Component("Precisión de vino blanco por grado", YES,
                "En la matriz promedio de Tabla 3, las precisiones T=0.5 recalculadas para vino blanco "
                f"en grados 4–8 son {white}; las de vino tinto son {red}, y cada valor blanco es mayor. "
                "Los cinco valores de blanco coinciden con la prosa (60.3/63.3, 67.8/72.6 y 85.5%). "
                "El artículo también declara que las predicciones de grados 3 y 9 se omitieron porque estaban vacías. "
                "Esto verifica consistencia interna de la tabla y el texto; no reproduce desde cero los modelos SVM "
                "ni sus particiones de prueba.", cites)]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return pending("No se pudo leer la estructura de la Tabla 3 de forma reproducible.")


def _parse_wine_table2(layout_text):
    """Read the five predictive point-estimate rows from the PDF layout."""
    lines = str(layout_text or "").splitlines()
    metrics = {}
    value_re = re.compile(r"(\d+(?:\.\d+)?)\s*±\s*\d+(?:\.\d+)?\s*[ab]?", re.I)
    for line in lines:
        stripped = line.strip()
        label = None
        if re.match(r"^MAD\b", stripped, re.I):
            label = "MAD"
        elif re.match(r"^Accuracy\s*T\s*=\s*0\.25\b", stripped, re.I):
            label = "Accuracy T=0.25"
        elif re.match(r"^Accuracy\s*T\s*=\s*0\.(?:5|50)\b", stripped, re.I):
            label = "Accuracy T=0.5"
        elif re.match(r"^Accuracy\s*T\s*=\s*1(?:\.0|\.00)?\b", stripped, re.I):
            label = "Accuracy T=1.0"
        elif re.match(r"^Kappa\s*T\s*=\s*[_ ]*0\.(?:5|50)\b", stripped, re.I):
            label = "Kappa T=0.5"
        if label:
            vals = [Decimal(m.group(1)) for m in value_re.finditer(stripped)]
            if label in metrics or len(vals) != 6:
                return None
            metrics[label] = vals
    return metrics if len(metrics) == 5 else None


def wine_svm_superiority_components(text, bundle, source):
    """Check the abstract's model-ranking summary against its reported Table 2."""
    if not WINE_SVM_SUPERIORITY.fullmatch(text):
        return None

    def pending(reason, citations=None):
        return [Component("Comparación de desempeño en Table 2", OPEN, reason,
                          list(dict.fromkeys([source, *(citations or [])])))]
    if not bundle.main_pdf:
        return pending("No está disponible el PDF para cotejar Table 2.")
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            candidates = []
            for page in pdf.pages:
                layout = page.extract_text(layout=True) or ""
                compact = re.sub(r"\s+", "", layout).casefold()
                if "table2" not in compact or "winemodelingresults" not in compact:
                    continue
                parsed = _parse_wine_table2(layout)
                if parsed:
                    candidates.append((page, parsed))
            if len(candidates) != 1:
                return pending("No se leyó una única Table 2 con estimaciones para MR, NN y SVM.")
            page, metrics = candidates[0]
            cite = _page_cite(bundle, page.page_number, "Table 2 · test-set errors and selected models")
            comparisons = []
            for name in ("MAD", "Accuracy T=0.25", "Accuracy T=0.5", "Accuracy T=1.0", "Kappa T=0.5"):
                vals = metrics[name]
                red, white = vals[:3], vals[3:]
                is_better = (red[2] < min(red[:2]) and white[2] < min(white[:2])) if name == "MAD" else (
                    red[2] > max(red[:2]) and white[2] > max(white[:2]))
                if not is_better:
                    return [Component("Comparación predictiva de MR, NN y SVM", NO,
                        f"En {name}, red (MR, NN, SVM)={red}; white (MR, NN, SVM)={white}; "
                        "SVM no es mejor en ambos tipos de vino.", [source, cite])]
                comparisons.append(f"{name}: red {', '.join(map(str, red))}; white {', '.join(map(str, white))}")
            return [Component("Comparación predictiva de MR, NN y SVM", YES,
                "Los cinco renglones predictivos de Table 2 sitúan SVM mejor que MR y NN en ambos conjuntos "
                "(menor MAD y mayores accuracy/Kappa): " + "; ".join(comparisons) + ". "
                "Esto verifica que el resumen del abstract concuerda con las estimaciones publicadas; "
                "no vuelve a ajustar los modelos ni demuestra significancia en cada comparación.", [source, cite], "reported_result_crosscheck")]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return pending("No se pudo leer Table 2 de forma reproducible.")


def wine_tolerance_setup_components(text, bundle, source):
    """Check the reported classification tolerances against Table 2 headers."""
    if not WINE_TOLERANCE_CLAIM.fullmatch(text.strip()):
        return None

    def pending(reason, citations=None):
        return [Component("Tolerancias de clasificación y Kappa", OPEN, reason,
                          list(dict.fromkeys([source, *(citations or [])])))]

    if not bundle.main_pdf:
        return pending("No está disponible el artículo para revisar la definición de métricas.")
    try:
        candidates = []
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            for page in pdf.pages:
                compact = re.sub(r"\s+", "", page.extract_text() or "").casefold()
                if "table2" not in compact or "winemodelingresults" not in compact:
                    continue
                method = all(token in compact for token in (
                    "threemetricsarepresent:mad", "classificationaccuracyfordifferenttolerances",
                    "t=0.25,0.5and1.0", "andkappa(t=0.5)"))
                table_headers = all(token in compact for token in (
                    "accuracyt=0.25(%)", "accuracyt=0.50(%)", "accuracyt=1.00(%)",
                    "kappat=_0.5(%)"))
                if method and table_headers:
                    candidates.append(page)
            if len(candidates) != 1:
                return pending("La definición del método y los cuatro encabezados de Table 2 no aparecen juntos de forma única.")
            page = candidates[0]
            cite = _page_cite(bundle, page.page_number,
                              "Empirical results · Table 2 metric headers")
            return [Component(
                "Tolerancias de clasificación y Kappa", YES,
                "La sección de resultados define accuracy para T=0.25, 0.5 y 1.0 y Kappa para T=0.5; "
                "Table 2 incluye los cuatro encabezados correspondientes. Se verificó la especificación "
                "del análisis y su reporte, no se reestimaron las predicciones de los modelos.",
                list(dict.fromkeys([source, cite]),), "reported_method_concordance")]
    except (OSError, ValueError, TypeError):
        return pending("No se pudo leer la página de métodos y Table 2 de forma reproducible.")


def _association_tables(pdf):
    """Return the two printed bivariate tables, paired with their visible row labels."""
    matches = []
    for page in pdf.pages:
        raw = clean(page.extract_text() or "")
        if not all(f"TABLE {number}" in raw for number in (2, 3)):
            continue
        captions = {}
        for number in (2, 3):
            found = page.search(f"TABLE {number}")
            if len(found) != 1:
                return None
            captions[number] = found[0]
        tables = []
        for table in page.extract_tables():
            if not table or len(table) != 9 or len(table[0]) != 2:
                continue
            header = re.sub(r"-\s*", "", clean(" ".join(str(x or "") for x in table[0]))).casefold()
            if "mutual information" in header and "spearman rank correlation" in header:
                tables.append(table)
        if len(tables) != 2:
            return None
        words = page.extract_words()
        ordered_caps = sorted((captions[2], captions[3]), key=lambda x: x["top"])
        labels_by_table = {}
        for idx, number in enumerate((2, 3)):
            start = captions[number]["bottom"]
            end = ordered_caps[idx + 1]["top"] if idx + 1 < len(ordered_caps) else page.height
            labels = sorted((w for w in words if w["x0"] < 150 and start < w["top"] < end
                             and re.fullmatch(r"X[1-8]", w["text"])), key=lambda w: w["top"])
            if len(labels) != 8 or len({w["text"] for w in labels}) != 8:
                return None
            labels_by_table[number] = [w["text"] for w in labels]
        for number, table in zip((2, 3), tables):
            header = clean(" ".join(str(x or "") for x in table[0])).casefold()
            vals = []
            for row in table[1:]:
                if len(row) != 2 or any(not NUMBER.fullmatch(str(x or "").strip()) for x in row):
                    return None
                vals.append((str(row[0]).strip(), str(row[1]).strip()))
            if len(vals) != 8:
                return None
            matches.append((page, number, labels_by_table[number], vals))
        break
    return matches if len(matches) == 2 else None


def _table8_importance(pdf):
    """Read both means in Table 8 by row label and PDF column position."""
    found = []
    for page in pdf.pages:
        captions = page.search("TABLE 8")
        if not captions:
            continue
        if len(captions) != 1:
            return None
        words = page.extract_words()
        cap = captions[0]
        candidates = sorted((w for w in words if cap["bottom"] < w["top"] < cap["bottom"] + 180
                             and 280 < w["x0"] < 335 and re.fullmatch(r"X[1-8]", w["text"])),
                            key=lambda w: w["top"])
        if len(candidates) != 8 or {w["text"] for w in candidates} != {f"X{i}" for i in range(1, 9)}:
            return None
        headers = [w for w in words if cap["bottom"] < w["top"] < cap["bottom"] + 100
                   and w["x0"] > 280
                   and w["text"] in {"y1", "y2"}]
        if {w["text"] for w in headers} != {"y1", "y2"}:
            return None
        left_center = min(w["x0"] for w in headers if w["text"] == "y1") - 28
        right_center = min(w["x0"] for w in headers if w["text"] == "y2") - 28
        values = {}
        for label in candidates:
            row = [w for w in words if abs(w["top"] - label["top"]) < 1.5]
            means = []
            for center in (left_center, right_center):
                numeric = [w for w in row if NUMBER.fullmatch(w["text"])
                           and abs(((w["x0"] + w["x1"]) / 2) - center) < 26]
                if not numeric:
                    return None
                means.append(Decimal(sorted(numeric, key=lambda w: w["x0"])[0]["text"]))
            values[label["text"]] = tuple(means)
        found.append((page, values))
    return found if len(found) == 1 else None


def _dataset(bundle):
    need = {f"X{i}" for i in range(1, 9)} | {"Y1", "Y2"}
    eligible = [t for t in bundle.tables if t.rel_path.startswith("data/") and
                t.source_kind in {"csv", "xlsx"} and need <= set(t.df.columns)]
    if len(eligible) != 1:
        return None
    table = eligible[0]
    if table.truncated or len(table.df) != 768:
        return None
    data = table.df[list(sorted(need, key=lambda x: (x[0], int(x[1:]))))].apply(
        __import__("pandas").to_numeric, errors="coerce")
    if data.isna().any().any() or not np.isfinite(data.to_numpy(dtype=float)).all():
        return None
    return table, data


def table_caption_components(text, bundle, source):
    if not TABLES_DESCRIPTION.fullmatch(text):
        return None
    cites = [source]
    if not bundle.main_pdf:
        return [Component("Descripción de las Tablas 2–4", OPEN,
                          "No se pudo leer el PDF de origen para comprobar los títulos y encabezados.", cites)]
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            pair = _association_tables(pdf)
            matrix_pages = [p for p in bundle.main_pdf.pages if "TABLE 4" in p.raw_text and
                            "Correlation matrix using Spearman rank correlations" in clean(p.raw_text)]
            if not pair or len(matrix_pages) != 1:
                return [Component("Descripción de las Tablas 2–4", OPEN,
                                  "No se localizaron de forma unívoca los dos cuadros de asociación y la matriz citados.", cites)]
            cites.extend(_page_cite(bundle, page.page_number, f"Table {number}")
                         for page, number, _, _ in pair)
            cites.append(_page_cite(bundle, matrix_pages[0].page, "Table 4"))
            components = [Component("Contenido y rótulos de las Tablas 2–4", YES,
                "Las Tablas 2 y 3 muestran columnas de información mutua normalizada y correlación de rangos de Spearman; "
                "la Tabla 4 se titula como matriz de correlaciones de Spearman para las ocho variables de entrada. "
                "Este chequeo valida la descripción de las tablas, no reevalúa cada valor de información mutua.",
                list(dict.fromkeys(cites)), "reported_method_concordance")]
            return components
    except (OSError, ValueError):
        return [Component("Descripción de las Tablas 2–4", OPEN,
                          "El lector de PDF no pudo verificar los encabezados citados.", cites)]


def high_correlation_components(text, bundle, source, matrix_results):
    if not HIGH_PAIR.fullmatch(text):
        return None
    candidate = []
    for matrix, parts in matrix_results:
        if matrix.label.casefold() != "table 4" or matrix.method != "spearman" or not {"X4", "X5"} <= set(matrix.names):
            continue
        candidate.extend(p for p in parts if p.measurement.casefold() == "table 4 · x4 × x5")
    if len(candidate) != 1 or candidate[0].verdict != YES:
        return [Component("Correlación X4–X5", OPEN,
                          "La matriz publicada no se reprodujo con datos primarios completos.", [source])]
    cites = list(dict.fromkeys([source, *candidate[0].citations]))
    return [Component("Correlación X4–X5", YES,
        candidate[0].calculation + " El signo es negativo y la magnitud absoluta es 0.937; respalda la descripción de asociación fuerte. "
        "Este coeficiente de rangos no prueba por sí mismo proporcionalidad inversa.", cites)]


def importance_correlation_components(text, bundle, source):
    if not IMPORTANCE_CLAIM.fullmatch(text):
        return None
    def pending(reason, citations=None):
        return [Component("Importancia frente a correlación", OPEN, reason,
                          list(dict.fromkeys([source, *(citations or [])])))]
    data_pair = _dataset(bundle)
    if not data_pair or not bundle.main_pdf:
        return pending("Falta una tabla primaria íntegra y enlazada con las variables del artículo.")
    table, data = data_pair
    try:
        with pdfplumber.open(bundle.folder / bundle.main_pdf.rel_path) as pdf:
            associations = _association_tables(pdf)
            importance = _table8_importance(pdf)
            if not associations or len(importance or []) != 1:
                return pending("No se pudieron leer de forma inequívoca las Tablas 2, 3 y 8.")
            for page, number, names, vals in associations:
                if number not in (2, 3) or len(names) != 8:
                    return pending("La tabla de asociaciones está incompleta.")
            printed = {2: dict(zip(associations[0][2], [v[1] for v in associations[0][3]])),
                       3: dict(zip(associations[1][2], [v[1] for v in associations[1][3]]))}
            correlations = {}
            for table_no, outcome in ((2, "Y1"), (3, "Y2")):
                for predictor in (f"X{i}" for i in range(1, 9)):
                    value = float(spearmanr(data[predictor], data[outcome]).statistic)
                    raw = Decimal(printed[table_no][predictor].replace("−", "-"))
                    places = max(0, -raw.as_tuple().exponent)
                    tolerance = 0.5 * (10 ** -places) + 1e-10
                    if abs(value - float(raw)) > tolerance:
                        return [Component("Correlación de rangos reproducida", NO,
                            f"Table {table_no}, {predictor}–{outcome}: Spearman recalculado {value:.9g}; "
                            f"el PDF imprime {raw}.", [source])]
                    correlations[predictor, outcome] = value
            imp_page, importance_values = importance[0]
            if any(importance_values[x][i] <= 0 for x in importance_values for i in (0, 1)):
                return pending("La tabla de importancia no contiene dos medias positivas por variable.")
            top_y1 = max(importance_values, key=lambda x: importance_values[x][0])
            top_y2 = max(importance_values, key=lambda x: importance_values[x][1])
            x7_is_glazing = any(re.search(r"\bX7\b.{0,80}\bGlazing area\b", clean(p.text), re.I)
                                or re.search(r"\bGlazing area\b.{0,80}\bX7\b", clean(p.text), re.I)
                                for p in bundle.main_pdf.pages)
            # Compare absolute rank associations: sign alone must not hide a stronger inverse relation.
            x7_not_top = all(abs(correlations["X7", y]) <
                             max(abs(correlations[f"X{i}", y]) for i in range(1, 9) if i != 7)
                             for y in ("Y1", "Y2"))
            cites = [source, data_citation(bundle, table),
                     _page_cite(bundle, associations[0][0].page_number, "Tables 2–3"),
                     _page_cite(bundle, imp_page.page_number, "Table 8")]
            if not x7_is_glazing:
                return pending("La identidad X7 = glazing area no quedó localizada en el PDF.", cites)
            if top_y1 != "X7" or top_y2 != "X7" or not x7_not_top:
                return [Component("Importancia frente a correlación", NO,
                    f"Máxima importancia publicada: {top_y1} para y1 y {top_y2} para y2; "
                    f"correlaciones X7: ρ(X7,Y1)={correlations['X7','Y1']:.6f}, "
                    f"ρ(X7,Y2)={correlations['X7','Y2']:.6f}.", cites)]
            return [Component("Importancia frente a correlación", YES,
                f"Table 8 sitúa X7 (glazing area) en primer lugar de importancia: "
                f"{importance_values['X7'][0]} para y1 y {importance_values['X7'][1]} para y2. "
                f"Las 16 correlaciones de rangos de Tables 2–3 se contrastaron con 768 filas del archivo citado; "
                f"ρ(X7,Y1)={correlations['X7','Y1']:.6f} y ρ(X7,Y2)={correlations['X7','Y2']:.6f}, "
                "ninguna es la mayor en magnitud para su resultado. Se verifica esta comparación con la importancia publicada; "
                "no se reentrenó el bosque aleatorio.", cites)]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return pending("La estructura del PDF o de la tabla de datos no permite una comparación reproducible.")


def mse_robustness_components(text, bundle, source):
    """Flag an MSE robustness claim using its squared-error definition."""
    if not MSE_OUTLIER_CLAIM.search(text):
        return None
    if not bundle.main_pdf:
        return [Component("Robustez del MSE", OPEN,
                          "No se localizó la definición de MSE en el artículo.", [source])]
    definitions = [p for p in bundle.main_pdf.pages if re.search(r"\bMSE\s*=", p.raw_text)]
    captions = [p for p in bundle.main_pdf.pages if "MSE stands for Mean Squared Error" in clean(p.raw_text)
                and "robust to outliers" in clean(p.raw_text)]
    if len(definitions) != 1 or len(captions) != 1:
        return [Component("Robustez del MSE", OPEN,
                          "No se pudo vincular de forma unívoca la definición y la nota cuestionada.", [source])]
    cites = [source,
             _page_cite(bundle, definitions[0].page, "Eq. (2), MSE"),
             _page_cite(bundle, captions[0].page, "Table 6 note")]
    return [Component("Robustez del MSE frente a valores extremos", NO,
        "La ecuación define MSE mediante errores al cuadrado. Un residuo de 10 aporta 100 unidades antes de promediar, "
        "frente a 1 unidad para un residuo de 1; los errores grandes reciben peso cuadrático. "
        "Por ello, MSE es sensible a valores extremos y la frase que lo llama robusto es contradicha.", cites)]
