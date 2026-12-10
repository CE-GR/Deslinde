"""Recuentos y media de la región analizada en un panel con inventario explícito."""
import re
from decimal import Decimal, InvalidOperation

from engine.verification.tabular_statistics import data_citation
from engine.verification.measurements import Component, NO, OPEN, YES, clinical_rows

PANEL = re.compile(
    r"(?:On the basis of these data, )?(?:we designed|we used) (?:a|an) "
    r"(?P<n>\d+)[ -]?amplicon panel, with each amplicon querying an average of "
    r"(?P<bp>\d+(?:\.\d+)?) base pairs \(bp\) within one of (?P<genes>\d+) genes "
    r"\((?:supplementary )?table S?\d+\)\.", re.I,
)


def panel_components(match, cited_tables, bundle, source):
    def pending(message, cites):
        return [Component("Cobertura del panel", OPEN, message, cites)]

    if len(cited_tables) != 1:
        return pending("Se requiere una única tabla correspondiente a la referencia explícita.", [source])
    _, table = cited_tables[0]
    cites = [source, data_citation(bundle, table)]
    required = ["amplicon name", "gene", "region of interest length (bp)"]
    headers = [str(c).strip().casefold() for c in table.df]
    if table.truncated or any(headers.count(name) != 1 for name in required):
        return pending("Faltan las columnas de identificador, gen o longitud de la región de interés en bp.", cites)
    key, gene, bp = [table.df.columns[headers.index(name)] for name in required]
    rows = clinical_rows(table, key, [gene, bp])
    if rows is None or rows.empty or rows[[key, gene, bp]].isna().any().any():
        return pending("Hay filas incompletas sin identificar o falta una medición del panel.", cites)
    names = rows[key].astype(str).str.strip().str.casefold()
    genes = rows[gene].astype(str).str.strip()
    if (names.eq("").any() or names.duplicated().any() or len(names) != int(match["n"])
            or not genes.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*").all()):
        return pending("Los IDs únicos, el tamaño declarado o la asignación de un gen por fila no concuerdan.", cites)
    try:
        lengths = [Decimal(str(raw)) for raw in rows[bp]]
    except InvalidOperation:
        return pending("La longitud incluye un valor no numérico.", cites)
    if any(not v.is_finite() or v <= 0 or v != v.to_integral_value() for v in lengths):
        return pending("Cada longitud debe ser un número entero positivo de pares de bases.", cites)
    mean = sum(lengths) / len(lengths)
    claim = Decimal(match["bp"])
    scale = Decimal(1).scaleb(claim.as_tuple().exponent)
    error = abs(mean - claim)
    # At an exact rounding tie the article would need to specify its convention.
    state = YES if error < scale / 2 else OPEN if error == scale / 2 else NO
    unique_genes = genes.nunique()
    return [
        Component("Amplicones distintos", YES, f"{len(names)} identificadores únicos.", cites),
        Component("Longitud media de la región de interés", state,
                  f"{sum(lengths)} / {len(lengths)} = {mean:.6f} bp. Publicado {claim} bp.", cites),
        Component("Genes representados", YES if unique_genes == int(match["genes"]) else NO,
                  f"{unique_genes} genes distintos en el inventario. Publicado {match['genes']}.", cites),
    ]
