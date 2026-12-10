"""Regression checks for Cortez et al. Table 3 prose/table consistency."""
import unittest
from tests.rutas import DATA_ROOT, requiere_datos
from unittest.mock import patch

from engine.ingesta import ingest_paper_folder
from engine.verification.mediciones import NO, OPEN, YES
from engine.verification.resultados_tabulares import wine_table3_components


PAPER = DATA_ROOT / "prueba_externa_20261209/01_Cortez_2009_Wine"
CLAIM = ("In general, the white data results are better: 60.3/63.3% for classes 6 and 4, "
         "67.8/72.6% for grades 7 and 5, and a surprising 85.5% for the class 8 "
         "(the exception are the 3 and 9 extremes with 0%, not shown in the table).")
CAPTION = ("Table3\nTheaverageconfusionmatrixes(T=0.5)andprecisionvalues(T=0.5and1.0) "
           "fortheSVMmodel(boldvaluesdenoteaccuratepredictions).")
HEADER = "Actualclass Redwinepredictions Whitewinepredictions\n4 5 6 7 8 4 5 6 7 8"
BODY = (
    "3 1 7 2 0 0 0 2 17 0 0\n"
    "4 1 36 15 1 0 19 55 88 1 0\n"
    "5 3 514 159 5 0 7 833 598 19 0\n"
    "6 0 194 400 44 0 4 235 1812 144 3\n"
    "7 0 10 107 82 1 0 18 414 441 7\n"
    "8 0 0 10 8 0 0 3 71 43 59\n"
    "9 0 1 3 2 0\n"
    "PrecisionT=0.5 20.0 67.5 57.7 58.6 0.0 63.3 72.6 60.3 67.8 85.5\n"
    "(%)\nPrecisionT=1.0 93.8 90.9 86.6 90.2 100 90.0 93.3 81.9 90.3 96.2\n(%)"
)
PAGE_TEXT = ("Table3 The average confusion matrixes. The 3 and 9 grade predictions were omitted, "
             "since these were always empty.")


class FakePage:
    page_number = 5

    def __init__(self, body=BODY):
        self.body = body

    def extract_text(self):
        return PAGE_TEXT

    def extract_tables(self):
        return [[[CAPTION], [HEADER], [self.body]]]


class FakePdf:
    def __init__(self, page):
        self.pages = [page]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@requiere_datos(PAPER)
class WineTable3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.5 Table 3")

    def evaluate(self, page):
        with patch("engine.verification.resultados_tabulares.pdfplumber.open", return_value=FakePdf(page)):
            return wine_table3_components(CLAIM, self.bundle, self.source)

    def test_recalculates_reported_white_precisions_from_confusion_matrix(self):
        parts = self.evaluate(FakePage())
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("no reproduce desde cero", parts[0].calculation)
        self.assertIn("Table 3", " ".join(parts[0].citations))

    def test_rejects_a_changed_printed_precision(self):
        altered = BODY.replace("72.6 60.3", "72.6 60.4")
        parts = self.evaluate(FakePage(altered))
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_abstains_when_table_row_is_missing(self):
        truncated = BODY.replace("9 0 1 3 2 0\n", "")
        parts = self.evaluate(FakePage(truncated))
        self.assertEqual([part.verdict for part in parts], [OPEN])


if __name__ == "__main__":
    unittest.main()
