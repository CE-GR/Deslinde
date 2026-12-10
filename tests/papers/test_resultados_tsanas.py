"""Tests for the reported out-of-sample error tables in Tsanas et al."""
import unittest
from tests.rutas import DATA_ROOT, requiere_datos
from unittest.mock import patch

from engine.ingesta import ingest_paper_folder
from engine.verification.mediciones import NO, OPEN, YES
from engine.verification.resultados_tsanas import mae_summary_components, rf_superiority_components


PAPER = DATA_ROOT / "prueba_externa_20261209/02_Tsanas_2012_Energy"
MAE_CLAIM = ("Extensive simulations on 768 diverse residential buildings show that we can predict HL and CL "
             "with low mean absolute error deviations from the ground truth which is established using Ecotect "
             "(0.51 and 1.42, respectively).")
RF_CLAIM = ("The RF massively outperformed IRLS in finding an accurate functional relationship between the input "
            "and output variables.")
LAYOUT = """TABLE 5 Out of sample MAE for predicting the output variables
TABLE 7 Out of sample MRE for predicting the output variables
y1 2.14 ± 0.24 0.51 ± 0.11 y1 10.09 ± 1.01 2.18 ± 0.64
y2 2.21 ± 0.28 1.42 ± 0.25 y2 9.41 ± 0.80 4.62 ± 0.70
TABLE 6 Out of sample MSE for predicting the output variables
y1 9.87 ± 2.41 1.03 ± 0.54
y2 11.46 ± 3.63 6.59 ± 1.56
using 10-fold cross-validation with 100 repetitions."""


class FakePage:
    page_number = 6

    def __init__(self, text):
        self.text = text

    def extract_text(self, layout=False):
        return self.text


class FakePdf:
    def __init__(self, page):
        self.pages = [page]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@requiere_datos(PAPER)
class TsanasErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.1 Abstract")

    def evaluate_mae(self, text=LAYOUT):
        with patch("engine.verification.resultados_tsanas.pdfplumber.open", return_value=FakePdf(FakePage(text))):
            return mae_summary_components(MAE_CLAIM, self.bundle, self.source)

    def evaluate_rf(self, text=LAYOUT):
        with patch("engine.verification.resultados_tsanas.pdfplumber.open", return_value=FakePdf(FakePage(text))):
            return rf_superiority_components(RF_CLAIM, self.bundle, self.source)

    def test_mae_summary_matches_data_count_target_mapping_and_table5(self):
        parts = self.evaluate_mae()
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("no se volvieron a entrenar", parts[0].calculation)
        self.assertIn("Table 5", " ".join(parts[0].citations))

    def test_mae_wrong_reported_value_is_contradicted(self):
        altered = LAYOUT.replace("0.51 ± 0.11", "1.51 ± 0.11")
        parts = self.evaluate_mae(altered)
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_three_error_tables_support_rf_comparison(self):
        parts = self.evaluate_rf()
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("89.6% menor", parts[0].calculation)
        self.assertIn("Table 7", " ".join(parts[0].citations))

    def test_rf_comparison_abstains_without_error_tables(self):
        parts = self.evaluate_rf("Table 5 was not extracted")
        self.assertEqual([part.verdict for part in parts], [OPEN])


if __name__ == "__main__":
    unittest.main()
