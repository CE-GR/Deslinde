"""Tests for checking Cortez et al.'s abstract summary against Table 2."""
import unittest
from tests.rutas import DATA_ROOT, requiere_datos
from unittest.mock import patch

from engine.ingesta import ingest_paper_folder
from engine.ai.clasificador import ScientificSentenceClassifier
from engine.verification.mediciones import NO, OPEN, YES
from engine.verification.resultados_tabulares import wine_svm_superiority_components
from engine.verificador import build_paper_claims


PAPER = DATA_ROOT / "prueba_externa_20261209/01_Cortez_2009_Wine"
CLAIM = ("The support vector machine achieved promising results, outperforming the multiple regression "
         "and neural network methods.")
TABLE = """Table 2. The wine modeling results (test set errors and selected models; best values in bold).
MAD 0.50±0.00 0.51±0.00 0.46±0.00a 0.59±0.00 0.58±0.00 0.45±0.00a
AccuracyT=0.25(%) 31.2±0.2 31.1±0.7 43.2±0.6a 25.6±0.1 26.5±0.3 50.3±1.1a
AccuracyT=0.50(%) 59.1±0.1 59.1±0.3 62.4±0.4a 51.7±0.1 52.6±0.3 64.6±0.4a
AccuracyT=1.00(%) 88.6±0.1 88.8±0.2 89.0±0.2b 84.3±0.1 84.7±0.2 86.8±0.2a
KappaT=_0.5(%) 32.2±0.3 32.5±0.6 38.7±0.7a 20.9±0.1 23.5±0.6 43.9±0.4a"""


class FakePage:
    page_number = 4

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
class WineTable2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.1 Abstract")

    def evaluate(self, text=TABLE):
        with patch("engine.verification.resultados_tabulares.pdfplumber.open", return_value=FakePdf(FakePage(text))):
            return wine_svm_superiority_components(CLAIM, self.bundle, self.source)

    def test_abstract_summary_matches_all_predictive_rows(self):
        parts = self.evaluate()
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("no vuelve a ajustar los modelos", parts[0].calculation)
        self.assertIn("Table 2", " ".join(parts[0].citations))

    def test_rejects_a_table_where_svm_does_not_outperform(self):
        altered = TABLE.replace("43.2±0.6a", "30.2±0.6a")
        parts = self.evaluate(altered)
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_abstains_without_the_comparison_table(self):
        parts = self.evaluate("Table 2 was not extracted.")
        self.assertEqual([part.verdict for part in parts], [OPEN])

    def test_claim_level_keeps_table_ranking_as_partial_evidence(self):
        classifier = ScientificSentenceClassifier()
        claims, _, _ = build_paper_claims(self.bundle, classifier, [], [])
        claim = next(c for c in claims if "support vector machine" in c.claim_text.lower())
        self.assertEqual(claim.verdict, OPEN)
        self.assertEqual([part.verdict for part in claim.components], [YES, OPEN])


if __name__ == "__main__":
    unittest.main()
