"""Checks the Figure 4 C2+C3 presence fallback and its evidence requirements."""
import unittest
from tests.paths import DATA_ROOT, requiere_datos

from engine.ingestion import ingest_paper_folder
from engine.verification.measurements import OPEN, YES
from engine.verification.figure_series import figure_components


PAPER = DATA_ROOT / "prueba_externa_20261209/03_Abbott_2016_GW150914"
CLAIM = "The left panel of Fig. 4 shows the C2 þ C3 class results and background."


@requiere_datos(PAPER)
class FigureSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.6 Results")

    def test_caption_plot_encoding_and_series_files_support_presence_claim(self):
        parts = figure_components(CLAIM, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("no pide validar cada coordenada", parts[0].calculation)
        self.assertIn("Fig. 4 (left)", " ".join(parts[0].citations))

    def test_missing_cited_background_series_abstains(self):
        original = self.bundle.doc_files
        try:
            self.bundle.doc_files = {k: v for k, v in original.items()
                                     if not k.endswith("Fig4_cWB_Search_Background_C2_C3.txt")}
            parts = figure_components(CLAIM, self.bundle, self.source)
            self.assertEqual([part.verdict for part in parts], [OPEN])
        finally:
            self.bundle.doc_files = original


if __name__ == "__main__":
    unittest.main()
