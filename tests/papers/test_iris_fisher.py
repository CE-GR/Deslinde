import unittest
from tests.paths import DATA_ROOT, requiere_datos
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd

from engine.verification.iris_fisher import FIGURE_CLAIM, figure_components, over_correction_components
from engine.ingestion import EvidenceRegistry, PageRecord, TableArtifact
from engine.verification.measurements import OPEN, YES


PAPER = DATA_ROOT / "reserva_fisher_20261209/Fisher_1936"
FIGURE_TEXT = ("The diagram, Fig. 1, shows the actual distributions of the compound measurement "
               "adopted in the individuals of the three species measured.")
P5 = ("In this expression the coefficients are normalized. If in this expression we substitute the values "
      "observed in setosa plants, the mean is 5-006 + (3-428) (5-9037) — (1-462) (7-1299) "
      "— (0-246) (10-1036) = 12-3345 cm.")
P5_ALT = ("If in this expression we substitute the values observed in setosa plants, the mean is "
          "5-006 + (3-428) (5:9037) — (1-462) (7-1299) — (0-246) (10-1036) = 12-3345 cm.")
P9 = ("We find solutions which, when multiplied by 100, are\nCoefficient of sepal length — — 3-308998\n"
      "sepal breadth — 2-759132\npetal length 8-866048\npetal breadth 9-392551\n"
      "defining the compound measurement required.")
P9_ALT = P9.replace("— — 3-308998", "— —- 3308998")


def make_bundle():
    registry = EvidenceRegistry("Fisher_1936", pdf_page_counts={"paper.pdf": 11},
                                line_counts={"data/iris.csv": 151})
    registry.valid_files.update({"paper.pdf", "data/iris.csv"})
    pages = [PageRecord(i, "", "", []) for i in range(1, 12)]
    pages[4] = PageRecord(5, P5, P5, P5.splitlines(), True)
    pages[8] = PageRecord(9, P9, P9, P9.splitlines(), True)
    pages[10] = PageRecord(11, "Fig. 1. Frequency histograms of the discriminating linear function.", "", [])
    table = TableArtifact("data/iris.csv", "csv", "", 1, pd.read_csv(PAPER / "data/iris.csv"))
    return NS(folder=PAPER, main_pdf=NS(rel_path="paper.pdf", pages=pages), tables=[table], registry=registry)


@requiere_datos(PAPER)
class FisherFigureTests(unittest.TestCase):
    def setUp(self):
        self.bundle = make_bundle()

    def test_all_three_histograms_match_the_primary_figure(self):
        with patch("engine.verification.iris_fisher.ocr_pdf_page", side_effect=lambda _p, n, **_kw: P5_ALT if n == 5 else P9_ALT):
            result = figure_components(FIGURE_TEXT, self.bundle, "claim")
        self.assertEqual([part.verdict for part in result], [YES])
        self.assertIn("150 observaciones", result[0].calculation)

    def test_perturbed_observation_does_not_keep_figure_verification(self):
        self.bundle.tables[0].df.loc[0, "sepal_length"] += 1.0
        with patch("engine.verification.iris_fisher.ocr_pdf_page", side_effect=lambda _p, n, **_kw: P5_ALT if n == 5 else P9_ALT):
            result = figure_components(FIGURE_TEXT, self.bundle, "claim")
        self.assertEqual([part.verdict for part in result], [OPEN])

    def test_overcorrection_argument_verifies_the_two_author_stated_premises(self):
        claim = ("This change, however, would certainly have been an over-correction, since it is the variances "
                 "of the extreme species [. virginica and I. setosa which are most reduced in the choice of the "
                 "compound measurement, while that of I. versicolor contributes the greater part of the sampling "
                 "error in the test of significance.")
        with patch("engine.verification.iris_fisher.ocr_pdf_page", side_effect=lambda _p, n, **_kw: P5_ALT if n == 5 else P9_ALT):
            result = over_correction_components(claim, self.bundle, "claim")
        self.assertEqual([part.verdict for part in result], [YES, YES, YES])
        self.assertIn("66.35%", result[1].calculation)
        self.assertIn("interpretación cualitativa de los autores", result[2].calculation)

    def test_overcorrection_abstains_if_an_author_stated_premise_fails(self):
        claim = ("This change, however, would certainly have been an over-correction, since it is the variances "
                 "of the extreme species [. virginica and I. setosa which are most reduced in the choice of the "
                 "compound measurement, while that of I. versicolor contributes the greater part of the sampling "
                 "error in the test of significance.")
        # Force a reduction ranking where setosa is not reduced more than versicolor.
        with patch("engine.verification.iris_fisher.ocr_pdf_page", side_effect=lambda _p, n, **_kw: P5_ALT if n == 5 else P9_ALT), \
             patch("engine.verification.iris_fisher.np.var", side_effect=[10, 1, 10, 2, 10, 3]):
            result = over_correction_components(claim, self.bundle, "claim")
        self.assertEqual([part.verdict for part in result], [OPEN])


if __name__ == "__main__":
    unittest.main()
