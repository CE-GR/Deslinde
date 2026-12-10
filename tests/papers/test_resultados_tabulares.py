"""Source-level and raw-data checks for table-comparison claims."""
import unittest
from tests.rutas import DATA_ROOT, requiere_datos
from types import SimpleNamespace

from engine.ingesta import ingest_paper_folder
from engine.verification.estadistica_tabular import matrices, reproduce_matrix, prose_matrix_result
from engine.verification.resultados_tabulares import (
    HIGH_PAIR,
    IMPORTANCE_CLAIM,
    TABLES_DESCRIPTION,
    WINE_TOLERANCE_CLAIM,
    high_correlation_components,
    importance_correlation_components,
    mse_robustness_components,
    table_caption_components,
    wine_tolerance_setup_components,
)
from engine.verification.mediciones import NO, OPEN, YES


PAPER = DATA_ROOT / "prueba_externa_20261209/02_Tsanas_2012_Energy"
CORTEZ = DATA_ROOT / "prueba_externa_20261209/01_Cortez_2009_Wine"


@requiere_datos(PAPER)
class ReportedTablesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.6 Results")
        cls.matrix_results = []
        for page in cls.bundle.main_pdf.pages:
            for matrix in matrices(page):
                cls.matrix_results.append((matrix, reproduce_matrix(matrix, cls.bundle, cls.source)))

    def test_table_caption_claim_is_checked_against_pdf(self):
        claim = ("Table 2 and Table 3 report the association strength (quantified using MI and the rank "
                 "correlation coefficient) TABLE 4 Correlation matrix using Spearman rank correlations "
                 "between the eight input variables.")
        self.assertTrue(TABLES_DESCRIPTION.fullmatch(claim))
        parts = table_caption_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("Table 2", " ".join(parts[0].citations))
        self.assertIn("Table 4", " ".join(parts[0].citations))

    def test_high_pair_recomputes_from_all_768_rows(self):
        claim = ("The results in Table 4 reveal that some of the input variables are also highly correlated, "
                 "for example X4 (roof area) and X5 (height).")
        self.assertTrue(HIGH_PAIR.fullmatch(claim))
        parts = high_correlation_components(claim, self.bundle, self.source, self.matrix_results)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("-0.937042571", parts[0].calculation)

    def test_inverse_rank_association_is_verified_without_claiming_an_exact_law(self):
        previous = "Table 4 shows X4 (roof area) and X5 (height)."
        claim = ("As we intuitively expected, these variables are almost inversely proportional, "
                 "which is revealed from the sign and the magnitude of the rank correlation "
                 "coefficient (-0.937).")
        parts = prose_matrix_result(claim, previous, self.matrix_results, self.source)
        self.assertEqual([part.verdict for part in parts], [YES, YES])
        self.assertIn("768 edificios", parts[1].calculation)
        self.assertIn("no establece una ley funcional inversa exacta", parts[1].calculation)

    def test_rank_correlation_does_not_verify_a_changed_reported_coefficient(self):
        previous = "Table 4 shows X4 (roof area) and X5 (height)."
        claim = ("As we intuitively expected, these variables are almost inversely proportional, "
                 "which is revealed from the sign and the magnitude of the rank correlation "
                 "coefficient (-0.800).")
        self.assertIsNone(prose_matrix_result(claim, previous, self.matrix_results, self.source))

    @requiere_datos(CORTEZ)
    def test_wine_metric_tolerances_match_method_and_table2(self):
        claim = "T = 0.25, 0.5 and 1.0) and Kappa (T = 0.5)."
        self.assertTrue(WINE_TOLERANCE_CLAIM.fullmatch(claim))
        bundle = ingest_paper_folder(CORTEZ)
        source = bundle.registry.register_citation(bundle.main_pdf.rel_path, "p.4 Empirical results")
        parts = wine_tolerance_setup_components(claim, bundle, source)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("T=0.25, 0.5 y 1.0", parts[0].calculation)
        self.assertIn("no se reestimaron", parts[0].calculation)

    def test_wine_metric_tolerances_abstain_without_paper(self):
        claim = "T = 0.25, 0.5 and 1.0) and Kappa (T = 0.5)."
        parts = wine_tolerance_setup_components(claim, SimpleNamespace(main_pdf=None), self.source)
        self.assertEqual([part.verdict for part in parts], [OPEN])
        self.assertIsNone(wine_tolerance_setup_components(
            claim.replace("0.25", "0.20"), self.bundle, self.source))

    def test_importance_comparison_recalculates_published_rank_correlations(self):
        claim = ("Interestingly, the most important variable (glazing area) is not the most correlated "
                 "with either output variable.")
        self.assertTrue(IMPORTANCE_CLAIM.fullmatch(claim))
        parts = importance_correlation_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("no se reentrenó el bosque aleatorio", parts[0].calculation)

    def test_mse_robustness_claim_is_contradicted_by_squared_loss(self):
        claim = ("X1 X2 y1 y2 MSE stands for Mean Squared Error, a metric which is robust to outliers "
                 "in the data, and which is easy to interpret.")
        parts = mse_robustness_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [NO])
        self.assertIn("100", parts[0].calculation)
        self.assertIn("Eq. (2)", " ".join(parts[0].citations))

    def test_absent_variable_abstains(self):
        claim = ("Interestingly, the most important variable (glazing area) is not the most correlated "
                 "with either output variable.")
        table = next(t for t in self.bundle.tables if t.rel_path.startswith("data/") and "X7" in t.df)
        original = table.df
        try:
            table.df = original.drop(columns=["X7"])
            parts = importance_correlation_components(claim, self.bundle, self.source)
            self.assertEqual([part.verdict for part in parts], [OPEN])
        finally:
            table.df = original


if __name__ == "__main__":
    unittest.main()
