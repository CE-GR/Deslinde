"""Reproduction tests for CancerSEEK stage sensitivity from local Table S4."""
import unittest
from tests.paths import DATA_ROOT, requiere_datos

from engine.ingestion import ingest_paper_folder
from engine.verification.measurements import NO, OPEN, YES
from engine.verification.cohen_results import (stage_sensitivity_components, mutation_count_components,
                              MUTATION_COUNT_CLAIM)


PAPER = DATA_ROOT / "AI_Robotix_Hackathon_Papers/02_Cohen_2018_CancerSEEK"
CLAIM = ("The median sensitivity of CancerSEEK was 73% for the most common stage evaluated "
         "(stage II), similar (78%) for stage III cancers, and lower (43%) for stage I cancers (Fig. 2B).")
MUTATION_CLAIM = ("In practice, the panel performed considerably better, detecting at least one mutation in "
                  "82%, two mutations in 47%, and more than two mutations in 8% of the 805 cancers evaluated "
                  "in our study (Fig. 1, colored dots; fig. S1; and table S2).")


@requiere_datos(PAPER)
class CohenStageSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation(cls.bundle.main_pdf.rel_path, "p.3 Results")

    def test_reproduces_all_three_medians_and_stage_counts(self):
        parts = stage_sensitivity_components(CLAIM, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("I=43%, II=73%, III=78%", parts[0].calculation)
        self.assertIn("n=497", parts[0].calculation)
        self.assertIn("Table S4!", " ".join(parts[0].citations))

    def test_detects_a_perturbed_reported_percentage(self):
        claim = CLAIM.replace("(78%)", "(79%)")
        parts = stage_sensitivity_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_abstains_when_table_s4_is_unavailable(self):
        original = self.bundle.tables
        try:
            self.bundle.tables = [table for table in original if table.sheet_or_object != "Table S4"]
            parts = stage_sensitivity_components(CLAIM, self.bundle, self.source)
            self.assertEqual([part.verdict for part in parts], [OPEN])
        finally:
            self.bundle.tables = original

    def test_mutation_distribution_exposes_the_reported_exactly_two_mismatch(self):
        parts = mutation_count_components(MUTATION_CLAIM, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES, NO, YES])
        self.assertIn("378 con una", parts[0].calculation)
        self.assertIn("217 con exactamente dos", parts[1].calculation)
        self.assertIn("378/805", parts[1].calculation)
        self.assertIn("Table S2!", " ".join(parts[1].citations))
        self.assertIn("Table S4!", " ".join(parts[1].citations))
        self.assertTrue(all(self.bundle.registry.validate_citation(c)
                            for part in parts for c in part.citations))

    def test_mutation_distribution_accepts_corrected_exactly_two_percentage(self):
        claim = MUTATION_CLAIM.replace("two mutations in 47%", "two mutations in 27%")
        parts = mutation_count_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [YES, YES, YES])

    def test_mutation_distribution_abstains_without_roster_or_event_table(self):
        original = self.bundle.tables
        try:
            self.bundle.tables = [t for t in original if t.sheet_or_object != "Table S2"]
            parts = mutation_count_components(MUTATION_CLAIM, self.bundle, self.source)
            self.assertEqual([part.verdict for part in parts], [OPEN])
        finally:
            self.bundle.tables = original

    def test_mutation_distribution_detects_a_changed_denominator(self):
        claim = MUTATION_CLAIM.replace("805 cancers", "806 cancers")
        parts = mutation_count_components(claim, self.bundle, self.source)
        self.assertEqual([part.verdict for part in parts], [NO])
        self.assertIn("805 muestras", parts[0].calculation)


if __name__ == "__main__":
    unittest.main()
