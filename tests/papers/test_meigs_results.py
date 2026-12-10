"""Tests the source-to-Table-3 checks for Meigs et al."""
from dataclasses import replace
from tests.paths import DATA_ROOT, requiere_datos
import unittest

from engine.ingestion import ingest_paper_folder
from engine.verification.measurements import NO, OPEN, YES
from engine.verification.meigs_results import (discrimination_table_components,
                              meigs_sex_odds_table_components,
                              meigs_discrimination_reported_p_is_table_checked)


PAPER = DATA_ROOT / "AI_Robotix_Hackathon_Papers/01_Meigs_2008_Type_2_Diabetes"
CLAIMS = (
    "The C statistic was 0.534 without the genotype score and 0.581 with the score (P = 0.01).",
    "In a model adjusted for sex and self-reported family history of diabetes, the C statistic was 0.595 without the genotype score and 0.615 with the score (P = 0.11).",
    "In a model adjusted for age, sex, family history, body-mass index, fasting glucose level, systolic blood pressure, high-density lipoprotein cholesterol level, and triglyceride level, the C statistic was 0.900 without the genotype score and 0.901 with the score (P = 0.49).",
)
SEX_ODDS = "The sex-adjusted odds ratio for diabetes was 1.12 per risk allele (95% confidence interval, 1.07 to 1.17)."


@requiere_datos(PAPER)
class MeigsDiscriminationTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ingest_paper_folder(PAPER)
        cls.source = cls.bundle.registry.register_citation("paper.pdf", "p.2 Abstract")

    def test_all_three_reported_rows_match_pdf_and_packaged_table(self):
        for claim in CLAIMS:
            with self.subTest(claim=claim[:45]):
                parts = discrimination_table_components(claim, self.bundle, self.source)
                self.assertEqual([p.verdict for p in parts], [YES])
                self.assertEqual(parts[0].evidence_level, "reported_result_crosscheck")
                self.assertIn("no se reajustaron", parts[0].calculation)
                self.assertTrue(all(self.bundle.registry.validate_citation(c) for c in parts[0].citations))
                self.assertTrue(meigs_discrimination_reported_p_is_table_checked(claim, parts))

    def test_changed_p_value_is_contradicted_against_same_row(self):
        altered = CLAIMS[1].replace("P = 0.11", "P = 0.12")
        parts = discrimination_table_components(altered, self.bundle, self.source)
        self.assertEqual([p.verdict for p in parts], [NO])
        self.assertIn("p_value_for_difference", parts[0].calculation)
        self.assertFalse(meigs_discrimination_reported_p_is_table_checked(altered, parts))

    def test_missing_transcription_abstains(self):
        bundle = replace(self.bundle, tables=[])
        parts = discrimination_table_components(CLAIMS[0], bundle, self.source)
        self.assertEqual([p.verdict for p in parts], [OPEN])

    def test_unknown_adjustment_does_not_guess_a_model(self):
        altered = CLAIMS[1].replace("sex and self-reported family history", "age and smoking")
        parts = discrimination_table_components(altered, self.bundle, self.source)
        self.assertEqual([p.verdict for p in parts], [OPEN])

    def test_sex_adjusted_odds_ratio_matches_exact_model_row(self):
        parts=meigs_sex_odds_table_components(SEX_ODDS,self.bundle,self.source)
        self.assertEqual([p.verdict for p in parts],[YES])
        self.assertEqual(parts[0].evidence_level,'reported_result_crosscheck')
        self.assertIn('no se reajustó',parts[0].calculation)
        self.assertTrue(all(self.bundle.registry.validate_citation(c) for c in parts[0].citations))

    def test_changed_odds_ratio_or_interval_disagrees_with_table(self):
        for changed in [SEX_ODDS.replace('1.12','1.13'),SEX_ODDS.replace('1.07 to 1.17','1.06 to 1.17')]:
            with self.subTest(changed=changed):
                parts=meigs_sex_odds_table_components(changed,self.bundle,self.source)
                self.assertEqual([p.verdict for p in parts],[NO])

    def test_missing_pdf_abstains_for_odds_ratio_crosscheck(self):
        bundle=replace(self.bundle,main_pdf=None)
        parts=meigs_sex_odds_table_components(SEX_ODDS,bundle,self.source)
        self.assertEqual([p.verdict for p in parts],[OPEN])


if __name__ == "__main__":
    unittest.main()
