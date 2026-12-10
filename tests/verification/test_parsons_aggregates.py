import unittest
from types import SimpleNamespace as NS

import pandas as pd

from engine.ingestion import EvidenceRegistry, PageRecord, TableArtifact
from engine.verification.measurements import NO, OPEN, YES
from engine.verification.parsons_aggregates import (total_idh1_aggregate_components,
                                COPY_NUMBER_CLAIM, copy_number_main_table_components,
                                secondary_idh1_binomial_components,
                                secondary_idh1_pvalue_reproduced)


CLAIM = "In total, 18 of 149 GBMs (12%) analyzed had alterations in IDH1."
OTHER_COHORT = (
    "In addition to the Discovery and Prevalence Screen samples, 44 other GBMs were analyzed for IDH1 "
    "mutations, revealing six tumors with somatic mutations affecting R132."
)
SECONDARY_CLAIM = (
    "Second, mutations in IDH1 were found in nearly all of the patients with secondary GBMs "
    "(mutations in 5 of 6 secondary GBM patients, as compared to 7 of 99 patients with primary GBMs, "
    "P < 0.001, binomial test)."
)
COPY_NUMBER = (
    "We identified a total of 147 amplifications (table S5) and 134 homozygous deletions "
    "(table S6) in the 22 samples used in the Discovery Screen (Table 1)."
)
TABLE1 = (
    "Table 1. Summary of genomic analyses Copy number analysis "
    "Total number of SNP loci assessed for copy number changes 1,069,688 "
    "Number of copy number alterations identified (n=22 samples) 281 "
    "Amplifications 147 Homozygous deletions 134 "
    "Average number of amplifications per sample 6.7 "
    "Average number of homozygous deletions per sample 6.1"
)


def make_bundle(prevalence_count="12/105", other_text=OTHER_COHORT):
    registry = EvidenceRegistry("Parsons", pdf_page_counts={"paper.pdf": 4},
                                line_counts={"data/table_2_frequently_altered_genes.csv": 2})
    registry.valid_files.update({"paper.pdf", "data/table_2_frequently_altered_genes.csv"})
    table = TableArtifact("data/table_2_frequently_altered_genes.csv", "csv", "", 1,
                          pd.DataFrame([{"gene": "IDH1", "point_mutation_tumor_count": prevalence_count}]))
    page = PageRecord(3, other_text, other_text, [other_text])
    patient_rows = pd.DataFrame({
        "Patient ID": [f"P{i}" for i in range(12)],
        "Secondary GBM^": ["Yes"] * 5 + ["No"] * 6 + ["Unknown"],
    })
    patient_table = TableArtifact("paper.pdf", "pdf_table", "p.11 Table 4", 1, patient_rows,
                                  title_note="Table 4. Characteristics of GBM patients with IDH1 mutations")
    return NS(tables=[table, patient_table], main_pdf=NS(rel_path="paper.pdf", pages=[page]), registry=registry)


class ParsonsAggregateTests(unittest.TestCase):
    def test_copy_number_counts_agree_with_table1_and_sum(self):
        bundle = make_bundle()
        bundle.main_pdf.pages = [NS(page=8, text=TABLE1)]
        bundle.registry.pdf_page_counts["paper.pdf"] = 8
        parts = copy_number_main_table_components(COPY_NUMBER, bundle,
                                                  "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("147+134=281", parts[0].calculation)
        self.assertIn("no reconstruye", parts[0].calculation)
        self.assertTrue(all(bundle.registry.validate_citation(c) for c in parts[0].citations))

    def test_copy_number_changed_count_disagrees_with_table1(self):
        altered = COPY_NUMBER.replace("147 amplifications", "148 amplifications")
        bundle = make_bundle()
        bundle.main_pdf.pages = [NS(page=8, text=TABLE1)]
        bundle.registry.pdf_page_counts["paper.pdf"] = 8
        parts = copy_number_main_table_components(altered, bundle,
                                                  "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_copy_number_crosscheck_abstains_without_unique_table1(self):
        bundle = make_bundle()
        bundle.main_pdf.pages = [NS(page=8, text="Table 1. Summary of genomic analyses")]
        parts = copy_number_main_table_components(COPY_NUMBER, bundle,
                                                  "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [OPEN])

    def test_reconciles_disjoint_cohort_counts_and_rounded_percentage(self):
        bundle = make_bundle()
        parts = total_idh1_aggregate_components(CLAIM, bundle, "[Parsons | paper.pdf p.3]")
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("18/149 = 12.0805%", parts[0].calculation)
        self.assertIn("no se rehizo", parts[0].calculation)
        self.assertTrue(all(bundle.registry.validate_citation(c) for c in parts[0].citations))

    def test_rejects_altered_total(self):
        altered = CLAIM.replace("18 of 149 GBMs (12%)", "17 of 149 GBMs (11%)")
        parts = total_idh1_aggregate_components(altered, make_bundle(), "[Parsons | paper.pdf p.3]")
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_abstains_if_the_additional_cohort_aggregate_is_missing(self):
        parts = total_idh1_aggregate_components(CLAIM, make_bundle(other_text=""),
                                                "[Parsons | paper.pdf p.3]")
        self.assertEqual([part.verdict for part in parts], [OPEN])

    def test_recomputes_the_declared_binomial_bound_from_published_aggregates(self):
        bundle = make_bundle()
        parts = secondary_idh1_binomial_components(SECONDARY_CLAIM, bundle,
                                                   "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [YES])
        self.assertIn("P unilateral=9.97909e-06", parts[0].calculation)
        self.assertIn("no desde la cohorte individual completa", parts[0].calculation)

    def test_rejects_an_overstated_binomial_threshold(self):
        altered = SECONDARY_CLAIM.replace("P < 0.001", "P < 0.000001")
        parts = secondary_idh1_binomial_components(altered, make_bundle(),
                                                   "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [NO])

    def test_secondary_binomial_check_abstains_without_table4(self):
        bundle = make_bundle()
        bundle.tables = bundle.tables[:1]
        parts = secondary_idh1_binomial_components(SECONDARY_CLAIM, bundle,
                                                   "[Parsons | paper.pdf p.4]")
        self.assertEqual([part.verdict for part in parts], [OPEN])

    def test_verified_specific_binomial_result_covers_the_generic_p_blocker(self):
        verified = secondary_idh1_binomial_components(SECONDARY_CLAIM, make_bundle(),
                                                       "[Parsons | paper.pdf p.4]")
        self.assertTrue(secondary_idh1_pvalue_reproduced(SECONDARY_CLAIM, verified))
        open_parts = secondary_idh1_binomial_components(SECONDARY_CLAIM, make_bundle(),
                                                        "[Parsons | paper.pdf p.4]")
        open_parts[0].verdict = OPEN
        self.assertFalse(secondary_idh1_pvalue_reproduced(SECONDARY_CLAIM, open_parts))


if __name__ == "__main__":
    unittest.main()
