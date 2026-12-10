import random
import unittest
from types import SimpleNamespace

import pandas as pd

from engine.verification.agreement import concordance_components, concordance_sources
from engine.ingestion import EvidenceRegistry, TableArtifact
from engine.verification.measurements import YES, NO, OPEN, diagnostic_sources, pooled_components, scoped_components


class ConcordanceAndPoolingTests(unittest.TestCase):
    def concordance(self, counts, title=None):
        rows = []
        for group, (hits, total) in counts.items():
            for j in range(total):
                rows.append((f"subject{len(rows)}", group, "TEST p.R15H, c.44G>A", "Present" if j < hits else "Not detected"))
        table = TableArtifact("data/trial.xlsx", "xlsx", "Table S19", 3,
                              pd.DataFrame(rows, columns=["patient id", "tumor type", "mutation identified in plasma", "mutation identified in tumor tissue"]),
                              title_note=title or "Concordance between mutations in plasma and primary tumors.", excel_range=f"A3:D{len(rows)+3}")
        return self.bundle(table), table

    def bundle(self, table):
        return SimpleNamespace(tables=[table], main_pdf=None, registry=EvidenceRegistry("trial", sheet_names={table.rel_path: {table.sheet_or_object}}))

    def count_claim(self, hits, total, percent):
        return f"We found that the mutation in the plasma was identical to a mutation found in the primary tumor of the same individual in {hits} ({percent}%) of these {total} cases (table S19)."

    def audit(self, text, bundle, refs=()):
        return concordance_components(text, concordance_sources(bundle), "[trial | paper.pdf p.1]", refs, bool(refs))

    def test_seeded_counts_and_altered_percentages(self):
        rng = random.Random(79104)
        for _ in range(40):
            total = rng.randrange(8, 101)
            hits = rng.randrange(2, total-1)
            bundle, _ = self.concordance({"lung": (hits, total)})
            good = self.audit(self.count_claim(hits, total, f"{100*hits/total:.2f}"), bundle)
            self.assertTrue(all(p.verdict == YES for p in good))
            wrong = self.audit(self.count_claim(hits+1, total, f"{100*hits/total:.2f}"), bundle)
            self.assertEqual(wrong[0].verdict, NO)
            bad_pct = self.audit(self.count_claim(hits, total, "100"), bundle)
            self.assertEqual(bad_pct[1].verdict, NO)
            wrong_cohort = self.audit(self.count_claim(hits, total+1, f"{100*hits/total:.2f}"), bundle)
            self.assertEqual(wrong_cohort[0].verdict, OPEN)

    def test_title_and_concrete_variant_required(self):
        text = self.count_claim(3, 4, "75")
        for title in ("Plasma and tumor samples.", "Concordance of gene detection in plasma and primary tumors."):
            bundle, _ = self.concordance({"lung": (3, 4)}, title)
            self.assertEqual(self.audit(text, bundle)[0].verdict, OPEN)
        bundle, table = self.concordance({"lung": (3, 4)})
        table.df["mutation identified in plasma"] = "Positive"
        self.assertEqual(self.audit(text, bundle)[0].verdict, OPEN)

    def test_incomplete_duplicate_and_uncertain_records_abstain(self):
        for issue in ("duplicate", "status", "missing", "empty", "id_only"):
            bundle, table = self.concordance({"lung": (3, 4)})
            if issue == "duplicate":
                table.df.loc[1, "patient id"] = table.df.loc[0, "patient id"]
            elif issue == "status":
                table.df.loc[1, "mutation identified in tumor tissue"] = "Indeterminate"
            elif issue == "missing":
                table.df.loc[1, "mutation identified in plasma"] = None
            elif issue == "empty":
                table.df.loc[1, "patient id"] = ""
            else:
                table.df.loc[1, ["tumor type", "mutation identified in plasma", "mutation identified in tumor tissue"]] = None
            self.assertEqual(self.audit(self.count_claim(3, 4, "75"), bundle)[0].verdict, OPEN)

    def test_scope_negation_and_conflicting_tables(self):
        bundle, table = self.concordance({"lung": (3, 4)})
        text = self.count_claim(3, 4, "75")
        for changed in (text.replace("was identical", "was not identical"), text.replace("cases", "female cases")):
            self.assertEqual(self.audit(changed, bundle)[0].verdict, OPEN)
        second_bundle, second = self.concordance({"lung": (1, 4)})
        second.sheet_or_object = "Table S20"
        bundle.tables.append(second)
        self.assertEqual(self.audit(text, bundle)[0].verdict, OPEN)
        self.assertTrue(all(p.verdict == YES for p in self.audit(text, bundle, [("S19", table)])))
        self.assertEqual(self.audit(text, bundle, [("S20", second)])[0].verdict, NO)

    def test_range_requires_groups_endpoints_and_extrema(self):
        bundle, _ = self.concordance({"ovary": (4, 4), "pancreas": (3, 3), "lung": (4, 5), "stomach": (1, 2)})
        text = "This concordance between plasma and primary tumor was evident in all four cancer types, and ranged from 100% in ovarian and pancreatic cancers to 50% in stomach cancers."
        good = self.audit(text, bundle)
        self.assertTrue(all(p.verdict == YES for p in good))
        self.assertTrue(any("A1:D3" in c for p in good for c in p.citations))
        self.assertTrue(any("lung 4/5" in p.calculation for p in good))
        ascending = text.replace("100% in ovarian and pancreatic cancers to 50% in stomach cancers", "50% in stomach cancers to 100% in ovarian and pancreatic cancers")
        self.assertTrue(all(p.verdict == YES for p in self.audit(ascending, bundle)))
        for changed in (text.replace("50%", "80%"), text.replace("100% in ovarian and pancreatic", "80% in lung")):
            self.assertIn(NO, [p.verdict for p in self.audit(changed, bundle)])
        self.assertEqual(self.audit(text.replace("four", "five"), bundle)[0].verdict, OPEN)

    def diagnostic(self):
        rows = [(f"p{i}", "lung" if i < 2 else "breast" if i < 10 else "normal",
                 "I" if i < 10 else None, "positive" if i < 2 else "negative") for i in range(20)]
        table = TableArtifact("data/assay.csv", "csv", "", 1,
                              pd.DataFrame(rows, columns=["patient id", "diagnosis", "stage", "test result"]))
        bundle = self.bundle(table)
        return bundle, table

    def pooled(self, text, bundle, context=""):
        return pooled_components(text, diagnostic_sources(bundle), "paper p.1", context_text=context)

    def test_pooled_sensitivity_not_mean_per_type(self):
        bundle, _ = self.diagnostic()
        good = self.pooled("The overall sensitivity was 20% at >99% specificity.", bundle)
        self.assertTrue(all(p.verdict == YES for p in good))
        self.assertIn("2/10", good[0].calculation)
        self.assertEqual(self.pooled("The overall sensitivity was 50% at >99% specificity.", bundle)[0].verdict, NO)
        self.assertEqual(self.pooled("The overall sensitivity was 20% at >100% specificity.", bundle)[1].verdict, NO)
        self.assertEqual(self.pooled("The overall sensitivity was 20% at >=100% specificity.", bundle)[1].verdict, YES)

    def test_roc_average_needs_population_context(self):
        bundle, _ = self.diagnostic()
        text = "The red point on the curve indicates the test’s average performance (20%) at >99% specificity."
        self.assertEqual(self.pooled(text, bundle)[0].verdict, OPEN)
        self.assertTrue(all(p.verdict == YES for p in self.pooled(text, bundle, "ROC curves for the entire cohort.")))
        self.assertEqual(self.pooled(text.replace("performance", "weighted performance"), bundle)[0].verdict, OPEN)

    def test_pooling_cannot_ignore_missing_control_or_wrong_assay(self):
        bundle, table = self.diagnostic()
        text = "The overall sensitivity was 20% at >99% specificity."
        table.df.loc[19, "test result"] = "unknown"
        self.assertEqual(self.pooled(text, bundle)[0].verdict, OPEN)
        table.df.loc[19, ["diagnosis", "stage", "test result"]] = None
        self.assertEqual(self.pooled(text, bundle)[0].verdict, OPEN)
        bundle, table = self.diagnostic()
        _, second = self.diagnostic()
        bundle.tables.append(second)
        self.assertTrue(all(p.verdict == YES for p in self.pooled(text, bundle)))
        second.df.loc[19, "test result"] = "positive"
        self.assertEqual(self.pooled(text, bundle)[0].verdict, OPEN)

    def test_descriptive_order_and_equivalence_are_separate(self):
        rows = [(f"p{s}{g}{i}", g, s, "positive" if i < k else "negative")
                for s, k in [("I", 1), ("II", 3), ("III", 4)] for g in ("a", "b") for i in range(5)]
        table = TableArtifact("stage.csv", "csv", "", 1, pd.DataFrame(rows, columns=["patient id", "diagnosis", "stage", "test result"]))
        sources = diagnostic_sources(self.bundle(table))
        text = "The median sensitivity was 60% for stage II, similar (80%) for stage III, and lower (20%) for stage I."
        parts = scoped_components(text, sources, "paper p.1", [], False)
        order = next(p for p in parts if p.measurement.startswith("Orden descriptivo"))
        self.assertEqual(order.verdict, YES)
        similar = next(p for p in parts if p.measurement.startswith("Similitud"))
        self.assertEqual(similar.verdict, OPEN)
        self.assertIn("20.00 puntos porcentuales", similar.calculation)
        wrong = scoped_components(text.replace("lower", "higher"), sources, "paper p.1", [], False)
        self.assertEqual(next(p.verdict for p in wrong if p.measurement.startswith("Orden descriptivo")), NO)

    def test_components_reach_the_full_claim_verdict_with_valid_sources(self):
        from engine.ai.sentence_classifier import ScientificSentenceClassifier
        from engine.ingestion import PageRecord, PdfArtifact
        from engine.verifier import build_paper_claims
        bundle, table = self.concordance({"lung": (3, 4)})
        text = self.count_claim(3, 4, "75")
        page = PageRecord(1, text, text, [text], sections_found=["Results"])
        bundle.main_pdf = PdfArtifact("paper.pdf", "", False, False, [page])
        bundle.registry.pdf_page_counts["paper.pdf"] = 1
        bundle.title = "Unseen mutation experiment"
        bundle.code_files = []
        claims, _, _ = build_paper_claims(bundle, ScientificSentenceClassifier(), [], [])
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].verdict, YES)
        self.assertEqual(len(claims[0].components), 2)
        self.assertTrue(all(bundle.registry.validate_citation(c) for c in claims[0].evidence_citations))
        table.df.loc[0, "mutation identified in tumor tissue"] = "Not detected"
        claims, _, _ = build_paper_claims(bundle, ScientificSentenceClassifier(), [], [])
        self.assertEqual(claims[0].verdict, NO)


if __name__ == "__main__":
    unittest.main()
