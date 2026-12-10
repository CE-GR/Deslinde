import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from engine.ai.sentence_classifier import ScientificSentenceClassifier
from engine.verification.data_structure import audit_structure_claim, parse_structure_claim
from engine.ingestion import EvidenceRegistry, PageRecord, PaperBundle, PdfArtifact, TableArtifact
from engine.verifier import build_paper_claims


class DatasetStructureTests(unittest.TestCase):
    def table(self, frame, name="orchard"):
        return TableArtifact(name + ".csv", "csv", "", 1, frame)

    def audit(self, text, tables):
        parsed = parse_structure_claim(text, tables)
        self.assertIsNotNone(parsed)
        registry = EvidenceRegistry("trial", line_counts={t.rel_path: len(t.df) + 1 for t in tables})
        return audit_structure_claim(parsed, registry, "[trial | paper.pdf p.1]")

    def test_seeded_shapes_and_wrong_counts(self):
        rng = random.Random(93814)
        for _ in range(40):
            rows, cols = rng.randint(2, 100), rng.randint(2, 15)
            frame = pd.DataFrame([[1] * cols] * rows)
            table = self.table(frame)
            text = f"The orchard dataset contains {rows} observations and {cols} variables."
            parts = self.audit(text, [table])
            self.assertEqual([p.verdict for p in parts], ["Verificado"] * 2)
            changed = text.replace(f"{rows} observations", f"{rows + 3} observations")
            self.assertEqual(self.audit(changed, [table])[0].verdict, "Contradicho")
            self.assertIsNone(parse_structure_claim(text, [self.table(frame, "valley")]))

    def test_missing_cells_are_not_incomplete_rows(self):
        frame = pd.DataFrame({"x": [None, 2, 3], "y": [None, None, 4]})
        parts = self.audit("The orchard dataset contains 3 missing values and 6 total values.", [self.table(frame)])
        self.assertEqual([p.verdict for p in parts], ["Verificado"] * 2)
        wrong = self.audit("The orchard dataset contains 2 missing values.", [self.table(frame)])
        self.assertEqual(wrong[0].verdict, "Contradicho")
        self.assertIn("orchard.csv:L1-L4", parts[0].citations[-1])

    def test_unparsed_comparison_is_not_verified_by_structure(self):
        frame = pd.DataFrame({"x": [1, None, 3], "y": [1, None, 3]})
        parts = self.audit("Unlike valley, which contains only complete cases, the orchard dataset contains a small number of missing values (nmissing = 2, out of 6 total values).", [self.table(frame)])
        self.assertEqual([p.verdict for p in parts], ["Verificado", "Verificado", "No se puede evaluar"])

    def test_wrong_subject_negation_and_filters_abstain(self):
        table = self.table(pd.DataFrame({"x": [1, 2, 3]}))
        examples = [
            "The orchard dataset does not contain 3 observations.",
            "The orchard dataset will contain 3 observations.",
            "After filtering, the orchard dataset contains 3 observations.",
            "The orchard dataset contains 3 complete cases.",
            "The valley dataset contains 3 observations, unlike orchard.",
            "The orchard dataset contains 3 observations and valley contains 8 variables.",
            "The orchard dataset contains approximately 3 observations.",
            "The orchard dataset contains 3 observations per group.",
            "The orchard dataset contains 3 observations in group A.",
            "The orchard dataset contains 3 observations with positive outcomes.",
        ]
        for text in examples:
            with self.subTest(text=text):
                self.assertIsNone(parse_structure_claim(text, [table]))
        self.assertIsNone(parse_structure_claim("The orchard dataset contains 3 observations.", [table, table]))

    def test_row_count_is_not_patient_count(self):
        table = self.table(pd.DataFrame({"patient_id": [1, 1, 1]}))
        self.assertIsNone(parse_structure_claim("The orchard dataset contains 3 patients.", [table]))
        part = self.audit("The orchard dataset contains 3 records.", [table])[0]
        self.assertEqual(part.verdict, "Verificado")
        self.assertIn("no demuestran sujetos únicos", part.calculation)

    def test_selection_trace_and_recovery_without_finding_role(self):
        text = "The orchard dataset contains 3 observations and 2 variables.\n\nThe instrument is described in another chapter."
        page = PageRecord(page=1, text=text, raw_text=text, lines=text.splitlines(), sections_found=["Results"])
        pdf = PdfArtifact("paper.pdf", "", False, False, [page])
        bundle = SimpleNamespace(paper_id="trial", code_files=[])
        bundle.main_pdf = pdf
        bundle.title = "Study of garden measurements"
        bundle.tables = [self.table(pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}))]
        bundle.registry = EvidenceRegistry("trial", pdf_page_counts={"paper.pdf": 1}, line_counts={"orchard.csv": 4})
        classifier = ScientificSentenceClassifier()
        original = classifier.classify
        def force_other(*args, **kwargs):
            result = original(*args, **kwargs)
            result.role = "other"
            result.finding_prob = 0.0
            return result
        classifier.classify = Mock(side_effect=force_other)
        claims, _, selection = build_paper_claims(bundle, classifier, [], [])
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0].verdict, "Verificado")
        trace = selection["screening_trace"]
        self.assertEqual([r["decision"] for r in trace], ["auditado", "descartado"])
        self.assertEqual(trace[0]["claim_number"], 1)
        self.assertTrue(all(bundle.registry.validate_citation(r["source_citation"]) for r in trace))


if __name__ == "__main__":
    unittest.main()
