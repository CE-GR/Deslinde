import unittest
from types import SimpleNamespace

import pandas as pd

from engine.ingestion import EvidenceRegistry, TableArtifact
from engine.verification.measurements import OPEN, YES, NO, diagnostic_sources, scoped_components


class MeasurementsTest(unittest.TestCase):
    def source(self, rows, columns, note="", sheet="Example"):
        table = TableArtifact("data/example.csv", "csv", sheet, 1, pd.DataFrame(rows, columns=columns))
        page = SimpleNamespace(page=3, text=note)
        bundle = SimpleNamespace(main_pdf=SimpleNamespace(rel_path="paper.pdf", pages=[page]),
                                 registry=EvidenceRegistry("Example"), tables=[table])
        return diagnostic_sources(bundle)

    def stages(self):
        rows = [(i, site, stage, result) for i, (site, stage, result) in enumerate([
            ("A","I","positive"),("B","I","negative"),("B","I","negative"),("B","I","negative"),
            ("A","II","positive"),("B","II","positive"),("B","II","positive"),("B","II","negative")])]
        return rows, ["subject_id", "diagnosis", "stage", "test result"]

    def audit(self, text, sources, refs=()):
        return scoped_components(text, sources, "paper p.1", refs, bool(refs))

    def test_swap_is_detected_even_when_numbers_exist_in_the_table(self):
        src = self.source(*self.stages())
        good = self.audit("Median sensitivity was 50% for stage I and 83% for stage II.", src)
        bad = self.audit("Median sensitivity was 83% for stage I and 50% for stage II.", src)
        self.assertEqual([p.verdict for p in good], [YES,YES])
        self.assertEqual([p.verdict for p in bad], [NO,NO])
        self.assertIn("b 0/3",good[0].calculation)

    def test_duplicate_id_unknown_result_and_missing_stage_abstain(self):
        rows, cols = self.stages()
        for bad in ([rows[0], *rows], [*rows,(99,"B","III","indeterminate")], [*rows,(99,"B",None,"negative")]):
            src = self.source(bad, cols)
            self.assertEqual(self.audit("Median sensitivity was 50% for stage I.",src)[0].verdict,OPEN)

    def test_conflicting_sheets_and_explicit_sheet_scope(self):
        rows, cols = self.stages()
        one = self.source(rows, cols)
        two = self.source([(i,g,s,"positive") for i,g,s,_ in rows],cols,sheet="Second")
        both = one + two
        text = "Median sensitivity was 50% for stage I."
        self.assertEqual(self.audit(text,both)[0].verdict,OPEN)
        self.assertEqual(self.audit(text,both,[("First",one[0].table)])[0].verdict,YES)
        self.assertEqual(self.audit(text,both,[("Second",two[0].table)])[0].verdict,NO)
        self.assertEqual(self.audit(text,one+self.source(rows,cols))[0].verdict,YES)

    def test_pooled_accuracy_does_not_verify_localization_or_imply_grouping(self):
        cols = ["subject_id","diagnosis","most likely prediction","second most likely prediction"]
        rows = [(1,"Esophagus","Upper GI","Liver"),(2,"Stomach","Upper GI","Liver"),
                (3,"Liver","Liver","Upper GI"),(4,"Liver","Upper GI","Liver")]
        text = "We localized the source to a single organ in a median of 75% of patients."
        self.assertEqual(self.audit(text,self.source(rows,cols))[0].verdict,OPEN)
        src = self.source(rows,cols,"We grouped together patients with esophageal and gastric cancers.")
        part = self.audit(text,src)[0]
        self.assertEqual(part.verdict,YES)
        self.assertTrue(any("paper.pdf p.3" in c for c in part.citations))
        self.assertEqual(self.audit(text.replace("single organ","two sites"),src)[0].verdict,NO)

    def test_probability_ties_remain_pending(self):
        cols = ["subject_id","diagnosis","A probability","B probability","C probability"]
        src = self.source([(1,"A",.4,.4,.2),(2,"B",.4,.4,.2),(3,"C",.4,.2,.4)],cols)
        self.assertEqual(self.audit("We localized a single organ in a median of 100% of cases.",src)[0].verdict,OPEN)
