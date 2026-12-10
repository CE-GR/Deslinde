import copy
import unittest

from tools.evaluate_review import metrics, validate


class ReviewerBenchmarkTests(unittest.TestCase):
    def fixture(self):
        rows = [{"claim_id": "study:1", "paper_id": "study", "claim_text": "An exact source sentence.",
                 "source_citation": "[study | paper.pdf p.1]", "adjudicated_verdict": "Verificado"}]
        predictions = [{"claim_id": "study:1", "model_verdict": "No se puede evaluar"}]
        inventory = [{"paper_id": "study", "id_humano": "H1", "texto_del_hallazgo": "A finding.",
                      "fuente": "paper.pdf p.1", "matched_claim_id": "study:1"}]
        return rows, copy.deepcopy(rows), predictions, inventory, copy.deepcopy(rows)

    def test_undefined_precision_is_not_zero_or_perfect(self):
        rows, base, pred, inv, evidence = self.fixture()
        validate(rows, base, pred, inv, evidence)
        result = metrics(rows, pred, inv)
        self.assertIsNone(result["per_label"]["Verificado"]["precision"])
        self.assertEqual(result["per_label"]["Verificado"]["recall"], 0)
        self.assertEqual(result["inventory"]["recall"], 1)

    def test_changed_sentence_with_same_id_rejected(self):
        args = self.fixture()
        args[0][0]["claim_text"] = "A different claim from another run."
        with self.assertRaisesRegex(ValueError, "Incompatible run"):
            validate(*args)

    def test_duplicate_missing_and_invalid_predictions_rejected(self):
        for bad in ([], [{"claim_id": "study:1", "model_verdict": "YES"}],
                    [{"claim_id": "study:1", "model_verdict": "Verificado"}] * 2):
            rows, base, _, inv, ev = self.fixture()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(rows, base, bad, inv, ev)

    def test_cross_paper_match_and_duplicate_inventory_rejected(self):
        for change in ("cross-paper", "duplicate", "empty"):
            args = self.fixture()
            if change == "cross-paper":
                args[3][0]["paper_id"] = "another"
            elif change == "duplicate":
                args[3].append(copy.deepcopy(args[3][0]))
            else:
                args[3].clear()
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(*args)

    def test_evidence_and_label_must_agree(self):
        args = self.fixture()
        args[4][0]["adjudicated_verdict"] = "Contradicho"
        with self.assertRaisesRegex(ValueError, "Evidence and label disagree"):
            validate(*args)

    def test_inventory_unit_is_distinct_from_claim_unit(self):
        rows, base, pred, inv, ev = self.fixture()
        second = dict(inv[0], id_humano="H2")
        inv.append(second)
        inv.append(dict(second, id_humano="H3", matched_claim_id="OMITIDO"))
        validate(rows, base, pred, inv, ev)
        result = metrics(rows, pred, inv)["inventory"]
        self.assertEqual((result["matched"], result["total"], result["distinct_matched_claims"]), (2, 3, 1))

    def test_known_confusion_has_independent_counts(self):
        rows = []
        predictions = []
        for ref, pred, count in [("Verificado", "Verificado", 2), ("Verificado", "No se puede evaluar", 21),
                                 ("Contradicho", "No se puede evaluar", 3), ("No se puede evaluar", "No se puede evaluar", 35)]:
            for _ in range(count):
                key = f"study:{len(rows)+1}"
                rows.append({"claim_id": key, "adjudicated_verdict": ref})
                predictions.append({"claim_id": key, "model_verdict": pred})
        result = metrics(rows, predictions, [])
        self.assertAlmostEqual(result["accuracy"], 37/61)
        self.assertAlmostEqual(result["per_label"]["Verificado"]["recall"], 2/23)
        self.assertAlmostEqual(result["macro_f1"], (4/25 + 70/94)/3)


if __name__ == "__main__":
    unittest.main()
