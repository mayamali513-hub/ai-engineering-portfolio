"""Check policy selection, split isolation, metrics and reproducibility."""
import json
from pathlib import Path
import tempfile
import unittest

from evaluate_qa import DEFAULT_CASES, load_cases
from evaluate_selective_qa import (
    BASELINE_THRESHOLD, FALSE_ACCEPT_BUDGET, HOLDOUT_CASES, MODELS,
    THRESHOLDS, check_disjoint, run_audit, select_threshold, summarize,
)
from grounded_qa import Evidence, load_corpus, valid_evidence


def candidate(threshold, strict, errors, false_rate):
    return {"threshold": threshold, "strict_matches": strict,
            "accepted_errors": errors, "unanswerable_false_accept_rate": false_rate}


class SelectionTests(unittest.TestCase):
    def test_selection_priority_and_budget(self):
        rows = [
            candidate(.35, 15, 1, .20),  # infeasible, even with more strict matches
            candidate(.45, 11, 0, .00),  # fewer strict matches
            candidate(.55, 12, 3, .10),  # inclusive budget
            candidate(.65, 12, 1, .08),  # selected (fewer errors, then lower cutoff)
            candidate(.75, 12, 1, .00),
        ]
        self.assertEqual(select_threshold(rows), rows[3])
        self.assertEqual(select_threshold([rows[2]]), rows[2])

    def test_no_feasible_threshold_is_explicit(self):
        self.assertIsNone(select_threshold([candidate(.55, 3, 2, .25)]))
        self.assertIsNone(select_threshold([]))

    def test_selective_error_includes_incomplete_evidence(self):
        result = {"total":10, "answerable":6, "unanswerable":4,
                  "accepted":5, "strict_matches":2, "answer_rate":.5,
                  "strict_evidence_recall":2/6, "unanswerable_false_accepts":1}
        row = summarize(result, .55)
        self.assertEqual(row["accepted_errors"], 3)  # 1 unanswerable + 2 incomplete
        self.assertEqual(row["selective_error_rate"], .6)
        self.assertEqual(row["unanswerable_false_accept_rate"], .25)

    def test_selective_error_undefined_for_no_answers(self):
        result = {"total":4, "answerable":2, "unanswerable":2,
                  "accepted":0, "strict_matches":0, "answer_rate":0.0,
                  "strict_evidence_recall":0.0, "unanswerable_false_accepts":0}
        row = summarize(result, 1.0)
        self.assertEqual(row["accepted_errors"], 0)
        self.assertIsNone(row["selective_error_rate"])

    def test_disjoint_rejects_ids_and_normalized_questions(self):
        dev = [{"id":"one","question":"How  to Renew?"}]
        for test in (
            [{"id":"one","question":"Different question"}],
            [{"id":"two","question":"how to renew?"}],
            [{"id":"two","question":"Other"}, {"id":"three","question":" other "}],
        ):
            with self.subTest(test=test), self.assertRaises(ValueError):
                check_disjoint(dev, test)
        check_disjoint(dev, [{"id":"two","question":"Different question"}])


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_corpus()
        cls.development = load_cases(DEFAULT_CASES, cls.documents)
        cls.holdout = load_cases(HOLDOUT_CASES, cls.documents)
        cls.audit = run_audit()

    def test_fixture_and_split_counts(self):
        self.assertEqual(len(self.development), 30)
        self.assertEqual(len(self.holdout), 24)
        self.assertEqual(sum(c["answerable"] for c in self.holdout), 12)
        self.assertEqual(sum(c.get("kind") == "multi_evidence" for c in self.holdout), 2)
        self.assertTrue(all(not c["answerable"] for c in self.holdout if c["kind"] == "partial"))
        check_disjoint(self.development, self.holdout)

    def test_audit_reproducible_and_monotone_on_development(self):
        self.assertEqual(self.audit, run_audit())
        for name in MODELS:
            model = self.audit["models"][name]
            curve = model["development_curve"]
            self.assertEqual(tuple(row["threshold"] for row in curve), THRESHOLDS)
            selected = select_threshold(curve)
            self.assertEqual(model["selected_threshold"],
                             selected["threshold"] if selected else None)
            if selected is not None:
                self.assertLessEqual(selected["unanswerable_false_accept_rate"], FALSE_ACCEPT_BUDGET)
            counts = [row["accepted"] for row in curve]
            self.assertEqual(counts, sorted(counts, reverse=True))

    def test_holdout_change_does_not_change_selection(self):
        # Use a different, valid holdout subset. Development curve and cutoff
        # must remain identical; this would catch a selection-on-test regression.
        subset = [next(c for c in self.holdout if c["answerable"]),
                  next(c for c in self.holdout if not c["answerable"])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "subset.json"
            path.write_text(json.dumps({"cases":subset}), encoding="utf-8")
            other = run_audit(holdout_path=path)
        for name in MODELS:
            a, b = self.audit["models"][name], other["models"][name]
            self.assertEqual(a["development_curve"], b["development_curve"])
            self.assertEqual(a["selected_threshold"], b["selected_threshold"])
            self.assertEqual(b["holdout_baseline"]["summary"]["total"], 2)

    def test_holdout_only_baseline_and_selected_and_exact_citations(self):
        for name in MODELS:
            model = self.audit["models"][name]
            self.assertEqual(model["holdout_baseline"]["summary"]["threshold"], BASELINE_THRESHOLD)
            selected = model["holdout_selected"]
            if selected is not None:
                self.assertEqual(selected["summary"]["threshold"], model["selected_threshold"])
            for item in (model["holdout_baseline"], selected):
                if item is None:
                    continue
                rows = item["rows"]
                self.assertEqual({row["id"] for row in rows}, {case["id"] for case in self.holdout})
                self.assertEqual(item["summary"]["accepted_errors"],
                                 sum(row["accepted"] and not row["strict_evidence_match"] for row in rows))
                for row in rows:
                    for citation in row["citations"]:
                        self.assertTrue(valid_evidence(self.documents, Evidence(**citation)))


if __name__ == "__main__":
    unittest.main()
