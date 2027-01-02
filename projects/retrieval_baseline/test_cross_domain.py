import unittest

from benchmark import DEFAULT_DATA, load_dataset
from cross_domain import (TRANSFER_DATA, compare_domains, measure_latency,
                          paired_comparison, percentile)


def row(qid, score, text=None):
    return {"id": qid, "query": text or qid, "group": "test",
            "relevance": {"doc": 2}, "metrics": {"ndcg": score}}


class CrossDomainTests(unittest.TestCase):
    def test_percentile_interpolation(self):
        self.assertEqual(percentile([0, 10], 0.5), 5)
        self.assertEqual(percentile([2], 0.025), 2)

    def test_percentile_invalid(self):
        for values, p in (([], 0.5), ([1], -0.1), ([1], 1.1)):
            with self.assertRaises(ValueError):
                percentile(values, p)

    def test_constant_paired_delta(self):
        a = [row("a", 0.1), row("b", 0.3)]
        b = [row("b", 0.5), row("a", 0.3)]
        out = paired_comparison(a, b, "ndcg", samples=100)
        self.assertAlmostEqual(out["mean_delta"], 0.2)
        for bound in out["bootstrap_95_interval"]:
            self.assertAlmostEqual(bound, 0.2)
        self.assertEqual((out["candidate_wins"], out["ties"], out["candidate_losses"]),
                         (2, 0, 0))

    def test_paired_counts_and_reproducibility(self):
        a = [row("a", 0.5), row("b", 0.5), row("c", 0.5)]
        b = [row("a", 0.8), row("b", 0.2), row("c", 0.5)]
        out = paired_comparison(a, b, "ndcg", 50, 7)
        self.assertAlmostEqual(out["mean_delta"], 0)
        self.assertEqual(out["candidate_wins"], 1)
        self.assertEqual(out["candidate_losses"], 1)
        self.assertEqual(out["ties"], 1)
        self.assertEqual(out, paired_comparison(a[::-1], b[::-1], "ndcg", 50, 7))

    def test_mismatched_queries_and_duplicates_rejected(self):
        for a, b in (([row("a", 0)], [row("b", 1)]),
                     ([row("a", 0)], [row("a", 1, "different")]),
                     ([row("a", 0), row("a", 0)], [row("a", 1)])):
            with self.assertRaises(ValueError):
                paired_comparison(a, b, "ndcg", 10)

    def test_invalid_metric_samples_and_score(self):
        for metric, samples, score in (("bad", 10, 0.5), ("ndcg", 0, 0.5),
                                       ("ndcg", 10, float("nan")), ("ndcg", 10, 1.1)):
            with self.assertRaises(ValueError):
                paired_comparison([row("a", 0)], [row("a", score)], metric, samples)

    def test_disjoint_fixture_balanced(self):
        old_docs, old_queries = load_dataset(DEFAULT_DATA)
        docs, queries = load_dataset(TRANSFER_DATA)
        self.assertEqual(len(docs), 46)
        self.assertEqual(len(queries), 32)
        self.assertFalse(set(old_docs.values()) & set(docs.values()))
        self.assertFalse({q.text for q in old_queries} & {q.text for q in queries})
        self.assertEqual({group: sum(q.group == group for q in queries)
                          for group in {q.group for q in queries}},
                         {"direct": 8, "paraphrase": 8, "multi_evidence": 8, "ambiguous": 8})

    def test_two_domain_report_reproducible(self):
        report = compare_domains(samples=20)
        self.assertEqual(report, compare_domains(samples=20))
        self.assertEqual(set(report["domains"]), {"technical_glossary", "library_support"})
        for domain in report["domains"].values():
            self.assertEqual(len(domain["benchmark"]["models"]), 4)
            self.assertEqual(len(domain["hybrid_minus_bm25"]), 4)

    def test_latency_counts_and_order(self):
        result = measure_latency(TRANSFER_DATA, 3, repeats=1)
        self.assertEqual(len(result), 4)
        for row in result.values():
            self.assertEqual(row["searches"], 32)
            self.assertGreaterEqual(row["p50_ms"], 0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])


if __name__ == "__main__":
    unittest.main()
