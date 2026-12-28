import math
import unittest

from benchmark import run_benchmark
from hybrid import HybridRetriever
from retrieval import Result
from semantic import DistributionalRetriever, content_tokens


class FixedSearcher:
    def __init__(self, results):
        self.results = results
        self.depth = None

    def search(self, query, k=5):
        self.depth = k
        return self.results[:k]


class DistributionalTests(unittest.TestCase):
    def test_shared_contexts_link_different_words(self):
        model = DistributionalRetriever({
            "cats": "cat furry pet", "dogs": "dog furry pet",
            "cars": "car engine road",
        })
        # A query word absent from the other document can still retrieve it.
        ranked = [row.doc_id for row in model.search("cat", 3)]
        self.assertIn("dogs", ranked)
        self.assertNotIn("cars", ranked)

    def test_no_positive_context_and_oov(self):
        model = DistributionalRetriever({"a": "alpha", "b": "", "c": "the of"})
        self.assertEqual(model.search("alpha"), [])
        self.assertEqual(model.search("unseen"), [])
        self.assertEqual(model.search(""), [])

    def test_stopwords(self):
        self.assertEqual(content_tokens("The API is in use"), ["api", "use"])

    def test_word_vectors_are_normalized(self):
        model = DistributionalRetriever({"a": "alpha beta gamma", "b": "delta epsilon"})
        for v in model.word_vectors.values():
            if v:
                self.assertAlmostEqual(math.fsum(x*x for x in v.values()), 1.0)
                self.assertTrue(all(x > 0 for x in v.values()))

    def test_scores_and_order_deterministic(self):
        documents = {"b": "same content", "a": "same content", "c": "other words"}
        model = DistributionalRetriever(documents)
        results = model.search("same")
        self.assertEqual([r.doc_id for r in results], ["a", "b"])
        self.assertTrue(all(0 < r.score <= 1 for r in results))
        self.assertEqual(results, DistributionalRetriever(dict(reversed(
            list(documents.items())))).search("same"))

    def test_invalid_corpus_window_and_k(self):
        with self.assertRaises(ValueError):
            DistributionalRetriever({})
        with self.assertRaises(ValueError):
            DistributionalRetriever({"a": "test"}, window=0)
        with self.assertRaises(ValueError):
            DistributionalRetriever({"a": "test"}).search("test", False)


class HybridTests(unittest.TestCase):
    def test_rank_fusion_hand_calculated(self):
        left = FixedSearcher([Result("a", 100), Result("b", 0.1)])
        right = FixedSearcher([Result("b", 0.99), Result("c", 0.98)])
        model = HybridRetriever([left, right], rank_constant=10)
        ranked = model.search("query", 3)
        self.assertEqual([row.doc_id for row in ranked], ["b", "a", "c"])
        self.assertAlmostEqual(ranked[0].score, 1/12 + 1/11)

    def test_cutoff_increases_candidate_depth(self):
        left = FixedSearcher([Result(str(i), 1) for i in range(20)])
        result = HybridRetriever([left], candidate_depth=2).search("q", 5)
        self.assertEqual(left.depth, 5)
        self.assertEqual(len(result), 5)

    def test_ties_and_empty_component(self):
        a = FixedSearcher([Result("z", 1)])
        b = FixedSearcher([Result("a", 999)])
        empty = FixedSearcher([])
        self.assertEqual([r.doc_id for r in HybridRetriever([a,b,empty]).search("q")],
                         ["a", "z"])
        self.assertEqual(HybridRetriever([empty]).search("q"), [])

    def test_duplicate_candidates_rejected(self):
        model = HybridRetriever([FixedSearcher([Result("a", 1), Result("a", 2)])])
        with self.assertRaises(ValueError):
            model.search("q")

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            HybridRetriever([])
        with self.assertRaises(ValueError):
            HybridRetriever([FixedSearcher([])], rank_constant=0)
        with self.assertRaises(ValueError):
            HybridRetriever([FixedSearcher([])], candidate_depth=0)

    def test_benchmark_all_four_models(self):
        report = run_benchmark()
        self.assertEqual(set(report["models"]), {"TF-IDF", "BM25", "Distributional", "Hybrid RRF"})
        # All outputs are derived from the same preserved fixture and cutoff.
        for model in report["models"].values():
            self.assertEqual(len(model["queries"]), 24)
            self.assertTrue(all(0 <= score <= 1 for score in model["overall"].values()))


if __name__ == "__main__":
    unittest.main()
