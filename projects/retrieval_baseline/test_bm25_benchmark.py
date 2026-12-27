import json
import math
from pathlib import Path
import tempfile
import unittest

from benchmark import DEFAULT_DATA, load_dataset, ranking_metrics, run_benchmark
from bm25 import BM25Retriever


class BM25Tests(unittest.TestCase):
    def test_known_formula(self):
        model = BM25Retriever({"a": "term term", "b": "other"}, k1=1.2, b=0)
        result = model.search("term")[0]
        expected = math.log(2) * 2 * 2.2 / 3.2
        self.assertEqual(result.doc_id, "a")
        self.assertAlmostEqual(result.score, expected)

    def test_length_normalization(self):
        docs = {"long": "rare noise noise noise noise", "short": "rare"}
        model = BM25Retriever(docs)
        self.assertEqual(model.search("rare")[0].doc_id, "short")

    def test_term_saturation(self):
        model = BM25Retriever({"one": "term", "two": "term term",
                               "four": "term term term term"}, b=0)
        scores = {result.doc_id: result.score for result in model.search("term")}
        self.assertGreater(scores["four"], scores["two"])
        self.assertLess(scores["four"] - scores["two"],
                        2 * (scores["two"] - scores["one"]))

    def test_empty_and_oov(self):
        model = BM25Retriever({"a": "hello", "b": ""})
        self.assertEqual(model.search(""), [])
        self.assertEqual(model.search("unseen"), [])
        self.assertEqual(BM25Retriever({"empty": ""}).search("anything"), [])

    def test_deterministic_ties_and_query_repetition(self):
        model = BM25Retriever({"z": "test", "a": "test"})
        self.assertEqual([row.doc_id for row in model.search("test")], ["a", "z"])
        self.assertEqual(model.search("test test"), model.search("test"))

    def test_top_k(self):
        model = BM25Retriever({"b": "term", "a": "term"})
        self.assertEqual(len(model.search("term", 1)), 1)
        self.assertEqual(len(model.search("term", 10)), 2)

    def test_invalid_k(self):
        model = BM25Retriever({"a": "test"})
        for bad in (0, -1, 1.5, True):
            with self.subTest(k=bad), self.assertRaises(ValueError):
                model.search("test", bad)

    def test_invalid_parameters(self):
        for kwargs in ({"k1": 0}, {"k1": float("nan")}, {"k1": float("inf")},
                       {"b": -0.5}, {"b": 1.1}, {"b": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BM25Retriever({"a": "test"}, **kwargs)

    def test_empty_corpus(self):
        with self.assertRaises(ValueError):
            BM25Retriever({})


class BenchmarkTests(unittest.TestCase):
    def test_hand_calculated_graded_metrics(self):
        scores = ranking_metrics(["miss", "partial", "key"], {"key": 2, "partial": 1}, 3)
        ideal = 3 + 1 / math.log2(3)
        actual = 1 / math.log2(3) + 3 / math.log2(4)
        self.assertAlmostEqual(scores["mrr"], 0.5)
        self.assertAlmostEqual(scores["precision"], 2/3)
        self.assertEqual(scores["recall"], 1)
        self.assertEqual(scores["hit_rate"], 1)
        self.assertAlmostEqual(scores["ndcg"], actual / ideal)

    def test_precision_denominator_and_ideal_ranking(self):
        scores = ranking_metrics(["key"], {"key": 2}, 3)
        self.assertAlmostEqual(scores["precision"], 1/3)
        self.assertEqual(scores["ndcg"], 1.0)

    def test_miss_and_empty(self):
        for ranked in ([], ["other"]):
            self.assertTrue(all(value == 0 for value in
                                ranking_metrics(ranked, {"key": 2}, 3).values()))

    def test_top_k_truncation(self):
        self.assertEqual(ranking_metrics(["other", "key"], {"key": 2}, 1)["recall"], 0)

    def test_duplicate_retrieval_rejected(self):
        with self.assertRaises(ValueError):
            ranking_metrics(["key", "key"], {"key": 2}, 2)

    def test_bad_labels_and_k(self):
        for relevant, k in (({}, 3), ({"key": 0}, 3), ({"key": True}, 3),
                            ({"key": 1}, 0)):
            with self.subTest(relevant=relevant, k=k), self.assertRaises(ValueError):
                ranking_metrics(["key"], relevant, k)

    def test_dataset_integrity(self):
        documents, queries = load_dataset()
        self.assertEqual(len(documents), 30)
        self.assertEqual(len(queries), 24)
        self.assertEqual({query.group for query in queries},
                         {"keyword", "multi_evidence", "ambiguous", "paraphrase"})
        self.assertTrue(all(query.relevance.keys() <= documents.keys()
                            for query in queries))

    def test_unknown_relevance_id_rejected(self):
        dataset = json.loads(DEFAULT_DATA.read_text(encoding="utf-8"))
        dataset["queries"][0]["relevance"] = {"missing": 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps(dataset), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dataset(path)

    def test_report_reproducible(self):
        report = run_benchmark()
        self.assertEqual(report, run_benchmark())
        for model in report["models"].values():
            self.assertEqual(len(model["queries"]), 24)
            self.assertEqual(sum(group["queries"] for group in model["groups"].values()), 24)
            self.assertTrue(all(0 <= score <= 1 for score in model["overall"].values()))


if __name__ == "__main__":
    unittest.main()
