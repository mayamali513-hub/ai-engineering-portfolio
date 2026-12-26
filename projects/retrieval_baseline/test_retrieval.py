import unittest
from retrieval import TfidfRetriever, evaluate, tokenize


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.retriever = TfidfRetriever({
            "a": "Python unit tests and testing",
            "b": "Python data science and analytics",
            "c": "Docker containers",
        })

    def test_tokenization(self):
        self.assertEqual(tokenize("Python, PYTHON!"), ["python", "python"])

    def test_relevance(self):
        self.assertEqual(self.retriever.search("unit tests")[0].doc_id, "a")

    def test_empty_query(self):
        self.assertEqual(self.retriever.search(""), [])

    def test_oov_query(self):
        self.assertEqual(self.retriever.search("unseenword"), [])

    def test_top_k(self):
        self.assertEqual(len(self.retriever.search("python", k=1)), 1)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("python", k=0)

    def test_deterministic_ties(self):
        index = TfidfRetriever({"z": "test", "a": "test"})
        self.assertEqual([r.doc_id for r in index.search("test")], ["a", "z"])

    def test_empty_document(self):
        self.assertEqual(TfidfRetriever({"x": ""}).search("query"), [])

    def test_metrics(self):
        scores = evaluate(self.retriever, [("docker", {"c"}), ("unknown", {"b"})])
        self.assertEqual(scores, {"mrr_at_k": 0.5, "hit_rate_at_k": 0.5})

    def test_empty_corpus(self):
        with self.assertRaises(ValueError):
            TfidfRetriever({})


if __name__ == "__main__":
    unittest.main()
