"""HTTP contract and parity tests against the local grounded QA engine."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluate_qa import DEFAULT_CASES, load_cases
from grounded_qa import GroundedAnswerer, build_retriever, load_corpus
from qa_api import MODELS, corpus_digest, create_app
from http_limits import LIMIT_DETAIL, MAX_BODY_BYTES


class QAApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents = load_corpus()
        cls.digest = corpus_digest(cls.documents)
        cls.client = TestClient(create_app())
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_health_and_fingerprint(self):
        result = self.client.get("/healthz")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {
            "status": "ok", "document_count": 46, "models": ["bm25", "hybrid"],
            "corpus_sha256": self.digest,
        })
        self.assertEqual(self.digest, corpus_digest(dict(reversed(
            list(self.documents.items())))))
        self.assertNotEqual(self.digest, corpus_digest({**self.documents, "new": "text"}))

    def test_answer_default_and_exact_source_offsets(self):
        response = self.client.post("/v1/answer", json={
            "question": "How do I renew borrowed books before the due date?"
        })
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["model"], "hybrid")
        self.assertEqual(result["status"], "evidence_found")
        self.assertEqual(result["corpus_sha256"], self.digest)
        self.assertTrue(result["evidence"])
        for citation in result["evidence"]:
            source = self.client.get("/v1/sources/" + citation["doc_id"])
            self.assertEqual(source.status_code, 200)
            value = source.json()
            self.assertEqual(value["doc_id"], citation["doc_id"])
            self.assertEqual(value["corpus_sha256"], self.digest)
            self.assertEqual(value["text"], self.documents[value["doc_id"]])
            self.assertEqual(value["text"][citation["start"]:citation["end"]],
                             citation["text"])

    def test_abstention_is_successful_request_not_http_error(self):
        result = self.client.post("/v1/answer", json={
            "question": "What are the results of the most recent football match?",
            "model": "bm25",
        })
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["status"], "insufficient_evidence")
        self.assertEqual(result.json()["evidence"], [])
        self.assertEqual(result.json()["model"], "bm25")

    def test_invalid_request_bodies_return_422(self):
        invalid = [
            {}, {"question": ""}, {"question": "  \t\n"}, {"question": "x"*501},
            {"question": " "*501}, {"question": 42}, {"question": True},
            {"question": None}, {"question": ["renew"]},
            {"question": "renew books", "model": "unknown"},
            {"question": "renew books", "model": None},
            {"question": "renew books", "min_coverage": 0},
            ["renew books"],
        ]
        for body in invalid:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/v1/answer", json=body).status_code, 422)
        self.assertEqual(self.client.post("/v1/answer", content="{",
                                         headers={"Content-Type": "application/json"}).status_code, 422)

    def test_inclusive_length_limit_and_whitespace(self):
        result = self.client.post("/v1/answer", json={"question": "x"*500})
        self.assertEqual(result.status_code, 200)
        question = "renew borrowed books"
        a = self.client.post("/v1/answer", json={"question": question}).json()
        b = self.client.post("/v1/answer", json={"question": " " + question + " "}).json()
        self.assertEqual(a, b)

    def test_raw_body_limit_is_inclusive_and_precedes_field_validation(self):
        body = b'{"question":"renew borrowed books"}'
        exact = body + b" " * (MAX_BODY_BYTES - len(body))
        headers = {"Content-Type": "application/json"}
        self.assertEqual(self.client.post("/v1/answer", content=exact,
                                         headers=headers).status_code, 200)
        with patch.object(GroundedAnswerer, "answer") as engine:
            response = self.client.post("/v1/answer", content=exact + b" ",
                                        headers=headers)
            self.assertEqual(response.status_code, 413)
            self.assertEqual(response.json(), {"detail": LIMIT_DETAIL})
            engine.assert_not_called()

    def test_escaped_unicode_question_fits_both_limits(self):
        # Astral characters can occupy 12 bytes each when JSON-escaped.
        payload = json.dumps({"question": "\U0001f600" * 500}, ensure_ascii=True).encode()
        self.assertLess(len(payload), MAX_BODY_BYTES)
        response = self.client.post("/v1/answer", content=payload,
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 200)

    def test_validation_errors_do_not_reflect_input(self):
        marker = "synthetic-rejected-input-marker"
        for body in (
            {"question": {"private": marker}},
            {"question": "renew books", "model": marker},
            {"question": "renew books", marker: marker},
        ):
            with self.subTest(body=body):
                response = self.client.post("/v1/answer", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), {"detail": "Invalid request body"})
                self.assertNotIn(marker, response.text)
        response = self.client.post("/v1/answer", content='{"question":"' + marker,
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "Invalid request body"})

    def test_unknown_source_and_wrong_method(self):
        result = self.client.get("/v1/sources/missing-document")
        self.assertEqual(result.status_code, 404)
        self.assertEqual(result.json(), {"detail": "Source not found"})
        self.assertEqual(self.client.get("/v1/answer").status_code, 405)

    def test_openapi_declares_versioned_contract(self):
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/v1/answer", schema["paths"])
        self.assertIn("/v1/sources/{doc_id}", schema["paths"])
        responses = schema["paths"]["/v1/answer"]["post"]["responses"]
        for code in ("413", "422"):
            self.assertEqual(responses[code]["content"]["application/json"]["schema"]["$ref"],
                             "#/components/schemas/ErrorResponse")
        request = schema["components"]["schemas"]["AnswerRequest"]
        self.assertEqual(request["properties"]["question"]["maxLength"], 500)
        self.assertFalse(request["additionalProperties"])
        self.assertEqual(request["properties"]["model"]["enum"], ["bm25", "hybrid"])

    def test_parity_for_all_qa_cases_both_models(self):
        # This checks the adapter, not QA correctness or independent generalization.
        cases = load_cases(DEFAULT_CASES, self.documents)
        self.assertEqual(len(cases), 30)
        for name in MODELS:
            engine = GroundedAnswerer(self.documents, build_retriever(self.documents, name))
            for case in cases:
                with self.subTest(model=name, question=case["question"]):
                    response = self.client.post("/v1/answer", json={
                        "question": case["question"], "model": name,
                    })
                    self.assertEqual(response.status_code, 200)
                    expected = json.loads(json.dumps(asdict(engine.answer(case["question"]))))
                    self.assertEqual(response.json(), {
                        **expected, "model": name, "corpus_sha256": self.digest,
                    })

    def test_index_built_once_during_lifespan(self):
        with patch("qa_api.build_retriever", wraps=build_retriever) as build:
            with TestClient(create_app()) as client:
                self.assertEqual(build.call_count, 2)
                for _ in range(3):
                    self.assertEqual(client.post("/v1/answer", json={
                        "question": "renew borrowed books",
                    }).status_code, 200)
                self.assertEqual(build.call_count, 2)

    def test_missing_corpus_fails_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                with TestClient(create_app(Path(directory) / "missing.json")):
                    self.fail("The API must not serve without a corpus")


if __name__ == "__main__":
    unittest.main()
