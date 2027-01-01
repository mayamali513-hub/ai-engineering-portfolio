# Grounded QA HTTP API

An optional, local FastAPI application exposing the existing [grounded extractive QA engine](GROUNDED_QA.md). The service returns exact source excerpts or an explicit abstention, not generated prose. The core retrieval and QA code remains dependency-free; the HTTP adapter requires free open-source Python packages.

## Architecture and contract

- During application lifespan startup, load the fixed synthetic corpus and construct BM25 and hybrid indexes once per server worker. Requests reuse the read-only runtime state; startup fails if the corpus cannot be loaded.
- Enforce an 8,192-byte (8 KiB) limit on POST request bodies in ASGI middleware before JSON parsing. A valid declared Content-Length above the limit is rejected immediately; actual body bytes are counted even without a length header. A disconnected partial request never reaches the engine.
- Validate the JSON request with Pydantic. The question must be a string of 1–500 characters and may not be blank; surrounding whitespace is stripped after the length check. Only `bm25` and `hybrid` are accepted, with hybrid as the default. Unexpected fields are rejected; clients cannot override evidence thresholds or specify a filesystem path.
- Call the same QA engine as the CLI (top_k=5, max_passages=2, coverage threshold=0.55). An answer or abstention is a successful HTTP request, both with status 200. The coverage value is weighted token overlap, **not** confidence or entailment.
- Return a SHA-256 fingerprint of the indexed document mapping: UTF-8 JSON with sorted keys, no ASCII escaping, and comma/colon separators without whitespace. Each returned source carries the same fingerprint so clients can verify which corpus version produced an excerpt.
- Look up the exact source by its document ID. Character offsets are Python Unicode code-point indices, start inclusive and end exclusive; clients can verify the excerpt via `source.text[start:end]` in Python. JavaScript UTF-16 slicing may require conversion for non-BMP characters.

| Method and path | Response |
| --- | --- |
| GET /healthz | HTTP 200 readiness after successful startup, document count, models, corpus fingerprint |
| POST /v1/answer | HTTP 200 with model, corpus fingerprint, status, coverage, reason, evidence; HTTP 413 for oversized bodies; HTTP 422 for invalid JSON/request fields |
| GET /v1/sources/{doc_id} | HTTP 200 with full synthetic source and fingerprint; HTTP 404 for unknown document ID |
| GET /docs | Interactive OpenAPI documentation; schema also available at /openapi.json |

## Run locally

Python 3.12 was used for verification. From the repository root, create an isolated environment and install the optional direct dependencies and the tested Starlette version:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r projects/retrieval_baseline/requirements-api.txt
python -m uvicorn qa_api:app --app-dir projects/retrieval_baseline --host 127.0.0.1 --port 8000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Visit http://127.0.0.1:8000/docs while the server is running. Installation may need package-index access; no model downloads, external service calls, API keys or paid resources are needed at runtime. Versions in the requirements file match the local tested environment; remaining transitive dependencies are not fully locked, and a fresh installation was not tested.

In a second terminal:

```sh
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I renew borrowed books before the due date?"}'
curl -s http://127.0.0.1:8000/v1/sources/renewal
curl -s http://127.0.0.1:8000/v1/answer \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the results of the most recent football match?"}'
```

Verified renewal response (fingerprint omitted **only** here for readability):

```json
{
  "model": "hybrid",
  "status": "evidence_found",
  "coverage": 0.7766010922057672,
  "reason": "coverage_gate_passed",
  "evidence": [{
    "doc_id": "renewal",
    "start": 0,
    "end": 77,
    "text": "Borrowed books can be renewed through My Library Account before the due date."
  }]
}
```

The football question returned `insufficient_evidence`, coverage 0.0, and an empty evidence array. The source lookup returned the exact substring at offsets 0–77 and the same document fingerprint.

## Verification (2026-12-31)

From the repository root:

```sh
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
(cd projects/retrieval_baseline && python -m unittest discover -s api_tests -v)
python scripts/build_retrieval_notebook.py --check
python scripts/validate_kaggle_notebooks.py
```

The API tests live separately so the original retrieval suite works without FastAPI or HTTP client dependencies.

| Check | Actual result |
| --- | --- |
| Existing retrieval and QA unit tests | 62 passed |
| API contract tests | 10 passed, including 60 HTTP-to-engine parity cases (30 fixture questions × 2 models) |
| Live Uvicorn loopback requests | Health, answer, source lookup and abstention returned 200; blank question returned 422; unknown source returned 404 |
| Notebook generator consistency | Passed; notebook unchanged |
| Repository notebook validator | All 11 code cells executed for maryamali2965/tf-idf-vs-bm25-retrieval |

Tests ran with Python 3.12.16, FastAPI 0.141.1, Starlette 1.6.0, Pydantic 2.13.4, Uvicorn 0.52.1 and HTTPX 0.28.1. Starlette emitted a deprecation warning for the HTTPX-based test client; the installed version still works, and no untested alternative was introduced. The live HTTP smoke test was performed on loopback using a temporary free port and the server was shut down afterward.

All 60 parity cases compare the adapter's complete answer (including evidence spans) with the direct engine result. They are **not** 60 correct factual answers and do not improve the existing QA accuracy measurements.

## Request boundary and regression checks (2027-01-01)

The 500-character question limit is distinct from the 8 KiB POST body limit. The latter includes all request-body JSON bytes, including whitespace and escaping, after HTTP transfer framing (not headers or chunk framing). Exactly 8,192 bytes are allowed; 8,193 are not. The limit accommodates a 500-character question even when all its characters require a 12-byte JSON escape pair. This is a fixed local demo policy, not a measured production capacity limit.

The standalone ASGI guard rejects oversized Content-Length declarations early, then counts actual body chunks before accumulating them. It replays the complete bounded payload to FastAPI once; it does not attempt to repair invalid HTTP framing. The response is HTTP 413 with `{"detail":"Request body exceeds 8192 bytes"}`. Framework request-validation errors now return HTTP 422 with `{"detail":"Invalid request body"}` rather than echoing rejected input or field names. The OpenAPI response schemas describe both errors. Successful answer responses, model settings and source lookups are unchanged. Clients of the earlier unmerged prototype must handle the new fixed-string 422 detail instead of the earlier framework-specific error list. HTTP framing and other server/parser errors are outside that 422 contract.

The direct ASGI tests cover multiple chunks, the exact limit, early header rejection, a deliberately understated length delivered at the ASGI layer, disconnect before completion, empty bodies and pass-through for non-POST/non-HTTP scopes. The middleware counts actual bytes even when a client lacks Content-Length. Invalid or conflicting HTTP framing is handled by the server; the understated-length test does not imply such a wire request is accepted by Uvicorn.

To repeat the live regression checks, start Uvicorn as shown above and run this command from the repository root in another terminal (the script contacts only loopback):

```sh
python projects/retrieval_baseline/api_tests/smoke_http_limits.py --port 8000
```

Actual local verification used the same installed Python/package versions as the previous run and the existing synthetic corpus. All tests were run again; no package installation or external connection was required.

| Check | Observed result |
| --- | --- |
| Retrieval and QA unit tests | 62/62 passed |
| HTTP API and direct ASGI tests | 20/20 passed (10 new tests; 60 existing model/fixture parity subcases still pass) |
| Live Content-Length body at 8,192 / 8,193 bytes | HTTP 200 / 413 |
| Live multi-chunk HTTP/1.1 body at 8,192 / 8,193 bytes | HTTP 200 / 413 |
| Live invalid field and subsequent valid request | HTTP 422 with fixed error, then 200 |
| Notebook generator consistency and validator | Passed; all 11 existing code cells executed, notebook unchanged |

The live checks ran against a temporary loopback Uvicorn server, then shut it down. No throughput, memory-usage or denial-of-service resistance claims were measured. The installed Starlette HTTPX test-client deprecation warning persists.

## Data and limitations

The only indexed data is [library_support_relevance.json](data/library_support_relevance.json), 46 original fictional university library-support documents. Parity tests use the existing [library_qa_cases.json](data/library_qa_cases.json), with 30 manually authored AI-assisted questions. Neither dataset is independently annotated. No real institution, personal data or external dataset is represented. The canonical document fingerprint in this run was `191bc2a3b98daee9441c28943a3f2e6391ccf10edc8686b0c2e6ef68497d0dcb`.

The API adapter does not fix the underlying false accepts, vocabulary mismatch or other coverage-gate limitations detailed in the QA report. It exposes excerpts, not an LLM. There is no authentication, access control, rate limiting, TLS, persistent index, streaming response or load testing. The 8 KiB guard limits buffered POST payloads in the application, not server/proxy buffering, connection count, header size, slow uploads, concurrent requests or total process memory. The 500-character field limit still applies after JSON parsing. Redacted validation errors do not guarantee that other server or proxy logs exclude request contents. It is deliberately a loopback demo: do not publish it to the internet or replace the synthetic corpus with sensitive documents. Startup and memory costs are incurred per worker. This is not production deployment or advice about a real library.

Implementation, tests and documentation were AI-assisted; review the pull request and reproduce results before relying on them.
