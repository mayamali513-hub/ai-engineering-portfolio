# Grounded extractive question answering

A local, dependency-free retrieval-augmented answer prototype for a fictional university library support knowledge base. This is an **extractive baseline**, not an LLM-based RAG system: the response consists solely of retrieved source excerpts and citations, or an abstention message. No model downloads, external APIs, network services or credentials are required.

## Architecture

1. Retrieve the top five documents with BM25 or hybrid RRF using the existing implementations.
2. Split retrieved documents into exact sentence spans. Each citation retains the document ID and original character offsets (start inclusive, end exclusive).
3. Compute IDF-weighted overlap between question terms and candidate spans. The fixed question filler list is based on the existing stopword list, preserving negation terms. Unknown question words receive a high IDF weight rather than being silently discarded.
4. Greedily select at most two spans that add uncovered question terms. Each span must match at least two distinct terms.
5. Require weighted coverage of at least 0.55. Below the threshold, return `insufficient_evidence` without citations. Above the threshold, verify every citation is an exact substring of its identified source and return `evidence_found`.

The numeric coverage is **not a calibrated confidence or an entailment score**. The gate cannot detect many unsupported specifics, contradictions or topic drift. No source content is interpreted as an instruction or executed.

## Run

From the repository root (Python 3.10 or later):

```sh
python projects/retrieval_baseline/grounded_qa.py 'How do I renew borrowed books before the due date?'
python projects/retrieval_baseline/grounded_qa.py 'What are the results of the most recent football match?'
python projects/retrieval_baseline/grounded_qa.py --model bm25 --json 'How do I reset a forgotten password?'
python projects/retrieval_baseline/evaluate_qa.py
python projects/retrieval_baseline/evaluate_qa.py --json
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
```

Example (verified locally):

```text
Relevant source excerpts (verify they address your question):
- Borrowed books can be renewed through My Library Account before the due date. [renewal:0-77]
```

An unrelated football question returns `Insufficient supporting evidence in the indexed corpus.`

## Evaluation

The corpus is the existing [fictional library support fixture](data/library_support_relevance.json) of 46 original synthetic documents. The new [QA case fixture](data/library_qa_cases.json) contains 30 AI-assisted, manually authored questions: 18 answerable (single- and multi-evidence) and 12 unanswerable (absent values, near-domain requests, unrelated questions). No real institution or personal data is represented. Expected evidence consists of document IDs and literal source-substring requirements. All required spans are checked against the corpus. The labels are not independently annotated or exhaustive.

Fixed evaluation settings: top_k=5, max_passages=2, weighted overlap threshold=0.55. These settings were chosen before running the diagnostic and were not fitted on its case labels. The evaluation compares both retrievers using the same evidence selector.

Metrics:

- **Strict evidence recall:** fraction of answerable queries whose returned citations include every required literal source substring. This is more conservative than checking only relevant document IDs, but it is not a semantic answer correctness assessment.
- **Unanswerable abstention rate:** fraction of designated unanswerable questions correctly declined.
- **Answer rate:** fraction of all cases returning at least one passage.
- **Citation validity:** all reported citation offsets correspond to the exact original substring. Validity does not imply relevance or truth.

### Measured results (2026-12-30)

Executed locally with the dependency-free implementation. All 62 repository unit tests passed; QA evaluation JSON was identical across two different Python hash seeds.

| Retriever | Strict expected evidence | Unanswerable abstention | Accepted questions | Exact citation spans |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 13/18 (72.2%) | 10/12 (83.3%) | 16/30 (53.3%) | 24/24 |
| Hybrid RRF | 13/18 (72.2%) | 10/12 (83.3%) | 16/30 (53.3%) | 24/24 |

Both approaches obtained identical aggregate results with this selector. Hybrid's retrieval recall advantage on the earlier benchmark did not translate into a better QA diagnostic; BM25 is a useful lower-compute alternative. Neither is sufficient for unsupervised factual answering.

### Failure analysis

- **u10 (current library director):** the corpus contains no director name. The gate nevertheless accepts unrelated opening-hours and remote-access excerpts with overlapping words.
- **u11 (individual print balance):** the corpus explains the balance system but cannot know a particular person's balance. The gate accepts related generic instructions. Exact citations alone cannot establish whether the requested fact exists.
- **a15 (room booking plus cancellation):** selected cancellation guidance and an irrelevant orientation excerpt rather than both required reservation and cancellation spans.
- **a12 (quiet-study paraphrase):** vocabulary mismatch yields zero accepted evidence and an abstention despite an answerable case.

The two false accepts are deliberate reported failures, not hidden or treated as correct answers. The fixture is small and purpose-built; no production or statistical generalization claim is made. The sentence splitter is simple, coverage ignores linguistic entailment, and the retrievers lack neural semantic understanding. This prototype is suitable for engineering demonstrations, not real library advice.

## Selective QA threshold audit (2027-01-02)

The [development-only selection and question-holdout audit](SELECTIVE_QA.md) measures the trade-off between abstention and strict evidence recall. Both models selected 0.65 using development cases, but on 24 new questions the selected gate still accepted 2/12 unanswerables and recovered only 4/12 answerable cases. The default cutoff remains unchanged; this is a diagnostic rather than a deployment recommendation.

## Next steps

A [validated local HTTP interface](QA_API.md) is now available. Next, improve handling of requests for missing specifics and multi-evidence questions, and evaluate independently annotated QA cases. Add an optional appropriately licensed local language model only when available; retain the source integrity checks and separately evaluate unsupported claims.
