# Selective QA: threshold selection and question-holdout audit

A reproducible audit of the existing grounded extractive answerer's fixed weighted-overlap gate. The question is whether a stricter evidence threshold can reduce inappropriate answers without discarding too many answerable cases. This experiment evaluates **abstention**, not calibrated probabilities, neural generation or production factual accuracy.

## Dataset and separation

- Documents: the existing [original synthetic library-support corpus](data/library_support_relevance.json), 46 fictional documents; no external services, real institution or personal information.
- Development: the previously examined [30 QA cases](data/library_qa_cases.json), including 18 answerable and 12 unanswerable. This is not an untouched validation set.
- Question holdout: [24 newly authored cases](data/library_qa_holdout.json), including 12 answerable (6 direct, 4 paraphrases, 2 multi-evidence) and 12 unanswerable (8 missing specifics, 2 partially answerable requests, 2 unrelated). Partial requests are marked unanswerable when an essential part of the complete request cannot be supported. Exact expected source substrings were authored before running the threshold sweep.
- The code checks disjoint IDs and casefold/whitespace-normalized question text, and verifies required spans exist in the corpus. There is no new retrieval training or relevance-label fitting. The holdout shares the same documents, authoring approach and AI assistance as development; it is not an independent domain or independently annotated benchmark. Exact question disjointness does not prove semantic independence.

## Fixed protocol

Use the unchanged BM25 and hybrid retrievers, top_k=5, max_passages=2 and the existing IDF-weighted coverage heuristic. The current default cutoff is 0.55. Compare candidate cutoffs from 0.35 to 1.00 in increments of 0.05 on development only. Select independently for each model using the same fixed rule:

1. Require an unanswerable false-accept rate no greater than 10% on development (at most 1 of 12). This is an illustrative selection constraint, not a safety guarantee.
2. Among feasible cutoffs, maximize the number of strict evidence matches on answerable development questions.
3. Break ties by fewer accepted errors (including incomplete answerable evidence), then lower cutoff. If no candidate meets the budget, report infeasibility rather than relax the rule.
4. Freeze both choices before scoring any holdout question; evaluate only the pre-existing default and each chosen cutoff on the holdout. Do not choose a new cutoff or model based on these holdout results.

An accepted response passes the existing coverage gate. A strict match requires all expected evidence substrings; exact citations are necessary but not proof of relevance or entailment. The metrics are:

- **Answer rate:** accepted / all cases (distinct from the engine's weighted token coverage).
- **Strict evidence recall:** strict matches / answerable cases. Abstentions and incomplete evidence count as misses.
- **Unanswerable false-accept rate:** accepted unanswerable cases / unanswerable cases.
- **Selective error rate:** (accepted - strict matches) / accepted. It counts incomplete/inadequate evidence on answerable cases as well as accepted unanswerable cases. If nothing is accepted, it is undefined, not zero. These are strict fixture-based errors, not human judgments of factual correctness.

## Run and reproduce

From the repository root with Python 3.10+ (verified on Python 3.12.16). The audit is standard-library only:

```sh
python projects/retrieval_baseline/evaluate_selective_qa.py
python projects/retrieval_baseline/evaluate_selective_qa.py --json
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
```

The full JSON reports each development cutoff, the selected cutoff for each model and per-question results for both holdout settings, including exact evidence offsets. The test suite checks split disjointness, metric arithmetic, infeasible policies, deterministic tie-breaking, monotone development acceptance, cutoff independence from holdout changes, and returned citation integrity.

## Measured results (2027-01-02)

Both models selected 0.65 on development. Their development counts are identical at every candidate cutoff; selected rows are shown below. The strict match count was unchanged between the default and selected cutoff.

| Dev cutoff (both models) | Strict evidence | Accepted unanswerable | Answered | Selective error |
| ---: | ---: | ---: | ---: | ---: |
| 0.35 | 14/18 | 4/12 | 20/30 | 6/20 (30.0%) |
| 0.55 (default) | 13/18 | 2/12 | 16/30 | 3/16 (18.8%) |
| 0.60 | 13/18 | 1/12 | 15/30 | 2/15 (13.3%) |
| 0.65 (selected) | 13/18 | 0/12 | 14/30 | 1/14 (7.1%) |
| 0.80 | 11/18 | 0/12 | 12/30 | 1/12 (8.3%) |
| 1.00 | 8/18 | 0/12 | 9/30 | 1/9 (11.1%) |

On the question holdout, the stricter gate **did not meet the 10% false-accept budget** and substantially reduced strict evidence recall.

| Holdout model / cutoff | Strict evidence recall | Unanswerable false accepts | Answer rate | Selective error rate |
| --- | ---: | ---: | ---: | ---: |
| BM25 / 0.55 | 6/12 (50.0%) | 3/12 (25.0%) | 12/24 (50.0%) | 6/12 (50.0%) |
| BM25 / 0.65 | 4/12 (33.3%) | 2/12 (16.7%) | 7/24 (29.2%) | 3/7 (42.9%) |
| Hybrid / 0.55 | 7/12 (58.3%) | 3/12 (25.0%) | 12/24 (50.0%) | 5/12 (41.7%) |
| Hybrid / 0.65 | 4/12 (33.3%) | 2/12 (16.7%) | 7/24 (29.2%) | 3/7 (42.9%) |

For both models, one fewer unanswerable false accept came at the cost of more rejected answerable cases. Hybrid's selective error rate actually increased, from 41.7% to 42.9%, despite stricter abstention. Tightening a heuristic threshold is not a reliable way to detect missing facts.

### Failure examples

- **h-u02 (name of guest wireless network):** accepted at both cutoffs by both models (weighted coverage ~0.762); the selected wireless excerpts discuss network categories but do not give an official network name.
- **h-u10 (equipment collection and available models):** accepted at both cutoffs (coverage ~0.652). The source supports the collection procedure but not the requested current model inventory; the complete request is unsupported.
- **h-a07 (finding accessible rooms):** accepted at both cutoffs (coverage ~0.860), but only the passage describing room features is selected; the expected booking-filter guidance is missing.
- **h-a06 (visitor wireless paraphrase):** both models abstain with zero coverage even though the corpus has the answer. Higher overlap cannot solve vocabulary mismatch.
- **h-a02 (unclaimed holds)** and **h-a09 (reserve loan deadline):** strict matches at the default cutoff become abstentions at 0.65.

### Decision

Do not adopt 0.65 in the CLI or API. The existing 0.55 remains a baseline rather than a validated safety threshold. The experiment is diagnostic; it is not evidence that either setting is appropriate for factual autonomous answering. The small, synthetic, single-corpus sample and strict literal evidence labels limit external validity. There are only 12 unanswerables per split, so a single case changes the false-accept rate by 8.3 percentage points. Future work should improve missing-specific and multi-part evidence detection, then evaluate on new independently annotated data rather than repeatedly optimize this now-observed holdout.

### Actual verification

- 71 core retrieval/QA tests (including 9 new audit tests) and 20 API tests passed locally.
- Full audit JSON was byte-for-byte identical with Python hash seeds 1 and 23.
- Existing Kaggle notebook synchronization and all 11 validator code cells passed; no notebook or publishing workflow changes.
- Original AI-assisted code, synthetic questions, labels and documentation; no paid services. No new training, neural model or remote deployment was performed.
