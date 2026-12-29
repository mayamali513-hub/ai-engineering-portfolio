# Cross-domain retrieval diagnostic

## Question

Does the hybrid ranking improvement observed in the technical glossary development fixture persist on a new, disjoint synthetic domain? The experiment uses the existing TF-IDF, BM25, distributional PPMI, and hybrid RRF implementations unchanged. It estimates variation over the labeled query pairs and measures warm search latency as a local engineering diagnostic.

## Data and protocol

| Fixture | Documents | Queries | Origin |
| --- | ---: | ---: | --- |
| [Technical glossary](data/synthetic_relevance.json) | 30 | 24 | Existing synthetic development fixture |
| [Library support](data/library_support_relevance.json) | 46 | 32 | Original fictional university library support procedures, authored after retrieval settings were fixed |

Both fixtures and their relevance grades are AI-assisted, synthetic and manually authored; the library procedures do not represent any real institution. No personal information or external dataset is included. The new fixture comprises four eight-query groups: direct, paraphrase, multi-evidence and ambiguous. Grade 2 means directly relevant; grade 1 means supportive; judgments are not exhaustive.

Each method is fitted separately on the domain's indexed text (no relevance-label fitting). The distributional vectors are relearned in each domain; what transfers is the algorithm and fixed hyperparameters, not learned embeddings. The new documents and query strings are disjoint from the development fixture. Authoring was not independent or blinded; this is not evidence of real-world generalization.

### Reproduction

From the repository root with Python 3.10 or later, standard library only:

```sh
python projects/retrieval_baseline/cross_domain.py --k 3
python projects/retrieval_baseline/cross_domain.py --k 3 --json
python projects/retrieval_baseline/cross_domain.py --k 3 --timing
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
python scripts/build_retrieval_notebook.py --check
python scripts/validate_kaggle_notebooks.py
```

The comparison uses 2,000 paired bootstrap resamples of the per-query candidate-minus-baseline metric differences, sampled with replacement, using seed 29. Report the mean difference, interpolated 2.5th and 97.5th percentiles, and the number of improved/tied/worse query outcomes. The intervals describe sensitivity to resampled queries in these authored fixtures, not rigorous population inference; queries may be correlated, judgments are not independently sampled and no significance claims are made.

## Measured results (2026-12-29)

Executed locally on Python 3.12.16, Linux x86_64, cutoff k=3. All 49 unit tests passed; benchmark JSON was identical under two different Python hash seeds; all 11 revised notebook code cells executed with the repository validator.

| Domain | Model | MRR@3 | Recall@3 | nDCG@3 | Hit rate@3 |
| --- | --- | ---: | ---: | ---: | ---: |
| Technical glossary | TF-IDF | 0.826 | 0.812 | 0.767 | 0.917 |
| Technical glossary | BM25 | 0.868 | 0.812 | 0.800 | 0.917 |
| Technical glossary | Distributional | 0.826 | 0.799 | 0.779 | 0.917 |
| Technical glossary | Hybrid RRF | 0.861 | 0.861 | 0.823 | 0.958 |
| Library support | TF-IDF | 0.792 | 0.594 | 0.662 | 0.812 |
| Library support | BM25 | 0.776 | 0.604 | 0.664 | 0.812 |
| Library support | Distributional | 0.734 | 0.635 | 0.642 | 0.781 |
| Library support | Hybrid RRF | 0.760 | 0.641 | 0.678 | 0.812 |

### Hybrid minus BM25 (paired differences)

| Domain / measure | Mean difference | 95% resampling interval | Improved / tied / worse |
| --- | ---: | --- | --- |
| Glossary recall | +0.049 | [-0.028, +0.153] | 2 / 21 / 1 |
| Glossary nDCG | +0.022 | [-0.024, +0.085] | 2 / 20 / 2 |
| Library recall | +0.036 | [+0.000, +0.083] | 3 / 29 / 0 |
| Library nDCG | +0.013 | [-0.010, +0.038] | 5 / 26 / 1 |
| Library MRR | -0.016 | [-0.047, +0.000] | 0 / 31 / 1 |

Rounded endpoints and descriptive intervals should not be interpreted as a significant difference. The hybrid model increases recall and graded ranking on both fixtures but loses some reciprocal rank; for the library domain, TF-IDF yields the best MRR. Hybrid and BM25 both miss six of the 32 library queries. Better recall does not imply perfect answering.

### Error analysis

- **p01 (reserve a book held by someone else):** BM25 retrieves the holds policy; hybrid additionally retrieves the supportive renewal document.
- **m02 (accessible room reservation and cancellation):** BM25 returns 2 of 3 relevant passages; hybrid returns all 3.
- **m01 (off-campus subscribed paper paywall):** hybrid places a print-credit passage first, ahead of the relevant paywall guidance. This decreases reciprocal rank (1 to 0.5).
- **p02, p03, p05, p06, p08 and a03:** both BM25 and hybrid miss all judged relevant passages at k=3. Paraphrase recall is only 0.312 (BM25) and 0.375 (hybrid). This is evidence of remaining lexical/context limitations on this fixture.

## Local warm-query latency

Timing is optional (`--timing`). Each model is warmed on every query, then executes five passes through identical query order. Only search calls are timed (no index construction, I/O or network). This single local run produced:

| Model | Library p50 (ms) | Library p95 (ms) | Searches |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.060 | 0.136 | 160 |
| BM25 | 0.032 | 0.049 | 160 |
| Distributional | 0.348 | 2.115 | 160 |
| Hybrid RRF | 0.419 | 1.945 | 160 |

These very small shared-runner measurements vary with load, warm-up, garbage collection and corpus size; do not extrapolate to production. Hybrid has higher observed median latency than BM25 while improving recall. It is not automatically the best choice when speed or the first relevant result is critical.

## Next steps

Use this evaluation as a regression guard for a grounded RAG prototype with explicit evidence citations and abstention. A genuinely independent, appropriately licensed annotated retrieval collection and pretrained embedding baseline are still needed before making generalization claims. No paid APIs, hosting or external credentials were used.
