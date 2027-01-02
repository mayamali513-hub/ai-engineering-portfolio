# Retrieval experiments: lexical, distributional and hybrid search

A dependency-free comparison of TF-IDF, BM25, corpus-trained sparse distributional vectors and hybrid retrieval. Each exposes the same `search(query, k)` interface. These experiments build toward retrieval-augmented generation (RAG).

## Run

From the repository root with Python 3.10 or later:

```sh
python projects/retrieval_baseline/retrieval.py
python projects/retrieval_baseline/benchmark.py --k 3
python projects/retrieval_baseline/benchmark.py --k 5
python projects/retrieval_baseline/benchmark.py --k 3 --json
python projects/retrieval_baseline/cross_domain.py --timing
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
python scripts/build_retrieval_notebook.py --check
python scripts/validate_kaggle_notebooks.py
```

The original four-document smoke test remains available. JSON output contains per-query judgments, retrieved document IDs, metrics and group averages. The revised, self-contained [Kaggle notebook](../../kaggle/tf-idf-vs-bm25-retrieval/) embeds the actual source definitions and both datasets. Regenerate it with `python scripts/build_retrieval_notebook.py`.

## Methods

- **TF-IDF:** log-scaled term frequency, smoothed inverse document frequency, L2-normalized cosine similarity.
- **BM25:** an inverted index, positive inverse document frequency, term-frequency saturation (k1=1.2), document-length normalization (b=0.75).
- **Distributional:** fixed stopwords and a symmetric context window of four content tokens. Fit positive pointwise mutual information (PPMI) word-context vectors on indexed document text only; weight and pool normalized vectors using IDF and log-scaled counts, then rank by cosine similarity. Words with no learned positive context and out-of-vocabulary terms are ignored. This statistical baseline captures shared context, not the knowledge or generalization of a pretrained neural embedding model.
- **Hybrid RRF:** fuse BM25 and distributional rankings using equal-weight reciprocal rank fusion, adding 1/(60+rank) for each candidate, with candidate depth at least 10. No raw scores are mixed.

Settings are fixed, not optimized against relevance judgments. All methods break ties by document ID, and omit documents without a positive score. No packages, network, GPU, or API credentials are required.

## Dataset and evaluation

[synthetic_relevance.json](data/synthetic_relevance.json), version 1.0, contains 30 original synthetic software-engineering snippets and 24 manually authored queries (six each in keyword, multi-evidence, ambiguous, paraphrase groups). Development is AI-assisted. No external or personal data is used. Grade 2 means directly relevant, grade 1 supportive or partially relevant, and all other documents are treated as grade 0. Labels are illustrative, not independent or exhaustive. Both lexical and distributional models are fitted only on document text, with no relevance-label fitting.

Macro-averaged measures: mean reciprocal rank (MRR), precision (relevant returns divided by k, including empty positions), recall (relevant returns divided by all labeled relevant documents), hit rate (at least one relevant return), and nDCG (graded gain `2^grade - 1` discounted by log rank, normalized by ideal DCG at k).

## Grounded question answering (2026-12-30)

[Grounded QA prototype](GROUNDED_QA.md) reuses BM25 or hybrid retrieval to extract exact cited passages, validate source offsets and decline questions below a fixed evidence-coverage threshold. It has a separate 30-question diagnostic for answerable and unanswerable requests, and remains an extractive (not neural-generative) baseline. A separate [selective QA threshold audit](SELECTIVE_QA.md) compares development-selected gates on 24 new synthetic questions, documenting why the stricter threshold is not adopted. The optional [local HTTP API](QA_API.md) adds versioned JSON endpoints, validation and citation verification; the original retrieval and QA commands remain dependency-free.

## Cross-domain evaluation (2026-12-29)

[Cross-domain report](CROSS_DOMAIN.md): the same four retrieval algorithms and fixed settings were evaluated on a disjoint, fictional library-support fixture with 46 documents and 32 queries, compared with the original 30-document technical glossary. Hybrid RRF increases recall@3 from 0.604 to 0.641 in the new domain, but nDCG paired resampling illustrates uncertainty and BM25 is substantially faster in a local timing run. Both fixtures are synthetic and not independently annotated. See the linked report for precise methods, outcome, limitations, and commands.

## Original development-fixture results (2026-12-28)

Locally executed 2026-12-28 on Python 3.12. All 40 unit tests passed; the notebook generator's consistency check passed, and all eight notebook code cells executed via the repository validator.

| Model | k | MRR | Precision | Recall | Hit rate | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 3 | 0.826 | 0.472 | 0.812 | 0.917 | 0.767 |
| BM25 | 3 | 0.868 | 0.472 | 0.812 | 0.917 | 0.800 |
| Distributional | 3 | 0.826 | 0.458 | 0.799 | 0.917 | 0.779 |
| Hybrid RRF | 3 | 0.861 | 0.486 | 0.861 | 0.958 | 0.823 |
| TF-IDF | 5 | 0.826 | 0.317 | 0.875 | 0.917 | 0.800 |
| BM25 | 5 | 0.868 | 0.317 | 0.875 | 0.917 | 0.832 |
| Distributional | 5 | 0.826 | 0.308 | 0.868 | 0.917 | 0.809 |
| Hybrid RRF | 5 | 0.861 | 0.325 | 0.924 | 0.958 | 0.855 |

Hybrid RRF improves macro recall and nDCG relative to BM25 at both cutoffs, but slightly reduces MRR. The distributional-only model is not an overall improvement. At k=3, hybrid paraphrase recall is 0.833 versus 0.667 for both BM25 and TF-IDF.

### Failure analysis

- **p01 (container portability):** both lexical baselines miss the relevant containers passage at k=3. Distributional retrieves it second; hybrid retrieves it third.
- **p03 (model drift):** all four methods miss the relevant drift passage at k=3 and k=5. The vocabulary mismatch persists.
- **p04 (authentication):** distributional produces no results, whereas BM25 returns the correct passage second; hybrid retains it. Fusion complements rather than replaces lexical matching.

These are descriptive outcomes on the fixed development fixture, not evidence of statistically significant or generalizable improvement. Query labels had already been examined in the previous iteration, so this is explicitly not a held-out test. The distributional model cannot infer unseen vocabulary, and corpus-trained contexts on 30 documents are sparse. Tokenization is simplistic, all indexes reside in memory, and no production latency or memory benchmark was performed.

Next steps: use the cross-domain diagnostic as a baseline; evaluate a free appropriately licensed pretrained embedding model on an independent relevance dataset, and develop grounded answer generation with citations and abstention.
