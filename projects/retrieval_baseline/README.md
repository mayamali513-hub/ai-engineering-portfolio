# Lexical retrieval baseline

Dependency-free TF-IDF and Okapi BM25 implementations for experiments leading toward RAG. Both share the same tokenizer and expose the same `search(query, k)` interface, returning ranked document IDs and scores.

## Run

From the repository root with Python 3.10 or later:

```sh
python projects/retrieval_baseline/retrieval.py
python projects/retrieval_baseline/benchmark.py --k 3
python projects/retrieval_baseline/benchmark.py --k 5
python projects/retrieval_baseline/benchmark.py --k 3 --json
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
```

The original four-document smoke test remains available. The benchmark now uses a separate versioned dataset; the JSON output includes every query, its relevance labels, retrieved document IDs, per-query metrics, and group averages.

## Methods

- **TF-IDF**: log-scaled term frequency, smoothed inverse document frequency, and L2-normalized cosine similarity.
- **BM25**: positive inverse document frequency, term-frequency saturation (k1=1.2), and document-length normalization (b=0.75). An inverted index accumulates scores only for matching documents. Query repetitions are ignored. Parameters are fixed, not tuned on this evaluation fixture.
- Both methods break ties by document ID. They omit zero-score documents. Scores from the two systems are not directly comparable.

## Dataset and evaluation protocol

[synthetic_relevance.json](data/synthetic_relevance.json) contains 30 original, synthetic software-engineering knowledge snippets and 24 manually authored queries, six each in four groups: keyword, multi-evidence, ambiguous, and paraphrase. Development and fixture creation are AI-assisted. No external dataset or personal data is used.

Relevance grade 2 means directly relevant; grade 1 means supportive or partially relevant; unlisted documents have grade 0. Judgments are illustrative, not independently annotated or exhaustive. Models access the same documents, queries, labels, and cutoff. There is no learned parameter fitting or tuning on relevance labels.

Reported values are macro-averages across the 24 queries:

- MRR@k: reciprocal rank of the first relevant result, or zero if missed.
- Precision@k: relevant documents returned divided by k (including unfilled positions).
- Recall@k: relevant documents returned divided by all labeled relevant documents.
- Hit rate@k: fraction of queries with at least one relevant result.
- nDCG@k: graded discounted cumulative gain using (2^grade - 1) gains divided by ideal DCG at k.

## Measured results

Reproduced locally on 2026-12-27 using Python 3.12.16 and the dataset version 1.0. All 28 unit tests passed, including known-formula, ranking, metric, input validation, and reproducibility checks.

| Model | k | MRR | Precision | Recall | Hit rate | nDCG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF | 3 | 0.826 | 0.472 | 0.812 | 0.917 | 0.767 |
| BM25 | 3 | 0.868 | 0.472 | 0.812 | 0.917 | 0.800 |
| TF-IDF | 5 | 0.826 | 0.317 | 0.875 | 0.917 | 0.800 |
| BM25 | 5 | 0.868 | 0.317 | 0.875 | 0.917 | 0.832 |

At k=3, BM25 ranks relevant results slightly earlier on average (MRR 0.868 vs 0.826) and has better graded ordering (nDCG 0.800 vs 0.767). The tested models have identical aggregate recall, precision and hit rate. Both methods miss the container-portability and model-drift paraphrases (p01 and p03) among their top three and top five; common incidental words can dominate content-word mismatch.

The keyword group achieves MRR 1.000 on both, whereas the paraphrase group's MRR is 0.500 for TF-IDF and 0.583 for BM25 at k=3. This is direct motivation for a future semantic/hybrid retrieval comparison, not proof that semantic methods will necessarily perform better.

## Limitations and next experiments

The corpus is small, domain-specific, synthetic and curated by the same development process as the retrievers. These values cannot establish statistical significance or generalization to independently collected queries. The tokenizer has no stemming or stopword handling, the index resides in memory, and no production latency or memory benchmark has been performed. The independent [Kaggle smoke-test notebook](../../kaggle/tf-idf-vs-bm25-retrieval/) uses a smaller separate fixture and has different scores.

Next: evaluate semantic retrieval using a free appropriately licensed embedding model or a clearly labeled local alternative, add hybrid rank fusion, assess performance on a larger independent evaluation set, and report actual latency and resource use with controlled conditions.
