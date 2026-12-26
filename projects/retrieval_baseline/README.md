# Retrieval baseline

A dependency-free lexical search baseline for later RAG experiments. It ranks a small corpus using TF-IDF weighted cosine similarity and provides a simple relevance evaluation.

## Run

From the repository root with Python 3.10 or later:

```sh
python projects/retrieval_baseline/retrieval.py
python -m unittest discover -s projects/retrieval_baseline -p 'test_*.py' -v
```

The example corpus and queries are synthetic, intentionally tiny, and embedded in the script. The demo reports mean reciprocal rank (MRR) and hit rate at k against explicitly labeled relevant document IDs. Its scores are a smoke test, not evidence of generalization.

## How it works

Document frequencies determine smoothed inverse document frequency. Term counts are log-scaled and weighted before cosine normalization. Query terms outside the fitted vocabulary are ignored. Documents with zero similarity are not returned. Ranking ties are resolved by document ID, making repeated runs deterministic.

## Next experiments

- Evaluate a larger, appropriately licensed, held-out corpus.
- Compare BM25 and semantic embeddings against this baseline.
- Measure latency and recall while auditing lexical mismatch and ambiguous queries.
- Add a retrieval API and later a grounded answer generator.

Limitations: lexical matching cannot infer paraphrases reliably, the tokenizer is simplistic, and the in-memory implementation is not intended for large-scale indexing.
