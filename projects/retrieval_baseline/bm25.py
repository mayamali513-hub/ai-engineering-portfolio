"""Okapi BM25 retrieval using an in-memory inverted index."""
from collections import Counter, defaultdict
import math

from retrieval import Result, tokenize


class BM25Retriever:
    """Rank matching documents using positive Robertson-Sparck Jones IDF.

    Query term repetitions are intentionally ignored; scores are unbounded
    relevance signals, not probabilities. Empty documents never match.
    """

    def __init__(self, documents: dict[str, str], k1: float = 1.2,
                 b: float = 0.75) -> None:
        if not documents:
            raise ValueError("At least one document is required")
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between zero and one")
        self.k1 = k1
        self.b = b
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        for doc_id, text in documents.items():
            counts = Counter(tokenize(text))
            self.lengths[doc_id] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][doc_id] = count

        n = len(documents)
        self.avgdl = sum(self.lengths.values()) / n or 1.0
        self.idf = {
            term: math.log1p((n - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self.postings.items()
        }

    def search(self, query: str, k: int = 5) -> list[Result]:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")

        scores: dict[str, float] = defaultdict(float)
        # Sorting unique terms makes floating-point accumulation deterministic.
        for term in sorted(set(tokenize(query))):
            for doc_id, tf in self.postings.get(term, {}).items():
                length_factor = self.k1 * (
                    1 - self.b + self.b * self.lengths[doc_id] / self.avgdl
                )
                scores[doc_id] += (
                    self.idf[term] * tf * (self.k1 + 1) / (tf + length_factor)
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [Result(doc_id, score) for doc_id, score in ranked[:k]]
