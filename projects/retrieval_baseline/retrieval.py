"""Deterministic TF-IDF retrieval baseline and a small evaluation example."""
from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Iterable


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.casefold())


@dataclass(frozen=True)
class Result:
    doc_id: str
    score: float


class TfidfRetriever:
    def __init__(self, documents: dict[str, str]) -> None:
        if not documents:
            raise ValueError("At least one document is required")
        tokenized = {doc_id: tokenize(text) for doc_id, text in documents.items()}
        df: Counter[str] = Counter()
        for tokens in tokenized.values():
            df.update(set(tokens))
        n = len(documents)
        self.idf = {term: math.log((1 + n) / (1 + count)) + 1
                    for term, count in df.items()}
        self.vectors = {doc_id: self._vector(tokens) for doc_id, tokens in tokenized.items()}

    def _vector(self, tokens: Iterable[str]) -> dict[str, float]:
        weights = {term: (1 + math.log(count)) * self.idf[term]
                   for term, count in Counter(tokens).items() if term in self.idf}
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        return {term: value / norm for term, value in weights.items()} if norm else {}

    def search(self, query: str, k: int = 5) -> list[Result]:
        if k < 1:
            raise ValueError("k must be at least 1")
        q = self._vector(tokenize(query))
        ranked = []
        for doc_id, vector in self.vectors.items():
            score = sum(weight * vector.get(term, 0.0) for term, weight in q.items())
            if score > 0:
                ranked.append(Result(doc_id, min(score, 1.0)))
        return sorted(ranked, key=lambda result: (-result.score, result.doc_id))[:k]


def evaluate(retriever: TfidfRetriever, examples: list[tuple[str, set[str]]],
             k: int = 3) -> dict[str, float]:
    if not examples:
        raise ValueError("At least one evaluation example is required")
    reciprocal_ranks = []
    hits = []
    for query, relevant in examples:
        if not relevant:
            raise ValueError("Provide at least one relevant document ID per query")
        results = retriever.search(query, k)
        rank = next((i for i, result in enumerate(results, 1)
                     if result.doc_id in relevant), None)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        hits.append(float(rank is not None))
    return {"mrr_at_k": sum(reciprocal_ranks) / len(examples),
            "hit_rate_at_k": sum(hits) / len(examples)}


def main() -> None:
    documents = {
        "docker": "Docker containers package applications with their dependencies.",
        "retrieval": "TF-IDF ranks documents using term frequency and inverse document frequency.",
        "testing": "Unit tests verify isolated functions and detect regressions.",
        "database": "SQL indexes speed up database queries and lookups.",
    }
    examples = [
        ("Docker containers", {"docker"}),
        ("inverse document frequency", {"retrieval"}),
        ("verify functions and regressions", {"testing"}),
        ("database indexes", {"database"}),
        ("cloud orchestration", {"docker"}),  # deliberate lexical mismatch
    ]
    retriever = TfidfRetriever(documents)
    print("Synthetic smoke-test results at k=3:")
    for name, value in evaluate(retriever, examples, k=3).items():
        print(f"{name}: {value:.3f}")


if __name__ == "__main__":
    main()
