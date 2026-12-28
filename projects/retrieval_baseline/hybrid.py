"""Score-independent hybrid search using reciprocal rank fusion."""
from collections import defaultdict
from typing import Protocol

from retrieval import Result


class Searcher(Protocol):
    def search(self, query: str, k: int = 5) -> list[Result]: ...


class HybridRetriever:
    """Fuse candidate rankings with equal weight; raw scores are never mixed."""

    def __init__(self, retrievers: list[Searcher], candidate_depth: int = 10,
                 rank_constant: int = 60) -> None:
        if not retrievers:
            raise ValueError("At least one retriever is required")
        if type(candidate_depth) is not int or candidate_depth < 1:
            raise ValueError("candidate_depth must be a positive integer")
        if type(rank_constant) is not int or rank_constant < 1:
            raise ValueError("rank_constant must be a positive integer")
        self.retrievers = tuple(retrievers)
        self.candidate_depth = candidate_depth
        self.rank_constant = rank_constant

    def search(self, query: str, k: int = 5) -> list[Result]:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        depth = max(k, self.candidate_depth)
        scores: dict[str, float] = defaultdict(float)
        for retriever in self.retrievers:
            seen = set()
            for rank, result in enumerate(retriever.search(query, depth), 1):
                if result.doc_id in seen:
                    raise ValueError("A component returned duplicate document IDs")
                seen.add(result.doc_id)
                scores[result.doc_id] += 1 / (self.rank_constant + rank)
        ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [Result(doc_id, score) for doc_id, score in ordered[:k]]
