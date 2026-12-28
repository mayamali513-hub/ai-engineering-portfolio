"""Reproducible graded-relevance benchmark for lexical and distributional retrieval."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean
from typing import Protocol

from bm25 import BM25Retriever
from semantic import DistributionalRetriever
from hybrid import HybridRetriever
from retrieval import Result, TfidfRetriever

DEFAULT_DATA = Path(__file__).parent / "data" / "synthetic_relevance.json"


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Result]: ...


@dataclass(frozen=True)
class Query:
    id: str
    group: str
    text: str
    relevance: dict[str, int]


def load_dataset(path: Path = DEFAULT_DATA) -> tuple[dict[str, str], list[Query]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    documents = raw["documents"]
    if not isinstance(documents, dict) or not documents or not all(
        isinstance(key, str) and key and isinstance(value, str)
        for key, value in documents.items()
    ):
        raise ValueError("Expected a non-empty mapping of document IDs to text")
    queries = []
    seen = set()
    for row in raw["queries"]:
        qid, group, text = row["id"], row["group"], row["query"]
        relevance = row["relevance"]
        if not all(isinstance(value, str) and value.strip()
                   for value in (qid, group, text)) or qid in seen:
            raise ValueError("Queries need unique IDs, groups and non-empty text")
        if not relevance or any(
            key not in documents or type(grade) is not int or grade not in (1, 2)
            for key, grade in relevance.items()
        ):
            raise ValueError(f"Invalid relevance judgments for {qid}")
        seen.add(qid)
        queries.append(Query(qid, group, text, relevance))
    if not queries:
        raise ValueError("At least one query is required")
    return documents, queries


def ranking_metrics(ranked: list[str], relevant: dict[str, int],
                    k: int) -> dict[str, float]:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not relevant or any(type(grade) is not int or grade not in (1, 2)
                           for grade in relevant.values()):
        raise ValueError("Positive graded relevance labels required")
    ranked = ranked[:k]
    if len(ranked) != len(set(ranked)):
        raise ValueError("Rankings must not contain duplicate document IDs")
    hits = [i for i, doc_id in enumerate(ranked, 1) if doc_id in relevant]

    def dcg(grades: list[int]) -> float:
        return sum((2 ** grade - 1) / math.log2(i + 1)
                   for i, grade in enumerate(grades, 1))

    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    actual = dcg([relevant.get(doc_id, 0) for doc_id in ranked])
    return {
        "mrr": 1 / hits[0] if hits else 0.0,
        "precision": len(hits) / k,
        "recall": len(hits) / len(relevant),
        "hit_rate": float(bool(hits)),
        "ndcg": actual / ideal,
    }


def aggregate(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot aggregate an empty set of queries")
    return {metric: mean(row["metrics"][metric] for row in rows)
            for metric in ("mrr", "precision", "recall", "hit_rate", "ndcg")}


def evaluate_retriever(model: Retriever, queries: list[Query],
                       k: int) -> dict:
    rows = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for query in queries:
        retrieved = [result.doc_id for result in model.search(query.text, k)]
        row = {
            "id": query.id,
            "group": query.group,
            "query": query.text,
            "relevance": query.relevance,
            "retrieved": retrieved,
            "metrics": ranking_metrics(retrieved, query.relevance, k),
        }
        rows.append(row)
        groups[query.group].append(row)
    return {
        "overall": aggregate(rows),
        "groups": {name: {"queries": len(group), **aggregate(group)}
                   for name, group in sorted(groups.items())},
        "queries": rows,
    }


def build_models(documents: dict[str, str]) -> dict[str, Retriever]:
    bm25 = BM25Retriever(documents)
    distributional = DistributionalRetriever(documents)
    return {
        "TF-IDF": TfidfRetriever(documents),
        "BM25": bm25,
        "Distributional": distributional,
        "Hybrid RRF": HybridRetriever([bm25, distributional]),
    }


def run_benchmark(path: Path = DEFAULT_DATA, k: int = 3) -> dict:
    documents, queries = load_dataset(path)
    models = build_models(documents)
    return {
        "documents": len(documents),
        "queries": len(queries),
        "k": k,
        "models": {name: evaluate_retriever(model, queries, k)
                   for name, model in models.items()},
    }


def print_report(report: dict) -> None:
    k = report["k"]
    print(f"{report['documents']} documents | {report['queries']} queries | k={k}")
    print(f"{'Model/group':<34} {'MRR':>7} {'P':>7} {'R':>7} {'Hit':>7} {'nDCG':>7}")
    for name, results in report["models"].items():
        for group, metrics in [("overall", results["overall"]),
                               *results["groups"].items()]:
            label = f"{name}/{group}"
            print(f"{label:<34}" + "".join(
                f"{metrics[metric]:7.3f}"
                for metric in ("mrr", "precision", "recall", "hit_rate", "ndcg")
            ))
    print("\nQueries with no relevant result:")
    for name, results in report["models"].items():
        missed = [row["id"] for row in results["queries"]
                  if not row["metrics"]["hit_rate"]]
        print(f"{name}: {', '.join(missed) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="Emit query-level JSON")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    report = run_benchmark(args.data, args.k)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_report(report)


if __name__ == "__main__":
    main()
