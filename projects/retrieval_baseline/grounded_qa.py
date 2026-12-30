"""Local evidence-grounded extractive QA; no LLM or external service."""
from dataclasses import asdict, dataclass
import argparse
import json
import math
from pathlib import Path
import re
from typing import Protocol

from bm25 import BM25Retriever
from hybrid import HybridRetriever
from retrieval import Result, tokenize
from semantic import DistributionalRetriever, STOPWORDS

DEFAULT_CORPUS = Path(__file__).parent / "data" / "library_support_relevance.json"
QUESTION_FILLERS = STOPWORDS | frozenset(
    "please tell explain should shall need want know help".split()
)
# Preserve negation tokens. Overlap is still not an entailment check.
QUESTION_FILLERS = QUESTION_FILLERS - {"not", "no", "never"}


class Searcher(Protocol):
    def search(self, query: str, k: int = 5) -> list[Result]: ...


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Answer:
    status: str
    coverage: float
    reason: str
    evidence: tuple[Evidence, ...]


def terms(text: str) -> set[str]:
    return set(tokenize(text)) - QUESTION_FILLERS


def sentence_spans(doc_id: str, text: str) -> list[Evidence]:
    """Return exact character spans; end offsets are exclusive."""
    boundaries = [m.end() for m in re.finditer(r"[.!?]+(?=\s|$)|\n+", text)]
    if not boundaries or boundaries[-1] != len(text):
        boundaries.append(len(text))
    spans = []
    start = 0
    for end in boundaries:
        segment = text[start:end]
        left = start + len(segment) - len(segment.lstrip())
        right = start + len(segment.rstrip())
        if left < right:
            spans.append(Evidence(doc_id, left, right, text[left:right]))
        start = end
    return spans


def valid_evidence(documents: dict[str, str], item: Evidence) -> bool:
    source = documents.get(item.doc_id)
    return (source is not None and type(item.start) is int and type(item.end) is int
            and 0 <= item.start < item.end <= len(source)
            and source[item.start:item.end] == item.text)


def build_retriever(documents: dict[str, str], model: str) -> Searcher:
    bm25 = BM25Retriever(documents)
    if model == "bm25":
        return bm25
    if model == "hybrid":
        return HybridRetriever([bm25, DistributionalRetriever(documents)])
    raise ValueError("Unknown retrieval model")


class GroundedAnswerer:
    """Retrieve, select verbatim evidence, and abstain under a coverage gate.

    The gate is a heuristic, not a probability or a semantic correctness check.
    It penalizes out-of-vocabulary query terms and never invents answer text.
    """

    def __init__(self, documents: dict[str, str], retriever: Searcher,
                 top_k: int = 5, max_passages: int = 2,
                 min_coverage: float = 0.55) -> None:
        if not documents or not all(isinstance(key, str) and key and
                                    isinstance(text, str) for key, text in documents.items()):
            raise ValueError("Expected a nonempty document mapping")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if type(max_passages) is not int or max_passages < 1:
            raise ValueError("max_passages must be a positive integer")
        if not math.isfinite(min_coverage) or not 0 < min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1]")
        self.documents = dict(documents)
        self.retriever = retriever
        self.top_k = top_k
        self.max_passages = max_passages
        self.min_coverage = min_coverage
        n = len(documents)
        df: dict[str, int] = {}
        for text in documents.values():
            for term in terms(text):
                df[term] = df.get(term, 0) + 1
        self.idf = {term: math.log((n + 1) / (count + 1)) + 1
                    for term, count in df.items()}
        self.unknown_idf = math.log(n + 1) + 1
        self.spans = {doc_id: sentence_spans(doc_id, text)
                      for doc_id, text in documents.items()}

    def answer(self, question: str) -> Answer:
        if not isinstance(question, str):
            raise ValueError("question must be a string")
        q = terms(question)
        if len(q) < 2:
            return Answer("insufficient_evidence", 0.0, "too_few_query_terms", ())

        weights = {term: self.idf.get(term, self.unknown_idf) for term in q}

        def total(keys: set[str]) -> float:
            return math.fsum(weights[key] for key in sorted(keys))

        denominator = total(q)
        candidates = []
        seen = set()
        for rank, result in enumerate(self.retriever.search(question, self.top_k)[:self.top_k], 1):
            if result.doc_id not in self.documents:
                raise ValueError("Retriever returned an unknown document ID")
            if result.doc_id in seen:
                raise ValueError("Retriever returned duplicate document IDs")
            if not math.isfinite(result.score) or result.score <= 0:
                raise ValueError("Retriever returned an invalid score")
            seen.add(result.doc_id)
            for span in self.spans[result.doc_id]:
                overlap = q & terms(span.text)
                if len(overlap) >= 2:
                    candidates.append((rank, span, overlap))

        selected = []
        covered: set[str] = set()
        for _ in range(self.max_passages):
            ranked = sorted(candidates, key=lambda row: (
                -total(row[2] - covered), -total(row[2]), row[0],
                row[1].doc_id, row[1].start))
            if not ranked or not (ranked[0][2] - covered):
                break
            rank, span, overlap = ranked[0]
            selected.append(span)
            covered.update(overlap)
            candidates.remove((rank, span, overlap))
            if len(covered) == len(q):
                break

        coverage = min(1.0, total(covered) / denominator)
        if not selected or coverage < self.min_coverage:
            return Answer("insufficient_evidence", coverage, "coverage_below_threshold", ())
        if not all(valid_evidence(self.documents, span) for span in selected):
            raise ValueError("Evidence integrity check failed")
        return Answer("evidence_found", coverage, "coverage_gate_passed", tuple(selected))


def render(answer: Answer) -> str:
    """No synthetic factual prose: show exact source excerpts, or abstain."""
    if answer.status == "insufficient_evidence":
        return "Insufficient supporting evidence in the indexed corpus."
    lines = ["Relevant source excerpts (verify they address your question):"]
    for span in answer.evidence:
        lines.append(f"- {span.text} [{span.doc_id}:{span.start}-{span.end}]")
    return "\n".join(lines)


def load_corpus(path: Path = DEFAULT_CORPUS) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))["documents"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--data", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--model", choices=("bm25", "hybrid"), default="hybrid")
    parser.add_argument("--min-coverage", type=float, default=0.55)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    documents = load_corpus(args.data)
    model = GroundedAnswerer(documents, build_retriever(documents, args.model),
                            min_coverage=args.min_coverage)
    result = model.answer(args.question)
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False) if args.json
          else render(result))


if __name__ == "__main__":
    main()
