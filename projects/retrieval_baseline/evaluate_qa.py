"""Reproducible extractive-QA evidence and abstention diagnostic."""
import argparse
import json
from pathlib import Path

from grounded_qa import (DEFAULT_CORPUS, Answer, GroundedAnswerer,
                         build_retriever, load_corpus, valid_evidence)

DEFAULT_CASES = Path(__file__).parent / "data" / "library_qa_cases.json"


def load_cases(path: Path, documents: dict[str, str]) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = raw["cases"]
    if not cases:
        raise ValueError("Expected evaluation cases")
    seen = set()
    for case in cases:
        if not isinstance(case["id"], str) or not case["id"] or case["id"] in seen:
            raise ValueError("Case IDs must be unique nonempty strings")
        seen.add(case["id"])
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError("Expected a question")
        requirements = case["required_evidence"]
        if type(case["answerable"]) is not bool or case["answerable"] != bool(requirements):
            raise ValueError("Answerable cases must have expected evidence")
        for item in requirements:
            if (item["doc_id"] not in documents or not item["contains"]
                    or item["contains"] not in documents[item["doc_id"]]):
                raise ValueError(f"Invalid expected source span for {case['id']}")
    return cases


def matches_requirements(answer: Answer, required: list[dict]) -> bool:
    return bool(required) and all(
        any(item.doc_id == expected["doc_id"] and expected["contains"] in item.text
            for item in answer.evidence)
        for expected in required)


def evaluate(model: GroundedAnswerer, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        answer = model.answer(case["question"])
        evidence_valid = all(valid_evidence(model.documents, item) for item in answer.evidence)
        if not evidence_valid:
            raise ValueError("Invalid returned citation")
        accepted = answer.status == "evidence_found"
        strict_match = accepted and matches_requirements(answer, case["required_evidence"])
        rows.append({"id": case["id"], "question": case["question"],
                     "answerable": case["answerable"], "accepted": accepted,
                     "coverage": answer.coverage, "reason": answer.reason,
                     "strict_evidence_match": strict_match,
                     "citations": [{"doc_id": item.doc_id, "start": item.start,
                                    "end": item.end, "text": item.text}
                                   for item in answer.evidence]})
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    if not answerable or not unanswerable:
        raise ValueError("Evaluation requires both answerable and unanswerable cases")
    accepted = sum(row["accepted"] for row in rows)
    strict = sum(row["strict_evidence_match"] for row in answerable)
    false_accepts = sum(row["accepted"] for row in unanswerable)
    return {
        "total": len(rows), "answerable": len(answerable), "unanswerable": len(unanswerable),
        "accepted": accepted, "answer_rate": accepted / len(rows),
        "strict_matches": strict, "strict_evidence_recall": strict / len(answerable),
        "unanswerable_false_accepts": false_accepts,
        "unanswerable_abstention_rate": 1 - false_accepts / len(unanswerable),
        "valid_citations": sum(len(row["citations"]) for row in rows),
        "rows": rows,
    }


def run_evaluation(corpus: Path = DEFAULT_CORPUS, cases_path: Path = DEFAULT_CASES,
                   min_coverage: float = 0.55) -> dict:
    documents = load_corpus(corpus)
    cases = load_cases(cases_path, documents)
    return {"min_coverage": min_coverage, "top_k": 5, "max_passages": 2,
            "models": {name: evaluate(
                GroundedAnswerer(documents, build_retriever(documents, name),
                                 min_coverage=min_coverage), cases)
                       for name in ("bm25", "hybrid")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--min-coverage", type=float, default=0.55)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_evaluation(args.corpus, args.cases, args.min_coverage)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    print(f"Evidence coverage threshold: {report['min_coverage']}")
    for name, result in report["models"].items():
        print(f"{name}: strict evidence {result['strict_matches']}/{result['answerable']}, "
              f"unanswerable abstention {result['unanswerable'] - result['unanswerable_false_accepts']}"
              f"/{result['unanswerable']}, accepted {result['accepted']}/{result['total']}, "
              f"valid citation spans {result['valid_citations']}")
        print("  False accept IDs:", ", ".join(row["id"] for row in result["rows"]
              if not row["answerable"] and row["accepted"]) or "none")
        print("  Answerable without full expected evidence:", ", ".join(
            row["id"] for row in result["rows"] if row["answerable"] and
            not row["strict_evidence_match"]))


if __name__ == "__main__":
    main()
