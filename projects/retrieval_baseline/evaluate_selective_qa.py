"""Development-only evidence-gate selection and separate question-holdout audit."""
import argparse
import json
from pathlib import Path

from evaluate_qa import DEFAULT_CASES, evaluate, load_cases
from grounded_qa import DEFAULT_CORPUS, GroundedAnswerer, build_retriever, load_corpus

HOLDOUT_CASES = Path(__file__).parent / "data" / "library_qa_holdout.json"
THRESHOLDS = tuple(value / 100 for value in range(35, 101, 5))
BASELINE_THRESHOLD = 0.55
MODELS = ("bm25", "hybrid")
# A fixed, illustrative policy: at most 10% of development unanswerables accepted.
# This is a selection constraint, not a deployment safety or generalization claim.
FALSE_ACCEPT_BUDGET = 0.10


def check_disjoint(development: list[dict], holdout: list[dict]) -> None:
    """Reject repeated IDs or casefold/whitespace-normalized question strings."""
    def keys(cases):
        ids = {case["id"] for case in cases}
        questions = {" ".join(case["question"].casefold().split()) for case in cases}
        if len(ids) != len(cases) or len(questions) != len(cases):
            raise ValueError("Duplicate case IDs or questions within a split")
        return ids, questions

    dev_ids, dev_questions = keys(development)
    test_ids, test_questions = keys(holdout)
    if dev_ids & test_ids or dev_questions & test_questions:
        raise ValueError("Development and holdout questions must be disjoint")


def summarize(result: dict, threshold: float) -> dict:
    """Strict evidence misses among accepted queries count as selective errors."""
    accepted = result["accepted"]
    errors = accepted - result["strict_matches"]
    return {
        "threshold": threshold,
        "total": result["total"],
        "answerable": result["answerable"],
        "unanswerable": result["unanswerable"],
        "accepted": accepted,
        "answer_rate": result["answer_rate"],
        "strict_matches": result["strict_matches"],
        "strict_evidence_recall": result["strict_evidence_recall"],
        "unanswerable_false_accepts": result["unanswerable_false_accepts"],
        "unanswerable_false_accept_rate": (
            result["unanswerable_false_accepts"] / result["unanswerable"]
        ),
        "accepted_errors": errors,
        "selective_error_rate": errors / accepted if accepted else None,
    }


def select_threshold(development_curve: list[dict]) -> dict | None:
    """Choose using development outcomes only; never inspect holdout scores.

    Maximize strict matches subject to the false-accept budget, then minimize
    accepted errors, then choose the smallest threshold for deterministic ties.
    If no candidate meets the budget, report infeasibility rather than relax it.
    """
    feasible = [row for row in development_curve
                if row["unanswerable_false_accept_rate"] <= FALSE_ACCEPT_BUDGET]
    if not feasible:
        return None
    return min(feasible, key=lambda row: (
        -row["strict_matches"], row["accepted_errors"], row["threshold"]))


def run_audit(corpus=DEFAULT_CORPUS, development_path=DEFAULT_CASES,
              holdout_path=HOLDOUT_CASES) -> dict:
    documents = load_corpus(corpus)
    development = load_cases(development_path, documents)
    holdout = load_cases(holdout_path, documents)
    check_disjoint(development, holdout)

    # Fit retrieval models to the document text only. Select all cutoffs
    # from the development split before scoring any holdout question.
    models = {}
    retrievers = {name: build_retriever(documents, name) for name in MODELS}

    def scored(name, threshold, cases):
        engine = GroundedAnswerer(documents, retrievers[name], min_coverage=threshold)
        result = evaluate(engine, cases)
        return summarize(result, threshold), result["rows"]

    for name in MODELS:
        curve = [scored(name, threshold, development)[0] for threshold in THRESHOLDS]
        selected = select_threshold(curve)
        models[name] = {"development_curve": curve,
                        "selected_threshold": selected["threshold"] if selected else None}

    # Test only the pre-existing default and the development-selected gate.
    # Do not search the holdout for a better threshold or model.
    for name, result in models.items():
        baseline_summary, baseline_rows = scored(name, BASELINE_THRESHOLD, holdout)
        result["holdout_baseline"] = {"summary": baseline_summary, "rows": baseline_rows}
        selected = result["selected_threshold"]
        if selected is None:
            result["holdout_selected"] = None
        else:
            chosen_summary, chosen_rows = scored(name, selected, holdout)
            result["holdout_selected"] = {"summary": chosen_summary, "rows": chosen_rows}

    return {
        "development_count": len(development),
        "holdout_count": len(holdout),
        "thresholds": THRESHOLDS,
        "baseline_threshold": BASELINE_THRESHOLD,
        "development_false_accept_budget": FALSE_ACCEPT_BUDGET,
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include full curve and holdout rows")
    args = parser.parse_args()
    report = run_audit()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    print(f"Development: {report['development_count']} cases; "
          f"holdout: {report['holdout_count']} cases; "
          f"unanswerable false-accept budget: {FALSE_ACCEPT_BUDGET:.0%}")
    for name, result in report["models"].items():
        print(f"\n{name}: selected threshold = {result['selected_threshold']}")
        for row in result["development_curve"]:
            risk = row["selective_error_rate"]
            risk_text = f"{risk:.3f}" if risk is not None else "undefined"
            print(f"  dev {row['threshold']:.2f} strict={row['strict_matches']}/{row['answerable']} "
                  f"false_accept={row['unanswerable_false_accepts']}/{row['unanswerable']} "
                  f"answered={row['accepted']}/{row['total']} "
                  f"risk={risk_text}")
        for label in ("holdout_baseline", "holdout_selected"):
            item = result[label]
            if item is None:
                print(f"  {label}: no feasible development threshold")
                continue
            row = item["summary"]
            risk = row["selective_error_rate"]
            risk_text = f"{risk:.3f}" if risk is not None else "undefined"
            print(f"  {label} {row['threshold']:.2f}: "
                  f"strict={row['strict_matches']}/{row['answerable']} "
                  f"false_accept={row['unanswerable_false_accepts']}/{row['unanswerable']} "
                  f"answered={row['accepted']}/{row['total']} risk={risk_text}")


if __name__ == "__main__":
    main()
