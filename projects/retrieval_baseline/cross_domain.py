"""Evaluate fixed retrieval models on two disjoint synthetic domains."""
import argparse
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter_ns

from benchmark import DEFAULT_DATA, build_models, load_dataset, run_benchmark

TRANSFER_DATA = Path(__file__).parent / "data" / "library_support_relevance.json"
METRICS = ("mrr", "recall", "ndcg", "hit_rate")


def percentile(sorted_values: list[float], proportion: float) -> float:
    """Linear interpolation; input must be sorted and non-empty."""
    if not sorted_values or not 0 <= proportion <= 1:
        raise ValueError("Expected values and a percentile in [0, 1]")
    position = (len(sorted_values) - 1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def paired_comparison(baseline: list[dict], candidate: list[dict],
                      metric: str, samples: int = 2000,
                      seed: int = 29) -> dict:
    """Query-paired bootstrap of candidate-minus-baseline mean metric."""
    if metric not in METRICS:
        raise ValueError("Unsupported comparison metric")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")

    def index(rows):
        indexed = {row["id"]: row for row in rows}
        if not indexed or len(indexed) != len(rows):
            raise ValueError("Expected nonempty unique query IDs")
        return indexed

    left, right = index(baseline), index(candidate)
    if left.keys() != right.keys():
        raise ValueError("Both models must evaluate the same query IDs")
    deltas = []
    for qid in sorted(left):
        old, new = left[qid], right[qid]
        if any(old[key] != new[key] for key in ("query", "group", "relevance")):
            raise ValueError(f"Mismatched query or judgments: {qid}")
        a, b = old["metrics"][metric], new["metrics"][metric]
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (a, b)):
            raise ValueError("Metrics must be finite values in [0, 1]")
        deltas.append(b - a)

    rng = random.Random(seed)
    n = len(deltas)
    distribution = sorted(mean(deltas[rng.randrange(n)] for _ in range(n))
                          for _ in range(samples))
    EPSILON = 1e-12
    wins = sum(delta > EPSILON for delta in deltas)
    losses = sum(delta < -EPSILON for delta in deltas)
    return {
        "queries": n,
        "mean_delta": mean(deltas),
        "bootstrap_95_interval": [percentile(distribution, 0.025),
                                  percentile(distribution, 0.975)],
        "candidate_wins": wins,
        "ties": n - wins - losses,
        "candidate_losses": losses,
    }


def compare_domains(k: int = 3, samples: int = 2000, seed: int = 29) -> dict:
    report = {"k": k, "bootstrap_samples": samples, "seed": seed, "domains": {}}
    for name, path in (("technical_glossary", DEFAULT_DATA),
                       ("library_support", TRANSFER_DATA)):
        result = run_benchmark(path, k)
        baseline = result["models"]["BM25"]["queries"]
        candidate = result["models"]["Hybrid RRF"]["queries"]
        report["domains"][name] = {
            "benchmark": result,
            "hybrid_minus_bm25": {
                metric: paired_comparison(baseline, candidate, metric, samples, seed)
                for metric in METRICS
            }
        }
    return report


def measure_latency(path: Path, k: int, repeats: int = 5) -> dict:
    """Warm each model; time search calls only, not index construction."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    documents, queries = load_dataset(path)
    models = build_models(documents)
    result = {}
    for name, model in models.items():
        for q in queries:
            model.search(q.text, k)
        durations = []
        for _ in range(repeats):
            for q in queries:
                start = perf_counter_ns()
                model.search(q.text, k)
                durations.append((perf_counter_ns() - start) / 1_000_000)
        durations.sort()
        result[name] = {
            "searches": len(durations),
            "p50_ms": percentile(durations, 0.5),
            "p95_ms": percentile(durations, 0.95),
        }
    return result


def print_comparison(report: dict) -> None:
    for name, domain in report["domains"].items():
        benchmark = domain["benchmark"]
        print(f"\n{name}: {benchmark['documents']} documents, {benchmark['queries']} queries")
        for model, result in benchmark["models"].items():
            s = result["overall"]
            print(f"{model:<16} MRR={s['mrr']:.3f} R={s['recall']:.3f} "
                  f"nDCG={s['ndcg']:.3f} hit={s['hit_rate']:.3f}")
        print("Hybrid minus BM25 (paired query resampling, descriptive only):")
        for metric, row in domain["hybrid_minus_bm25"].items():
            low, high = row["bootstrap_95_interval"]
            print(f"{metric:<8} delta={row['mean_delta']:+.3f} "
                  f"interval=[{low:+.3f}, {high:+.3f}] "
                  f"W/T/L={row['candidate_wins']}/{row['ties']}/{row['candidate_losses']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--timing", action="store_true",
                        help="Also measure warm search latency (not deterministic)")
    args = parser.parse_args()
    if args.k < 1 or args.samples < 1:
        parser.error("k and samples must be positive")
    report = compare_domains(args.k, args.samples, args.seed)
    if args.timing:
        report["timing"] = {
            "technical_glossary": measure_latency(DEFAULT_DATA, args.k),
            "library_support": measure_latency(TRANSFER_DATA, args.k),
        }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_comparison(report)
        for domain, timings in report.get("timing", {}).items():
            print(f"\n{domain} warm search latency:")
            for model, row in timings.items():
                print(f"{model:<16} n={row['searches']} "
                      f"p50={row['p50_ms']:.3f} ms p95={row['p95_ms']:.3f} ms")


if __name__ == "__main__":
    main()
