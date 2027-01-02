"""Generate a self-contained Kaggle notebook from the tested retrieval source."""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects" / "retrieval_baseline"
TARGET = ROOT / "kaggle" / "tf-idf-vs-bm25-retrieval" / "tf-idf-vs-bm25-retrieval.ipynb"


def definitions(filename, names):
    """Copy named top-level definitions, including decorators, without local imports."""
    source = (PROJECT / filename).read_text(encoding="utf-8")
    lines = source.splitlines()
    nodes = ast.parse(source).body
    output = []
    for name in names:
        node = next((n for n in nodes if getattr(n, "name", None) == name or
                     (isinstance(n, ast.Assign) and any(
                         isinstance(t, ast.Name) and t.id == name for t in n.targets
                     ))), None)
        if node is None:
            raise ValueError(f"{name} not found in {filename}")
        begin = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        output.append("\n".join(lines[begin - 1:node.end_lineno]))
    return "\n\n\n".join(output)


def notebook():
    cells = []

    def markdown(content):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": content.strip().splitlines(keepends=True)})

    def code(content):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": content.strip().splitlines(keepends=True)})

    markdown("""# TF-IDF vs BM25 retrieval — distributional and hybrid extension

**Question:** Can a corpus-trained distributional baseline and reciprocal rank fusion
improve paraphrase retrieval without neural models or paid services?

This revision uses the repository's tested implementation and versioned synthetic
fixtures (76 documents, 56 graded queries across two synthetic domains). It is generated using
`scripts/build_retrieval_notebook.py` and is independently runnable on CPU,
without network access or external packages. Development and labels are AI-assisted.
The fixtures are authored for illustration; neither is an independently annotated production benchmark.

Source: https://github.com/mayamali513-hub/ai-engineering-portfolio""")
    code("""from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Iterable, Protocol
import json
import math
import random
import re""")
    markdown("""## Data and evaluation protocol

Documents are original synthetic software-engineering snippets. The 24 manually
authored queries are divided equally into keyword, multi-evidence, ambiguous and
paraphrase groups. Grade 2 is directly relevant; grade 1 is supportive; unlisted
documents are treated as grade 0. Fit the models only on the document text.
Do not use the relevance labels to fit parameters. All four methods are evaluated
on the same corpus and queries.""")
    data = json.loads((PROJECT / "data" / "synthetic_relevance.json").read_text(encoding="utf-8"))
    encoded_lines = json.dumps(data, ensure_ascii=False, indent=2).splitlines(keepends=True)
    code("fixture = json.loads(\n" + "\n".join("    " + repr(line) for line in encoded_lines) +
         "\n)\ndocuments = fixture['documents']\nprint(f'{len(documents)} documents, {len(fixture[\"queries\"])} labeled queries')")
    markdown("""## Lexical baselines

TF-IDF uses cosine similarity. BM25 adds term-frequency saturation and
document-length normalization. These are the actual project definitions.""")
    code(definitions("retrieval.py", ["tokenize", "Result", "TfidfRetriever"]) +
         "\n\n\n" + definitions("bm25.py", ["BM25Retriever"]))
    markdown("""## Distributional context vectors

A fixed four-word context window produces co-occurrences from the indexed text.
Positive pointwise mutual information (PPMI) retains context associations stronger
than expected by chance. IDF-weighted pooled word vectors are normalized and
compared by cosine similarity. Out-of-vocabulary words are ignored. This is a
transparent statistical proxy for semantics, not a pretrained language model.""")
    code(definitions("semantic.py", ["STOPWORDS", "content_tokens", "normalize",
                                     "cosine", "DistributionalRetriever"]))
    markdown("""## Hybrid reciprocal rank fusion

Combine BM25 and distributional candidate ranks (depth 10) using
`1 / (60 + rank)` per component. This avoids normalizing incompatible score scales.
The parameters are fixed rather than optimized on the query labels.""")
    code(definitions("hybrid.py", ["Searcher", "HybridRetriever"]))
    markdown("""## Reproducible comparison

MRR measures the first relevant result's reciprocal rank. Precision divides
relevant returns by k; recall divides by the count of labeled relevant documents.
Hit rate measures whether at least one relevant document is returned. nDCG uses
graded relevance to reward better rankings.""")
    code(definitions("benchmark.py", ["Retriever", "Query", "ranking_metrics", "aggregate",
                                      "evaluate_retriever", "build_models", "print_report"]))
    code("""queries = [Query(row["id"], row["group"], row["query"], row["relevance"])
           for row in fixture["queries"]]
assert all(q.relevance.keys() <= documents.keys() for q in queries)
models = build_models(documents)
for model in models.values():
    assert model.search("") == []
    assert len(model.search("retrieval", 3)) <= 3

for k in (3, 5):
    report = {"documents": len(documents), "queries": len(queries), "k": k,
              "models": {name: evaluate_retriever(model, queries, k)
                         for name, model in models.items()}}
    print_report(report)
    assert all(0 <= score <= 1 for result in report["models"].values()
               for score in result["overall"].values())
    print()""")
    markdown("""## Error analysis

Inspect the container-portability, model-drift and authentication paraphrases.
Do not assume hybrid retrieval automatically improves every query.""")
    code("""for query in queries:
    if query.id in ("p01", "p03", "p04"):
        print(query.id, query.text, "| relevant:", query.relevance)
        for name, model in models.items():
            print(" ", name, [result.doc_id for result in model.search(query.text, 3)])""")
    markdown("""## Cross-domain generalization diagnostic

The second fixture contains 46 original fictional university-library support
documents and 32 graded queries. It is disjoint from the technical glossary;
all retrieval settings were fixed before creating it. Each model is fitted anew
on that domain's unlabelled documents. This checks transfer of the algorithm
settings, not transfer of learned word vectors. The fixtures are AI-assisted and
not independently annotated, so numerical results are descriptive.""")
    transfer_data = json.loads((PROJECT / "data" / "library_support_relevance.json").read_text(encoding="utf-8"))
    transfer_lines = json.dumps(transfer_data, ensure_ascii=False, indent=2).splitlines(keepends=True)
    code("transfer_fixture = json.loads(\n" +
         "\n".join("    " + repr(line) for line in transfer_lines) + "\n)")
    code(definitions("cross_domain.py", ["METRICS", "percentile", "paired_comparison",
                                         "print_comparison"]))
    markdown("""### Paired resampling

For each query, subtract BM25 from hybrid performance, then resample these paired
differences 2,000 times (seed 29). The percentile interval illustrates sensitivity
to the sampled queries. It does not prove statistical significance on a population
of real users; the labels and corpus are synthetic and not independently sampled.""")
    code("""cross_report = {"k": 3, "bootstrap_samples": 2000, "seed": 29, "domains": {}}
for domain, data in (("technical_glossary", fixture), ("library_support", transfer_fixture)):
    domain_docs = data["documents"]
    domain_queries = [Query(row["id"], row["group"], row["query"], row["relevance"])
                      for row in data["queries"]]
    assert all(q.relevance.keys() <= domain_docs.keys() for q in domain_queries)
    domain_models = build_models(domain_docs)
    result = {"documents": len(domain_docs), "queries": len(domain_queries), "k": 3,
              "models": {name: evaluate_retriever(model, domain_queries, 3)
                         for name, model in domain_models.items()}}
    baseline = result["models"]["BM25"]["queries"]
    candidate = result["models"]["Hybrid RRF"]["queries"]
    cross_report["domains"][domain] = {"benchmark": result,
        "hybrid_minus_bm25": {metric: paired_comparison(baseline, candidate, metric)
                              for metric in METRICS}}
print_comparison(cross_report)""")
    markdown("""## Limitations and next experiments

Both corpora are synthetic, small, and manually labeled. The library corpus is
a disjoint diagnostic dataset authored after model parameters were fixed, not
an independently annotated test set. Neither the paired intervals nor the
absolute scores establish generalization to real users. The distributional
model has no external knowledge and cannot encode unseen vocabulary. This
notebook measures ranking quality, not production latency or cost.

Next: evaluate appropriately licensed pretrained embeddings on an independent
relevance dataset and build a grounded answer service with citations.""")
    return {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if notebook is stale")
    args = parser.parse_args()
    content = json.dumps(notebook(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if TARGET.read_text(encoding="utf-8") != content:
            raise SystemExit("Notebook is stale. Regenerate it using this script.")
        print("Notebook is in sync with tested source and dataset.")
    else:
        TARGET.write_text(content, encoding="utf-8")
        print(f"Generated {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
