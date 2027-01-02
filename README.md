# AI Engineering Portfolio

An evolving collection of applied AI, machine learning, and software engineering projects. Each project prioritizes reproducible results, readable code, automated tests, and documented limitations.

Development is AI-assisted. Proposed changes are reviewed before merging; metrics reflect actual experiments rather than claims about production performance.

## Projects

| Project | Focus | Status |
| --- | --- | --- |
| [Retrieval baseline](projects/retrieval_baseline/) | TF-IDF, BM25, corpus-trained context search, reciprocal rank fusion | Benchmarked across two synthetic domains |
| [Grounded extractive QA](projects/retrieval_baseline/GROUNDED_QA.md) | Retrieval, source citations, [selective QA audit](projects/retrieval_baseline/SELECTIVE_QA.md), [HTTP API](projects/retrieval_baseline/QA_API.md) | Validated local HTTP API |

## Engineering workflow

- Use public, synthetic, or appropriately licensed data; never include credentials.
- Document hypotheses, baselines, experimental results, and failure cases.
- Test proposed code before publishing and use pull requests for review.
- Prefer meaningful improvements over contribution counts.

## Roadmap

1. Establish TF-IDF and BM25 baselines with a labeled synthetic benchmark and comparative metrics (implemented).
2. Compare lexical, corpus-trained distributional, and hybrid retrieval across two disjoint synthetic domains, with paired resampling and local latency diagnostics (implemented). Next: evaluate a licensed pretrained embedding model on an independent corpus.
3. Build a local grounded, extractive question-answering prototype with source citations and abstention (implemented). A validated local HTTP API with citation lookups, bounded POST bodies and fixed validation errors is implemented. A question-holdout audit found that a stricter gate does not reliably generalize. Next: improve evidence selection and deployment readiness; neural generation is not yet implemented.
4. Explore computer vision and applied ML projects with reproducible evaluation.
5. Package mature projects as APIs or deployable applications.

See [LICENSE](LICENSE) for licensing.
