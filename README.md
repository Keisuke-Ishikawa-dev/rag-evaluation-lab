# RAG Evaluation Lab

Offline, reproducible evaluation of RAG retrieval configurations. The project compares chunking strategies on a manually labelled dataset and reports retrieval quality instead of relying on visual inspection or a few hand-picked prompts.

## Current capabilities

- fixed-size chunking with overlap;
- paragraph-aware chunking;
- dependency-free BM25 implementation;
- labelled retrieval dataset;
- Recall@K, MRR, context precision, relevant-term coverage and latency;
- JSON results and Markdown comparison report;
- no API key or external model required.

## Run

```bash
python -m venv .venv
.venv/bin/pip install -e .
.venv/bin/rag-eval
```

Generated files: `reports/results.json` and `reports/report.md`.

Current sample baseline:

| Strategy | Recall@3 | MRR | Context precision |
|---|---:|---:|---:|
| Fixed, 45 tokens, overlap 10 | 1.000 | 1.000 | 0.722 |
| Fixed, 80 tokens, overlap 15 | 1.000 | 1.000 | 0.611 |
| Paragraph, max 90 tokens | 1.000 | 1.000 | 0.389 |

The small corpus is intentionally easy enough to keep retrieval deterministic. The useful result is the context precision difference: larger chunks retrieve the right document but add substantially more irrelevant context.

## Tests

```bash
.venv/bin/pip install pytest
.venv/bin/pytest -q
```

CI also runs the evaluator with minimum Recall@K and MRR thresholds and uploads the generated report as an artifact.

## Why an offline baseline

Retrieval errors should be separated from generation errors. This baseline makes chunking and search regressions deterministic, fast and cheap. LLM-based faithfulness and answer relevance can then be added as a separate evaluation layer.

## Next milestones

1. Add a lightweight vector/semantic retriever and hybrid ranking.
2. Add answer generation adapters for Ollama and OpenAI.
3. Measure groundedness, citation correctness and answer relevance.
4. Add HTML comparison dashboard and regression thresholds for CI.
5. Add noisy documents, unanswerable questions and prompt-injection cases.

This is a portfolio evaluation project using a synthetic corporate-support corpus. It does not claim production benchmark results.
