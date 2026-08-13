# RAG Evaluation Lab

Complete local application for reproducible evaluation of RAG retrieval configurations. It includes a persistent workspace, API and web UI for importing documents, running experiments, comparing metrics and inspecting retrieved chunks for every eval case.

## Current capabilities

- fixed-size chunking with overlap;
- paragraph-aware chunking;
- dependency-free BM25 implementation;
- labelled retrieval dataset;
- Recall@K, MRR, context precision, relevant-term coverage and latency;
- JSON results and Markdown comparison report;
- no API key or external model required.
- persistent SQLite experiment history;
- FastAPI and browser UI;
- document/dataset import;
- BM25, offline semantic char-ngram and hybrid RRF retrieval;
- per-case error inspection and saved experiment comparison.

## Complete user flow

1. Open the preloaded sample workspace or import Markdown documents.
2. Replace the labelled JSON eval dataset when needed.
3. Select fixed/paragraph chunking and BM25/semantic/hybrid retrieval.
4. Run an experiment from the browser.
5. Compare saved Recall@K, MRR, context precision, term coverage and latency.
6. Open any eval case and inspect every retrieved chunk and score.
7. Export a saved run as a Markdown report.

Experiment history and imported workspace data survive application restarts through SQLite and the workspace volume.

## Run

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/rag-eval-web
```

Open <http://127.0.0.1:8080>.

Docker alternative:

```bash
docker compose up --build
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

1. Replace the lightweight char-ngram semantic baseline with pluggable embedding adapters.
2. Add answer generation adapters for Ollama and OpenAI.
3. Measure groundedness, citation correctness and answer relevance.
4. Add noisy documents, unanswerable questions and prompt-injection cases.
5. Add user authentication for a hosted multi-user deployment.

## Current limits

- offline semantic retrieval uses deterministic character n-grams, not a neural embedding model;
- experiments run synchronously because the bundled corpus is small;
- the application evaluates retrieval; generation eval remains an explicit next layer;
- workspace access is local and unauthenticated, suitable for a local/Docker demo.

This is a portfolio evaluation project using a synthetic corporate-support corpus. It does not claim production benchmark results.
