from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import evaluate_configuration
from .io import load_documents, load_eval_cases
from .report import markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval configurations offline")
    parser.add_argument("--documents", default="data/documents")
    parser.add_argument("--dataset", default="data/eval_dataset.json")
    parser.add_argument("--output", default="reports")
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--min-mrr", type=float, default=0.90)
    args = parser.parse_args()
    documents, cases = load_documents(args.documents), load_eval_cases(args.dataset)
    configurations = [
        {"strategy": "fixed", "size": 45, "overlap": 10, "k": 3},
        {"strategy": "fixed", "size": 80, "overlap": 15, "k": 3},
        {"strategy": "paragraph", "size": 90, "overlap": 0, "k": 3},
    ]
    results = [evaluate_configuration(documents, cases, **configuration) for configuration in configurations]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown_report(results), encoding="utf-8")
    print(markdown_report(results))
    best_recall = max(result["metrics"]["recall_at_k"] for result in results)
    best_mrr = max(result["metrics"]["mrr"] for result in results)
    if best_recall < args.min_recall or best_mrr < args.min_mrr:
        raise SystemExit(
            f"regression threshold failed: recall={best_recall:.3f}, mrr={best_mrr:.3f}"
        )


if __name__ == "__main__":
    main()
