from __future__ import annotations

from typing import Any


def markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# RAG Retrieval Evaluation",
        "",
        "| Configuration | Chunks | Recall@K | MRR | Context precision | Term coverage | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        config, corpus, metrics = result["configuration"], result["corpus"], result["metrics"]
        name = f"{config['strategy']} size={config['size']} overlap={config['overlap']} k={config['k']}"
        lines.append(
            f"| {name} | {corpus['chunks']} | {metrics['recall_at_k']:.3f} | "
            f"{metrics['mrr']:.3f} | {metrics['context_precision']:.3f} | "
            f"{metrics['term_coverage']:.3f} | {metrics['mean_latency_ms']:.3f} ms |"
        )
    ranked = sorted(results, key=lambda item: (
        item["metrics"]["recall_at_k"], item["metrics"]["mrr"], item["metrics"]["context_precision"]
    ), reverse=True)
    lines.extend(["", f"Best configuration: **{ranked[0]['configuration']}**", ""])
    return "\n".join(lines)
