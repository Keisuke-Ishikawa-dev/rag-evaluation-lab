from __future__ import annotations

from dataclasses import asdict
from statistics import mean
from time import perf_counter
from typing import Any

from .chunking import chunk_documents
from .models import CaseResult, Document, EvalCase
from .retrieval import BM25Retriever, HybridRetriever, SemanticRetriever
from .text import tokenize


def evaluate_configuration(
    documents: list[Document],
    cases: list[EvalCase],
    *,
    strategy: str,
    size: int = 80,
    overlap: int = 15,
    k: int = 3,
    retriever: str = "bm25",
) -> dict[str, Any]:
    chunks = chunk_documents(documents, strategy, size=size, overlap=overlap)
    retriever_instance = {
        "bm25": BM25Retriever,
        "semantic": SemanticRetriever,
        "hybrid": HybridRetriever,
    }.get(retriever)
    if retriever_instance is None:
        raise ValueError(f"unknown retriever: {retriever}")
    search = retriever_instance(chunks)
    results: list[CaseResult] = []
    for case in cases:
        started = perf_counter()
        retrieved = search.search(case.question, k=k)
        latency_ms = (perf_counter() - started) * 1000
        document_ids = tuple(result.chunk.document_id for result in retrieved)
        unique_retrieved = set(document_ids)
        hits = unique_retrieved & case.relevant_document_ids
        recall = len(hits) / len(case.relevant_document_ids) if case.relevant_document_ids else 1.0
        first_rank = next((index for index, document_id in enumerate(document_ids, 1) if document_id in case.relevant_document_ids), None)
        reciprocal_rank = 1 / first_rank if first_rank else 0.0
        precision = sum(document_id in case.relevant_document_ids for document_id in document_ids) / len(document_ids) if document_ids else 0.0
        context_terms = set(tokenize(" ".join(result.chunk.text for result in retrieved)))
        term_coverage = len(context_terms & case.relevant_terms) / len(case.relevant_terms) if case.relevant_terms else 1.0
        retrieved_chunks = tuple({"chunk_id": r.chunk.chunk_id, "document_id": r.chunk.document_id, "title": r.chunk.title, "text": r.chunk.text, "score": r.score} for r in retrieved)
        results.append(CaseResult(case.case_id, case.question, document_ids, recall, reciprocal_rank, precision, term_coverage, latency_ms, retrieved_chunks))
    return {
        "configuration": {"strategy": strategy, "size": size, "overlap": overlap, "k": k, "retriever": retriever},
        "corpus": {"documents": len(documents), "chunks": len(chunks), "cases": len(cases)},
        "metrics": {
            "recall_at_k": mean(result.recall_at_k for result in results),
            "mrr": mean(result.reciprocal_rank for result in results),
            "context_precision": mean(result.context_precision for result in results),
            "term_coverage": mean(result.term_coverage for result in results),
            "mean_latency_ms": mean(result.latency_ms for result in results),
        },
        "cases": [asdict(result) for result in results],
    }
