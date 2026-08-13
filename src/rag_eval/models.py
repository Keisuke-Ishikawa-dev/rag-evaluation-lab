from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    title: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    text: str
    position: int


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    question: str
    relevant_document_ids: frozenset[str]
    relevant_terms: frozenset[str]


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class CaseResult:
    case_id: str
    question: str
    retrieved_document_ids: tuple[str, ...]
    recall_at_k: float
    reciprocal_rank: float
    context_precision: float
    term_coverage: float
    latency_ms: float
    retrieved_chunks: tuple[dict, ...] = ()
