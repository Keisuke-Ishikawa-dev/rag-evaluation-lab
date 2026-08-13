from __future__ import annotations

import math
import hashlib
from collections import Counter, defaultdict

from .models import Chunk, SearchResult
from .text import term_frequencies, tokenize


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_frequencies = [term_frequencies(f"{chunk.title} {chunk.text}") for chunk in chunks]
        self.lengths = [sum(frequencies.values()) for frequencies in self.term_frequencies]
        self.average_length = sum(self.lengths) / len(self.lengths)
        document_frequency: defaultdict[str, int] = defaultdict(int)
        for frequencies in self.term_frequencies:
            for term in frequencies:
                document_frequency[term] += 1
        total = len(chunks)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        query_terms = Counter(tokenize(query))
        scored: list[SearchResult] = []
        for chunk, frequencies, length in zip(self.chunks, self.term_frequencies, self.lengths, strict=True):
            score = 0.0
            for term, query_frequency in query_terms.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / self.average_length)
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator * query_frequency
            if score > 0:
                scored.append(SearchResult(chunk, score))
        return sorted(scored, key=lambda result: (-result.score, result.chunk.chunk_id))[:k]


def _semantic_vector(text: str, dimensions: int = 384) -> dict[int, float]:
    normalized = " ".join(tokenize(text))
    features: Counter[int] = Counter()
    padded = f"  {normalized}  "
    for width in (2, 3, 4):
        for index in range(max(0, len(padded) - width + 1)):
            gram = padded[index:index + width]
            digest = hashlib.blake2b(gram.encode(), digest_size=4).digest()
            features[int.from_bytes(digest) % dimensions] += 1
    norm = math.sqrt(sum(value * value for value in features.values())) or 1.0
    return {key: value / norm for key, value in features.items()}


def _cosine(left: dict[int, float], right: dict[int, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())


class SemanticRetriever:
    """Deterministic offline char-ngram semantic-ish baseline.

    It is intentionally lightweight. A production embedding adapter can replace it
    without changing the evaluation interface.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = chunks
        self.vectors = [_semantic_vector(f"{chunk.title} {chunk.text}") for chunk in chunks]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        query_vector = _semantic_vector(query)
        results = [SearchResult(chunk, _cosine(query_vector, vector)) for chunk, vector in zip(self.chunks, self.vectors, strict=True)]
        return sorted((result for result in results if result.score > 0), key=lambda result: (-result.score, result.chunk.chunk_id))[:k]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], lexical_weight: float = 0.55) -> None:
        self.chunks = chunks
        self.lexical = BM25Retriever(chunks)
        self.semantic = SemanticRetriever(chunks)
        self.lexical_weight = lexical_weight

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        pool = max(k * 3, 10)
        lexical = self.lexical.search(query, pool)
        semantic = self.semantic.search(query, pool)
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for rank, result in enumerate(lexical, 1):
            chunks[result.chunk.chunk_id] = result.chunk
            scores[result.chunk.chunk_id] = scores.get(result.chunk.chunk_id, 0) + self.lexical_weight / (60 + rank)
        for rank, result in enumerate(semantic, 1):
            chunks[result.chunk.chunk_id] = result.chunk
            scores[result.chunk.chunk_id] = scores.get(result.chunk.chunk_id, 0) + (1 - self.lexical_weight) / (60 + rank)
        return [SearchResult(chunks[key], score) for key, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]]
