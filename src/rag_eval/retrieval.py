from __future__ import annotations

import math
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
