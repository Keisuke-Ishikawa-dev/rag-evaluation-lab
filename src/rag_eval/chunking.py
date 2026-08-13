from __future__ import annotations

import re
from collections.abc import Iterable

from .models import Chunk, Document
from .text import tokenize


def fixed_token_chunks(document: Document, size: int = 80, overlap: int = 15) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be in [0, size)")
    words = document.text.split()
    step = size - overlap
    chunks = []
    for position, start in enumerate(range(0, len(words), step)):
        content = " ".join(words[start:start + size]).strip()
        if not content:
            continue
        chunks.append(Chunk(
            chunk_id=f"{document.document_id}:fixed:{position}",
            document_id=document.document_id,
            title=document.title,
            text=content,
            position=position,
        ))
    return chunks


def paragraph_chunks(document: Document, max_tokens: int = 120) -> list[Chunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", document.text) if part.strip()]
    groups: list[str] = []
    current: list[str] = []
    current_size = 0
    for paragraph in paragraphs:
        paragraph_size = len(tokenize(paragraph))
        if current and current_size + paragraph_size > max_tokens:
            groups.append("\n\n".join(current))
            current, current_size = [], 0
        current.append(paragraph)
        current_size += paragraph_size
    if current:
        groups.append("\n\n".join(current))
    return [
        Chunk(f"{document.document_id}:paragraph:{i}", document.document_id, document.title, text, i)
        for i, text in enumerate(groups)
    ]


def chunk_documents(
    documents: Iterable[Document], strategy: str, *, size: int = 80, overlap: int = 15
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        if strategy == "fixed":
            chunks.extend(fixed_token_chunks(document, size=size, overlap=overlap))
        elif strategy == "paragraph":
            chunks.extend(paragraph_chunks(document, max_tokens=size))
        else:
            raise ValueError(f"unknown chunking strategy: {strategy}")
    return chunks
