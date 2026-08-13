from __future__ import annotations

import json
from pathlib import Path

from .models import Document, EvalCase


def load_documents(path: str | Path) -> list[Document]:
    root = Path(path)
    return [Document(file.stem, file.stem.replace("_", " ").title(), file.read_text(encoding="utf-8")) for file in sorted(root.glob("*.md"))]


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase(
        case_id=item["id"],
        question=item["question"],
        relevant_document_ids=frozenset(item["relevant_document_ids"]),
        relevant_terms=frozenset(term.lower() for term in item.get("relevant_terms", [])),
    ) for item in data]
