import pytest

from rag_eval.chunking import fixed_token_chunks, paragraph_chunks
from rag_eval.models import Document


def test_fixed_chunks_have_overlap() -> None:
    document = Document("d", "Title", "one two three four five six seven eight")
    chunks = fixed_token_chunks(document, size=5, overlap=2)
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]


def test_paragraph_chunking_preserves_paragraphs() -> None:
    document = Document("d", "Title", "First paragraph.\n\nSecond paragraph.")
    chunks = paragraph_chunks(document, max_tokens=2)
    assert len(chunks) == 2


def test_invalid_fixed_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        fixed_token_chunks(Document("d", "T", "text"), size=5, overlap=5)
