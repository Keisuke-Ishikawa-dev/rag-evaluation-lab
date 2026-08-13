from rag_eval.models import Chunk
from rag_eval.retrieval import BM25Retriever


def test_bm25_returns_relevant_chunk_first() -> None:
    chunks = [
        Chunk("a", "returns", "Returns", "Возврат товара доступен четырнадцать дней", 0),
        Chunk("b", "delivery", "Delivery", "Курьер привозит заказ по адресу", 0),
    ]
    results = BM25Retriever(chunks).search("Как вернуть товар?", k=2)
    assert results[0].chunk.document_id == "returns"
    assert results[0].score > 0
