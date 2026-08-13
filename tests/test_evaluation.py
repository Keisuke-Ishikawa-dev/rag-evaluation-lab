from pathlib import Path

from rag_eval.evaluation import evaluate_configuration
from rag_eval.io import load_documents, load_eval_cases


ROOT = Path(__file__).parents[1]


def test_sample_corpus_has_strong_retrieval_baseline() -> None:
    result = evaluate_configuration(
        load_documents(ROOT / "data/documents"),
        load_eval_cases(ROOT / "data/eval_dataset.json"),
        strategy="paragraph",
        size=90,
        overlap=0,
        k=3,
    )
    assert result["metrics"]["recall_at_k"] >= 0.9
    assert result["metrics"]["mrr"] >= 0.8
    assert len(result["cases"]) == 12
