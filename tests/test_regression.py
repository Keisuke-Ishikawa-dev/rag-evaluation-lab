from pathlib import Path

from rag_eval.evaluation import evaluate_configuration
from rag_eval.io import load_documents, load_eval_cases


ROOT = Path(__file__).parents[1]


def test_retrieval_regression_thresholds() -> None:
    result = evaluate_configuration(
        load_documents(ROOT / "data/documents"),
        load_eval_cases(ROOT / "data/eval_dataset.json"),
        strategy="fixed",
        size=45,
        overlap=10,
        k=3,
    )
    assert result["metrics"]["recall_at_k"] >= 0.95
    assert result["metrics"]["mrr"] >= 0.90
    assert result["metrics"]["context_precision"] >= 0.65
