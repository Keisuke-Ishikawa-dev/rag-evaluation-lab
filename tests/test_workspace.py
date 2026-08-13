import json
from pathlib import Path

from rag_eval.workspace import Workspace


ROOT = Path(__file__).parents[1]


def test_workspace_runs_and_persists_experiment(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, ROOT / "data")
    result = workspace.run("Hybrid baseline", {
        "strategy": "fixed", "retriever": "hybrid", "size": 45, "overlap": 10, "k": 3
    })
    assert result["status"] == "completed"
    assert result["result"]["metrics"]["recall_at_k"] >= 0.9
    assert len(workspace.list_experiments()) == 1


def test_workspace_validates_dataset(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path, ROOT / "data")
    try:
        workspace.replace_dataset(json.dumps([{"id": "broken"}]).encode())
    except ValueError as exc:
        assert "requires" in str(exc)
    else:
        raise AssertionError("invalid dataset was accepted")
