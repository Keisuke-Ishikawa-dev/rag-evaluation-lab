from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from .evaluation import evaluate_configuration
from .io import load_documents, load_eval_cases


class Workspace:
    def __init__(self, root: str | Path, sample_root: str | Path | None = None) -> None:
        self.root = Path(root)
        self.documents_dir = self.root / "documents"
        self.dataset_path = self.root / "eval_dataset.json"
        self.database_path = self.root / "experiments.db"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        if sample_root and not any(self.documents_dir.glob("*.md")):
            sample = Path(sample_root)
            for file in (sample / "documents").glob("*.md"):
                shutil.copy2(file, self.documents_dir / file.name)
            if not self.dataset_path.exists():
                shutil.copy2(sample / "eval_dataset.json", self.dataset_path)
        self._connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                configuration TEXT NOT NULL,
                result TEXT,
                error TEXT
            )"""
        )

    def summary(self) -> dict[str, Any]:
        documents = load_documents(self.documents_dir)
        cases = load_eval_cases(self.dataset_path) if self.dataset_path.exists() else []
        experiments = self._connection.execute("SELECT COUNT(*) AS count FROM experiments").fetchone()["count"]
        return {"documents": len(documents), "cases": len(cases), "experiments": experiments}

    def list_documents(self) -> list[dict[str, Any]]:
        return [{"document_id": document.document_id, "title": document.title, "characters": len(document.text)} for document in load_documents(self.documents_dir)]

    def add_document(self, filename: str, content: bytes) -> dict[str, Any]:
        stem = Path(filename).stem.lower().replace(" ", "_")
        safe = "".join(char for char in stem if char.isalnum() or char in "_-").strip("_-")
        if not safe:
            raise ValueError("invalid filename")
        text = content.decode("utf-8")
        path = self.documents_dir / f"{safe}.md"
        path.write_text(text, encoding="utf-8")
        return {"document_id": safe, "title": safe.replace("_", " ").title(), "characters": len(text)}

    def replace_dataset(self, content: bytes) -> int:
        data = json.loads(content.decode("utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError("dataset must be a non-empty JSON array")
        required = {"id", "question", "relevant_document_ids"}
        for item in data:
            if not isinstance(item, dict) or not required <= item.keys():
                raise ValueError("each case requires id, question and relevant_document_ids")
        self.dataset_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(data)

    def run(self, name: str, configuration: dict[str, Any]) -> dict[str, Any]:
        experiment_id = str(uuid4())
        created_at = datetime.now(UTC).isoformat()
        self._connection.execute(
            "INSERT INTO experiments VALUES (?, ?, ?, 'running', ?, NULL, NULL)",
            (experiment_id, name, created_at, json.dumps(configuration, sort_keys=True)),
        )
        self._connection.commit()
        try:
            result = evaluate_configuration(
                load_documents(self.documents_dir), load_eval_cases(self.dataset_path), **configuration
            )
            self._connection.execute(
                "UPDATE experiments SET status='completed', result=? WHERE experiment_id=?",
                (json.dumps(result, ensure_ascii=False), experiment_id),
            )
            self._connection.commit()
            return self.get_experiment(experiment_id)
        except Exception as exc:
            self._connection.execute(
                "UPDATE experiments SET status='failed', error=? WHERE experiment_id=?", (str(exc), experiment_id)
            )
            self._connection.commit()
            raise

    def list_experiments(self) -> list[dict[str, Any]]:
        rows = self._connection.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [self._row(row, include_cases=False) for row in rows]

    def get_experiment(self, experiment_id: str) -> dict[str, Any]:
        row = self._connection.execute("SELECT * FROM experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
        if row is None:
            raise KeyError(experiment_id)
        return self._row(row, include_cases=True)

    @staticmethod
    def _row(row: sqlite3.Row, *, include_cases: bool) -> dict[str, Any]:
        result = json.loads(row["result"]) if row["result"] else None
        if result and not include_cases:
            result = {key: value for key, value in result.items() if key != "cases"}
        return {
            "experiment_id": row["experiment_id"], "name": row["name"], "created_at": row["created_at"],
            "status": row["status"], "configuration": json.loads(row["configuration"]),
            "result": result, "error": row["error"],
        }
