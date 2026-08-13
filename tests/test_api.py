from pathlib import Path

import httpx
import pytest

from rag_eval.web import build_app


@pytest.mark.anyio
async def test_complete_web_flow(tmp_path: Path) -> None:
    app = build_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/api/health")).json() == {"status": "ok"}
        summary = (await client.get("/api/workspace")).json()
        assert summary["documents"] == 6
        response = await client.post("/api/experiments", json={
            "name": "API hybrid", "strategy": "fixed", "retriever": "hybrid",
            "size": 45, "overlap": 10, "k": 3,
        })
        assert response.status_code == 201
        experiment = response.json()
        assert experiment["status"] == "completed"
        detail = (await client.get(f"/api/experiments/{experiment['experiment_id']}")).json()
        assert len(detail["result"]["cases"]) == 12
        assert detail["result"]["cases"][0]["retrieved_chunks"]
        assert detail["result"]["cases"][0]["question"]
        report = await client.get(f"/api/experiments/{experiment['experiment_id']}/report")
        assert report.status_code == 200
        assert "RAG Retrieval Evaluation" in report.text


@pytest.mark.anyio
async def test_api_rejects_invalid_overlap(tmp_path: Path) -> None:
    app = build_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/experiments", json={
            "name": "Broken", "strategy": "fixed", "retriever": "bm25",
            "size": 30, "overlap": 30, "k": 3,
        })
        assert response.status_code == 422
