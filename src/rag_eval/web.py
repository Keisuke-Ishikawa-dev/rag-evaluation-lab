from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .workspace import Workspace
from .report import markdown_report


PACKAGE_ROOT = Path(__file__).parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    strategy: Literal["fixed", "paragraph"] = "fixed"
    retriever: Literal["bm25", "semantic", "hybrid"] = "bm25"
    size: int = Field(default=45, ge=10, le=1000)
    overlap: int = Field(default=10, ge=0, le=500)
    k: int = Field(default=3, ge=1, le=20)


def build_app(workspace_path: str | Path | None = None) -> FastAPI:
    root = workspace_path or os.getenv("RAG_EVAL_WORKSPACE", "workspace")
    workspace = Workspace(root, PROJECT_ROOT / "data")
    app = FastAPI(title="RAG Evaluation Lab", version="1.0.0")
    app.state.workspace = workspace

    @app.get("/api/health")
    async def health() -> dict[str, str]: return {"status": "ok"}

    @app.get("/api/workspace")
    async def summary() -> dict[str, Any]: return workspace.summary()

    @app.get("/api/documents")
    async def documents() -> list[dict[str, Any]]: return workspace.list_documents()

    @app.post("/api/documents", status_code=201)
    async def add_document(file: UploadFile = File(...)) -> dict[str, Any]:
        try: return workspace.add_document(file.filename or "document.md", await file.read())
        except (ValueError, UnicodeDecodeError) as exc: raise HTTPException(422, str(exc)) from exc

    @app.put("/api/dataset")
    async def replace_dataset(file: UploadFile = File(...)) -> dict[str, int]:
        try: return {"cases": workspace.replace_dataset(await file.read())}
        except (ValueError, UnicodeDecodeError) as exc: raise HTTPException(422, str(exc)) from exc

    @app.get("/api/experiments")
    async def experiments() -> list[dict[str, Any]]: return workspace.list_experiments()

    @app.post("/api/experiments", status_code=201)
    async def run(request: ExperimentRequest) -> dict[str, Any]:
        configuration = request.model_dump(exclude={"name"})
        if request.strategy == "paragraph": configuration["overlap"] = 0
        if request.strategy == "fixed" and request.overlap >= request.size:
            raise HTTPException(422, "overlap must be smaller than chunk size")
        try: return workspace.run(request.name, configuration)
        except Exception as exc: raise HTTPException(422, str(exc)) from exc

    @app.get("/api/experiments/{experiment_id}")
    async def experiment(experiment_id: str) -> dict[str, Any]:
        try: return workspace.get_experiment(experiment_id)
        except KeyError as exc: raise HTTPException(404, "experiment not found") from exc

    @app.get("/api/experiments/{experiment_id}/report", response_class=PlainTextResponse)
    async def experiment_report(experiment_id: str) -> PlainTextResponse:
        try: experiment = workspace.get_experiment(experiment_id)
        except KeyError as exc: raise HTTPException(404, "experiment not found") from exc
        if not experiment["result"]:
            raise HTTPException(409, "experiment has no result")
        headers = {"Content-Disposition": f'attachment; filename="rag-eval-{experiment_id}.md"'}
        return PlainTextResponse(markdown_report([experiment["result"]]), headers=headers)

    static = PACKAGE_ROOT / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse: return FileResponse(static / "index.html")
    return app


app = build_app()


def main() -> None:
    uvicorn.run("rag_eval.web:app", host="0.0.0.0", port=8080, reload=False)
