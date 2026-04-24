"""FastAPI application bootstrap for the research prototype."""

from __future__ import annotations

from pathlib import Path

from webgui_ppo_semantic_testing import __version__
from webgui_ppo_semantic_testing.contracts.schemas import (
    EvaluationReport,
    EvaluationRequest,
    Run,
    RunCreate,
    RunEvent,
    Target,
    TargetCreate,
)
from webgui_ppo_semantic_testing.evaluation import EvaluationService
from webgui_ppo_semantic_testing.storage import ArtifactStore, Database, RunRepository, TargetRepository


def create_app(
    database_path: str | Path = "artifacts/system.db",
    artifacts_root: str | Path = "artifacts",
):
    """Create the FastAPI application with local SQLite repositories."""

    from fastapi import FastAPI, HTTPException, status

    database = Database(database_path)
    database.initialize()
    target_repository = TargetRepository(database)
    run_repository = RunRepository(database, artifacts_root=artifacts_root)

    app = FastAPI(
        title="Web GUI PPO Semantic Testing API",
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @app.get("/healthz")
    def healthcheck() -> dict[str, str]:
        return {
            "status": "ok",
            "version": __version__,
            "database_path": str(database.path),
        }

    @app.get("/api/v1/targets", response_model=list[Target])
    def list_targets() -> list[Target]:
        return target_repository.list()

    @app.post("/api/v1/targets", response_model=Target, status_code=status.HTTP_201_CREATED)
    def create_target(target: TargetCreate) -> Target:
        return target_repository.save(target)

    @app.post("/api/v1/runs", response_model=Run, status_code=status.HTTP_201_CREATED)
    def create_run(run_request: RunCreate) -> Run:
        target = target_repository.get(run_request.target_id)
        if target is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"target not found: {run_request.target_id}",
            )
        return run_repository.create(run_request)

    @app.get("/api/v1/runs/{run_id}", response_model=Run)
    def get_run(run_id: str) -> Run:
        run = run_repository.get(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"run not found: {run_id}",
            )
        return run

    @app.get("/api/v1/runs/{run_id}/events", response_model=list[RunEvent])
    def get_run_events(run_id: str, cursor: int = 0, limit: int = 100) -> list[RunEvent]:
        run = run_repository.get(run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"run not found: {run_id}",
            )
        store = ArtifactStore(run.artifacts_dir)
        return store.list_events(cursor=cursor, limit=limit)

    @app.post("/api/v1/evaluations/compare", response_model=EvaluationReport)
    def compare_evaluations(request: EvaluationRequest) -> EvaluationReport:
        evaluator = EvaluationService(database)
        return evaluator.build_report(request)

    return app
