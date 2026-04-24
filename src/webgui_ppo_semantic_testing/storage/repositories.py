"""Repositories for persisted targets and runs."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from webgui_ppo_semantic_testing.contracts.schemas import Run, RunCreate, RunStatus, Target, TargetCreate, utc_now

from .database import Database


class TargetRepository:
    """CRUD helpers for target definitions."""

    def __init__(self, database: Database):
        self.database = database

    def save(self, target: TargetCreate) -> Target:
        existing = self.get(target.id)
        persisted = Target(
            **target.model_dump(),
            created_at=existing.created_at if existing else utc_now(),
        )
        self.database.execute(
            """
            INSERT INTO targets (id, name, base_url, config_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              name = excluded.name,
              base_url = excluded.base_url,
              config_json = excluded.config_json,
              created_at = excluded.created_at
            """,
            (
                persisted.id,
                persisted.name,
                persisted.base_url,
                target.model_dump_json(),
                persisted.created_at.isoformat(),
            ),
        )
        return persisted

    def get(self, target_id: str) -> Target | None:
        row = self.database.fetchone("SELECT * FROM targets WHERE id = ?", (target_id,))
        if row is None:
            return None
        payload = json.loads(row["config_json"])
        payload["created_at"] = row["created_at"]
        return Target.model_validate(payload)

    def list(self) -> list[Target]:
        rows = self.database.fetchall("SELECT * FROM targets ORDER BY created_at ASC")
        return [self.get(row["id"]) for row in rows if row["id"]]


class RunRepository:
    """Persistence helpers for run metadata."""

    def __init__(self, database: Database, artifacts_root: str | Path = "artifacts"):
        self.database = database
        self.artifacts_root = Path(artifacts_root)

    def create(self, run_request: RunCreate, run_id: str | None = None) -> Run:
        generated_run_id = run_id or f"run_{uuid4().hex[:12]}"
        started_at = utc_now()
        artifacts_dir = self.artifacts_root / generated_run_id
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        persisted = Run(
            run_id=generated_run_id,
            status=RunStatus.RUNNING,
            target_id=run_request.target_id,
            variant=run_request.variant,
            seed=run_request.seed,
            browser=run_request.browser,
            headless=run_request.headless,
            budget=run_request.budget,
            ppo_config=run_request.ppo_config,
            semantic_config=run_request.semantic_config,
            metadata=run_request.metadata,
            started_at=started_at,
            ended_at=None,
            artifacts_dir=str(artifacts_dir),
        )
        self.database.execute(
            """
            INSERT INTO runs (id, target_id, variant, seed, status, artifacts_dir, config_json, started_at, ended_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                persisted.run_id,
                persisted.target_id,
                persisted.variant.value,
                persisted.seed,
                persisted.status.value,
                persisted.artifacts_dir,
                run_request.model_dump_json(),
                persisted.started_at.isoformat(),
                None,
            ),
        )
        return persisted

    def get(self, run_id: str) -> Run | None:
        row = self.database.fetchone("SELECT * FROM runs WHERE id = ?", (run_id,))
        if row is None:
            return None
        payload = json.loads(row["config_json"])
        payload.update(
            {
                "run_id": row["id"],
                "status": row["status"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "artifacts_dir": row["artifacts_dir"],
            }
        )
        return Run.model_validate(payload)

    def list(
        self,
        *,
        target_id: str | None = None,
        variants: list[str] | None = None,
    ) -> list[Run]:
        sql = "SELECT id FROM runs"
        clauses: list[str] = []
        parameters: list[object] = []
        if target_id is not None:
            clauses.append("target_id = ?")
            parameters.append(target_id)
        if variants:
            placeholders = ", ".join("?" for _ in variants)
            clauses.append(f"variant IN ({placeholders})")
            parameters.extend(variants)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY started_at ASC"

        rows = self.database.fetchall(sql, tuple(parameters))
        return [self.get(row["id"]) for row in rows if row["id"]]

    def update_status(self, run_id: str, status: RunStatus) -> Run:
        ended_at = utc_now() if status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.STOPPED} else None
        self.database.execute(
            "UPDATE runs SET status = ?, ended_at = ? WHERE id = ?",
            (
                status.value,
                ended_at.isoformat() if ended_at else None,
                run_id,
            ),
        )
        updated = self.get(run_id)
        if updated is None:
            raise KeyError(f"run not found: {run_id}")
        return updated
