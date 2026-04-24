"""Persistence helpers for PPO checkpoints."""

from __future__ import annotations

import json
from uuid import uuid4

from webgui_ppo_semantic_testing.contracts.schemas import CheckpointMeta, utc_now

from .database import Database


class CheckpointStore:
    """CRUD helpers for checkpoint metadata rows."""

    def __init__(self, database: Database):
        self.database = database

    def save(
        self,
        *,
        run_id: str,
        step_no: int,
        path: str,
        meta: dict[str, object],
        checkpoint_id: str | None = None,
    ) -> CheckpointMeta:
        record = CheckpointMeta(
            checkpoint_id=checkpoint_id or f"ckpt_{uuid4().hex[:12]}",
            run_id=run_id,
            step_no=step_no,
            path=path,
            meta=meta,
            created_at=utc_now(),
        )
        self.database.execute(
            """
            INSERT INTO checkpoints (id, run_id, step_no, path, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.checkpoint_id,
                record.run_id,
                record.step_no,
                record.path,
                json.dumps(record.meta, default=str),
                record.created_at.isoformat(),
            ),
        )
        return record

    def get(self, checkpoint_id: str) -> CheckpointMeta | None:
        row = self.database.fetchone("SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,))
        if row is None:
            return None
        return CheckpointMeta.model_validate(
            {
                "checkpoint_id": row["id"],
                "run_id": row["run_id"],
                "step_no": row["step_no"],
                "path": row["path"],
                "meta": json.loads(row["meta_json"]),
                "created_at": row["created_at"],
            }
        )

    def list_for_run(self, run_id: str) -> list[CheckpointMeta]:
        rows = self.database.fetchall(
            "SELECT * FROM checkpoints WHERE run_id = ? ORDER BY step_no ASC, created_at ASC",
            (run_id,),
        )
        records: list[CheckpointMeta] = []
        for row in rows:
            records.append(
                CheckpointMeta.model_validate(
                    {
                        "checkpoint_id": row["id"],
                        "run_id": row["run_id"],
                        "step_no": row["step_no"],
                        "path": row["path"],
                        "meta": json.loads(row["meta_json"]),
                        "created_at": row["created_at"],
                    }
                )
            )
        return records
