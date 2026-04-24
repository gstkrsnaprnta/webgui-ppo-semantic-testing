from __future__ import annotations

from pathlib import Path

from webgui_ppo_semantic_testing.contracts.schemas import RunCreate, RunStatus, TargetCreate
from webgui_ppo_semantic_testing.storage import Database, RunRepository, TargetRepository


def test_database_initializes_with_wal_enabled(db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()

    row = database.fetchone("PRAGMA journal_mode;")

    assert row is not None
    assert row[0].lower() == "wal"


def test_target_repository_persists_and_reads_target(db_path: Path) -> None:
    database = Database(db_path)
    database.initialize()
    repository = TargetRepository(database)

    persisted = repository.save(
        TargetCreate(
            id="demo_target",
            name="Demo Target",
            base_url="https://example.com",
        )
    )

    loaded = repository.get("demo_target")

    assert loaded is not None
    assert persisted.id == loaded.id
    assert loaded.allowed_domains == ["example.com"]


def test_run_repository_creates_artifacts_dir(db_path: Path, tmp_path: Path) -> None:
    database = Database(db_path)
    database.initialize()

    target_repository = TargetRepository(database)
    target_repository.save(
        TargetCreate(
            id="demo_target",
            name="Demo Target",
            base_url="https://example.com",
        )
    )
    repository = RunRepository(database, artifacts_root=tmp_path / "artifacts")

    run = repository.create(RunCreate(target_id="demo_target", seed=11))
    updated = repository.update_status(run.run_id, RunStatus.COMPLETED)

    assert Path(run.artifacts_dir).exists()
    assert updated.status == RunStatus.COMPLETED
    assert updated.ended_at is not None
