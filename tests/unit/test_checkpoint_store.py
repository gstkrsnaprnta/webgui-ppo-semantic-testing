from __future__ import annotations

from webgui_ppo_semantic_testing.storage import CheckpointStore, Database


def test_checkpoint_store_saves_and_lists_records(db_path) -> None:
    database = Database(db_path)
    database.initialize()
    store = CheckpointStore(database)

    saved = store.save(
        run_id="run_smoke_001",
        step_no=32,
        path="/tmp/ppo_baseline.zip",
        meta={"algorithm": "ppo", "observation_dim": 16},
    )

    fetched = store.get(saved.checkpoint_id)
    records = store.list_for_run("run_smoke_001")

    assert fetched is not None
    assert fetched.path == "/tmp/ppo_baseline.zip"
    assert fetched.meta["algorithm"] == "ppo"
    assert len(records) == 1
    assert records[0].checkpoint_id == saved.checkpoint_id
