from __future__ import annotations

from pathlib import Path

from webgui_ppo_semantic_testing.contracts.schemas import ActionSource, PageSnapshot, RunCreate, TargetCreate
from webgui_ppo_semantic_testing.storage import Database, RunDataStore, RunRepository, TargetRepository


def test_run_data_store_persists_state_action_and_semantic_rows(db_path: Path, tmp_path: Path) -> None:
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
    run_repository = RunRepository(database, artifacts_root=tmp_path / "artifacts")
    run = run_repository.create(RunCreate(target_id="demo_target", seed=7))
    store = RunDataStore(database)
    snapshot = PageSnapshot(url="https://example.com", title="Example", fingerprint="fp-1")

    store.save_state(
        run_id=run.run_id,
        episode_no=1,
        step_no=0,
        snapshot=snapshot,
        features={"page_stats": {"buttons": 1}},
        screenshot_path="artifacts/s1.png",
        dom_path="artifacts/s1.html",
    )
    store.save_action(
        run_id=run.run_id,
        episode_no=1,
        step_no=1,
        action_type="click",
        element_uid="submit",
        params={"description": "click submit"},
        source=ActionSource.FALLBACK,
        success=False,
        latency_ms=17,
        reward=-0.2,
        error_type="ElementClickInterceptedException",
        error_message="overlapped",
    )
    store.save_stagnation_event(
        run_id=run.run_id,
        episode_no=1,
        step_no=1,
        repeated_ratio=0.8,
        failed_action_ratio=0.5,
        reason_codes=["same_page_loop"],
        confidence=0.9,
    )
    store.save_semantic_call(
        run_id=run.run_id,
        episode_no=1,
        step_no=1,
        provider="rule_engine",
        model_name=None,
        request={"page_summary": {"url": "https://example.com"}},
        response={"page_intent": "unknown"},
        parsed_ok=True,
    )
    store.save_failure(
        run_id=run.run_id,
        episode_no=1,
        step_no=1,
        failure_class="ElementClickInterceptedException",
        fingerprint="fp-1",
        page_url="https://example.com/login?token=secret",
        message="overlapped",
        screenshot_path="artifacts/fail.png",
        dom_path="artifacts/fail.html",
    )

    assert len(store.list_states_for_run(run.run_id)) == 1
    assert len(store.list_actions_for_run(run.run_id)) == 1
    assert len(store.list_stagnation_events_for_run(run.run_id)) == 1
    assert len(store.list_semantic_calls_for_run(run.run_id)) == 1
    failures = store.list_failures_for_run(run.run_id)
    assert len(failures) == 1
    assert len(failures[0]["dedup_group"]) == 24
