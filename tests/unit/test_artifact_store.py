from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionRecord,
    ActionSource,
    CoverageDelta,
    LatencyBreakdown,
    PageSnapshot,
    RunEvent,
    RunStatus,
    RunSummary,
)
from webgui_ppo_semantic_testing.storage import ArtifactStore


def test_artifact_store_writes_events_and_run_files(tmp_path) -> None:
    store = ArtifactStore(tmp_path / "artifacts" / "run_demo_0001")
    event = RunEvent(
        run_id="run_demo_0001",
        episode_no=1,
        step_no=1,
        trace_id="trace-1",
        url="https://example.com",
        fingerprint="fp-1",
        action=ActionRecord(source=ActionSource.FALLBACK, action_type="click", element_uid="submit"),
        reward=1.0,
        coverage_delta=CoverageDelta(new_state=True, new_element=False),
        latency_ms=LatencyBreakdown(extract=10, act=20, total=30),
        errors=[],
    )
    snapshot = PageSnapshot(url="https://example.com", title="Example", fingerprint="fp-1")

    events_path = store.append_event(event)
    state_path = store.write_state_snapshot(episode_no=1, step_no=1, snapshot=snapshot)
    dom_path = store.write_dom_dump(episode_no=1, step_no=1, html="<html><body>demo</body></html>")
    summary_path = store.write_summary(
        RunSummary(
            run_id="run_demo_0001",
            target_id="demo_target",
            variant="ppo_semantic",
            status=RunStatus.COMPLETED,
            total_steps=1,
            unique_states=1,
            unique_urls=1,
            semantic_calls=0,
            stagnation_events=0,
            failures=0,
            checkpoints=0,
            artifacts_dir=str(store.root),
        )
    )
    manifest_path = store.write_manifest(
        {
            "run_id": "run_demo_0001",
            "artifacts_dir": str(store.root),
            "events_path": events_path,
            "summary_path": summary_path,
            "screenshots_dir": str(store.screenshots_dir),
            "dom_dir": str(store.dom_dir),
            "states_dir": str(store.states_dir),
            "semantic_dir": str(store.semantic_dir),
        }
    )

    loaded_events = store.list_events()

    assert len(loaded_events) == 1
    assert loaded_events[0].trace_id == "trace-1"
    assert store.events_path.exists()
    assert store.summary_path.exists()
    assert store.manifest_path.exists()
    assert state_path.endswith("_snapshot.json")
    assert dom_path.endswith(".html")
    assert summary_path.endswith("summary.json")
    assert manifest_path.endswith("manifest.json")
