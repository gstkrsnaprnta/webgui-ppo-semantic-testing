from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from webgui_ppo_semantic_testing.api.app import create_app
from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionRecord,
    ActionSource,
    CoverageDelta,
    LatencyBreakdown,
    RunEvent,
)
from webgui_ppo_semantic_testing.storage import ArtifactStore


def test_healthcheck_returns_ok(db_path: Path, tmp_path: Path) -> None:
    app = create_app(database_path=db_path, artifacts_root=tmp_path / "artifacts")
    client = TestClient(app)

    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_target_can_be_registered_via_api(db_path: Path, tmp_path: Path) -> None:
    app = create_app(database_path=db_path, artifacts_root=tmp_path / "artifacts")
    client = TestClient(app)

    response = client.post(
        "/api/v1/targets",
        json={
            "id": "demo_target",
            "name": "Demo Target",
            "base_url": "https://example.com",
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["id"] == "demo_target"
    assert payload["start_url"] == "https://example.com"


def test_run_can_be_created_after_target_registration(db_path: Path, tmp_path: Path) -> None:
    app = create_app(database_path=db_path, artifacts_root=tmp_path / "artifacts")
    client = TestClient(app)
    client.post(
        "/api/v1/targets",
        json={
            "id": "demo_target",
            "name": "Demo Target",
            "base_url": "https://example.com",
        },
    )

    response = client.post(
        "/api/v1/runs",
        json={
            "target_id": "demo_target",
            "variant": "ppo_semantic",
            "seed": 42,
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["target_id"] == "demo_target"
    assert payload["status"] == "running"


def test_run_events_can_be_read_via_api(db_path: Path, tmp_path: Path) -> None:
    app = create_app(database_path=db_path, artifacts_root=tmp_path / "artifacts")
    client = TestClient(app)
    client.post(
        "/api/v1/targets",
        json={
            "id": "demo_target",
            "name": "Demo Target",
            "base_url": "https://example.com",
        },
    )
    run_response = client.post(
        "/api/v1/runs",
        json={
            "target_id": "demo_target",
            "variant": "ppo_semantic",
            "seed": 42,
        },
    )
    run_payload = run_response.json()
    store = ArtifactStore(run_payload["artifacts_dir"])
    store.append_event(
        RunEvent(
            run_id=run_payload["run_id"],
            episode_no=1,
            step_no=1,
            trace_id="trace-1",
            url="https://example.com",
            fingerprint="fp-1",
            action=ActionRecord(source=ActionSource.FALLBACK, action_type="click", element_uid="submit"),
            reward=1.0,
            coverage_delta=CoverageDelta(new_state=True, new_element=False),
            latency_ms=LatencyBreakdown(extract=10, act=15, total=25),
            errors=[],
        )
    )
    store.append_event(
        RunEvent(
            run_id=run_payload["run_id"],
            episode_no=1,
            step_no=2,
            trace_id="trace-2",
            url="https://example.com/next",
            fingerprint="fp-2",
            action=ActionRecord(source=ActionSource.SEMANTIC, action_type="click", element_uid="next"),
            reward=0.5,
            coverage_delta=CoverageDelta(new_state=False, new_element=False),
            latency_ms=LatencyBreakdown(extract=5, act=11, total=16),
            errors=[],
        )
    )

    response = client.get(f"/api/v1/runs/{run_payload['run_id']}/events?cursor=1&limit=1")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 1
    assert payload[0]["trace_id"] == "trace-2"
