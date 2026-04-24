from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from webgui_ppo_semantic_testing.api.app import create_app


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
