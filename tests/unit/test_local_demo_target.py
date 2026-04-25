from __future__ import annotations

import importlib.util
from pathlib import Path

from webgui_ppo_semantic_testing.config import load_experiment_plan, load_run_config, load_target_config


ROOT = Path(__file__).resolve().parents[2]


def test_local_demo_configs_are_valid() -> None:
    target = load_target_config(ROOT / "configs" / "targets" / "local_demo_target.json")
    baseline = load_run_config(ROOT / "configs" / "experiments" / "local_demo_ppo_baseline_smoke.json")
    semantic = load_run_config(ROOT / "configs" / "experiments" / "local_demo_ppo_semantic_smoke.json")
    plan = load_experiment_plan(ROOT / "configs" / "experiments" / "local_demo_experiment_smoke.json")

    assert target.id == "local_demo"
    assert baseline.target_id == target.id
    assert semantic.target_id == target.id
    assert [variant.variant.value for variant in plan.targets[0].variants] == ["ppo", "ppo_semantic"]


def test_local_demo_static_files_include_expected_controls() -> None:
    index_html = (ROOT / "local_targets" / "demo_app" / "index.html").read_text(encoding="utf-8")
    checkout_html = (ROOT / "local_targets" / "demo_app" / "checkout.html").read_text(encoding="utf-8")

    assert 'data-testid="email-input"' in index_html
    assert 'data-testid="catalog-button"' in index_html
    assert 'data-testid="checkout-link"' in index_html
    assert 'data-testid="place-order"' in checkout_html


def test_local_demo_validation_script_starts_server_with_fake_runner(monkeypatch, tmp_path: Path) -> None:
    script_path = ROOT / "scripts" / "run_local_demo_experiment.py"
    spec = importlib.util.spec_from_file_location("run_local_demo_experiment", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeResult:
        def model_dump(self, *, mode: str):
            return {
                "plan_name": "local_demo_experiment_smoke",
                "completed_at": "2026-04-25T00:00:00+00:00",
                "run_results": [],
                "evaluation_output_dirs": [],
            }

    class FakeRunner:
        def __init__(self, *, database_path, artifacts_root):
            self.database_path = database_path
            self.artifacts_root = artifacts_root

        def run_plan(self, plan, *, base_dir):
            assert plan.name == "local_demo_experiment_smoke"
            return FakeResult()

    class FakeServer:
        server_port = 43210

        def __init__(self, address, handler):
            self.server_address = address
            self.handler = handler

        def serve_forever(self):
            return None

        def shutdown(self):
            return None

        def server_close(self):
            return None

    monkeypatch.setattr(module, "ExperimentRunner", FakeRunner)
    monkeypatch.setattr(module, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(module, "_wait_until_ready", lambda url: None)
    payload = module.run_validation(
        host="127.0.0.1",
        port=0,
        directory=ROOT / "local_targets" / "demo_app",
        plan_path=ROOT / "configs" / "experiments" / "local_demo_experiment_smoke.json",
        db_path=tmp_path / "system.db",
        artifacts_root=tmp_path / "artifacts",
    )

    assert payload["served_url"].startswith("http://127.0.0.1:")
    assert payload["result"]["plan_name"] == "local_demo_experiment_smoke"
