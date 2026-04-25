from __future__ import annotations

import os
import importlib.util
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("WEBGUI_PPO_RUN_SELENIUM") != "1",
    reason="set WEBGUI_PPO_RUN_SELENIUM=1 to run live local demo experiment validation",
)


def test_local_demo_experiment_runs_end_to_end(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    script_path = root / "scripts" / "run_local_demo_experiment.py"
    spec = importlib.util.spec_from_file_location("run_local_demo_experiment", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    payload = module.run_validation(
        host="127.0.0.1",
        port=8765,
        directory=root / "local_targets" / "demo_app",
        plan_path=root / "configs" / "experiments" / "local_demo_experiment_smoke.json",
        db_path=tmp_path / "local_demo_system.db",
        artifacts_root=tmp_path / "artifacts",
    )

    result = payload["result"]
    assert result["plan_name"] == "local_demo_experiment_smoke"
    assert len(result["run_results"]) == 2
    assert {item["status"] for item in result["run_results"]} == {"completed"}
    assert Path(result["evaluation_output_dirs"][0], "evaluation_report.json").exists()
