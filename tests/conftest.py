from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "system.db"


@pytest.fixture()
def sample_target_payload() -> dict[str, object]:
    return {
        "id": "demo_target",
        "name": "Demo Target",
        "base_url": "https://example.com",
        "browser": "chrome",
        "headless": True,
        "auth_mode": "none",
        "metadata": {"owner": "tests"},
    }


@pytest.fixture()
def sample_target_file(tmp_path: Path, sample_target_payload: dict[str, object]) -> Path:
    config_path = tmp_path / "target.json"
    config_path.write_text(json.dumps(sample_target_payload), encoding="utf-8")
    return config_path


@pytest.fixture()
def sample_run_payload() -> dict[str, object]:
    return {
        "target_id": "demo_target",
        "variant": "ppo",
        "seed": 42,
        "browser": "chrome",
        "headless": True,
        "budget": {"max_steps": 16, "max_minutes": 5},
        "ppo_config": {
            "algo": "ppo",
            "use_action_mask": True,
            "learning_rate": 0.0003,
            "n_steps": 32,
            "batch_size": 8,
            "n_epochs": 1,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "vf_coef": 0.5,
        },
        "semantic_config": {
            "enabled": False,
            "provider": "rule_engine",
            "mode": "disabled",
            "cooldown_steps": 0,
            "timeout_ms": 5000,
        },
        "metadata": {"owner": "tests"},
    }


@pytest.fixture()
def sample_run_file(tmp_path: Path, sample_run_payload: dict[str, object]) -> Path:
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(sample_run_payload), encoding="utf-8")
    return config_path
