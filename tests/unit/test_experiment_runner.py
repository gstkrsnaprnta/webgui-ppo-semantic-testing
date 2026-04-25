from __future__ import annotations

import json
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main
from webgui_ppo_semantic_testing.config import load_experiment_plan
from webgui_ppo_semantic_testing.experiments import runner as runner_module
from webgui_ppo_semantic_testing.experiments.runner import ExperimentRunner
from webgui_ppo_semantic_testing.storage import Database, RunDataStore


class FakeDriver:
    page_source = "<html><body>Login</body></html>"

    def save_screenshot(self, path: str) -> bool:
        Path(path).write_bytes(b"png")
        return True


class FakeEnv:
    def __init__(self, target, *, config):
        self.closed = False
        self._step_no = 0
        self._driver = FakeDriver()
        self._snapshot = self._make_snapshot()
        self._action_map = self._make_action_map()

    def _make_snapshot(self):
        from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, Bounds, PageSnapshot

        return PageSnapshot(
            url="https://example.com/login",
            title="Login",
            fingerprint="fp-repeat",
            metadata={"page_stats": {"inputs": 1, "buttons": 1}},
            actionable_elements=[
                ActionableElement(
                    uid="email-input",
                    tag="input",
                    type="email",
                    accessible_name="Email",
                    placeholder="Email",
                    clickable=True,
                    bounds=Bounds(width=0.5, height=0.1),
                    data_attributes={"testid": "email-input"},
                ),
                ActionableElement(
                    uid="login-button",
                    tag="button",
                    accessible_name="Log In",
                    text="Log In",
                    clickable=True,
                    bounds=Bounds(width=0.3, height=0.1),
                    data_attributes={"testid": "login-button"},
                ),
            ],
        )

    def _make_action_map(self):
        return type(
            "ActionMap",
            (),
            {
                "actions": [
                    type(
                        "Action",
                        (),
                        {
                            "index": 0,
                            "valid": True,
                            "action_type": runner_module.UIActionType.CLICK,
                        },
                    )(),
                    type(
                        "Action",
                        (),
                        {
                            "index": 1,
                            "valid": True,
                            "action_type": runner_module.UIActionType.CLICK,
                        },
                    )(),
                    type(
                        "Action",
                        (),
                        {
                            "index": 2,
                            "valid": True,
                            "action_type": runner_module.UIActionType.NOOP,
                        },
                    )(),
                ]
            },
        )()

    def reset(self, seed=None):
        return (
            {
                "global_features": type("Array", (), {"shape": (16,)})(),
                "element_features": type("Array", (), {"shape": (64, 20)})(),
            },
            {
                "episode_no": 1,
                "step_no": 0,
                "url": self._snapshot.url,
                "fingerprint": self._snapshot.fingerprint,
                "valid_action_count": 2,
            },
        )

    def step(self, action_index):
        self._step_no += 1
        return (
            {
                "global_features": type("Array", (), {"shape": (16,)})(),
                "element_features": type("Array", (), {"shape": (64, 20)})(),
            },
            -0.2,
            False,
            False,
            {
                "episode_no": 1,
                "step_no": self._step_no,
                "url": self._snapshot.url,
                "fingerprint": "fp-repeat",
                "action": {
                    "action_type": "click",
                    "element_uid": "login-button",
                    "description": "click:Log In",
                    "latency_ms": 12,
                },
                "action_success": False,
                "action_error_type": "ElementClickInterceptedException",
                "action_error_message": "overlapped",
                "new_state": False,
                "new_element": False,
                "valid_action_count": 2,
            },
        )

    def current_snapshot(self):
        return self._snapshot

    def current_page_summary(self):
        return self._snapshot

    def current_candidates(self, top_n=25):
        return self._snapshot.actionable_elements[:top_n]

    def current_driver(self):
        return self._driver

    def current_action_map(self):
        return self._action_map

    def map_semantic_plan_to_action(self, plan):
        return 1

    def close(self):
        self.closed = True


def _write_run_config(path: Path, *, variant: str, semantic_enabled: bool) -> Path:
    path.write_text(
        json.dumps(
            {
                "target_id": "demo_target",
                "variant": variant,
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
                    "enabled": semantic_enabled,
                    "provider": "rule_engine",
                    "mode": "on_stagnation_only" if semantic_enabled else "disabled",
                    "cooldown_steps": 0,
                    "timeout_ms": 5000,
                },
                "metadata": {"owner": "tests"},
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_plan(
    path: Path,
    *,
    sample_target_file: Path,
    ppo_run_file: Path,
    semantic_run_file: Path,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "name": "test_experiment",
                "targets": [
                    {
                        "target_config_path": str(sample_target_file),
                        "variants": [
                            {
                                "variant": "ppo",
                                "run_config_path": str(ppo_run_file),
                                "rollout_steps": 6,
                            },
                            {
                                "variant": "ppo_semantic",
                                "run_config_path": str(semantic_run_file),
                                "rollout_steps": 6,
                            },
                        ],
                    }
                ],
                "warmup": {"enabled": False, "mode": "env", "steps": 1},
                "execution": {
                    "seeds": [42],
                    "evaluate_after_run": True,
                    "default_rollout_steps": 6,
                    "evaluation_output_subdir": "latest",
                },
                "metadata": {"owner": "tests"},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_experiment_runner_executes_plan_and_writes_evaluation(
    monkeypatch,
    sample_target_file: Path,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(runner_module, "GUIEnv", FakeEnv)
    ppo_run_file = _write_run_config(tmp_path / "ppo_run.json", variant="ppo", semantic_enabled=False)
    semantic_run_file = _write_run_config(
        tmp_path / "semantic_run.json",
        variant="ppo_semantic",
        semantic_enabled=True,
    )
    plan_path = _write_plan(
        tmp_path / "experiment.json",
        sample_target_file=sample_target_file,
        ppo_run_file=ppo_run_file,
        semantic_run_file=semantic_run_file,
    )

    plan = load_experiment_plan(plan_path)
    db_path = tmp_path / "system.db"
    artifacts_root = tmp_path / "artifacts"
    result = ExperimentRunner(database_path=db_path, artifacts_root=artifacts_root).run_plan(
        plan,
        base_dir=plan_path.parent,
    )

    assert result.completed_at is not None
    assert len(result.run_results) == 2
    assert {item.variant.value for item in result.run_results} == {"ppo", "ppo_semantic"}
    assert Path(result.run_results[0].summary_path).exists()
    assert Path(result.evaluation_output_dirs[0], "evaluation_report.json").exists()
    assert Path(artifacts_root, "experiments", "test_experiment", "experiment_result.json").exists()

    database = Database(db_path)
    database.initialize()
    data_store = RunDataStore(database)
    semantic_run = next(item for item in result.run_results if item.variant.value == "ppo_semantic")
    assert len(data_store.list_actions_for_run(semantic_run.run_id)) >= 5
    assert len(data_store.list_semantic_calls_for_run(semantic_run.run_id)) == 1


def test_run_experiment_cli_emits_plan_result(
    monkeypatch,
    sample_target_file: Path,
    tmp_path: Path,
    capsys,
) -> None:
    monkeypatch.setattr(runner_module, "GUIEnv", FakeEnv)
    ppo_run_file = _write_run_config(tmp_path / "ppo_run.json", variant="ppo", semantic_enabled=False)
    semantic_run_file = _write_run_config(
        tmp_path / "semantic_run.json",
        variant="ppo_semantic",
        semantic_enabled=True,
    )
    plan_path = _write_plan(
        tmp_path / "experiment.json",
        sample_target_file=sample_target_file,
        ppo_run_file=ppo_run_file,
        semantic_run_file=semantic_run_file,
    )

    main._run_experiment(
        plan_path=plan_path,
        db_path=tmp_path / "system.db",
        artifacts_root=tmp_path / "artifacts",
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["plan_name"] == "test_experiment"
    assert len(payload["run_results"]) == 2
    assert Path(payload["evaluation_output_dirs"][0], "evaluation_report.md").exists()
