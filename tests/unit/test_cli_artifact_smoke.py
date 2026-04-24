from __future__ import annotations

import json
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main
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
                            "action_type": main.UIActionType.CLICK,
                        },
                    )(),
                    type(
                        "Action",
                        (),
                        {
                            "index": 1,
                            "valid": True,
                            "action_type": main.UIActionType.CLICK,
                        },
                    )(),
                    type(
                        "Action",
                        (),
                        {
                            "index": 2,
                            "valid": True,
                            "action_type": main.UIActionType.NOOP,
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
                "action_error_type": "ElementClickInterceptedException" if self._step_no == 1 else None,
                "action_error_message": "overlapped" if self._step_no == 1 else None,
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


def test_artifact_smoke_persists_db_rows_and_artifacts(
    monkeypatch,
    sample_target_file: Path,
    tmp_path: Path,
    capsys,
) -> None:
    monkeypatch.setattr(main, "GUIEnv", FakeEnv)
    run_config_path = tmp_path / "semantic_run.json"
    run_config_path.write_text(
        json.dumps(
            {
                "target_id": "demo_target",
                "variant": "ppo_semantic",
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
                    "enabled": True,
                    "provider": "rule_engine",
                    "mode": "on_stagnation_only",
                    "cooldown_steps": 8,
                    "timeout_ms": 5000,
                },
                "metadata": {"purpose": "artifact_smoke_test"},
            }
        ),
        encoding="utf-8",
    )

    db_path = tmp_path / "system.db"
    artifacts_root = tmp_path / "artifacts"
    main._artifact_smoke(
        sample_target_file,
        run_config_path,
        db_path=db_path,
        artifacts_root=artifacts_root,
        steps=3,
        window_size=3,
        no_new_state_steps=2,
        no_new_element_steps=2,
        repeated_ratio_threshold=0.2,
        failed_action_ratio_threshold=0.2,
        same_page_ratio_threshold=0.5,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"
    assert payload["summary"]["semantic_calls"] == 1
    assert Path(payload["summary_path"]).exists()
    assert Path(payload["manifest_path"]).exists()
    assert Path(payload["events_path"]).exists()

    database = Database(db_path)
    database.initialize()
    run_data_store = RunDataStore(database)
    run_id = payload["run_id"]
    assert len(run_data_store.list_states_for_run(run_id)) >= 3
    assert len(run_data_store.list_actions_for_run(run_id)) >= 2
    assert len(run_data_store.list_stagnation_events_for_run(run_id)) == 1
    assert len(run_data_store.list_semantic_calls_for_run(run_id)) == 1
    assert len(run_data_store.list_failures_for_run(run_id)) == 1
