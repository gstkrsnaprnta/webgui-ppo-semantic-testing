from __future__ import annotations

import json
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main
from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, Bounds, PageSnapshot


class FakeEnv:
    def __init__(self, target, *, config):
        self.closed = False
        self._step_no = 0
        self._snapshot = PageSnapshot(
            url="https://example.com/login",
            title="Login",
            fingerprint="fp-login",
            scroll_y=0.0,
            metadata={"page_stats": {"inputs": 2, "buttons": 1}},
            actionable_elements=[
                ActionableElement(
                    uid="email-input",
                    tag="input",
                    type="email",
                    accessible_name="Email",
                    name_attr="email",
                    id_attr="email",
                    placeholder="Email",
                    visible=True,
                    enabled=True,
                    clickable=True,
                    required=True,
                    bounds=Bounds(width=0.5, height=0.1),
                    dom_depth=1,
                    dom_path="#email",
                    data_attributes={"testid": "email-input"},
                ),
                ActionableElement(
                    uid="login-button",
                    tag="button",
                    accessible_name="Log In",
                    text="Log In",
                    id_attr="login",
                    visible=True,
                    enabled=True,
                    clickable=True,
                    bounds=Bounds(y=0.2, width=0.3, height=0.1),
                    dom_depth=1,
                    dom_path="#login",
                    data_attributes={"testid": "login-button"},
                ),
            ],
        )
        self._action_map = type(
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
                            "action_type": main.UIActionType.TYPE_TEXT,
                            "element": self._snapshot.actionable_elements[0],
                        },
                    )(),
                    type(
                        "Action",
                        (),
                        {
                            "index": 1,
                            "valid": True,
                            "action_type": main.UIActionType.CLICK,
                            "element": self._snapshot.actionable_elements[1],
                        },
                    )(),
                ]
            },
        )()

    def reset(self):
        return (
            {
                "global_features": type("Array", (), {"shape": (16,)})(),
                "element_features": type("Array", (), {"shape": (64, 20)})(),
            },
            {"url": self._snapshot.url, "fingerprint": self._snapshot.fingerprint, "valid_action_count": 2},
        )

    def current_action_map(self):
        return self._action_map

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
                "step_no": self._step_no,
                "url": self._snapshot.url,
                "action": {"action_type": "click", "element_uid": "login-button"},
                "new_state": False,
                "new_element": False,
                "action_success": False,
                "fingerprint": "fp-repeat",
            },
        )

    def current_page_summary(self):
        return self._snapshot

    def current_candidates(self, top_n=25):
        return self._snapshot.actionable_elements[:top_n]

    def map_semantic_plan_to_action(self, plan):
        return 1

    def close(self):
        self.closed = True


def test_semantic_smoke_emits_plan_when_stagnation_detected(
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
                "metadata": {"purpose": "semantic_smoke_test"},
            }
        ),
        encoding="utf-8",
    )

    main._semantic_smoke(
        sample_target_file,
        run_config_path,
        steps=4,
        window_size=4,
        no_new_state_steps=2,
        no_new_element_steps=2,
        repeated_ratio_threshold=0.25,
        failed_action_ratio_threshold=0.25,
        same_page_ratio_threshold=0.5,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["final_stagnation_state"]["is_stagnant"] is True
    assert payload["semantic_plan"]["page_intent"] == "login"
    assert payload["mapped_action_index"] == 1
