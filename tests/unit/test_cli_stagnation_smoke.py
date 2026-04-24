from __future__ import annotations

import json
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main


class FakeEnv:
    def __init__(self, target, *, config):
        self.closed = False
        self._step_no = 0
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
                            "action_type": main.UIActionType.CLICK,
                        },
                    )()
                ]
            },
        )()

    def reset(self):
        return (
            {
                "global_features": type("Array", (), {"shape": (16,)})(),
                "element_features": type("Array", (), {"shape": (64, 20)})(),
            },
            {"url": "https://example.com/login", "fingerprint": "fp-0", "valid_action_count": 1},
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
                "url": "https://example.com/login",
                "action": {"action_type": "click", "element_uid": "submit"},
                "new_state": False,
                "new_element": False,
                "action_success": False,
                "fingerprint": "fp-repeat",
            },
        )

    def close(self):
        self.closed = True


def test_stagnation_smoke_emits_detector_state(monkeypatch, sample_target_file: Path, capsys) -> None:
    monkeypatch.setattr(main, "GUIEnv", FakeEnv)

    main._stagnation_smoke(
        sample_target_file,
        browser=None,
        headed=False,
        remote_url=None,
        max_episode_steps=6,
        steps=4,
        window_size=4,
        no_new_state_steps=2,
        no_new_element_steps=2,
        repeated_ratio_threshold=0.25,
        failed_action_ratio_threshold=0.25,
        same_page_ratio_threshold=0.5,
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["final_state"]["is_stagnant"] is True
    assert "high_fail_ratio" in payload["final_state"]["reason_codes"]
    assert payload["steps"][-1]["stagnation"]["suggested_mode"] == "semantic_recovery"
