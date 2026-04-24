from __future__ import annotations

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
                            "to_info": lambda self: {"action_type": "click", "element_uid": "submit"},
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
            {"url": "https://example.com", "fingerprint": "fp-1", "valid_action_count": 1},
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
            1.0,
            False,
            False,
            {
                "step_no": self._step_no,
                "action": {"action_type": "click", "element_uid": "submit"},
                "new_state": True,
                "action_success": True,
                "fingerprint": f"fp-{self._step_no + 1}",
            },
        )

    def close(self):
        self.closed = True


def test_env_smoke_emits_summary(monkeypatch, sample_target_file: Path, capsys) -> None:
    monkeypatch.setattr(main, "GUIEnv", FakeEnv)

    main._env_smoke(
        sample_target_file,
        browser=None,
        headed=False,
        remote_url=None,
        max_episode_steps=4,
        steps=2,
    )

    output = capsys.readouterr().out
    assert '"initial_fingerprint": "fp-1"' in output
    assert '"action_type": "click"' in output
