from __future__ import annotations

import json
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main


class FakeTrainer:
    def __init__(self, artifacts_dir: str | Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.closed = False

    @classmethod
    def for_web_target(cls, target, run_request, *, artifacts_dir, trainer_config, env_config=None):
        return cls(artifacts_dir)

    def train(self, *, total_timesteps: int, checkpoint_name: str):
        checkpoints_dir = self.artifacts_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoints_dir / f"{checkpoint_name}.zip"
        metadata_path = checkpoints_dir / f"{checkpoint_name}.json"
        checkpoint_path.write_text("placeholder", encoding="utf-8")
        metadata_path.write_text("{}", encoding="utf-8")
        return type(
            "Result",
            (),
            {
                "algorithm": "maskable_ppo",
                "checkpoint_path": str(checkpoint_path),
                "metadata_path": str(metadata_path),
                "total_timesteps": total_timesteps,
                "used_action_masking": True,
                "observation_dim": 16,
                "action_dim": 8,
                "seed": 42,
            },
        )()

    def load_checkpoint(self, checkpoint_path):
        return self

    def preview_action(self) -> dict[str, object]:
        return {
            "url": "https://example.com",
            "fingerprint": "fp-1",
            "action": 0,
            "valid_action_count": 4,
            "used_action_masking": True,
        }

    def close(self) -> None:
        self.closed = True


def test_ppo_smoke_emits_training_summary(
    monkeypatch,
    sample_target_file: Path,
    sample_run_file: Path,
    tmp_path: Path,
    capsys,
) -> None:
    monkeypatch.setattr("webgui_ppo_semantic_testing.agents.PPOTrainer", FakeTrainer)

    db_path = tmp_path / "system.db"
    artifacts_root = tmp_path / "artifacts"

    main._ppo_smoke(
        sample_target_file,
        sample_run_file,
        db_path=db_path,
        artifacts_root=artifacts_root,
        total_timesteps=32,
        checkpoint_name="ppo_smoke",
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"
    assert payload["algorithm"] == "maskable_ppo"
    assert payload["used_action_masking"] is True
    assert payload["preview"]["action"] == 0
