from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np

from webgui_ppo_semantic_testing.agents import PPOTrainer, PPOTrainerConfig
from webgui_ppo_semantic_testing.contracts.schemas import PPOConfig


class TinyMaskedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Dict(
            {
                "global_features": gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32),
                "element_features": gym.spaces.Box(low=-1.0, high=1.0, shape=(2, 2), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Discrete(4)
        self._step_no = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step_no = 0
        return self._observation(), {"url": "https://example.com", "fingerprint": "fp-0"}

    def step(self, action):
        self._step_no += 1
        reward = 1.0 if int(action) == 0 else (-0.2 if int(action) == 1 else 0.1)
        truncated = self._step_no >= 4
        return self._observation(), reward, False, truncated, {"step_no": self._step_no}

    def action_masks(self) -> np.ndarray:
        return np.array([1, self._step_no % 2 == 0, 0, 1], dtype=np.int8)

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "global_features": np.array(
                [1.0, float(self._step_no) / 4.0, -0.5, 0.25],
                dtype=np.float32,
            ),
            "element_features": np.array(
                [
                    [1.0, 0.0],
                    [0.0, float(self._step_no) / 4.0],
                ],
                dtype=np.float32,
            ),
        }


def test_ppo_trainer_trains_saves_loads_and_predicts(tmp_path: Path) -> None:
    trainer = PPOTrainer(
        lambda: TinyMaskedEnv(),
        ppo_config=PPOConfig(
            use_action_mask=True,
            n_steps=32,
            batch_size=8,
            n_epochs=1,
        ),
        artifacts_dir=tmp_path,
        trainer_config=PPOTrainerConfig(total_timesteps=32),
        seed=7,
    )

    result = trainer.train(total_timesteps=32, checkpoint_name="smoke")

    assert Path(result.checkpoint_path).exists()
    assert Path(result.metadata_path).exists()
    assert result.total_timesteps == 32
    assert result.used_action_masking is True
    assert result.observation_dim == 8
    assert result.action_dim == 4

    loaded = PPOTrainer(
        lambda: TinyMaskedEnv(),
        ppo_config=PPOConfig(
            use_action_mask=True,
            n_steps=32,
            batch_size=8,
            n_epochs=1,
        ),
        artifacts_dir=tmp_path,
        trainer_config=PPOTrainerConfig(total_timesteps=32),
        seed=7,
    )
    loaded.load_checkpoint(result.checkpoint_path)
    preview = loaded.preview_action()
    env = TinyMaskedEnv()
    observation, _ = env.reset()
    action, meta = loaded.predict(
        observation,
        action_mask=np.array([1, 0, 0, 1], dtype=np.int8),
        deterministic=True,
    )

    assert preview["valid_action_count"] == 3
    assert preview["used_action_masking"] is True
    assert action in {0, 3}
    assert meta["used_action_masking"] is True
    loaded.close()


def test_ppo_trainer_falls_back_to_plain_ppo_when_mask_backend_missing(monkeypatch, tmp_path: Path) -> None:
    import webgui_ppo_semantic_testing.agents.ppo_trainer as trainer_module

    monkeypatch.setattr(trainer_module, "MaskablePPO", None)
    monkeypatch.setattr(trainer_module, "ActionMasker", None)

    trainer = trainer_module.PPOTrainer(
        lambda: TinyMaskedEnv(),
        ppo_config=PPOConfig(use_action_mask=True, n_steps=32, batch_size=8, n_epochs=1),
        artifacts_dir=tmp_path,
        trainer_config=trainer_module.PPOTrainerConfig(total_timesteps=32),
    )

    assert trainer._resolve_action_masking(requested=True) is False
