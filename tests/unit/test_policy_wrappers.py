from __future__ import annotations

import gymnasium as gym
import numpy as np

from webgui_ppo_semantic_testing.agents.policy_wrappers import (
    FlattenedObservationWrapper,
    flatten_observation,
)


class DictObservationEnv(gym.Env):
    def __init__(self) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Dict(
            {
                "global_features": gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
                "element_features": gym.spaces.Box(low=-1.0, high=1.0, shape=(2, 2), dtype=np.float32),
            }
        )
        self.action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._observation(), {}

    def step(self, action):
        return self._observation(), 0.0, False, True, {}

    def action_masks(self) -> np.ndarray:
        return np.array([1, 0, 1], dtype=np.int8)

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "global_features": np.array([0.25, -0.5], dtype=np.float32),
            "element_features": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float32),
        }


def test_flatten_observation_helper_matches_space_flatdim() -> None:
    env = DictObservationEnv()
    observation, _ = env.reset()

    flattened = flatten_observation(env.observation_space, observation)

    assert flattened.shape == (6,)
    assert flattened.dtype == np.float32


def test_flattened_observation_wrapper_flattens_and_preserves_action_masks() -> None:
    env = FlattenedObservationWrapper(DictObservationEnv())

    observation, _ = env.reset()

    assert observation.shape == (6,)
    assert env.observation_space.shape == (6,)
    assert env.action_masks().tolist() == [True, False, True]
