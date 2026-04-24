"""Observation helpers for PPO policies."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def flatten_observation(space: gym.Space, observation: object) -> np.ndarray:
    """Flatten a structured Gymnasium observation into a float32 vector."""

    flattened = gym.spaces.flatten(space, observation)
    return np.asarray(flattened, dtype=np.float32)


class FlattenedObservationWrapper(gym.ObservationWrapper):
    """Flatten Dict observations so PPO can use a simple MLP policy."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.raw_observation_space = env.observation_space
        flatdim = gym.spaces.flatdim(self.raw_observation_space)
        self.observation_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(flatdim,),
            dtype=np.float32,
        )

    def observation(self, observation: object) -> np.ndarray:
        return flatten_observation(self.raw_observation_space, observation)

    def action_masks(self) -> np.ndarray:
        if not hasattr(self.env, "action_masks"):
            raise AttributeError("wrapped environment does not expose action_masks()")
        return np.asarray(self.env.action_masks(), dtype=bool)
