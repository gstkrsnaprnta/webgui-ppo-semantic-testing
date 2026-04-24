"""Encode page snapshots into fixed-size numerical observations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, PageSnapshot


@dataclass(frozen=True)
class StateEncoderConfig:
    max_elements: int = 64
    global_feature_dim: int = 16
    element_feature_dim: int = 20


class StateEncoder:
    """Transform normalized page snapshots into fixed-size observation tensors."""

    def __init__(self, config: StateEncoderConfig | None = None):
        self.config = config or StateEncoderConfig()

    def observation_space(self) -> gym.spaces.Dict:
        return gym.spaces.Dict(
            {
                "global_features": gym.spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.config.global_feature_dim,),
                    dtype=np.float32,
                ),
                "element_features": gym.spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.config.max_elements, self.config.element_feature_dim),
                    dtype=np.float32,
                ),
            }
        )

    def encode(
        self,
        snapshot: PageSnapshot,
        *,
        step_no: int,
        max_steps: int,
        unique_state_count: int,
        last_reward: float,
        last_action_success: bool,
        previous_new_state: bool,
        action_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Encode the page snapshot into fixed-size global and element tensors."""

        page_stats = snapshot.metadata.get("page_stats", {}) if isinstance(snapshot.metadata, dict) else {}
        valid_action_fraction = float(action_mask.sum()) / float(max(len(action_mask), 1))
        global_features = np.array(
            [
                self._hash_to_unit(snapshot.url),
                self._hash_to_unit(snapshot.title),
                self._hash_to_unit(snapshot.fingerprint),
                self._clip(snapshot.scroll_y),
                self._count_feature(page_stats.get("buttons", 0), 50.0),
                self._count_feature(page_stats.get("inputs", 0), 50.0),
                self._count_feature(page_stats.get("links", 0), 50.0),
                self._count_feature(page_stats.get("forms", 0), 20.0),
                self._count_feature(page_stats.get("modals", 0), 10.0),
                self._count_feature(len(snapshot.actionable_elements), self.config.max_elements),
                self._clip(step_no / float(max(max_steps, 1))),
                self._clip(unique_state_count / float(max(max_steps, 1))),
                self._clip(valid_action_fraction),
                np.float32(np.tanh(last_reward / 5.0)),
                np.float32(1.0 if last_action_success else 0.0),
                np.float32(1.0 if previous_new_state else 0.0),
            ],
            dtype=np.float32,
        )

        element_features = np.zeros(
            (self.config.max_elements, self.config.element_feature_dim),
            dtype=np.float32,
        )
        for index, element in enumerate(snapshot.actionable_elements[: self.config.max_elements]):
            element_features[index] = self._encode_element(element)

        return {
            "global_features": global_features,
            "element_features": element_features,
        }

    def _encode_element(self, element: ActionableElement) -> np.ndarray:
        data_key = next(iter(sorted(element.data_attributes.keys())), "")
        features = np.array(
            [
                self._hash_to_unit(element.tag),
                self._hash_to_unit(element.type or ""),
                self._hash_to_unit(element.role or ""),
                self._hash_to_unit(element.accessible_name or ""),
                self._hash_to_unit(element.text or ""),
                self._hash_to_unit(element.name_attr or ""),
                self._hash_to_unit(element.id_attr or ""),
                self._hash_to_unit(element.placeholder or ""),
                self._hash_to_unit(element.href or ""),
                np.float32(1.0 if element.visible else 0.0),
                np.float32(1.0 if element.enabled else 0.0),
                np.float32(1.0 if element.clickable else 0.0),
                np.float32(1.0 if element.checked else 0.0),
                np.float32(1.0 if element.required else 0.0),
                self._clip(element.bounds.x),
                self._clip(element.bounds.y),
                self._clip(element.bounds.width),
                self._clip(element.bounds.height),
                self._count_feature(element.dom_depth, 20.0),
                self._hash_to_unit(data_key),
            ],
            dtype=np.float32,
        )
        return features

    def _hash_to_unit(self, value: str) -> np.float32:
        if not value:
            return np.float32(0.0)
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        integer = int(digest[:12], 16)
        max_integer = float(16**12 - 1)
        normalized = (integer / max_integer) * 2.0 - 1.0
        return np.float32(normalized)

    def _count_feature(self, value: Any, scale: float) -> np.float32:
        return self._clip(float(value) / float(max(scale, 1.0)))

    def _clip(self, value: float) -> np.float32:
        return np.float32(max(-1.0, min(1.0, float(value))))
