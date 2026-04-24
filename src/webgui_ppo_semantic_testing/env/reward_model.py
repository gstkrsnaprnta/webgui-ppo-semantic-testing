"""Prototype reward model for web exploration."""

from __future__ import annotations

from dataclasses import dataclass

from webgui_ppo_semantic_testing.contracts.schemas import PageSnapshot
from webgui_ppo_semantic_testing.core.action_executor import ActionExecutionResult
from webgui_ppo_semantic_testing.env.action_mapper import MappedAction, UIActionType


@dataclass(frozen=True)
class RewardConfig:
    new_state_reward: float = 1.0
    new_element_reward: float = 0.3
    meaningful_transition_reward: float = 0.5
    failed_action_penalty: float = -0.2
    repeated_state_penalty: float = -0.4
    step_penalty: float = -0.1


@dataclass(frozen=True)
class RewardOutcome:
    reward: float
    new_state: bool
    new_element: bool
    meaningful_transition: bool
    repeated_state: bool


class RewardModel:
    """Track exploration progress and compute the prototype reward signal."""

    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self._visited_fingerprints: set[str] = set()
        self._interacted_elements: set[str] = set()

    def reset(self, initial_snapshot: PageSnapshot) -> None:
        self._visited_fingerprints = {initial_snapshot.fingerprint}
        self._interacted_elements = set()

    @property
    def unique_state_count(self) -> int:
        return len(self._visited_fingerprints)

    def evaluate(
        self,
        *,
        previous_snapshot: PageSnapshot,
        current_snapshot: PageSnapshot,
        action: MappedAction,
        action_result: ActionExecutionResult,
    ) -> RewardOutcome:
        new_state = current_snapshot.fingerprint not in self._visited_fingerprints
        repeated_state = not new_state
        new_element = (
            action_result.success
            and action.element is not None
            and action.action_type in {UIActionType.CLICK, UIActionType.TYPE_TEXT}
            and action.element.uid not in self._interacted_elements
        )
        meaningful_transition = self._meaningful_transition(previous_snapshot, current_snapshot)

        reward = self.config.step_penalty
        if new_state:
            reward += self.config.new_state_reward
            self._visited_fingerprints.add(current_snapshot.fingerprint)
        else:
            reward += self.config.repeated_state_penalty

        if new_element:
            reward += self.config.new_element_reward
            if action.element is not None:
                self._interacted_elements.add(action.element.uid)

        if meaningful_transition:
            reward += self.config.meaningful_transition_reward

        if not action_result.success:
            reward += self.config.failed_action_penalty

        return RewardOutcome(
            reward=reward,
            new_state=new_state,
            new_element=new_element,
            meaningful_transition=meaningful_transition,
            repeated_state=repeated_state,
        )

    def _meaningful_transition(self, previous_snapshot: PageSnapshot, current_snapshot: PageSnapshot) -> bool:
        if previous_snapshot.url != current_snapshot.url:
            return True
        if previous_snapshot.title != current_snapshot.title:
            return True
        previous_stats = previous_snapshot.metadata.get("page_stats", {}) if isinstance(previous_snapshot.metadata, dict) else {}
        current_stats = current_snapshot.metadata.get("page_stats", {}) if isinstance(current_snapshot.metadata, dict) else {}
        for key in ("forms", "modals", "inputs", "buttons", "links"):
            if previous_stats.get(key) != current_stats.get(key):
                return True
        return False
