"""Gymnasium environment for automated Web GUI exploration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from webgui_ppo_semantic_testing.config.loader import load_target_config
from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionableElement,
    DOMExtractionConfig,
    PageSnapshot,
    SemanticPlanResponse,
    TargetCreate,
)
from webgui_ppo_semantic_testing.core.action_executor import ActionExecutionResult, ActionExecutor
from webgui_ppo_semantic_testing.core.webdriver_manager import WebDriverManager, WebDriverSessionHandle
from webgui_ppo_semantic_testing.env.action_mapper import ActionMap, ActionMapper, ActionMapperConfig, MappedAction, UIActionType
from webgui_ppo_semantic_testing.env.reward_model import RewardModel, RewardOutcome
from webgui_ppo_semantic_testing.env.state_encoder import StateEncoder, StateEncoderConfig
from webgui_ppo_semantic_testing.extractors import DOMExtractor


@dataclass(frozen=True)
class GUIEnvConfig:
    max_episode_steps: int = 128
    max_click_actions: int = 32
    max_type_actions: int = 16
    max_observation_elements: int = 64
    explicit_wait_seconds: float = 10.0
    page_load_timeout_seconds: int = 30
    browser: str | None = None
    headless: bool | None = None
    remote_url: str | None = None


class GUIEnv(gym.Env):
    """Gymnasium environment that wraps browser automation and DOM extraction."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        target: TargetCreate | str,
        *,
        config: GUIEnvConfig | None = None,
        webdriver_manager: WebDriverManager | None = None,
        extractor: DOMExtractor | None = None,
        action_mapper: ActionMapper | None = None,
        state_encoder: StateEncoder | None = None,
        reward_model: RewardModel | None = None,
        action_executor: ActionExecutor | None = None,
    ):
        super().__init__()
        self.target = load_target_config(target) if isinstance(target, str) else target
        self.config = config or GUIEnvConfig()
        self.webdriver_manager = webdriver_manager or WebDriverManager()
        self.action_mapper = action_mapper or ActionMapper(
            ActionMapperConfig(
                max_click_actions=self.config.max_click_actions,
                max_type_actions=self.config.max_type_actions,
            )
        )
        self.state_encoder = state_encoder or StateEncoder(
            StateEncoderConfig(max_elements=self.config.max_observation_elements)
        )
        self.reward_model = reward_model or RewardModel()
        self.action_executor = action_executor or ActionExecutor()
        extraction_max_elements = max(
            self.config.max_observation_elements,
            self.config.max_click_actions + self.config.max_type_actions,
        )
        self.extractor = extractor or DOMExtractor(DOMExtractionConfig(max_elements=extraction_max_elements))

        self.action_space = gym.spaces.Discrete(self.action_mapper.config.total_actions)
        self.observation_space = self.state_encoder.observation_space()

        self._session: WebDriverSessionHandle | None = None
        self._snapshot: PageSnapshot | None = None
        self._action_map: ActionMap | None = None
        self._episode_no = 0
        self._step_no = 0
        self._last_reward = 0.0
        self._last_action_success = True
        self._previous_new_state = False

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.close()
        self._episode_no += 1
        self._step_no = 0
        self._last_reward = 0.0
        self._last_action_success = True
        self._previous_new_state = False

        session_config = self.webdriver_manager.build_session_config(
            self.target,
            browser=self.config.browser or None,
            headless=self.config.headless,
            explicit_wait_seconds=self.config.explicit_wait_seconds,
            page_load_timeout_seconds=self.config.page_load_timeout_seconds,
            remote_url=self.config.remote_url,
        )
        self._session = self.webdriver_manager.open_session(session_config)
        self._snapshot = self.extractor.extract(self._session.driver)
        self.reward_model.reset(self._snapshot)
        self._action_map = self.action_mapper.build(self._snapshot)

        observation = self._encode_observation()
        info = self._build_info(
            action=None,
            action_result=None,
            reward_outcome=None,
        )
        return observation, info

    def step(self, action: int):
        if self._session is None or self._snapshot is None or self._action_map is None:
            raise RuntimeError("environment must be reset before step()")

        mapped_action = self._action_map.get(int(action))
        previous_snapshot = self._snapshot
        action_result = self.action_executor.execute(self._session.driver, mapped_action)
        self._snapshot = self.extractor.extract(self._session.driver)
        self._action_map = self.action_mapper.build(self._snapshot)
        self._step_no += 1

        reward_outcome = self.reward_model.evaluate(
            previous_snapshot=previous_snapshot,
            current_snapshot=self._snapshot,
            action=mapped_action,
            action_result=action_result,
        )
        self._last_reward = reward_outcome.reward
        self._last_action_success = action_result.success
        self._previous_new_state = reward_outcome.new_state

        observation = self._encode_observation()
        terminated = False
        truncated = self._step_no >= self.config.max_episode_steps
        info = self._build_info(
            action=mapped_action,
            action_result=action_result,
            reward_outcome=reward_outcome,
        )
        return observation, reward_outcome.reward, terminated, truncated, info

    def close(self) -> None:
        if self._session is not None:
            self.webdriver_manager.close_session(self._session)
            self._session = None
        self._snapshot = None
        self._action_map = None

    def current_driver(self):
        if self._session is None:
            raise RuntimeError("environment has no active browser session")
        return self._session.driver

    def render(self):
        if self._snapshot is None:
            return None
        return self._snapshot.model_dump(mode="json")

    def action_masks(self) -> np.ndarray:
        if self._action_map is None:
            return np.zeros(self.action_space.n, dtype=np.int8)
        return self._action_map.mask.copy()

    def current_snapshot(self) -> PageSnapshot:
        if self._snapshot is None:
            raise RuntimeError("environment has no active snapshot")
        return self._snapshot

    def current_page_summary(self) -> PageSnapshot:
        return self.current_snapshot()

    def current_action_map(self) -> ActionMap:
        if self._action_map is None:
            raise RuntimeError("environment has no active action map")
        return self._action_map

    def current_candidates(self, top_n: int = 25) -> list[ActionableElement]:
        if top_n < 1:
            raise ValueError("top_n must be >= 1")

        snapshot = self.current_snapshot()
        action_map = self.current_action_map()
        seen: set[str] = set()
        candidates: list[ActionableElement] = []

        for action in action_map.actions:
            if not action.valid or action.element is None:
                continue
            if action.element.uid in seen:
                continue
            candidates.append(action.element)
            seen.add(action.element.uid)
            if len(candidates) >= top_n:
                return candidates

        for element in snapshot.actionable_elements:
            if element.uid in seen:
                continue
            candidates.append(element)
            seen.add(element.uid)
            if len(candidates) >= top_n:
                break
        return candidates

    def map_semantic_plan_to_action(self, plan: SemanticPlanResponse) -> int:
        action_map = self.current_action_map()

        for suggestion in plan.recommended_actions:
            normalized_action_type = self._normalize_semantic_action_type(suggestion.action_type)
            if normalized_action_type is None:
                continue
            for action in action_map.actions:
                if not action.valid or action.element is None:
                    continue
                if action.element.uid != suggestion.element_uid:
                    continue
                if action.action_type != normalized_action_type:
                    continue
                return action.index
        raise RuntimeError("semantic plan could not be mapped to the current action space")

    def _encode_observation(self) -> dict[str, np.ndarray]:
        assert self._snapshot is not None
        return self.state_encoder.encode(
            self._snapshot,
            step_no=self._step_no,
            max_steps=self.config.max_episode_steps,
            unique_state_count=self.reward_model.unique_state_count,
            last_reward=self._last_reward,
            last_action_success=self._last_action_success,
            previous_new_state=self._previous_new_state,
            action_mask=self.action_masks(),
        )

    def _build_info(
        self,
        *,
        action: MappedAction | None,
        action_result: ActionExecutionResult | None,
        reward_outcome: RewardOutcome | None,
    ) -> dict[str, Any]:
        snapshot = self._snapshot
        assert snapshot is not None
        return {
            "episode_no": self._episode_no,
            "step_no": self._step_no,
            "url": snapshot.url,
            "title": snapshot.title,
            "fingerprint": snapshot.fingerprint,
            "page_stats": snapshot.metadata.get("page_stats", {}) if isinstance(snapshot.metadata, dict) else {},
            "action": (
                {
                    **action.to_info(),
                    "latency_ms": action_result.latency_ms if action_result else None,
                }
                if action
                else None
            ),
            "action_success": action_result.success if action_result else None,
            "action_error_type": action_result.error_type if action_result else None,
            "action_error_message": action_result.error_message if action_result else None,
            "new_state": reward_outcome.new_state if reward_outcome else True,
            "new_element": reward_outcome.new_element if reward_outcome else False,
            "meaningful_transition": reward_outcome.meaningful_transition if reward_outcome else False,
            "valid_action_count": int(self.action_masks().sum()),
            "action_mask": self.action_masks(),
        }

    def _normalize_semantic_action_type(self, action_type: str) -> UIActionType | None:
        normalized = (action_type or "").strip().lower()
        if normalized in {"click", "tap", "press"}:
            return UIActionType.CLICK
        if normalized in {"type", "type_text", "input", "fill"}:
            return UIActionType.TYPE_TEXT
        if normalized == "scroll_down":
            return UIActionType.SCROLL_DOWN
        if normalized == "scroll_up":
            return UIActionType.SCROLL_UP
        if normalized == "back":
            return UIActionType.BACK
        if normalized == "refresh":
            return UIActionType.REFRESH
        if normalized == "noop":
            return UIActionType.NOOP
        return None
