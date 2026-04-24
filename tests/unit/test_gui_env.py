from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionSuggestion,
    ActionableElement,
    BrowserSession,
    Bounds,
    PageSnapshot,
    SemanticPlanResponse,
    TargetCreate,
)
from webgui_ppo_semantic_testing.env.action_mapper import ActionMap, MappedAction, UIActionType
from webgui_ppo_semantic_testing.env.gui_env import GUIEnv, GUIEnvConfig


@dataclass
class FakeHandle:
    driver: object
    metadata: BrowserSession


class FakeWebDriverManager:
    def __init__(self) -> None:
        self.closed = False

    def build_session_config(self, target, **kwargs):
        return {"target_id": target.id, **kwargs}

    def open_session(self, session_config):
        return FakeHandle(
            driver=object(),
            metadata=BrowserSession(
                target_id=session_config["target_id"],
                session_id="session-1",
                browser="chrome",
                headless=True,
                start_url="https://example.com",
                current_url="https://example.com",
                title="Example",
            ),
        )

    def close_session(self, session) -> None:
        self.closed = True


class FakeExtractor:
    def __init__(self) -> None:
        self.calls = 0

    def extract(self, driver):
        self.calls += 1
        if self.calls == 1:
            return PageSnapshot(
                url="https://example.com",
                title="Example",
                fingerprint="fp-1",
                actionable_elements=[
                    ActionableElement(
                        uid="primary-button",
                        tag="button",
                        accessible_name="Continue",
                        text="Continue",
                        clickable=True,
                        bounds=Bounds(width=0.3, height=0.1),
                    )
                ],
                metadata={"page_stats": {"buttons": 1, "inputs": 0, "links": 0, "forms": 0, "modals": 0}},
            )
        return PageSnapshot(
            url="https://example.com/next",
            title="Next",
            fingerprint="fp-2",
            actionable_elements=[
                ActionableElement(
                    uid="next-button",
                    tag="button",
                    accessible_name="Submit",
                    text="Submit",
                    clickable=True,
                    bounds=Bounds(width=0.3, height=0.1),
                )
            ],
            metadata={"page_stats": {"buttons": 0, "inputs": 0, "links": 0, "forms": 0, "modals": 0}},
        )


class FakeActionExecutor:
    def execute(self, driver, action):
        from webgui_ppo_semantic_testing.core.action_executor import ActionExecutionResult

        return ActionExecutionResult(
            success=action.valid,
            action_type=action.action_type.value,
            element_uid=action.element.uid if action.element else None,
            latency_ms=5,
            noop=not action.valid,
        )


def test_gui_env_reset_and_step_produce_valid_observation_and_info() -> None:
    target = TargetCreate(id="demo_target", name="Demo Target", base_url="https://example.com")
    env = GUIEnv(
        target,
        config=GUIEnvConfig(max_episode_steps=4, max_click_actions=1, max_type_actions=0, max_observation_elements=2),
        webdriver_manager=FakeWebDriverManager(),
        extractor=FakeExtractor(),
        action_executor=FakeActionExecutor(),
    )

    observation, info = env.reset()
    action_index = int(np.where(env.action_masks() == 1)[0][0])
    next_observation, reward, terminated, truncated, step_info = env.step(action_index)

    assert observation["global_features"].shape == (16,)
    assert next_observation["element_features"].shape == (2, 20)
    assert info["fingerprint"] == "fp-1"
    assert step_info["fingerprint"] == "fp-2"
    assert reward > 0.0
    assert terminated is False
    assert truncated is False
    env.close()


def test_gui_env_exposes_candidates_and_maps_semantic_plan_to_action() -> None:
    target = TargetCreate(id="demo_target", name="Demo Target", base_url="https://example.com")
    env = GUIEnv(
        target,
        config=GUIEnvConfig(max_episode_steps=4, max_click_actions=2, max_type_actions=1, max_observation_elements=2),
        webdriver_manager=FakeWebDriverManager(),
        extractor=FakeExtractor(),
        action_executor=FakeActionExecutor(),
    )

    observation, info = env.reset()
    action_map = ActionMap(
        actions=(
            MappedAction(
                index=0,
                action_type=UIActionType.CLICK,
                element=env.current_snapshot().actionable_elements[0] if env.current_snapshot().actionable_elements else None,
                description="click:first",
                valid=bool(env.current_snapshot().actionable_elements),
            ),
            MappedAction(index=1, action_type=UIActionType.NOOP, description="invalid", valid=False),
            MappedAction(index=2, action_type=UIActionType.NOOP, description="invalid", valid=False),
            MappedAction(index=3, action_type=UIActionType.SCROLL_DOWN, description="scroll_down", valid=True),
            MappedAction(index=4, action_type=UIActionType.SCROLL_UP, description="scroll_up", valid=True),
            MappedAction(index=5, action_type=UIActionType.BACK, description="back", valid=True),
            MappedAction(index=6, action_type=UIActionType.REFRESH, description="refresh", valid=True),
            MappedAction(index=7, action_type=UIActionType.NOOP, description="noop", valid=True),
        ),
        mask=np.array([1, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8),
    )
    env._action_map = action_map

    if env.current_snapshot().actionable_elements:
        plan = SemanticPlanResponse(
            page_intent="unknown",
            recommended_actions=[
                ActionSuggestion(
                    element_uid=env.current_snapshot().actionable_elements[0].uid,
                    action_type="click",
                    confidence=0.9,
                    reason="test",
                )
            ],
            input_templates=[],
            should_override_ppo=True,
        )
        assert env.current_candidates(top_n=1)[0].uid == env.current_snapshot().actionable_elements[0].uid
        assert env.map_semantic_plan_to_action(plan) == 0
    env.close()
