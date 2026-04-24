from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, PageSnapshot
from webgui_ppo_semantic_testing.core.action_executor import ActionExecutionResult
from webgui_ppo_semantic_testing.env.action_mapper import MappedAction, UIActionType
from webgui_ppo_semantic_testing.env.reward_model import RewardModel


def test_reward_model_rewards_new_state_and_new_element() -> None:
    initial = PageSnapshot(url="https://example.com", title="Example", fingerprint="fp-1", actionable_elements=[], metadata={})
    current = PageSnapshot(url="https://example.com/next", title="Next", fingerprint="fp-2", actionable_elements=[], metadata={})
    element = ActionableElement(uid="submit", tag="button", accessible_name="Continue", visible=True, enabled=True, clickable=True)
    action = MappedAction(index=0, action_type=UIActionType.CLICK, element=element, valid=True)
    result = ActionExecutionResult(success=True, action_type="click", element_uid="submit", latency_ms=10)
    model = RewardModel()
    model.reset(initial)

    outcome = model.evaluate(
        previous_snapshot=initial,
        current_snapshot=current,
        action=action,
        action_result=result,
    )

    assert outcome.new_state is True
    assert outcome.new_element is True
    assert outcome.meaningful_transition is True
    assert outcome.reward > 1.0


def test_reward_model_penalizes_repeated_failed_action() -> None:
    initial = PageSnapshot(url="https://example.com", title="Example", fingerprint="fp-1", actionable_elements=[], metadata={})
    action = MappedAction(index=0, action_type=UIActionType.NOOP, valid=False)
    result = ActionExecutionResult(success=False, action_type="noop", element_uid=None, latency_ms=1, noop=True)
    model = RewardModel()
    model.reset(initial)

    outcome = model.evaluate(
        previous_snapshot=initial,
        current_snapshot=initial,
        action=action,
        action_result=result,
    )

    assert outcome.repeated_state is True
    assert outcome.reward < 0.0
