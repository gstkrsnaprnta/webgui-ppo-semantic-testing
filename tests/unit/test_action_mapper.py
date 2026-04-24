from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, PageSnapshot
from webgui_ppo_semantic_testing.env.action_mapper import ActionMapper, ActionMapperConfig, UIActionType


def test_action_mapper_builds_fixed_size_action_map() -> None:
    snapshot = PageSnapshot(
        url="https://example.com/login",
        title="Login",
        fingerprint="fp-1",
        actionable_elements=[
            ActionableElement(
                uid="email",
                tag="input",
                type="email",
                role="textbox",
                accessible_name="Email Address",
                placeholder="you@example.com",
                visible=True,
                enabled=True,
                clickable=True,
                dom_path="html > body > form > input:nth-of-type(1)",
            ),
            ActionableElement(
                uid="submit",
                tag="button",
                accessible_name="Sign In",
                text="Sign In",
                visible=True,
                enabled=True,
                clickable=True,
                dom_path="html > body > form > button:nth-of-type(1)",
            ),
        ],
        metadata={},
    )
    mapper = ActionMapper(ActionMapperConfig(max_click_actions=2, max_type_actions=1))

    action_map = mapper.build(snapshot)

    assert len(action_map.actions) == 2 + 1 + 5
    assert action_map.mask.sum() == 2 + 1 + 5
    assert action_map.actions[0].action_type == UIActionType.CLICK
    assert action_map.actions[0].element.uid == "email"
    assert action_map.actions[2].action_type == UIActionType.TYPE_TEXT
    assert action_map.actions[2].value == "tester@example.com"


def test_action_mapper_fills_invalid_slots_with_noop() -> None:
    snapshot = PageSnapshot(
        url="https://example.com",
        title="Example",
        fingerprint="fp-2",
        actionable_elements=[],
        metadata={},
    )
    mapper = ActionMapper(ActionMapperConfig(max_click_actions=1, max_type_actions=1))

    action_map = mapper.build(snapshot)

    assert action_map.actions[0].valid is False
    assert action_map.actions[1].valid is False
    assert action_map.actions[-1].action_type == UIActionType.NOOP
