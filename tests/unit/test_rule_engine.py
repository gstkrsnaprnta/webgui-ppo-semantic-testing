from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionableElement,
    Bounds,
    PageSnapshot,
    SemanticPlanRequest,
)
from webgui_ppo_semantic_testing.semantics import RuleBasedSemanticPlanner


def test_rule_engine_generates_login_recovery_plan() -> None:
    planner = RuleBasedSemanticPlanner()
    request = SemanticPlanRequest(
        page_summary=PageSnapshot(
            url="https://example.com/login",
            title="Login",
            fingerprint="fp-login",
            actionable_elements=[],
            metadata={"page_stats": {"buttons": 1, "inputs": 2}},
        ),
        stagnation_reason=["no_new_state_streak", "same_page_loop"],
        candidates=[
            ActionableElement(
                uid="email-input",
                tag="input",
                type="email",
                accessible_name="Email Address",
                placeholder="Email",
                clickable=True,
                bounds=Bounds(width=0.5, height=0.1),
            ),
            ActionableElement(
                uid="password-input",
                tag="input",
                type="password",
                accessible_name="Password",
                placeholder="Password",
                clickable=True,
                bounds=Bounds(width=0.5, height=0.1),
            ),
            ActionableElement(
                uid="login-button",
                tag="button",
                accessible_name="Log In",
                text="Log In",
                clickable=True,
                bounds=Bounds(width=0.3, height=0.1),
            ),
        ],
    )

    response = planner.plan(request)

    assert response.page_intent == "login"
    assert response.should_override_ppo is True
    assert {item.semantic_type for item in response.input_templates} == {"email", "password"}
    assert any(action.element_uid == "login-button" and action.action_type == "click" for action in response.recommended_actions)
    assert any(action.element_uid == "email-input" and action.action_type == "type_text" for action in response.recommended_actions)
