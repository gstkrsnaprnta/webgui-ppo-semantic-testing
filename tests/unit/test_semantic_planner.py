from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionableElement,
    Bounds,
    PageSnapshot,
    SemanticConfig,
    SemanticProvider,
)
from webgui_ppo_semantic_testing.semantics import SemanticAssistant


def test_semantic_assistant_sanitizes_request_and_limits_candidates() -> None:
    assistant = SemanticAssistant(SemanticConfig(enabled=True, provider=SemanticProvider.RULE_ENGINE))
    page = PageSnapshot(
        url="https://example.com/login?token=secret",
        title="Login tester@example.com",
        fingerprint="fp-login",
        actionable_elements=[
            ActionableElement(
                uid=f"el-{index}",
                tag="input",
                type="email",
                accessible_name="Email Address tester@example.com",
                placeholder="email@example.com",
                data_attributes={"testid": "email-input", "secret": "drop-me"},
                clickable=True,
                bounds=Bounds(width=0.5, height=0.1),
            )
            for index in range(30)
        ],
        metadata={"page_stats": {"inputs": 30}, "raw_dom": "<secret>"},
    )

    request = assistant.build_request(
        page_summary=page,
        candidates=page.actionable_elements,
        stagnation_reason=["no_new_state_streak"],
    )

    assert len(request.candidates) == 25
    assert request.page_summary.url == "https://example.com/login"
    assert request.page_summary.title == "Login <email>"
    assert request.candidates[0].accessible_name == "Email Address <email>"
    assert request.candidates[0].placeholder == "<email>"
    assert request.candidates[0].data_attributes == {"testid": "email-input"}
    assert request.page_summary.metadata == {"page_stats": {"inputs": 30}}


def test_semantic_assistant_falls_back_to_rule_engine_for_openai_provider() -> None:
    assistant = SemanticAssistant(SemanticConfig(enabled=True, provider=SemanticProvider.OPENAI))
    page = PageSnapshot(
        url="https://example.com/search",
        title="Search",
        fingerprint="fp-search",
        actionable_elements=[
            ActionableElement(
                uid="search-box",
                tag="input",
                type="search",
                accessible_name="Search",
                placeholder="Search",
                clickable=True,
                bounds=Bounds(width=0.5, height=0.1),
            ),
            ActionableElement(
                uid="search-button",
                tag="button",
                accessible_name="Search",
                text="Search",
                clickable=True,
                bounds=Bounds(width=0.3, height=0.1),
            ),
        ],
        metadata={"page_stats": {"inputs": 1, "buttons": 1}},
    )

    response = assistant.plan(
        page_summary=page,
        candidates=page.actionable_elements,
        stagnation_reason=["same_page_loop"],
    )

    assert response.page_intent == "search"
    assert response.should_override_ppo is True
    assert any(item.action_type == "click" for item in response.recommended_actions)
