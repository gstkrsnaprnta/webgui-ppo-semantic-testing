"""Rule-based semantic recovery planner for the research prototype."""

from __future__ import annotations

import re
from dataclasses import dataclass

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionSuggestion,
    ActionableElement,
    InputTemplate,
    SemanticPlanRequest,
    SemanticPlanResponse,
)


LOGIN_PATTERNS = (r"\blog[\s_-]?in\b", r"\bsign[\s_-]?in\b", r"\bpassword\b", r"\busername\b", r"\bemail\b")
SEARCH_PATTERNS = (r"\bsearch\b", r"\bfind\b", r"\bquery\b")
CHECKOUT_PATTERNS = (r"\bcheckout\b", r"\bbuy\b", r"\bplace order\b", r"\bpayment\b", r"\bcart\b")
SETTINGS_PATTERNS = (r"\bsettings?\b", r"\bpreferences?\b", r"\bprofile\b", r"\baccount\b")
PRIMARY_CTA_PATTERNS = (r"\bcontinue\b", r"\bsubmit\b", r"\bnext\b", r"\bsave\b", r"\bapply\b", r"\bok\b")
CLOSE_PATTERNS = (r"\bclose\b", r"\bdismiss\b", r"\bcancel\b", r"\bx\b")


@dataclass(frozen=True)
class RuleEngineConfig:
    max_recommended_actions: int = 5
    max_input_templates: int = 8


class RuleBasedSemanticPlanner:
    """Infer page intent and recovery actions from sanitized DOM candidates."""

    def __init__(self, config: RuleEngineConfig | None = None):
        self.config = config or RuleEngineConfig()

    def plan(self, request: SemanticPlanRequest) -> SemanticPlanResponse:
        elements = request.candidates or request.page_summary.actionable_elements
        page_intent = self._infer_page_intent(request, elements)

        suggestions: list[ActionSuggestion] = []
        input_templates: list[InputTemplate] = []
        seen_actions: set[tuple[str, str]] = set()
        seen_templates: set[str] = set()

        for element in elements:
            template = self._infer_input_template(element, page_intent)
            if template is not None and template.element_uid not in seen_templates:
                input_templates.append(template)
                seen_templates.add(template.element_uid)
                suggestion = ActionSuggestion(
                    element_uid=template.element_uid,
                    action_type="type_text",
                    confidence=self._input_confidence(template.semantic_type, page_intent),
                    reason=f"Input field matches semantic type '{template.semantic_type}'",
                )
                action_key = (suggestion.element_uid, suggestion.action_type)
                if action_key not in seen_actions:
                    suggestions.append(suggestion)
                    seen_actions.add(action_key)

        click_target = self._pick_click_target(elements, page_intent, request.stagnation_reason)
        if click_target is not None:
            action_key = (click_target.uid, "click")
            if action_key not in seen_actions:
                suggestions.append(
                    ActionSuggestion(
                        element_uid=click_target.uid,
                        action_type="click",
                        confidence=self._click_confidence(click_target, page_intent),
                        reason=self._click_reason(click_target, page_intent, request.stagnation_reason),
                    )
                )
                seen_actions.add(action_key)

        suggestions = sorted(suggestions, key=lambda item: item.confidence, reverse=True)
        should_override = bool(suggestions) and (page_intent != "unknown" or bool(request.stagnation_reason))

        return SemanticPlanResponse(
            page_intent=page_intent,
            recommended_actions=suggestions[: self.config.max_recommended_actions],
            input_templates=input_templates[: self.config.max_input_templates],
            should_override_ppo=should_override,
        )

    def _infer_page_intent(self, request: SemanticPlanRequest, elements: list[ActionableElement]) -> str:
        haystack = " ".join(
            part
            for part in [
                request.page_summary.url,
                request.page_summary.title or "",
                " ".join(request.stagnation_reason),
                " ".join(self._element_tokens(element) for element in elements),
            ]
            if part
        ).lower()

        if self._matches_any(haystack, LOGIN_PATTERNS):
            return "login"
        if self._matches_any(haystack, SEARCH_PATTERNS):
            return "search"
        if self._matches_any(haystack, CHECKOUT_PATTERNS):
            return "checkout"
        if self._matches_any(haystack, SETTINGS_PATTERNS):
            return "settings"
        return "unknown"

    def _infer_input_template(self, element: ActionableElement, page_intent: str) -> InputTemplate | None:
        if element.tag not in {"input", "textarea"}:
            return None
        if element.type in {"hidden", "submit", "button", "reset", "checkbox", "radio", "file"}:
            return None

        label = self._element_tokens(element)
        semantic_type, value = self._infer_semantic_type_and_value(label, element.type or "", page_intent)
        if semantic_type is None or value is None:
            return None

        return InputTemplate(
            element_uid=element.uid,
            semantic_type=semantic_type,
            value=value,
        )

    def _pick_click_target(
        self,
        elements: list[ActionableElement],
        page_intent: str,
        stagnation_reason: list[str],
    ) -> ActionableElement | None:
        ranked = sorted(
            (element for element in elements if element.visible and element.enabled and element.clickable),
            key=lambda element: self._click_score(element, page_intent, stagnation_reason),
            reverse=True,
        )
        if not ranked:
            return None
        best = ranked[0]
        if self._click_score(best, page_intent, stagnation_reason) <= 0:
            return None
        return best

    def _click_score(self, element: ActionableElement, page_intent: str, stagnation_reason: list[str]) -> float:
        label = self._element_tokens(element)
        score = 0.0

        # Keep a lightweight fallback preference even for unknown pages so the
        # semantic assistant can still suggest a reasonable exploratory click.
        if element.clickable and element.visible and element.enabled:
            score += 0.1
        if element.tag == "button":
            score += 0.2
        elif element.tag == "a":
            score += 0.1
        if element.href and element.href.startswith("/"):
            score += 0.1
        if element.accessible_name and 2 <= len(element.accessible_name) <= 32:
            score += 0.05

        if page_intent == "login":
            if self._matches_any(label, (r"\blog[\s_-]?in\b", r"\bsign[\s_-]?in\b", r"\bcontinue\b", r"\bsubmit\b")):
                score += 1.0
        elif page_intent == "search":
            if self._matches_any(label, (r"\bsearch\b", r"\bfind\b", r"\bgo\b", r"\bsubmit\b")):
                score += 1.0
        elif page_intent == "checkout":
            if self._matches_any(label, (r"\bcheckout\b", r"\bcontinue\b", r"\bbuy\b", r"\bplace order\b")):
                score += 1.0
        elif page_intent == "settings":
            if self._matches_any(label, (r"\bsave\b", r"\bapply\b", r"\bupdate\b")):
                score += 1.0

        if self._matches_any(label, PRIMARY_CTA_PATTERNS):
            score += 0.4
        if self._matches_any(label, CLOSE_PATTERNS) and "same_page_loop" in stagnation_reason:
            score += 0.5
        if any(key.startswith("test") or key.endswith("id") for key in element.data_attributes):
            score += 0.1
        return score

    def _click_confidence(self, element: ActionableElement, page_intent: str) -> float:
        base = 0.68 if page_intent == "unknown" else 0.85
        if element.tag == "button":
            base += 0.05
        return min(0.98, round(base, 2))

    def _click_reason(self, element: ActionableElement, page_intent: str, stagnation_reason: list[str]) -> str:
        label = element.accessible_name or element.text or element.uid
        if "same_page_loop" in stagnation_reason and self._matches_any(self._element_tokens(element), CLOSE_PATTERNS):
            return f"Close-like control '{label}' may break the current page loop"
        if page_intent != "unknown":
            return f"Primary {page_intent} control matches '{label}'"
        return f"Clickable control '{label}' looks like the most promising next action"

    def _input_confidence(self, semantic_type: str, page_intent: str) -> float:
        base = 0.72
        if semantic_type in {"email", "password", "search"}:
            base += 0.15
        if page_intent in {"login", "search"}:
            base += 0.05
        return min(0.97, round(base, 2))

    def _infer_semantic_type_and_value(
        self,
        label: str,
        element_type: str,
        page_intent: str,
    ) -> tuple[str | None, str | None]:
        normalized_type = (element_type or "").lower()
        if "email" in label or normalized_type == "email":
            return "email", "tester@example.com"
        if "password" in label or normalized_type == "password":
            return "password", "Test123!Aa"
        if "search" in label or normalized_type == "search" or page_intent == "search":
            return "search", "semantic smoke test"
        if "username" in label or ("user" in label and page_intent == "login"):
            return "username", "testuser"
        if "phone" in label or normalized_type == "tel":
            return "phone", "081234567890"
        if "url" in label or normalized_type == "url":
            return "url", "https://example.com"
        if "name" in label:
            return "name", "Test User"
        if "city" in label:
            return "city", "Makassar"
        if "address" in label:
            return "address", "Jalan Test 123"
        if "zip" in label or "postal" in label:
            return "postal_code", "90111"
        if normalized_type == "number":
            return "number", "1"
        return None, None

    def _element_tokens(self, element: ActionableElement) -> str:
        parts = [
            element.tag,
            element.type or "",
            element.role or "",
            element.accessible_name or "",
            element.text or "",
            element.placeholder or "",
            element.name_attr or "",
            element.id_attr or "",
            element.href or "",
            " ".join(f"{key} {value}" for key, value in sorted(element.data_attributes.items())),
        ]
        return " ".join(part for part in parts if part).lower()

    def _matches_any(self, text: str, patterns: tuple[str, ...]) -> bool:
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)
