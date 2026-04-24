"""Semantic assistant orchestration and request sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

from webgui_ppo_semantic_testing.contracts.schemas import (
    ActionableElement,
    PageSnapshot,
    SemanticConfig,
    SemanticPlanRequest,
    SemanticPlanResponse,
    SemanticProvider,
)

from .rule_engine import RuleBasedSemanticPlanner


class SemanticPlanningError(RuntimeError):
    """Raised when semantic planning cannot be completed."""


@dataclass(frozen=True)
class SemanticSanitizationConfig:
    top_n_candidates: int = 25
    max_text_length: int = 120
    max_data_attributes: int = 8
    allowed_data_attribute_fragments: tuple[str, ...] = (
        "test",
        "qa",
        "cy",
        "role",
        "action",
        "target",
        "state",
        "variant",
        "name",
        "id",
    )
    retained_metadata_keys: tuple[str, ...] = ("page_stats",)


class SemanticPlannerBackend(Protocol):
    def plan(self, request: SemanticPlanRequest) -> SemanticPlanResponse:
        ...


class OpenAISemanticPlanner:
    """Optional provider placeholder that can later host Structured Outputs."""

    def plan(self, request: SemanticPlanRequest) -> SemanticPlanResponse:
        raise SemanticPlanningError(
            "OpenAI semantic provider is not enabled in this prototype build; falling back to rule_engine"
        )


class SemanticAssistant:
    """Sanitize page context and dispatch semantic recovery planning."""

    def __init__(
        self,
        semantic_config: SemanticConfig,
        *,
        rule_engine: RuleBasedSemanticPlanner | None = None,
        openai_provider: SemanticPlannerBackend | None = None,
        sanitization_config: SemanticSanitizationConfig | None = None,
    ):
        self.semantic_config = semantic_config
        self.rule_engine = rule_engine or RuleBasedSemanticPlanner()
        self.openai_provider = openai_provider or OpenAISemanticPlanner()
        self.sanitization_config = sanitization_config or SemanticSanitizationConfig()

    def build_request(
        self,
        *,
        page_summary: PageSnapshot,
        candidates: list[ActionableElement] | None = None,
        stagnation_reason: list[str] | None = None,
    ) -> SemanticPlanRequest:
        selected_candidates = (candidates or page_summary.actionable_elements)[: self.sanitization_config.top_n_candidates]
        sanitized_candidates = [self._sanitize_element(element) for element in selected_candidates]
        sanitized_page_summary = PageSnapshot(
            url=self._sanitize_url(page_summary.url),
            title=self._sanitize_text(page_summary.title or ""),
            fingerprint=page_summary.fingerprint,
            scroll_y=page_summary.scroll_y,
            actionable_elements=sanitized_candidates,
            metadata=self._sanitize_metadata(page_summary.metadata),
        )
        return SemanticPlanRequest(
            page_summary=sanitized_page_summary,
            stagnation_reason=list(stagnation_reason or []),
            candidates=sanitized_candidates,
        )

    def plan(
        self,
        *,
        page_summary: PageSnapshot,
        candidates: list[ActionableElement] | None = None,
        stagnation_reason: list[str] | None = None,
    ) -> SemanticPlanResponse:
        if not self.semantic_config.enabled:
            return SemanticPlanResponse(page_intent="unknown", recommended_actions=[], input_templates=[], should_override_ppo=False)

        request = self.build_request(
            page_summary=page_summary,
            candidates=candidates,
            stagnation_reason=stagnation_reason,
        )
        return self.plan_request(request)

    def plan_request(self, request: SemanticPlanRequest) -> SemanticPlanResponse:
        if not self.semantic_config.enabled:
            return SemanticPlanResponse(page_intent="unknown", recommended_actions=[], input_templates=[], should_override_ppo=False)

        if self.semantic_config.provider == SemanticProvider.OPENAI:
            try:
                return self.openai_provider.plan(request)
            except SemanticPlanningError:
                return self.rule_engine.plan(request)
        return self.rule_engine.plan(request)

    def _sanitize_element(self, element: ActionableElement) -> ActionableElement:
        return ActionableElement(
            uid=element.uid,
            tag=element.tag,
            type=element.type,
            role=self._sanitize_text(element.role),
            accessible_name=self._sanitize_text(element.accessible_name),
            text=self._sanitize_text(element.text),
            name_attr=self._sanitize_text(element.name_attr),
            id_attr=self._sanitize_text(element.id_attr),
            placeholder=self._sanitize_text(element.placeholder),
            href=self._sanitize_url(element.href),
            visible=element.visible,
            enabled=element.enabled,
            clickable=element.clickable,
            checked=element.checked,
            required=element.required,
            bounds=element.bounds,
            dom_depth=element.dom_depth,
            dom_path=element.dom_path,
            data_attributes=self._sanitize_data_attributes(element.data_attributes),
        )

    def _sanitize_metadata(self, metadata: dict[str, object]) -> dict[str, object]:
        if not isinstance(metadata, dict):
            return {}
        return {
            key: metadata[key]
            for key in self.sanitization_config.retained_metadata_keys
            if key in metadata
        }

    def _sanitize_data_attributes(self, data_attributes: dict[str, str]) -> dict[str, str]:
        allowed: dict[str, str] = {}
        for key, value in sorted(data_attributes.items()):
            lowered = key.lower()
            if not any(fragment in lowered for fragment in self.sanitization_config.allowed_data_attribute_fragments):
                continue
            allowed[key] = self._sanitize_text(value) or ""
            if len(allowed) >= self.sanitization_config.max_data_attributes:
                break
        return allowed

    def _sanitize_text(self, value: str | None) -> str | None:
        if not value:
            return value
        normalized = " ".join(str(value).split())
        normalized = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", normalized)
        normalized = re.sub(r"\b\d{6,}\b", "<number>", normalized)
        if len(normalized) > self.sanitization_config.max_text_length:
            normalized = normalized[: self.sanitization_config.max_text_length - 3] + "..."
        return normalized

    def _sanitize_url(self, value: str | None) -> str | None:
        if not value:
            return value
        try:
            parts = urlsplit(value)
            return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
        except Exception:
            return self._sanitize_text(value)
