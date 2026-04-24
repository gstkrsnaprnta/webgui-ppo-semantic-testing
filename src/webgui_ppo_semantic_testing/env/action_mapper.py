"""Map a page snapshot into a fixed-size action space."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import numpy as np

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, PageSnapshot


class UIActionType(str, Enum):
    CLICK = "click"
    TYPE_TEXT = "type_text"
    SCROLL_DOWN = "scroll_down"
    SCROLL_UP = "scroll_up"
    BACK = "back"
    REFRESH = "refresh"
    NOOP = "noop"


@dataclass(frozen=True)
class MappedAction:
    """A fixed action slot mapped to a concrete browser action."""

    index: int
    action_type: UIActionType
    element: ActionableElement | None = None
    value: str | None = None
    description: str = ""
    valid: bool = False

    def to_info(self) -> dict[str, object]:
        return {
            "index": self.index,
            "action_type": self.action_type.value,
            "element_uid": self.element.uid if self.element else None,
            "value": self.value,
            "description": self.description,
            "valid": self.valid,
        }


@dataclass(frozen=True)
class ActionMapperConfig:
    max_click_actions: int = 32
    max_type_actions: int = 16
    global_action_types: tuple[UIActionType, ...] = field(
        default_factory=lambda: (
            UIActionType.SCROLL_DOWN,
            UIActionType.SCROLL_UP,
            UIActionType.BACK,
            UIActionType.REFRESH,
            UIActionType.NOOP,
        )
    )

    @property
    def total_actions(self) -> int:
        return self.max_click_actions + self.max_type_actions + len(self.global_action_types)


@dataclass(frozen=True)
class ActionMap:
    """Fixed-size action map and mask for the current page."""

    actions: tuple[MappedAction, ...]
    mask: np.ndarray

    def get(self, index: int) -> MappedAction:
        return self.actions[index]

    def to_info(self) -> list[dict[str, object]]:
        return [action.to_info() for action in self.actions]


class ActionMapper:
    """Create a stable fixed-size action map from the current page snapshot."""

    def __init__(self, config: ActionMapperConfig | None = None):
        self.config = config or ActionMapperConfig()

    def build(self, snapshot: PageSnapshot) -> ActionMap:
        """Build a fixed-size action map and boolean action mask."""

        actions: list[MappedAction] = []
        mask = np.zeros(self.config.total_actions, dtype=np.int8)

        click_candidates = list(self._click_candidates(snapshot.actionable_elements))[: self.config.max_click_actions]
        type_candidates = list(self._type_candidates(snapshot.actionable_elements))[: self.config.max_type_actions]

        for slot in range(self.config.max_click_actions):
            index = len(actions)
            if slot < len(click_candidates):
                element = click_candidates[slot]
                action = MappedAction(
                    index=index,
                    action_type=UIActionType.CLICK,
                    element=element,
                    description=f"click:{element.accessible_name or element.text or element.uid}",
                    valid=True,
                )
                mask[index] = 1
            else:
                action = MappedAction(
                    index=index,
                    action_type=UIActionType.NOOP,
                    description="invalid_click_slot",
                    valid=False,
                )
            actions.append(action)

        for slot in range(self.config.max_type_actions):
            index = len(actions)
            if slot < len(type_candidates):
                element = type_candidates[slot]
                action = MappedAction(
                    index=index,
                    action_type=UIActionType.TYPE_TEXT,
                    element=element,
                    value=self._infer_text_value(element),
                    description=f"type:{element.accessible_name or element.placeholder or element.uid}",
                    valid=True,
                )
                mask[index] = 1
            else:
                action = MappedAction(
                    index=index,
                    action_type=UIActionType.NOOP,
                    description="invalid_type_slot",
                    valid=False,
                )
            actions.append(action)

        for global_action in self.config.global_action_types:
            index = len(actions)
            actions.append(
                MappedAction(
                    index=index,
                    action_type=global_action,
                    description=global_action.value,
                    valid=True,
                )
            )
            mask[index] = 1

        return ActionMap(actions=tuple(actions), mask=mask)

    def _click_candidates(self, elements: Iterable[ActionableElement]) -> Iterable[ActionableElement]:
        for element in elements:
            if element.visible and element.enabled and element.clickable:
                yield element

    def _type_candidates(self, elements: Iterable[ActionableElement]) -> Iterable[ActionableElement]:
        for element in elements:
            if not (element.visible and element.enabled):
                continue
            if element.tag not in {"input", "textarea"}:
                continue
            if element.type in {"hidden", "submit", "button", "reset", "checkbox", "radio", "file"}:
                continue
            yield element

    def _infer_text_value(self, element: ActionableElement) -> str:
        label = " ".join(
            part
            for part in [
                element.type or "",
                element.accessible_name or "",
                element.placeholder or "",
                element.name_attr or "",
                element.id_attr or "",
            ]
            if part
        ).lower()

        if "email" in label:
            return "tester@example.com"
        if "password" in label or (element.type or "") == "password":
            return "Test123!Aa"
        if "search" in label:
            return "semantic smoke test"
        if "phone" in label or "tel" in label or (element.type or "") == "tel":
            return "081234567890"
        if "url" in label or (element.type or "") == "url":
            return "https://example.com"
        if "name" in label:
            return "Test User"
        if "city" in label:
            return "Makassar"
        if "address" in label:
            return "Jalan Test 123"
        if "zip" in label or "postal" in label:
            return "90111"
        if (element.type or "") == "number":
            return "1"
        return "test value"
