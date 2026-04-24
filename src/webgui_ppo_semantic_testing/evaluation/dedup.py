"""Stable fingerprint helpers for evaluation metrics."""

from __future__ import annotations

import hashlib

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement


def element_fingerprint(element: ActionableElement) -> str:
    payload = "|".join(
        [
            element.tag,
            element.type or "",
            element.role or "",
            element.accessible_name or "",
            element.text or "",
            element.name_attr or "",
            element.id_attr or "",
            element.placeholder or "",
            element.href or "",
            element.dom_path or "",
            ",".join(f"{key}={value}" for key, value in sorted(element.data_attributes.items())),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def normalized_failure_group(
    *,
    failure_class: str,
    url_path: str,
    message: str,
    stack_top: str,
) -> str:
    payload = "|".join(
        [
            failure_class,
            url_path,
            " ".join(message.split())[:240],
            stack_top.strip()[:240],
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
