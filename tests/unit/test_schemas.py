from __future__ import annotations

import pytest
from pydantic import ValidationError

from webgui_ppo_semantic_testing.contracts.schemas import RunCreate, SemanticProvider, TargetCreate


def test_target_defaults_start_url_and_allowed_domains() -> None:
    target = TargetCreate(
        id="demo_target",
        name="Demo Target",
        base_url="https://example.com",
    )

    assert target.start_url == "https://example.com"
    assert target.allowed_domains == ["example.com"]


def test_run_defaults_match_prototype_expectations() -> None:
    run = RunCreate(target_id="demo_target", seed=7)

    assert run.variant.value == "ppo_semantic"
    assert run.semantic_config.provider == SemanticProvider.RULE_ENGINE
    assert run.budget.max_steps == 1500


def test_invalid_target_identifier_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TargetCreate(
            id="Bad ID",
            name="Demo Target",
            base_url="https://example.com",
        )
