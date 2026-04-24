from __future__ import annotations

import numpy as np

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement, PageSnapshot
from webgui_ppo_semantic_testing.env.state_encoder import StateEncoder, StateEncoderConfig


def test_state_encoder_outputs_fixed_shape_float32_tensors() -> None:
    snapshot = PageSnapshot(
        url="https://example.com/login",
        title="Login",
        fingerprint="fingerprint-123",
        actionable_elements=[
            ActionableElement(
                uid="submit",
                tag="button",
                accessible_name="Sign In",
                text="Sign In",
                visible=True,
                enabled=True,
                clickable=True,
            )
        ],
        metadata={"page_stats": {"buttons": 1, "inputs": 0, "links": 0, "forms": 1, "modals": 0}},
    )
    encoder = StateEncoder(StateEncoderConfig(max_elements=4))

    observation = encoder.encode(
        snapshot,
        step_no=2,
        max_steps=10,
        unique_state_count=3,
        last_reward=0.7,
        last_action_success=True,
        previous_new_state=True,
        action_mask=np.array([1, 1, 0, 1], dtype=np.int8),
    )

    assert observation["global_features"].shape == (16,)
    assert observation["element_features"].shape == (4, 20)
    assert observation["global_features"].dtype == np.float32
    assert observation["element_features"].dtype == np.float32
