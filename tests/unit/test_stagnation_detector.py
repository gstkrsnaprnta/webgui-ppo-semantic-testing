from __future__ import annotations

from webgui_ppo_semantic_testing.semantics import (
    StagnationDetector,
    StagnationDetectorConfig,
    StagnationReason,
    StagnationSuggestedMode,
)


def test_stagnation_detector_flags_repeated_state_loop() -> None:
    detector = StagnationDetector(
        StagnationDetectorConfig(
            window_size=5,
            minimum_history=3,
            no_new_state_steps=3,
            no_new_element_steps=4,
            repeated_ratio_threshold=0.5,
            same_page_ratio_threshold=0.6,
        )
    )

    states = []
    for step_no in range(1, 6):
        states.append(
            detector.update(
                step_no=step_no,
                fingerprint="fp-login",
                page_key="https://example.com/login",
                action_success=True,
                new_state=False,
                new_element=False,
            )
        )

    final_state = states[-1]
    assert final_state.is_stagnant is True
    assert StagnationReason.NO_NEW_STATE_STREAK.value in final_state.reason_codes
    assert StagnationReason.NO_NEW_ELEMENT_STREAK.value in final_state.reason_codes
    assert StagnationReason.HIGH_REPEAT_RATIO.value in final_state.reason_codes
    assert StagnationReason.SAME_PAGE_LOOP.value in final_state.reason_codes
    assert final_state.suggested_mode == StagnationSuggestedMode.SEMANTIC_RECOVERY.value
    assert final_state.repeated_ratio == 0.8
    assert final_state.dominant_page == "https://example.com/login"


def test_stagnation_detector_flags_high_failed_action_ratio() -> None:
    detector = StagnationDetector(
        StagnationDetectorConfig(
            window_size=5,
            minimum_history=5,
            failed_action_ratio_threshold=0.4,
        )
    )

    for step_no in range(1, 6):
        detector.update(
            step_no=step_no,
            fingerprint=f"fp-{step_no}",
            page_key=f"https://example.com/{step_no}",
            action_success=step_no == 5,
            new_state=True,
            new_element=True,
        )

    state = detector.current_state()
    assert state.is_stagnant is True
    assert state.reason_codes == (StagnationReason.HIGH_FAIL_RATIO.value,)
    assert state.failed_action_ratio == 0.8


def test_stagnation_detector_remains_clear_on_novel_progress() -> None:
    detector = StagnationDetector(StagnationDetectorConfig(window_size=4, minimum_history=3))

    for step_no in range(1, 5):
        state = detector.update(
            step_no=step_no,
            fingerprint=f"fp-{step_no}",
            page_key=f"https://example.com/page-{step_no}",
            action_success=True,
            new_state=True,
            new_element=True,
        )

    assert state.is_stagnant is False
    assert state.reason_codes == ()
    assert state.suggested_mode == StagnationSuggestedMode.CONTINUE.value
    assert state.confidence == 0.0


def test_stagnation_detector_update_from_step_uses_step_info_and_reset_clears_history() -> None:
    detector = StagnationDetector(
        StagnationDetectorConfig(
            window_size=3,
            minimum_history=2,
            no_new_state_steps=2,
            no_new_element_steps=2,
            repeated_ratio_threshold=0.3,
            same_page_ratio_threshold=0.6,
        )
    )

    state = detector.update_from_step(
        {
            "step_no": 1,
            "url": "https://example.com/repeat",
            "fingerprint": "fp-repeat",
            "action_success": False,
            "new_state": False,
            "new_element": False,
        }
    )
    assert state.is_stagnant is False

    state = detector.update_from_step(
        {
            "step_no": 2,
            "url": "https://example.com/repeat",
            "fingerprint": "fp-repeat",
            "action_success": False,
            "new_state": False,
            "new_element": False,
        }
    )
    assert state.is_stagnant is True

    detector.reset()
    cleared = detector.current_state()
    assert cleared.window_size == 0
    assert cleared.reason_codes == ()
