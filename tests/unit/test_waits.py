from __future__ import annotations

from webgui_ppo_semantic_testing.core.waits import wait_for_document_ready


class ReadyStateDriver:
    def __init__(self, states: list[str]) -> None:
        self.states = list(states)
        self.calls = 0

    def execute_script(self, script: str) -> str:
        assert script == "return document.readyState"
        self.calls += 1
        if len(self.states) > 1:
            return self.states.pop(0)
        return self.states[0]


def test_wait_for_document_ready_returns_complete_state() -> None:
    driver = ReadyStateDriver(["loading", "interactive", "complete"])

    result = wait_for_document_ready(
        driver,
        timeout_seconds=1.0,
        poll_frequency=0.01,
    )

    assert result == "complete"
    assert driver.calls >= 3
