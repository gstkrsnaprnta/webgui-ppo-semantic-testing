"""Explicit wait helpers used by Selenium-based browser execution."""

from __future__ import annotations

from typing import Any, Callable

from selenium.webdriver.support.ui import WebDriverWait


def wait_until(
    driver: Any,
    condition: Callable[[Any], Any],
    *,
    timeout_seconds: float,
    poll_frequency: float = 0.2,
    message: str = "",
) -> Any:
    """Wait until the provided condition returns a truthy value."""

    return WebDriverWait(
        driver,
        timeout=timeout_seconds,
        poll_frequency=poll_frequency,
    ).until(condition, message=message)


def wait_for_document_ready(
    driver: Any,
    *,
    timeout_seconds: float,
    poll_frequency: float = 0.2,
) -> str:
    """Wait until the browser reports a fully loaded document."""

    def _ready_state(current_driver: Any) -> str | bool:
        state = current_driver.execute_script("return document.readyState")
        return state if state == "complete" else False

    return wait_until(
        driver,
        _ready_state,
        timeout_seconds=timeout_seconds,
        poll_frequency=poll_frequency,
        message="document.readyState did not reach 'complete' before timeout",
    )
