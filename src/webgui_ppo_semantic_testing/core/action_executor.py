"""Minimal browser action execution for the prototype environment."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    NoSuchElementException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By

from webgui_ppo_semantic_testing.contracts.schemas import ActionableElement
from webgui_ppo_semantic_testing.core.waits import wait_for_document_ready
from webgui_ppo_semantic_testing.env.action_mapper import MappedAction, UIActionType


@dataclass(frozen=True)
class ActionExecutionResult:
    """Structured result for a browser action."""

    success: bool
    action_type: str
    element_uid: str | None
    latency_ms: int
    error_type: str | None = None
    error_message: str | None = None
    noop: bool = False


class ActionExecutor:
    """Execute mapped UI actions against a live Selenium driver."""

    def __init__(self, settle_timeout_seconds: float = 2.0):
        self.settle_timeout_seconds = settle_timeout_seconds

    def execute(self, driver, action: MappedAction) -> ActionExecutionResult:
        """Execute the supplied action and capture structured outcome data."""

        start = perf_counter()
        try:
            if not action.valid or action.action_type == UIActionType.NOOP:
                return self._result(
                    action,
                    success=False,
                    latency_ms=self._latency_ms(start),
                    error_type="NOOP",
                    error_message="action slot is invalid or intentionally no-op",
                    noop=True,
                )

            if action.action_type == UIActionType.CLICK:
                element = self._locate_element(driver, action.element)
                driver.execute_script(
                    "arguments[0].scrollIntoView({block: 'center', inline: 'nearest'});",
                    element,
                )
                element.click()
                self._settle(driver)
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            if action.action_type == UIActionType.TYPE_TEXT:
                element = self._locate_element(driver, action.element)
                driver.execute_script(
                    "arguments[0].scrollIntoView({block: 'center', inline: 'nearest'});",
                    element,
                )
                try:
                    element.clear()
                except Exception:
                    pass
                element.send_keys(action.value or "")
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            if action.action_type == UIActionType.SCROLL_DOWN:
                driver.execute_script("window.scrollBy(0, Math.max(window.innerHeight * 0.8, 200));")
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            if action.action_type == UIActionType.SCROLL_UP:
                driver.execute_script("window.scrollBy(0, -Math.max(window.innerHeight * 0.8, 200));")
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            if action.action_type == UIActionType.BACK:
                driver.back()
                self._settle(driver)
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            if action.action_type == UIActionType.REFRESH:
                driver.refresh()
                self._settle(driver)
                return self._result(action, success=True, latency_ms=self._latency_ms(start))

            return self._result(
                action,
                success=False,
                latency_ms=self._latency_ms(start),
                error_type="UNSUPPORTED_ACTION",
                error_message=f"unsupported action type: {action.action_type.value}",
            )
        except (
            NoSuchElementException,
            StaleElementReferenceException,
            ElementClickInterceptedException,
            ElementNotInteractableException,
            TimeoutException,
            WebDriverException,
        ) as exc:
            return self._result(
                action,
                success=False,
                latency_ms=self._latency_ms(start),
                error_type=exc.__class__.__name__,
                error_message=str(exc),
            )

    def _locate_element(self, driver, element: ActionableElement | None):
        if element is None:
            raise NoSuchElementException("action does not reference an element")

        errors: list[str] = []
        for by, value in self._locator_candidates(element):
            try:
                return driver.find_element(by, value)
            except Exception as exc:
                errors.append(f"{by}={value}: {exc}")

        raise NoSuchElementException(
            f"could not locate element {element.uid}; attempts={'; '.join(errors[:5])}"
        )

    def _locator_candidates(self, element: ActionableElement) -> Iterable[tuple[str, str]]:
        for key, value in element.data_attributes.items():
            yield By.CSS_SELECTOR, f'[{self._css_escape("data-" + key)}="{self._css_string(value)}"]'

        if element.id_attr:
            yield By.ID, element.id_attr

        if element.name_attr:
            yield By.NAME, element.name_attr

        if element.href and element.tag == "a":
            yield By.CSS_SELECTOR, f'a[href="{self._css_string(element.href)}"]'

        if element.dom_path:
            yield By.CSS_SELECTOR, element.dom_path

        if element.accessible_name and element.tag in {"button", "a"}:
            normalized = self._xpath_literal(element.accessible_name)
            yield By.XPATH, f"//{element.tag}[normalize-space()={normalized}]"

        if element.text and element.tag in {"button", "a"}:
            normalized = self._xpath_literal(element.text)
            yield By.XPATH, f"//{element.tag}[normalize-space()={normalized}]"

    def _settle(self, driver) -> None:
        try:
            wait_for_document_ready(driver, timeout_seconds=self.settle_timeout_seconds)
        except Exception:
            return

    def _latency_ms(self, start: float) -> int:
        return int((perf_counter() - start) * 1000)

    def _result(
        self,
        action: MappedAction,
        *,
        success: bool,
        latency_ms: int,
        error_type: str | None = None,
        error_message: str | None = None,
        noop: bool = False,
    ) -> ActionExecutionResult:
        return ActionExecutionResult(
            success=success,
            action_type=action.action_type.value,
            element_uid=action.element.uid if action.element else None,
            latency_ms=latency_ms,
            error_type=error_type,
            error_message=error_message,
            noop=noop,
        )

    def _css_escape(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _css_string(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _xpath_literal(self, value: str) -> str:
        if '"' not in value:
            return f'"{value}"'
        if "'" not in value:
            return f"'{value}'"
        parts = value.split('"')
        return 'concat(' + ', \'"\', '.join(f'"{part}"' for part in parts) + ')'
