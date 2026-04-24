"""Local Selenium WebDriver session lifecycle helpers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.firefox.options import Options as FirefoxOptions
from selenium.webdriver.remote.webdriver import WebDriver

from webgui_ppo_semantic_testing.contracts.schemas import BrowserName, BrowserSession, BrowserSessionConfig, TargetCreate

from .waits import wait_for_document_ready


class BrowserSessionError(RuntimeError):
    """Raised when Selenium cannot create or manage a browser session."""


@dataclass
class WebDriverSessionHandle:
    """Runtime handle that couples the Selenium driver with session metadata."""

    driver: WebDriver
    metadata: BrowserSession


class WebDriverManager:
    """Create, validate, and close Selenium browser sessions."""

    def build_session_config(
        self,
        target: TargetCreate,
        *,
        browser: BrowserName | None = None,
        headless: bool | None = None,
        start_url: str | None = None,
        explicit_wait_seconds: float = 10.0,
        page_load_timeout_seconds: int = 30,
        window_width: int = 1440,
        window_height: int = 900,
        remote_url: str | None = None,
        accept_insecure_certs: bool = True,
    ) -> BrowserSessionConfig:
        """Build a browser session config from a registered target."""

        return BrowserSessionConfig.from_target(
            target,
            browser=browser,
            headless=headless,
            start_url=start_url,
            explicit_wait_seconds=explicit_wait_seconds,
            page_load_timeout_seconds=page_load_timeout_seconds,
            window_width=window_width,
            window_height=window_height,
            remote_url=remote_url,
            accept_insecure_certs=accept_insecure_certs,
        )

    def build_options(
        self,
        config: BrowserSessionConfig,
    ) -> ChromeOptions | FirefoxOptions | EdgeOptions:
        """Create Selenium browser options for the requested browser."""

        if config.browser in {BrowserName.CHROME, BrowserName.CHROMIUM}:
            options = ChromeOptions()
            if config.headless:
                options.add_argument("--headless=new")
            options.add_argument(f"--window-size={config.window_width},{config.window_height}")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-gpu")
        elif config.browser == BrowserName.FIREFOX:
            options = FirefoxOptions()
            if config.headless:
                options.add_argument("-headless")
            options.add_argument(f"--width={config.window_width}")
            options.add_argument(f"--height={config.window_height}")
        elif config.browser == BrowserName.EDGE:
            options = EdgeOptions()
            if config.headless:
                options.add_argument("--headless=new")
            options.add_argument(f"--window-size={config.window_width},{config.window_height}")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-gpu")
        else:  # pragma: no cover - enum restricts values
            raise BrowserSessionError(f"unsupported browser: {config.browser.value}")

        options.set_capability("acceptInsecureCerts", config.accept_insecure_certs)
        return options

    def open_session(self, config: BrowserSessionConfig) -> WebDriverSessionHandle:
        """Create a Selenium session, open the start URL, and wait until ready."""

        driver: WebDriver | None = None
        try:
            driver = self._create_driver(config)
            driver.implicitly_wait(config.implicit_wait_seconds)
            driver.set_page_load_timeout(config.page_load_timeout_seconds)
            driver.set_window_size(config.window_width, config.window_height)
            driver.get(config.start_url)
            ready_state = wait_for_document_ready(
                driver,
                timeout_seconds=config.explicit_wait_seconds,
            )
            metadata = BrowserSession(
                target_id=config.target_id,
                session_id=driver.session_id,
                browser=config.browser,
                headless=config.headless,
                start_url=config.start_url,
                current_url=driver.current_url,
                title=driver.title or "",
                implicit_wait_seconds=config.implicit_wait_seconds,
                explicit_wait_seconds=config.explicit_wait_seconds,
                page_load_timeout_seconds=config.page_load_timeout_seconds,
                remote_url=config.remote_url,
                ready_state=str(ready_state),
                capabilities=dict(driver.capabilities or {}),
            )
            return WebDriverSessionHandle(driver=driver, metadata=metadata)
        except WebDriverException as exc:
            self._safe_quit(driver)
            raise BrowserSessionError(
                f"failed to start {config.browser.value} browser session: {exc}"
            ) from exc
        except Exception as exc:
            self._safe_quit(driver)
            raise BrowserSessionError(
                f"failed to bootstrap {config.browser.value} browser session: {exc}"
            ) from exc

    def close_session(self, session: WebDriverSessionHandle) -> None:
        """Close a live Selenium session."""

        self._safe_quit(session.driver)

    @contextmanager
    def session(self, config: BrowserSessionConfig) -> Iterator[WebDriverSessionHandle]:
        """Context manager that guarantees the browser session is closed."""

        handle = self.open_session(config)
        try:
            yield handle
        finally:
            self.close_session(handle)

    def _create_driver(self, config: BrowserSessionConfig) -> WebDriver:
        options = self.build_options(config)
        if config.remote_url:
            return webdriver.Remote(command_executor=config.remote_url, options=options)
        if config.browser in {BrowserName.CHROME, BrowserName.CHROMIUM}:
            return webdriver.Chrome(options=options)
        if config.browser == BrowserName.FIREFOX:
            return webdriver.Firefox(options=options)
        if config.browser == BrowserName.EDGE:
            return webdriver.Edge(options=options)
        raise BrowserSessionError(f"unsupported browser: {config.browser.value}")

    def _safe_quit(self, driver: WebDriver | None) -> None:
        if driver is None:
            return
        try:
            driver.quit()
        except Exception:
            return
