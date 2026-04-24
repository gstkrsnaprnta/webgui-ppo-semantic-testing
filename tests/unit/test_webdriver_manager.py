from __future__ import annotations

from webgui_ppo_semantic_testing.contracts.schemas import BrowserName, BrowserSessionConfig, TargetCreate
from webgui_ppo_semantic_testing.core.webdriver_manager import WebDriverManager


class FakeDriver:
    def __init__(self) -> None:
        self.session_id = "fake-session"
        self.capabilities = {"browserName": "chrome", "browserVersion": "123"}
        self.current_url = "about:blank"
        self.title = ""
        self.implicit_wait_value = None
        self.page_load_timeout_value = None
        self.window_size = None
        self.visited_urls: list[str] = []
        self.quit_called = False

    def implicitly_wait(self, value: float) -> None:
        self.implicit_wait_value = value

    def set_page_load_timeout(self, value: int) -> None:
        self.page_load_timeout_value = value

    def set_window_size(self, width: int, height: int) -> None:
        self.window_size = (width, height)

    def get(self, url: str) -> None:
        self.visited_urls.append(url)
        self.current_url = url
        self.title = "Smoke Target"

    def quit(self) -> None:
        self.quit_called = True


def test_build_session_config_uses_target_defaults() -> None:
    target = TargetCreate(
        id="demo_target",
        name="Demo Target",
        base_url="https://example.com",
        browser="chrome",
        headless=True,
    )

    config = WebDriverManager().build_session_config(target)

    assert config.target_id == "demo_target"
    assert config.browser == BrowserName.CHROME
    assert config.start_url == "https://example.com"
    assert config.implicit_wait_seconds == 0.0


def test_build_options_for_headless_chrome_adds_required_flags() -> None:
    manager = WebDriverManager()
    config = BrowserSessionConfig(
        target_id="demo_target",
        browser=BrowserName.CHROME,
        headless=True,
        start_url="https://example.com",
    )

    options = manager.build_options(config)
    capabilities = options.to_capabilities()

    assert "--headless=new" in options.arguments
    assert "--window-size=1440,900" in options.arguments
    assert capabilities["acceptInsecureCerts"] is True


def test_open_session_sets_zero_implicit_wait_and_collects_metadata(monkeypatch) -> None:
    manager = WebDriverManager()
    driver = FakeDriver()
    config = BrowserSessionConfig(
        target_id="demo_target",
        browser=BrowserName.CHROME,
        headless=True,
        start_url="https://example.com",
        explicit_wait_seconds=3.0,
        page_load_timeout_seconds=15,
    )

    monkeypatch.setattr(manager, "_create_driver", lambda _: driver)
    monkeypatch.setattr(
        "webgui_ppo_semantic_testing.core.webdriver_manager.wait_for_document_ready",
        lambda current_driver, timeout_seconds: "complete",
    )

    with manager.session(config) as handle:
        assert handle.metadata.session_id == "fake-session"
        assert handle.metadata.current_url == "https://example.com"
        assert handle.metadata.title == "Smoke Target"
        assert handle.metadata.ready_state == "complete"
        assert driver.implicit_wait_value == 0.0
        assert driver.page_load_timeout_value == 15
        assert driver.window_size == (1440, 900)
        assert driver.visited_urls == ["https://example.com"]

    assert driver.quit_called is True
