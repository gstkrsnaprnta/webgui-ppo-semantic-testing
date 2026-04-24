from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from webgui_ppo_semantic_testing.cli import main
from webgui_ppo_semantic_testing.contracts.schemas import BrowserName, BrowserSession, BrowserSessionConfig, PageSnapshot


class FakeManager:
    def build_session_config(self, target, **kwargs) -> BrowserSessionConfig:
        return BrowserSessionConfig(
            target_id=target.id,
            browser=kwargs.get("browser") or target.browser,
            headless=target.headless if kwargs.get("headless") is None else kwargs["headless"],
            start_url=target.start_url or target.base_url,
            explicit_wait_seconds=kwargs["explicit_wait_seconds"],
            page_load_timeout_seconds=kwargs["page_load_timeout_seconds"],
            remote_url=kwargs["remote_url"],
        )

    @contextmanager
    def session(self, session_config: BrowserSessionConfig):
        metadata = BrowserSession(
            target_id=session_config.target_id,
            session_id="session-123",
            browser=session_config.browser,
            headless=session_config.headless,
            start_url=session_config.start_url,
            current_url=session_config.start_url,
            title="Smoke Target",
            implicit_wait_seconds=session_config.implicit_wait_seconds,
            explicit_wait_seconds=session_config.explicit_wait_seconds,
            page_load_timeout_seconds=session_config.page_load_timeout_seconds,
            remote_url=session_config.remote_url,
            ready_state="complete",
            capabilities={"browserName": session_config.browser.value},
        )
        yield type("Handle", (), {"metadata": metadata, "driver": object()})()


class FakeExtractor:
    def __init__(self, config) -> None:
        self.config = config

    def extract(self, driver) -> PageSnapshot:
        assert self.config.max_elements == 32
        assert self.config.include_hidden is True
        return PageSnapshot(
            url="https://example.com/login",
            title="Login",
            fingerprint="fingerprint-123",
            scroll_y=0.0,
            actionable_elements=[],
            metadata={"candidate_count_before_limit": 0, "candidate_count_after_limit": 0},
        )


def test_dom_smoke_emits_snapshot(
    monkeypatch,
    sample_target_file: Path,
    capsys,
) -> None:
    monkeypatch.setattr(main, "WebDriverManager", FakeManager)
    monkeypatch.setattr(main, "DOMExtractor", FakeExtractor)

    main._dom_smoke(
        sample_target_file,
        browser=BrowserName.CHROME,
        headed=False,
        explicit_wait_seconds=12.0,
        page_load_timeout_seconds=25,
        remote_url=None,
        max_elements=32,
        include_hidden=True,
    )

    output = capsys.readouterr().out
    assert '"fingerprint": "fingerprint-123"' in output
    assert '"url": "https://example.com/login"' in output
