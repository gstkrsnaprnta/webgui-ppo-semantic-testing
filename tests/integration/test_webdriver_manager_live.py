from __future__ import annotations

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from webgui_ppo_semantic_testing.contracts.schemas import BrowserName, TargetCreate
from webgui_ppo_semantic_testing.core.webdriver_manager import BrowserSessionError, WebDriverManager


pytestmark = pytest.mark.skipif(
    os.getenv("WEBGUI_PPO_RUN_SELENIUM") != "1",
    reason="set WEBGUI_PPO_RUN_SELENIUM=1 to run live Selenium smoke tests",
)


def test_open_session_against_local_http_server(tmp_path: Path) -> None:
    html_path = tmp_path / "index.html"
    html_path.write_text(
        "<html><head><title>Smoke Target</title></head><body><h1>ready</h1></body></html>",
        encoding="utf-8",
    )

    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    manager = WebDriverManager()
    browser = BrowserName(os.getenv("WEBGUI_PPO_TEST_BROWSER", "chrome"))
    target = TargetCreate(
        id="local_smoke",
        name="Local Smoke",
        base_url=f"http://127.0.0.1:{server.server_port}",
        start_url=f"http://127.0.0.1:{server.server_port}/index.html",
        browser=browser,
        headless=True,
    )
    config = manager.build_session_config(target)

    try:
        with manager.session(config) as handle:
            assert "Smoke Target" in handle.metadata.title
            assert handle.metadata.current_url.endswith("/index.html")
    except BrowserSessionError as exc:
        pytest.skip(str(exc))
    finally:
        server.shutdown()
        thread.join(timeout=2)
