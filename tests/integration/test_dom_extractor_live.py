from __future__ import annotations

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from webgui_ppo_semantic_testing.contracts.schemas import BrowserName, TargetCreate
from webgui_ppo_semantic_testing.core.webdriver_manager import BrowserSessionError, WebDriverManager
from webgui_ppo_semantic_testing.extractors import DOMExtractor


pytestmark = pytest.mark.skipif(
    os.getenv("WEBGUI_PPO_RUN_SELENIUM") != "1",
    reason="set WEBGUI_PPO_RUN_SELENIUM=1 to run live Selenium DOM extractor tests",
)


def test_extract_login_like_dom_from_local_http_server(tmp_path: Path) -> None:
    html_path = tmp_path / "index.html"
    html_path.write_text(
        """
        <html>
          <head><title>Extractor Smoke</title></head>
          <body>
            <form>
              <label for="email">Email Address</label>
              <input id="email" name="email" type="email" placeholder="you@example.com" data-testid="email-input" />
              <button type="submit">Sign In</button>
              <a href="/forgot">Forgot Password</a>
              <button type="button" hidden>Hidden Button</button>
            </form>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    manager = WebDriverManager()
    extractor = DOMExtractor()
    browser = BrowserName(os.getenv("WEBGUI_PPO_TEST_BROWSER", "chrome"))
    target = TargetCreate(
        id="local_extract",
        name="Local Extract",
        base_url=f"http://127.0.0.1:{server.server_port}",
        start_url=f"http://127.0.0.1:{server.server_port}/index.html",
        browser=browser,
        headless=True,
    )
    config = manager.build_session_config(target)

    try:
        with manager.session(config) as handle:
            snapshot = extractor.extract(handle.driver)
            names = {element.accessible_name for element in snapshot.actionable_elements}
            tags = {element.tag for element in snapshot.actionable_elements}

            assert snapshot.title == "Extractor Smoke"
            assert "Email Address" in names
            assert "Sign In" in names
            assert "Forgot Password" in names
            assert "input" in tags
            assert "button" in tags
            assert "a" in tags
            assert "Hidden Button" not in names
    except BrowserSessionError as exc:
        pytest.skip(str(exc))
    finally:
        server.shutdown()
        thread.join(timeout=2)
