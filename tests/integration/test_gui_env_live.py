from __future__ import annotations

import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from webgui_ppo_semantic_testing.contracts.schemas import TargetCreate
from webgui_ppo_semantic_testing.env.gui_env import GUIEnv, GUIEnvConfig
from webgui_ppo_semantic_testing.env.action_mapper import UIActionType


pytestmark = pytest.mark.skipif(
    os.getenv("WEBGUI_PPO_RUN_SELENIUM") != "1",
    reason="set WEBGUI_PPO_RUN_SELENIUM=1 to run live GUI environment tests",
)


def test_gui_env_can_reset_and_step_on_local_navigation_target(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        """
        <html>
          <head><title>Env Start</title></head>
          <body>
            <a href="/next.html">Continue</a>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    (tmp_path / "next.html").write_text(
        """
        <html>
          <head><title>Env Next</title></head>
          <body>
            <button>Done</button>
          </body>
        </html>
        """,
        encoding="utf-8",
    )

    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env = GUIEnv(
        TargetCreate(
            id="env_target",
            name="Env Target",
            base_url=f"http://127.0.0.1:{server.server_port}",
            start_url=f"http://127.0.0.1:{server.server_port}/index.html",
            browser=os.getenv("WEBGUI_PPO_TEST_BROWSER", "chrome"),
            headless=True,
        ),
        config=GUIEnvConfig(max_episode_steps=4, max_click_actions=4, max_type_actions=0, max_observation_elements=8),
    )

    try:
        _, info = env.reset()
        action = next(
            action
            for action in env.current_action_map().actions
            if action.valid and action.action_type == UIActionType.CLICK and action.element and action.element.accessible_name == "Continue"
        )
        _, reward, terminated, truncated, step_info = env.step(action.index)

        assert info["title"] == "Env Start"
        assert step_info["title"] == "Env Next"
        assert step_info["new_state"] is True
        assert reward > 0.0
        assert terminated is False
        assert truncated is False
    finally:
        env.close()
        server.shutdown()
        thread.join(timeout=2)
