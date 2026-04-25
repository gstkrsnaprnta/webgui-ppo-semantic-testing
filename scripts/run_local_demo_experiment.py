#!/usr/bin/env python3
"""Start the local demo target and run the smoke experiment plan."""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from webgui_ppo_semantic_testing.config import load_experiment_plan
from webgui_ppo_semantic_testing.experiments import ExperimentRunner


class QuietHandler(SimpleHTTPRequestHandler):
    """HTTP handler that avoids noisy per-request logs during validation."""

    def log_message(self, format: str, *args: object) -> None:
        return


def _wait_until_ready(url: str, *, timeout_seconds: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception as exc:
            last_error = exc
            time.sleep(0.1)
    raise RuntimeError(f"local demo target did not become ready at {url}: {last_error}")


def run_validation(
    *,
    host: str,
    port: int,
    directory: Path,
    plan_path: Path,
    db_path: Path,
    artifacts_root: Path,
) -> dict[str, object]:
    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        start_url = f"http://{host}:{server.server_port}/index.html"
        _wait_until_ready(start_url)
        plan = load_experiment_plan(plan_path)
        result = ExperimentRunner(database_path=db_path, artifacts_root=artifacts_root).run_plan(
            plan,
            base_dir=plan_path.parent,
        )
        return {
            "served_url": start_url,
            "result": result.model_dump(mode="json"),
        }
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run local demo target end-to-end validation.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--directory", default=str(root / "local_targets" / "demo_app"))
    parser.add_argument("--plan-path", default=str(root / "configs" / "experiments" / "local_demo_experiment_smoke.json"))
    parser.add_argument("--db-path", default=str(root / "artifacts" / "local_demo_system.db"))
    parser.add_argument("--artifacts-root", default=str(root / "artifacts" / "local_demo"))
    args = parser.parse_args()

    payload = run_validation(
        host=args.host,
        port=args.port,
        directory=Path(args.directory),
        plan_path=Path(args.plan_path),
        db_path=Path(args.db_path),
        artifacts_root=Path(args.artifacts_root),
    )
    print(json.dumps(payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
