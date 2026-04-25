#!/usr/bin/env python3
"""Serve the deterministic local demo target for Selenium validation."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class QuietHandler(SimpleHTTPRequestHandler):
    """HTTP handler that keeps routine request logs concise."""

    def log_message(self, format: str, *args: object) -> None:
        return


def serve(*, host: str, port: int, directory: Path) -> None:
    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer((host, port), handler)
    print(f"serving local demo target at http://{host}:{port}/index.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping local demo target")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the local deterministic Web GUI demo target.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--directory",
        default=str(Path(__file__).resolve().parents[1] / "local_targets" / "demo_app"),
    )
    args = parser.parse_args()
    serve(host=args.host, port=args.port, directory=Path(args.directory))


if __name__ == "__main__":
    main()
