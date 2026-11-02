#!/usr/bin/env python3
"""Stub llama.cpp engine.

RouteReceipt never bundles llama.cpp, but both the tests and the bundled example
claim need a process that answers ``--version`` and ``GET /health`` the way
``llama-server`` does. This stub is that process. It loads no weights: it only
checks that ``-m`` names an existing file, then serves the health endpoint.

Set ``ROUTERECEIPT_FAKE_EXIT=<code>`` to simulate an engine that dies on startup.
"""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "9999 (deadbee)"


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path == "/health":
            self._reply(200, {"status": "ok"})
        else:
            self._reply(404, {"error": "not found"})

    def _reply(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


def _value(argv: list[str], flag: str) -> str | None:
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def main(argv: list[str]) -> int:
    if "--version" in argv:
        print(f"version: {VERSION}")
        print("built with the RouteReceipt fake engine")
        return 0

    forced = os.environ.get("ROUTERECEIPT_FAKE_EXIT")
    if forced:
        print(f"error: fixture forced exit {forced}", file=sys.stderr)
        return int(forced)

    model = _value(argv, "-m")
    if model is None:
        print("error: no model given", file=sys.stderr)
        return 1
    if not Path(model).exists():
        print(f"error: failed to load model '{model}'", file=sys.stderr)
        return 1

    port_raw = _value(argv, "--port")
    if port_raw is None:
        print("error: --port is required", file=sys.stderr)
        return 1
    host = _value(argv, "--host") or "127.0.0.1"
    port = int(port_raw)

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"listening on http://{host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
