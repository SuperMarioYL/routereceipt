#!/usr/bin/env python3
"""Stub llama.cpp engine: llama-server, llama-perplexity and --version.

RouteReceipt never bundles llama.cpp, but both the tests and the bundled example
claim need a process that behaves like it. This stub loads no weights and uses
only the standard library, so it can run under any ``python3`` on PATH.

Server mode answers ``GET /health`` and ``POST /completion``. Perplexity mode
writes or validates the saved-logits file and prints the summary line the real
tool writes on stdout, including the UTF-8 ``±``.

Environment knobs (all optional):

  ROUTERECEIPT_FAKE_MODE     ``held`` (default) or ``lost``: in ``lost`` mode
                             the skipped profile answers every fourth suite
                             item wrong, which is a real fidelity delta.
  ROUTERECEIPT_FAKE_SUITE    JSONL suite used to map a prompt to its answer.
                             Without it every answer is ``unknown``.
  ROUTERECEIPT_FAKE_EXIT     force an exit code before serving.
  ROUTERECEIPT_FAKE_VOCAB    vocabulary size written into the logits header.
  ROUTERECEIPT_FAKE_ARGV_LOG append each invocation's argv as a JSON line.

A profile counts as skipped when its argv carries ``--override-kv`` or its
model path mentions reap, pruned or skip.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "9999 (deadbee)"
LOGITS_MAGIC = b"_logits_"
LOGITS_HEADER = struct.Struct("<Iii")
DEFAULT_VOCAB = 151936
FULL_TPS = 23.8
SKIPPED_TPS = 29.6


def _value(argv: list[str], flag: str) -> str | None:
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


def _is_skipped(argv: list[str]) -> bool:
    if "--override-kv" in argv or any(t.startswith("--override-kv=") for t in argv):
        return True
    model = (_value(argv, "-m") or "").lower()
    return any(marker in model for marker in ("reap", "pruned", "skip"))


class _Suite:
    """The answers the stub will emit, driven by the configured suite."""

    def __init__(self) -> None:
        self.mode = os.environ.get("ROUTERECEIPT_FAKE_MODE", "held").strip().lower()
        self.answers: dict[str, str] = {}
        self.order: dict[str, int] = {}
        path = os.environ.get("ROUTERECEIPT_FAKE_SUITE")
        if not path:
            return
        try:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            prompt = record.get("prompt")
            answer = record.get("answer")
            if not isinstance(prompt, str) or not isinstance(answer, str):
                continue
            key = prompt.strip()
            self.order[key] = len(self.order)
            self.answers[key] = answer

    def answer(self, prompt: str, skipped: bool) -> str:
        key = prompt.strip()
        expected = self.answers.get(key)
        if expected is None:
            return "unknown"
        if self.mode == "lost" and skipped and self.order.get(key, -1) % 4 == 0:
            return "wrong"
        return expected


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path == "/health":
            self._reply(200, {"status": "ok"})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path not in ("/completion", "/v1/completions"):
            self._reply(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            self._reply(400, {"error": "invalid JSON body"})
            return
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            self._reply(400, {"error": "prompt is required"})
            return
        state = self.server.state  # type: ignore[attr-defined]
        content = state.suite.answer(prompt, state.skipped)
        tps = SKIPPED_TPS if state.skipped else FULL_TPS
        self._reply(
            200,
            {
                "content": content,
                "stop": True,
                "tokens_predicted": max(1, len(content.split())),
                "timings": {"predicted_per_second": tps},
            },
        )

    def _reply(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


class _State:
    def __init__(self, argv: list[str]) -> None:
        self.skipped = _is_skipped(argv)
        self.suite = _Suite()


def _write_logits(path: str, n_ctx: int, n_vocab: int) -> None:
    """Write ``_logits_`` + uint32 n_ctx + int32 n_vocab + int32 n_chunk + data."""
    n_chunk = 1
    with open(path, "wb") as handle:
        handle.write(LOGITS_MAGIC)
        handle.write(LOGITS_HEADER.pack(n_ctx, n_vocab, n_chunk))
        handle.write(struct.pack("<i", 0))
        handle.write(b"\x00\x00" * n_vocab)


def _read_header(path: str) -> tuple[int, int, int]:
    with open(path, "rb") as handle:
        head = handle.read(8 + LOGITS_HEADER.size)
    if len(head) < 8 + LOGITS_HEADER.size or head[:8] != LOGITS_MAGIC:
        raise ValueError("not a saved-logits file")
    return LOGITS_HEADER.unpack(head[8:])


def _kld_values(argv: list[str]) -> tuple[float, float]:
    model = (_value(argv, "-m") or "").lower()
    if any(marker in model for marker in ("reap", "pruned", "skip")):
        return 0.0611, 0.0019
    if "--override-kv" in argv or any(t.startswith("--override-kv=") for t in argv):
        return 0.0412, 0.0019
    return 0.0, 0.0019


def _perplexity(argv: list[str]) -> int:
    text = _value(argv, "-f")
    if text is None or not Path(text).is_file():
        print(f"error: missing -f text file: {text}", file=sys.stderr)
        return 1
    n_ctx = int(_value(argv, "-c") or 512)
    n_vocab = int(os.environ.get("ROUTERECEIPT_FAKE_VOCAB", str(DEFAULT_VOCAB)))

    if "--kl-divergence" in argv:
        base = _value(argv, "--kl-divergence-base")
        if base is None:
            print("error: --kl-divergence requires --kl-divergence-base", file=sys.stderr)
            return 1
        try:
            saved_ctx, saved_vocab, saved_chunks = _read_header(base)
        except (OSError, ValueError) as exc:
            print(f"error: cannot read base logits {base}: {exc}", file=sys.stderr)
            return 1
        if saved_ctx != n_ctx:
            print(
                f"error: base logits n_ctx {saved_ctx} != -c {n_ctx}", file=sys.stderr
            )
            return 1
        if saved_vocab != n_vocab:
            print(
                f"error: base logits n_vocab {saved_vocab} != {n_vocab}",
                file=sys.stderr,
            )
            return 1
        if saved_chunks <= 0:
            print("error: base logits contain no chunks", file=sys.stderr)
            return 1
        mean, sigma = _kld_values(argv)
        print(f"Mean    KLD: {mean:10.6f} ± {sigma:10.6f}")
        return 0

    save = _value(argv, "--save-all-logits")
    if save is not None:
        _write_logits(save, n_ctx, n_vocab)
        size = Path(save).stat().st_size
        print(f"saved all logits to {save} ({size} bytes)")
        print("Mean PPL: 8.123456 ± 0.045678")
        return 0

    print(
        "error: perplexity mode needs --save-all-logits or --kl-divergence",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str]) -> int:
    log_path = os.environ.get("ROUTERECEIPT_FAKE_ARGV_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(argv) + "\n")

    if "--version" in argv:
        print(f"version: {VERSION}")
        print("built with the RouteReceipt fake engine")
        return 0

    if "--kl-divergence" in argv or "--save-all-logits" in argv:
        return _perplexity(argv)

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
    server.state = _State(argv)  # type: ignore[attr-defined]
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
