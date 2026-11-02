"""llama-server adapter: reserve a port, launch the engine, prove it is serving.

RouteReceipt manages exactly four engine flags (``--host``, ``--port``,
``--no-webui``, ``-np 1``); everything else in ``argv`` belongs to the claim and
is passed through verbatim. Because the port lands in the manifest's ``argv``,
the adapter reads it back from there instead of taking a second copy as an
argument.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import tempfile
import time
from collections.abc import Sequence
from typing import IO

import httpx

READY_TIMEOUT_SECONDS = 60.0

_VERSION_LINE = re.compile(r"version:\s*(\d+)\s*(?:\(([0-9a-fA-F]{6,40})\))?")


class EngineLaunchError(RuntimeError):
    """The engine could not be executed, or died before it started serving."""


def free_port() -> int:
    """Reserve a loopback port and release it for the engine to bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def probe_build(binary: str | os.PathLike[str], *, timeout: float = 10.0) -> str:
    """Return the engine's commit (or version) from ``--version``.

    Old or wrapped binaries sometimes print nothing recognisable; that is
    recorded as ``unreported`` rather than failing the plan, because the file
    already passed the executable check and the build string is provenance,
    not a gate.
    """
    try:
        proc = subprocess.run(
            [os.fspath(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unreported"
    match = _VERSION_LINE.search(proc.stdout + "\n" + proc.stderr)
    if match is None:
        return "unreported"
    commit = match.group(2)
    return commit[:7] if commit else match.group(1)


def flag_value(argv: Sequence[str], flag: str) -> str | None:
    """Return the value of ``flag`` in a llama.cpp style argv."""
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith(f"{flag}="):
            return token.split("=", 1)[1]
    return None


class LlamaServer:
    """One llama-server child process, started only to serve requests."""

    def __init__(
        self,
        argv: Sequence[str],
        *,
        ready_timeout: float = READY_TIMEOUT_SECONDS,
    ) -> None:
        self.argv = list(argv)
        self.ready_timeout = ready_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None

    def __enter__(self) -> LlamaServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def start(self) -> LlamaServer:
        if self._proc is not None:
            raise RuntimeError("engine is already running")
        log = tempfile.TemporaryFile()
        self._log = log
        try:
            self._proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            log.close()
            self._log = None
            raise EngineLaunchError(f"cannot execute {self.argv[0]}: {exc}") from exc
        try:
            self._wait_ready()
        except EngineLaunchError:
            self.stop()
            raise
        return self

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        log, self._log = self._log, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log is not None:
            log.close()

    def _wait_ready(self) -> None:
        proc = self._proc
        assert proc is not None
        port = flag_value(self.argv, "--port")
        if port is None:
            raise EngineLaunchError("argv is missing --port; cannot poll the engine")
        host = flag_value(self.argv, "--host") or "127.0.0.1"
        url = f"http://{host}:{port}/health"
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            returncode = proc.poll()
            if returncode is not None:
                raise EngineLaunchError(
                    f"engine exited before serving (exit {returncode}): {self.output_tail()}"
                )
            try:
                if httpx.get(url, timeout=0.5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise EngineLaunchError(
            f"engine did not answer {url} within {self.ready_timeout:.0f}s: "
            f"{self.output_tail()}"
        )

    def output_tail(self, limit: int = 2000) -> str:
        """The last bytes the engine wrote, for launch-failure reports."""
        log = self._log
        if log is None:
            return ""
        try:
            log.flush()
            log.seek(0)
            data = log.read()
        except (OSError, ValueError):
            return ""
        return data.decode("utf-8", "replace").strip()[-limit:]
