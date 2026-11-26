"""Managed `llama-server` subprocess helper for bake-off runs."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CTX_SIZE = 4096
DEFAULT_PARALLEL = 1
DEFAULT_STARTUP_TIMEOUT_S = 60.0
DEFAULT_POLL_INTERVAL_S = 0.5
LOG_TAIL_LINES = 20
_BIND_ERROR_MARKERS = ("address already in use", "couldn't bind", "failed to bind", "bind failed")


class LlamaServerError(RuntimeError):
    """Raised when `llama-server` cannot be located, started, or becomes unhealthy."""


class _PortBindError(Exception):
    """Internal: the server exited because its port was already taken."""


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port on ``host`` and return the port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def find_llama_server(explicit: Path | None = None) -> Path:
    """Resolve the `llama-server` binary from CLI arg, env, workspace, or PATH."""
    if explicit is not None:
        if explicit.is_file():
            return explicit
        raise LlamaServerError(f"llama-server not found at {explicit}")

    env_val = os.environ.get("LLAMA_SERVER_BIN")
    if env_val:
        candidate = Path(env_val).expanduser()
        if candidate.is_file():
            return candidate
        raise LlamaServerError(f"LLAMA_SERVER_BIN points to missing file: {candidate}")

    # Check common workspace-relative build paths (local/llama/build/bin/llama-server).
    cwd = Path.cwd()
    for root in (cwd, cwd.parent):
        candidate = root / "local" / "llama" / "build" / "bin" / "llama-server"
        if candidate.is_file():
            return candidate

    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)

    raise LlamaServerError(
        "could not locate llama-server; pass --llama-server or set LLAMA_SERVER_BIN"
    )


def default_health_check(url: str, timeout_s: float = 2.0) -> bool:
    """Return True when ``GET <url>`` responds with HTTP 200."""
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return int(response.status) == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def effective_args(
    ctx_size: int = DEFAULT_CTX_SIZE,
    parallel: int = DEFAULT_PARALLEL,
    server_args: Sequence[str] = (),
) -> list[str]:
    """Machine-independent `llama-server` flags of a run (no paths, host or port)."""
    return ["-c", str(ctx_size), "-np", str(parallel), *server_args]


def build_command(
    llama_bin: Path,
    gguf_path: Path,
    host: str,
    port: int,
    ctx_size: int = DEFAULT_CTX_SIZE,
    parallel: int = DEFAULT_PARALLEL,
    server_args: Sequence[str] = (),
) -> list[str]:
    """Build the exact `llama-server` argv (`-c 4096 -np 1` plus per-model ``server_args``)."""
    return [
        str(llama_bin),
        "-m",
        str(gguf_path),
        "--host",
        host,
        "--port",
        str(port),
        *effective_args(ctx_size, parallel, server_args),
    ]


@dataclass
class LlamaServerHandle:
    """Context manager that starts `llama-server` for one model and stops it on exit."""

    llama_bin: Path
    gguf_path: Path
    host: str = "127.0.0.1"
    port: int = 0
    ctx_size: int = DEFAULT_CTX_SIZE
    parallel: int = DEFAULT_PARALLEL
    server_args: tuple[str, ...] = ()
    log_path: Path | None = None
    startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    popen_fn: Callable[..., Any] = subprocess.Popen
    health_fn: Callable[[str], bool] = default_health_check
    sleep_fn: Callable[[float], None] = time.sleep
    monotonic_fn: Callable[[], float] = time.monotonic

    _proc: Any = None
    _log: Any = None
    actual_port: int = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.actual_port}"

    @property
    def openai_url(self) -> str:
        return f"{self.base_url}/v1"

    def start(self) -> LlamaServerHandle:
        """Start the server; retry once with a fresh port when an auto-picked port was taken."""
        attempts = 1 if self.port > 0 else 2
        for _ in range(attempts):
            try:
                return self._start_once()
            except _PortBindError:
                continue
        kind = "the fixed port" if self.port > 0 else "a free port"
        raise LlamaServerError(
            f"llama-server could not bind {kind} {self.actual_port} "
            f"({attempts} attempt(s)){self._log_hint()}"
        )

    def _log_tail(self) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-LOG_TAIL_LINES:])

    def _log_hint(self) -> str:
        tail = self._log_tail()
        if not tail:
            return ""
        return f"; last stderr lines ({self.log_path}):\n{tail}"

    def _close_log(self) -> None:
        log, self._log = self._log, None
        if log is not None:
            log.close()

    def _start_once(self) -> LlamaServerHandle:
        self.actual_port = self.port if self.port > 0 else pick_free_port(self.host)
        cmd = build_command(
            self.llama_bin,
            self.gguf_path,
            self.host,
            self.actual_port,
            ctx_size=self.ctx_size,
            parallel=self.parallel,
            server_args=self.server_args,
        )
        stderr_target: Any = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("wb")
            stderr_target = self._log
        self._proc = self.popen_fn(cmd, stdout=subprocess.DEVNULL, stderr=stderr_target)
        deadline = self.monotonic_fn() + self.startup_timeout_s
        health_url = f"{self.base_url}/health"
        while True:
            rc = self._proc.poll()
            if rc is not None:
                self._proc = None
                self._close_log()
                tail = self._log_tail()
                if any(marker in tail.lower() for marker in _BIND_ERROR_MARKERS):
                    raise _PortBindError
                raise LlamaServerError(
                    f"llama-server exited prematurely with code {rc} for "
                    f"{self.gguf_path.name}{self._log_hint()}"
                )
            if self.health_fn(health_url):
                return self
            if self.monotonic_fn() >= deadline:
                self.stop()
                raise LlamaServerError(
                    f"llama-server did not become healthy at {health_url} "
                    f"within {self.startup_timeout_s:.1f}s{self._log_hint()}"
                )
            self.sleep_fn(self.poll_interval_s)

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        try:
            if proc is None or proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        finally:
            self._close_log()

    def __enter__(self) -> LlamaServerHandle:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
