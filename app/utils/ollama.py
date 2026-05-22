"""Ollama process helpers for startup and health checks."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin

_OLLAMA_PROCESS: subprocess.Popen | None = None


def _ollama_required() -> bool:
    model_provider = os.getenv("MODEL_PROVIDER", "ollama").strip().lower()
    embed_provider = os.getenv("EMBEDDING_PROVIDER", "ollama").strip().lower()
    return model_provider == "ollama" or embed_provider == "ollama"


def _get_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()


def _health_url() -> str:
    return urljoin(_get_base_url().rstrip("/") + "/", "api/tags")


def _check_health(timeout: float = 1.0) -> bool:
    try:
        request = urllib.request.Request(_health_url(), method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def _build_command() -> list[str]:
    command = os.getenv("OLLAMA_COMMAND", "ollama serve").strip()
    if not command:
        command = "ollama serve"
    return shlex.split(command)


def _start_process() -> subprocess.Popen:
    return subprocess.Popen(
        _build_command(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )


def ensure_ollama_running(max_wait_seconds: float = 10.0, poll_interval: float = 0.5) -> bool:
    """Ensure Ollama is running. Returns True when healthy."""
    global _OLLAMA_PROCESS

    if not _ollama_required():
        return True

    if _check_health():
        return True

    autostart = os.getenv("OLLAMA_AUTOSTART", "1").strip().lower() not in {"0", "false", "no"}
    if not autostart:
        return False

    if _OLLAMA_PROCESS is None or _OLLAMA_PROCESS.poll() is not None:
        try:
            _OLLAMA_PROCESS = _start_process()
        except FileNotFoundError:
            return False

    deadline = time.monotonic() + max_wait_seconds
    while time.monotonic() < deadline:
        if _check_health():
            return True
        time.sleep(poll_interval)

    return False
