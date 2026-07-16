from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8765"
LOG_PATH = BASE_DIR / "update-handoff.log"
PID_PATH = BASE_DIR / ".update-handoff.pid"


def main() -> int:
    try:
        handle = PID_PATH.open("x", encoding="ascii")
    except FileExistsError:
        return 0
    with handle:
        handle.write(str(os.getpid()))
    try:
        initial_server_pid = _wait_for_listener()
        if not initial_server_pid:
            _log("Update handoff stopped: dashboard listener PID was not found")
            return 1
        initial_snapshot = _request_json("GET", "/api/queue") or {}
        initial_project = str(
            (initial_snapshot.get("active") or {}).get("project_id", "")
        )
        _log(
            "Waiting for active project"
            f" {initial_project or '(none)'}; dashboard PID={initial_server_pid}"
        )
        pause_restored = False
        while True:
            snapshot = _request_json("GET", "/api/queue")
            if snapshot:
                if not snapshot.get("paused"):
                    paused = _request_json("POST", "/api/queue/pause")
                    if paused and paused.get("paused") and not pause_restored:
                        _log(
                            "Queue pause was restored while the active project continues"
                        )
                        pause_restored = True
                elif not snapshot.get("active"):
                    break
            time.sleep(5)

        current_server_pid = _listener_pid()
        if current_server_pid and current_server_pid == initial_server_pid:
            _log(
                f"Active project finished; restarting dashboard PID={current_server_pid}"
            )
            stopped = subprocess.run(
                ["taskkill", "/PID", str(current_server_pid), "/F"],
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
                timeout=30,
            )
            if stopped.returncode:
                _log(f"Could not stop dashboard PID={current_server_pid}")
        else:
            _log("Dashboard was already restarted; no process termination was needed")

        replacement = _wait_for_replacement(initial_server_pid, timeout=20)
        if not replacement and _listener_pid() == initial_server_pid:
            _log("Update handoff stopped: old dashboard process is still listening")
            return 1
        if not replacement:
            _launch_dashboard()

        replacement = replacement or _wait_for_replacement(
            initial_server_pid, timeout=120
        )
        if not replacement:
            _log("Updated dashboard did not become ready within two minutes")
            return 1
        replacement_pid, _ = replacement
        resumed = _request_json("POST", "/api/queue/resume")
        if resumed and not resumed.get("paused"):
            _log(
                f"Updated dashboard PID={replacement_pid} is online; pending queue resumed"
            )
            return 0
        _log("Updated dashboard is online, but the pending queue could not be resumed")
        return 1
    except Exception as error:
        _log(f"Update handoff failed: {type(error).__name__}: {error}")
        return 1
    finally:
        PID_PATH.unlink(missing_ok=True)


def _request_json(method: str, path: str) -> dict[str, Any] | None:
    request = urllib.request.Request(f"{BASE_URL}{path}", method=method)
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _wait_for_listener(timeout: float = 30) -> int | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if listener := _listener_pid():
            return listener
        time.sleep(1)
    return None


def _wait_for_replacement(
    previous_pid: int,
    *,
    timeout: float,
) -> tuple[int, dict[str, Any]] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        listener = _listener_pid()
        if listener and listener != previous_pid:
            snapshot = _request_json("GET", "/api/queue")
            if snapshot:
                return listener, snapshot
        time.sleep(1)
    return None


def _listener_pid() -> int | None:
    command = (
        "Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue "
        "| Select-Object -First 1 -ExpandProperty OwningProcess"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
        timeout=15,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (IndexError, ValueError):
        return None


def _launch_dashboard() -> None:
    flags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    subprocess.Popen(
        ["cmd.exe", "/c", str(BASE_DIR / "start_pipeline.bat")],
        cwd=BASE_DIR,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        close_fds=True,
    )
    _log("Started a fresh dashboard process")


def _log(message: str) -> None:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
