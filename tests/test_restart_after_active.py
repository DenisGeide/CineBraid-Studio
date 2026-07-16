from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import restart_after_active as handoff


def _configure_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(handoff, "PID_PATH", tmp_path / "handoff.pid")
    monkeypatch.setattr(handoff, "LOG_PATH", tmp_path / "handoff.log")


def test_handoff_waits_for_idle_and_resumes_only_replacement_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_paths(monkeypatch, tmp_path)
    queue_snapshots = [
        {"paused": True, "active": {"project_id": "active-project"}},
        {"paused": True, "active": {"project_id": "active-project"}},
        {"paused": True, "active": None},
    ]
    requests: list[tuple[str, str]] = []
    commands: list[list[str]] = []

    def request(method: str, path: str) -> dict:
        requests.append((method, path))
        if path == "/api/queue/resume":
            return {"paused": False}
        return queue_snapshots.pop(0)

    def run(command: list[str], **_: object) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(handoff, "_wait_for_listener", lambda: 101)
    monkeypatch.setattr(handoff, "_listener_pid", lambda: 101)
    monkeypatch.setattr(handoff, "_request_json", request)
    monkeypatch.setattr(
        handoff, "_wait_for_replacement", lambda *_args, **_kwargs: (202, {})
    )
    monkeypatch.setattr(handoff.subprocess, "run", run)
    monkeypatch.setattr(handoff.time, "sleep", lambda _seconds: None)

    assert handoff.main() == 0
    assert commands == [["taskkill", "/PID", "101", "/F"]]
    assert requests[-1] == ("POST", "/api/queue/resume")
    assert not handoff.PID_PATH.exists()
    assert "PID=202" in handoff.LOG_PATH.read_text(encoding="utf-8")


def test_handoff_never_resumes_when_old_server_still_listens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_paths(monkeypatch, tmp_path)
    queue_snapshots = [
        {"paused": True, "active": {"project_id": "active-project"}},
        {"paused": True, "active": None},
    ]
    requests: list[tuple[str, str]] = []

    def request(method: str, path: str) -> dict:
        requests.append((method, path))
        return queue_snapshots.pop(0)

    monkeypatch.setattr(handoff, "_wait_for_listener", lambda: 101)
    monkeypatch.setattr(handoff, "_listener_pid", lambda: 101)
    monkeypatch.setattr(handoff, "_request_json", request)
    monkeypatch.setattr(
        handoff, "_wait_for_replacement", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        handoff.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=1),
    )

    assert handoff.main() == 1
    assert ("POST", "/api/queue/resume") not in requests
    assert not handoff.PID_PATH.exists()
    assert "old dashboard process is still listening" in handoff.LOG_PATH.read_text(
        encoding="utf-8"
    )
