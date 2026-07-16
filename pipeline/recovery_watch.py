from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .queue import PipelineQueue


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recover transient failures produced by an already running older dashboard."
    )
    parser.add_argument("--project-id", action="append", default=[])
    parser.add_argument("--base-url", default="")
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--max-requeues", type=int, default=3)
    parser.add_argument("--timeout-hours", type=float, default=36.0)
    args = parser.parse_args()
    base_url = args.base_url.strip().rstrip("/") or _dashboard_url()
    selected = set(args.project_id)
    queue = _request(base_url, "GET", "/api/queue")
    seen = {_history_key(item) for item in queue.get("history", [])}
    requeues: dict[str, int] = {}
    deadline = time.monotonic() + max(1.0, args.timeout_hours) * 3600
    print(f"Recovery watcher connected to {base_url}", flush=True)
    while time.monotonic() < deadline:
        try:
            queue = _request(base_url, "GET", "/api/queue")
            for item in queue.get("history", []):
                key = _history_key(item)
                if key in seen:
                    continue
                project_id = str(item.get("project_id", ""))
                if item.get("outcome") != "failed" or (
                    selected and project_id not in selected
                ):
                    seen.add(key)
                    continue
                _recover_failure(
                    base_url,
                    project_id,
                    queue,
                    requeues,
                    max(1, args.max_requeues),
                )
                seen.add(key)
        except Exception as error:
            print(f"Recovery watcher poll failed: {type(error).__name__}: {error}", flush=True)
        time.sleep(max(1.0, args.poll_seconds))


def _recover_failure(
    base_url: str,
    project_id: str,
    queue: dict[str, Any],
    requeues: dict[str, int],
    maximum: int,
) -> None:
    state = _request(base_url, "GET", f"/api/projects/{project_id}")
    detail = PipelineQueue._failure_detail(state)
    category = PipelineQueue._failure_category(detail)
    if category == "project":
        print(f"{project_id}: project-specific failure; queue continues", flush=True)
        return
    active_id = str((queue.get("active") or {}).get("project_id", ""))
    waiting = {str(item.get("project_id", "")) for item in queue.get("pending", [])}
    if project_id != active_id and project_id not in waiting:
        try:
            _request(
                base_url,
                "POST",
                f"/api/queue/projects/{project_id}",
                {"mode": "resume", "stage": None},
            )
        except urllib.error.HTTPError as error:
            if error.code != 409:
                raise
    requeues[project_id] = requeues.get(project_id, 0) + 1
    if category == "infrastructure" or requeues[project_id] >= maximum:
        _request(base_url, "POST", "/api/queue/pause")
        print(
            f"{project_id}: queue paused after {category} failure; resume point preserved",
            flush=True,
        )
    else:
        print(
            f"{project_id}: transient failure requeued for resume "
            f"({requeues[project_id]}/{maximum})",
            flush=True,
        )


def _request(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = None
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        body = response.read()
    return json.loads(body.decode("utf-8")) if body else {}


def _dashboard_url() -> str:
    source = Path(__file__).resolve().parents[1] / ".dashboard-url"
    if source.is_file():
        value = source.read_text(encoding="utf-8").strip()
        if value:
            return value.rstrip("/")
    return "http://127.0.0.1:8765"


def _history_key(item: dict[str, Any]) -> str:
    return f"{item.get('id', '')}:{item.get('finished_at', '')}:{item.get('outcome', '')}"


if __name__ == "__main__":
    main()
