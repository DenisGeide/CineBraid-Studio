from __future__ import annotations

import json
import os
import threading
import time
import uuid
from copy import deepcopy
from typing import Any

from .directing import STORYBOARD_INTENT_VERSION
from .orchestrator import PipelineRunner
from .state import STAGES, ProjectStore, _replace_with_retry, utc_now

QUEUE_MODES = ("full", "resume", "stage")

_INFRASTRUCTURE_ERROR_TOKENS = (
    "no space left",
    "disk full",
    "out of memory",
    "cuda out of memory",
    "login required",
    "sign in required",
    "not authenticated",
    "profile is already in use",
    "browser profile is locked",
    "browser executable",
    "gemini sign-in",
    "gemini login",
    "comfyui server",
    "cuda is not available",
    "syntx profile",
    "connection refused",
    "insufficient credits",
    "недостаточно средств",
    "войдите в аккаунт",
)
_TRANSIENT_ERROR_TOKENS = (
    "permissionerror",
    "winerror 5",
    "winerror 32",
    "winerror 33",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "temporarily unavailable",
    "service unavailable",
    "target page, context or browser has been closed",
    "net::err_",
    "failed to fetch",
    "download failed",
    "remote disconnected",
    "econnreset",
    "отказано в доступе",
    "временно недоступ",
)
_PROJECT_ERROR_TOKENS = (
    "content policy",
    "prompt rejected",
    "moderation",
    "region blocked",
    "video generation failed",
    "image generation failed",
)


class QueueJobCancelled(RuntimeError):
    pass


def _requires_intent_rebuild(state: dict[str, Any]) -> bool:
    bible = state.get("visual_bible") or {}
    if not state.get("settings", {}).get("anti_slop", True) or not bible:
        return False
    try:
        version = int(bible.get("intent_contract_version", 0) or 0)
    except (TypeError, ValueError):
        version = 0
    return version < STORYBOARD_INTENT_VERSION


class PipelineQueue:
    def __init__(self, store: ProjectStore, runner: PipelineRunner) -> None:
        self.store = store
        self.runner = runner
        self.path = store.root / ".pipeline-queue.json"
        self._condition = threading.Condition(threading.RLock())
        self._shutdown = False
        self._paused = False
        self._pause_reason = ""
        self._pending: list[dict[str, Any]] = []
        self._active: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._updated_at = utc_now()
        self._restore()
        self._thread = threading.Thread(
            target=self._work,
            daemon=True,
            name="pipeline-queue",
        )
        self._thread.start()

    def enqueue(
        self,
        project_id: str,
        mode: str = "resume",
        stage: str | None = None,
    ) -> dict[str, Any]:
        state = self.store.load(project_id)
        mode, stage = self._validate_job(state, mode, stage)
        with self._condition:
            if self._contains_locked(project_id):
                raise RuntimeError("Project is already in the queue")
            if self.runner.is_running(project_id):
                raise RuntimeError("Project is already running")
            self._mark_queued(project_id)
            job = {
                "id": uuid.uuid4().hex,
                "project_id": project_id,
                "mode": mode,
                "stage": stage,
                "queued_at": utc_now(),
                "retry_count": 0,
                "deferred_count": 0,
            }
            self._pending.append(job)
            self._updated_at = utc_now()
            self._persist_locked()
            self._condition.notify_all()
        self.store.event(project_id, "info", self._queued_message(mode, stage))
        return self.describe(project_id) or {}

    def enqueue_all(self) -> dict[str, Any]:
        states: list[dict[str, Any]] = []
        for item in self.store.list():
            try:
                states.append(self.store.load(item["id"]))
            except (OSError, ValueError):
                continue
        states.sort(key=lambda item: (item.get("created_at", ""), item["id"]))
        added: list[str] = []
        for state in states:
            project_id = state["id"]
            if all(item["status"] == "completed" for item in state["stages"].values()):
                continue
            with self._condition:
                already_queued = self._contains_locked(project_id)
            if already_queued or self.runner.is_running(project_id):
                continue
            untouched = all(item["status"] == "pending" for item in state["stages"].values())
            try:
                self.enqueue(
                    project_id,
                    mode="full"
                    if untouched or _requires_intent_rebuild(state)
                    else "resume",
                )
                added.append(project_id)
            except (OSError, RuntimeError, ValueError):
                continue
        self.resume()
        return {"status": "queued", "added": added, "queue": self.snapshot()}

    def remove(self, project_id: str) -> dict[str, Any]:
        with self._condition:
            if self._active and self._active["project_id"] == project_id:
                raise RuntimeError("Stop the active project instead of removing it")
            before = len(self._pending)
            self._pending = [job for job in self._pending if job["project_id"] != project_id]
            if len(self._pending) == before:
                raise RuntimeError("Project is not waiting in the queue")
            self._updated_at = utc_now()
            self._persist_locked()
            self._condition.notify_all()
        self._restore_resting_status(project_id)
        self.store.event(project_id, "info", "Project removed from queue")
        return {"status": "removed", "project_id": project_id, "queue": self.snapshot()}

    def move(self, project_id: str, direction: str) -> dict[str, Any]:
        if direction not in {"up", "down"}:
            raise ValueError("Queue direction must be 'up' or 'down'")
        with self._condition:
            index = next(
                (
                    position
                    for position, job in enumerate(self._pending)
                    if job["project_id"] == project_id
                ),
                -1,
            )
            if index < 0:
                raise RuntimeError("Project is not waiting in the queue")
            target = index - 1 if direction == "up" else index + 1
            if target < 0 or target >= len(self._pending):
                return {"status": "unchanged", "project_id": project_id, "queue": self.snapshot()}
            self._pending[index], self._pending[target] = (
                self._pending[target],
                self._pending[index],
            )
            self._updated_at = utc_now()
            self._persist_locked()
            self._condition.notify_all()
        self.store.event(
            project_id,
            "info",
            f"Queue position changed: {target + 1}",
        )
        return {
            "status": "moved",
            "project_id": project_id,
            "position": target + 1,
            "queue": self.snapshot(),
        }

    def clear(self) -> dict[str, Any]:
        with self._condition:
            project_ids = [job["project_id"] for job in self._pending]
            self._pending = []
            self._updated_at = utc_now()
            self._persist_locked()
            self._condition.notify_all()
        for project_id in project_ids:
            self._restore_resting_status(project_id)
            self.store.event(project_id, "info", "Project removed from queue")
        return {"status": "cleared", "removed": project_ids, "queue": self.snapshot()}

    def pause(self) -> dict[str, Any]:
        with self._condition:
            self._paused = True
            self._pause_reason = "Paused by user"
            self._updated_at = utc_now()
            self._persist_locked()
        return self.snapshot()

    def resume(self) -> dict[str, Any]:
        with self._condition:
            self._paused = False
            self._pause_reason = ""
            self._updated_at = utc_now()
            self._persist_locked()
            self._condition.notify_all()
        return self.snapshot()

    def stop_project(self, project_id: str) -> dict[str, Any]:
        with self._condition:
            active = self._active if self._active and self._active["project_id"] == project_id else None
            pending = any(job["project_id"] == project_id for job in self._pending)
            if active:
                active["cancel_requested"] = True
                self._updated_at = utc_now()
                self._persist_locked()
        if active:
            if self.runner.is_running(project_id):
                return self.runner.stop(project_id)
            return {"status": "stopping", "project_id": project_id}
        if pending:
            return self.remove(project_id)
        if self.runner.is_running(project_id):
            return self.runner.stop(project_id)
        raise RuntimeError("Project is not running or queued")

    def contains(self, project_id: str) -> bool:
        with self._condition:
            return self._contains_locked(project_id)

    def accepting_new_projects(self) -> bool:
        with self._condition:
            return bool(self._active or self._pending)

    def describe(self, project_id: str) -> dict[str, Any] | None:
        snapshot = self.snapshot()
        active = snapshot.get("active")
        if active and active["project_id"] == project_id:
            return active
        return next(
            (item for item in snapshot["pending"] if item["project_id"] == project_id),
            None,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            active = self._public_job(self._active, 0, "active") if self._active else None
            pending = [
                self._public_job(job, index, "pending")
                for index, job in enumerate(self._pending, start=1)
            ]
            return {
                "paused": self._paused,
                "pause_reason": self._pause_reason,
                "active": active,
                "pending": pending,
                "pending_count": len(pending),
                "total": len(pending) + (1 if active else 0),
                "accepting_new": bool(active or pending),
                "updated_at": self._updated_at,
                "history": deepcopy(self._history[-20:]),
            }

    def decorate_projects(self, projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        queue = self.snapshot()
        positions: dict[str, dict[str, Any]] = {}
        if queue["active"]:
            positions[queue["active"]["project_id"]] = queue["active"]
        positions.update({item["project_id"]: item for item in queue["pending"]})
        decorated: list[dict[str, Any]] = []
        for list_index, project in enumerate(projects):
            item = dict(project)
            item["queue"] = positions.get(item["id"])
            item["running"] = self.runner.is_running(item["id"])
            item["completed"] = bool(
                item.get("completed") or item.get("status") == "completed"
            )
            item["_list_index"] = list_index
            decorated.append(item)
        decorated.sort(
            key=lambda item: (
                0 if item["queue"] else (2 if item["completed"] else 1),
                item["queue"]["position"] if item["queue"] else 0,
                item["_list_index"],
            ),
        )
        for item in decorated:
            item.pop("_list_index", None)
        return decorated

    def wait_idle(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._active or self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(min(remaining, 0.2))
            return True

    def shutdown(self, timeout: float = 1.0) -> None:
        with self._condition:
            self._shutdown = True
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _work(self) -> None:
        while True:
            with self._condition:
                while not self._shutdown and (self._paused or not self._pending):
                    self._condition.wait()
                if self._shutdown:
                    return
                job = self._pending.pop(0)
                job["started_at"] = utc_now()
                self._active = job
                self._updated_at = utc_now()
                self._persist_locked()
            outcome = "failed"
            message = "Queue job did not start"
            failure_category = "project"
            failure_detail = ""
            requeue_position = ""
            pause_reason = ""
            project_id = job["project_id"]
            try:
                outcome, message, failure_category, failure_detail = (
                    self._run_with_recovery(job)
                )
                if outcome == "failed" and failure_category == "transient":
                    with self._condition:
                        has_other_projects = bool(self._pending)
                    maximum_deferrals = max(
                        0,
                        int(self.store.config.get("queue_transient_deferrals", 1)),
                    )
                    if (
                        has_other_projects
                        and int(job.get("deferred_count", 0)) < maximum_deferrals
                    ):
                        requeue_position = "end"
                        outcome = "deferred"
                        message = (
                            "Technical error persisted; project moved to the end of the queue"
                        )
                    else:
                        requeue_position = "front"
                        outcome = "waiting"
                        pause_reason = (
                            "Repeated technical failure requires attention: "
                            f"{failure_detail[-500:]}"
                        )
                        message = "Queue paused after repeated technical failure"
                elif outcome == "failed" and failure_category == "infrastructure":
                    requeue_position = "front"
                    outcome = "waiting"
                    pause_reason = (
                        "Infrastructure is unavailable: " f"{failure_detail[-500:]}"
                    )
                    message = "Queue paused until infrastructure is restored"
            except QueueJobCancelled:
                outcome = "stopped"
                message = "Project stopped before stage launch; queue continued"
                try:
                    self.store.update(
                        project_id,
                        lambda state: state.update(
                            {"status": "stopped", "current_stage": None, "stop_requested": False}
                        ),
                    )
                    self.store.event(project_id, "warning", message)
                except (OSError, ValueError):
                    pass
            except Exception as error:
                message = f"Queue error: {type(error).__name__}: {error}"
                failure_detail = message
                failure_category = self._failure_category(message)
                if failure_category == "transient":
                    with self._condition:
                        has_other_projects = bool(self._pending)
                    if has_other_projects:
                        requeue_position = "end"
                        outcome = "deferred"
                        message = "Technical queue error; project moved to the end of the queue"
                    else:
                        requeue_position = "front"
                        outcome = "waiting"
                        pause_reason = f"Repeated queue error requires attention: {message}"
                        message = "Queue paused after a technical queue error"
                elif failure_category == "infrastructure":
                    requeue_position = "front"
                    outcome = "waiting"
                    pause_reason = f"Infrastructure is unavailable: {message}"
                    message = "Queue paused until infrastructure is restored"
                try:
                    self.store.update(
                        project_id,
                        lambda state: state.update(
                            {"status": "failed", "current_stage": None}
                        ),
                    )
                    self.store.event(project_id, "error", message)
                except (OSError, ValueError):
                    pass
            finally:
                requeued: dict[str, Any] | None = None
                if requeue_position:
                    requeued = self._resumable_job(job)
                    if requeue_position == "end":
                        requeued["deferred_count"] = int(job.get("deferred_count", 0)) + 1
                    self._mark_queued(project_id)
                    try:
                        self.store.event(project_id, "warning", message)
                    except (OSError, ValueError):
                        pass
                finished = {
                    **job,
                    "finished_at": utc_now(),
                    "outcome": outcome,
                    "message": message,
                    "failure_category": failure_category if failure_detail else "",
                }
                with self._condition:
                    self._history.append(finished)
                    self._history = self._history[-50:]
                    self._active = None
                    if requeued is not None:
                        if requeue_position == "front":
                            self._pending.insert(0, requeued)
                        else:
                            self._pending.append(requeued)
                    if pause_reason:
                        self._paused = True
                        self._pause_reason = pause_reason
                    self._updated_at = utc_now()
                    self._persist_locked()
                    self._condition.notify_all()

    def _run_with_recovery(
        self,
        job: dict[str, Any],
    ) -> tuple[str, str, str, str]:
        project_id = job["project_id"]
        transient_limit = max(
            0,
            int(self.store.config.get("queue_transient_retries", 3)),
        )
        infrastructure_limit = max(
            0,
            int(self.store.config.get("queue_infrastructure_retries", 1)),
        )
        attempt = 0
        full_reset_done = bool(job.get("full_reset_done", False))
        while True:
            self._check_job_cancelled(job)
            if job["mode"] == "full" and not full_reset_done:
                self.store.reset_pipeline(project_id)
                self.store.event(project_id, "info", "Full run reset completed")
                full_reset_done = True
                job["full_reset_done"] = True
            self._check_job_cancelled(job)
            if attempt == 0:
                self.store.event(project_id, "info", self._started_message(job))
            else:
                self.store.event(
                    project_id,
                    "warning",
                    f"Automatic recovery attempt {attempt}",
                )
            try:
                if job["mode"] == "stage":
                    self.runner.start(project_id, stage=job["stage"], only_stage=True)
                else:
                    self.runner.start(project_id)
                if job.get("cancel_requested"):
                    self.runner.stop(project_id)
                self.runner.wait(project_id)
                state = self.store.load(project_id)
                outcome = state.get("status", "ready")
                detail = self._failure_detail(state) if outcome == "failed" else ""
            except QueueJobCancelled:
                raise
            except Exception as error:
                outcome = "failed"
                detail = f"{type(error).__name__}: {error}"
                self._record_queue_failure(project_id, detail)
            message = self._outcome_message(outcome)
            if outcome != "failed":
                self.store.event(project_id, "info", message)
                return outcome, message, "", ""
            category = self._failure_category(detail)
            retry_limit = (
                infrastructure_limit if category == "infrastructure" else transient_limit
            )
            if category == "project" or attempt >= retry_limit:
                self.store.event(project_id, "info", message)
                return outcome, message, category, detail
            attempt += 1
            job["retry_count"] = int(job.get("retry_count", 0)) + 1
            job["last_error"] = detail[-1000:]
            self._prepare_retry(project_id, detail, attempt, retry_limit)
            with self._condition:
                self._updated_at = utc_now()
                self._persist_locked()
            retry_base = max(
                0.0,
                float(self.store.config.get("queue_retry_base_seconds", 1.5)),
            )
            retry_max = max(
                retry_base,
                float(self.store.config.get("queue_retry_max_seconds", 15.0)),
            )
            delay = min(retry_max, retry_base * (2 ** (attempt - 1)))
            self._wait_retry(job, delay)

    def _prepare_retry(
        self,
        project_id: str,
        detail: str,
        attempt: int,
        retry_limit: int,
    ) -> None:
        def recover(state: dict[str, Any]) -> None:
            state["status"] = "queued"
            state["current_stage"] = None
            state["stop_requested"] = False

        self.store.update(project_id, recover)
        self.store.event(
            project_id,
            "warning",
            f"Recoverable error; retry {attempt}/{retry_limit}: {detail[-500:]}",
        )

    def _wait_retry(self, job: dict[str, Any], seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            self._check_job_cancelled(job)
            with self._condition:
                if self._shutdown:
                    raise QueueJobCancelled("Queue is shutting down")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))

    def _record_queue_failure(self, project_id: str, detail: str) -> None:
        try:
            self.store.update(
                project_id,
                lambda state: state.update({"status": "failed", "current_stage": None}),
            )
            self.store.event(project_id, "error", f"Queue error: {detail}")
        except (OSError, ValueError):
            pass

    @staticmethod
    def _failure_detail(state: dict[str, Any]) -> str:
        errors = state.get("errors", [])
        if errors:
            return str(errors[-1].get("message", ""))
        current = state.get("current_stage")
        if current in STAGES:
            return str(state.get("stages", {}).get(current, {}).get("message", ""))
        for stage in reversed(STAGES):
            item = state.get("stages", {}).get(stage, {})
            if item.get("status") == "failed":
                return str(item.get("message", ""))
        return ""

    @staticmethod
    def _failure_category(message: str) -> str:
        value = str(message or "").casefold()
        if any(token in value for token in _PROJECT_ERROR_TOKENS):
            return "project"
        if any(token in value for token in _INFRASTRUCTURE_ERROR_TOKENS):
            return "infrastructure"
        if any(token in value for token in _TRANSIENT_ERROR_TOKENS):
            return "transient"
        return "project"

    @staticmethod
    def _resumable_job(job: dict[str, Any]) -> dict[str, Any]:
        mode = "stage" if job.get("mode") == "stage" else "resume"
        return {
            "id": str(job.get("id") or uuid.uuid4().hex),
            "project_id": job["project_id"],
            "mode": mode,
            "stage": job.get("stage") if mode == "stage" else None,
            "queued_at": utc_now(),
            "retry_count": 0,
            "deferred_count": int(job.get("deferred_count", 0)),
            "full_reset_done": True,
        }

    def _validate_job(
        self,
        state: dict[str, Any],
        mode: str,
        stage: str | None,
    ) -> tuple[str, str | None]:
        if mode not in QUEUE_MODES:
            raise ValueError("Unknown queue mode")
        if mode != "full" and _requires_intent_rebuild(state):
            raise RuntimeError(
                "Проект создан по старой режиссёрской логике. Выберите «Полный запуск "
                "с нуля», чтобы заново собрать концепцию, кадры и видео без смешивания "
                "со старыми результатами"
            )
        if mode != "stage":
            stage = None
        elif stage not in STAGES:
            raise ValueError("Unknown stage")
        if mode == "resume" and all(
            item["status"] == "completed" for item in state["stages"].values()
        ):
            raise RuntimeError("Project is already completed; use a full run to rebuild it")
        if mode == "stage" and stage:
            index = STAGES.index(stage)
            missing = [
                key
                for key in STAGES[:index]
                if state["stages"][key]["status"] != "completed"
            ]
            if missing:
                raise RuntimeError(f"Complete the previous stage first: {missing[0]}")
        return mode, stage

    def _restore(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            return
        self._paused = bool(payload.get("paused", False))
        self._pause_reason = str(payload.get("pause_reason", ""))
        self._history = list(payload.get("history", []))[-50:]
        candidates: list[dict[str, Any]] = []
        interrupted = payload.get("active")
        if isinstance(interrupted, dict):
            if interrupted.get("cancel_requested"):
                self._mark_cancelled(str(interrupted.get("project_id", "")))
            else:
                recovered = dict(interrupted)
                recovered["mode"] = "resume"
                recovered["stage"] = None
                recovered["queued_at"] = utc_now()
                recovered.pop("started_at", None)
                candidates.append(recovered)
                self._recover_project(str(recovered.get("project_id", "")))
        candidates.extend(item for item in payload.get("pending", []) if isinstance(item, dict))
        seen: set[str] = set()
        for job in candidates:
            project_id = str(job.get("project_id", ""))
            if not project_id or project_id in seen:
                continue
            try:
                state = self.store.load(project_id)
                mode, stage = self._validate_job(
                    state,
                    str(job.get("mode", "resume")),
                    job.get("stage"),
                )
            except (OSError, RuntimeError, ValueError):
                self._restore_resting_status(project_id)
                continue
            seen.add(project_id)
            self._pending.append(
                {
                    "id": str(job.get("id") or uuid.uuid4().hex),
                    "project_id": project_id,
                    "mode": mode,
                    "stage": stage,
                    "queued_at": str(job.get("queued_at") or utc_now()),
                    "retry_count": int(job.get("retry_count", 0)),
                    "deferred_count": int(job.get("deferred_count", 0)),
                    "full_reset_done": bool(job.get("full_reset_done", False)),
                }
            )
            self._mark_queued(project_id)
        self._updated_at = utc_now()
        self._persist_locked()

    def _recover_project(self, project_id: str) -> None:
        if not project_id:
            return
        try:
            state = self.store.load(project_id)
        except (OSError, ValueError):
            return
        current = state.get("current_stage")

        def recover(data: dict[str, Any]) -> None:
            if current in STAGES and data["stages"][current]["status"] == "running":
                data["stages"][current]["status"] = "stopped"
                data["stages"][current]["message"] = "Dashboard restarted; stage will resume"
            data["status"] = "queued"
            data["current_stage"] = None
            data["stop_requested"] = False

        self.store.update(project_id, recover)

    def _mark_cancelled(self, project_id: str) -> None:
        if not project_id:
            return
        try:
            self.store.update(
                project_id,
                lambda state: state.update(
                    {"status": "stopped", "current_stage": None, "stop_requested": False}
                ),
            )
        except (OSError, ValueError):
            return

    @staticmethod
    def _check_job_cancelled(job: dict[str, Any]) -> None:
        if job.get("cancel_requested"):
            raise QueueJobCancelled("Queue job was cancelled")

    def _contains_locked(self, project_id: str) -> bool:
        return bool(
            (self._active and self._active["project_id"] == project_id)
            or any(job["project_id"] == project_id for job in self._pending)
        )

    def _mark_queued(self, project_id: str) -> None:
        try:
            self.store.update(
                project_id,
                lambda state: state.update(
                    {"status": "queued", "current_stage": None, "stop_requested": False}
                ),
            )
        except (OSError, ValueError):
            return

    def _restore_resting_status(self, project_id: str) -> None:
        def restore(state: dict[str, Any]) -> None:
            statuses = [item["status"] for item in state["stages"].values()]
            if statuses and all(status == "completed" for status in statuses):
                state["status"] = "completed"
            elif "failed" in statuses:
                state["status"] = "failed"
            elif "stopped" in statuses:
                state["status"] = "stopped"
            else:
                state["status"] = "ready"
            state["current_stage"] = None
            state["stop_requested"] = False

        try:
            self.store.update(project_id, restore)
        except (OSError, ValueError):
            return

    def _public_job(
        self,
        job: dict[str, Any] | None,
        position: int,
        status: str,
    ) -> dict[str, Any]:
        if not job:
            return {}
        title = job["project_id"]
        prefix = ""
        try:
            state = self.store.load(job["project_id"])
            title = state["title"]
            prefix = state["prefix"]
        except (OSError, ValueError):
            pass
        return {
            "id": job["id"],
            "project_id": job["project_id"],
            "title": title,
            "prefix": prefix,
            "mode": job["mode"],
            "stage": job.get("stage"),
            "position": position,
            "status": status,
            "queued_at": job.get("queued_at"),
            "started_at": job.get("started_at"),
            "retry_count": int(job.get("retry_count", 0)),
            "deferred_count": int(job.get("deferred_count", 0)),
            "last_error": str(job.get("last_error", "")),
        }

    def _persist_locked(self) -> None:
        payload = {
            "version": 2,
            "paused": self._paused,
            "pause_reason": self._pause_reason,
            "active": self._active,
            "pending": self._pending,
            "history": self._history,
            "updated_at": self._updated_at,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f"{self.path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _queued_message(mode: str, stage: str | None) -> str:
        if mode == "full":
            return "Full run added to queue"
        if mode == "stage":
            return f"Stage added to queue: {stage}"
        return "Project resume added to queue"

    @staticmethod
    def _started_message(job: dict[str, Any]) -> str:
        if job["mode"] == "full":
            return "Queue started full project run"
        if job["mode"] == "stage":
            return f"Queue started stage: {job['stage']}"
        return "Queue resumed project"

    @staticmethod
    def _outcome_message(outcome: str) -> str:
        return {
            "completed": "Project completed",
            "ready": "Requested stage completed",
            "failed": "Project failed; queue continued",
            "stopped": "Project stopped; queue continued",
            "deferred": "Project deferred; queue continued",
            "waiting": "Queue paused and project kept for resume",
        }.get(outcome, f"Project finished with status: {outcome}")
