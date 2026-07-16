from __future__ import annotations

import errno
import json
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import PipelineConfig

STAGES = (
    "analysis",
    "storyboard",
    "images",
    "watermark",
    "motion",
    "video",
    "montage",
)

_CYRILLIC = str.maketrans(
    {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e",
        "ё": "e", "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k",
        "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
        "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts",
        "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
        "э": "e", "ю": "yu", "я": "ya",
    }
)

_REPLACE_RETRY_ERRNOS = {errno.EACCES, errno.EBUSY, errno.EPERM}
_REPLACE_RETRY_WINERRORS = {5, 32, 33}


def _retryable_file_error(error: OSError) -> bool:
    return (
        isinstance(error, PermissionError)
        or error.errno in _REPLACE_RETRY_ERRNOS
        or getattr(error, "winerror", None) in _REPLACE_RETRY_WINERRORS
    )


def _replace_with_retry(source: Path, target: Path, attempts: int = 30) -> None:
    for attempt in range(max(1, attempts)):
        try:
            os.replace(source, target)
            return
        except OSError as error:
            if not _retryable_file_error(error) or attempt + 1 >= attempts:
                raise
            time.sleep(min(0.5, 0.02 * (1.55**attempt)))


@contextmanager
def _interprocess_lock(path: Path, timeout: float = 30.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.1, timeout)
    handle = path.open("a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        if os.name == "nt":
            import msvcrt

            while not acquired:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for project lock: {path.name}")
                    time.sleep(0.025)
        else:
            import fcntl

            while not acquired:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for project lock: {path.name}")
                    time.sleep(0.025)
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slugify(value: str, fallback: str = "project") -> str:
    text = unicodedata.normalize("NFKD", value.strip().lower().translate(_CYRILLIC))
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:40] or fallback


@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def state(self) -> Path:
        return self.root / "project.json"

    @property
    def source(self) -> Path:
        return self.root / "source"

    def directory(self, name: str) -> Path:
        path = self.root / name
        path.mkdir(parents=True, exist_ok=True)
        return path


class ProjectStore:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.root = config.projects_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_root = self.root / ".project-locks"
        self._lock_root.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._master_lock = threading.RLock()

    def paths(self, project_id: str) -> ProjectPaths:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", project_id):
            raise ValueError("Invalid project id")
        path = (self.root / project_id).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("Project path escapes projects directory")
        return ProjectPaths(path)

    def _lock(self, project_id: str) -> threading.RLock:
        with self._master_lock:
            return self._locks.setdefault(project_id, threading.RLock())

    @contextmanager
    def _state_guard(self, project_id: str):
        with self._lock(project_id):
            with _interprocess_lock(self._lock_root / f"{project_id}.lock"):
                yield

    def create(
        self,
        title: str,
        brief: str,
        lyrics: str,
        audio_source: Path,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base_slug = slugify(title)
        project_id = f"{base_slug}-{timestamp}"
        suffix = 2
        while (self.root / project_id).exists():
            project_id = f"{base_slug}-{timestamp}-{suffix}"
            suffix += 1
        paths = self.paths(project_id)
        paths.source.mkdir(parents=True)
        extension = audio_source.suffix.lower() or ".audio"
        audio_target = paths.source / f"audio{extension}"
        shutil.copy2(audio_source, audio_target)
        (paths.source / "brief.txt").write_text(brief.strip(), encoding="utf-8")
        (paths.source / "lyrics.txt").write_text(lyrics.strip(), encoding="utf-8")
        vibe = str((settings or {}).get("vibe", "")).strip()
        (paths.source / "vibe.txt").write_text(vibe, encoding="utf-8")
        prefix = slugify(title).replace("-", "_").upper()[:24]
        state: dict[str, Any] = {
            "version": 3,
            "id": project_id,
            "title": title.strip() or "Untitled project",
            "prefix": prefix or "PROJECT",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "status": "ready",
            "current_stage": None,
            "stop_requested": False,
            "settings": {
                "scene_duration": 8.0,
                "min_scene_duration": 4.0,
                "aspect_ratio": "16:9",
                "style": "auto",
                "story_mode": "auto",
                "variation": 55,
                "edit_dynamics": 55,
                "anti_slop": True,
                **(settings or {}),
            },
            "inputs": {
                "audio": str(audio_target.relative_to(paths.root)),
                "brief": "source/brief.txt",
                "lyrics": "source/lyrics.txt",
                "vibe": "source/vibe.txt",
            },
            "analysis": {},
            "development": {
                "status": "pending",
                "treatment_text": brief.strip(),
                "transcription": {},
            },
            "visual_bible": {},
            "scenes": [],
            "stages": {
                stage: {
                    "status": "pending",
                    "started_at": None,
                    "completed_at": None,
                    "message": "",
                    "completed": 0,
                    "total": 0,
                }
                for stage in STAGES
            },
            "events": [],
            "errors": [],
            "artifacts": {},
        }
        with self._state_guard(project_id):
            self._write(paths.state, state)
        self.event(project_id, "info", "Project created")
        return self.load(project_id)

    def list(self) -> list[dict[str, Any]]:
        projects: list[dict[str, Any]] = []
        for state_path in self.root.glob("*/project.json"):
            try:
                with self._state_guard(state_path.parent.name):
                    state = self._read(state_path)
                stages = state.get("stages", {})
                completed = all(
                    stages.get(stage, {}).get("status") == "completed"
                    for stage in STAGES
                )
                projects.append(
                    {
                        "id": state["id"],
                        "title": state["title"],
                        "prefix": state["prefix"],
                        "status": "completed" if completed else state["status"],
                        "current_stage": None if completed else state.get("current_stage"),
                        "completed": completed,
                        "updated_at": state["updated_at"],
                    }
                )
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
        return sorted(projects, key=lambda item: item["updated_at"], reverse=True)

    def load(self, project_id: str) -> dict[str, Any]:
        with self._state_guard(project_id):
            return self._read(self.paths(project_id).state)

    def delete(self, project_id: str) -> dict[str, Any]:
        with self._state_guard(project_id):
            paths = self.paths(project_id)
            projects_root = self.root.resolve()
            project_root = paths.root.resolve()
            if project_root.parent != projects_root:
                raise ValueError("Project path is not a direct child of projects directory")
            state = self._read(paths.state)
            shutil.rmtree(project_root)
        with self._master_lock:
            self._locks.pop(project_id, None)
        return state

    def reset_pipeline(self, project_id: str) -> dict[str, Any]:
        generated_directories = (
            "prompts",
            "gemini_raw",
            "watermark_inputs",
            "images",
            "contact_sheets",
            "downloads",
            "syntx_queue",
            "videos",
            "draft",
            "output",
        )
        with self._state_guard(project_id):
            paths = self.paths(project_id)
            state = self._read(paths.state)
            brief_path = paths.root / state["inputs"]["brief"]
            brief = brief_path.read_text(encoding="utf-8").strip()
            previous_development = state.get("development", {})
            generated_brief = bool(previous_development.get("generated")) and not bool(
                previous_development.get("reviewed")
            )
            generated_treatment_path = paths.source / "director-treatment.md"
            if generated_brief:
                generated_treatment = (
                    generated_treatment_path.read_text(encoding="utf-8").strip()
                    if generated_treatment_path.is_file()
                    else brief
                )
                if generated_treatment:
                    self._write_text(
                        paths.source / "director-treatment.previous.md",
                        generated_treatment,
                    )
                self._write_text(brief_path, "")
                brief = ""
            generated_treatment_path.unlink(missing_ok=True)
            for name in generated_directories:
                target = (paths.root / name).resolve()
                if target.parent != paths.root.resolve():
                    raise ValueError("Generated path escapes project directory")
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
            (paths.root / "visual_bible.json").unlink(missing_ok=True)

            state["status"] = "ready"
            state["current_stage"] = None
            state["stop_requested"] = False
            state["analysis"] = {}
            state["development"] = {
                "status": "pending",
                "treatment_text": brief,
                "transcription": {},
                "generated": False,
                "reviewed": bool(brief),
            }
            state["visual_bible"] = {}
            state["scenes"] = []
            state["stages"] = {
                stage: {
                    "status": "pending",
                    "started_at": None,
                    "completed_at": None,
                    "message": "",
                    "completed": 0,
                    "total": 0,
                }
                for stage in STAGES
            }
            state["errors"] = []
            state["artifacts"] = {}
            state["updated_at"] = utc_now()
            self._write(paths.state, state)
            return deepcopy(state)

    def source_texts(self, project_id: str) -> dict[str, str]:
        with self._state_guard(project_id):
            paths = self.paths(project_id)
            state = self._read(paths.state)
            return {
                key: (paths.root / state["inputs"][key]).read_text(encoding="utf-8")
                for key in ("brief", "lyrics")
            }

    def write_source_texts(self, project_id: str, brief: str, lyrics: str) -> dict[str, Any]:
        with self._state_guard(project_id):
            paths = self.paths(project_id)
            state = self._read(paths.state)
            self._write_text(paths.root / state["inputs"]["brief"], brief.strip())
            self._write_text(paths.root / state["inputs"]["lyrics"], lyrics.strip())
            state.setdefault("development", {})["treatment_text"] = brief.strip()
            state["updated_at"] = utc_now()
            self._write(paths.state, state)
            return deepcopy(state)

    def update(
        self,
        project_id: str,
        updater: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        with self._state_guard(project_id):
            path = self.paths(project_id).state
            state = self._read(path)
            updater(state)
            state["updated_at"] = utc_now()
            self._write(path, state)
            return deepcopy(state)

    def set_stage(
        self,
        project_id: str,
        stage: str,
        status: str,
        message: str = "",
        completed: int | None = None,
        total: int | None = None,
    ) -> dict[str, Any]:
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")

        def mutate(state: dict[str, Any]) -> None:
            item = state["stages"][stage]
            item["status"] = status
            item["message"] = message
            if completed is not None:
                item["completed"] = completed
            if total is not None:
                item["total"] = total
            if status == "running" and not item.get("started_at"):
                item["started_at"] = utc_now()
            if status == "completed":
                item["completed_at"] = utc_now()
                if item.get("total"):
                    item["completed"] = item["total"]
            state["current_stage"] = stage if status == "running" else state.get("current_stage")
            if status == "running":
                state["status"] = "running"
            elif status == "failed":
                state["status"] = "failed"
            elif status == "stopped":
                state["status"] = "stopped"

        return self.update(project_id, mutate)

    def event(self, project_id: str, level: str, message: str) -> None:
        def mutate(state: dict[str, Any]) -> None:
            state["events"].append({"at": utc_now(), "level": level, "message": message})
            state["events"] = state["events"][-500:]
            if level == "error":
                state["errors"].append({"at": utc_now(), "message": message})
                state["errors"] = state["errors"][-100:]

        self.update(project_id, mutate)
        log_dir = self.paths(project_id).directory("logs")
        with (log_dir / "pipeline.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{utc_now()} [{level.upper()}] {message}\n")

    def request_stop(self, project_id: str, requested: bool = True) -> None:
        self.update(project_id, lambda state: state.__setitem__("stop_requested", requested))

    @staticmethod
    def scene_filename(state: dict[str, Any], index: int, suffix: str) -> str:
        return f"{state['prefix']}-{index:03d}{suffix.lower()}"

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        for attempt in range(20):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    return json.load(handle)
            except OSError as error:
                if not _retryable_file_error(error) or attempt >= 19:
                    raise
                time.sleep(min(0.25, 0.01 * (1.5**attempt)))
        raise RuntimeError(f"Could not read project state: {path}")

    @staticmethod
    def _write(path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(value, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(value)
                if value and not value.endswith("\n"):
                    handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            _replace_with_retry(temp, path)
        finally:
            temp.unlink(missing_ok=True)
