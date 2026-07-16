from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from .config import load_pipeline_config
from .export import OutputOrganizer
from .montage import MontageBuilder
from .state import STAGES, ProjectStore
from .syntx import validate_video


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply montage branding to projects running in an older dashboard process."
    )
    parser.add_argument("--project-id", action="append", required=True)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-hours", type=float, default=36.0)
    args = parser.parse_args()
    config = load_pipeline_config()
    store = ProjectStore(config)
    pending = set(args.project_id)
    stable_files: dict[str, tuple[int, int, float]] = {}
    last_errors: dict[str, str] = {}
    deadline = time.monotonic() + max(1.0, args.timeout_hours) * 3600
    print(f"Branding watcher started for {len(pending)} projects", flush=True)
    while pending and time.monotonic() < deadline:
        for project_id in tuple(pending):
            paths = store.paths(project_id)
            final = _ready_base_draft(paths.root)
            if final is None:
                continue
            stat = final.stat()
            previous = stable_files.get(project_id)
            signature = (stat.st_size, stat.st_mtime_ns)
            if previous is None or previous[:2] != signature:
                stable_files[project_id] = (*signature, time.monotonic())
                continue
            if time.monotonic() - previous[2] < 12.0:
                continue
            try:
                state = store.load(project_id)
                artifacts = state.get("artifacts", {})
                if (
                    artifacts.get("branding", {}).get("applied")
                    and artifacts.get("davinci_fcpxml")
                    and int(artifacts.get("cinematic_edit_version", 0)) >= 3
                ):
                    pending.discard(project_id)
                    print(f"{project_id}: branding already applied", flush=True)
                    continue
                _apply_existing(config, store, project_id, state, final)
                pending.discard(project_id)
                last_errors.pop(project_id, None)
                print(f"{project_id}: intro and QR outro applied", flush=True)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                if last_errors.get(project_id) != message:
                    last_errors[project_id] = message
                    store.event(project_id, "error", f"Branding watcher: {message}")
                    print(f"{project_id}: {message}", flush=True)
        if pending:
            time.sleep(max(1.0, args.poll_seconds))
    if pending:
        print(f"Branding watcher timed out; pending: {', '.join(sorted(pending))}", flush=True)
        raise SystemExit(1)
    print("Branding watcher completed", flush=True)


def _ready_base_draft(project_root: Path) -> Path | None:
    prompt_dir = project_root / "prompts" / "motion"
    video_dir = project_root / "videos"
    draft_dir = project_root / "draft"
    if not prompt_dir.is_dir() or not video_dir.is_dir() or not draft_dir.is_dir():
        return None
    expected = {path.stem for path in prompt_dir.glob("*.txt") if path.is_file()}
    if not expected:
        return None
    videos = {
        path.stem: path
        for path in video_dir.glob("*.mp4")
        if path.is_file() and path.stat().st_size >= 100_000
    }
    if not expected.issubset(videos):
        return None
    candidates = [
        path
        for path in draft_dir.glob("*-DRAFT.mp4")
        if validate_video(path, 100_000)
    ]
    if not candidates:
        return None
    final = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    newest_video = max(videos[stem].stat().st_mtime_ns for stem in expected)
    if final.stat().st_mtime_ns < newest_video:
        return None
    return final


def _apply_existing(
    config: Any,
    store: ProjectStore,
    project_id: str,
    state: dict[str, Any],
    final: Any,
) -> None:
    def log(message: str) -> None:
        store.event(project_id, "info", message)

    try:
        MontageBuilder(config, store, project_id, log).build(lambda: None)
    except Exception:
        store.set_stage(
            project_id,
            "montage",
            "completed",
            "Base montage completed; cinematic post-processing will retry",
            len(state.get("scenes", [])),
            len(state.get("scenes", [])),
        )
        store.update(project_id, _settle_after_branding)
        raise
    store.set_stage(
        project_id,
        "montage",
        "completed",
        "Cinematic montage and DaVinci timeline completed",
        len(state.get("scenes", [])),
        len(state.get("scenes", [])),
    )
    def finish(data: dict[str, Any]) -> None:
        data.setdefault("artifacts", {}).setdefault("branding", {}).update(
            {"postprocessed_existing": True}
        )
        _settle_after_branding(data)

    store.update(project_id, finish)
    OutputOrganizer(store, project_id).sync()
    store.event(
        project_id,
        "info",
        "Cinematic edit, editable title, intro and fading QR outro added",
    )


def _settle_after_branding(state: dict[str, Any]) -> None:
    stages = state.get("stages", {})
    if all(
        stages.get(stage, {}).get("status") == "completed"
        for stage in STAGES
    ):
        state["status"] = "completed"
        state["current_stage"] = None
        state["stop_requested"] = False
    elif (
        state.get("current_stage") == "montage"
        and stages.get("montage", {}).get("status") == "completed"
    ):
        state["status"] = "ready"
        state["current_stage"] = None
        state["stop_requested"] = False


if __name__ == "__main__":
    main()
