from __future__ import annotations

import threading
import traceback

from .audio import analyze_audio
from .comfy import ComfyWatermarkProcessor
from .config import PipelineConfig
from .development import DevelopmentService
from .export import OutputOrganizer
from .gemini import GeminiImageGenerator
from .images import create_contact_sheets
from .montage import MontageBuilder
from .state import STAGES, ProjectStore
from .storyboard import StoryboardService
from .syntx import SyntxBridge
from .transcription import transcribe_song


class PipelineStopped(RuntimeError):
    pass


class PipelineRunner:
    def __init__(self, config: PipelineConfig, store: ProjectStore) -> None:
        self.config = config
        self.store = store
        self._threads: dict[str, threading.Thread] = {}
        self._stops: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._execution_lock = threading.Lock()
        self._active_syntx: dict[str, SyntxBridge] = {}

    def start(
        self,
        project_id: str,
        stage: str | None = None,
        only_stage: bool = False,
    ) -> dict[str, str]:
        self.store.load(project_id)
        if stage is not None and stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        with self._lock:
            current = self._threads.get(project_id)
            if current and current.is_alive():
                raise RuntimeError("This project is already running")
            stop_event = threading.Event()
            self._stops[project_id] = stop_event
            self.store.request_stop(project_id, False)
            thread = threading.Thread(
                target=self._run,
                args=(project_id, stage, only_stage, stop_event),
                daemon=True,
                name=f"pipeline-{project_id}",
            )
            self._threads[project_id] = thread
            thread.start()
        return {"status": "started", "project_id": project_id}

    def stop(self, project_id: str) -> dict[str, str]:
        self.store.request_stop(project_id, True)
        with self._lock:
            event = self._stops.get(project_id)
            if event:
                event.set()
            bridge = self._active_syntx.get(project_id)
            if bridge:
                bridge.terminate()
        return {"status": "stopping", "project_id": project_id}

    def is_running(self, project_id: str) -> bool:
        with self._lock:
            thread = self._threads.get(project_id)
            return bool(thread and thread.is_alive())

    def wait(self, project_id: str, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._threads.get(project_id)
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _run(
        self,
        project_id: str,
        requested_stage: str | None,
        only_stage: bool,
        stop_event: threading.Event,
    ) -> None:
        with self._execution_lock:
            state = self.store.load(project_id)
            if requested_stage:
                start_index = STAGES.index(requested_stage)
            else:
                start_index = next(
                    (
                        index
                        for index, stage in enumerate(STAGES)
                        if state["stages"][stage]["status"] != "completed"
                    ),
                    len(STAGES),
                )
            selected = STAGES[start_index : start_index + 1] if only_stage else STAGES[start_index:]
            try:
                for stage in selected:
                    self._check_stop(project_id, stop_event)
                    if not requested_stage and self.store.load(project_id)["stages"][stage]["status"] == "completed":
                        continue
                    self._execute_stage(project_id, stage, stop_event)
                current = self.store.load(project_id)
                all_done = all(item["status"] == "completed" for item in current["stages"].values())

                def finish(data: dict) -> None:
                    data["status"] = "completed" if all_done else "ready"
                    data["current_stage"] = None
                    data["stop_requested"] = False

                self.store.update(project_id, finish)
                self.store.event(project_id, "info", "Pipeline completed" if all_done else "Stage completed")
            except PipelineStopped:
                current_stage = self.store.load(project_id).get("current_stage")
                if current_stage in STAGES:
                    self.store.set_stage(project_id, current_stage, "stopped", "Stopped by user")
                self.store.event(project_id, "warning", "Pipeline stopped by user")
            except Exception as error:
                current_stage = self.store.load(project_id).get("current_stage")
                detail = f"{type(error).__name__}: {error}"
                if current_stage in STAGES:
                    self.store.set_stage(project_id, current_stage, "failed", detail)
                self.store.event(project_id, "error", detail)
                trace_path = self.store.paths(project_id).directory("logs") / "last-error.txt"
                trace_path.write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                with self._lock:
                    self._active_syntx.pop(project_id, None)

    def _execute_stage(
        self,
        project_id: str,
        stage: str,
        stop_event: threading.Event,
    ) -> None:
        self.store.set_stage(project_id, stage, "running", "Starting")
        self.store.event(project_id, "info", f"Stage started: {stage}")

        def check() -> None:
            self._check_stop(project_id, stop_event)

        def log(message: str) -> None:
            self.store.event(project_id, "info", message)

        if stage == "analysis":
            state = self.store.load(project_id)
            audio = self.store.paths(project_id).root / state["inputs"]["audio"]
            source_texts = self.store.source_texts(project_id)
            lyrics = source_texts["lyrics"]
            if not lyrics.strip() and bool(self.config.get("whisper_enabled", True)):
                self.store.set_stage(
                    project_id,
                    stage,
                    "running",
                    "Распознаю вокал и таймкоды",
                    0,
                    3,
                )
                self.store.update(
                    project_id,
                    lambda data: data.setdefault("development", {}).__setitem__(
                        "status", "transcribing"
                    ),
                )
                transcription = transcribe_song(audio, self.config, check, log)
                lyrics = str(transcription.get("lrc", "")).strip()
                self.store.write_source_texts(project_id, source_texts["brief"], lyrics)
                self.store.update(
                    project_id,
                    lambda data, value=transcription: data.setdefault(
                        "development", {}
                    ).__setitem__("transcription", value),
                )
            elif lyrics.strip():
                self.store.update(
                    project_id,
                    lambda data: data.setdefault("development", {}).__setitem__(
                        "transcription", {"status": "provided"}
                    ),
                )
            self.store.set_stage(
                project_id,
                stage,
                "running",
                "Анализирую ритм, энергию и переходы",
                1,
                3,
            )
            analysis = analyze_audio(
                audio,
                lyrics,
                float(state["settings"].get("scene_duration", 8.0)),
                float(state["settings"].get("min_scene_duration", 4.0)),
                int(state["settings"].get("edit_dynamics", 55)),
            )

            def save_analysis(data: dict) -> None:
                existing = {int(item["index"]): item for item in data.get("scenes", [])}
                data["analysis"] = analysis
                data["scenes"] = [
                    {**existing.get(int(slot["index"]), {}), **slot}
                    for slot in analysis["scenes"]
                ]

            self.store.update(project_id, save_analysis)
            self.store.set_stage(
                project_id,
                stage,
                "running",
                "Пишу режиссёрскую концепцию",
                2,
                3,
            )
            self.store.update(
                project_id,
                lambda data: data.setdefault("development", {}).__setitem__(
                    "status", "writing"
                ),
            )
            DevelopmentService(self.config, self.store, project_id, log).create_treatment(
                analysis,
                lyrics,
                check,
            )
            self.store.set_stage(
                project_id,
                stage,
                "running",
                f"Концепция и {analysis['scene_count']} музыкальных слотов готовы",
                3,
                3,
            )
        elif stage == "storyboard":
            StoryboardService(self.config, self.store, project_id, log).create_storyboard(check)
        elif stage == "images":
            GeminiImageGenerator(self.config, self.store, project_id, log).generate_all(check)
        elif stage == "watermark":
            ComfyWatermarkProcessor(self.config, self.store, project_id, log).process_all(check)
        elif stage == "motion":
            state = self.store.load(project_id)
            sheets = create_contact_sheets(self.store.paths(project_id).root, state, maximum_sheets=2)
            self.store.update(
                project_id,
                lambda data: data.setdefault("artifacts", {}).__setitem__(
                    "contact_sheets",
                    [str(path.relative_to(self.store.paths(project_id).root)) for path in sheets],
                ),
            )
            StoryboardService(self.config, self.store, project_id, log).create_motion_prompts(
                sheets,
                check,
            )
        elif stage == "video":
            bridge = SyntxBridge(self.config, self.store, project_id, log)
            with self._lock:
                self._active_syntx[project_id] = bridge
            try:
                bridge.generate_all(check)
            finally:
                with self._lock:
                    self._active_syntx.pop(project_id, None)
        elif stage == "montage":
            MontageBuilder(self.config, self.store, project_id, log).build(check)
        self.store.set_stage(project_id, stage, "completed", "Completed")
        OutputOrganizer(self.store, project_id).sync()
        self.store.event(project_id, "info", f"Stage completed: {stage}")

    def _check_stop(self, project_id: str, stop_event: threading.Event) -> None:
        if stop_event.is_set() or self.store.load(project_id).get("stop_requested"):
            raise PipelineStopped("Stop requested")
