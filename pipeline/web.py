from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from typing import Annotated, AsyncIterator, Callable, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audio import align_lyrics
from .config import PipelineConfig, load_pipeline_config
from .directing import ASPECT_RATIOS, STORY_MODES, STYLE_PROFILES, clamp_setting
from .export import OutputOrganizer
from .gemini import GeminiLoginManager, gemini_profile_ready
from .orchestrator import PipelineRunner
from .queue import PipelineQueue
from .state import STAGES, ProjectStore
from .transcription import transcribe_vibe_note
from .vibe import clean_vibe_text, suggest_song_vibes


class DevelopmentUpdate(BaseModel):
    brief: str = Field(max_length=120_000)
    lyrics: str = Field(max_length=80_000)


class QueueLaunch(BaseModel):
    mode: str = "resume"
    stage: str | None = None


class QueueMove(BaseModel):
    direction: Literal["up", "down"]


async def _save_temporary_upload(
    upload: UploadFile,
    maximum_mb: int,
    fallback_suffix: str,
) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if not suffix or len(suffix) > 12 or not suffix[1:].isalnum():
        suffix = fallback_suffix
    maximum_bytes = max(1, int(maximum_mb)) * 1024 * 1024
    target: Path | None = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            target = Path(temporary.name)
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > maximum_bytes:
                    raise HTTPException(413, f"Audio file exceeds {maximum_mb} MB")
                temporary.write(chunk)
        if total < 256:
            raise HTTPException(400, "Audio file is empty")
        return target
    except BaseException:
        if target:
            target.unlink(missing_ok=True)
        raise


def _filter_benign_windows_resets() -> Callable[[], None]:
    if os.name != "nt":
        return lambda: None

    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def handler(active_loop: asyncio.AbstractEventLoop, context: dict) -> None:
        error = context.get("exception")
        message = str(context.get("message", ""))
        if (
            isinstance(error, ConnectionResetError)
            and getattr(error, "winerror", None) == 10054
            and "_ProactorBasePipeTransport._call_connection_lost" in message
        ):
            return
        if previous:
            previous(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(handler)

    def restore() -> None:
        if loop.get_exception_handler() is handler:
            loop.set_exception_handler(previous)

    return restore


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    restore_exception_handler = _filter_benign_windows_resets()
    try:
        yield
    finally:
        pipeline_queue = getattr(app.state, "pipeline_queue", None)
        if pipeline_queue is not None:
            pipeline_queue.shutdown()
        restore_exception_handler()


def create_app(config: PipelineConfig | None = None) -> FastAPI:
    cfg = config or load_pipeline_config()
    store = ProjectStore(cfg)
    runner = PipelineRunner(cfg, store)
    pipeline_queue = PipelineQueue(store, runner)
    gemini_login = GeminiLoginManager(cfg)
    vibe_transcription_lock = asyncio.Lock()
    app = FastAPI(title="CineBraid Studio", version="0.1.0", lifespan=_lifespan)
    app.state.pipeline_queue = pipeline_queue
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/system")
    def system() -> dict:
        comfy_root = cfg.path("comfy_root")
        return {
            "codex": bool(shutil.which(str(cfg.get("codex_command", "codex")))),
            "gemini_profile": gemini_profile_ready(cfg),
            "gemini_login": gemini_login.result(),
            "comfy": (comfy_root / "ComfyUI" / "main.py").exists(),
            "syntx_profile": cfg.path("syntx_profile_dir").exists(),
        }

    @app.post("/api/vibe/suggest")
    async def suggest_vibe(audio: UploadFile = File(...)) -> dict:
        temporary_path: Path | None = None
        try:
            temporary_path = await _save_temporary_upload(
                audio,
                int(cfg.get("vibe_audio_max_mb", 250)),
                ".audio",
            )
            return await asyncio.to_thread(suggest_song_vibes, temporary_path)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(422, str(error)) from error
        finally:
            await audio.close()
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

    @app.post("/api/vibe/transcribe")
    async def transcribe_vibe(audio: UploadFile = File(...)) -> dict:
        temporary_path: Path | None = None
        try:
            temporary_path = await _save_temporary_upload(
                audio,
                int(cfg.get("vibe_note_max_mb", 32)),
                ".webm",
            )
            async with vibe_transcription_lock:
                return await asyncio.to_thread(transcribe_vibe_note, temporary_path, cfg)
        except RuntimeError as error:
            raise HTTPException(422, str(error)) from error
        finally:
            await audio.close()
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

    @app.get("/api/projects")
    def projects() -> list[dict]:
        return pipeline_queue.decorate_projects(store.list())

    @app.get("/api/queue")
    def queue_status() -> dict:
        return pipeline_queue.snapshot()

    @app.post("/api/queue/run-all")
    def queue_all_projects() -> dict:
        return pipeline_queue.enqueue_all()

    @app.post("/api/queue/pause")
    def pause_queue() -> dict:
        return pipeline_queue.pause()

    @app.post("/api/queue/resume")
    def resume_queue() -> dict:
        return pipeline_queue.resume()

    @app.delete("/api/queue")
    def clear_queue() -> dict:
        return pipeline_queue.clear()

    @app.post("/api/queue/projects/{project_id}")
    def enqueue_project(project_id: str, payload: QueueLaunch) -> dict:
        try:
            queued = pipeline_queue.enqueue(project_id, payload.mode, payload.stage)
            return {"status": "queued", "project_id": project_id, "queue_item": queued}
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.delete("/api/queue/projects/{project_id}")
    def dequeue_project(project_id: str) -> dict:
        try:
            return pipeline_queue.remove(project_id)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/queue/projects/{project_id}/move")
    def move_queued_project(project_id: str, payload: QueueMove) -> dict:
        try:
            return pipeline_queue.move(project_id, payload.direction)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/projects")
    async def create_project(
        title: Annotated[str, Form()],
        brief: Annotated[str, Form()] = "",
        lyrics: Annotated[str, Form()] = "",
        scene_duration: Annotated[float, Form()] = 8.0,
        aspect_ratio: Annotated[str, Form()] = "16:9",
        style: Annotated[str, Form()] = "auto",
        story_mode: Annotated[str, Form()] = "auto",
        vibe: Annotated[str, Form()] = "",
        variation: Annotated[int, Form()] = 55,
        edit_dynamics: Annotated[int, Form()] = 55,
        anti_slop: Annotated[bool, Form()] = True,
        audio: UploadFile = File(...),
    ) -> dict:
        if not title.strip():
            raise HTTPException(400, "Title is required")
        if not 4.0 <= scene_duration <= 8.0:
            raise HTTPException(400, "Scene duration must be between 4 and 8 seconds")
        if aspect_ratio not in ASPECT_RATIOS:
            raise HTTPException(400, "Unsupported aspect ratio")
        if style not in STYLE_PROFILES:
            raise HTTPException(400, "Unsupported visual style")
        if story_mode not in STORY_MODES:
            raise HTTPException(400, "Unsupported story mode")
        if not 0 <= variation <= 100 or not 0 <= edit_dynamics <= 100:
            raise HTTPException(400, "Creative controls must be between 0 and 100")
        suffix = Path(audio.filename or "audio.bin").suffix[:12]
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
                temporary_path = Path(temporary.name)
                while chunk := await audio.read(1024 * 1024):
                    temporary.write(chunk)
            if temporary_path.stat().st_size < 1024:
                raise HTTPException(400, "Audio file is empty")
            vibe_text = clean_vibe_text(vibe)
            vibe_source = "user"
            if not vibe_text:
                try:
                    suggestion = await asyncio.to_thread(suggest_song_vibes, temporary_path)
                    vibe_text = clean_vibe_text(suggestion["suggestions"][0]["text"])
                    vibe_source = "automatic"
                except (KeyError, IndexError, RuntimeError, ValueError):
                    vibe_source = "director"
            state = store.create(
                title,
                brief,
                lyrics,
                temporary_path,
                {
                    "scene_duration": scene_duration,
                    "min_scene_duration": float(cfg.get("min_scene_duration", 4.0)),
                    "aspect_ratio": aspect_ratio,
                    "style": style,
                    "story_mode": story_mode,
                    "vibe": vibe_text,
                    "vibe_source": vibe_source,
                    "variation": clamp_setting(variation),
                    "edit_dynamics": clamp_setting(edit_dynamics),
                    "anti_slop": bool(anti_slop),
                },
            )
            OutputOrganizer(store, state["id"]).sync()
            if pipeline_queue.accepting_new_projects():
                pipeline_queue.enqueue(state["id"], mode="full")
            state = store.load(state["id"])
            state["running"] = runner.is_running(state["id"])
            state["queue"] = pipeline_queue.describe(state["id"])
            return state
        finally:
            await audio.close()
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

    @app.get("/api/projects/{project_id}")
    def project(project_id: str) -> dict:
        try:
            state = store.load(project_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Project not found") from None
        state["running"] = runner.is_running(project_id)
        state["queue"] = pipeline_queue.describe(project_id)
        state["content"] = store.source_texts(project_id)
        return state

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str, confirm: str = "") -> dict:
        if confirm != project_id:
            raise HTTPException(400, "Deletion confirmation does not match the project")
        try:
            state = store.load(project_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Project not found") from None
        if runner.is_running(project_id) or pipeline_queue.contains(project_id):
            raise HTTPException(409, "Stop or remove the project from the queue before deleting it")
        try:
            store.delete(project_id)
        except ValueError:
            raise HTTPException(404, "Project not found") from None
        except OSError as error:
            raise HTTPException(409, "Close open project files and try deleting again") from error
        return {"status": "deleted", "id": project_id, "title": state["title"]}

    @app.put("/api/projects/{project_id}/development")
    def update_development(project_id: str, payload: DevelopmentUpdate) -> dict:
        try:
            state = store.load(project_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Project not found") from None
        if runner.is_running(project_id) or pipeline_queue.contains(project_id):
            raise HTTPException(409, "Wait for the current stage to finish")
        production_started = any(
            state["stages"][stage]["status"] != "pending"
            for stage in ("images", "watermark", "motion", "video", "montage")
        )
        if production_started:
            raise HTTPException(409, "Concept editing is locked after production starts")

        current = store.source_texts(project_id)
        changed = current["brief"].strip() != payload.brief.strip() or current[
            "lyrics"
        ].strip() != payload.lyrics.strip()
        invalidate_storyboard = (
            changed and state["stages"]["storyboard"]["status"] != "pending"
        )
        store.write_source_texts(project_id, payload.brief, payload.lyrics)

        def mutate(data: dict) -> None:
            data.setdefault("development", {})["status"] = "ready"
            data["development"]["reviewed"] = True
            data["development"]["generated"] = False
            data["development"]["intent_contract_version"] = 2
            data["development"]["treatment_text"] = payload.brief.strip()
            if data.get("analysis"):
                data["analysis"] = align_lyrics(data["analysis"], payload.lyrics)
                existing = {int(item["index"]): item for item in data.get("scenes", [])}
                data["scenes"] = [
                    {**existing.get(int(slot["index"]), {}), **slot}
                    for slot in data["analysis"].get("scenes", [])
                ]
            if invalidate_storyboard:
                data["visual_bible"] = {}
                data.setdefault("artifacts", {}).pop("editorial_plan", None)
                base_scenes = deepcopy(
                    data.get("analysis", {}).get("base_scenes")
                    or data.get("analysis", {}).get("scenes", [])
                )
                data["analysis"]["scenes"] = base_scenes
                data["analysis"]["scene_count"] = len(base_scenes)
                data["analysis"]["editorial_split_count"] = 0
                data["scenes"] = deepcopy(base_scenes)
                item = data["stages"]["storyboard"]
                item.update(
                    {
                        "status": "pending",
                        "started_at": None,
                        "completed_at": None,
                        "message": "",
                        "completed": 0,
                        "total": 0,
                    }
                )
                data["status"] = "ready"

        updated = store.update(project_id, mutate)
        if invalidate_storyboard:
            paths = store.paths(project_id)
            (paths.root / "visual_bible.json").unlink(missing_ok=True)
            prompt_dir = paths.root / "prompts/image"
            if prompt_dir.is_dir():
                for prompt_path in prompt_dir.glob("*.txt"):
                    prompt_path.unlink()
        OutputOrganizer(store, project_id).sync()
        updated["running"] = False
        updated["queue"] = None
        updated["content"] = store.source_texts(project_id)
        return updated

    @app.post("/api/projects/{project_id}/run")
    def run_project(project_id: str) -> dict:
        try:
            return pipeline_queue.enqueue(project_id, mode="resume")
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/projects/{project_id}/resume")
    def resume_project(project_id: str) -> dict:
        try:
            return pipeline_queue.enqueue(project_id, mode="resume")
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/projects/{project_id}/stages/{stage}")
    def run_stage(project_id: str, stage: str) -> dict:
        if stage not in STAGES:
            raise HTTPException(404, "Stage not found")
        try:
            return pipeline_queue.enqueue(project_id, mode="stage", stage=stage)
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/projects/{project_id}/stop")
    def stop_project(project_id: str) -> dict:
        try:
            return pipeline_queue.stop_project(project_id)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Project not found") from None
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/api/projects/{project_id}/media")
    def media(project_id: str, path: str) -> FileResponse:
        root = store.paths(project_id).root.resolve()
        target = (root / path).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(target)

    @app.post("/api/projects/{project_id}/open/{kind}")
    def open_project_path(project_id: str, kind: str) -> dict:
        choices = {
            "root": store.paths(project_id).root,
            "images": store.paths(project_id).directory("images"),
            "videos": store.paths(project_id).directory("videos"),
            "draft": store.paths(project_id).directory("draft"),
            "logs": store.paths(project_id).directory("logs"),
            "output": store.paths(project_id).directory("output"),
        }
        target = choices.get(kind)
        if target is None:
            raise HTTPException(404, "Folder not found")
        if kind == "output":
            target = OutputOrganizer(store, project_id).sync()
        if os.name == "nt":
            os.startfile(str(target))
        else:
            raise HTTPException(501, "Opening folders is only configured on Windows")
        return {"status": "opened", "path": str(target)}

    @app.post("/api/gemini/login")
    def login_gemini() -> dict:
        return gemini_login.start()

    return app
