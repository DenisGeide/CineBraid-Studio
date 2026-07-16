from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlparse

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .config import PipelineConfig
from .images import save_normalized_image, validate_generated_image
from .state import ProjectStore, utc_now


class ComfyProcessingError(RuntimeError):
    retryable = False
    requeue = False


class ComfyTransientError(ComfyProcessingError):
    retryable = True


class ComfyLostPromptError(ComfyTransientError):
    requeue = True


class ComfyWorkflowError(ComfyProcessingError):
    retryable = True
    requeue = True


class ComfyWatermarkProcessor:
    _STAGED_PREFIX = "SYNTX_"

    def __init__(
        self,
        config: PipelineConfig,
        store: ProjectStore,
        project_id: str,
        logger: Callable[[str], None],
    ) -> None:
        self.config = config
        self.store = store
        self.project_id = project_id
        self.paths = store.paths(project_id)
        self.logger = logger
        self.base_url = str(config.get("comfy_url", "http://127.0.0.1:8188")).rstrip("/")
        self.root = config.path("comfy_root", "C:/ComfyUI_windows_portable")
        self.process: subprocess.Popen[bytes] | None = None
        self.owned_server = False
        self.log_handle: Any | None = None
        self._workflow_profile: dict[str, Any] | None = None
        self._output_node_id = "19"
        self._announced_server = False
        self._ui_opened = False

    def process_all(self, stop: Callable[[], None]) -> None:
        state = self.store.load(self.project_id)
        scenes = state.get("scenes", [])
        total = len(scenes)
        if not total:
            raise RuntimeError("No storyboard scenes are available for watermark removal")
        aspect_ratio = str(state.get("settings", {}).get("aspect_ratio", "16:9"))
        completed = self._reconcile_completed(state, aspect_ratio)
        self.store.set_stage(
            self.project_id,
            "watermark",
            "running",
            f"Проверено готовых изображений: {completed} из {total}",
            completed,
            total,
        )
        if completed >= total:
            return

        try:
            self._ensure_server()
            profile = self._load_workflow_profile()
            if profile.get("mode") == "folder_batch":
                self._process_folder_batch(aspect_ratio, completed, total, stop)
                return
            for scene_index in [int(item["index"]) for item in scenes]:
                stop()
                state = self.store.load(self.project_id)
                scene = self._scene_from_state(state, scene_index)
                stem = f"{state['prefix']}-{scene_index:03d}"
                source = self.paths.directory("gemini_raw") / f"{stem}.png"
                target = self.paths.directory("images") / f"{stem}.png"
                if validate_generated_image(target, aspect_ratio):
                    self._mark_completed(scene_index, target)
                    continue
                if not validate_generated_image(source, aspect_ratio):
                    raise RuntimeError(f"Missing or invalid Gemini image for {stem}")

                source_hash = self._file_hash(source)
                masked = self.paths.directory("watermark_inputs") / f"{stem}-MASKED.png"
                self._create_masked_input(source, masked)
                staged = self._stage_input(masked, stem, source_hash)
                image_name = self._comfy_image_name(staged)
                self._open_workflow_ui(image_name)
                staged_state: dict[str, Any] = {
                    "watermark_status": "processing",
                    "comfy_status": "staged",
                    "comfy_source_hash": source_hash,
                    "comfy_staged_input": image_name,
                    "comfy_error": None,
                }
                previous_hash = scene.get("comfy_source_hash")
                if previous_hash and previous_hash != source_hash:
                    staged_state["comfy_prompt_id"] = None
                    staged_state["comfy_output"] = None
                self._update_scene(scene_index, **staged_state)

                attempts = max(1, int(self.config.get("comfy_attempts", 3)))
                for attempt in range(1, attempts + 1):
                    stop()
                    self._update_scene(scene_index, comfy_attempt=attempt)
                    self.logger(f"ComfyUI: обрабатываю {stem}, попытка {attempt}/{attempts}")
                    try:
                        self._ensure_server()
                        self._run_or_resume(
                            scene_index,
                            image_name,
                            target,
                            stem,
                            source_hash,
                            completed,
                            total,
                            stop,
                        )
                    except ComfyProcessingError as error:
                        if not error.retryable or attempt >= attempts:
                            self._update_scene(
                                scene_index,
                                watermark_status="failed",
                                comfy_status="failed",
                                comfy_error=str(error),
                            )
                            raise
                        changes: dict[str, Any] = {
                            "comfy_status": "retrying",
                            "comfy_error": str(error),
                        }
                        if error.requeue:
                            changes["comfy_prompt_id"] = None
                        self._update_scene(scene_index, **changes)
                        self.logger(f"ComfyUI: {stem} будет повторён: {error}")
                        self._sleep_with_stop(
                            float(self.config.get("comfy_retry_seconds", 8)), stop
                        )
                    else:
                        break

                if not self._valid_processed_pair(source, target, aspect_ratio):
                    raise RuntimeError(f"ComfyUI returned an invalid image for {stem}")
                self._mark_completed(scene_index, target)
                self._cleanup_staged_input(staged)
                completed += 1
                self.store.set_stage(
                    self.project_id,
                    "watermark",
                    "running",
                    f"Удалена ватермарка: {completed} из {total}",
                    completed,
                    total,
                )
        finally:
            self._release_server()

    def _reconcile_completed(self, state: dict[str, Any], aspect_ratio: str) -> int:
        output_dir = self.paths.directory("images")
        completed = 0
        for scene in state.get("scenes", []):
            index = int(scene["index"])
            target = output_dir / f"{state['prefix']}-{index:03d}.png"
            if not validate_generated_image(target, aspect_ratio):
                continue
            scene["watermark_status"] = "completed"
            scene["comfy_status"] = "completed"
            scene["processed_image"] = str(target.relative_to(self.paths.root))
            completed += 1
        self.store.update(
            self.project_id,
            lambda data, value=state.get("scenes", []): data.__setitem__("scenes", value),
        )
        return completed

    def _mark_completed(self, scene_index: int, target: Path) -> None:
        self._update_scene(
            scene_index,
            watermark_status="completed",
            comfy_status="completed",
            comfy_completed_at=utc_now(),
            comfy_error=None,
            processed_image=str(target.relative_to(self.paths.root)),
        )

    def _update_scene(self, scene_index: int, **changes: Any) -> dict[str, Any]:
        def mutate(data: dict[str, Any]) -> None:
            scene = self._scene_from_state(data, scene_index)
            scene.update(changes)

        updated = self.store.update(self.project_id, mutate)
        return self._scene_from_state(updated, scene_index)

    @staticmethod
    def _scene_from_state(state: dict[str, Any], scene_index: int) -> dict[str, Any]:
        for scene in state.get("scenes", []):
            if int(scene.get("index", -1)) == scene_index:
                return scene
        raise KeyError(f"Scene {scene_index} is missing")

    def _ensure_server(self) -> None:
        self._install_ui_extension()
        stats = self._server_stats()
        if stats is not None:
            self._verify_gpu(stats)
            self._announce_server(stats, "Использую уже запущенный ComfyUI")
            return

        if self.process is not None and self.process.poll() is None:
            stats = self._wait_for_server(30)
            if stats is not None:
                self._verify_gpu(stats)
                self._announce_server(stats, "ComfyUI снова доступен")
                return
            if self.owned_server:
                self._stop_owned_server()

        self._unload_ollama()
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        preferred_port = parsed.port or 8188
        port = self._available_port(host, preferred_port)
        self.base_url = f"http://{host}:{port}"
        if port != preferred_port:
            self.logger(f"Порт ComfyUI {preferred_port} занят; использую {port}")

        python = self.root / "python_embeded" / "python.exe"
        entry = self.root / "ComfyUI" / "main.py"
        launch_script = self._launch_script_path()
        if not python.exists() or not entry.exists():
            raise FileNotFoundError(f"ComfyUI was not found at {self.root}")
        if not launch_script.exists():
            raise FileNotFoundError(f"ComfyUI GPU launch script was not found: {launch_script}")

        log_dir = self.config.base_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "comfyui-server.log"
        self.log_handle = log_path.open("ab")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        command = [
            str(python),
            "-s",
            str(entry),
            "--windows-standalone-build",
            "--listen",
            host,
            "--port",
            str(port),
        ]
        attention_backend = str(
            self.config.get("comfy_attention_backend", "pytorch")
        ).strip().lower()
        attention_flags = {
            "pytorch": "--use-pytorch-cross-attention",
            "sage": "--use-sage-attention",
            "flash": "--use-flash-attention",
        }
        if attention_backend in attention_flags:
            command.append(attention_flags[attention_backend])
        elif attention_backend not in {"", "auto"}:
            raise ValueError(f"Unknown ComfyUI attention backend: {attention_backend}")
        self.logger(f"Запускаю ComfyUI на GPU командой из {launch_script.name}")
        self.process = subprocess.Popen(
            command,
            cwd=self.root,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        self.owned_server = True
        timeout = int(self.config.get("comfy_startup_timeout_seconds", 300))
        stats = self._wait_for_server(timeout)
        if stats is None:
            if self.process.poll() is not None:
                raise RuntimeError(f"ComfyUI exited early; see {log_path}")
            raise TimeoutError(f"ComfyUI did not become ready; see {log_path}")
        self._verify_gpu(stats)
        self._announce_server(stats, "ComfyUI готов")

    def _launch_script_path(self) -> Path:
        raw = Path(str(self.config.get("comfy_launch_script", "run_nvidia_gpu.bat")))
        return raw if raw.is_absolute() else self.root / raw

    def _install_ui_extension(self) -> None:
        source = Path(__file__).resolve().parent / "comfy_extension"
        target = self.root / "ComfyUI" / "custom_nodes" / "syntx_pipeline_ui"
        if not source.is_dir():
            return
        for source_file in source.rglob("*"):
            if not source_file.is_file() or "__pycache__" in source_file.parts:
                continue
            relative = source_file.relative_to(source)
            target_file = target / relative
            target_file.parent.mkdir(parents=True, exist_ok=True)
            if target_file.exists() and target_file.read_bytes() == source_file.read_bytes():
                continue
            shutil.copy2(source_file, target_file)

    def _wait_for_server(self, timeout_seconds: int) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                return None
            stats = self._server_stats()
            if stats is not None:
                return stats
            time.sleep(2)
        return None

    def _server_stats(self) -> dict[str, Any] | None:
        try:
            response = httpx.get(f"{self.base_url}/system_stats", timeout=3)
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, dict) else None
        except (httpx.HTTPError, ValueError):
            return None

    @staticmethod
    def _gpu_devices(stats: dict[str, Any]) -> list[dict[str, Any]]:
        devices = stats.get("devices", [])
        return [item for item in devices if isinstance(item, dict)]

    def _verify_gpu(self, stats: dict[str, Any]) -> None:
        devices = self._gpu_devices(stats)
        accelerated = [
            item
            for item in devices
            if "cuda" in str(item.get("type", "")).lower()
            or "cuda" in str(item.get("name", "")).lower()
        ]
        if bool(self.config.get("comfy_require_cuda", True)) and not accelerated:
            names = ", ".join(str(item.get("name", "unknown")) for item in devices) or "none"
            raise RuntimeError(f"ComfyUI is not using CUDA; reported devices: {names}")
        expected = str(self.config.get("comfy_expected_gpu", "")).strip().lower()
        names = " ".join(str(item.get("name", "")) for item in accelerated).lower()
        if expected and expected not in names:
            raise RuntimeError(
                f"ComfyUI is using an unexpected GPU: {names or 'unknown'}; expected {expected}"
            )

    def _announce_server(self, stats: dict[str, Any], message: str) -> None:
        if self._announced_server:
            return
        names = [str(item.get("name", "unknown")) for item in self._gpu_devices(stats)]
        device = ", ".join(names) or "unknown device"
        self.logger(f"{message}: {device}")
        self._announced_server = True
        self.store.update(
            self.project_id,
            lambda data: data.setdefault("artifacts", {}).__setitem__(
                "comfyui",
                {
                    "url": self.base_url,
                    "device": device,
                    "workflow": str(self._workflow_path()),
                    "input_directory": str(self._input_directory()),
                    "pid": self.process.pid if self.process else None,
                },
            ),
        )

    def _open_workflow_ui(
        self,
        image_name: str | None = None,
        folder_name: str | None = None,
    ) -> None:
        if self._ui_opened or not bool(self.config.get("comfy_open_ui_on_start", True)):
            return
        if os.name != "nt":
            return
        user_root = self.root / "ComfyUI" / "user" / "default"
        try:
            workflow_name = self._workflow_path().resolve().relative_to(user_root.resolve())
        except ValueError:
            self.logger("ComfyUI workflow is outside user/default; UI auto-load is unavailable")
            return
        url = f"{self.base_url}/?syntx_workflow={quote(workflow_name.as_posix(), safe='')}"
        if image_name:
            url += f"&syntx_image={quote(image_name, safe='')}"
        if folder_name:
            url += f"&syntx_folder={quote(folder_name, safe='')}"
        try:
            os.startfile(url)
            self._ui_opened = True
        except OSError as error:
            self.logger(f"Не удалось открыть интерфейс ComfyUI: {error}")

    @staticmethod
    def _available_port(host: str, preferred: int) -> int:
        for port in range(preferred, preferred + 1000):
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.bind((host, port))
                return port
            except OSError:
                continue
            finally:
                probe.close()
        raise RuntimeError("No bindable ComfyUI port was found")

    def _unload_ollama(self) -> None:
        model = self.config.get("ollama_model", "local-strong")
        urls = {
            str(self.config.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/"),
            "http://127.0.0.1:11434",
        }
        for base in urls:
            try:
                httpx.post(
                    f"{base}/api/generate",
                    json={"model": model, "keep_alive": 0},
                    timeout=20,
                )
            except httpx.HTTPError:
                continue

    def _create_masked_input(self, source: Path, target: Path) -> None:
        settings = self.config.get("watermark_mask", {})
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
        width, height = image.size
        alpha = Image.new("L", image.size, 255)
        draw = ImageDraw.Draw(alpha)
        box = (
            int(width * float(settings.get("left", 0.90))),
            int(height * float(settings.get("top", 0.84))),
            int(width * float(settings.get("right", 1.0))),
            int(height * float(settings.get("bottom", 1.0))),
        )
        draw.rectangle(box, fill=0)
        feather = int(settings.get("feather_px", 12))
        if feather:
            alpha = alpha.filter(ImageFilter.GaussianBlur(feather))
        image.putalpha(alpha)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.tmp")
        image.save(temporary, format="PNG")
        temporary.replace(target)

    def _input_subdir(self) -> Path:
        value = Path(str(self.config.get("comfy_input_subdir", "pasted")))
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("comfy_input_subdir must be a safe relative path")
        return value

    def _input_directory(self) -> Path:
        path = self.root / "ComfyUI" / "input" / self._input_subdir()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _stage_input(self, source: Path, stem: str, source_hash: str) -> Path:
        safe_project = "".join(
            character if character.isalnum() else "_" for character in self.project_id
        )
        name = f"{self._STAGED_PREFIX}{safe_project}_{stem}_{source_hash[:12]}.png"
        target = self._input_directory() / name
        if target.exists() and self._file_hash(target) == self._file_hash(source):
            return target
        temporary = target.with_name(f"{target.name}.tmp")
        shutil.copy2(source, temporary)
        temporary.replace(target)
        return target

    def _comfy_image_name(self, staged: Path) -> str:
        return (self._input_subdir() / staged.name).as_posix()

    def _cleanup_staged_input(self, staged: Path) -> None:
        try:
            resolved = staged.resolve()
            input_dir = self._input_directory().resolve()
            if resolved.parent == input_dir and resolved.name.startswith(self._STAGED_PREFIX):
                resolved.unlink(missing_ok=True)
        except OSError as error:
            self.logger(f"Не удалось удалить временный файл {staged.name}: {error}")

    def _process_folder_batch(
        self,
        aspect_ratio: str,
        completed: int,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        batch = self._load_or_create_batch(aspect_ratio)
        if batch is None:
            return
        attempts = max(1, int(self.config.get("comfy_attempts", 3)))
        for attempt in range(1, attempts + 1):
            stop()
            batch["attempt"] = attempt
            batch["status"] = "resuming" if batch.get("prompt_id") else "prepared"
            batch["error"] = None
            self._store_batch(batch)
            self.logger(
                "ComfyUI: пакетная очистка "
                f"{len(batch['entries'])} изображений, попытка {attempt}/{attempts}"
            )
            try:
                self._run_or_resume_batch(batch, aspect_ratio, completed, total, stop)
            except ComfyProcessingError as error:
                batch["status"] = "failed" if attempt >= attempts else "retrying"
                batch["error"] = str(error)
                if error.requeue:
                    batch["prompt_id"] = None
                self._store_batch(batch)
                if not error.retryable or attempt >= attempts:
                    self._mark_batch_scenes(batch, "failed", str(error))
                    raise
                self.logger(f"ComfyUI: пакет будет продолжен после ошибки: {error}")
                self._sleep_with_stop(
                    float(self.config.get("comfy_retry_seconds", 8)), stop
                )
            else:
                refreshed = self.store.load(self.project_id)
                done = self._reconcile_completed(refreshed, aspect_ratio)
                self.store.set_stage(
                    self.project_id,
                    "watermark",
                    "running",
                    f"Удалена ватермарка: {done} из {total}",
                    done,
                    total,
                )
                return

    def _load_or_create_batch(self, aspect_ratio: str) -> dict[str, Any] | None:
        state = self.store.load(self.project_id)
        existing = state.get("artifacts", {}).get("comfy_batch")
        if (
            isinstance(existing, dict)
            and existing.get("status") != "completed"
            and self._batch_sources_match(existing)
        ):
            return existing

        entries: list[dict[str, Any]] = []
        for scene in state.get("scenes", []):
            scene_index = int(scene["index"])
            stem = f"{state['prefix']}-{scene_index:03d}"
            source = self.paths.directory("gemini_raw") / f"{stem}.png"
            target = self.paths.directory("images") / f"{stem}.png"
            if validate_generated_image(target, aspect_ratio):
                self._mark_completed(scene_index, target)
                continue
            if not validate_generated_image(source, aspect_ratio):
                raise RuntimeError(f"Missing or invalid Gemini image for {stem}")
            source_hash = self._file_hash(source)
            entries.append(
                {
                    "scene_index": scene_index,
                    "stem": stem,
                    "source": str(source.relative_to(self.paths.root)),
                    "target": str(target.relative_to(self.paths.root)),
                    "source_hash": source_hash,
                }
            )
        if not entries:
            return None

        workflow_hash = self._file_hash(self._workflow_path())
        signature_payload = {
            "workflow_hash": workflow_hash,
            "sources": [
                [entry["scene_index"], entry["source_hash"]] for entry in entries
            ],
        }
        signature = hashlib.sha256(
            json.dumps(signature_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        safe_project = "".join(
            character if character.isalnum() else "_" for character in self.project_id
        )[:36]
        folder = self._input_subdir() / f"{self._STAGED_PREFIX}{safe_project}_{signature[:12]}"
        for position, entry in enumerate(entries, start=1):
            entry["staged_name"] = (
                f"{position:06d}_{entry['stem']}_{entry['source_hash'][:12]}.png"
            )
        batch: dict[str, Any] = {
            "version": 1,
            "signature": signature,
            "workflow_hash": workflow_hash,
            "workflow": str(self._workflow_path()),
            "input_folder": folder.as_posix(),
            "entries": entries,
            "prompt_id": None,
            "sampler_seed": random.randint(1, 2**53),
            "noise_seed": random.randint(1, 2**53),
            "status": "prepared",
            "attempt": 0,
            "outputs": {},
            "created_at": utc_now(),
            "error": None,
        }
        self._stage_batch_inputs(batch)
        self._store_batch(batch)
        self._mark_batch_scenes(batch, "staged")
        return batch

    def _batch_sources_match(self, batch: dict[str, Any]) -> bool:
        entries = batch.get("entries")
        if not isinstance(entries, list) or not entries:
            return False
        try:
            if batch.get("workflow_hash") != self._file_hash(self._workflow_path()):
                return False
            for entry in entries:
                if not isinstance(entry, dict):
                    return False
                source = self._project_path(str(entry["source"]))
                if not source.is_file() or self._file_hash(source) != entry.get("source_hash"):
                    return False
        except (KeyError, OSError, ValueError):
            return False
        return True

    def _project_path(self, relative: str) -> Path:
        value = Path(relative)
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("Project artifact path must be relative")
        root = self.paths.root.resolve()
        resolved = (root / value).resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError("Project artifact path escapes the project directory")
        return resolved

    def _batch_input_directory(self, batch: dict[str, Any]) -> Path:
        relative = Path(str(batch.get("input_folder", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("ComfyUI batch input folder must be relative")
        base = self._input_directory().resolve()
        target = (self.root / "ComfyUI" / "input" / relative).resolve()
        if base not in target.parents or not target.name.startswith(self._STAGED_PREFIX):
            raise ValueError("ComfyUI batch input folder is outside the managed pasted folder")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _stage_batch_inputs(self, batch: dict[str, Any]) -> None:
        folder = self._batch_input_directory(batch)
        entries = batch.get("entries", [])
        expected = {str(entry["staged_name"]) for entry in entries}
        supported = {".png", ".jpg", ".jpeg", ".webp"}
        unexpected = [
            item.name
            for item in folder.iterdir()
            if item.is_file() and item.suffix.lower() in supported and item.name not in expected
        ]
        if unexpected:
            raise RuntimeError(
                f"Managed ComfyUI folder contains unexpected images: {', '.join(unexpected)}"
            )
        for entry in entries:
            source = self._project_path(str(entry["source"]))
            target = folder / str(entry["staged_name"])
            if target.exists() and self._file_hash(target) == entry["source_hash"]:
                continue
            temporary = target.with_name(f"{target.name}.tmp")
            shutil.copy2(source, temporary)
            temporary.replace(target)

        by_name = {str(entry["staged_name"]): entry for entry in entries}
        loader_order = [
            name
            for name in os.listdir(folder)
            if Path(name).suffix.lower() in supported
        ]
        if set(loader_order) != expected or len(loader_order) != len(expected):
            raise RuntimeError("ComfyUI batch folder does not match the saved manifest")
        batch["entries"] = [by_name[name] for name in loader_order]

    def _cleanup_batch_inputs(self, batch: dict[str, Any]) -> None:
        try:
            folder = self._batch_input_directory(batch)
            for entry in batch.get("entries", []):
                candidate = folder / str(entry.get("staged_name", ""))
                if candidate.parent == folder and candidate.is_file():
                    candidate.unlink()
            if not any(folder.iterdir()):
                folder.rmdir()
        except (OSError, ValueError) as error:
            self.logger(f"Не удалось очистить временный пакет ComfyUI: {error}")

    def _store_batch(self, batch: dict[str, Any]) -> None:
        self.store.update(
            self.project_id,
            lambda data, value=batch: data.setdefault("artifacts", {}).__setitem__(
                "comfy_batch", value
            ),
        )

    def _mark_batch_scenes(
        self,
        batch: dict[str, Any],
        status: str,
        error: str | None = None,
    ) -> None:
        indexes = {int(entry["scene_index"]) for entry in batch.get("entries", [])}

        def mutate(data: dict[str, Any]) -> None:
            for scene in data.get("scenes", []):
                if int(scene.get("index", -1)) not in indexes:
                    continue
                if scene.get("watermark_status") == "completed":
                    continue
                scene["watermark_status"] = "processing" if status != "failed" else "failed"
                scene["comfy_status"] = status
                scene["comfy_batch_signature"] = batch.get("signature")
                scene["comfy_prompt_id"] = batch.get("prompt_id")
                scene["comfy_error"] = error

        self.store.update(self.project_id, mutate)

    def _run_or_resume_batch(
        self,
        batch: dict[str, Any],
        aspect_ratio: str,
        completed: int,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        prompt_id = str(batch.get("prompt_id") or "")
        if prompt_id:
            history = self._history(prompt_id)
            if history is not None:
                self.logger("ComfyUI: забираю готовый пакет из истории")
                self._consume_batch_history(batch, prompt_id, history, aspect_ratio, total)
                return
            queue_state = self._queue_state(prompt_id)
            if queue_state is not None:
                self.logger(f"ComfyUI: продолжаю пакет {prompt_id} ({queue_state})")
                self._wait_for_batch(
                    batch, prompt_id, aspect_ratio, completed, total, stop
                )
                return

            grace = max(5.0, float(self.config.get("comfy_missing_grace_seconds", 20)))
            self.logger(
                f"ComfyUI: перепроверяю отсутствующий prompt_id {prompt_id} перед повтором"
            )
            self._sleep_with_stop(grace, stop)
            history = self._history(prompt_id)
            if history is not None:
                self._consume_batch_history(batch, prompt_id, history, aspect_ratio, total)
                return
            queue_state = self._queue_state(prompt_id)
            if queue_state is not None:
                self._wait_for_batch(
                    batch, prompt_id, aspect_ratio, completed, total, stop
                )
                return
            batch["prompt_id"] = None
            batch["status"] = "lost"
            self._store_batch(batch)

        self._stage_batch_inputs(batch)
        self._store_batch(batch)
        self._open_workflow_ui(folder_name=str(batch["input_folder"]))
        workflow = self._batch_workflow(batch)
        try:
            response = httpx.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": f"syntx-{self.project_id}"},
                timeout=60,
            )
            if response.status_code >= 400:
                raise ComfyWorkflowError(self._submission_error(response, "batch"))
            payload = response.json()
            prompt_id = str(payload["prompt_id"])
        except ComfyProcessingError:
            raise
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise ComfyTransientError(
                f"Не удалось отправить пакет в ComfyUI: {error}"
            ) from error

        batch["prompt_id"] = prompt_id
        batch["status"] = "submitted"
        batch["submitted_at"] = utc_now()
        batch["error"] = None
        self._store_batch(batch)
        self._mark_batch_scenes(batch, "submitted")
        self._wait_for_batch(batch, prompt_id, aspect_ratio, completed, total, stop)

    def _wait_for_batch(
        self,
        batch: dict[str, Any],
        prompt_id: str,
        aspect_ratio: str,
        completed: int,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        item_count = max(1, len(batch.get("entries", [])))
        soft_timeout = max(1, int(self.config.get("comfy_timeout_minutes", 12))) * 60
        configured_hard = max(1, int(self.config.get("comfy_hard_timeout_minutes", 45)))
        per_image_hard = max(
            1, int(self.config.get("comfy_hard_timeout_minutes_per_image", 8))
        )
        hard_timeout = max(configured_hard, per_image_hard * item_count) * 60
        poll_seconds = max(1.0, float(self.config.get("comfy_poll_seconds", 2)))
        missing_grace = max(5.0, float(self.config.get("comfy_missing_grace_seconds", 20)))
        started = time.monotonic()
        missing_since: float | None = None
        next_heartbeat = 0.0
        warned_slow = False
        warned_hard = False
        while True:
            stop()
            history = self._history(prompt_id)
            if history is not None:
                self._consume_batch_history(batch, prompt_id, history, aspect_ratio, total)
                return
            queue_state = self._queue_state(prompt_id)
            now = time.monotonic()
            elapsed = now - started
            if queue_state is None:
                missing_since = missing_since or now
                if now - missing_since >= missing_grace:
                    raise ComfyLostPromptError(
                        "Пакет исчез из очереди и истории ComfyUI"
                    )
            else:
                missing_since = None
            if elapsed >= hard_timeout and not warned_hard:
                warned_hard = True
                if bool(self.config.get("comfy_fail_tracked_timeout", False)):
                    raise ComfyProcessingError(
                        f"Пакет остаётся в ComfyUI дольше {hard_timeout // 60} минут"
                    )
                self.logger(
                    "ComfyUI: пакет всё ещё отслеживается после контрольного времени; "
                    "продолжаю ждать без повторного запуска"
                )
            if elapsed >= soft_timeout and not warned_slow:
                warned_slow = True
                self.logger(
                    "ComfyUI: пакет обрабатывается дольше обычного, но остаётся в очереди"
                )
            if now >= next_heartbeat:
                status = queue_state or "synchronizing"
                batch["status"] = status
                self._store_batch(batch)
                self._mark_batch_scenes(batch, status)
                self.store.set_stage(
                    self.project_id,
                    "watermark",
                    "ComfyUI: пакет "
                    f"{item_count} шт., {status}, прошло {int(elapsed)} сек.",
                    completed,
                    total,
                )
                next_heartbeat = now + 10
            self._sleep_with_stop(poll_seconds, stop)

    def _consume_batch_history(
        self,
        batch: dict[str, Any],
        prompt_id: str,
        history: dict[str, Any],
        aspect_ratio: str,
        total: int,
    ) -> None:
        status = history.get("status", {})
        if str(status.get("status_str", "")).lower() in {"error", "failed"}:
            raise ComfyWorkflowError(self._history_error(history, "batch"))
        outputs = history.get("outputs", {})
        node_output = (
            outputs.get(self._output_node_id, {}) if isinstance(outputs, dict) else {}
        )
        images = node_output.get("images", []) if isinstance(node_output, dict) else []
        entries = batch.get("entries", [])
        if len(images) != len(entries):
            raise ComfyWorkflowError(
                "ComfyUI returned "
                f"{len(images)} cleaned images for {len(entries)} staged inputs"
            )

        output_map = batch.setdefault("outputs", {})
        for position, (entry, item) in enumerate(zip(entries, images), start=1):
            if not isinstance(item, dict) or "filename" not in item:
                raise ComfyWorkflowError("ComfyUI returned malformed batch output metadata")
            scene_index = int(entry["scene_index"])
            source = self._project_path(str(entry["source"]))
            target = self._project_path(str(entry["target"]))
            if not self._valid_processed_pair(source, target, aspect_ratio):
                self._update_scene(scene_index, comfy_status="downloading")
                try:
                    response = httpx.get(
                        f"{self.base_url}/view",
                        params={
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        },
                        timeout=120,
                    )
                    response.raise_for_status()
                    save_normalized_image(response.content, target)
                except (httpx.HTTPError, OSError, ValueError) as error:
                    raise ComfyTransientError(
                        f"Не удалось сохранить результат {entry['stem']}: {error}"
                    ) from error
            if not self._valid_processed_pair(source, target, aspect_ratio):
                raise ComfyWorkflowError(
                    f"ComfyUI returned an invalid image for {entry['stem']}"
                )
            metadata = {
                "filename": item["filename"],
                "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            }
            output_map[str(scene_index)] = metadata
            self._mark_completed(scene_index, target)
            self._update_scene(
                scene_index,
                comfy_prompt_id=prompt_id,
                comfy_output=metadata,
                comfy_batch_position=position,
            )
            batch["status"] = "downloading"
            self._store_batch(batch)
            done = sum(
                1
                for candidate in self.store.load(self.project_id).get("scenes", [])
                if candidate.get("watermark_status") == "completed"
            )
            self.store.set_stage(
                self.project_id,
                "watermark",
                f"Скачано из ComfyUI: {done} из {total}",
                done,
                total,
            )

        batch["status"] = "completed"
        batch["completed_at"] = utc_now()
        batch["error"] = None
        self._store_batch(batch)
        self._cleanup_batch_inputs(batch)

    def _run_or_resume(
        self,
        scene_index: int,
        image_name: str,
        target: Path,
        stem: str,
        source_hash: str,
        completed: int,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        self._load_workflow_profile()
        scene = self._scene_from_state(self.store.load(self.project_id), scene_index)
        prompt_id = str(scene.get("comfy_prompt_id") or "")
        same_source = scene.get("comfy_source_hash") == source_hash
        if prompt_id and same_source:
            history = self._history(prompt_id)
            if history is not None:
                self.logger(f"ComfyUI: забираю готовый результат {stem} из истории")
                self._consume_history(scene_index, prompt_id, history, target, stem)
                return
            queue_state = self._queue_state(prompt_id)
            if queue_state is not None:
                self.logger(f"ComfyUI: продолжаю ожидающее задание {stem} ({queue_state})")
                self._wait_for_prompt(
                    scene_index, prompt_id, target, stem, completed, total, stop
                )
                return

        workflow = self._workflow(image_name, stem)
        try:
            response = httpx.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": f"syntx-{self.project_id}"},
                timeout=60,
            )
            if response.status_code >= 400:
                raise ComfyWorkflowError(self._submission_error(response, stem))
            payload = response.json()
            prompt_id = str(payload["prompt_id"])
        except ComfyProcessingError:
            raise
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise ComfyTransientError(f"Не удалось отправить {stem} в ComfyUI: {error}") from error

        self._update_scene(
            scene_index,
            comfy_status="submitted",
            comfy_prompt_id=prompt_id,
            comfy_source_hash=source_hash,
            comfy_submitted_at=utc_now(),
            comfy_error=None,
        )
        self._wait_for_prompt(scene_index, prompt_id, target, stem, completed, total, stop)

    def _wait_for_prompt(
        self,
        scene_index: int,
        prompt_id: str,
        target: Path,
        stem: str,
        completed: int,
        total: int,
        stop: Callable[[], None],
    ) -> None:
        soft_timeout = max(1, int(self.config.get("comfy_timeout_minutes", 12))) * 60
        hard_timeout = max(
            soft_timeout,
            int(self.config.get("comfy_hard_timeout_minutes", 45)) * 60,
        )
        poll_seconds = max(1.0, float(self.config.get("comfy_poll_seconds", 2)))
        missing_grace = max(5.0, float(self.config.get("comfy_missing_grace_seconds", 20)))
        started = time.monotonic()
        missing_since: float | None = None
        next_heartbeat = 0.0
        warned_slow = False
        while True:
            stop()
            history = self._history(prompt_id)
            if history is not None:
                self._consume_history(scene_index, prompt_id, history, target, stem)
                return
            queue_state = self._queue_state(prompt_id)
            now = time.monotonic()
            elapsed = now - started
            if queue_state is None:
                missing_since = missing_since or now
                if now - missing_since >= missing_grace:
                    raise ComfyLostPromptError(
                        f"Задание {stem} исчезло из очереди и истории ComfyUI"
                    )
            else:
                missing_since = None
            if elapsed >= hard_timeout:
                raise ComfyProcessingError(
                    f"{stem} остаётся в ComfyUI дольше {hard_timeout // 60} минут; "
                    "повторная генерация не запущена"
                )
            if elapsed >= soft_timeout and not warned_slow:
                warned_slow = True
                self.logger(
                    f"ComfyUI: {stem} обрабатывается дольше обычного, но задание ещё отслеживается"
                )
            if now >= next_heartbeat:
                status = queue_state or "синхронизация"
                self._update_scene(scene_index, comfy_status=status)
                self.store.set_stage(
                    self.project_id,
                    "watermark",
                    "running",
                    f"ComfyUI: {stem}, {status}, прошло {int(elapsed)} сек.",
                    completed,
                    total,
                )
                next_heartbeat = now + 10
            self._sleep_with_stop(poll_seconds, stop)

    def _history(self, prompt_id: str) -> dict[str, Any] | None:
        try:
            response = httpx.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ComfyTransientError(f"ComfyUI history is unavailable: {error}") from error
        item = payload.get(prompt_id) if isinstance(payload, dict) else None
        return item if isinstance(item, dict) else None

    def _queue_state(self, prompt_id: str) -> str | None:
        try:
            response = httpx.get(f"{self.base_url}/queue", timeout=30)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise ComfyTransientError(f"ComfyUI queue is unavailable: {error}") from error
        if not isinstance(payload, dict):
            return None
        for key, label in (("queue_running", "processing"), ("queue_pending", "queued")):
            for item in payload.get(key, []):
                if isinstance(item, (list, tuple)) and len(item) > 1 and str(item[1]) == prompt_id:
                    return label
                if isinstance(item, dict) and str(item.get("prompt_id")) == prompt_id:
                    return label
        return None

    def _consume_history(
        self,
        scene_index: int,
        prompt_id: str,
        history: dict[str, Any],
        target: Path,
        stem: str,
    ) -> None:
        status = history.get("status", {})
        if str(status.get("status_str", "")).lower() in {"error", "failed"}:
            raise ComfyWorkflowError(self._history_error(history, stem))
        outputs = history.get("outputs", {})
        node_output = outputs.get(self._output_node_id, {}) if isinstance(outputs, dict) else {}
        images = node_output.get("images", []) if isinstance(node_output, dict) else []
        if not images and isinstance(outputs, dict):
            for candidate in outputs.values():
                if isinstance(candidate, dict) and candidate.get("images"):
                    images = candidate["images"]
                    break
        if not images:
            raise ComfyWorkflowError(f"ComfyUI produced no output for {stem}")
        item = images[-1]
        if not isinstance(item, dict) or "filename" not in item:
            raise ComfyWorkflowError(f"ComfyUI returned malformed output metadata for {stem}")
        self._update_scene(scene_index, comfy_status="downloading")
        try:
            response = httpx.get(
                f"{self.base_url}/view",
                params={
                    "filename": item["filename"],
                    "subfolder": item.get("subfolder", ""),
                    "type": item.get("type", "output"),
                },
                timeout=120,
            )
            response.raise_for_status()
            save_normalized_image(response.content, target)
        except (httpx.HTTPError, OSError, ValueError) as error:
            raise ComfyTransientError(f"Не удалось сохранить результат {stem}: {error}") from error
        self._update_scene(
            scene_index,
            comfy_status="downloaded",
            comfy_prompt_id=prompt_id,
            comfy_output={
                "filename": item["filename"],
                "subfolder": item.get("subfolder", ""),
                "type": item.get("type", "output"),
            },
        )

    @staticmethod
    def _submission_error(response: httpx.Response, stem: str) -> str:
        try:
            payload = response.json()
        except ValueError:
            payload = response.text[:1000]
        return f"ComfyUI rejected workflow for {stem}: {payload}"

    @staticmethod
    def _history_error(history: dict[str, Any], stem: str) -> str:
        messages = history.get("status", {}).get("messages", [])
        for message in reversed(messages if isinstance(messages, list) else []):
            if isinstance(message, (list, tuple)) and len(message) > 1:
                details = message[1]
                if isinstance(details, dict):
                    text = details.get("exception_message") or details.get("error")
                    if text:
                        return f"ComfyUI workflow failed for {stem}: {text}"
        return f"ComfyUI workflow failed for {stem}"

    def _workflow_path(self) -> Path:
        raw = Path(
            str(
                self.config.get(
                    "comfy_workflow",
                    "ComfyUI/user/default/workflows/cinebraid-delete-watermark-v2.json",
                )
            )
        )
        return raw if raw.is_absolute() else self.root / raw

    def _load_workflow_profile(self) -> dict[str, Any]:
        if self._workflow_profile is not None:
            return self._workflow_profile
        path = self._workflow_path()
        if not path.is_file():
            self._workflow_profile = self._default_workflow_profile()
            return self._workflow_profile
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._workflow_profile = self._profile_from_ui_workflow(payload)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid ComfyUI workflow {path}: {error}") from error
        configured_checkpoint = str(self.config.get("comfy_checkpoint", "")).strip()
        if configured_checkpoint:
            self._workflow_profile["checkpoint"] = configured_checkpoint
        self._output_node_id = self._workflow_profile["ids"]["save"]
        return self._workflow_profile

    def _default_workflow_profile(self) -> dict[str, Any]:
        return {
            "mode": "single",
            "ids": {
                "checkpoint": "14",
                "positive": "6",
                "negative": "7",
                "load": "12",
                "encode": "15",
                "sampler": "16",
                "decode": "17",
                "save": "19",
            },
            "checkpoint": self.config.get(
                "comfy_checkpoint", "YOUR_INPAINT_CHECKPOINT.safetensors"
            ),
            "sampler_seed": 0,
            "positive": "clean background, high quality, seamless",
            "negative": "watermark, text, logo, signature, bad quality",
            "grow_mask_by": 6,
            "steps": 20,
            "cfg": 8.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
        }

    @classmethod
    def _profile_from_ui_workflow(cls, payload: dict[str, Any]) -> dict[str, Any]:
        nodes = payload.get("nodes")
        links = payload.get("links")
        if not isinstance(nodes, list) or not isinstance(links, list):
            raise ValueError("expected a ComfyUI UI workflow with nodes and links")
        by_id = {int(node["id"]): node for node in nodes if isinstance(node, dict)}

        def one(node_type: str) -> dict[str, Any]:
            matches = [node for node in by_id.values() if node.get("type") == node_type]
            if len(matches) != 1:
                raise ValueError(f"expected one {node_type} node, found {len(matches)}")
            return matches[0]

        checkpoint = one("CheckpointLoaderSimple")
        load_nodes = [
            node
            for node in by_id.values()
            if node.get("type") in {"LoadImage", "LoadImageDataSetFromFolder"}
        ]
        if len(load_nodes) != 1:
            raise ValueError(
                "expected one LoadImage or LoadImageDataSetFromFolder node, "
                f"found {len(load_nodes)}"
            )
        load = load_nodes[0]
        encode = one("VAEEncodeForInpaint")
        sampler = one("KSampler")
        decode = one("VAEDecode")
        save_nodes = [node for node in by_id.values() if node.get("type") == "SaveImage"]
        if not save_nodes:
            raise ValueError("expected at least one SaveImage node")
        link_map = {
            int(link[0]): link
            for link in links
            if isinstance(link, list) and len(link) >= 6
        }

        def linked_node(node: dict[str, Any], input_name: str) -> dict[str, Any]:
            inputs = node.get("inputs", [])
            item = next(
                (
                    value
                    for value in inputs
                    if isinstance(value, dict) and value.get("name") == input_name
                ),
                None,
            )
            if not item or item.get("link") is None:
                raise ValueError(f"{node.get('type')} input {input_name} is not linked")
            link = link_map[int(item["link"])]
            return by_id[int(link[1])]

        def ancestors(node: dict[str, Any]) -> set[int]:
            found: set[int] = set()
            pending = [node]
            while pending:
                current = pending.pop()
                for item in current.get("inputs", []):
                    if not isinstance(item, dict) or item.get("link") is None:
                        continue
                    link = link_map.get(int(item["link"]))
                    if not link:
                        continue
                    source_id = int(link[1])
                    if source_id in found:
                        continue
                    found.add(source_id)
                    source = by_id.get(source_id)
                    if source:
                        pending.append(source)
            return found

        if len(save_nodes) == 1:
            save = save_nodes[0]
        else:
            processed_saves = [
                node for node in save_nodes if int(sampler["id"]) in ancestors(node)
            ]
            if len(processed_saves) != 1:
                raise ValueError(
                    "expected one processed SaveImage node downstream of KSampler, "
                    f"found {len(processed_saves)}"
                )
            save = processed_saves[0]

        positive = linked_node(sampler, "positive")
        negative = linked_node(sampler, "negative")
        if positive.get("type") != "CLIPTextEncode" or negative.get("type") != "CLIPTextEncode":
            raise ValueError("KSampler conditioning must come from CLIPTextEncode nodes")

        sampler_values = cls._widget_values(sampler)
        if len(sampler_values) >= 7 and isinstance(sampler_values[1], str):
            sampler_values = [sampler_values[0], *sampler_values[2:]]
        if len(sampler_values) < 6:
            raise ValueError("KSampler widget values are incomplete")
        checkpoint_values = cls._widget_values(checkpoint)
        positive_values = cls._widget_values(positive)
        negative_values = cls._widget_values(negative)
        encode_values = cls._widget_values(encode)
        if not checkpoint_values or not positive_values or not negative_values or not encode_values:
            raise ValueError("workflow widget values are incomplete")
        mode = (
            "folder_batch"
            if load.get("type") == "LoadImageDataSetFromFolder"
            else "single"
        )
        profile: dict[str, Any] = {
            "mode": mode,
            "ids": {
                "checkpoint": str(checkpoint["id"]),
                "positive": str(positive["id"]),
                "negative": str(negative["id"]),
                "load": str(load["id"]),
                "encode": str(encode["id"]),
                "sampler": str(sampler["id"]),
                "decode": str(decode["id"]),
                "save": str(save["id"]),
            },
            "checkpoint": checkpoint_values[0],
            "sampler_seed": int(sampler_values[0]),
            "positive": positive_values[0],
            "negative": negative_values[0],
            "grow_mask_by": int(encode_values[0]),
            "steps": int(sampler_values[1]),
            "cfg": float(sampler_values[2]),
            "sampler_name": sampler_values[3],
            "scheduler": sampler_values[4],
            "denoise": float(sampler_values[5]),
        }
        if mode == "folder_batch":
            load_values = cls._widget_values(load)
            if not load_values:
                raise ValueError("folder loader widget values are incomplete")
            mask = linked_node(encode, "mask")
            if mask.get("type") != "MaskRectArea":
                raise ValueError("folder workflow mask must come from MaskRectArea")
            mask_values = cls._widget_values(mask)
            if len(mask_values) < 5:
                raise ValueError("MaskRectArea widget values are incomplete")
            image_source = linked_node(save, "images")
            postprocess: dict[str, Any] | None = None
            if image_source.get("type") == "ImageAddNoise":
                postprocess = image_source
            elif image_source.get("type") != "VAEDecode":
                raise ValueError(
                    "processed SaveImage must receive VAEDecode or ImageAddNoise output"
                )
            profile["ids"]["mask"] = str(mask["id"])
            profile["ids"]["postprocess"] = (
                str(postprocess["id"]) if postprocess else None
            )
            profile["folder"] = str(load_values[0])
            profile["mask"] = {
                "x": int(mask_values[0]),
                "y": int(mask_values[1]),
                "width": int(mask_values[2]),
                "height": int(mask_values[3]),
                "blur_radius": int(mask_values[4]),
            }
            if postprocess:
                noise_values = cls._widget_values(postprocess)
                if len(noise_values) >= 3 and isinstance(noise_values[1], str):
                    noise_values = [noise_values[0], *noise_values[2:]]
                if len(noise_values) < 2:
                    raise ValueError("ImageAddNoise widget values are incomplete")
                profile["noise_seed"] = int(noise_values[0])
                profile["noise_strength"] = float(noise_values[1])
        return profile

    @staticmethod
    def _widget_values(node: dict[str, Any]) -> list[Any]:
        values = node.get("widgets_values", [])
        return values if isinstance(values, list) else [values]

    def _workflow(self, image_name: str, stem: str) -> dict[str, Any]:
        profile = self._load_workflow_profile()
        ids = profile["ids"]
        self._output_node_id = ids["save"]
        return {
            ids["checkpoint"]: {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": profile["checkpoint"]},
            },
            ids["positive"]: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": profile["positive"],
                    "clip": [ids["checkpoint"], 1],
                },
            },
            ids["negative"]: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": profile["negative"],
                    "clip": [ids["checkpoint"], 1],
                },
            },
            ids["load"]: {
                "class_type": "LoadImage",
                "inputs": {"image": image_name},
            },
            ids["encode"]: {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": [ids["load"], 0],
                    "vae": [ids["checkpoint"], 2],
                    "mask": [ids["load"], 1],
                    "grow_mask_by": profile["grow_mask_by"],
                },
            },
            ids["sampler"]: {
                "class_type": "KSampler",
                "inputs": {
                    "seed": random.randint(1, 2**53),
                    "steps": profile["steps"],
                    "cfg": profile["cfg"],
                    "sampler_name": profile["sampler_name"],
                    "scheduler": profile["scheduler"],
                    "denoise": profile["denoise"],
                    "model": [ids["checkpoint"], 0],
                    "positive": [ids["positive"], 0],
                    "negative": [ids["negative"], 0],
                    "latent_image": [ids["encode"], 0],
                },
            },
            ids["decode"]: {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": [ids["sampler"], 0],
                    "vae": [ids["checkpoint"], 2],
                },
            },
            ids["save"]: {
                "class_type": "SaveImage",
                "inputs": {
                    "filename_prefix": f"syntx_pipeline/{self.project_id}/{stem}",
                    "images": [ids["decode"], 0],
                },
            },
        }

    def _batch_workflow(self, batch: dict[str, Any]) -> dict[str, Any]:
        profile = self._load_workflow_profile()
        if profile.get("mode") != "folder_batch":
            raise RuntimeError("Configured ComfyUI workflow is not a folder batch workflow")
        ids = profile["ids"]
        self._output_node_id = ids["save"]
        prompt: dict[str, Any] = {
            ids["checkpoint"]: {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": profile["checkpoint"]},
            },
            ids["positive"]: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": profile["positive"],
                    "clip": [ids["checkpoint"], 1],
                },
            },
            ids["negative"]: {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": profile["negative"],
                    "clip": [ids["checkpoint"], 1],
                },
            },
            ids["load"]: {
                "class_type": "LoadImageDataSetFromFolder",
                "inputs": {"folder": str(batch["input_folder"])},
            },
            ids["mask"]: {
                "class_type": "MaskRectArea",
                "inputs": dict(profile["mask"]),
            },
            ids["encode"]: {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {
                    "pixels": [ids["load"], 0],
                    "vae": [ids["checkpoint"], 2],
                    "mask": [ids["mask"], 0],
                    "grow_mask_by": profile["grow_mask_by"],
                },
            },
            ids["sampler"]: {
                "class_type": "KSampler",
                "inputs": {
                    "seed": int(batch["sampler_seed"]),
                    "steps": profile["steps"],
                    "cfg": profile["cfg"],
                    "sampler_name": profile["sampler_name"],
                    "scheduler": profile["scheduler"],
                    "denoise": profile["denoise"],
                    "model": [ids["checkpoint"], 0],
                    "positive": [ids["positive"], 0],
                    "negative": [ids["negative"], 0],
                    "latent_image": [ids["encode"], 0],
                },
            },
            ids["decode"]: {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": [ids["sampler"], 0],
                    "vae": [ids["checkpoint"], 2],
                },
            },
        }
        image_source: list[Any] = [ids["decode"], 0]
        postprocess_id = ids.get("postprocess")
        if postprocess_id:
            prompt[postprocess_id] = {
                "class_type": "ImageAddNoise",
                "inputs": {
                    "image": image_source,
                    "seed": int(batch["noise_seed"]),
                    "strength": profile["noise_strength"],
                },
            }
            image_source = [postprocess_id, 0]
        prompt[ids["save"]] = {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": (
                    f"syntx_pipeline/{self.project_id}/"
                    f"clean_{str(batch['signature'])[:12]}"
                ),
                "images": image_source,
            },
        }
        return prompt

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _valid_processed_pair(source: Path, target: Path, aspect_ratio: str) -> bool:
        if not validate_generated_image(target, aspect_ratio):
            return False
        try:
            with Image.open(source) as source_image, Image.open(target) as target_image:
                return source_image.size == target_image.size
        except OSError:
            return False

    @staticmethod
    def _sleep_with_stop(seconds: float, stop: Callable[[], None]) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            stop()
            time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))

    def _stop_owned_server(self) -> None:
        if not self.owned_server or self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        self.owned_server = False
        if self.log_handle:
            self.log_handle.close()
            self.log_handle = None

    def _release_server(self) -> None:
        keep_running = bool(self.config.get("comfy_keep_server_running", True))
        if self.owned_server and keep_running:
            self.logger("ComfyUI оставлен запущенным для следующих этапов")
        elif self.owned_server:
            self._stop_owned_server()
        if self.log_handle:
            self.log_handle.close()
            self.log_handle = None
