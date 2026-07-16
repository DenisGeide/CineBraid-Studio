from __future__ import annotations

import gc
import os
import re
from pathlib import Path
from typing import Any, Callable

from .config import PipelineConfig
from .vibe import clean_vibe_text

_CUDA_DLL_HANDLES: list[Any] = []
_CUDA_DLL_PATHS: set[Path] = set()


def transcribe_song(
    path: Path,
    config: PipelineConfig,
    stop: Callable[[], None],
    logger: Callable[[str], None],
) -> dict[str, Any]:
    _register_cuda_dll_directories(config)
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError(
            "faster-whisper is not installed; run start_pipeline.bat to install it"
        ) from error

    preferred_model = str(config.get("whisper_model", "large-v3"))
    preferred_device = str(config.get("whisper_device", "cuda"))
    preferred_compute = str(config.get("whisper_compute_type", "float16"))
    fallback_model = str(config.get("whisper_cpu_fallback_model", "small"))
    local_only = bool(config.get("whisper_local_files_only", True))
    attempts = [(preferred_model, preferred_device, preferred_compute)]
    if preferred_device != "cpu":
        attempts.append((fallback_model, "cpu", "int8"))

    failures: list[str] = []
    for model_name, device, compute_type in attempts:
        stop()
        logger(f"Whisper: loading {model_name} on {device}")
        model = None
        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                local_files_only=local_only,
            )
            language = str(config.get("whisper_language", "")).strip() or None
            generated, info = model.transcribe(
                str(path),
                beam_size=5,
                language=language,
                task="transcribe",
                word_timestamps=True,
                vad_filter=False,
                condition_on_previous_text=True,
                temperature=0.0,
            )
            segments: list[dict[str, Any]] = []
            previous_text = ""
            for segment in generated:
                stop()
                text = _clean_text(segment.text)
                if not text or text.casefold() == previous_text.casefold():
                    continue
                previous_text = text
                segments.append(
                    {
                        "start": round(float(segment.start), 3),
                        "end": round(float(segment.end), 3),
                        "text": text,
                    }
                )
            return {
                "status": "completed",
                "model": model_name,
                "device": device,
                "language": getattr(info, "language", None),
                "language_probability": round(
                    float(getattr(info, "language_probability", 0.0) or 0.0), 4
                ),
                "segments": segments,
                "lrc": "\n".join(
                    f"[{_lrc_timestamp(item['start'])}] {item['text']}" for item in segments
                ),
            }
        except Exception as error:
            failures.append(f"{model_name}/{device}: {type(error).__name__}: {error}")
            logger(f"Whisper {model_name}/{device} failed: {error}; trying fallback")
        finally:
            if model is not None:
                del model
            gc.collect()
    raise RuntimeError("Whisper transcription failed: " + " | ".join(failures))


def transcribe_vibe_note(
    path: Path,
    config: PipelineConfig,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    _register_cuda_dll_directories(config)
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError(
            "faster-whisper is not installed; run start_pipeline.bat to install it"
        ) from error

    log = logger or (lambda _message: None)
    preferred_device = str(config.get("whisper_device", "cuda"))
    preferred_compute = str(config.get("whisper_compute_type", "float16"))
    voice_model = str(config.get("vibe_whisper_model", "small"))
    song_model = str(config.get("whisper_model", "large-v3"))
    fallback_model = str(config.get("whisper_cpu_fallback_model", "small"))
    local_only = bool(config.get("whisper_local_files_only", True))
    attempts: list[tuple[str, str, str]] = []
    for attempt in (
        (voice_model, preferred_device, preferred_compute),
        (song_model, preferred_device, preferred_compute),
        (fallback_model, "cpu", "int8"),
    ):
        if attempt not in attempts:
            attempts.append(attempt)

    failures: list[str] = []
    for model_name, device, compute_type in attempts:
        model = None
        try:
            log(f"Voice vibe: loading {model_name} on {device}")
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                local_files_only=local_only,
            )
            generated, info = model.transcribe(
                str(path),
                beam_size=3,
                language=str(config.get("vibe_whisper_language", "ru")) or None,
                task="transcribe",
                word_timestamps=False,
                vad_filter=True,
                condition_on_previous_text=True,
                temperature=0.0,
                initial_prompt=(
                    "Описание настроения песни, света, цвета, сюжета и визуального стиля "
                    "музыкального клипа."
                ),
            )
            segments = [_clean_text(segment.text) for segment in generated]
            raw_text = " ".join(item for item in segments if item).strip()
            text = clean_vibe_text(raw_text)
            if not text:
                raise RuntimeError("Voice note did not contain recognizable speech")
            return {
                "status": "completed",
                "model": model_name,
                "device": device,
                "language": getattr(info, "language", None),
                "raw_text": raw_text,
                "text": text,
            }
        except Exception as error:
            failures.append(f"{model_name}/{device}: {type(error).__name__}: {error}")
            log(f"Voice vibe {model_name}/{device} failed: {error}; trying fallback")
        finally:
            if model is not None:
                del model
            gc.collect()
    raise RuntimeError("Voice vibe transcription failed: " + " | ".join(failures))


def _register_cuda_dll_directories(config: PipelineConfig) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    configured = config.get("whisper_cuda_dll_dirs", []) or []
    candidates = [Path(str(item)).expanduser() for item in configured]
    try:
        comfy_root = config.path("comfy_root")
    except KeyError:
        comfy_root = None
    if comfy_root:
        packages = comfy_root / "python_embeded" / "Lib" / "site-packages"
        candidates.extend((packages / "torch" / "lib", packages / "ctranslate2"))
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else (config.base_dir / candidate).resolve()
        path = path.resolve()
        if path in _CUDA_DLL_PATHS or not path.is_dir():
            continue
        _CUDA_DLL_HANDLES.append(os.add_dll_directory(str(path)))
        _CUDA_DLL_PATHS.add(path)
        current_path = os.environ.get("PATH", "")
        entries = {item.casefold() for item in current_path.split(os.pathsep) if item}
        if str(path).casefold() not in entries:
            os.environ["PATH"] = str(path) + os.pathsep + current_path


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" -\t\r\n")


def _lrc_timestamp(seconds: float) -> str:
    hundredths = max(0, round(float(seconds) * 100))
    minutes, remainder = divmod(hundredths, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"
