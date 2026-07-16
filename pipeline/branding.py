from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .audio import ffmpeg_executable
from .config import PipelineConfig
from .syntx import validate_video


@dataclass(frozen=True)
class BrandingResult:
    intro_duration: float = 0.0
    outro_duration: float = 0.0
    intro_source: str = ""
    outro_source: str = ""

    def artifact(self) -> dict[str, Any]:
        return {"applied": True, **asdict(self)}


class BrandingComposer:
    def __init__(self, config: PipelineConfig, logger: Callable[[str], None]) -> None:
        self.config = config
        self.logger = logger
        self.ffmpeg = ffmpeg_executable()

    def compose(
        self,
        main: Path,
        final: Path,
        work_dir: Path,
        prefix: str,
        width: int,
        height: int,
        fps: int,
        stop: Callable[[], None],
    ) -> BrandingResult:
        intro_source = self._asset("montage_intro_path")
        outro_source = self._asset("montage_outro_path")
        cache = work_dir / "branding"
        cache.mkdir(parents=True, exist_ok=True)
        stop()
        main_ready, _ = self._prepare_main(main, cache, prefix, stop)
        sequence: list[Path] = []
        intro_duration = 0.0
        outro_duration = 0.0
        if intro_source is not None:
            intro, intro_duration = self._prepare_intro(
                intro_source,
                cache,
                width,
                height,
                fps,
                stop,
            )
            sequence.append(intro)
        sequence.append(main_ready)
        if outro_source is not None:
            outro_duration = max(1.0, float(self.config.get("montage_outro_seconds", 5.0)))
            fade_seconds = min(
                outro_duration,
                max(0.1, float(self.config.get("montage_outro_fade_seconds", 1.0))),
            )
            outro = self._prepare_outro(
                outro_source,
                cache,
                width,
                height,
                fps,
                outro_duration,
                fade_seconds,
                stop,
            )
            sequence.append(outro)
        self._concat(sequence, final, work_dir, width, height, fps, stop)
        self.logger(
            "Montage branding applied: "
            f"intro {intro_duration:.2f}s, main video, outro {outro_duration:.2f}s"
        )
        return BrandingResult(
            intro_duration=round(intro_duration, 3),
            outro_duration=round(outro_duration, 3),
            intro_source=str(intro_source or ""),
            outro_source=str(outro_source or ""),
        )

    def _asset(self, key: str) -> Path | None:
        raw = str(self.config.get(key, "")).strip()
        if not raw:
            return None
        path = Path(os.path.expandvars(raw)).expanduser()
        if not path.is_absolute():
            path = (self.config.base_dir / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Configured montage asset does not exist: {path}")
        return path

    def _prepare_main(
        self,
        source: Path,
        cache: Path,
        prefix: str,
        stop: Callable[[], None],
    ) -> tuple[Path, float]:
        duration, has_audio = self._probe(source)
        target = cache / f"{prefix}-MAIN-READY.mp4"
        if not self._needs_rebuild(target, source):
            return target, duration
        stop()
        temporary = target.with_suffix(".rendering.mp4")
        command = [self.ffmpeg, "-y", "-v", "error", "-i", str(source)]
        if has_audio:
            command.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "320k",
                ]
            )
        else:
            command[6:6] = [
                "-f",
                "lavfi",
                "-t",
                f"{duration:.3f}",
                "-i",
                "anullsrc=r=48000:cl=stereo",
            ]
            command.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "320k",
                    "-t",
                    f"{duration:.3f}",
                ]
            )
        command.extend(["-movflags", "+faststart", str(temporary)])
        self._run(command)
        temporary.replace(target)
        return target, duration

    def _prepare_intro(
        self,
        source: Path,
        cache: Path,
        width: int,
        height: int,
        fps: int,
        stop: Callable[[], None],
    ) -> tuple[Path, float]:
        duration, has_audio = self._probe(source)
        target = cache / f"INTRO-{width}x{height}-{fps}.mp4"
        if not self._needs_rebuild(target, source):
            return target, duration
        stop()
        temporary = target.with_suffix(".rendering.mp4")
        command = [self.ffmpeg, "-y", "-v", "error", "-i", str(source)]
        audio_input = 0
        if not has_audio:
            command.extend(
                [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                ]
            )
            audio_input = 1
        command.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                f"{audio_input}:a:0",
                "-vf",
                _video_filter(width, height, fps),
                "-af",
                f"aresample=48000,apad,atrim=duration={duration:.3f}",
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "320k",
                "-movflags",
                "+faststart",
                str(temporary),
            ]
        )
        self._run(command)
        temporary.replace(target)
        return target, duration

    def _prepare_outro(
        self,
        source: Path,
        cache: Path,
        width: int,
        height: int,
        fps: int,
        duration: float,
        fade_seconds: float,
        stop: Callable[[], None],
    ) -> Path:
        target = cache / (
            f"OUTRO-{width}x{height}-{fps}-{round(duration * 1000)}-"
            f"{round(fade_seconds * 1000)}.mp4"
        )
        if not self._needs_rebuild(target, source):
            return target
        stop()
        temporary = target.with_suffix(".rendering.mp4")
        fade_start = max(0.0, duration - fade_seconds)
        video_filter = (
            f"{_video_filter(width, height, fps)},"
            f"fade=t=out:st={fade_start:.3f}:d={fade_seconds:.3f}"
        )
        self._run(
            [
                self.ffmpeg,
                "-y",
                "-v",
                "error",
                "-loop",
                "1",
                "-i",
                str(source),
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                video_filter,
                "-t",
                f"{duration:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "320k",
                "-movflags",
                "+faststart",
                str(temporary),
            ]
        )
        temporary.replace(target)
        return target

    def _concat(
        self,
        sequence: list[Path],
        final: Path,
        work_dir: Path,
        width: int,
        height: int,
        fps: int,
        stop: Callable[[], None],
    ) -> None:
        stop()
        concat_file = work_dir / "branding-concat.txt"
        concat_file.write_text(
            "".join(f"file '{_escape_concat_path(path)}'\n" for path in sequence),
            encoding="utf-8",
        )
        temporary = final.with_suffix(".rendering.mp4")
        temporary.unlink(missing_ok=True)
        try:
            self._run(
                [
                    self.ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-fflags",
                    "+genpts",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(temporary),
                ]
            )
        except RuntimeError as copy_error:
            temporary.unlink(missing_ok=True)
            self.logger(f"Fast branded concat failed; using compatible encode: {copy_error}")
            command = [self.ffmpeg, "-y", "-v", "error"]
            for path in sequence:
                command.extend(["-i", str(path)])
            inputs = "".join(f"[{index}:v:0][{index}:a:0]" for index in range(len(sequence)))
            command.extend(
                [
                    "-filter_complex",
                    f"{inputs}concat=n={len(sequence)}:v=1:a=1[v][a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    str(fps),
                    "-s",
                    f"{width}x{height}",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "320k",
                    "-movflags",
                    "+faststart",
                    str(temporary),
                ]
            )
            self._run(command)
        minimum_size = int(self.config.get("montage_minimum_final_bytes", 100_000))
        if not validate_video(temporary, minimum_size):
            raise RuntimeError("Branded montage did not pass MP4 validation")
        temporary.replace(final)

    def _probe(self, path: Path) -> tuple[float, bool]:
        result = subprocess.run(
            [self.ffmpeg, "-hide_banner", "-i", str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = f"{result.stderr}\n{result.stdout}"
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output)
        if not match:
            raise RuntimeError(f"Could not determine media duration: {path}")
        duration = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
        return max(0.04, duration), bool(re.search(r"Stream #.*Audio:", output))

    @staticmethod
    def _needs_rebuild(target: Path, source: Path) -> bool:
        return not validate_video(target, 10_000) or target.stat().st_mtime < source.stat().st_mtime

    @staticmethod
    def _run(command: list[str]) -> None:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-2000:].strip())


def apply_branding_timeline(
    timeline: list[dict[str, Any]],
    result: BrandingResult,
) -> list[dict[str, Any]]:
    if any(item.get("kind") in {"intro", "outro"} for item in timeline):
        return timeline
    shifted: list[dict[str, Any]] = []
    cursor = 0.0
    if result.intro_duration > 0:
        shifted.append(
            {
                "kind": "intro",
                "scene": None,
                "file": Path(result.intro_source).name,
                "source_path": result.intro_source,
                "timeline_start": 0.0,
                "timeline_end": round(result.intro_duration, 3),
                "source_in": 0.0,
                "source_out": round(result.intro_duration, 3),
            }
        )
        cursor = result.intro_duration
    for item in timeline:
        current = dict(item)
        current["kind"] = current.get("kind", "main")
        current["timeline_start"] = round(float(item["timeline_start"]) + cursor, 3)
        current["timeline_end"] = round(float(item["timeline_end"]) + cursor, 3)
        if isinstance(current.get("title"), dict):
            current["title"] = dict(current["title"])
            current["title"]["timeline_start"] = round(
                float(current["title"]["timeline_start"]) + cursor,
                3,
            )
        shifted.append(current)
    main_end = max((float(item["timeline_end"]) for item in shifted), default=cursor)
    if result.outro_duration > 0:
        shifted.append(
            {
                "kind": "outro",
                "scene": None,
                "file": Path(result.outro_source).name,
                "source_path": result.outro_source,
                "timeline_start": round(main_end, 3),
                "timeline_end": round(main_end + result.outro_duration, 3),
                "source_in": 0.0,
                "source_out": round(result.outro_duration, 3),
            }
        )
    return shifted


def backup_unbranded(source: Path, target: Path) -> Path:
    if not validate_video(target, 10_000):
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".copying.mp4")
        shutil.copy2(source, temporary)
        temporary.replace(target)
    return target


def _video_filter(width: int, height: int, fps: int) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={fps},format=yuv420p"
    )


def _escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")
