from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from .audio import ffmpeg_executable
from .branding import BrandingComposer, apply_branding_timeline
from .config import PipelineConfig
from .davinci import write_fcpxml
from .directing import output_dimensions
from .state import ProjectStore
from .syntx import validate_video


class MontageBuilder:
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

    def build(self, stop: Callable[[], None]) -> Path:
        state = self.store.load(self.project_id)
        scenes = state.get("scenes", [])
        if not scenes:
            raise RuntimeError("There are no scenes to edit")
        video_dir = self.paths.directory("videos")
        draft_dir = self.paths.directory("draft")
        clips_dir = self.paths.directory("draft/clips")
        ffmpeg = ffmpeg_executable()
        width, height = output_dimensions(
            str(state.get("settings", {}).get("aspect_ratio", "16:9")),
            (
                int(self.config.get("ffmpeg_video_width", 1280)),
                int(self.config.get("ffmpeg_video_height", 720)),
            ),
        )
        fps = int(self.config.get("ffmpeg_fps", 24))
        anti_slop = bool(state.get("settings", {}).get("anti_slop", True))
        title_text = self._title_text(state)
        title_scene = self._title_scene(scenes)
        (draft_dir / "TITLE.txt").write_text(title_text + "\n", encoding="utf-8")
        title_overlay = draft_dir / "title-overlay.png"
        _render_title_overlay(title_overlay, title_text, width, height)
        clips: list[Path] = []
        timeline: list[dict[str, Any]] = []
        cursor = 0.0
        for position, scene in enumerate(scenes, start=1):
            stop()
            stem = f"{state['prefix']}-{int(scene['index']):03d}"
            source = video_dir / f"{stem}.mp4"
            if not validate_video(source):
                raise RuntimeError(f"Video is missing or invalid: {source.name}")
            duration = max(0.25, float(scene["duration"]))
            clip = clips_dir / f"{stem}.mp4"
            transition_type, transition_effect, transition_duration = _transition_plan(
                scene,
                position,
                anti_slop=anti_slop,
                previous_scene=scenes[position - 2] if position > 1 else None,
            )
            has_title = int(scene["index"]) == title_scene
            title_start = min(0.4, max(0.15, duration * 0.08))
            title_duration = min(
                float(self.config.get("montage_title_seconds", 3.0)),
                max(0.8, duration - title_start - 0.15),
            )
            signature = {
                "version": 4,
                "width": width,
                "height": height,
                "fps": fps,
                "duration": round(duration, 3),
                "transition_effect": transition_effect,
                "transition_duration": transition_duration,
                "title": title_text if has_title else "",
                "title_start": round(title_start, 3) if has_title else 0.0,
                "title_duration": round(title_duration, 3) if has_title else 0.0,
            }
            settings_file = clip.with_suffix(".montage.json")
            requires_new_filter = transition_effect != "none" or has_title
            if not self._clip_is_current(
                clip,
                source,
                settings_file,
                signature,
                requires_new_filter,
            ):
                temporary = clip.with_suffix(".rendering.mp4")
                base_filter = _clip_filter(
                    width,
                    height,
                    fps,
                    transition_effect,
                    transition_duration,
                )
                command = [ffmpeg, "-y", "-v", "error", "-i", str(source)]
                if has_title:
                    command.extend(
                        [
                            "-loop",
                            "1",
                            "-framerate",
                            str(fps),
                            "-i",
                            str(title_overlay),
                        ]
                    )
                command.extend(["-t", f"{duration:.3f}", "-an"])
                if has_title:
                    command.extend(
                        [
                            "-filter_complex",
                            _title_filter_complex(
                                base_filter,
                                title_start,
                                title_duration,
                            ),
                            "-map",
                            "[v]",
                        ]
                    )
                else:
                    command.extend(["-vf", base_filter])
                command.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        str(temporary),
                    ]
                )
                self._run(command)
                temporary.replace(clip)
                settings_file.write_text(
                    json.dumps(signature, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            clips.append(clip)
            timeline_item: dict[str, Any] = {
                "kind": "main",
                "scene": int(scene["index"]),
                "file": source.name,
                "timeline_start": round(cursor, 3),
                "timeline_end": round(cursor + duration, 3),
                "source_in": 0.0,
                "source_out": round(duration, 3),
                "transition_type": transition_type,
                "transition_effect": transition_effect,
                "transition_duration": transition_duration,
                "transition_in": str(scene.get("transition_in", "")),
                "transition_out": str(scene.get("transition_out", "")),
                "cut_reason": str(scene.get("cut_reason", "")),
                "editorial_intent": str(scene.get("editorial_intent", "")),
                "pace": str(scene.get("pace", "")),
                "shot_size": str(scene.get("shot_size", "")),
                "sequence_id": str(scene.get("sequence_id", "")),
                "camera_axis": str(scene.get("camera_axis", "")),
                "screen_direction": str(scene.get("screen_direction", "")),
                "action_state_in": str(scene.get("action_state_in", "")),
                "action_state_out": str(scene.get("action_state_out", "")),
                "selected_candidate": str(scene.get("selected_candidate", "")),
                "fallback_used": bool(scene.get("fallback_used", False)),
                "video_qc": scene.get("video_qc", {}),
            }
            if has_title:
                timeline_item["title"] = {
                    "text": title_text,
                    "timeline_start": round(cursor + title_start, 3),
                    "duration": round(title_duration, 3),
                    "editable_source": "source/montage_title.txt",
                }
            timeline.append(timeline_item)
            cursor += duration
            self.store.set_stage(
                self.project_id,
                "montage",
                "running",
                f"Prepared {position} of {len(scenes)} clips",
                position,
                len(scenes),
            )
        concat_file = draft_dir / "concat.txt"
        concat_file.write_text(
            "".join(f"file '{_escape_concat_path(path)}'\n" for path in clips),
            encoding="utf-8",
        )
        silent = draft_dir / f"{state['prefix']}-SILENT.mp4"
        self._run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(silent),
            ]
        )
        audio = self.paths.root / state["inputs"]["audio"]
        main = draft_dir / f"{state['prefix']}-MAIN.mp4"
        temporary_main = draft_dir / f"{state['prefix']}-MAIN.rendering.mp4"
        self._run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(silent),
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "320k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(temporary_main),
            ]
        )
        temporary_main.replace(main)
        if not validate_video(main, 100_000):
            raise RuntimeError("The main montage did not pass MP4 validation")
        final = draft_dir / f"{state['prefix']}-DRAFT.mp4"
        branding = BrandingComposer(self.config, self.logger).compose(
            main,
            final,
            draft_dir,
            str(state["prefix"]),
            width,
            height,
            fps,
            stop,
        )
        if not validate_video(final, 100_000):
            raise RuntimeError("The draft montage did not pass MP4 validation")
        timeline = apply_branding_timeline(timeline, branding)
        (draft_dir / "timeline.json").write_text(
            json.dumps(timeline, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._write_edl(draft_dir / f"{state['prefix']}.edl", timeline, fps)
        fcpxml = write_fcpxml(
            draft_dir / f"{state['prefix']}.fcpxml",
            self.paths.root,
            state,
            timeline,
            audio,
            width,
            height,
            fps,
            title_text,
        )
        self.store.update(
            self.project_id,
            lambda data: data.setdefault("artifacts", {}).update(
                {
                    "draft_video": str(final.relative_to(self.paths.root)),
                    "timeline": "draft/timeline.json",
                    "davinci_edl": str(
                        (draft_dir / f"{state['prefix']}.edl").relative_to(self.paths.root)
                    ),
                    "davinci_fcpxml": str(fcpxml.relative_to(self.paths.root)),
                    "montage_title": "source/montage_title.txt",
                    "cinematic_edit_version": 4,
                    "branding": branding.artifact(),
                }
            ),
        )
        return final

    def _title_text(self, state: dict[str, Any]) -> str:
        source = self.paths.directory("source") / "montage_title.txt"
        if source.is_file():
            value = source.read_text(encoding="utf-8").strip()
            if value:
                return value
        label = str(self.config.get("montage_label", "ARTIST")).strip() or "ARTIST"
        separator = str(self.config.get("montage_title_separator", " — "))
        value = f"{label}{separator}{str(state['title']).strip()}"
        source.write_text(value + "\n", encoding="utf-8")
        return value

    def _title_scene(self, scenes: list[dict[str, Any]]) -> int:
        preferred = int(self.config.get("montage_title_scene", 2))
        indexes = [int(scene["index"]) for scene in scenes]
        return preferred if preferred in indexes else indexes[0]

    @staticmethod
    def _clip_is_current(
        clip: Path,
        source: Path,
        settings_file: Path,
        signature: dict[str, Any],
        requires_new_filter: bool,
    ) -> bool:
        if not validate_video(clip) or clip.stat().st_mtime < source.stat().st_mtime:
            return False
        if settings_file.is_file():
            try:
                return json.loads(settings_file.read_text(encoding="utf-8")) == signature
            except (OSError, ValueError, json.JSONDecodeError):
                return False
        if requires_new_filter:
            return False
        settings_file.write_text(
            json.dumps(signature, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True

    @staticmethod
    def _run(command: list[str]) -> None:
        result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-1500:].strip())

    @staticmethod
    def _write_edl(path: Path, timeline: list[dict[str, Any]], fps: int) -> None:
        lines = ["TITLE: AUTOMATED MUSIC VIDEO", "FCM: NON-DROP FRAME", ""]
        for event, item in enumerate(timeline, start=1):
            source_out = _timecode(float(item["source_out"]), fps)
            record_in = _timecode(float(item["timeline_start"]), fps)
            record_out = _timecode(float(item["timeline_end"]), fps)
            lines.append(
                f"{event:03d}  AX       V     C        00:00:00:00 {source_out} "
                f"{record_in} {record_out}"
            )
            lines.append(f"* FROM CLIP NAME: {item['file']}")
            lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")


def _transition_plan(
    scene: dict[str, Any],
    position: int,
    anti_slop: bool = False,
    previous_scene: dict[str, Any] | None = None,
) -> tuple[str, str, float]:
    text = " ".join(
        str(scene.get(key, "")) for key in ("transition_in", "transition_out")
    ).casefold()
    if anti_slop:
        if position == 1:
            return "opening_cut", "none", 0.0
        same_sequence = bool(
            previous_scene
            and str(scene.get("sequence_id", ""))
            and str(scene.get("sequence_id", ""))
            == str(previous_scene.get("sequence_id", ""))
        )
        previous_action = str((previous_scene or {}).get("action_state_out", "")).strip()
        action_in = str(scene.get("action_state_in", "")).strip()
        if same_sequence and previous_action and action_in == previous_action:
            return "cut_on_action", "none", 0.0
        if same_sequence and "eyeline" in text:
            return "eyeline_cut", "none", 0.0
        if same_sequence and "match" in text:
            return "match_cut", "none", 0.0
        if same_sequence:
            return "continuity_cut", "none", 0.0
        return "sequence_cut", "none", 0.0
    if position == 1 and "fade" in text:
        return "fade_from_white", "fade_from_white", 0.4
    if "white bloom" in text or "solar white" in text:
        return "motivated_white_bridge", "fade_from_white", 0.25
    if "dissolve" in text or "crossfade" in text:
        return "dissolve", "fade_from_black", 0.3
    if "match" in text:
        return "match_cut", "none", 0.0
    if "action cut" in text or "motion cut" in text:
        return "cut_on_action", "none", 0.0
    if "eyeline" in text:
        return "eyeline_cut", "none", 0.0
    if "impact" in text or "hard cut" in text or "musical-accent" in text:
        return "impact_cut", "none", 0.0
    if "without a visible cut" in text or "continuous" in text:
        return "continuity_bridge", "none", 0.0
    return "motivated_cut", "none", 0.0


def _clip_filter(
    width: int,
    height: int,
    fps: int,
    transition_effect: str,
    transition_duration: float,
) -> str:
    filters = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
        "setsar=1",
        f"fps={fps}",
    ]
    if transition_effect == "fade_from_white":
        filters.append(f"fade=t=in:st=0:d={transition_duration:.3f}:color=white")
    elif transition_effect == "fade_from_black":
        filters.append(f"fade=t=in:st=0:d={transition_duration:.3f}:color=black")
    filters.append("format=yuv420p")
    return ",".join(filters)


def _title_filter_complex(
    base_filter: str,
    title_start: float,
    title_duration: float,
) -> str:
    title_end = title_start + title_duration
    fade_in = min(0.35, title_duration / 3)
    fade_out = min(0.4, title_duration / 3)
    fade_out_start = max(title_start + fade_in, title_end - fade_out)
    return (
        f"[0:v]{base_filter}[base];"
        "[1:v]format=rgba,"
        f"fade=t=in:st={title_start:.3f}:d={fade_in:.3f}:alpha=1,"
        f"fade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}:alpha=1,"
        "setpts=PTS-STARTPTS[title];"
        f"[base][title]overlay=0:0:enable='between(t,{title_start:.3f},{title_end:.3f})',"
        "format=yuv420p[v]"
    )


def _render_title_overlay(path: Path, text: str, width: int, height: int) -> Path:
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font_path = _font_path()
    if font_path is None:
        raise RuntimeError("No Unicode font is available for the montage title")
    font_size = max(24, round(height * 0.052))
    max_width = round(width * 0.86)
    while True:
        font = ImageFont.truetype(str(font_path), font_size)
        bounds = draw.textbbox((0, 0), text, font=font)
        text_width = bounds[2] - bounds[0]
        if text_width <= max_width or font_size <= 18:
            break
        font_size -= 1
    text_height = bounds[3] - bounds[1]
    left = round(width * 0.055)
    visible_top = height - round(height * 0.09) - text_height
    text_y = visible_top - bounds[1]
    pad_x = max(10, round(height * 0.019))
    pad_y = max(6, round(height * 0.011))
    draw.rounded_rectangle(
        (
            left - pad_x,
            visible_top - pad_y,
            left + text_width + pad_x,
            visible_top + text_height + pad_y,
        ),
        radius=max(4, round(height * 0.008)),
        fill=(0, 0, 0, 82),
    )
    shadow = max(1, round(height / 360))
    draw.text(
        (left + shadow, text_y + shadow),
        text,
        font=font,
        fill=(0, 0, 0, 210),
    )
    draw.text((left, text_y), text, font=font, fill=(255, 255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
    return path


def _font_path() -> Path | None:
    candidates = (
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    )
    return next((path for path in candidates if path.is_file()), None)


def _escape_concat_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "'\\''")


def _timecode(seconds: float, fps: int) -> str:
    frames = max(0, round(seconds * fps))
    hours, remainder = divmod(frames, fps * 3600)
    minutes, remainder = divmod(remainder, fps * 60)
    secs, frame = divmod(remainder, fps)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frame:02d}"
