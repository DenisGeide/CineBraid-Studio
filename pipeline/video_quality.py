from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .audio import ffmpeg_executable


@dataclass(frozen=True)
class VideoMetrics:
    candidate_id: str
    path: str
    local_score: float
    fidelity_score: float
    stability_score: float
    flicker_score: float
    motion_score: float
    motion_median_delta: float
    motion_p95_delta: float
    motion_range_delta: float
    active_motion_ratio: float
    static: bool
    start_time: float
    duration: float
    frame_count: int
    rejected: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["reasons"] = list(self.reasons)
        return result


def analyze_candidate(
    candidate_id: str,
    video_path: Path,
    source_image: Path,
    target_duration: float,
    sample_fps: float = 2.0,
    require_motion: bool = True,
    minimum_motion_delta: float = 0.0025,
    minimum_motion_range: float = 0.008,
    minimum_active_motion_ratio: float = 0.01,
) -> VideoMetrics:
    frames = decode_video_frames(video_path, sample_fps=sample_fps)
    source = _source_frame(source_image)
    normalized = frames.astype(np.float32) / 255.0
    motion_frames = _spatial_pool(normalized)
    source_normalized = source.astype(np.float32) / 255.0
    source_delta = np.mean(np.abs(normalized - source_normalized), axis=(1, 2, 3))
    if len(motion_frames) > 1:
        adjacent = np.mean(
            np.abs(motion_frames[1:] - motion_frames[:-1]),
            axis=(1, 2, 3),
        )
    else:
        adjacent = np.zeros(1, dtype=np.float32)
    brightness = np.mean(normalized, axis=(1, 2, 3))

    window_frames = min(
        len(normalized),
        max(2, int(round(max(0.5, target_duration) * sample_fps))),
    )
    best_start = 0
    best_rank = (1, float("inf"))
    for start in range(max(1, len(normalized) - window_frames + 1)):
        end = start + window_frames
        window_frames_data = motion_frames[start:end]
        window_source = source_delta[start:end]
        window_adjacent = adjacent[start : max(start + 1, end - 1)]
        window_brightness = brightness[start:end]
        window_median = (
            float(np.median(window_adjacent)) if window_adjacent.size else 0.0
        )
        jump = float(np.percentile(window_adjacent, 95)) if window_adjacent.size else 0.0
        motion_range, active_motion_ratio = _motion_extent(window_frames_data)
        static = _effectively_static(
            window_median,
            jump,
            motion_range,
            active_motion_ratio,
            minimum_motion_delta,
            minimum_motion_range,
            minimum_active_motion_ratio,
        )
        flicker = (
            float(np.percentile(np.abs(np.diff(window_brightness)), 90))
            if window_brightness.size > 1
            else 0.0
        )
        cost = float(np.mean(window_source)) * 0.42 + jump * 0.43 + flicker * 0.15
        rank = (1 if static else 0, cost)
        if rank < best_rank:
            best_start, best_rank = start, rank

    end = best_start + window_frames
    selected_frames = motion_frames[best_start:end]
    selected_source = source_delta[best_start:end]
    selected_adjacent = adjacent[best_start : max(best_start + 1, end - 1)]
    selected_brightness = brightness[best_start:end]
    first_delta = float(selected_source[0])
    median_delta = float(np.median(selected_adjacent)) if selected_adjacent.size else 0.0
    p95_delta = float(np.percentile(selected_adjacent, 95)) if selected_adjacent.size else 0.0
    motion_range, active_motion_ratio = _motion_extent(selected_frames)
    static = _effectively_static(
        median_delta,
        p95_delta,
        motion_range,
        active_motion_ratio,
        minimum_motion_delta,
        minimum_motion_range,
        minimum_active_motion_ratio,
    )
    brightness_jump = (
        float(np.percentile(np.abs(np.diff(selected_brightness)), 90))
        if selected_brightness.size > 1
        else 0.0
    )

    fidelity_score = _score_below(first_delta, good=0.08, bad=0.46)
    stability_score = _score_below(p95_delta, good=0.035, bad=0.30)
    flicker_score = _score_below(brightness_jump, good=0.012, bad=0.15)
    motion_score = _motion_score(median_delta, static=static)
    local_score = round(
        fidelity_score * 0.34
        + stability_score * 0.42
        + flicker_score * 0.15
        + motion_score * 0.09,
        1,
    )

    reasons: list[str] = []
    if len(normalized) < 3:
        reasons.append("too_few_decoded_frames")
    if first_delta > 0.50:
        reasons.append("source_identity_drift")
    if p95_delta > 0.34:
        reasons.append("large_temporal_jump")
    if brightness_jump > 0.19:
        reasons.append("severe_flicker")
    if float(np.min(selected_brightness)) < 0.01 or float(np.max(selected_brightness)) > 0.99:
        reasons.append("clipped_luminance")
    if require_motion and static:
        reasons.append("static_video")

    return VideoMetrics(
        candidate_id=candidate_id,
        path=str(video_path),
        local_score=local_score,
        fidelity_score=round(fidelity_score, 1),
        stability_score=round(stability_score, 1),
        flicker_score=round(flicker_score, 1),
        motion_score=round(motion_score, 1),
        motion_median_delta=round(median_delta, 6),
        motion_p95_delta=round(p95_delta, 6),
        motion_range_delta=round(motion_range, 6),
        active_motion_ratio=round(active_motion_ratio, 6),
        static=static,
        start_time=round(best_start / sample_fps, 3),
        duration=round(target_duration, 3),
        frame_count=len(normalized),
        rejected=bool(reasons),
        reasons=tuple(reasons),
    )


def decode_video_frames(
    video_path: Path,
    sample_fps: float = 2.0,
    width: int = 192,
    height: int = 108,
    maximum_seconds: float = 12.0,
) -> np.ndarray:
    command = [
        ffmpeg_executable(),
        "-v",
        "error",
        "-i",
        str(video_path),
        "-t",
        str(maximum_seconds),
        "-vf",
        (
            f"fps={sample_fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        ),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, timeout=120, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace")[-500:].strip()
        raise RuntimeError(f"Could not decode {video_path.name}: {detail}")
    frame_bytes = width * height * 3
    count = len(result.stdout) // frame_bytes
    if count < 1:
        raise RuntimeError(f"No video frames decoded from {video_path.name}")
    usable = result.stdout[: count * frame_bytes]
    return np.frombuffer(usable, dtype=np.uint8).reshape(count, height, width, 3).copy()


def create_review_sheet(
    entries: list[dict[str, Any]],
    target: Path,
) -> Path:
    if not entries:
        raise ValueError("At least one candidate is required for a review sheet")
    tile_width, tile_height, label_height = 240, 135, 28
    columns = 4
    rows = len(entries)
    sheet = Image.new(
        "RGB",
        (columns * tile_width, rows * (tile_height + label_height)),
        "#111513",
    )
    draw = ImageDraw.Draw(sheet)
    font = _font(16)
    headings = ("SOURCE", "START", "MIDDLE", "END")
    for row, entry in enumerate(entries):
        y = row * (tile_height + label_height)
        source_path = Path(entry["source_image"])
        video_path = Path(entry["video_path"])
        frames = decode_video_frames(video_path, sample_fps=1.5)
        indices = (0, len(frames) // 2, len(frames) - 1)
        with Image.open(source_path) as source:
            source_tile = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"),
                (tile_width, tile_height),
                method=Image.Resampling.LANCZOS,
            )
        tiles = [source_tile]
        tiles.extend(Image.fromarray(frames[index], mode="RGB").resize((tile_width, tile_height)) for index in indices)
        for column, tile in enumerate(tiles):
            x = column * tile_width
            sheet.paste(tile, (x, y))
            draw.text((x + 8, y + 7), headings[column], fill="#ffffff", font=font)
        candidate_id = str(entry["candidate_id"])
        draw.rectangle(
            (0, y + tile_height, columns * tile_width, y + tile_height + label_height),
            fill="#1c2420",
        )
        draw.text(
            (8, y + tile_height + 4),
            candidate_id,
            fill="#83dfbc",
            font=font,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, format="JPEG", quality=90, optimize=True)
    return target


def render_selected_candidate(
    source_video: Path,
    target: Path,
    start_time: float,
    duration: float,
    width: int,
    height: int,
    fps: int,
) -> None:
    filters = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},fps={fps},format=yuv420p"
    )
    command = [
        ffmpeg_executable(),
        "-y",
        "-v",
        "error",
        "-ss",
        str(max(0.0, start_time)),
        "-i",
        str(source_video),
        "-t",
        str(max(0.5, duration)),
        "-vf",
        filters,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        _temporary_video(target),
    ]
    _run_render(command, target)


def render_still_fallback(
    source_image: Path,
    target: Path,
    duration: float,
    width: int,
    height: int,
    fps: int,
    camera_profile: str = "locked",
) -> None:
    base = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    if camera_profile == "locked":
        filters = f"{base},fps={fps},format=yuv420p"
    else:
        total_frames = max(1, int(round(max(0.5, duration) * fps)))
        zoom_step = 0.025 / total_frames
        zoom = f"min(1+on*{zoom_step:.10f}\\,1.025)"
        filters = (
            f"{base},zoompan=z='{zoom}':"
            "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p"
        )
    command = [
        ffmpeg_executable(),
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(source_image),
        "-t",
        str(max(0.5, duration)),
        "-vf",
        filters,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        _temporary_video(target),
    ]
    _run_render(command, target)


def _source_frame(path: Path, width: int = 192, height: int = 108) -> np.ndarray:
    with Image.open(path) as source:
        frame = ImageOps.fit(
            ImageOps.exif_transpose(source).convert("RGB"),
            (width, height),
            method=Image.Resampling.LANCZOS,
        )
    return np.asarray(frame, dtype=np.uint8)


def _score_below(value: float, good: float, bad: float) -> float:
    if value <= good:
        return 100.0
    if value >= bad:
        return 0.0
    return 100.0 * (bad - value) / (bad - good)


def _motion_extent(frames: np.ndarray) -> tuple[float, float]:
    if len(frames) < 2:
        return 0.0, 0.0
    temporal_range = np.max(frames, axis=0) - np.min(frames, axis=0)
    pixel_range = np.max(temporal_range, axis=2)
    return float(np.mean(temporal_range)), float(np.mean(pixel_range >= 0.035))


def _spatial_pool(frames: np.ndarray, factor: int = 4) -> np.ndarray:
    if factor <= 1:
        return frames
    count, height, width, channels = frames.shape
    pooled_height = height // factor
    pooled_width = width // factor
    if pooled_height < 1 or pooled_width < 1:
        return frames
    cropped = frames[:, : pooled_height * factor, : pooled_width * factor]
    return cropped.reshape(
        count,
        pooled_height,
        factor,
        pooled_width,
        factor,
        channels,
    ).mean(axis=(2, 4))


def _effectively_static(
    median_delta: float,
    p95_delta: float,
    motion_range: float,
    active_motion_ratio: float,
    minimum_motion_delta: float,
    minimum_motion_range: float,
    minimum_active_motion_ratio: float,
) -> bool:
    return (
        p95_delta < max(0.0, minimum_motion_delta)
        and (
            motion_range < max(0.0, minimum_motion_range)
            or active_motion_ratio < max(0.0, minimum_active_motion_ratio)
        )
    )


def _motion_score(value: float, static: bool = False) -> float:
    if static:
        return 0.0
    if value <= 0.001:
        return 72.0
    if value <= 0.055:
        return 100.0
    if value >= 0.24:
        return 0.0
    return 100.0 * (0.24 - value) / (0.24 - 0.055)


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _temporary_video(target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".rendering.mp4")
    temporary.unlink(missing_ok=True)
    return str(temporary)


def _run_render(command: list[str], target: Path) -> None:
    temporary = target.with_suffix(".rendering.mp4")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-1000:].strip() or "ffmpeg render failed")
        if not _valid_mp4(temporary):
            raise RuntimeError(f"Rendered video did not pass validation: {target.name}")
        for attempt in range(10):
            try:
                temporary.replace(target)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _valid_mp4(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < 10_000:
            return False
        with path.open("rb") as handle:
            return b"ftyp" in handle.read(64)
    except OSError:
        return False
