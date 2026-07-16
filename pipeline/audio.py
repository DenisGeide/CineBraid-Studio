from __future__ import annotations

import math
import re
import subprocess
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return "ffmpeg"


def decode_audio(path: Path, sample_rate: int = 22050) -> tuple[np.ndarray, int]:
    command = [
        ffmpeg_executable(),
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, timeout=900)
        samples = np.frombuffer(result.stdout, dtype="<f4").copy()
        if samples.size:
            return samples, sample_rate
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        pass
    if path.suffix.lower() != ".wav":
        raise RuntimeError("FFmpeg could not decode the audio file")
    return _decode_wave(path)


def _decode_wave(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frames = source.readframes(source.getnframes())
    if sample_width == 1:
        values = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        values = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sample_width}")
    if channels > 1:
        values = values.reshape(-1, channels).mean(axis=1)
    return values, sample_rate


def analyze_audio(
    path: Path,
    lyrics: str,
    max_scene_duration: float = 8.0,
    min_scene_duration: float = 4.0,
    edit_dynamics: int = 55,
) -> dict[str, Any]:
    samples, sample_rate = decode_audio(path)
    if samples.size < sample_rate:
        raise ValueError("Audio is shorter than one second")
    samples = np.nan_to_num(samples, copy=False)
    peak = float(np.max(np.abs(samples)))
    if peak > 1.0:
        samples /= peak
    duration = samples.size / sample_rate
    times, energy, flux = _features(samples, sample_rate)
    novelty = _normalize(0.55 * _normalize(energy) + 0.45 * _normalize(flux))
    structure_novelty = _smooth_novelty(times, novelty)
    peaks = _pick_peaks(times, structure_novelty, minimum_distance=1.8)
    bpm = _estimate_bpm(novelty, times)
    boundaries = _scene_boundaries(
        duration,
        max_scene_duration,
        peaks,
        min_scene_duration,
        edit_dynamics,
    )
    lyric_segments = _parse_lyrics(lyrics, duration)
    scenes: list[dict[str, Any]] = []
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
        mask = (times >= start) & (times < end)
        scene_energy = float(energy[mask].mean()) if mask.any() else 0.0
        scene_flux = float(flux[mask].max()) if mask.any() else 0.0
        scene_duration = float(end - start)
        scenes.append(
            {
                "index": index,
                "start": round(float(start), 3),
                "end": round(float(end), 3),
                "duration": round(scene_duration, 3),
                "energy": round(scene_energy, 4),
                "transition_strength": round(scene_flux, 4),
                "lyric": _lyrics_for_interval(lyric_segments, start, end),
                "pace": _pace(scene_duration, scene_energy, min_scene_duration, max_scene_duration),
                "cut_reason": _cut_reason(end, duration, peaks),
            }
        )
    return {
        "duration": round(duration, 3),
        "sample_rate": sample_rate,
        "bpm": round(bpm, 1) if bpm else None,
        "peak_times": [round(float(item[0]), 3) for item in peaks[:500]],
        "scene_count": len(scenes),
        "max_scene_duration": max_scene_duration,
        "min_scene_duration": min_scene_duration,
        "edit_dynamics": max(0, min(100, int(edit_dynamics))),
        "segmentation": "adaptive",
        "base_scenes": deepcopy(scenes),
        "scenes": scenes,
    }


def _features(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame_size = 2048
    hop = 512
    count = max(1, 1 + (samples.size - frame_size) // hop)
    energy = np.empty(count, dtype=np.float32)
    flux = np.empty(count, dtype=np.float32)
    previous = np.zeros(frame_size // 2 + 1, dtype=np.float32)
    window = np.hanning(frame_size).astype(np.float32)
    for start_frame in range(0, count, 512):
        stop_frame = min(count, start_frame + 512)
        indices = np.arange(start_frame, stop_frame)[:, None] * hop + np.arange(frame_size)[None, :]
        frames = samples[indices] * window
        energy[start_frame:stop_frame] = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        spectra = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
        prior = np.vstack((previous, spectra[:-1]))
        flux[start_frame:stop_frame] = np.maximum(spectra - prior, 0).mean(axis=1)
        previous = spectra[-1]
    times = (np.arange(count) * hop + frame_size / 2) / sample_rate
    return times, _normalize(energy), _normalize(flux)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    low, high = np.percentile(values, [5, 95]) if values.size > 1 else (0.0, 1.0)
    if high <= low + 1e-9:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _smooth_novelty(times: np.ndarray, novelty: np.ndarray, seconds: float = 0.65) -> np.ndarray:
    if novelty.size < 5 or times.size < 2:
        return novelty
    step = max(1e-3, float(np.median(np.diff(times))))
    width = max(3, round(seconds / step))
    if width % 2 == 0:
        width += 1
    kernel = np.hanning(width).astype(np.float32)
    kernel /= max(float(kernel.sum()), 1e-6)
    return _normalize(np.convolve(novelty, kernel, mode="same"))


def _pick_peaks(
    times: np.ndarray,
    novelty: np.ndarray,
    minimum_distance: float = 0.3,
) -> list[tuple[float, float]]:
    if novelty.size < 3:
        return []
    threshold = float(np.percentile(novelty, 72))
    candidates = np.flatnonzero(
        (novelty[1:-1] >= novelty[:-2])
        & (novelty[1:-1] > novelty[2:])
        & (novelty[1:-1] >= threshold)
    ) + 1
    selected: list[tuple[float, float]] = []
    for index in sorted(candidates, key=lambda item: float(novelty[item]), reverse=True):
        when = float(times[index])
        if all(abs(when - existing[0]) >= minimum_distance for existing in selected):
            selected.append((when, float(novelty[index])))
    return sorted(selected)


def _estimate_bpm(novelty: np.ndarray, times: np.ndarray) -> float | None:
    if novelty.size < 10 or times.size < 2:
        return None
    rate = 1.0 / float(np.median(np.diff(times)))
    centered = novelty - novelty.mean()
    min_lag = max(1, int(rate * 60 / 190))
    max_lag = min(centered.size - 1, int(rate * 60 / 55))
    if max_lag <= min_lag:
        return None
    lags = range(min_lag, max_lag + 1)
    scores = [float(np.dot(centered[:-lag], centered[lag:])) for lag in lags]
    lag = min_lag + int(np.argmax(scores))
    return 60.0 * rate / lag if lag else None


def _scene_boundaries(
    duration: float,
    maximum: float,
    peaks: list[tuple[float, float]],
    minimum: float = 4.0,
    edit_dynamics: int = 55,
) -> list[float]:
    maximum = max(0.5, float(maximum))
    minimum = min(maximum, max(0.5, float(minimum)))
    dynamics = max(0.0, min(1.0, float(edit_dynamics) / 100.0))
    boundaries = [0.0]
    while duration - boundaries[-1] > maximum + 1e-6:
        previous = boundaries[-1]
        remaining = duration - previous
        count = max(2, math.ceil(remaining / maximum))
        ideal_duration = remaining / count
        lower = previous + minimum
        upper = min(previous + maximum, duration - minimum)
        choices = [item for item in peaks if lower <= item[0] <= upper]
        if choices:
            strongest = max(item[1] for item in choices)
            shortening = 0.35 + 0.65 * dynamics
            desired_duration = maximum - strongest * (maximum - minimum) * shortening
            target = previous + max(minimum, min(ideal_duration, desired_duration))
            chosen = max(
                choices,
                key=lambda item: item[1]
                - 0.42 * abs(item[0] - target) / max(0.5, maximum - minimum),
            )[0]
        else:
            chosen = previous + ideal_duration
        boundaries.append(float(min(max(chosen, lower), upper)))

    previous = boundaries[-1]
    remaining = duration - previous
    if remaining >= minimum * 2:
        choices = [
            item
            for item in peaks
            if previous + minimum <= item[0] <= duration - minimum and item[1] >= 0.78
        ]
        if choices:
            center = previous + remaining / 2
            chosen = max(choices, key=lambda item: item[1] - 0.18 * abs(item[0] - center))[0]
            boundaries.append(float(chosen))
    if not boundaries or abs(boundaries[-1] - duration) > 1e-6:
        boundaries.append(float(duration))
    return boundaries


def align_lyrics(analysis: dict[str, Any], lyrics: str) -> dict[str, Any]:
    aligned = deepcopy(analysis)
    duration = float(aligned.get("duration", 0.0))
    segments = _parse_lyrics(lyrics, duration)
    for key in ("base_scenes", "scenes"):
        for scene in aligned.get(key, []):
            scene["lyric"] = _lyrics_for_interval(
                segments,
                float(scene.get("start", 0.0)),
                float(scene.get("end", 0.0)),
            )
    return aligned


def _pace(duration: float, energy: float, minimum: float, maximum: float) -> str:
    span = max(0.1, maximum - minimum)
    relative = (duration - minimum) / span
    if relative <= 0.3 or energy >= 0.72:
        return "fast"
    if relative >= 0.75 and energy < 0.48:
        return "slow"
    return "medium"


def _cut_reason(end: float, duration: float, peaks: list[tuple[float, float]]) -> str:
    if abs(end - duration) < 1e-3:
        return "track_end"
    near = [strength for when, strength in peaks if abs(when - end) <= 0.18]
    return "musical_accent" if near and max(near) >= 0.45 else "timing_balance"


def _parse_lyrics(text: str, duration: float) -> list[tuple[float, float, str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    timed: list[tuple[float, str]] = []
    pattern = re.compile(r"^\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]\s*(.*)$")
    for line in lines:
        match = pattern.match(line)
        if match:
            timed.append((int(match.group(1)) * 60 + float(match.group(2)), match.group(3)))
    if timed:
        return [
            (start, timed[index + 1][0] if index + 1 < len(timed) else duration, value)
            for index, (start, value) in enumerate(timed)
        ]
    if not lines:
        return []
    weights = np.asarray([max(8, len(line)) for line in lines], dtype=np.float64)
    edges = np.concatenate(([0.0], np.cumsum(weights) / weights.sum() * duration))
    return [(float(edges[i]), float(edges[i + 1]), line) for i, line in enumerate(lines)]


def _lyrics_for_interval(
    segments: list[tuple[float, float, str]],
    start: float,
    end: float,
) -> str:
    values = [text for left, right, text in segments if left < end and right > start]
    return " / ".join(dict.fromkeys(values))
