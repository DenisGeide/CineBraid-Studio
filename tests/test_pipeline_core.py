from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import wave
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main as syntx_main
from pipeline.audio import _scene_boundaries, align_lyrics, analyze_audio, ffmpeg_executable
from pipeline.branding import BrandingComposer, BrandingResult, apply_branding_timeline
from pipeline.branding_watch import _settle_after_branding
from pipeline.comfy import ComfyWatermarkProcessor
from pipeline.config import PipelineConfig
from pipeline.davinci import write_fcpxml
from pipeline.development import render_treatment
from pipeline.directing import creative_brief, infer_director_intent, output_dimensions
from pipeline.export import OutputOrganizer
from pipeline.gemini import (
    GeminiGenerationError,
    GeminiImageGenerator,
    GeminiLoginManager,
    GeminiRegionBlocked,
    _prompt_fingerprint,
    gemini_profile_ready,
)
from pipeline.images import create_contact_sheets, validate_generated_image
from pipeline.llm import _communicate_cancellable
from pipeline.montage import (
    _clip_filter,
    _render_title_overlay,
    _title_filter_complex,
    _transition_plan,
)
from pipeline.orchestrator import PipelineRunner
from pipeline.queue import PipelineQueue
from pipeline.state import STAGES, ProjectStore, utc_now
from pipeline.storyboard import (
    _apply_safe_motion_plan,
    _apply_subject_locks,
    _enforce_scene_continuity,
    _merge_scene_slots,
    _normalize_visual_bible,
    _scene_batch_honors_intent,
    _sequence_plan_covers,
    _visual_bible_honors_intent,
    apply_editorial_splits,
)
from pipeline.syntx import SyntxBridge, _upgrade_legacy_motion_scene, validate_video
from pipeline.vibe import clean_vibe_text, suggest_song_vibes
from pipeline.video_quality import analyze_candidate, render_still_fallback
from pipeline.web import create_app


def make_wave(path: Path, duration: float = 25.0, sample_rate: int = 22050) -> None:
    times = np.arange(round(duration * sample_rate)) / sample_rate
    samples = 0.18 * np.sin(2 * math.pi * 220 * times)
    for pulse in (7.7, 15.5, 23.1):
        mask = np.abs(times - pulse) < 0.05
        samples[mask] += 0.75 * np.hanning(mask.sum())
    pcm = np.clip(samples, -1, 1)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes((pcm * 32767).astype("<i2").tobytes())


def test_audio_analysis_obeys_eight_second_limit(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio)
    result = analyze_audio(audio, "one\ntwo\nthree\nfour", 8.0)
    assert result["scene_count"] >= 4
    assert result["duration"] == 25.0
    assert result["segmentation"] == "adaptive"
    assert all(4.0 <= scene["duration"] <= 8.0 for scene in result["scenes"])
    assert any(scene["duration"] < 6.0 for scene in result["scenes"])
    assert abs(sum(scene["duration"] for scene in result["scenes"]) - 25.0) < 0.01


def test_song_vibe_analysis_and_voice_cleanup_are_deterministic(tmp_path: Path) -> None:
    audio = tmp_path / "vibe.wav"
    make_wave(audio, duration=4.0)

    result = suggest_song_vibes(audio)
    cleaned = clean_vibe_text(
        "Ну, короче, я хочу, типа, солнечно и легко, без мрачной ночи, блядь."
    )

    assert result["summary"]
    assert len(result["suggestions"]) == 3
    assert all(item["label"] and item["text"] for item in result["suggestions"])
    assert "солнечно" in cleaned.casefold()
    assert "мрачной ночи" in cleaned.casefold()
    assert "короче" not in cleaned.casefold()
    assert "блядь" not in cleaned.casefold()


def test_adaptive_boundaries_shorten_on_structural_accents() -> None:
    assert _scene_boundaries(16.0, 8.0, [], 4.0) == [0.0, 8.0, 16.0]
    assert _scene_boundaries(16.0, 8.0, [(4.0, 1.0), (12.0, 1.0)], 4.0) == [
        0.0,
        4.0,
        12.0,
        16.0,
    ]


def test_edited_lrc_is_realigned_without_decoding_audio() -> None:
    analysis = {
        "duration": 8.0,
        "scenes": [
            {"index": 1, "start": 0.0, "end": 4.0},
            {"index": 2, "start": 4.0, "end": 8.0},
        ],
    }
    aligned = align_lyrics(analysis, "[00:00.00] first\n[00:04.00] second")
    assert [scene["lyric"] for scene in aligned["scenes"]] == ["first", "second"]
    assert "lyric" not in analysis["scenes"][0]


def test_project_state_and_names_are_resume_safe(tmp_path: Path) -> None:
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Ночной Город", "brief", "lyrics", audio)
    assert state["prefix"] == "NOCHNOY_GOROD"
    assert state["id"].startswith("nochnoy-gorod-")
    store.set_stage(state["id"], "analysis", "completed", total=3)
    restored = store.load(state["id"])
    assert restored["stages"]["analysis"]["status"] == "completed"
    assert not list(store.paths(state["id"]).root.glob("*.tmp"))


def test_contact_sheets_are_limited_to_two(tmp_path: Path) -> None:
    root = tmp_path / "project"
    images = root / "images"
    images.mkdir(parents=True)
    scenes = []
    for index in range(1, 8):
        pixels = np.random.default_rng(index).integers(0, 255, (576, 1024, 3), dtype=np.uint8)
        Image.fromarray(pixels, "RGB").save(images / f"TEST-{index:03d}.png")
        scenes.append({"index": index})
    outputs = create_contact_sheets(root, {"prefix": "TEST", "scenes": scenes})
    assert len(outputs) == 2
    assert all(path.stat().st_size > 10_000 for path in outputs)


def test_generated_image_validation_checks_ratio_and_content(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    wide = tmp_path / "wide.png"
    square = tmp_path / "square.png"
    flat = tmp_path / "flat.png"
    Image.fromarray(rng.integers(0, 255, (576, 1024, 3), dtype=np.uint8), "RGB").save(wide)
    Image.fromarray(rng.integers(0, 255, (768, 768, 3), dtype=np.uint8), "RGB").save(square)
    Image.fromarray(rng.integers(125, 130, (576, 1024, 3), dtype=np.uint8), "RGB").save(flat)

    assert validate_generated_image(wide, "16:9")
    assert not validate_generated_image(square, "16:9")
    assert not validate_generated_image(flat, "16:9")


def test_gemini_resume_reconciles_downloaded_scene(tmp_path: Path) -> None:
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    store.update(
        state["id"],
        lambda data: data.__setitem__("scenes", [{"index": 1, "image_status": "pending"}]),
    )
    state = store.load(state["id"])
    output = store.paths(state["id"]).directory("gemini_raw")
    target = output / "TEST-001.png"
    pixels = np.random.default_rng(7).integers(0, 255, (576, 1024, 3), dtype=np.uint8)
    Image.fromarray(pixels, "RGB").save(target)
    chat_url = "https://gemini.google.com/app/test-chat"
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)

    generator._generate_scenes(
        SimpleNamespace(url=chat_url),
        state,
        state["scenes"],
        output,
        1,
        lambda: None,
    )

    restored = store.load(state["id"])
    assert restored["scenes"][0]["image_status"] == "completed"
    assert Path(restored["scenes"][0]["raw_image"]) == Path("gemini_raw/TEST-001.png")
    assert restored["artifacts"]["gemini_chat_url"] == chat_url
    assert restored["stages"]["images"]["status"] == "running"
    assert restored["stages"]["images"]["message"] == "Найдено готовых изображений: 1 из 1"
    assert restored["stages"]["images"]["completed"] == 1
    assert restored["stages"]["images"]["total"] == 1


def test_gemini_prompt_fingerprint_is_stable() -> None:
    assert _prompt_fingerprint("same prompt") == _prompt_fingerprint("same prompt")
    assert _prompt_fingerprint("same prompt") != _prompt_fingerprint("other prompt")


def test_gemini_region_block_is_detected_without_editor_timeout() -> None:
    body = SimpleNamespace(
        inner_text=lambda timeout: "Gemini пока не поддерживается в вашей стране"
    )
    page = SimpleNamespace(locator=lambda selector: body)
    generator = object.__new__(GeminiImageGenerator)

    with pytest.raises(GeminiRegionBlocked):
        generator._wait_for_editor(page, 30)


def test_gemini_wait_uses_first_ready_image_and_stops_response(tmp_path: Path) -> None:
    class FakeImage:
        def __init__(self, source: str) -> None:
            self.source = source

        def evaluate(self, script: str) -> dict[str, object]:
            return {"complete": True, "w": 1024, "h": 576, "src": self.source}

    class FakeGenerated:
        def __init__(self, source: str) -> None:
            self.image = FakeImage(source)

        def locator(self, selector: str) -> SimpleNamespace:
            assert selector == "img"
            return SimpleNamespace(last=self.image)

    class FakeCollection:
        def __init__(self, items: list[object]) -> None:
            self.items = items

        def count(self) -> int:
            return len(self.items)

        def nth(self, index: int) -> object:
            return self.items[index]

    first = FakeGenerated("https://example.test/first.png")
    second = FakeGenerated("https://example.test/second.png")
    generated = FakeCollection([first, second])
    empty = FakeCollection([])
    page = SimpleNamespace(
        locator=lambda selector: generated if selector == "generated-image" else empty
    )
    config = PipelineConfig(
        tmp_path,
        {"projects_dir": "projects", "gemini_image_stable_ms": 200},
    )
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)
    stopped: list[bool] = []
    generator._stop_generation = lambda current_page, quiet=False: stopped.append(quiet) or True

    selected = generator._wait_for_generated_image(page, 0, lambda: None, 2)

    assert selected is first
    assert stopped == [False]


def test_gemini_download_retries_same_ready_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = PipelineConfig(
        tmp_path,
        {"projects_dir": "projects", "gemini_download_attempts": 3},
    )
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)
    pixels = np.random.default_rng(17).integers(0, 255, (576, 1024, 3), dtype=np.uint8)
    payload = BytesIO()
    Image.fromarray(pixels, "RGB").save(payload, format="PNG")
    calls: list[object] = []

    def download(page: object, generated: object) -> bytes:
        calls.append(generated)
        if len(calls) == 1:
            raise RuntimeError("temporary download failure")
        return payload.getvalue()

    monkeypatch.setattr(generator, "_download_generated_image", download)
    monkeypatch.setattr(generator, "_interruptible_sleep", lambda seconds, stop: None)
    target = store.paths(state["id"]).directory("gemini_raw") / "TEST-001.png"
    ready_image = object()

    generator._download_and_validate(
        SimpleNamespace(),
        ready_image,
        target,
        "16:9",
        lambda: None,
    )

    assert calls == [ready_image, ready_image]
    assert validate_generated_image(target, "16:9")


def test_gemini_failed_recovery_download_resends_same_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    prompt_hash = _prompt_fingerprint("same prompt")
    chat_url = "https://gemini.google.com/app/same-chat"
    scene = {
        "index": 1,
        "gemini_status": "downloading",
        "gemini_prompt_hash": prompt_hash,
        "gemini_generated_count_before": 0,
        "gemini_chat_url": chat_url,
    }
    store.update(state["id"], lambda data: data.__setitem__("scenes", [scene.copy()]))
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)
    monkeypatch.setattr(generator, "_wait_for_generated_image", lambda *args: object())
    monkeypatch.setattr(
        generator,
        "_download_and_validate",
        lambda *args: (_ for _ in ()).throw(RuntimeError("download failed")),
    )
    target = store.paths(state["id"]).directory("gemini_raw") / "TEST-001.png"

    recovered = generator._recover_pending_image(
        SimpleNamespace(url=chat_url),
        scene,
        prompt_hash,
        target,
        "16:9",
        lambda: None,
    )

    assert not recovered
    assert scene["gemini_status"] == "download_failed"
    assert store.load(state["id"])["scenes"][0]["gemini_status"] == "download_failed"


def test_gemini_generation_error_refreshes_chat_before_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PipelineConfig(
        tmp_path,
        {"projects_dir": "projects", "gemini_attempts": 2},
    )
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    chat_url = "https://gemini.google.com/app/retry-chat"
    scene = {"index": 1, "image_status": "pending", "gemini_chat_url": chat_url}
    store.update(state["id"], lambda data: data.__setitem__("scenes", [scene.copy()]))
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)
    presses: list[str] = []
    page = SimpleNamespace(url=chat_url, keyboard=SimpleNamespace(press=presses.append))
    waits = 0
    refreshes: list[str] = []

    def wait_for_image(*args: object) -> object:
        nonlocal waits
        waits += 1
        if waits == 1:
            raise GeminiGenerationError("generation failed")
        return object()

    monkeypatch.setattr(generator, "_recover_pending_image", lambda *args: False)
    monkeypatch.setattr(generator, "_ensure_image_mode", lambda *args: None)
    monkeypatch.setattr(generator, "_response_counts", lambda *args: {})
    monkeypatch.setattr(generator, "_generated_image_count", lambda *args: 0)
    monkeypatch.setattr(generator, "_wait_for_editor", lambda *args: object())
    monkeypatch.setattr(generator, "_type_prompt", lambda *args: None)
    monkeypatch.setattr(generator, "_wait_for_generation_start", lambda *args: chat_url)
    monkeypatch.setattr(generator, "_wait_for_generated_image", wait_for_image)
    monkeypatch.setattr(generator, "_download_and_validate", lambda *args: None)
    monkeypatch.setattr(
        generator,
        "_reload_same_chat",
        lambda current_page, current_scene, stop: refreshes.append(current_page.url),
    )
    monkeypatch.setattr(generator, "_interruptible_sleep", lambda *args: None)

    generator._generate_one(
        page,
        state,
        scene,
        "same prompt",
        store.paths(state["id"]).directory("gemini_raw") / "TEST-001.png",
        lambda: None,
    )

    assert presses == ["Enter", "Enter"]
    assert refreshes == [chat_url]


def test_gemini_reload_keeps_the_saved_chat_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create("Test", "brief", "", audio)
    chat_url = "https://gemini.google.com/app/preserved-chat"
    scene = {"index": 1, "gemini_chat_url": chat_url, "gemini_status": "generation_error"}
    store.update(
        state["id"],
        lambda data: (
            data.__setitem__("scenes", [scene.copy()]),
            data.setdefault("artifacts", {}).__setitem__("gemini_chat_url", chat_url),
        ),
    )
    generator = GeminiImageGenerator(config, store, state["id"], lambda _: None)

    class FakePage:
        url = chat_url
        reloads = 0

        def reload(self, **kwargs: object) -> None:
            self.reloads += 1

    page = FakePage()
    monkeypatch.setattr(generator, "_wait_for_editor", lambda *args: object())
    monkeypatch.setattr(generator, "_ensure_model", lambda *args: None)

    generator._reload_same_chat(page, scene, lambda: None)

    assert page.reloads == 1
    assert page.url == chat_url
    assert scene["gemini_status"] == "retrying"
    restored = store.load(state["id"])
    assert restored["artifacts"]["gemini_chat_url"] == chat_url


def test_branding_timeline_places_intro_before_music_and_outro_last() -> None:
    timeline = [
        {
            "scene": 1,
            "file": "SHOT-001.mp4",
            "timeline_start": 0.0,
            "timeline_end": 8.0,
            "source_in": 0.0,
            "source_out": 8.0,
        }
    ]
    result = BrandingResult(
        intro_duration=7.06,
        outro_duration=5.0,
        intro_source="C:/assets/Начало.mp4",
        outro_source="C:/assets/QR.png",
    )

    branded = apply_branding_timeline(timeline, result)

    assert [item["kind"] for item in branded] == ["intro", "main", "outro"]
    assert branded[1]["timeline_start"] == 7.06
    assert branded[1]["timeline_end"] == 15.06
    assert branded[2]["timeline_start"] == 15.06
    assert branded[2]["timeline_end"] == 20.06


def test_branding_composer_builds_intro_main_and_fading_outro(tmp_path: Path) -> None:
    ffmpeg = ffmpeg_executable()
    if ffmpeg == "ffmpeg":
        pytest.skip("FFmpeg is not installed in this test interpreter")
    intro = tmp_path / "intro.mp4"
    main = tmp_path / "main.mp4"
    qr = tmp_path / "qr.png"
    final = tmp_path / "draft" / "TEST-DRAFT.mp4"
    final.parent.mkdir(parents=True)
    Image.new("RGB", (360, 480), "white").save(qr)

    def make_clip(path: Path, color: str, seconds: float, tone: int) -> None:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=320x180:r=12:d={seconds}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={tone}:sample_rate=48000:duration={seconds}",
                "-shortest",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(path),
            ],
            check=True,
            capture_output=True,
        )

    make_clip(intro, "blue", 0.5, 880)
    make_clip(main, "red", 1.0, 440)
    config = PipelineConfig(
        tmp_path,
        {
            "montage_intro_path": str(intro),
            "montage_outro_path": str(qr),
            "montage_outro_seconds": 0.6,
            "montage_outro_fade_seconds": 0.2,
            "montage_minimum_final_bytes": 1_000,
        },
    )
    composer = BrandingComposer(config, lambda _: None)

    result = composer.compose(
        main,
        final,
        final.parent,
        "TEST",
        320,
        180,
        12,
        lambda: None,
    )

    duration, has_audio = composer._probe(final)
    assert validate_video(final, 1_000)
    assert result.intro_duration == pytest.approx(0.5, abs=0.05)
    assert result.outro_duration == pytest.approx(1.0, abs=0.01)
    assert 2.3 <= duration <= 2.7
    assert has_audio


def test_cinematic_transition_plan_uses_motivated_effects_only() -> None:
    first = {"transition_in": "Fade up from clean solar white."}
    match = {"transition_in": "Circular match cut from the lens to the wheel."}
    impact = {"transition_in": "Hard impact cut on the musical accent."}
    white_bridge = {"transition_in": "The white bloom clears without a visible cut."}

    assert _transition_plan(first, 1) == ("fade_from_white", "fade_from_white", 0.4)
    assert _transition_plan(match, 2) == ("match_cut", "none", 0.0)
    assert _transition_plan(impact, 3) == ("impact_cut", "none", 0.0)
    assert _transition_plan(white_bridge, 4) == (
        "motivated_white_bridge",
        "fade_from_white",
        0.25,
    )
    previous = {"sequence_id": "SEQ-01", "action_state_out": "door begins opening"}
    continuing = {
        "sequence_id": "SEQ-01",
        "action_state_in": "door begins opening",
        "transition_in": "dissolve",
    }
    new_sequence = {"sequence_id": "SEQ-02", "transition_in": "white bloom"}
    assert _transition_plan(
        continuing,
        2,
        anti_slop=True,
        previous_scene=previous,
    ) == ("cut_on_action", "none", 0.0)
    assert _transition_plan(
        new_sequence,
        3,
        anti_slop=True,
        previous_scene=continuing,
    ) == ("sequence_cut", "none", 0.0)


def test_title_filter_renders_cyrillic_editable_title(tmp_path: Path) -> None:
    ffmpeg = ffmpeg_executable()
    if ffmpeg == "ffmpeg":
        pytest.skip("FFmpeg is not installed in this test interpreter")
    target = tmp_path / "title.mp4"
    overlay = _render_title_overlay(
        tmp_path / "title-overlay.png",
        "ARTIST - TEST",
        320,
        180,
    )
    pixels = np.asarray(Image.open(overlay).convert("RGBA"))
    white_text = (
        (pixels[:, :, 0] > 230)
        & (pixels[:, :, 1] > 230)
        & (pixels[:, :, 2] > 230)
        & (pixels[:, :, 3] > 0)
    )
    assert int(white_text.sum()) > 50
    filter_graph = _title_filter_complex(
        _clip_filter(320, 180, 12, "fade_from_white", 0.2),
        0.1,
        0.7,
    )

    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x180:r=12:d=1",
            "-loop",
            "1",
            "-framerate",
            "12",
            "-i",
            str(overlay),
            "-t",
            "1",
            "-filter_complex",
            filter_graph,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(target),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert validate_video(target, 1_000)


def test_davinci_fcpxml_contains_sources_audio_markers_and_editable_title(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project"
    videos = project_root / "videos"
    videos.mkdir(parents=True)
    intro = tmp_path / "Начало.mp4"
    outro = tmp_path / "QR.png"
    audio = project_root / "source" / "audio.wav"
    audio.parent.mkdir(parents=True)
    for path in (intro, outro, audio, videos / "TEST-001.mp4", videos / "TEST-002.mp4"):
        path.write_bytes(b"source")
    timeline = [
        {
            "kind": "intro",
            "file": intro.name,
            "source_path": str(intro),
            "timeline_start": 0.0,
            "timeline_end": 1.0,
            "source_in": 0.0,
            "source_out": 1.0,
            "transition_type": "fade_from_white",
        },
        {
            "kind": "main",
            "scene": 1,
            "file": "TEST-001.mp4",
            "timeline_start": 1.0,
            "timeline_end": 4.8,
            "source_in": 0.0,
            "source_out": 3.8,
            "transition_type": "match_cut",
            "editorial_intent": "Establish the location.",
        },
        {
            "kind": "main",
            "scene": 2,
            "file": "TEST-002.mp4",
            "timeline_start": 4.8,
            "timeline_end": 10.7,
            "source_in": 0.0,
            "source_out": 5.9,
            "transition_type": "cut_on_action",
            "title": {
                "text": "ARTIST - TEST",
                "timeline_start": 5.2,
                "duration": 3.0,
            },
        },
        {
            "kind": "outro",
            "file": outro.name,
            "source_path": str(outro),
            "timeline_start": 10.7,
            "timeline_end": 15.7,
            "source_in": 0.0,
            "source_out": 5.0,
            "transition_type": "outro",
        },
    ]
    target = tmp_path / "TEST.fcpxml"

    write_fcpxml(
        target,
        project_root,
        {"title": "Тест"},
        timeline,
        audio,
        1280,
        720,
        24,
        "ARTIST - TEST",
    )

    document = target.read_text(encoding="utf-8")
    root = ET.parse(target).getroot()
    assert "<!DOCTYPE fcpxml>" in document
    assert root.tag == "fcpxml"
    assert len(root.findall("./resources/asset")) == 5
    title = root.find(".//title")
    assert title.find("./text/text-style").text == "ARTIST - TEST"
    assert title.get("offset") == "10/24s"
    assert len(root.findall(".//marker")) == 4
    music = next(
        node for node in root.findall(".//asset-clip") if node.get("lane") == "-1"
    )
    assert music.get("offset") == "0s"
    assert music.get("audioRole") == "music"


def test_comfy_prompt_matches_working_inpaint_settings(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_url": "http://127.0.0.1:8188",
            "comfy_checkpoint": "test_inpainting.safetensors",
        },
    )
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)
    prompt = processor._workflow("pipeline/input.png", "TEST-001")
    assert prompt["14"]["inputs"]["ckpt_name"] == "test_inpainting.safetensors"
    assert prompt["15"]["inputs"]["grow_mask_by"] == 6
    assert prompt["16"]["inputs"]["steps"] == 20
    assert prompt["16"]["inputs"]["cfg"] == 8.0
    assert prompt["16"]["inputs"]["sampler_name"] == "euler"


def test_comfy_reads_settings_and_links_from_ui_workflow() -> None:
    payload = {
        "nodes": [
            {"id": 40, "type": "CheckpointLoaderSimple", "widgets_values": ["custom.safetensors"]},
            {"id": 41, "type": "CLIPTextEncode", "widgets_values": ["positive"]},
            {"id": 42, "type": "CLIPTextEncode", "widgets_values": ["negative"]},
            {"id": 43, "type": "LoadImage", "widgets_values": ["input.png", "image"]},
            {"id": 44, "type": "VAEEncodeForInpaint", "widgets_values": [9]},
            {
                "id": 45,
                "type": "KSampler",
                "widgets_values": [123, "fixed", 28, 6.5, "euler", "normal", 0.85],
                "inputs": [
                    {"name": "positive", "link": 101},
                    {"name": "negative", "link": 102},
                ],
            },
            {"id": 46, "type": "VAEDecode", "widgets_values": []},
            {"id": 47, "type": "SaveImage", "widgets_values": ["ComfyUI"]},
        ],
        "links": [
            [101, 41, 0, 45, 1, "CONDITIONING"],
            [102, 42, 0, 45, 2, "CONDITIONING"],
        ],
    }

    profile = ComfyWatermarkProcessor._profile_from_ui_workflow(payload)

    assert profile["ids"]["load"] == "43"
    assert profile["ids"]["save"] == "47"
    assert profile["checkpoint"] == "custom.safetensors"
    assert profile["positive"] == "positive"
    assert profile["negative"] == "negative"
    assert profile["grow_mask_by"] == 9
    assert profile["steps"] == 28
    assert profile["cfg"] == 6.5
    assert profile["denoise"] == 0.85


def test_comfy_reads_exact_folder_batch_shape_and_uses_processed_save() -> None:
    payload = {
        "nodes": [
            {"id": 6, "type": "CLIPTextEncode", "widgets_values": ["positive"]},
            {"id": 7, "type": "CLIPTextEncode", "widgets_values": ["negative"]},
            {
                "id": 14,
                "type": "CheckpointLoaderSimple",
                "widgets_values": ["inpaint.safetensors"],
            },
            {
                "id": 15,
                "type": "VAEEncodeForInpaint",
                "widgets_values": [6],
                "inputs": [{"name": "mask", "link": 30}],
            },
            {
                "id": 16,
                "type": "KSampler",
                "widgets_values": [123, "fixed", 20, 8, "euler", "normal", 1],
                "inputs": [
                    {"name": "positive", "link": 21},
                    {"name": "negative", "link": 25},
                ],
            },
            {
                "id": 17,
                "type": "VAEDecode",
                "widgets_values": [],
                "inputs": [{"name": "samples", "link": 26}],
            },
            {
                "id": 19,
                "type": "SaveImage",
                "widgets_values": ["ComfyUI"],
                "inputs": [{"name": "images", "link": 32}],
            },
            {"id": 34, "type": "MaskRectArea", "widgets_values": [85, 80, 100, 13, 4]},
            {
                "id": 37,
                "type": "ImageAddNoise",
                "widgets_values": [456, "randomize", 0.02],
                "inputs": [{"name": "image", "link": 31}],
            },
            {
                "id": 43,
                "type": "LoadImageDataSetFromFolder",
                "widgets_values": ["pasted"],
            },
            {
                "id": 44,
                "type": "SaveImage",
                "widgets_values": ["raw"],
                "inputs": [{"name": "images", "link": 36}],
            },
        ],
        "links": [
            [21, 6, 0, 16, 1, "CONDITIONING"],
            [25, 7, 0, 16, 2, "CONDITIONING"],
            [26, 16, 0, 17, 0, "LATENT"],
            [30, 34, 0, 15, 2, "MASK"],
            [31, 17, 0, 37, 0, "IMAGE"],
            [32, 37, 0, 19, 0, "IMAGE"],
            [36, 43, 0, 44, 0, "IMAGE"],
        ],
    }

    profile = ComfyWatermarkProcessor._profile_from_ui_workflow(payload)

    assert profile["mode"] == "folder_batch"
    assert profile["ids"]["load"] == "43"
    assert profile["ids"]["mask"] == "34"
    assert profile["ids"]["postprocess"] == "37"
    assert profile["ids"]["save"] == "19"
    assert profile["mask"] == {
        "x": 85,
        "y": 80,
        "width": 100,
        "height": 13,
        "blur_radius": 4,
    }
    assert profile["noise_strength"] == 0.02

    processor = object.__new__(ComfyWatermarkProcessor)
    processor._workflow_profile = profile
    processor._output_node_id = "19"
    processor.project_id = "batch-project"
    prompt = processor._batch_workflow(
        {
            "input_folder": "pasted/SYNTX_batch-project_abc",
            "signature": "abc123",
            "sampler_seed": 777,
            "noise_seed": 888,
        }
    )
    assert "44" not in prompt
    assert prompt["43"]["inputs"]["folder"] == "pasted/SYNTX_batch-project_abc"
    assert prompt["34"]["inputs"] == profile["mask"]
    assert prompt["16"]["inputs"]["seed"] == 777
    assert prompt["37"]["inputs"]["seed"] == 888
    assert prompt["19"]["inputs"]["images"] == ["37", 0]


def test_comfy_staging_uses_pasted_and_preserves_unrelated_files(tmp_path: Path) -> None:
    comfy_root = tmp_path / "comfy"
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": str(comfy_root),
            "comfy_input_subdir": "pasted",
        },
    )
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)
    source = tmp_path / "masked.png"
    pixels = np.random.default_rng(10).integers(0, 255, (576, 1024, 4), dtype=np.uint8)
    Image.fromarray(pixels, "RGBA").save(source)

    staged = processor._stage_input(source, "TEST-001", "a" * 64)
    unrelated = staged.parent / "user-file.png"
    unrelated.write_bytes(b"keep me")

    assert staged.parent == comfy_root / "ComfyUI" / "input" / "pasted"
    assert staged.name.startswith("SYNTX_")
    assert processor._comfy_image_name(staged).startswith("pasted/SYNTX_")
    processor._cleanup_staged_input(staged)
    assert not staged.exists()
    assert unrelated.read_bytes() == b"keep me"

    processor._install_ui_extension()
    extension = comfy_root / "ComfyUI" / "custom_nodes" / "syntx_pipeline_ui"
    assert (extension / "__init__.py").is_file()
    assert (extension / "prestartup_script.py").is_file()
    loader = extension / "web" / "syntx_workflow_loader.js"
    assert loader.is_file()
    assert "fitViewToSelectionAnimated" in loader.read_text(encoding="utf-8")


def test_comfy_ui_opens_requested_workflow_and_staged_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comfy_root = tmp_path / "comfy"
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": str(comfy_root),
            "comfy_open_ui_on_start": True,
        },
    )
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)
    opened: list[str] = []
    monkeypatch.setattr("pipeline.comfy.os.startfile", opened.append)

    processor._open_workflow_ui(
        "pasted/SYNTX_TEST.png",
        "pasted/SYNTX_batch-project_abc",
    )

    assert len(opened) == 1
    assert "syntx_workflow=workflows%2F" in opened[0]
    assert "syntx_image=pasted%2FSYNTX_TEST.png" in opened[0]
    assert "syntx_folder=pasted%2FSYNTX_batch-project_abc" in opened[0]


def test_comfy_requires_the_configured_cuda_gpu(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_expected_gpu": "5090",
            "comfy_require_cuda": True,
        },
    )
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)

    processor._verify_gpu(
        {"devices": [{"type": "cuda", "name": "cuda:0 NVIDIA GeForce RTX 5090"}]}
    )
    with pytest.raises(RuntimeError, match="not using CUDA"):
        processor._verify_gpu({"devices": [{"type": "cpu", "name": "CPU"}]})


def test_comfy_resume_consumes_history_without_resubmitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    source_hash = "b" * 64
    store.update(
        state["id"],
        lambda data: data.__setitem__(
            "scenes",
            [
                {
                    "index": 1,
                    "comfy_prompt_id": "prompt-123",
                    "comfy_source_hash": source_hash,
                }
            ],
        ),
    )
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)
    consumed: list[str] = []
    monkeypatch.setattr(
        processor,
        "_history",
        lambda prompt_id: {"status": {"status_str": "success"}},
    )
    monkeypatch.setattr(
        processor,
        "_consume_history",
        lambda _index, prompt_id, _history, _target, _stem: consumed.append(prompt_id),
    )
    monkeypatch.setattr(
        "pipeline.comfy.httpx.post",
        lambda *args, **kwargs: pytest.fail("resume must not submit a duplicate prompt"),
    )

    processor._run_or_resume(
        1,
        "pasted/SYNTX_TEST.png",
        tmp_path / "output.png",
        "TEST-001",
        source_hash,
        0,
        1,
        lambda: None,
    )

    assert consumed == ["prompt-123"]


def test_comfy_batch_resume_consumes_history_without_resubmitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    state = store.create("Test", "brief", "", audio)
    processor = ComfyWatermarkProcessor(config, store, state["id"], lambda _: None)
    batch = {"prompt_id": "batch-123", "entries": [{"scene_index": 1}]}
    consumed: list[str] = []
    monkeypatch.setattr(
        processor,
        "_history",
        lambda prompt_id: {"status": {"status_str": "success"}},
    )
    monkeypatch.setattr(
        processor,
        "_consume_batch_history",
        lambda _batch, prompt_id, _history, _ratio, _total: consumed.append(prompt_id),
    )
    monkeypatch.setattr(
        "pipeline.comfy.httpx.post",
        lambda *args, **kwargs: pytest.fail("resume must not submit a duplicate batch"),
    )

    processor._run_or_resume_batch(batch, "16:9", 0, 1, lambda: None)

    assert consumed == ["batch-123"]


def test_syntx_config_can_be_overridden_by_environment(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "syntx.json"
    config_path.write_text(json.dumps({"output_dir": "custom"}), encoding="utf-8")
    monkeypatch.setenv("SYNTX_CONFIG_PATH", str(config_path))
    assert syntx_main.load_config()["output_dir"] == "custom"


def test_dashboard_health_endpoint(tmp_path: Path) -> None:
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )
    with TestClient(create_app(config)) as client:
        assert client.get("/api/health").json() == {"status": "ok"}


def test_minimal_project_upload_waits_for_confirmed_launch_and_allows_review(
    tmp_path: Path,
    monkeypatch,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    started: list[tuple[str, str | None, bool]] = []

    def fake_start(
        _runner: PipelineRunner,
        project_id: str,
        stage: str | None = None,
        only_stage: bool = False,
    ) -> dict[str, str]:
        started.append((project_id, stage, only_stage))
        return {"status": "started", "project_id": project_id}

    monkeypatch.setattr(PipelineRunner, "start", fake_start)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )
    with TestClient(create_app(config)) as client:
        response = client.post(
            "/api/projects",
            data={
                "title": "Automatic clip",
                "vibe": "Солнечный дневной клип с живыми цветами",
            },
            files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
        )
        assert response.status_code == 200
        project_id = response.json()["id"]
        assert started == []
        assert response.json()["status"] == "ready"
        assert response.json()["queue"] is None
        project = client.get(f"/api/projects/{project_id}").json()
        assert project["content"] == {"brief": "", "lyrics": ""}
        assert project["settings"]["style"] == "auto"
        assert project["settings"]["story_mode"] == "auto"
        assert project["settings"]["vibe"] == "Солнечный дневной клип с живыми цветами"
        assert project["settings"]["vibe_source"] == "user"
        assert project["settings"]["variation"] == 55
        assert project["settings"]["edit_dynamics"] == 55
        assert project["settings"]["anti_slop"] is True
        assert (
            tmp_path / "projects" / project_id / "source/vibe.txt"
        ).read_text(encoding="utf-8") == "Солнечный дневной клип с живыми цветами"
        assert (tmp_path / "projects" / project_id / "output/07_AUDIO").is_dir()

        updated = client.put(
            f"/api/projects/{project_id}/development",
            json={"brief": "Detailed treatment", "lyrics": "[00:00.00] line"},
        )
        assert updated.status_code == 200
        assert updated.json()["content"]["brief"].strip() == "Detailed treatment"

        experimental = client.post(
            "/api/projects",
            data={
                "title": "Experimental clip",
                "anti_slop": "false",
                "story_mode": "visual",
            },
            files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
        )
        assert experimental.status_code == 200
        assert experimental.json()["settings"]["anti_slop"] is False
        assert experimental.json()["settings"]["story_mode"] == "visual"


def test_pipeline_queue_runs_fifo_and_continues_after_failure(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    first = store.create("First", "", "", audio)
    second = store.create("Second", "", "", audio)

    class FakeRunner:
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.running: set[str] = set()

        def is_running(self, project_id: str) -> bool:
            return project_id in self.running

        def start(self, project_id: str, stage=None, only_stage=False) -> dict:
            self.calls.append(project_id)
            self.running.add(project_id)
            store.update(project_id, lambda state: state.update({"status": "running"}))
            return {"status": "started", "project_id": project_id}

        def wait(self, project_id: str, timeout=None) -> bool:
            self.running.discard(project_id)
            if project_id == first["id"]:
                store.update(project_id, lambda state: state.update({"status": "failed"}))
            else:
                def complete(state: dict) -> None:
                    state["status"] = "completed"
                    for item in state["stages"].values():
                        item["status"] = "completed"

                store.update(project_id, complete)
            return True

        def stop(self, project_id: str) -> dict:
            self.running.discard(project_id)
            return {"status": "stopping", "project_id": project_id}

    runner = FakeRunner()
    queue = PipelineQueue(store, runner)  # type: ignore[arg-type]
    try:
        queue.enqueue(first["id"], "full")
        queue.enqueue(second["id"], "full")
        assert queue.wait_idle(3)
        assert runner.calls == [first["id"], second["id"]]
        assert [item["outcome"] for item in queue.snapshot()["history"][-2:]] == [
            "failed",
            "completed",
        ]
    finally:
        queue.shutdown()


def test_completed_projects_are_normalized_and_sorted_after_active_work(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    waiting = store.create("Waiting", "", "", audio)
    finished = store.create("Finished", "", "", audio)

    def leave_stale_running_status(state: dict) -> None:
        state["status"] = "running"
        state["current_stage"] = "montage"
        for item in state["stages"].values():
            item["status"] = "completed"

    store.update(finished["id"], leave_stale_running_status)

    class PassiveRunner:
        @staticmethod
        def is_running(_project_id: str) -> bool:
            return False

    queue = PipelineQueue(store, PassiveRunner())  # type: ignore[arg-type]
    try:
        projects = queue.decorate_projects(store.list())
        assert [item["id"] for item in projects] == [waiting["id"], finished["id"]]
        assert projects[-1]["status"] == "completed"
        assert projects[-1]["current_stage"] is None
        assert projects[-1]["completed"] is True
        assert projects[-1]["running"] is False
    finally:
        queue.shutdown()


def test_branding_watcher_restores_completed_project_status() -> None:
    state = {
        "status": "running",
        "current_stage": "montage",
        "stop_requested": True,
        "stages": {stage: {"status": "completed"} for stage in STAGES},
    }

    _settle_after_branding(state)

    assert state["status"] == "completed"
    assert state["current_stage"] is None
    assert state["stop_requested"] is False


def test_project_store_retries_atomic_replace_and_serializes_store_instances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    first_store = ProjectStore(config)
    state = first_store.create("Locked state", "", "", audio)
    project_id = state["id"]
    original_replace = __import__("pipeline.state", fromlist=["os"]).os.replace
    attempts = 0

    def flaky_replace(source: Path, target: Path) -> None:
        nonlocal attempts
        if target.name == "project.json" and attempts < 2:
            attempts += 1
            raise PermissionError(13, "temporarily locked", str(target))
        original_replace(source, target)

    monkeypatch.setattr("pipeline.state.os.replace", flaky_replace)
    first_store.update(project_id, lambda data: data.update({"counter": 0}))
    assert attempts == 2

    second_store = ProjectStore(config)

    def increment(store: ProjectStore) -> None:
        for _ in range(20):
            def mutate(data: dict) -> None:
                value = int(data.get("counter", 0))
                time.sleep(0.001)
                data["counter"] = value + 1

            store.update(project_id, mutate)

    left = threading.Thread(target=increment, args=(first_store,))
    right = threading.Thread(target=increment, args=(second_store,))
    left.start()
    right.start()
    left.join(5)
    right.join(5)

    assert not left.is_alive() and not right.is_alive()
    assert first_store.load(project_id)["counter"] == 40


def test_pipeline_queue_retries_transient_failure_then_resumes(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "queue_transient_retries": 2,
            "queue_retry_base_seconds": 0.01,
            "queue_retry_max_seconds": 0.02,
        },
    )
    store = ProjectStore(config)
    state = store.create("Retry me", "", "", audio)

    class RetryRunner:
        def __init__(self) -> None:
            self.calls = 0

        def is_running(self, _project_id: str) -> bool:
            return False

        def start(self, project_id: str, stage=None, only_stage=False) -> dict:
            self.calls += 1
            store.update(project_id, lambda data: data.update({"status": "running"}))
            return {"status": "started", "project_id": project_id}

        def wait(self, project_id: str, timeout=None) -> bool:
            if self.calls == 1:
                def fail(data: dict) -> None:
                    data["status"] = "failed"
                    data["errors"].append(
                        {"at": utc_now(), "message": "PermissionError: [WinError 5] locked"}
                    )

                store.update(project_id, fail)
            else:
                def complete(data: dict) -> None:
                    data["status"] = "completed"
                    for item in data["stages"].values():
                        item["status"] = "completed"

                store.update(project_id, complete)
            return True

        def stop(self, project_id: str) -> dict:
            return {"status": "stopping", "project_id": project_id}

    runner = RetryRunner()
    queue = PipelineQueue(store, runner)  # type: ignore[arg-type]
    try:
        queue.enqueue(state["id"], "full")
        assert queue.wait_idle(3)
        history = queue.snapshot()["history"][-1]
        assert runner.calls == 2
        assert history["outcome"] == "completed"
        assert history["retry_count"] == 1
    finally:
        queue.shutdown()


def test_pipeline_queue_defers_transient_project_then_pauses_if_it_repeats(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "queue_transient_retries": 0,
            "queue_transient_deferrals": 1,
        },
    )
    store = ProjectStore(config)
    first = store.create("Blocked", "", "", audio)
    second = store.create("Healthy", "", "", audio)

    class DeferringRunner:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_running(self, _project_id: str) -> bool:
            return False

        def start(self, project_id: str, stage=None, only_stage=False) -> dict:
            self.calls.append(project_id)
            store.update(project_id, lambda data: data.update({"status": "running"}))
            return {"status": "started", "project_id": project_id}

        def wait(self, project_id: str, timeout=None) -> bool:
            if project_id == first["id"]:
                def fail(data: dict) -> None:
                    data["status"] = "failed"
                    data["errors"].append(
                        {"at": utc_now(), "message": "PermissionError: [WinError 5] locked"}
                    )

                store.update(project_id, fail)
            else:
                def complete(data: dict) -> None:
                    data["status"] = "completed"
                    for item in data["stages"].values():
                        item["status"] = "completed"

                store.update(project_id, complete)
            return True

        def stop(self, project_id: str) -> dict:
            return {"status": "stopping", "project_id": project_id}

    runner = DeferringRunner()
    queue = PipelineQueue(store, runner)  # type: ignore[arg-type]
    try:
        queue.enqueue(first["id"], "full")
        queue.enqueue(second["id"], "full")
        deadline = time.monotonic() + 3
        snapshot = queue.snapshot()
        while not snapshot["paused"] and time.monotonic() < deadline:
            time.sleep(0.02)
            snapshot = queue.snapshot()
        assert snapshot["paused"] is True
        assert runner.calls == [first["id"], second["id"], first["id"]]
        assert [item["outcome"] for item in snapshot["history"][-3:]] == [
            "deferred",
            "completed",
            "waiting",
        ]
        assert snapshot["pending"][0]["project_id"] == first["id"]
        assert snapshot["pause_reason"]
        queue.clear()
    finally:
        queue.shutdown()


def test_pipeline_queue_moves_waiting_projects_atomically(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    first = store.create("First", "", "", audio)
    second = store.create("Second", "", "", audio)

    class PassiveRunner:
        def is_running(self, _project_id: str) -> bool:
            return False

    queue = PipelineQueue(store, PassiveRunner())  # type: ignore[arg-type]
    try:
        queue.pause()
        queue.enqueue(first["id"], "full")
        queue.enqueue(second["id"], "full")
        moved = queue.move(second["id"], "up")
        assert moved["position"] == 1
        assert [item["project_id"] for item in queue.snapshot()["pending"]] == [
            second["id"],
            first["id"],
        ]
    finally:
        queue.clear()
        queue.shutdown()


def test_pipeline_queue_persists_paused_order_across_restart(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    first = store.create("First", "", "", audio)
    second = store.create("Second", "", "", audio)

    class PassiveRunner:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_running(self, _project_id: str) -> bool:
            return False

        def start(self, project_id: str, stage=None, only_stage=False) -> dict:
            self.calls.append(project_id)
            store.update(project_id, lambda state: state.update({"status": "completed"}))
            return {"status": "started", "project_id": project_id}

        def wait(self, _project_id: str, timeout=None) -> bool:
            return True

        def stop(self, project_id: str) -> dict:
            return {"status": "stopping", "project_id": project_id}

    first_runner = PassiveRunner()
    first_queue = PipelineQueue(store, first_runner)  # type: ignore[arg-type]
    first_queue.pause()
    first_queue.enqueue(first["id"], "full")
    first_queue.enqueue(second["id"], "full")
    first_queue.shutdown()

    second_runner = PassiveRunner()
    restored = PipelineQueue(store, second_runner)  # type: ignore[arg-type]
    try:
        snapshot = restored.snapshot()
        assert snapshot["paused"] is True
        assert [item["project_id"] for item in snapshot["pending"]] == [
            first["id"],
            second["id"],
        ]
        restored.resume()
        assert restored.wait_idle(3)
        assert second_runner.calls == [first["id"], second["id"]]
    finally:
        restored.shutdown()


def test_pipeline_queue_stop_cancels_active_job_before_runner_start(
    tmp_path: Path,
    monkeypatch,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    state = store.create("Stop early", "", "", audio)
    reset_started = threading.Event()
    continue_reset = threading.Event()
    original_reset = store.reset_pipeline

    def delayed_reset(project_id: str) -> dict:
        reset_started.set()
        assert continue_reset.wait(2)
        return original_reset(project_id)

    monkeypatch.setattr(store, "reset_pipeline", delayed_reset)

    class RunnerThatMustNotStart:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def is_running(self, _project_id: str) -> bool:
            return False

        def start(self, project_id: str, stage=None, only_stage=False) -> dict:
            self.calls.append(project_id)
            return {"status": "started", "project_id": project_id}

        def wait(self, _project_id: str, timeout=None) -> bool:
            return True

        def stop(self, project_id: str) -> dict:
            return {"status": "stopping", "project_id": project_id}

    runner = RunnerThatMustNotStart()
    queue = PipelineQueue(store, runner)  # type: ignore[arg-type]
    try:
        queue.enqueue(state["id"], "full")
        assert reset_started.wait(2)
        assert queue.stop_project(state["id"])["status"] == "stopping"
        continue_reset.set()
        assert queue.wait_idle(3)
        assert runner.calls == []
        assert store.load(state["id"])["status"] == "stopped"
        assert queue.snapshot()["history"][-1]["outcome"] == "stopped"
    finally:
        continue_reset.set()
        queue.shutdown()


def test_full_pipeline_reset_preserves_sources_and_removes_results(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    state = store.create(
        "Reset me",
        "Keep this brief",
        "[00:00.00] keep lyrics",
        audio,
        {"vibe": "Keep this vibe"},
    )
    paths = store.paths(state["id"])
    for folder in ("gemini_raw", "images", "videos", "draft", "output", "prompts"):
        (paths.root / folder).mkdir(parents=True, exist_ok=True)
        (paths.root / folder / "result.bin").write_bytes(b"generated")
    paths.directory("logs").joinpath("pipeline.log").write_text("keep log", encoding="utf-8")
    store.set_stage(state["id"], "analysis", "completed", "Completed")

    reset = store.reset_pipeline(state["id"])

    assert (paths.source / "audio.wav").is_file()
    assert (paths.source / "brief.txt").read_text(encoding="utf-8") == "Keep this brief"
    assert (paths.source / "vibe.txt").read_text(encoding="utf-8") == "Keep this vibe"
    assert (paths.root / "logs/pipeline.log").read_text(encoding="utf-8") == "keep log"
    assert all(not (paths.root / folder).exists() for folder in ("gemini_raw", "images", "videos", "draft", "output", "prompts"))
    assert reset["status"] == "ready"
    assert all(item["status"] == "pending" for item in reset["stages"].values())


def test_full_pipeline_reset_archives_old_generated_treatment(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    state = store.create("Generated concept", "old generated treatment", "", audio)
    paths = store.paths(state["id"])
    store.update(
        state["id"],
        lambda data: data.__setitem__(
            "development",
            {
                "status": "ready",
                "treatment_text": "old generated treatment",
                "generated": True,
                "reviewed": False,
                "transcription": {},
            },
        ),
    )

    reset = store.reset_pipeline(state["id"])

    assert (paths.source / "brief.txt").read_text(encoding="utf-8") == ""
    assert (paths.source / "director-treatment.previous.md").read_text(
        encoding="utf-8"
    ).strip() == "old generated treatment"
    assert reset["development"]["generated"] is False


def test_director_intent_treats_moscow_as_binding_primary_subject() -> None:
    intent = infer_director_intent(
        {
            "vibe": (
                "Надо показать саму Москву: красивую, солнечную и радостную; "
                "это главный сюжет клипа."
            )
        },
        "Сердце страны моей",
        "",
        "Москва моя, любовь моя. Я иду, наслаждаясь Москвой.",
    )

    assert intent["mode_hint"] == "subject_portrait"
    assert intent["primary_subject_hint"] == "Москва"
    assert intent["minimum_recognizable_subject_percent"] == 70
    assert intent["story_scope_hint"] == "visual_progression"
    assert intent["maximum_story_scope"] == "simple_arc"
    assert intent["minimum_user_idea_coverage_percent"] == 80
    assert "главный сюжет" in intent["binding_user_direction"]


def test_director_intent_uses_user_selected_story_scope() -> None:
    visual = infer_director_intent(
        {"story_mode": "visual", "vibe": "Хочу увидеть красивую солнечную Москву"},
        "Москва",
        "",
        "Москва моя",
    )
    assert visual["primary_subject_hint"] == "Москва"
    assert visual["story_scope_hint"] == "visual_progression"
    assert visual["maximum_story_scope"] == "visual_progression"
    assert visual["minimum_user_idea_coverage_percent"] == 80

    full = infer_director_intent(
        {"story_mode": "full", "vibe": "Показать Москву через историю героя"},
        "Москва",
        "",
        "Москва моя",
    )
    assert full["story_scope_hint"] == "full_narrative"
    assert full["maximum_story_scope"] == "full_narrative"
    assert full["minimum_user_idea_coverage_percent"] == 65


def test_subject_portrait_contract_rejects_unanchored_storyboard() -> None:
    intent = {
        "mode_hint": "subject_portrait",
        "story_scope_hint": "visual_progression",
        "maximum_story_scope": "simple_arc",
        "minimum_user_idea_coverage_percent": 80,
        "primary_subject_hint": "Москва",
        "minimum_recognizable_subject_percent": 70,
        "mandatory_visual_anchors": [
            "Кремлёвская набережная",
            "Тверская улица",
            "Москва-река",
            "сталинская высотка",
            "узнаваемое московское метро",
        ],
    }
    slots = [
        {"source_index": 1, "lyric": "Москва моя"},
        {"source_index": 2, "lyric": "сердце страны моей"},
    ]
    bible = {
        "concept_mode": "subject_portrait",
        "primary_subject": "Москва",
        "user_intent_summary": "Солнечный портрет Москвы без постороннего сюжета",
        "story_scope": "visual_progression",
        "user_must_haves": ["Показать солнечную Москву и обычную жизнь города"],
        "user_optional_examples": ["Котята во дворе"],
        "invented_elements": [],
        "user_idea_coverage_percent": 85,
        "recognizable_subject_percent": 80,
        "mandatory_visual_anchors": intent["mandatory_visual_anchors"],
        "forbidden_detours": ["велосипед", "ремонт", "диджей"],
        "lyric_coverage": [
            {
                "lyric": "Москва моя",
                "meaning": "любовь к городу",
                "visual_evidence": "Кремлёвская набережная",
                "source_indices": [1],
            },
            {
                "lyric": "сердце страны моей",
                "meaning": "масштаб столицы",
                "visual_evidence": "Москва-река и панорама",
                "source_indices": [2],
            },
        ],
        "characters": [
            {
                "name": "Москва",
                "role": "Единственный главный герой и предмет портрета",
            }
        ],
    }
    assert _visual_bible_honors_intent(bible, slots, intent)
    bible["characters"].append({"name": "Анна", "role": "главная героиня"})
    assert not _visual_bible_honors_intent(bible, slots, intent)
    bible["characters"].pop()

    scenes = [
        {
            "index": 1,
            "intent_source": "explicit_user",
            "user_source_reference": "показать солнечную Москву",
            "lyric_connection": "Буквально показывает строку о Москве",
            "user_intent_connection": "Показывает солнечную узнаваемую Москву",
            "subject_evidence": "Кремлёвская стена и изгиб набережной",
            "visual_anchor": "Кремлёвская набережная",
            "recognizable_subject": True,
            "image_prompt": "A sunny city panorama.",
        },
        {
            "index": 2,
            "intent_source": "lyrics",
            "user_source_reference": "сердце страны моей",
            "lyric_connection": "Раскрывает столицу как сердце страны",
            "user_intent_connection": "Продолжает прямой портрет Москвы",
            "subject_evidence": "Москва-река и узнаваемая городская панорама",
            "visual_anchor": "Москва-река",
            "recognizable_subject": True,
            "image_prompt": "A broad river view at golden hour.",
        },
    ]
    scene_slots = [
        {"index": 1, "lyric": "Москва моя"},
        {"index": 2, "lyric": "сердце страны моей"},
    ]
    assert _scene_batch_honors_intent(scenes, scene_slots, intent)
    locked = _apply_subject_locks(scenes, intent)
    assert all("Primary subject lock" in scene["image_prompt"] for scene in locked)

    scenes[1]["intent_source"] = "connective"
    assert not _scene_batch_honors_intent(scenes, scene_slots, intent)
    scenes[1]["intent_source"] = "lyrics"

    scenes[1]["visual_anchor"] = "случайный проигрыватель"
    assert not _scene_batch_honors_intent(scenes, scene_slots, intent)


def test_visual_bible_normalization_repairs_duplicate_edits_and_sequences() -> None:
    anchors = [
        "Кремлёвская набережная",
        "Тверская улица",
        "Москва-река",
        "сталинская высотка",
        "узнаваемое московское метро",
    ]
    intent = {
        "mode_hint": "subject_portrait",
        "story_scope_hint": "visual_progression",
        "maximum_story_scope": "simple_arc",
        "minimum_user_idea_coverage_percent": 80,
        "minimum_recognizable_subject_percent": 70,
        "primary_subject_hint": "Москва",
        "project_title": "Сердце страны моей",
        "user_intent_summary": "Показать красочную Москву в течение одного дня",
        "binding_user_direction": "Показать красочную Москву",
        "user_must_haves": ["Показать Москву в течение одного дня"],
        "user_optional_examples": ["Котята во дворе"],
        "invented_elements": [],
        "mandatory_visual_anchors": anchors,
        "forbidden_detours": ["велосипед", "ремонт", "диджей"],
    }
    slots = [
        {
            "source_index": index,
            "start": float(index - 1),
            "end": float(index),
            "duration": 1.0,
            "lyric": f"Москва моя {index}",
        }
        for index in range(1, 9)
    ]
    decisions = [
        {
            "source_index": index,
            "split": False,
            "split_confidence": 0.2,
            "first_beat": f"beat {index}",
            "second_beat": "",
            "cut_motivation": "hold",
        }
        for index in range(1, 9)
    ]
    decisions.append(dict(decisions[-1]))
    candidate = {
        "concept_mode": "narrative_story",
        "primary_subject": "случайный герой",
        "user_intent_summary": "",
        "story_scope": "full_narrative",
        "user_must_haves": [],
        "user_optional_examples": [],
        "invented_elements": [],
        "user_idea_coverage_percent": 10,
        "recognizable_subject_percent": 10,
        "mandatory_visual_anchors": [],
        "forbidden_detours": [],
        "lyric_coverage": [],
        "edit_decisions": decisions,
        "sequences": [
            {
                "sequence_id": "SEQ-A",
                "purpose": "show Moscow",
                "location": "Moscow",
                "start_source_index": 1,
                "end_source_index": 1,
                "screen_direction": "left-to-right",
                "camera_axis": "river axis",
                "continuity_anchor": "daylight",
                "prop_progression": "none",
            },
            {
                "sequence_id": "SEQ-B",
                "purpose": "continue Moscow",
                "location": "Moscow",
                "start_source_index": 2,
                "end_source_index": 8,
                "screen_direction": "left-to-right",
                "camera_axis": "river axis",
                "continuity_anchor": "daylight",
                "prop_progression": "none",
            },
        ],
        "characters": [
            {
                "name": "Анна",
                "role": "lead hero",
                "appearance": "adult woman",
                "wardrobe": "blue coat",
                "invariants": [],
            }
        ],
    }

    normalized = _normalize_visual_bible(candidate, slots, intent, anti_slop=True)

    assert [item["source_index"] for item in normalized["edit_decisions"]] == list(
        range(1, 9)
    )
    assert _sequence_plan_covers(normalized["sequences"], set(range(1, 9)))
    assert normalized["story_scope"] == "visual_progression"
    assert normalized["primary_subject"] == "Москва"
    assert normalized["characters"][0]["role"] != "lead hero"
    assert _visual_bible_honors_intent(normalized, slots, intent)


def test_queue_api_requires_explicit_launch_and_exposes_position(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )
    with TestClient(create_app(config)) as client:
        client.post("/api/queue/pause")
        created = client.post(
            "/api/projects",
            data={"title": "Queued project", "vibe": "Bright"},
            files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
        ).json()
        assert created["queue"] is None

        queued = client.post(
            f"/api/queue/projects/{created['id']}",
            json={"mode": "full", "stage": None},
        )
        assert queued.status_code == 200
        snapshot = client.get("/api/queue").json()
        assert snapshot["paused"] is True
        assert snapshot["pending"][0]["project_id"] == created["id"]
        assert snapshot["pending"][0]["position"] == 1
        listed = client.get("/api/projects").json()[0]
        assert listed["queue"]["position"] == 1
        removed = client.delete(f"/api/queue/projects/{created['id']}")
        assert removed.status_code == 200
        assert client.get(f"/api/projects/{created['id']}").json()["status"] == "ready"
        page = client.get("/").text
        assert 'id="queue-run-all"' in page
        assert 'id="run-dialog"' in page


def test_old_intent_contract_requires_clean_full_run() -> None:
    state = {
        "settings": {"anti_slop": True},
        "visual_bible": {"concept": "legacy bicycle story"},
        "stages": {
            stage: {"status": "completed" if stage != "video" else "stopped"}
            for stage in STAGES
        },
    }
    queue = object.__new__(PipelineQueue)

    with pytest.raises(RuntimeError, match="старой режиссёрской логике"):
        queue._validate_job(state, "resume", None)
    with pytest.raises(RuntimeError, match="старой режиссёрской логике"):
        queue._validate_job(state, "stage", "storyboard")
    assert queue._validate_job(state, "full", None) == ("full", None)


def test_queue_api_reorders_waiting_projects(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.0)
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )
    with TestClient(create_app(config)) as client:
        client.post("/api/queue/pause")
        project_ids = []
        for title in ("First queued", "Second queued"):
            created = client.post(
                "/api/projects",
                data={"title": title},
                files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
            ).json()
            project_ids.append(created["id"])
            if created.get("queue") is None:
                response = client.post(
                    f"/api/queue/projects/{created['id']}",
                    json={"mode": "full", "stage": None},
                )
                assert response.status_code == 200

        moved = client.post(
            f"/api/queue/projects/{project_ids[1]}/move",
            json={"direction": "up"},
        )
        assert moved.status_code == 200
        assert moved.json()["position"] == 1
        assert [
            item["project_id"] for item in client.get("/api/queue").json()["pending"]
        ] == [project_ids[1], project_ids[0]]


def test_vibe_suggestion_and_voice_endpoints(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    monkeypatch.setattr(
        "pipeline.web.suggest_song_vibes",
        lambda _path: {
            "summary": "светлое звучание",
            "analysis": {"bpm": 120},
            "suggestions": [
                {
                    "key": "sunny",
                    "label": "Солнечный",
                    "icon": "sun",
                    "text": "Солнечный и свободный клип",
                }
            ],
        },
    )
    monkeypatch.setattr(
        "pipeline.web.transcribe_vibe_note",
        lambda _path, _config: {"status": "completed", "text": "Лёгкий летний вайб"},
    )
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )

    with TestClient(create_app(config)) as client:
        suggested = client.post(
            "/api/vibe/suggest",
            files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
        )
        transcribed = client.post(
            "/api/vibe/transcribe",
            files={"audio": ("note.webm", audio.read_bytes(), "audio/webm")},
        )
        page = client.get("/").text

    assert suggested.status_code == 200
    assert suggested.json()["suggestions"][0]["text"] == "Солнечный и свободный клип"
    assert transcribed.status_code == 200
    assert transcribed.json()["text"] == "Лёгкий летний вайб"
    assert 'id="vibe-record"' in page
    assert "как часто меняются кадры" in page


def test_project_deletion_requires_exact_confirmation_and_stopped_runner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    audio = tmp_path / "song.wav"
    make_wave(audio, duration=1.5)
    running = {"value": False}

    monkeypatch.setattr(
        PipelineRunner,
        "start",
        lambda _runner, project_id, stage=None, only_stage=False: {
            "status": "started",
            "project_id": project_id,
        },
    )
    monkeypatch.setattr(
        PipelineRunner,
        "is_running",
        lambda _runner, _project_id: running["value"],
    )
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "comfy_root": "missing-comfy",
            "gemini_profile_dir": "gemini",
            "syntx_profile_dir": "syntx",
        },
    )
    with TestClient(create_app(config)) as client:
        created = client.post(
            "/api/projects",
            data={"title": "Delete me"},
            files={"audio": ("song.wav", audio.read_bytes(), "audio/wav")},
        ).json()
        project_id = created["id"]
        project_root = tmp_path / "projects" / project_id

        rejected = client.delete(f"/api/projects/{project_id}?confirm=wrong")
        assert rejected.status_code == 400
        assert project_root.is_dir()

        running["value"] = True
        active = client.delete(f"/api/projects/{project_id}?confirm={project_id}")
        assert active.status_code == 409
        assert project_root.is_dir()

        running["value"] = False
        deleted = client.delete(f"/api/projects/{project_id}?confirm={project_id}")
        assert deleted.status_code == 200
        assert deleted.json()["status"] == "deleted"
        assert not project_root.exists()
        assert client.get("/api/projects").json() == []


def test_treatment_renderer_keeps_directing_sections() -> None:
    rendered = render_treatment(
        {
            "logline": "A person crosses a changing city.",
            "core_idea": "Memory reshapes the route.",
            "full_treatment": "Beginning, transformation, ending.",
            "dramaturgy": "Three movements.",
            "characters_and_world": "One recurring lead.",
            "visual_language": "Measured compositions.",
            "camera_and_editing": "Slow pushes, then hard cuts.",
            "color_and_light": "Cold dawn to warm night.",
            "continuity_rules": ["Keep the same coat"],
            "music_sync": [
                {
                    "start": 0,
                    "end": 8,
                    "section": "Intro",
                    "dramatic_purpose": "Arrival.",
                    "visual_action": "The lead enters.",
                    "editing_rhythm": "One sustained shot.",
                }
            ],
        }
    )
    assert "## Полный сценарный тритмент" in rendered
    assert "00:00.00-00:08.00" in rendered
    assert "Keep the same coat" in rendered


def test_creative_profile_and_output_dimensions_are_deterministic() -> None:
    brief = creative_brief(
        {
            "style": "animation",
            "variation": 85,
            "edit_dynamics": 20,
            "aspect_ratio": "9:16",
            "vibe": "Солнечно, легко, живые цвета и только дневной свет",
        }
    )
    assert "stylized animated film" in brief
    assert "bold but coherent" in brief
    assert "Frame format: 9:16" in brief
    assert "highest emotional priority" in brief
    assert "Солнечно, легко" in brief
    assert output_dimensions("9:16", (1280, 720)) == (720, 1280)
    assert output_dimensions("unknown", (640, 360)) == (640, 360)


def test_semantic_edit_plan_splits_only_the_strongest_allowed_scene() -> None:
    base = [
        {"index": 1, "start": 0.0, "end": 8.0, "duration": 8.0, "lyric": "one"},
        {"index": 2, "start": 8.0, "end": 16.0, "duration": 8.0, "lyric": "two"},
    ]
    decisions = [
        {
            "source_index": 1,
            "split": True,
            "split_confidence": 0.4,
            "first_beat": "approach",
            "second_beat": "action",
            "cut_motivation": "cause and effect",
        },
        {
            "source_index": 2,
            "split": True,
            "split_confidence": 0.95,
            "first_beat": "reveal",
            "second_beat": "reaction",
            "cut_motivation": "reveal and response",
        },
    ]
    slots, plan = apply_editorial_splits(base, decisions, [4.0, 12.0], 100)
    assert len(slots) == 3
    assert plan["split_sources"] == [2]
    assert [slot["index"] for slot in slots] == [1, 2, 3]
    assert [slot.get("subshot") for slot in slots] == ["", "A", "B"]
    assert slots[1]["end"] == slots[2]["start"] == 12.0
    assert sum(float(slot["duration"]) for slot in slots) == 16.0


def test_refined_scene_slots_do_not_inherit_timing_by_renumbered_index() -> None:
    refined = [
        {"index": 1, "source_index": 1, "subshot": "A", "start": 0.0, "end": 4.0},
        {"index": 2, "source_index": 1, "subshot": "B", "start": 4.0, "end": 8.0},
        {"index": 3, "source_index": 2, "subshot": "", "start": 8.0, "end": 16.0},
    ]
    original = [
        {"index": 1, "start": 0.0, "end": 8.0, "title": "old first"},
        {"index": 2, "start": 8.0, "end": 16.0, "title": "old second"},
    ]
    merged = _merge_scene_slots(refined, original)
    assert [(item["start"], item["end"]) for item in merged] == [
        (0.0, 4.0),
        (4.0, 8.0),
        (8.0, 16.0),
    ]
    assert [item["source_index"] for item in merged] == [1, 1, 2]
    assert "title" not in merged[1]
    assert merged[2]["title"] == "old second"


def test_anti_slop_sequence_plan_enforces_axis_direction_and_action_state() -> None:
    sequences = [
        {
            "sequence_id": "SEQ-01",
            "location": "workshop",
            "start_source_index": 1,
            "end_source_index": 2,
            "screen_direction": "left-to-right",
            "camera_axis": "south wall",
        }
    ]
    slots = [
        {"index": 1, "source_index": 1},
        {"index": 2, "source_index": 2},
    ]
    scenes = [
        {
            "index": 1,
            "sequence_id": "wrong",
            "location": "elsewhere",
            "camera_axis": "north wall",
            "screen_direction": "right-to-left",
            "subject_orientation": "profile",
            "eyeline": "toward the workbench",
            "action_state_in": "hand rests on the handle",
            "action_state_out": "bicycle begins rolling",
            "prop_state": "front wheel aligned",
            "shot_description": "The bicycle begins moving",
            "image_prompt": "A restrained medium shot in a workshop.",
        },
        {
            "index": 2,
            "sequence_id": "another",
            "location": "street",
            "camera_axis": "east wall",
            "screen_direction": "right-to-left",
            "subject_orientation": "profile",
            "eyeline": "forward",
            "action_state_in": "unrelated reset",
            "action_state_out": "bicycle reaches the doorway",
            "prop_state": "front wheel aligned",
            "shot_description": "The bicycle moves across frame",
            "image_prompt": "A clear wide shot.",
        },
    ]

    result = _enforce_scene_continuity(scenes, slots=slots, sequences=sequences)

    assert _sequence_plan_covers(sequences, {1, 2})
    assert [item["sequence_id"] for item in result] == ["SEQ-01", "SEQ-01"]
    assert all(item["location"] == "workshop" for item in result)
    assert all(item["camera_axis"] == "south wall" for item in result)
    assert all(item["screen_direction"] == "left-to-right" for item in result)
    assert result[1]["action_state_in"] == "bicycle begins rolling"
    assert "Continuity lock" in result[1]["image_prompt"]


def test_anti_slop_motion_plan_reduces_complex_action_to_one_locked_move() -> None:
    scene = {
        "index": 7,
        "shot_description": "A cyclist pedals while reaching for a small latch",
        "motion_complexity": "high",
        "narrative_importance": "hero",
        "screen_direction": "left-to-right",
    }
    item = {
        "subject_motion": "The cyclist reaches for the latch, then turns and pedals away",
        "environment_motion": "Leaves move while traffic crosses behind",
        "source_quality": 88,
        "motion_risk": "high",
        "fallback_recommended": False,
    }

    _apply_safe_motion_plan(scene, item)

    assert scene["motion_risk"] == "high"
    assert scene["camera_motion_profile"] == "locked"
    assert scene["candidate_count"] == 1
    assert "then" not in scene["motion_prompt"].lower()
    assert "environment" not in scene["motion_prompt"].lower()
    assert scene["motion_prompt"].startswith("The locked-off camera remains still.")


def test_unsafe_motion_plan_still_requires_a_real_runway_candidate() -> None:
    scene = {
        "index": 8,
        "shot_description": "A person stands beside a reflective window",
        "motion_complexity": "high",
    }
    item = {
        "subject_motion": "The person slowly turns their head",
        "environment_motion": "",
        "source_quality": 35,
        "motion_risk": "high",
        "fallback_recommended": True,
    }

    _apply_safe_motion_plan(scene, item)

    assert scene["fallback_recommended"] is True
    assert scene["video_strategy"] == "candidate_selection"
    assert scene["candidate_count"] == 1


def test_anti_slop_bridge_never_restores_multiple_candidates() -> None:
    bridge = object.__new__(SyntxBridge)
    bridge.config = {
        "anti_slop_candidate_count": 1,
        "anti_slop_hero_candidate_count": 1,
        "anti_slop_max_candidates": 3,
    }

    assert bridge._candidate_count({"candidate_count": 3}) == 1
    assert bridge._candidate_count(
        {"candidate_count": 3, "narrative_importance": "hero"}
    ) == 1


def test_anti_slop_upgrades_an_old_overloaded_runway_prompt() -> None:
    scene = {
        "index": 1,
        "shot_description": "A barista works beside the coffee machine",
        "motion_prompt": (
            "Slow push into the cafe. Steam rises from the coffee machine. "
            "The person turns, reaches for a cup, then walks away. "
            "Keep the room and windows stable."
        ),
    }

    _upgrade_legacy_motion_scene(scene)

    assert scene["legacy_motion_prompt"].startswith("Slow push into the cafe")
    assert "then" not in scene["motion_prompt"].lower()
    assert "walks away" not in scene["motion_prompt"].lower()
    assert "Steam rises" in scene["motion_prompt"]
    assert scene["video_strategy"] == "candidate_selection"


def test_locked_still_is_stable_but_rejected_when_motion_is_required(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "source.png"
    random = np.random.default_rng(42)
    pixels = random.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image_path)
    video_path = tmp_path / "fallback.mp4"

    render_still_fallback(
        image_path,
        video_path,
        duration=2.5,
        width=640,
        height=360,
        fps=12,
        camera_profile="locked",
    )
    metrics = analyze_candidate(
        "TEST-C01",
        video_path,
        image_path,
        target_duration=2.0,
        sample_fps=2.0,
        require_motion=False,
    )
    strict_metrics = analyze_candidate(
        "TEST-C01",
        video_path,
        image_path,
        target_duration=2.0,
        sample_fps=2.0,
    )

    assert validate_video(video_path, minimum_size=10_000)
    assert metrics.rejected is False
    assert metrics.local_score >= 80
    assert metrics.stability_score >= 95
    assert metrics.static is True
    assert strict_metrics.rejected is True
    assert "static_video" in strict_metrics.reasons
    assert strict_metrics.motion_score == 0
    with pytest.raises(syntx_main.StaticVideoError):
        syntx_main.verify_generated_video_motion(
            video_path,
            image_path,
            {"min_video_file_size_bytes": 10_000},
        )


def test_subtle_push_fallback_contains_detectable_motion(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    random = np.random.default_rng(7)
    pixels = random.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image_path)
    video_path = tmp_path / "fallback-moving.mp4"

    render_still_fallback(
        image_path,
        video_path,
        duration=2.5,
        width=640,
        height=360,
        fps=12,
        camera_profile="subtle_push",
    )
    metrics = analyze_candidate(
        "TEST-C02",
        video_path,
        image_path,
        target_duration=2.0,
        sample_fps=2.0,
    )

    assert metrics.rejected is False
    assert metrics.static is False
    assert metrics.active_motion_ratio > 0.01


def test_static_video_retry_keeps_prompt_and_requires_visible_motion(tmp_path: Path) -> None:
    attempts = syntx_main.build_prompt_attempts(
        {
            "normal_prompt_attempts": 3,
            "fallback_prompt_attempts": 0,
        },
        tmp_path / "SHOT-001.png",
        "The person slowly raises one hand.",
    )

    assert [kind for kind, _ in attempts] == [
        "normal",
        "motion-retry",
        "motion-retry",
    ]
    assert attempts[0][1] == "The person slowly raises one hand."
    assert attempts[1][1].startswith(attempts[0][1])
    assert "Visible continuous motion starts in the first second" in attempts[1][1]

    bridge = object.__new__(SyntxBridge)
    bridge.config = {}
    resumed_prompt = bridge._static_retry_prompt(attempts[0][1])
    assert resumed_prompt == attempts[1][1]


def test_video_qc_leaves_missing_real_take_pending_instead_of_rendering_still(
    tmp_path: Path,
) -> None:
    config = PipelineConfig(
        tmp_path,
        {
            "projects_dir": "projects",
            "video_qc_semantic": False,
        },
    )
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create(
        "Real Take Required",
        "brief",
        "lyrics",
        audio,
        {"anti_slop": True},
    )
    scene = {
        "index": 1,
        "duration": 2.0,
        "motion_prompt": "The person slowly turns their head.",
        "video_strategy": "candidate_selection",
        "candidate_count": 1,
    }
    store.update(
        state["id"],
        lambda data: data.__setitem__("scenes", [scene]),
    )
    state = store.load(state["id"])
    paths = store.paths(state["id"])
    source_images = paths.directory("images")
    videos_dir = paths.directory("videos")
    candidates_dir = paths.directory("videos/candidates")
    review_dir = paths.directory("video_qc")
    Image.new("RGB", (640, 360), "navy").save(
        source_images / f"{state['prefix']}-001.png"
    )
    bridge = SyntxBridge(config, store, state["id"], lambda _message: None)

    bridge._finalize_candidates(
        state,
        state["scenes"],
        source_images,
        videos_dir,
        candidates_dir,
        review_dir,
        640,
        360,
        12,
        lambda: None,
    )

    refreshed = store.load(state["id"])
    refreshed_scene = refreshed["scenes"][0]
    assert refreshed_scene["video_status"] == "needs_regeneration"
    assert refreshed_scene["video_qc"]["decision"] == "regeneration_required"
    assert refreshed_scene["fallback_used"] is False
    assert not list(videos_dir.glob("*.mp4"))


def test_batch_incomplete_error_is_not_restarted(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fail_once() -> None:
        nonlocal calls
        calls += 1
        raise syntx_main.BatchIncompleteError("current frame remains queued")

    monkeypatch.setattr(
        syntx_main,
        "load_config",
        lambda: {
            "browser_restart_forever": True,
            "browser_restart_attempts": 20,
            "browser_restart_delay_seconds": 0,
        },
    )
    monkeypatch.setattr(syntx_main, "run_automation_session", fail_once)

    with pytest.raises(syntx_main.BatchIncompleteError):
        syntx_main.main()

    assert calls == 1


def test_indeterminate_submission_keeps_pending_cursor_for_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = tmp_path / "images" / "SHOT-001.png"
    image.parent.mkdir()
    image.write_bytes(b"image")
    cfg = {
        "output_dir": "videos",
        "pending_downloads_dir": "pending",
        "orphan_retries_per_prompt": 0,
    }
    logger = SimpleNamespace(info=lambda _message: None)

    monkeypatch.setattr(syntx_main, "BASE_DIR", tmp_path)
    monkeypatch.setattr(
        syntx_main,
        "prepare_generation_attempt_reliably",
        lambda *_args: None,
    )
    monkeypatch.setattr(syntx_main, "bot_message_ids", lambda _page: ("100",))
    monkeypatch.setattr(syntx_main, "press_submit_like_keyboard", lambda *_args: None)
    monkeypatch.setattr(
        syntx_main,
        "wait_for_generation_result",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            syntx_main.GenerationStuckError("no new response card")
        ),
    )

    with pytest.raises(syntx_main.GenerationStuckError):
        syntx_main.process_image(object(), cfg, image, "Move naturally.", logger)

    pending = syntx_main.load_pending_download(cfg, image)
    assert pending is not None
    assert pending.message_id == ""
    assert pending.bot_ids_before == ("100",)


def test_output_organizer_collects_numbered_deliverables(tmp_path: Path) -> None:
    config = PipelineConfig(tmp_path, {"projects_dir": "projects"})
    store = ProjectStore(config)
    audio = tmp_path / "song.wav"
    make_wave(audio, 2.0)
    state = store.create(
        "Deliverable",
        "treatment",
        "[00:00.00] line",
        audio,
        {"vibe": "Warm daylight"},
    )
    root = store.paths(state["id"]).root
    fixtures = {
        "source/director-treatment.md": b"director treatment",
        "prompts/image/DELIVERABLE-001.txt": b"image prompt",
        "gemini_raw/DELIVERABLE-001.png": b"raw image",
        "images/DELIVERABLE-001.png": b"clean image",
        "prompts/motion/DELIVERABLE-001.txt": b"motion prompt",
        "videos/DELIVERABLE-001.mp4": b"video shot",
        "draft/DELIVERABLE-DRAFT.mp4": b"final video",
    }
    for relative, content in fixtures.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    store.update(
        state["id"],
        lambda data: data.setdefault("artifacts", {}).__setitem__(
            "draft_video", "draft/DELIVERABLE-DRAFT.mp4"
        ),
    )
    output = OutputOrganizer(store, state["id"]).sync()
    assert (output / "01_FINAL_VIDEO/DELIVERABLE-FINAL.mp4").is_file()
    assert (output / "02_IMAGE_PROMPTS/DELIVERABLE-001.txt").is_file()
    assert (output / "03_IMAGES_RAW/DELIVERABLE-001.png").is_file()
    assert (output / "04_IMAGES_CLEAN/DELIVERABLE-001.png").is_file()
    assert (output / "05_VIDEO_PROMPTS/DELIVERABLE-001.txt").is_file()
    assert (output / "06_VIDEO_SHOTS/DELIVERABLE-001.mp4").is_file()
    assert next((output / "07_AUDIO").glob("DELIVERABLE-AUDIO.*")).is_file()
    assert (output / "00_PROJECT/USER_BRIEF.txt").read_text(encoding="utf-8") == (
        "treatment"
    )
    assert (output / "00_PROJECT/DIRECTOR_TREATMENT.md").read_text(
        encoding="utf-8"
    ) == "director treatment"
    assert (output / "00_PROJECT/SONG_VIBE.txt").read_text(encoding="utf-8") == (
        "Warm daylight"
    )
    manifest = json.loads((output / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["scene_count"] == 0


def test_codex_wait_is_cancelled_and_process_is_reaped() -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(20)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    checks = 0

    def cancel() -> None:
        nonlocal checks
        checks += 1
        if checks >= 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _communicate_cancellable(process, "prompt", 30, cancel)

    assert checks >= 2
    assert process.poll() is not None


def test_gemini_ready_marker_rejects_old_unverified_value(tmp_path: Path) -> None:
    config = PipelineConfig(
        tmp_path,
        {"gemini_profile_dir": "gemini", "gemini_browser_channel": "msedge"},
    )
    marker = tmp_path / "gemini" / ".gemini-ready"
    marker.parent.mkdir()
    marker.write_text("ready", encoding="ascii")
    assert not gemini_profile_ready(config)
    marker.write_text("gemini-session-v2:msedge", encoding="ascii")
    assert gemini_profile_ready(config)


def test_gemini_login_uses_configured_browser_executable(tmp_path: Path) -> None:
    executable = tmp_path / "msedge.exe"
    executable.write_bytes(b"edge")
    config = PipelineConfig(
        tmp_path,
        {
            "gemini_browser_channel": "msedge",
            "gemini_browser_executable": str(executable),
        },
    )
    assert GeminiLoginManager(config)._browser_executable() == executable
