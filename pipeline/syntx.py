from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .config import PipelineConfig
from .directing import output_dimensions
from .images import validate_image
from .llm import QualityLLM, object_schema
from .state import ProjectStore
from .storyboard import _apply_safe_motion_plan
from .video_quality import (
    VideoMetrics,
    analyze_candidate,
    create_review_sheet,
    render_selected_candidate,
    render_still_fallback,
)

SCORE_SCHEMA = {"type": "number", "minimum": 0, "maximum": 100}
VIDEO_REVIEW_ITEM_SCHEMA = object_schema(
    {
        "candidate_id": {"type": "string"},
        "anatomy_score": SCORE_SCHEMA,
        "identity_score": SCORE_SCHEMA,
        "geometry_score": SCORE_SCHEMA,
        "temporal_score": SCORE_SCHEMA,
        "reject": {"type": "boolean"},
        "reason": {"type": "string"},
    }
)
VIDEO_REVIEW_SCHEMA = object_schema(
    {
        "reviews": {
            "type": "array",
            "items": VIDEO_REVIEW_ITEM_SCHEMA,
        }
    }
)


def validate_video(path: Path, minimum_size: int = 50_000) -> bool:
    try:
        if not path.is_file() or path.stat().st_size < minimum_size:
            return False
        with path.open("rb") as handle:
            header = handle.read(64)
        return b"ftyp" in header
    except OSError:
        return False


class SyntxBridge:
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
        self.process: subprocess.Popen[str] | None = None

    def generate_all(self, stop: Callable[[], None]) -> None:
        state = self.store.load(self.project_id)
        if bool(state.get("settings", {}).get("anti_slop", True)):
            self._generate_with_quality_control(state, stop)
            return
        self._generate_legacy(stop)

    def _generate_legacy(self, stop: Callable[[], None]) -> None:
        state = self.store.load(self.project_id)
        scenes = state.get("scenes", [])
        queue_root = self.paths.directory("syntx_queue")
        image_queue = self.paths.directory("syntx_queue/images")
        prompt_queue = self.paths.directory("syntx_queue/prompts")
        done_dir = self.paths.directory("syntx_queue/done")
        failed_dir = self.paths.directory("syntx_queue/failed")
        pending_dir = self.paths.directory("syntx_queue/pending_downloads")
        videos_dir = self.paths.directory("videos")
        logs_dir = self.paths.directory("logs/syntx")
        source_images = self.paths.directory("images")
        prepared = 0
        for scene in scenes:
            stem = f"{state['prefix']}-{int(scene['index']):03d}"
            video = videos_dir / f"{stem}.mp4"
            if validate_video(video):
                scene["video_status"] = "completed"
                scene["video"] = str(video.relative_to(self.paths.root))
                continue
            image = source_images / f"{stem}.png"
            motion = str(scene.get("motion_prompt", "")).strip()
            if not validate_image(image):
                raise RuntimeError(f"Processed image is missing for {stem}")
            if not motion:
                raise RuntimeError(f"Motion prompt is missing for {stem}")
            for stale_dir in (done_dir, failed_dir):
                for suffix in (".png", ".jpg", ".jpeg", ".webp"):
                    (stale_dir / f"{stem}{suffix}").unlink(missing_ok=True)
            shutil.copy2(image, image_queue / image.name)
            (prompt_queue / f"{stem}.txt").write_text(motion, encoding="utf-8")
            scene["video_status"] = "queued"
            prepared += 1
        self.store.update(
            self.project_id,
            lambda data, value=list(scenes): data.__setitem__("scenes", value),
        )
        if not prepared:
            self.logger("All Runway videos are already present")
            return
        generated_config = self._create_config(
            queue_root,
            image_queue,
            prompt_queue,
            videos_dir,
            done_dir,
            failed_dir,
            pending_dir,
            logs_dir,
            str(state.get("settings", {}).get("aspect_ratio", "16:9")),
        )
        self.logger(f"Syntx: queued {prepared} missing videos")
        script = self.config.path("syntx_script", "main.py")
        env = os.environ.copy()
        env["SYNTX_CONFIG_PATH"] = str(generated_config)
        env["PYTHONUTF8"] = "1"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            cwd=self.config.base_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        lines: queue.Queue[str] = queue.Queue()
        assert self.process.stdout is not None
        reader = threading.Thread(
            target=_read_output,
            args=(self.process.stdout, lines),
            daemon=True,
            name=f"syntx-output-{self.project_id}",
        )
        reader.start()
        last_reconcile = 0.0
        try:
            while self.process.poll() is None or not lines.empty():
                stop()
                try:
                    cleaned = lines.get(timeout=0.5).strip()
                    if cleaned:
                        self.logger(f"Syntx: {cleaned}")
                except queue.Empty:
                    pass
                if time.monotonic() - last_reconcile >= 3:
                    self._reconcile(scenes, videos_dir)
                    last_reconcile = time.monotonic()
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
        self._reconcile(scenes, videos_dir)
        missing = [
            int(scene["index"])
            for scene in scenes
            if not validate_video(
                videos_dir / f"{state['prefix']}-{int(scene['index']):03d}.mp4"
            )
        ]
        if self.process.returncode != 0:
            raise RuntimeError(f"Syntx worker exited with code {self.process.returncode}")
        if missing:
            raise RuntimeError(f"Syntx finished without videos for scenes: {missing}")

    def _generate_with_quality_control(
        self,
        state: dict[str, Any],
        stop: Callable[[], None],
    ) -> None:
        scenes = state.get("scenes", [])
        prefix = str(state["prefix"])
        queue_root = self.paths.directory("syntx_queue")
        image_queue = self.paths.directory("syntx_queue/images")
        prompt_queue = self.paths.directory("syntx_queue/prompts")
        done_dir = self.paths.directory("syntx_queue/done")
        failed_dir = self.paths.directory("syntx_queue/failed")
        pending_dir = self.paths.directory("syntx_queue/pending_downloads")
        videos_dir = self.paths.directory("videos")
        candidates_dir = self.paths.directory("videos/candidates")
        review_dir = self.paths.directory("video_qc")
        logs_dir = self.paths.directory("logs/syntx")
        source_images = self.paths.directory("images")
        aspect_ratio = str(state.get("settings", {}).get("aspect_ratio", "16:9"))
        width, height = output_dimensions(
            aspect_ratio,
            (
                int(self.config.get("ffmpeg_video_width", 1280)),
                int(self.config.get("ffmpeg_video_height", 720)),
            ),
        )
        fps = int(self.config.get("ffmpeg_fps", 24))
        allow_still_fallback = self._allow_still_fallback()

        prepared = 0
        expected_candidates = 0
        for scene in scenes:
            stop()
            stem = f"{prefix}-{int(scene['index']):03d}"
            final_video = videos_dir / f"{stem}.mp4"
            image = source_images / f"{stem}.png"
            retrying_static = False
            if validate_video(final_video):
                previous_decision = str(
                    scene.get("video_qc", {}).get("decision", "")
                )
                if previous_decision == "safe_still_fallback":
                    if allow_still_fallback:
                        self._mark_final_video(scene, final_video)
                        continue
                    else:
                        self._archive_take(
                            final_video,
                            review_dir / "rejected_fallback",
                            "fallback",
                        )
                        scene["video_status"] = "retrying_real_video"
                        scene["video"] = ""
                        scene["fallback_used"] = False
                elif not validate_image(image) or self._video_has_required_motion(
                    final_video,
                    image,
                    float(scene.get("duration", 8.0)),
                ):
                    self._mark_final_video(scene, final_video)
                    continue
                else:
                    self._archive_static_take(final_video, review_dir / "rejected_static")
                    scene["video_status"] = "retrying_static_video"
                    retrying_static = True
            if not validate_image(image):
                raise RuntimeError(f"Processed image is missing for {stem}")

            _upgrade_legacy_motion_scene(scene)
            motion = str(scene.get("motion_prompt", "")).strip()
            strategy = str(scene.get("video_strategy", "candidate_selection"))
            if not motion:
                motion = (
                    "The visible main subject makes one small, clearly perceptible natural "
                    "movement. The camera remains stable. Continuous, seamless shot."
                )
                scene["motion_prompt"] = motion
            if strategy == "still_fallback" and allow_still_fallback:
                self._render_scene_fallback(
                    scene,
                    image,
                    final_video,
                    width,
                    height,
                    fps,
                    "source image or planned motion was unsafe",
                )
                continue
            if strategy == "still_fallback":
                scene["video_strategy"] = "candidate_selection"
                scene["candidate_count"] = 1

            candidate_count = self._candidate_count(scene)
            scene["candidate_count"] = candidate_count
            scene["video_status"] = "generating_candidates"
            expected_candidates += candidate_count
            for candidate_number in range(1, candidate_count + 1):
                candidate_stem = f"{stem}-C{candidate_number:02d}"
                candidate_video = candidates_dir / f"{candidate_stem}.mp4"
                if validate_video(candidate_video):
                    if self._video_has_required_motion(
                        candidate_video,
                        image,
                        float(scene.get("duration", 8.0)),
                    ):
                        continue
                    self._archive_static_take(
                        candidate_video,
                        review_dir / "rejected_static",
                    )
                    scene["video_status"] = "retrying_static_video"
                    retrying_static = True
                for stale_dir in (done_dir, failed_dir):
                    for suffix in (".png", ".jpg", ".jpeg", ".webp"):
                        (stale_dir / f"{candidate_stem}{suffix}").unlink(missing_ok=True)
                queued_image = image_queue / f"{candidate_stem}.png"
                shutil.copy2(image, queued_image)
                (prompt_queue / f"{candidate_stem}.txt").write_text(
                    self._static_retry_prompt(motion) if retrying_static else motion,
                    encoding="utf-8",
                )
                prepared += 1

        self._save_scenes(scenes)
        returncode = 0
        if prepared:
            generated_config = self._create_config(
                queue_root,
                image_queue,
                prompt_queue,
                candidates_dir,
                done_dir,
                failed_dir,
                pending_dir,
                logs_dir,
                aspect_ratio,
                anti_slop=True,
            )
            self.logger(
                f"Syntx: queued {prepared} candidate takes; "
                "gibberish fallback is disabled"
            )
            returncode = self._run_quality_worker(
                generated_config,
                candidates_dir,
                expected_candidates,
                stop,
            )
            if returncode:
                self.logger(
                    f"Syntx worker exited with code {returncode}; "
                    "available takes will be reviewed and missing scenes will remain pending"
                )
        else:
            self.logger("All required Runway candidate takes are already present")

        self.store.set_stage(
            self.project_id,
            "video",
            "running",
            "Runway takes are ready; checking continuity and visual stability",
            0,
            len(scenes),
        )
        self._finalize_candidates(
            state,
            scenes,
            source_images,
            videos_dir,
            candidates_dir,
            review_dir,
            width,
            height,
            fps,
            stop,
        )
        self._reconcile(scenes, videos_dir)
        missing = [
            int(scene["index"])
            for scene in scenes
            if not validate_video(videos_dir / f"{prefix}-{int(scene['index']):03d}.mp4")
        ]
        if missing:
            raise RuntimeError(f"Video QC could not produce final scenes: {missing}")

    def _run_quality_worker(
        self,
        generated_config: Path,
        candidates_dir: Path,
        expected_candidates: int,
        stop: Callable[[], None],
    ) -> int:
        script = self.config.path("syntx_script", "main.py")
        env = os.environ.copy()
        env["SYNTX_CONFIG_PATH"] = str(generated_config)
        env["PYTHONUTF8"] = "1"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            cwd=self.config.base_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        lines: queue.Queue[str] = queue.Queue()
        assert self.process.stdout is not None
        reader = threading.Thread(
            target=_read_output,
            args=(self.process.stdout, lines),
            daemon=True,
            name=f"syntx-quality-output-{self.project_id}",
        )
        reader.start()
        last_progress = 0.0
        try:
            while self.process.poll() is None or not lines.empty():
                stop()
                try:
                    cleaned = lines.get(timeout=0.5).strip()
                    if cleaned:
                        self.logger(f"Syntx: {cleaned}")
                except queue.Empty:
                    pass
                if time.monotonic() - last_progress >= 3:
                    ready = sum(
                        1 for path in candidates_dir.glob("*.mp4") if validate_video(path)
                    )
                    self.store.set_stage(
                        self.project_id,
                        "video",
                        "running",
                        f"Runway generated {ready} of {expected_candidates} candidate takes",
                        min(ready, expected_candidates),
                        expected_candidates,
                    )
                    last_progress = time.monotonic()
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        return int(self.process.returncode or 0)

    def _finalize_candidates(
        self,
        state: dict[str, Any],
        scenes: list[dict[str, Any]],
        source_images: Path,
        videos_dir: Path,
        candidates_dir: Path,
        review_dir: Path,
        width: int,
        height: int,
        fps: int,
        stop: Callable[[], None],
    ) -> None:
        prefix = str(state["prefix"])
        analyses: dict[int, list[VideoMetrics]] = {}
        review_entries: list[dict[str, Any]] = []
        for scene in scenes:
            stop()
            index = int(scene["index"])
            stem = f"{prefix}-{index:03d}"
            final_video = videos_dir / f"{stem}.mp4"
            if validate_video(final_video):
                continue
            source_image = source_images / f"{stem}.png"
            metrics: list[VideoMetrics] = []
            for candidate_number in range(1, self._candidate_count(scene) + 1):
                candidate_id = f"{stem}-C{candidate_number:02d}"
                candidate_video = candidates_dir / f"{candidate_id}.mp4"
                if not validate_video(candidate_video):
                    continue
                try:
                    metric = self._analyze_video(
                        candidate_id,
                        candidate_video,
                        source_image,
                        float(scene.get("duration", 8.0)),
                    )
                except Exception as error:
                    self.logger(f"Video QC could not decode {candidate_id}: {error}")
                    continue
                metrics.append(metric)
                review_entries.append(
                    {
                        "candidate_id": candidate_id,
                        "video_path": str(candidate_video),
                        "source_image": str(source_image),
                    }
                )
            analyses[index] = metrics

        semantic = self._semantic_reviews(review_entries, review_dir, stop)
        threshold = float(self.config.get("video_qc_threshold", 52.0))
        completed = sum(
            1
            for scene in scenes
            if validate_video(videos_dir / f"{prefix}-{int(scene['index']):03d}.mp4")
        )
        for scene in scenes:
            stop()
            index = int(scene["index"])
            stem = f"{prefix}-{index:03d}"
            final_video = videos_dir / f"{stem}.mp4"
            if validate_video(final_video):
                self._mark_final_video(scene, final_video)
                continue
            source_image = source_images / f"{stem}.png"
            ranked: list[dict[str, Any]] = []
            for metric in analyses.get(index, []):
                result = metric.as_dict()
                result["path"] = str(Path(metric.path).relative_to(self.paths.root))
                visual = semantic.get(metric.candidate_id)
                if visual:
                    visual_score = sum(
                        float(visual[key])
                        for key in (
                            "anatomy_score",
                            "identity_score",
                            "geometry_score",
                            "temporal_score",
                        )
                    ) / 4.0
                    combined = metric.local_score * 0.72 + visual_score * 0.28
                    semantic_reject = bool(visual.get("reject")) and min(
                        float(visual["anatomy_score"]),
                        float(visual["identity_score"]),
                        float(visual["geometry_score"]),
                    ) < 35.0
                    result["semantic_review"] = visual
                else:
                    combined = metric.local_score
                    semantic_reject = False
                result["combined_score"] = round(combined, 1)
                result["accepted"] = not metric.rejected and not semantic_reject
                ranked.append(result)
            ranked.sort(key=lambda item: float(item["combined_score"]), reverse=True)
            accepted = [
                item
                for item in ranked
                if item["accepted"] and float(item["combined_score"]) >= threshold
            ]
            if accepted:
                winner = accepted[0]
                source_video = self.paths.root / str(winner["path"])
                render_selected_candidate(
                    source_video,
                    final_video,
                    float(winner["start_time"]),
                    float(scene.get("duration", 8.0)),
                    width,
                    height,
                    fps,
                )
                scene["video_candidates"] = ranked
                scene["selected_candidate"] = winner["candidate_id"]
                scene["video_qc"] = {
                    "decision": "accepted_candidate",
                    "score": winner["combined_score"],
                    "stable_window_start": winner["start_time"],
                    "threshold": threshold,
                    "motion_score": winner["motion_score"],
                    "motion_range_delta": winner["motion_range_delta"],
                    "active_motion_ratio": winner["active_motion_ratio"],
                }
                scene["fallback_used"] = False
                self.logger(
                    f"Video QC accepted {winner['candidate_id']} "
                    f"with score {winner['combined_score']}"
                )
            else:
                reason = (
                    "no candidate passed motion, anatomy, and temporal stability checks"
                )
                if self._allow_still_fallback():
                    self._render_scene_fallback(
                        scene,
                        source_image,
                        final_video,
                        width,
                        height,
                        fps,
                        reason,
                        candidates=ranked,
                    )
                    self.logger(f"Video QC used explicit still fallback for {stem}")
                else:
                    for candidate_number in range(1, self._candidate_count(scene) + 1):
                        candidate_video = (
                            candidates_dir / f"{stem}-C{candidate_number:02d}.mp4"
                        )
                        if candidate_video.exists():
                            self._archive_take(
                                candidate_video,
                                review_dir / "rejected_quality",
                                "qc",
                            )
                    self._record_regeneration_required(
                        scene,
                        ranked,
                        threshold,
                        reason,
                    )
                    self.logger(
                        f"Video QC requires a new real Runway take for {stem}; "
                        "still fallback is disabled"
                    )
                    self._save_scenes(scenes)
                    self.store.set_stage(
                        self.project_id,
                        "video",
                        "running",
                        (
                            f"Quality checked {completed} of {len(scenes)} final scenes; "
                            f"{stem} requires regeneration"
                        ),
                        completed,
                        len(scenes),
                    )
                    continue
            self._mark_final_video(scene, final_video)
            completed += 1
            self._save_scenes(scenes)
            self.store.set_stage(
                self.project_id,
                "video",
                "running",
                f"Quality checked {completed} of {len(scenes)} final scenes",
                completed,
                len(scenes),
            )

    def _semantic_reviews(
        self,
        entries: list[dict[str, Any]],
        review_dir: Path,
        stop: Callable[[], None],
    ) -> dict[str, dict[str, Any]]:
        if not entries or not bool(self.config.get("video_qc_semantic", True)):
            return {}
        batch_size = max(1, min(10, int(self.config.get("video_qc_batch_size", 8))))
        llm = QualityLLM(
            self.config,
            self.paths.root,
            self.logger,
            timeout_minutes=float(self.config.get("video_qc_timeout_minutes", 20)),
            reasoning_effort="high",
            fallback_to_ollama=False,
        )
        reviews: dict[str, dict[str, Any]] = {}
        for offset in range(0, len(entries), batch_size):
            stop()
            batch = entries[offset : offset + batch_size]
            sheet_number = offset // batch_size + 1
            sheet = create_review_sheet(
                batch,
                review_dir / f"candidate-review-{sheet_number:03d}.jpg",
            )
            identifiers = [str(entry["candidate_id"]) for entry in batch]
            prompt = f"""
You are the final technical QC supervisor for AI-generated film shots.
The attached contact sheet has one candidate per row. Each row shows the exact SOURCE
still followed by START, MIDDLE, and END frames from that candidate.

Review these exact candidate IDs: {json.dumps(identifiers)}.
Return every ID exactly once. Score 0-100:
- anatomy: faces, hands, limbs, body topology;
- identity: same person, wardrobe, props and architecture as SOURCE;
- geometry: stable object shapes, horizons and spatial layout;
- temporal: plausible progression across START/MIDDLE/END without jumps.

Reject only clear technical defects: broken anatomy, identity replacement, object
teleportation, reversed travel direction, severe morphing, or a discontinuous jump.
A locked camera is allowed, but visible subject or environmental motion must still occur.
Reject an effectively unchanged still frame. Do not reject healthy subtle motion.
""".strip()
            try:
                result = llm.generate_json(
                    prompt,
                    VIDEO_REVIEW_SCHEMA,
                    images=[sheet],
                    check_cancel=stop,
                )
            except Exception as error:
                self.logger(f"Semantic video review skipped for batch {sheet_number}: {error}")
                continue
            known = set(identifiers)
            for review in result.get("reviews", []):
                candidate_id = str(review.get("candidate_id", ""))
                if candidate_id not in known:
                    continue
                reviews[candidate_id] = {
                    "anatomy_score": _bounded_score(review.get("anatomy_score")),
                    "identity_score": _bounded_score(review.get("identity_score")),
                    "geometry_score": _bounded_score(review.get("geometry_score")),
                    "temporal_score": _bounded_score(review.get("temporal_score")),
                    "reject": bool(review.get("reject")),
                    "reason": str(review.get("reason", "")).strip()[:500],
                }
            (review_dir / f"candidate-review-{sheet_number:03d}.json").write_text(
                json.dumps(
                    {"candidate_ids": identifiers, "reviews": reviews},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return reviews

    def _render_scene_fallback(
        self,
        scene: dict[str, Any],
        source_image: Path,
        final_video: Path,
        width: int,
        height: int,
        fps: int,
        reason: str,
        candidates: list[dict[str, Any]] | None = None,
    ) -> None:
        camera_profile = str(scene.get("camera_motion_profile", "locked"))
        if (
            bool(self.config.get("video_fallback_force_motion", False))
            and camera_profile == "locked"
        ):
            camera_profile = "subtle_push"
        render_still_fallback(
            source_image,
            final_video,
            float(scene.get("duration", 8.0)),
            width,
            height,
            fps,
            camera_profile,
        )
        scene["video_candidates"] = candidates or []
        scene["selected_candidate"] = ""
        scene["video_qc"] = {
            "decision": "safe_still_fallback",
            "reason": reason,
            "camera_profile": camera_profile,
        }
        scene["fallback_used"] = True
        self._mark_final_video(scene, final_video)

    def _allow_still_fallback(self) -> bool:
        return bool(self.config.get("video_allow_still_fallback", False))

    def _record_regeneration_required(
        self,
        scene: dict[str, Any],
        candidates: list[dict[str, Any]],
        threshold: float,
        reason: str,
    ) -> None:
        scene["video_candidates"] = candidates
        scene["selected_candidate"] = ""
        scene["video_status"] = "needs_regeneration"
        scene["video"] = ""
        scene["fallback_used"] = False
        scene["video_qc"] = {
            "decision": "regeneration_required",
            "reason": reason,
            "threshold": threshold,
        }

    def _analyze_video(
        self,
        candidate_id: str,
        video_path: Path,
        source_image: Path,
        duration: float,
    ) -> VideoMetrics:
        return analyze_candidate(
            candidate_id,
            video_path,
            source_image,
            duration,
            sample_fps=float(self.config.get("video_qc_sample_fps", 2.0)),
            require_motion=bool(self.config.get("video_qc_require_motion", True)),
            minimum_motion_delta=float(
                self.config.get("video_qc_min_motion_delta", 0.0025)
            ),
            minimum_motion_range=float(
                self.config.get("video_qc_min_motion_range", 0.008)
            ),
            minimum_active_motion_ratio=float(
                self.config.get("video_qc_min_active_motion_ratio", 0.01)
            ),
        )

    def _video_has_required_motion(
        self,
        video_path: Path,
        source_image: Path,
        duration: float,
    ) -> bool:
        if not bool(self.config.get("video_qc_require_motion", True)):
            return True
        try:
            metric = self._analyze_video(
                video_path.stem,
                video_path,
                source_image,
                duration,
            )
        except Exception as error:
            self.logger(f"Video motion check could not decode {video_path.name}: {error}")
            return False
        if metric.static:
            self.logger(
                f"Video motion check rejected {video_path.name}: "
                f"p95={metric.motion_p95_delta:.6f}, "
                f"range={metric.motion_range_delta:.6f}, "
                f"active={metric.active_motion_ratio:.2%}"
            )
            return False
        return True

    def _archive_static_take(self, path: Path, target_dir: Path) -> Path | None:
        return self._archive_take(path, target_dir, "static")

    def _archive_take(
        self,
        path: Path,
        target_dir: Path,
        label: str,
    ) -> Path | None:
        if not path.exists():
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        counter = 1
        while True:
            target = target_dir / f"{path.stem}-{label}-{counter:02d}{path.suffix}"
            if not target.exists():
                break
            counter += 1
        try:
            path.replace(target)
            self.logger(f"Rejected Runway take archived: {target.name}")
            return target
        except OSError as error:
            raise RuntimeError(
                f"Could not safely archive rejected take {path.name}: {error}"
            ) from error

    def _static_retry_prompt(self, prompt: str) -> str:
        suffix = str(
            self.config.get(
                "video_qc_static_retry_prompt",
                (
                    "Visible continuous motion starts in the first second. Keep the requested "
                    "camera policy while the named subject or environmental action remains "
                    "clearly perceptible throughout the shot."
                ),
            )
        ).strip()
        cleaned = prompt.strip()
        if not suffix or suffix.casefold() in cleaned.casefold():
            return cleaned
        return f"{cleaned} {suffix}".strip()

    def _candidate_count(self, scene: dict[str, Any]) -> int:
        configured = int(self.config.get("anti_slop_candidate_count", 1))
        if str(scene.get("narrative_importance", "")).lower() == "hero":
            configured = int(self.config.get("anti_slop_hero_candidate_count", 1))
        try:
            requested = int(scene.get("candidate_count", configured))
        except (TypeError, ValueError):
            requested = configured
        maximum = max(1, int(self.config.get("anti_slop_max_candidates", 3)))
        return max(1, min(maximum, configured, requested))

    def _mark_final_video(self, scene: dict[str, Any], video: Path) -> None:
        scene["video_status"] = "completed"
        scene["video"] = str(video.relative_to(self.paths.root))

    def _save_scenes(self, scenes: list[dict[str, Any]]) -> None:
        self.store.update(
            self.project_id,
            lambda data, value=list(scenes): data.__setitem__("scenes", value),
        )

    def terminate(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def _reconcile(self, scenes: list[dict[str, Any]], videos_dir: Path) -> None:
        state = self.store.load(self.project_id)
        completed = 0
        for scene in scenes:
            stem = f"{state['prefix']}-{int(scene['index']):03d}"
            video = videos_dir / f"{stem}.mp4"
            decision = str(scene.get("video_qc", {}).get("decision", ""))
            if (
                validate_video(video)
                and (
                    decision != "safe_still_fallback"
                    or self._allow_still_fallback()
                )
            ):
                scene["video_status"] = "completed"
                scene["video"] = str(video.relative_to(self.paths.root))
                completed += 1
        self.store.update(
            self.project_id,
            lambda data, value=list(scenes): data.__setitem__("scenes", value),
        )
        self.store.set_stage(
            self.project_id,
            "video",
            "running",
            f"Downloaded {completed} of {len(scenes)} videos",
            completed,
            len(scenes),
        )

    def _create_config(
        self,
        queue_root: Path,
        image_queue: Path,
        prompt_queue: Path,
        videos_dir: Path,
        done_dir: Path,
        failed_dir: Path,
        pending_dir: Path,
        logs_dir: Path,
        aspect_ratio: str,
        anti_slop: bool = False,
    ) -> Path:
        base_path = self.config.path("syntx_base_config", "config.json")
        config = json.loads(base_path.read_text(encoding="utf-8"))
        static_retries = max(
            0,
            int(self.config.get("video_qc_static_retry_attempts", 2)),
        )
        config.update(
            {
                "images_dir": str(image_queue),
                "prompts_dir": str(prompt_queue),
                "output_dir": str(videos_dir),
                "done_dir": str(done_dir),
                "failed_dir": str(failed_dir),
                "pending_downloads_dir": str(pending_dir),
                "logs_dir": str(logs_dir),
                "profile_dir": str(self.config.path("syntx_profile_dir", "browser_profile")),
                "keep_browser_open_after_run": False,
                "browser_restart_forever": True,
                "normal_prompt_attempts": 1 + static_retries,
                "fallback_prompt_attempts": 0 if anti_slop else 2,
                "prompt_fallback_on_error": not anti_slop,
                "orphan_retries_per_prompt": 0 if anti_slop else 3,
                "retry_count": 4,
                "prompt_input_mode": "keyboard",
                "reselect_model_every_attempt": True,
                "generation_model": "Gen-4.5 Image to Video",
                "generation_ratio": aspect_ratio,
                "ensure_generation_ratio": True,
                "static_video_detection_enabled": bool(
                    self.config.get("video_qc_require_motion", True)
                ),
                "static_video_target_duration_seconds": 8.0,
                "static_video_sample_fps": float(
                    self.config.get("video_qc_sample_fps", 2.0)
                ),
                "static_video_min_motion_delta": float(
                    self.config.get("video_qc_min_motion_delta", 0.0025)
                ),
                "static_video_min_motion_range": float(
                    self.config.get("video_qc_min_motion_range", 0.008)
                ),
                "static_video_min_active_motion_ratio": float(
                    self.config.get("video_qc_min_active_motion_ratio", 0.01)
                ),
                "static_video_rejected_dir": str(
                    self.paths.directory("video_qc/rejected_static")
                ),
                "static_video_retry_prompt": str(
                    self.config.get(
                        "video_qc_static_retry_prompt",
                        (
                            "Visible continuous motion starts in the first second. Keep the "
                            "requested camera policy while the named subject or environmental "
                            "action remains clearly perceptible throughout the shot."
                        ),
                    )
                ),
            }
        )
        target = queue_root / "syntx-config.json"
        target.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        return target


def _read_output(stream: Any, output: queue.Queue[str]) -> None:
    for line in stream:
        output.put(line)


def _bounded_score(value: Any, default: float = 50.0) -> float:
    try:
        return round(max(0.0, min(100.0, float(value))), 1)
    except (TypeError, ValueError):
        return default


def _upgrade_legacy_motion_scene(scene: dict[str, Any]) -> None:
    if scene.get("camera_motion_profile") and scene.get("video_strategy"):
        return
    original = " ".join(str(scene.get("motion_prompt", "")).split()).strip()
    subject_motion = ""
    for clause in re.split(r"[.!?]+", original):
        cleaned = " ".join(clause.split()).strip(" ,:-")
        lowered = cleaned.lower()
        if not cleaned:
            continue
        if lowered.startswith(
            (
                "slow push",
                "push in",
                "push into",
                "slow approach",
                "slow pull",
                "dolly",
                "pan ",
                "track ",
                "zoom ",
                "orbit ",
                "crane ",
            )
        ):
            continue
        if any(
            token in lowered
            for token in (
                "camera",
                "preserve",
                "keep ",
                "remains stable",
                "no morph",
                "no warp",
                "cinematic",
            )
        ):
            continue
        subject_motion = cleaned
        break
    if not subject_motion:
        subject_motion = "The subject makes one small natural movement"
    if original:
        scene["legacy_motion_prompt"] = original
    _apply_safe_motion_plan(
        scene,
        {
            "subject_motion": subject_motion,
            "environment_motion": "",
            "source_quality": scene.get("source_quality", 70),
            "motion_risk": scene.get("motion_risk", ""),
            "fallback_recommended": False,
        },
    )
