from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterable

from .state import ProjectStore

OUTPUT_DIRECTORIES = {
    "project": "00_PROJECT",
    "final": "01_FINAL_VIDEO",
    "image_prompts": "02_IMAGE_PROMPTS",
    "raw_images": "03_IMAGES_RAW",
    "clean_images": "04_IMAGES_CLEAN",
    "motion_prompts": "05_VIDEO_PROMPTS",
    "video_shots": "06_VIDEO_SHOTS",
    "audio": "07_AUDIO",
}


class OutputOrganizer:
    def __init__(self, store: ProjectStore, project_id: str) -> None:
        self.store = store
        self.project_id = project_id
        self.paths = store.paths(project_id)

    def sync(self) -> Path:
        state = self.store.load(self.project_id)
        output = self.paths.directory("output")
        folders = {
            key: self.paths.directory(f"output/{name}")
            for key, name in OUTPUT_DIRECTORIES.items()
        }

        self._sync_project_documents(state, folders["project"])
        self._mirror(self.paths.root / "prompts/image", folders["image_prompts"], ("*.txt",))
        self._mirror(self.paths.root / "gemini_raw", folders["raw_images"], ("*.png",))
        self._mirror(self.paths.root / "images", folders["clean_images"], ("*.png",))
        self._mirror(self.paths.root / "prompts/motion", folders["motion_prompts"], ("*.txt",))
        self._mirror(self.paths.root / "videos", folders["video_shots"], ("*.mp4",))
        self._sync_audio(state, folders["audio"])
        self._sync_final(state, folders["final"])
        self._write_manifest(state, output, folders)
        return output

    def _sync_project_documents(self, state: dict[str, Any], target: Path) -> None:
        source = self.paths.root / "source"
        expected: set[str] = set()
        documents = (
            (source / "brief.txt", "USER_BRIEF.txt"),
            (source / "director-treatment.md", "DIRECTOR_TREATMENT.md"),
            (source / "lyrics.txt", "LYRICS_AND_TIMECODES.lrc"),
            (source / "vibe.txt", "SONG_VIBE.txt"),
            (source / "montage_title.txt", "TITLE.txt"),
            (self.paths.root / "visual_bible.json", "VISUAL_BIBLE.json"),
            (self.paths.root / "draft/timeline.json", "TIMELINE.json"),
        )
        for source_path, name in documents:
            if source_path.is_file():
                self._copy(source_path, target / name)
                expected.add(name)
        for edl in (self.paths.root / "draft").glob("*.edl") if (self.paths.root / "draft").is_dir() else []:
            self._copy(edl, target / edl.name)
            expected.add(edl.name)
        for fcpxml in (self.paths.root / "draft").glob("*.fcpxml") if (self.paths.root / "draft").is_dir() else []:
            self._copy(fcpxml, target / fcpxml.name)
            expected.add(fcpxml.name)
        storyboard = target / "STORYBOARD.json"
        self._write_text(
            storyboard,
            json.dumps(state.get("scenes", []), ensure_ascii=False, indent=2),
        )
        expected.add(storyboard.name)
        self._remove_unlisted(target, expected)

    def _sync_audio(self, state: dict[str, Any], target: Path) -> None:
        source = self.paths.root / state["inputs"]["audio"]
        name = f"{state['prefix']}-AUDIO{source.suffix.lower()}"
        self._copy(source, target / name)
        self._remove_unlisted(target, {name})

    def _sync_final(self, state: dict[str, Any], target: Path) -> None:
        relative = state.get("artifacts", {}).get("draft_video")
        expected: set[str] = set()
        if relative:
            source = self.paths.root / str(relative)
            if source.is_file():
                name = f"{state['prefix']}-FINAL.mp4"
                self._copy(source, target / name)
                expected.add(name)
        self._remove_unlisted(target, expected)

    def _write_manifest(
        self,
        state: dict[str, Any],
        output: Path,
        folders: dict[str, Path],
    ) -> None:
        inventory = {
            key: [
                str(path.relative_to(output))
                for path in sorted(folder.iterdir())
                if path.is_file()
            ]
            for key, folder in folders.items()
        }
        payload = {
            "project_id": state["id"],
            "title": state["title"],
            "prefix": state["prefix"],
            "settings": state.get("settings", {}),
            "scene_count": len(state.get("scenes", [])),
            "duration": state.get("analysis", {}).get("duration"),
            "inventory": inventory,
        }
        self._write_text(
            output / "MANIFEST.json",
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
        self._write_text(
            output / "README.txt",
            "\n".join(
                (
                    f"{state['title']} / {state['prefix']}",
                    "",
                    "00_PROJECT - concept, title, storyboard, timeline, EDL and DaVinci FCPXML",
                    "01_FINAL_VIDEO - completed music video",
                    "02_IMAGE_PROMPTS - prompts used to create still frames",
                    "03_IMAGES_RAW - original Gemini images",
                    "04_IMAGES_CLEAN - images after ComfyUI processing",
                    "05_VIDEO_PROMPTS - Runway motion prompts",
                    "06_VIDEO_SHOTS - downloaded generated video shots",
                    "07_AUDIO - original music file",
                )
            )
            + "\n",
        )

    def _mirror(self, source: Path, target: Path, patterns: Iterable[str]) -> None:
        source_files: list[Path] = []
        if source.is_dir():
            for pattern in patterns:
                source_files.extend(path for path in source.glob(pattern) if path.is_file())
        expected = {path.name for path in source_files}
        for path in source_files:
            self._copy(path, target / path.name)
        self._remove_unlisted(target, expected)

    @staticmethod
    def _copy(source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if (
            target.is_file()
            and target.stat().st_size == source.stat().st_size
            and target.stat().st_mtime_ns >= source.stat().st_mtime_ns
        ):
            return
        temporary = target.with_suffix(target.suffix + ".copying")
        shutil.copy2(source, temporary)
        temporary.replace(target)

    @staticmethod
    def _remove_unlisted(target: Path, expected: set[str]) -> None:
        for child in target.iterdir():
            if child.is_file() and child.name not in expected:
                child.unlink()

    @staticmethod
    def _write_text(target: Path, value: str) -> None:
        temporary = target.with_suffix(target.suffix + ".writing")
        temporary.write_text(value, encoding="utf-8")
        temporary.replace(target)
