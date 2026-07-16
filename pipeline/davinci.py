from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

TITLE_EFFECT_UID = (
    ".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti"
)


def write_fcpxml(
    path: Path,
    project_root: Path,
    state: dict[str, Any],
    timeline: list[dict[str, Any]],
    audio_path: Path,
    width: int,
    height: int,
    fps: int,
    title_text: str,
) -> Path:
    root = ET.Element("fcpxml", {"version": "1.10"})
    resources = ET.SubElement(root, "resources")
    format_id = "r1"
    ET.SubElement(
        resources,
        "format",
        {
            "id": format_id,
            "name": f"FFVideoFormat{height}p{fps}",
            "frameDuration": _time(1 / fps, fps),
            "width": str(width),
            "height": str(height),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )
    title_effect_id = "r2"
    ET.SubElement(
        resources,
        "effect",
        {"id": title_effect_id, "name": "Basic Title", "uid": TITLE_EFFECT_UID},
    )
    asset_ids: dict[str, str] = {}
    next_resource = 3
    for item in timeline:
        source = _timeline_source(project_root, item)
        key = str(source.resolve()).casefold()
        if key in asset_ids:
            continue
        asset_id = f"r{next_resource}"
        next_resource += 1
        asset_ids[key] = asset_id
        duration = max(
            float(item.get("source_out", 0.0)) - float(item.get("source_in", 0.0)),
            float(item.get("timeline_end", 0.0)) - float(item.get("timeline_start", 0.0)),
        )
        has_audio = "1" if item.get("kind") == "intro" else "0"
        asset = ET.SubElement(
            resources,
            "asset",
            {
                "id": asset_id,
                "name": source.name,
                "start": "0s",
                "duration": _time(duration, fps),
                "hasVideo": "1",
                "hasAudio": has_audio,
                "format": format_id,
            },
        )
        ET.SubElement(
            asset,
            "media-rep",
            {"kind": "original-media", "src": source.resolve().as_uri()},
        )
    audio_id = f"r{next_resource}"
    main_items = [item for item in timeline if item.get("kind") == "main"]
    audio_duration = (
        max(float(item["timeline_end"]) for item in main_items)
        - min(float(item["timeline_start"]) for item in main_items)
        if main_items
        else 0.0
    )
    audio_asset = ET.SubElement(
        resources,
        "asset",
        {
            "id": audio_id,
            "name": audio_path.name,
            "start": "0s",
            "duration": _time(audio_duration, fps),
            "hasVideo": "0",
            "hasAudio": "1",
        },
    )
    ET.SubElement(
        audio_asset,
        "media-rep",
        {"kind": "original-media", "src": audio_path.resolve().as_uri()},
    )

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", {"name": "CineBraid Studio"})
    project = ET.SubElement(event, "project", {"name": f"{state['title']} - EDIT"})
    sequence_duration = max((float(item["timeline_end"]) for item in timeline), default=0.0)
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": format_id,
            "duration": _time(sequence_duration, fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": "48k",
        },
    )
    spine = ET.SubElement(sequence, "spine")
    audio_attached = False
    for item in timeline:
        source = _timeline_source(project_root, item)
        ref = asset_ids[str(source.resolve()).casefold()]
        clip = ET.SubElement(
            spine,
            "asset-clip",
            {
                "name": source.name,
                "ref": ref,
                "offset": _time(float(item["timeline_start"]), fps),
                "start": _time(float(item.get("source_in", 0.0)), fps),
                "duration": _time(
                    float(item["timeline_end"]) - float(item["timeline_start"]),
                    fps,
                ),
            },
        )
        transition = str(item.get("transition_in") or item.get("transition_type") or "Cut")
        ET.SubElement(
            clip,
            "marker",
            {
                "start": "0s",
                "duration": _time(1 / fps, fps),
                "value": transition[:240],
                "note": str(item.get("editorial_intent") or item.get("cut_reason") or "")[:500],
            },
        )
        if item.get("kind") == "main" and not audio_attached:
            main_start = min(float(entry["timeline_start"]) for entry in main_items)
            main_end = max(float(entry["timeline_end"]) for entry in main_items)
            local_audio_offset = (
                float(item.get("source_in", 0.0))
                + main_start
                - float(item["timeline_start"])
            )
            ET.SubElement(
                clip,
                "asset-clip",
                {
                    "name": audio_path.name,
                    "ref": audio_id,
                    "lane": "-1",
                    "offset": _time(local_audio_offset, fps),
                    "start": "0s",
                    "duration": _time(main_end - main_start, fps),
                    "audioRole": "music",
                },
            )
            audio_attached = True
        title = item.get("title")
        if isinstance(title, dict) and title.get("text"):
            local_title_offset = (
                float(item.get("source_in", 0.0))
                + float(title["timeline_start"])
                - float(item["timeline_start"])
            )
            title_node = ET.SubElement(
                clip,
                "title",
                {
                    "name": str(title["text"]),
                    "ref": title_effect_id,
                    "lane": "1",
                    "offset": _time(local_title_offset, fps),
                    "start": "0s",
                    "duration": _time(float(title["duration"]), fps),
                },
            )
            text_node = ET.SubElement(title_node, "text")
            styled = ET.SubElement(text_node, "text-style", {"ref": "ts1"})
            styled.text = title_text
            style_def = ET.SubElement(title_node, "text-style-def", {"id": "ts1"})
            ET.SubElement(
                style_def,
                "text-style",
                {
                    "font": "Arial",
                    "fontSize": "48",
                    "fontFace": "Bold",
                    "fontColor": "1 1 1 1",
                    "alignment": "left",
                },
            )
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml + "\n",
        encoding="utf-8",
    )
    return path


def _timeline_source(project_root: Path, item: dict[str, Any]) -> Path:
    source_path = str(item.get("source_path") or "")
    if source_path:
        return Path(source_path)
    return project_root / "videos" / str(item["file"])


def _time(seconds: float, fps: int) -> str:
    frames = max(0, round(seconds * fps))
    return "0s" if frames == 0 else f"{frames}/{fps}s"
