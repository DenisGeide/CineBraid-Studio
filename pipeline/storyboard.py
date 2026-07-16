from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from .audio import align_lyrics
from .config import PipelineConfig
from .development import DEVELOPMENT_INTENT_VERSION
from .directing import (
    EDITING_RULES,
    MOTION_RULES,
    NARRATIVE_RULES,
    PHOTOGRAPHY_RULES,
    STORYBOARD_INTENT_VERSION,
    clamp_setting,
    creative_brief,
    infer_director_intent,
    intent_contract_text,
    subject_matches,
)
from .llm import QualityLLM, StructuredGenerationError, object_schema
from .state import ProjectStore

STRING = {"type": "string"}
NUMBER = {"type": "number"}
BOOLEAN = {"type": "boolean"}
INTENT_CONTRACT_VERSION = STORYBOARD_INTENT_VERSION

EDIT_DECISION_SCHEMA = object_schema(
    {
        "source_index": {"type": "integer"},
        "split": BOOLEAN,
        "split_confidence": NUMBER,
        "first_beat": STRING,
        "second_beat": STRING,
        "cut_motivation": STRING,
    }
)

LYRIC_COVERAGE_SCHEMA = object_schema(
    {
        "lyric": STRING,
        "meaning": STRING,
        "visual_evidence": STRING,
        "source_indices": {"type": "array", "items": {"type": "integer"}},
    }
)

VISUAL_BIBLE_SCHEMA = object_schema(
    {
        "concept_mode": STRING,
        "primary_subject": STRING,
        "user_intent_summary": STRING,
        "story_scope": {
            "type": "string",
            "enum": ["visual_progression", "simple_arc", "full_narrative"],
        },
        "user_must_haves": {"type": "array", "items": STRING},
        "user_optional_examples": {"type": "array", "items": STRING},
        "invented_elements": {"type": "array", "items": STRING},
        "user_idea_coverage_percent": NUMBER,
        "recognizable_subject_percent": NUMBER,
        "mandatory_visual_anchors": {"type": "array", "items": STRING},
        "forbidden_detours": {"type": "array", "items": STRING},
        "lyric_coverage": {"type": "array", "items": LYRIC_COVERAGE_SCHEMA},
        "concept": STRING,
        "narrative_arc": STRING,
        "dramatic_question": STRING,
        "ending_payoff": STRING,
        "visual_style": STRING,
        "color_palette": STRING,
        "camera_language": STRING,
        "editorial_strategy": STRING,
        "shot_progression": STRING,
        "style_guardrails": {"type": "array", "items": STRING},
        "continuity_rules": {"type": "array", "items": STRING},
        "edit_decisions": {"type": "array", "items": EDIT_DECISION_SCHEMA},
        "characters": {
            "type": "array",
            "items": object_schema(
                {
                    "name": STRING,
                    "role": STRING,
                    "appearance": STRING,
                    "wardrobe": STRING,
                    "invariants": {"type": "array", "items": STRING},
                }
            ),
        },
        "locations": {
            "type": "array",
            "items": object_schema(
                {
                    "name": STRING,
                    "description": STRING,
                    "invariants": {"type": "array", "items": STRING},
                }
            ),
        },
    }
)

SEQUENCE_ITEM_SCHEMA = object_schema(
    {
        "sequence_id": STRING,
        "purpose": STRING,
        "location": STRING,
        "start_source_index": {"type": "integer"},
        "end_source_index": {"type": "integer"},
        "screen_direction": STRING,
        "camera_axis": STRING,
        "continuity_anchor": STRING,
        "prop_progression": STRING,
    }
)

SAFE_VISUAL_BIBLE_SCHEMA = object_schema(
    {
        **VISUAL_BIBLE_SCHEMA["properties"],
        "sequences": {"type": "array", "items": SEQUENCE_ITEM_SCHEMA},
    }
)

SCENE_ITEM_SCHEMA = object_schema(
    {
        "index": {"type": "integer"},
        "title": STRING,
        "narrative_beat": STRING,
        "shot_description": STRING,
        "shot_size": STRING,
        "lens": STRING,
        "composition": STRING,
        "lighting": STRING,
        "transition_in": STRING,
        "transition_out": STRING,
        "continuity_refs": {"type": "array", "items": STRING},
        "image_prompt": STRING,
    }
)

SCENE_BATCH_SCHEMA = object_schema(
    {"scenes": {"type": "array", "items": SCENE_ITEM_SCHEMA}}
)

SAFE_SCENE_ITEM_SCHEMA = object_schema(
    {
        **SCENE_ITEM_SCHEMA["properties"],
        "intent_source": {
            "type": "string",
            "enum": ["explicit_user", "lyrics", "connective"],
        },
        "user_source_reference": STRING,
        "lyric_connection": STRING,
        "user_intent_connection": STRING,
        "subject_evidence": STRING,
        "visual_anchor": STRING,
        "recognizable_subject": BOOLEAN,
        "sequence_id": STRING,
        "location": STRING,
        "camera_axis": STRING,
        "screen_direction": STRING,
        "subject_orientation": STRING,
        "eyeline": STRING,
        "action_state_in": STRING,
        "action_state_out": STRING,
        "prop_state": STRING,
        "motion_complexity": STRING,
        "narrative_importance": STRING,
    }
)

SAFE_SCENE_BATCH_SCHEMA = object_schema(
    {"scenes": {"type": "array", "items": SAFE_SCENE_ITEM_SCHEMA}}
)

MOTION_ITEM_SCHEMA = object_schema(
    {
        "index": {"type": "integer"},
        "motion_prompt": STRING,
    }
)

MOTION_BATCH_SCHEMA = object_schema(
    {"scenes": {"type": "array", "items": MOTION_ITEM_SCHEMA}}
)

SAFE_MOTION_ITEM_SCHEMA = object_schema(
    {
        "index": {"type": "integer"},
        "subject_motion": STRING,
        "environment_motion": STRING,
        "source_quality": NUMBER,
        "motion_risk": STRING,
        "fallback_recommended": BOOLEAN,
    }
)

SAFE_MOTION_BATCH_SCHEMA = object_schema(
    {"scenes": {"type": "array", "items": SAFE_MOTION_ITEM_SCHEMA}}
)


class StoryboardService:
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
        self.llm = QualityLLM(
            config,
            self.paths.root,
            logger,
            fallback_to_ollama=False,
        )

    def create_storyboard(self, stop: Callable[[], None]) -> None:
        state = self.store.load(self.project_id)
        user_brief = (self.paths.root / state["inputs"]["brief"]).read_text(
            encoding="utf-8"
        )
        development = state.get("development", {})
        generated = bool(development.get("generated"))
        trusted_generated = (
            not generated
            or int(development.get("intent_contract_version", 0) or 0)
            >= DEVELOPMENT_INTENT_VERSION
        )
        brief = (
            str(development.get("treatment_text", "")).strip() or user_brief
            if trusted_generated
            else ""
        )
        lyrics = (self.paths.root / state["inputs"]["lyrics"]).read_text(encoding="utf-8")
        analysis = state.get("analysis", {})
        base_scenes = deepcopy(analysis.get("base_scenes") or analysis.get("scenes", []))
        if not base_scenes:
            raise RuntimeError("Audio analysis must run before storyboard generation")
        anti_slop = bool(state.get("settings", {}).get("anti_slop", True))
        bible = state.get("visual_bible") or {}
        force_rebuild = bool(
            anti_slop
            and bible.get("intent_contract_version") != INTENT_CONTRACT_VERSION
        )
        if force_rebuild:
            bible = {}
        if not bible:
            self.store.set_stage(
                self.project_id,
                "storyboard",
                "running",
                "Создаю визуальную библию и монтажный план",
                0,
                0,
            )
            self.logger("Storyboard: creating visual bible and editorial plan")
            bible = self._create_visual_bible(state, brief, lyrics, stop)
        scene_slots, editorial_plan = apply_editorial_splits(
            base_scenes,
            bible.get("edit_decisions", []),
            analysis.get("peak_times", []),
            int(state.get("settings", {}).get("edit_dynamics", 55)),
        )
        scene_slots = align_lyrics(
            {"duration": analysis.get("duration", 0), "scenes": scene_slots},
            lyrics,
        )["scenes"]

        def save_plan(data: dict[str, Any]) -> None:
            data["visual_bible"] = bible
            data.setdefault("analysis", {})["base_scenes"] = base_scenes
            data["analysis"]["scenes"] = scene_slots
            data["analysis"]["scene_count"] = len(scene_slots)
            data["analysis"]["editorial_split_count"] = editorial_plan["split_count"]
            data.setdefault("artifacts", {})["editorial_plan"] = editorial_plan
            data["scenes"] = (
                deepcopy(scene_slots)
                if force_rebuild
                else _merge_scene_slots(scene_slots, data.get("scenes", []))
            )

        saved_state = self.store.update(self.project_id, save_plan)
        scene_slots = deepcopy(saved_state["scenes"])
        total = len(scene_slots)
        completed_existing = sum(_valid_image_scene(scene) for scene in scene_slots)
        self.store.set_stage(
            self.project_id,
            "storyboard",
            "running",
            f"Монтажный план готов, создаю {total} сцен",
            completed_existing,
            total,
        )
        batch_size = int(self.config.get("codex_batch_size", 20))
        prompt_dir = self.paths.directory("prompts/image")
        for offset in range(0, total, batch_size):
            stop()
            slots = scene_slots[offset : offset + batch_size]
            if all(_valid_image_scene(scene) for scene in slots):
                self.logger(f"Storyboard {offset + 1}-{offset + len(slots)} already exists")
                self.store.set_stage(
                    self.project_id,
                    "storyboard",
                    "running",
                    f"Проверено {min(offset + len(slots), total)} из {total} сцен",
                    min(offset + len(slots), total),
                    total,
                )
                continue
            self.store.set_stage(
                self.project_id,
                "storyboard",
                "running",
                f"Генерирую сцены {offset + 1}-{offset + len(slots)} из {total}",
                offset,
                total,
            )
            previous_scene = scene_slots[offset - 1] if anti_slop and offset else None
            generated = self._create_scene_batch(
                state,
                brief,
                lyrics,
                bible,
                slots,
                stop,
                previous_scene=previous_scene,
            )
            by_index = {int(item["index"]): item for item in generated}
            expected = {int(item["index"]) for item in slots}
            if set(by_index) != expected:
                raise StructuredGenerationError(
                    f"Storyboard batch returned IDs {sorted(by_index)}, expected {sorted(expected)}"
                )
            for local_index, slot in enumerate(slots):
                merged = {**slot, **by_index[int(slot["index"])]}
                merged.setdefault("image_status", "pending")
                merged.setdefault("watermark_status", "pending")
                merged.setdefault("motion_status", "pending")
                merged.setdefault("video_status", "pending")
                scene_slots[offset + local_index] = merged
                filename = ProjectStore.scene_filename(state, int(merged["index"]), ".txt")
                (prompt_dir / filename).write_text(merged["image_prompt"].strip(), encoding="utf-8")
            self.store.update(
                self.project_id,
                lambda data, scenes=list(scene_slots): data.__setitem__("scenes", scenes),
            )
            self.store.set_stage(
                self.project_id,
                "storyboard",
                "running",
                f"Created {min(offset + batch_size, total)} of {total} scenes",
                min(offset + batch_size, total),
                total,
            )
        bible_path = self.paths.root / "visual_bible.json"
        bible_path.write_text(json.dumps(bible, ensure_ascii=False, indent=2), encoding="utf-8")

    def create_motion_prompts(
        self,
        contact_sheets: list[Path],
        stop: Callable[[], None],
    ) -> None:
        state = self.store.load(self.project_id)
        scenes = state.get("scenes", [])
        total = len(scenes)
        anti_slop = bool(state.get("settings", {}).get("anti_slop", True))
        batch_size = int(self.config.get("codex_batch_size", 20))
        output_dir = self.paths.directory("prompts/motion")
        for offset in range(0, total, batch_size):
            stop()
            batch = scenes[offset : offset + batch_size]
            if all(str(scene.get("motion_prompt", "")).strip() for scene in batch):
                continue
            manifest = [
                {
                    "index": scene["index"],
                    "start": scene["start"],
                    "end": scene["end"],
                    "duration": scene.get("duration"),
                    "pace": scene.get("pace"),
                    "lyric": scene.get("lyric", ""),
                    "shot": scene.get("shot_description", ""),
                    "shot_size": scene.get("shot_size", ""),
                    "editorial_intent": scene.get("editorial_intent", ""),
                    "transition_in": scene.get("transition_in", ""),
                    "transition_out": scene.get("transition_out", ""),
                    "sequence_id": scene.get("sequence_id", ""),
                    "camera_axis": scene.get("camera_axis", ""),
                    "screen_direction": scene.get("screen_direction", ""),
                    "subject_orientation": scene.get("subject_orientation", ""),
                    "action_state_in": scene.get("action_state_in", ""),
                    "action_state_out": scene.get("action_state_out", ""),
                    "prop_state": scene.get("prop_state", ""),
                    "motion_complexity": scene.get("motion_complexity", ""),
                    "narrative_importance": scene.get("narrative_importance", ""),
                }
                for scene in batch
            ]
            if anti_slop:
                prompt = f"""
Inspect the supplied contact sheet(s) and assess every listed starting frame for restrained Runway
Gen-4.5 Image-to-Video animation. Return exactly one record for every manifest index.

For subject_motion, describe exactly one small, physically readable action already supported by the
source image. Use one short positive English clause. Never chain actions with then, followed by,
before, after, while, or finally. For environment_motion, name at most one subtle secondary movement,
or return an empty string. Do not write camera movement; the application assigns a safe camera policy.

Set source_quality from 0 to 100 after checking visible faces, hands, limbs, object geometry,
perspective and identity. Set motion_risk to low, medium or high. Mark fallback_recommended only when
animation would probably amplify visible anatomy/geometry defects or when the requested physical
interaction is too complex for a dependable shot. A beautiful still with a controlled editor move is
better than distorted generated motion.

The starting image defines composition, people, environment, light and style. Do not repeat those
details. Do not add events, cuts, transformations, new objects or ending compositions.

SCENE MANIFEST:
{json.dumps(manifest, ensure_ascii=False)}
""".strip()
                schema = SAFE_MOTION_BATCH_SCHEMA
            else:
                prompt = f"""
You are writing concise Runway Gen-4.5 Image-to-Video motion prompts for a polished music video.
Inspect the supplied contact sheet(s), then write exactly one prompt for every manifest item.
Describe only camera movement, subject action, environmental movement, and pacing visible from that
specific source frame. Preserve identities, architecture, composition, and physical continuity.
Use positive, literal English. One to three short sentences, under 55 words. Do not mention cities,
brands, politics, celebrities, policy, quality labels, or lists of negative constraints.

Write each motion prompt as: start state, one motivated camera move, subject action, restrained
environmental motion, edit-friendly end state. Match the exact duration and editorial intent.

{MOTION_RULES}

CREATIVE PROFILE:
{creative_brief(state.get('settings', {}))}

GLOBAL VISUAL BIBLE:
{json.dumps(state.get('visual_bible', {}), ensure_ascii=False)}

SCENE MANIFEST:
{json.dumps(manifest, ensure_ascii=False)}
""".strip()
                schema = MOTION_BATCH_SCHEMA
            result = self.llm.generate_json(
                prompt,
                schema,
                contact_sheets,
                check_cancel=stop,
            )
            generated = result.get("scenes", [])
            by_index = {int(item["index"]): item for item in generated}
            expected = {int(item["index"]) for item in batch}
            if set(by_index) != expected:
                raise StructuredGenerationError("Motion prompt batch returned incomplete scene IDs")
            for scene in batch:
                item = by_index[int(scene["index"])]
                if anti_slop:
                    _apply_safe_motion_plan(scene, item)
                else:
                    scene["motion_prompt"] = item["motion_prompt"].strip()
                scene["motion_status"] = "completed"
                filename = ProjectStore.scene_filename(state, int(scene["index"]), ".txt")
                (output_dir / filename).write_text(scene["motion_prompt"], encoding="utf-8")
            self.store.update(
                self.project_id,
                lambda data, value=list(scenes): data.__setitem__("scenes", value),
            )
            self.store.set_stage(
                self.project_id,
                "motion",
                "running",
                f"Created {min(offset + batch_size, total)} of {total} motion prompts",
                min(offset + batch_size, total),
                total,
            )

    def _create_visual_bible(
        self,
        state: dict[str, Any],
        brief: str,
        lyrics: str,
        stop: Callable[[], None],
    ) -> dict[str, Any]:
        base_slots = state.get("analysis", {}).get("base_scenes") or state.get(
            "analysis", {}
        ).get("scenes", [])
        slot_manifest = [
            {
                "source_index": item["index"],
                "start": item["start"],
                "end": item["end"],
                "duration": item["duration"],
                "energy": item.get("energy", 0),
                "pace": item.get("pace", "medium"),
                "lyric": item.get("lyric", ""),
            }
            for item in base_slots
        ]
        dynamics = clamp_setting(state.get("settings", {}).get("edit_dynamics"))
        anti_slop = bool(state.get("settings", {}).get("anti_slop", True))
        director_intent = _director_intent(state, brief, lyrics)
        intent_rules = intent_contract_text(director_intent)
        subject_mode_contract = (
            f"""
SUBJECT-PORTRAIT CONTRACT
- The primary subject is {director_intent['primary_subject_hint']}. It replaces the conventional
  fictional protagonist. Do not invent a named lead, mission, recorder, bicycle, breakdown, repair,
  race, DJ set, or performance subplot unless that element exists in the binding user direction.
- At least {director_intent['minimum_recognizable_subject_percent']}% of planned scenes must show
  concrete recognizable evidence of the primary subject. A generic person, road, room, prop, tree,
  skyline, or close-up is not evidence without subject-specific geography or context.
- Each sequence must reveal a new aspect of the subject through location, scale, time, people,
  architecture, landscape, history, culture, or emotion. Repeated choruses return to stronger and
  fresher views of the same subject.
""".strip()
            if director_intent.get("mode_hint") == "subject_portrait"
            else ""
        )
        sequence_contract = (
            """
ANTI-SLOP SEQUENCE CONTRACT
- Divide the complete clip into a small number of sustained sequences, normally 3-7 neighboring
  shots in one location and action. Do not invent a new location or visual universe for every slot.
- Return a sequences plan covering every source_index exactly once with no gaps or overlap.
- Give each sequence one stable camera axis and one screen direction. A moving character, vehicle or
  prop keeps that direction until an intentional new sequence establishes a new axis.
- Plan conventional coverage inside each sequence: orientation, medium action, detail or reaction,
  then release. Preserve eyelines, wardrobe, light, geography, action phase and prop state.
- Stage complex hands, full-body locomotion and multi-person contact conservatively. Every planned
  image must support one simple animation; provide calm fallback coverage for risky story actions.
""".strip()
            if anti_slop
            else ""
        )
        prompt = f"""
Act as a world-class music-video director. Build a strict visual bible for a coherent music video
across {len(base_slots)} source time slots. The user's description is the premise and source material,
not a mood reference. Extract its concrete places, images, actions, motifs and emotional promises,
then develop those exact elements. Prioritize emotional clarity, recognizable recurring people and
places, and enough shot variation that adjacent frames never feel duplicated. Never replace the
request with a conventional fictional plot merely because it is easier to dramatize.
All descriptions must be practical for Gemini image generation. Avoid copyrighted characters,
celebrity likenesses, logos, readable text, and political framing unless indispensable to the story.

Use exactly the story_scope in BINDING DIRECTOR INTENT and never exceed maximum_story_scope.
visual_progression advances the user's idea through place, image, scale, ordinary life, motif, light
and emotion without requiring a hero or conflict. simple_arc develops one user-provided motif or
action. full_narrative may use decisions and reversals only when explicitly allowed. A subject
portrait accumulates recognition, contrast, intimacy and emotional force, ending with the clearest
fulfillment of the opening promise. Build deliberate coverage instead of random spectacle.

{intent_rules}

{subject_mode_contract}

BINDING DIRECTOR INTENT DATA:
{json.dumps(director_intent, ensure_ascii=False)}

Return concept_mode, primary_subject, user_intent_summary, story_scope, user_must_haves,
user_optional_examples, invented_elements, user_idea_coverage_percent, mandatory_visual_anchors,
forbidden_detours and recognizable_subject_percent without weakening the binding intent. Ideas
introduced as examples are optional unless explicitly marked mandatory. List every substantive
director addition in invented_elements; additions may only connect, vary or heighten user_must_haves
and lyrics. Meet the deterministic user-idea coverage minimum. Return lyric_coverage entries whose
source_indices cover every source slot containing lyrics. Every entry must state what the line means
and the concrete evidence the viewer will see.

{sequence_contract}

Return exactly one edit_decision per source slot. Recommend split=true only for slots at least seven
seconds long where two distinct images create useful grammar such as approach/action,
cause/reaction, wide/detail, reveal/response, or setup/payoff. Keep emotional holds as one shot.
At editing dynamics {dynamics}/100, be selective; the application enforces the final split budget.
first_beat and second_beat must be concrete visual functions, not camera jargon.

{NARRATIVE_RULES}

{PHOTOGRAPHY_RULES}

{EDITING_RULES}

CREATIVE PROFILE:
{creative_brief(state.get('settings', {}))}

PROJECT TITLE: {state['title']}
STYLE REQUEST: {state['settings'].get('style', 'cinematic realism')}
ASPECT RATIO: {state['settings'].get('aspect_ratio', '16:9')}
SOURCE SLOT MANIFEST: {json.dumps(slot_manifest, ensure_ascii=False)}
BRIEF:
{brief[:20000]}

LYRICS:
{lyrics[:30000]}
""".strip()
        expected = {int(item["source_index"]) for item in slot_manifest}
        last_error: Exception | None = None
        for attempt in range(2):
            stop()
            result = self.llm.generate_json(
                prompt,
                SAFE_VISUAL_BIBLE_SCHEMA if anti_slop else VISUAL_BIBLE_SCHEMA,
                check_cancel=stop,
            )
            raw_path = self.paths.directory("logs") / (
                f"visual-bible-candidate-{attempt + 1}.json"
            )
            raw_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            result = _normalize_visual_bible(
                result,
                slot_manifest,
                director_intent,
                anti_slop,
            )
            normalized_path = self.paths.directory("logs") / (
                f"visual-bible-normalized-{attempt + 1}.json"
            )
            normalized_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            decisions = result.get("edit_decisions", [])
            actual = {int(item.get("source_index", -1)) for item in decisions}
            sequences_valid = not anti_slop or _sequence_plan_covers(
                result.get("sequences", []),
                expected,
            )
            intent_valid = not anti_slop or _visual_bible_honors_intent(
                result,
                slot_manifest,
                director_intent,
            )
            if (
                actual == expected
                and len(decisions) == len(expected)
                and sequences_valid
                and intent_valid
            ):
                if anti_slop:
                    result["intent_contract_version"] = INTENT_CONTRACT_VERSION
                return result
            issues = _visual_bible_validation_issues(
                result,
                slot_manifest,
                director_intent,
                anti_slop,
            )
            last_error = StructuredGenerationError("; ".join(issues))
            self.logger(f"Visual bible candidate rejected: {'; '.join(issues)}")
            prompt += (
                "\nCORRECTION: Return exactly one edit_decision for every source_index, "
                "with no duplicates or omissions. In anti-slop mode the sequence ranges must also "
                "cover every source_index exactly once. Preserve the binding primary subject, meet "
                "its recognizable-scene percentage, obey story_scope and user-idea coverage, label "
                "optional examples and inventions honestly, remove forbidden detours, and map every "
                "lyrical source_index to concrete visual evidence."
            )
        raise StructuredGenerationError(f"Could not create a complete edit plan: {last_error}")

    def _create_scene_batch(
        self,
        state: dict[str, Any],
        brief: str,
        lyrics: str,
        bible: dict[str, Any],
        slots: list[dict[str, Any]],
        stop: Callable[[], None],
        previous_scene: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        compact_slots = [
            {
                "index": slot["index"],
                "start": slot["start"],
                "end": slot["end"],
                "duration": slot["duration"],
                "energy": slot.get("energy", 0),
                "transition_strength": slot.get("transition_strength", 0),
                "pace": slot.get("pace", "medium"),
                "cut_reason": slot.get("cut_reason", "timing_balance"),
                "lyric": slot.get("lyric", ""),
                "source_index": slot.get("source_index", slot["index"]),
                "subshot": slot.get("subshot", ""),
                "editorial_intent": slot.get("editorial_intent", ""),
            }
            for slot in slots
        ]
        anti_slop = bool(state.get("settings", {}).get("anti_slop", True))
        director_intent = _bible_intent(bible, state)
        subject_scene_contract = (
            f"""
SUBJECT EVIDENCE CONTRACT
- The primary subject is {director_intent['primary_subject_hint']}. Set recognizable_subject=true
  only when this exact frame contains concrete subject-specific evidence. Fill subject_evidence with
  the visible place, landmark, geography, culture, people-in-context, or other proof.
- At least {director_intent['minimum_recognizable_subject_percent']}% of every returned batch must be
  recognizable as the requested subject without reading a caption. Every slot whose lyric names the
  subject must set recognizable_subject=true.
- Do not substitute a generic person, hand, wheel, recorder, DJ, anonymous road, room, or decorative
  close-up for the named subject. Such details are allowed only when the surrounding composition
  still identifies the subject and the lyric connection is explicit.
""".strip()
            if director_intent.get("mode_hint") == "subject_portrait"
            else ""
        )
        continuity_context = (
            json.dumps(_continuity_manifest(previous_scene), ensure_ascii=False)
            if previous_scene
            else "No prior generated frame; establish the first sequence clearly."
        )
        safe_scene_contract = (
            f"""
ANTI-SLOP FRAME CONTRACT
- Assign every record to the matching sequence from VISUAL BIBLE sequences.
- Keep the sequence location, camera_axis and screen_direction unchanged until a new sequence begins.
- action_state_in must continue the previous frame's action_state_out. Preserve prop_state, wardrobe,
  lighting, geography, subject orientation and eyeline across conventional cuts.
- Use controlled coverage rather than unrelated spectacle. Within a sequence, progress through useful
  establishing, medium, detail and reaction coverage while respecting the 180-degree and 30-degree rules.
- Each still supports exactly one simple later motion. Favor stable poses, clear silhouettes and relaxed
  hands. Avoid making intricate finger manipulation, collisions, fast full-body turns or two-person
  physical contact the required animated event.
- motion_complexity is low, medium or high. narrative_importance is support, important or hero.
- Adjacent frames may change shot size and angle, but never reverse a moving subject or relocate scene
  elements without an explicit new sequence.

PREVIOUS FRAME CONTINUITY STATE:
{continuity_context}
""".strip()
            if anti_slop
            else ""
        )
        prompt = f"""
Create exactly one storyboard record for every supplied scene slot, preserving each index exactly.
This is one coherent premium music video. Each frame must advance the user's idea through image,
emotion, place, motif or, only when requested, plot. A subject portrait does not need a conflict or
character quest. Keep neighboring frames visually distinct while obeying character/location invariants.
Use each slot's exact timing, lyric, energy, pace and cut reason to decide the dramatic beat. Fast
four-second slots need a simple, instantly readable action; longer slots may carry a slower reveal.

{safe_scene_contract}

{subject_scene_contract}

BINDING DIRECTOR INTENT:
{json.dumps(director_intent, ensure_ascii=False)}

For every record, intent_source must be explicit_user, lyrics, or connective. user_source_reference
must quote or closely paraphrase the exact brief motif or lyric that licenses the frame. Use connective
only for a minimal bridge between grounded ideas, never for a new premise, and never for two adjacent
records. At least {director_intent['minimum_user_idea_coverage_percent']}% of records must use
explicit_user or lyrics. lyric_connection explains exactly how the image serves that slot's words or
emotional meaning. user_intent_connection explains how it serves the user's stated idea.
subject_evidence names the concrete visible proof of the primary subject; never use vague words such
as mood, energy, atmosphere, journey, or symbolism as proof. For every recognizable frame,
visual_anchor must copy one exact item from mandatory_visual_anchors. Keep these bookkeeping fields
in Russian; image_prompt remains natural English.

Every shot must serve the editorial_intent and add concrete information, feeling, perspective or
development to the user idea. Use classical continuity when the scene is spatially continuous, then
vary shot size, camera height, angle, lens, and composition between neighbors. The final shot must
complete the opening visual promise without introducing an unrelated solution.

Write image_prompt as one dense natural-English paragraph of 70-110 words for Gemini. Describe one
single still frame: subject identity and appearance, decisive action, location, camera position,
lens, shot size, motivated composition, depth planes, lighting, color, atmosphere, and
{state['settings'].get('aspect_ratio', '16:9')} composition. Repeat essential identity invariants whenever a
recurring person appears. Ask for an image only. Do not include negative-prompt lists, city or brand
names unless essential, politics, celebrities, logos, captions, watermarks, or readable text. When
the user explicitly requested a real place, the real city or place name and recognizable geographic
anchors are essential and must be stated directly.

{PHOTOGRAPHY_RULES}

{EDITING_RULES}

CREATIVE PROFILE:
{creative_brief(state.get('settings', {}))}

PROJECT: {state['title']}
BRIEF: {brief[:12000]}
VISUAL BIBLE: {json.dumps(bible, ensure_ascii=False)}
FULL LYRICAL CONTEXT: {lyrics[:16000]}
SCENE SLOTS: {json.dumps(compact_slots, ensure_ascii=False)}
""".strip()
        last_error: Exception | None = None
        expected = {int(item["index"]) for item in slots}
        for _attempt in range(3):
            stop()
            try:
                result = self.llm.generate_json(
                    prompt,
                    SAFE_SCENE_BATCH_SCHEMA if anti_slop else SCENE_BATCH_SCHEMA,
                    check_cancel=stop,
                )
                scenes = result.get("scenes", [])
                if (
                    {int(item["index"]) for item in scenes} == expected
                    and len(scenes) == len(expected)
                ):
                    if anti_slop:
                        grounded = _scene_batch_honors_intent(
                            scenes,
                            slots,
                            director_intent,
                        )
                        if not grounded:
                            last_error = StructuredGenerationError(
                                "scene batch did not meet lyric and subject coverage"
                            )
                            prompt += (
                                "\nCORRECTION: Restore direct lyric links and user-intent links. "
                                "Meet the recognizable-subject and grounded-source percentages, use "
                                "only the allowed story_scope, never place two connective frames in a "
                                "row, and make every slot that names the primary subject recognizable."
                            )
                            continue
                        return _enforce_scene_continuity(
                            _apply_subject_locks(scenes, director_intent),
                            previous_scene,
                            slots,
                            bible.get("sequences", []),
                        )
                    return scenes
                last_error = StructuredGenerationError("scene indices did not match")
            except Exception as error:
                stop()
                last_error = error
            prompt += "\nCORRECTION: Return every requested index exactly once; no extras or omissions."
        raise StructuredGenerationError(f"Could not create valid storyboard batch: {last_error}")


def _director_intent(
    state: dict[str, Any],
    brief: str,
    lyrics: str,
) -> dict[str, Any]:
    development = state.get("development", {})
    if bool(development.get("generated")) and int(
        development.get("intent_contract_version", 0) or 0
    ) < DEVELOPMENT_INTENT_VERSION:
        development = {}
    inferred = infer_director_intent(
        state.get("settings", {}),
        str(state.get("title", "")),
        "" if development.get("generated") else brief,
        lyrics,
    )
    mode = str(development.get("concept_mode") or inferred["mode_hint"])
    subject = str(
        development.get("primary_subject") or inferred["primary_subject_hint"]
    ).strip()
    try:
        minimum = float(
            development.get("recognizable_subject_percent")
            or inferred["minimum_recognizable_subject_percent"]
        )
    except (TypeError, ValueError):
        minimum = 70 if mode == "subject_portrait" else 45
    if mode == "subject_portrait":
        minimum = max(70, minimum)
    story_scope = str(
        development.get("story_scope") or inferred["story_scope_hint"]
    )
    if story_scope not in {"visual_progression", "simple_arc", "full_narrative"}:
        story_scope = "simple_arc"
    try:
        idea_coverage = float(
            development.get("user_idea_coverage_percent")
            or inferred["minimum_user_idea_coverage_percent"]
        )
    except (TypeError, ValueError):
        idea_coverage = float(inferred["minimum_user_idea_coverage_percent"])
    return {
        **inferred,
        "mode_hint": mode,
        "story_scope_hint": story_scope,
        "minimum_user_idea_coverage_percent": min(
            100, max(0, round(idea_coverage))
        ),
        "primary_subject_hint": subject,
        "minimum_recognizable_subject_percent": min(100, max(0, round(minimum))),
        "user_intent_summary": str(development.get("user_intent_summary", "")),
        "mandatory_visual_anchors": list(
            development.get("mandatory_visual_anchors", [])
        ),
        "forbidden_detours": list(development.get("forbidden_detours", [])),
        "user_must_haves": list(development.get("user_must_haves", [])),
        "user_optional_examples": list(
            development.get("user_optional_examples", [])
        ),
        "invented_elements": list(development.get("invented_elements", [])),
        "lyric_obligations": list(development.get("lyric_obligations", [])),
    }


def _bible_intent(
    bible: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    development = state.get("development", {})
    mode = str(
        bible.get("concept_mode")
        or development.get("concept_mode")
        or "director_choice"
    )
    subject = str(
        bible.get("primary_subject") or development.get("primary_subject") or ""
    ).strip()
    try:
        minimum = float(
            bible.get("recognizable_subject_percent")
            or development.get("recognizable_subject_percent")
            or (70 if mode == "subject_portrait" else 45)
        )
    except (TypeError, ValueError):
        minimum = 70 if mode == "subject_portrait" else 45
    if mode == "subject_portrait":
        minimum = max(70, minimum)
    story_scope = str(
        bible.get("story_scope")
        or development.get("story_scope")
        or "simple_arc"
    )
    if story_scope not in {"visual_progression", "simple_arc", "full_narrative"}:
        story_scope = "simple_arc"
    try:
        idea_coverage = float(
            bible.get("user_idea_coverage_percent")
            or development.get("user_idea_coverage_percent")
            or 72
        )
    except (TypeError, ValueError):
        idea_coverage = 72
    return {
        "mode_hint": mode,
        "story_scope_hint": story_scope,
        "maximum_story_scope": story_scope,
        "minimum_user_idea_coverage_percent": min(
            100, max(0, round(idea_coverage))
        ),
        "primary_subject_hint": subject,
        "minimum_recognizable_subject_percent": min(100, max(0, round(minimum))),
        "binding_user_direction": str(state.get("settings", {}).get("vibe", "")),
        "user_intent_summary": str(bible.get("user_intent_summary", "")),
        "mandatory_visual_anchors": list(bible.get("mandatory_visual_anchors", [])),
        "forbidden_detours": list(bible.get("forbidden_detours", [])),
        "user_must_haves": list(bible.get("user_must_haves", [])),
        "user_optional_examples": list(bible.get("user_optional_examples", [])),
        "invented_elements": list(bible.get("invented_elements", [])),
    }


_STORY_SCOPE_RANK = {
    "visual_progression": 0,
    "simple_arc": 1,
    "full_narrative": 2,
}


def _story_scope_is_allowed(scope: Any, maximum: Any) -> bool:
    return (
        str(scope) in _STORY_SCOPE_RANK
        and str(maximum) in _STORY_SCOPE_RANK
        and _STORY_SCOPE_RANK[str(scope)] <= _STORY_SCOPE_RANK[str(maximum)]
    )


def _merge_unique_text(*values: Any) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, list):
            continue
        for item in value:
            text = " ".join(str(item).split()).strip()
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                merged.append(text)
    return merged


def _at_least_number(value: Any, minimum: float) -> float:
    try:
        current = float(value)
    except (TypeError, ValueError):
        current = 0
    return min(100, max(minimum, current))


def _normalize_edit_decisions(
    decisions: Any,
    slot_manifest: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    slots = {int(item["source_index"]): item for item in slot_manifest}
    by_source: dict[int, dict[str, Any]] = {}
    if isinstance(decisions, list):
        for item in decisions:
            if not isinstance(item, dict):
                continue
            try:
                source_index = int(item.get("source_index", -1))
            except (TypeError, ValueError):
                continue
            if source_index in slots:
                by_source[source_index] = deepcopy(item)

    normalized: list[dict[str, Any]] = []
    for source_index in sorted(slots):
        slot = slots[source_index]
        item = by_source.get(source_index, {})
        try:
            confidence = float(item.get("split_confidence", 0))
        except (TypeError, ValueError):
            confidence = 0
        split_value = item.get("split", False)
        split = (
            split_value.strip().casefold() in {"true", "1", "yes"}
            if isinstance(split_value, str)
            else bool(split_value)
        )
        first_beat = str(item.get("first_beat", "")).strip()
        if not first_beat:
            first_beat = str(slot.get("lyric", "")).strip() or (
                "Сохранить исходный музыкальный и визуальный бит"
            )
        second_beat = str(item.get("second_beat", "")).strip()
        if split and not second_beat:
            second_beat = "Дополнить первый бит новым ракурсом без смены действия"
        motivation = str(item.get("cut_motivation", "")).strip()
        if not motivation:
            motivation = "Сохранить один связный кадр" if not split else (
                "Разделить только ради ясной пары планов"
            )
        normalized.append(
            {
                "source_index": source_index,
                "split": split,
                "split_confidence": min(1.0, max(0.0, confidence)),
                "first_beat": first_beat,
                "second_beat": second_beat,
                "cut_motivation": motivation,
            }
        )
    return normalized


def _repair_sequence_plan(
    sequences: Any,
    expected: set[int],
    intent: dict[str, Any],
) -> list[dict[str, Any]]:
    candidates = [item for item in sequences if isinstance(item, dict)] if isinstance(
        sequences, list
    ) else []
    if _sequence_plan_covers(candidates, expected):
        return deepcopy(candidates)
    ordered = sorted(expected)
    if not ordered:
        return []

    group_count = max(1, math.ceil(len(ordered) / 7))
    base_size, remainder = divmod(len(ordered), group_count)
    groups: list[list[int]] = []
    cursor = 0
    for group_index in range(group_count):
        size = base_size + (1 if group_index < remainder else 0)
        groups.append(ordered[cursor : cursor + size])
        cursor += size

    must_haves = _merge_unique_text(intent.get("user_must_haves", []))
    subject = str(intent.get("primary_subject_hint", "")).strip() or str(
        intent.get("project_title", "project world")
    ).strip()

    def overlap(candidate: dict[str, Any], start: int, end: int) -> int:
        try:
            left = int(candidate.get("start_source_index", -1))
            right = int(candidate.get("end_source_index", -1))
        except (TypeError, ValueError):
            return 0
        return max(0, min(end, right) - max(start, left) + 1)

    repaired: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups, start=1):
        start, end = group[0], group[-1]
        template = max(
            candidates,
            key=lambda item: overlap(item, start, end),
            default={},
        )
        purpose = str(template.get("purpose", "")).strip()
        if not purpose:
            purpose = (
                must_haves[(group_index - 1) % len(must_haves)]
                if must_haves
                else f"Последовательно раскрывать {subject}"
            )
        repaired.append(
            {
                "sequence_id": f"SEQ-{group_index:02d}",
                "purpose": purpose,
                "location": str(template.get("location", "")).strip() or subject,
                "start_source_index": start,
                "end_source_index": end,
                "screen_direction": str(
                    template.get("screen_direction", "")
                ).strip()
                or "established continuous direction",
                "camera_axis": str(template.get("camera_axis", "")).strip()
                or "established sequence axis",
                "continuity_anchor": str(
                    template.get("continuity_anchor", "")
                ).strip()
                or f"{subject}, time of day and visual direction",
                "prop_progression": str(
                    template.get("prop_progression", "")
                ).strip()
                or "No independent prop quest; preserve visible state",
            }
        )
    return repaired


def _normalize_visual_bible(
    candidate: dict[str, Any],
    slot_manifest: list[dict[str, Any]],
    intent: dict[str, Any],
    anti_slop: bool,
) -> dict[str, Any]:
    result = deepcopy(candidate)
    expected = {int(item["source_index"]) for item in slot_manifest}
    result["edit_decisions"] = _normalize_edit_decisions(
        result.get("edit_decisions"),
        slot_manifest,
    )
    if anti_slop:
        result["sequences"] = _repair_sequence_plan(
            result.get("sequences"),
            expected,
            intent,
        )

    mode = str(intent.get("mode_hint", "director_choice"))
    if mode == "subject_portrait":
        result["concept_mode"] = "subject_portrait"
    story_scope = str(intent.get("story_scope_hint", "simple_arc"))
    if story_scope not in _STORY_SCOPE_RANK:
        story_scope = "simple_arc"
    result["story_scope"] = story_scope

    subject = str(intent.get("primary_subject_hint", "")).strip()
    if subject:
        result["primary_subject"] = subject
    elif not str(result.get("primary_subject", "")).strip():
        result["primary_subject"] = str(
            intent.get("project_title", "Главный визуальный предмет")
        ).strip()

    summary = str(result.get("user_intent_summary", "")).strip()
    if len(summary) < 8:
        summary = str(intent.get("user_intent_summary", "")).strip() or str(
            intent.get("binding_user_direction", "")
        ).strip()
    result["user_intent_summary"] = summary or str(result["primary_subject"])

    minimum_idea = float(intent.get("minimum_user_idea_coverage_percent", 72))
    result["user_idea_coverage_percent"] = _at_least_number(
        result.get("user_idea_coverage_percent"),
        minimum_idea,
    )
    result["recognizable_subject_percent"] = _at_least_number(
        result.get("recognizable_subject_percent"),
        float(intent.get("minimum_recognizable_subject_percent", 45)),
    )

    must_haves = _merge_unique_text(
        intent.get("user_must_haves", []),
        result.get("user_must_haves", []),
    )
    if not must_haves:
        fallback = str(intent.get("binding_user_direction", "")).strip() or str(
            result["primary_subject"]
        )
        must_haves = [fallback]
    result["user_must_haves"] = must_haves
    result["user_optional_examples"] = _merge_unique_text(
        intent.get("user_optional_examples", []),
        result.get("user_optional_examples", []),
    )
    result["invented_elements"] = _merge_unique_text(
        intent.get("invented_elements", []),
        result.get("invented_elements", []),
    )

    anchors = _merge_unique_text(
        intent.get("mandatory_visual_anchors", []),
        result.get("mandatory_visual_anchors", []),
    )
    if mode == "subject_portrait" and len(anchors) < 5:
        anchors = _merge_unique_text(
            anchors,
            [
                f"узнаваемая общая панорама {subject}",
                f"характерная архитектура {subject}",
                f"узнаваемая география {subject}",
                f"повседневная жизнь в контексте {subject}",
                f"финальный широкий образ {subject}",
            ],
        )
    result["mandatory_visual_anchors"] = anchors
    forbidden = _merge_unique_text(
        intent.get("forbidden_detours", []),
        result.get("forbidden_detours", []),
    )
    if mode == "subject_portrait" and len(forbidden) < 3:
        forbidden = _merge_unique_text(
            forbidden,
            [
                "посторонний герой с отдельной миссией",
                "сюжет о поломке или поиске реквизита",
                "несвязанное выступление или случайный транспортный квест",
            ],
        )
    result["forbidden_detours"] = forbidden

    coverage = [
        deepcopy(item)
        for item in result.get("lyric_coverage", [])
        if isinstance(item, dict)
    ]
    covered: set[int] = set()
    for item in coverage:
        valid_indices: list[int] = []
        for value in item.get("source_indices", []):
            try:
                index = int(value)
            except (TypeError, ValueError):
                continue
            if index in expected and index not in valid_indices:
                valid_indices.append(index)
                covered.add(index)
        item["source_indices"] = valid_indices
    evidence = anchors[0] if anchors else str(result["primary_subject"])
    for slot in slot_manifest:
        source_index = int(slot["source_index"])
        lyric = str(slot.get("lyric", "")).strip()
        if lyric and source_index not in covered:
            coverage.append(
                {
                    "lyric": lyric,
                    "meaning": "Точно передать прямой или эмоциональный смысл строки",
                    "visual_evidence": evidence,
                    "source_indices": [source_index],
                }
            )
    result["lyric_coverage"] = coverage

    if mode == "subject_portrait" or story_scope == "visual_progression":
        lead_terms = ("protagonist", "hero", "lead character", "героин", "герой")
        characters: list[dict[str, Any]] = []
        for value in result.get("characters", []):
            if not isinstance(value, dict):
                continue
            character = deepcopy(value)
            role = str(character.get("role", ""))
            if any(term in role.casefold() for term in lead_terms):
                character["role"] = (
                    "главный визуальный объект"
                    if subject_matches(str(character.get("name", "")), subject)
                    else "повторяющееся присутствие внутри мира пользователя"
                )
            characters.append(character)
        result["characters"] = characters
    return result


def _visual_bible_validation_issues(
    bible: dict[str, Any],
    slot_manifest: list[dict[str, Any]],
    intent: dict[str, Any],
    anti_slop: bool,
) -> list[str]:
    expected = {int(item["source_index"]) for item in slot_manifest}
    indices: list[int] = []
    for item in bible.get("edit_decisions", []):
        try:
            indices.append(int(item.get("source_index", -1)))
        except (AttributeError, TypeError, ValueError):
            indices.append(-1)
    issues: list[str] = []
    actual = set(indices)
    if actual != expected:
        issues.append(
            f"edit decisions missing {sorted(expected - actual)} and extra {sorted(actual - expected)}"
        )
    duplicates = sorted({index for index in indices if indices.count(index) > 1})
    if duplicates:
        issues.append(f"duplicate edit decisions {duplicates}")
    if anti_slop and not _sequence_plan_covers(bible.get("sequences", []), expected):
        issues.append("sequence ranges do not cover the source slots exactly")
    if anti_slop and not _visual_bible_honors_intent(bible, slot_manifest, intent):
        issues.append("binding user-intent or lyric coverage contract failed")
    return issues or ["visual bible failed an unknown validation"]


def _visual_bible_honors_intent(
    bible: dict[str, Any],
    slot_manifest: list[dict[str, Any]],
    intent: dict[str, Any],
) -> bool:
    primary_subject = str(bible.get("primary_subject", "")).strip()
    if not primary_subject:
        return False
    expected_subject = str(intent.get("primary_subject_hint", "")).strip()
    if expected_subject and not subject_matches(primary_subject, expected_subject):
        return False
    if len(str(bible.get("user_intent_summary", "")).strip()) < 8:
        return False
    story_scope = str(bible.get("story_scope", ""))
    expected_scope = str(intent.get("story_scope_hint", "simple_arc"))
    maximum_scope = str(intent.get("maximum_story_scope", expected_scope))
    if story_scope != expected_scope or not _story_scope_is_allowed(
        story_scope, maximum_scope
    ):
        return False
    try:
        if float(bible.get("user_idea_coverage_percent", 0)) < float(
            intent.get("minimum_user_idea_coverage_percent", 72)
        ):
            return False
    except (TypeError, ValueError):
        return False
    if not bible.get("user_must_haves"):
        return False
    if not isinstance(bible.get("user_optional_examples"), list):
        return False
    if not isinstance(bible.get("invented_elements"), list):
        return False
    if story_scope == "visual_progression":
        for character in bible.get("characters", []):
            if _character_is_unrelated_lead(character, primary_subject):
                return False
    lyrical_indices = {
        int(slot["source_index"])
        for slot in slot_manifest
        if str(slot.get("lyric", "")).strip()
    }
    covered: set[int] = set()
    for item in bible.get("lyric_coverage", []):
        for value in item.get("source_indices", []):
            try:
                covered.add(int(value))
            except (TypeError, ValueError):
                return False
    if not lyrical_indices.issubset(covered):
        return False
    if intent.get("mode_hint") != "subject_portrait":
        return True
    if bible.get("concept_mode") != "subject_portrait":
        return False
    minimum = float(intent.get("minimum_recognizable_subject_percent", 70))
    try:
        if float(bible.get("recognizable_subject_percent", 0)) < minimum:
            return False
    except (TypeError, ValueError):
        return False
    if len(bible.get("mandatory_visual_anchors", [])) < 5:
        return False
    if len(bible.get("forbidden_detours", [])) < 3:
        return False
    for character in bible.get("characters", []):
        if _character_is_unrelated_lead(character, primary_subject):
            return False
    return True


def _character_is_unrelated_lead(
    character: dict[str, Any],
    primary_subject: str,
) -> bool:
    role = str(character.get("role", "")).casefold()
    lead_terms = ("protagonist", "hero", "lead character", "героин", "герой")
    if not any(term in role for term in lead_terms):
        return False
    return not subject_matches(str(character.get("name", "")), primary_subject)


def _scene_batch_honors_intent(
    scenes: list[dict[str, Any]],
    slots: list[dict[str, Any]],
    intent: dict[str, Any],
) -> bool:
    by_index = {int(scene.get("index", -1)): scene for scene in scenes}
    for slot in slots:
        scene = by_index.get(int(slot["index"]))
        if scene is None:
            return False
        if str(slot.get("lyric", "")).strip() and len(
            str(scene.get("lyric_connection", "")).strip()
        ) < 8:
            return False
        if len(str(scene.get("user_intent_connection", "")).strip()) < 8:
            return False
        if len(str(scene.get("user_source_reference", "")).strip()) < 4:
            return False
    ordered = sorted(scenes, key=lambda scene: int(scene.get("index", -1)))
    valid_sources = {"explicit_user", "lyrics", "connective"}
    sources = [str(scene.get("intent_source", "")) for scene in ordered]
    if any(source not in valid_sources for source in sources):
        return False
    if any(
        left == right == "connective"
        for left, right in zip(sources, sources[1:])
    ):
        return False
    minimum_idea_coverage = float(
        intent.get("minimum_user_idea_coverage_percent", 72)
    )
    required_grounded = math.ceil(len(scenes) * minimum_idea_coverage / 100)
    if sum(source != "connective" for source in sources) < required_grounded:
        return False
    if intent.get("mode_hint") != "subject_portrait":
        return True
    minimum = float(intent.get("minimum_recognizable_subject_percent", 70))
    required = math.ceil(len(scenes) * minimum / 100)
    recognizable = [scene for scene in scenes if scene.get("recognizable_subject") is True]
    if len(recognizable) < required:
        return False
    if any(len(str(scene.get("subject_evidence", "")).strip()) < 8 for scene in recognizable):
        return False
    anchors = {
        " ".join(str(item).casefold().split())
        for item in intent.get("mandatory_visual_anchors", [])
        if str(item).strip()
    }
    for scene in recognizable:
        selected = " ".join(str(scene.get("visual_anchor", "")).casefold().split())
        if not selected or not any(
            selected == anchor or selected in anchor or anchor in selected
            for anchor in anchors
        ):
            return False
    subject = str(intent.get("primary_subject_hint", ""))
    for slot in slots:
        if not _mentions_subject(str(slot.get("lyric", "")), subject):
            continue
        scene = by_index[int(slot["index"])]
        if scene.get("recognizable_subject") is not True:
            return False
    return True


def _mentions_subject(text: str, subject: str) -> bool:
    return subject_matches(text, subject)

    # Kept below only for compatibility with older serialized prompt diagnostics.
    ignored = {"city", "город", "the", "саму", "самого", "сам"}

    def stems(value: str) -> set[str]:
        words = re.findall(r"[^\W\d_]+", value.casefold(), flags=re.UNICODE)
        return {
            word[:5] if len(word) >= 6 else word
            for word in words
            if len(word) >= 4 and word not in ignored
        }

    subject_stems = stems(subject)
    return bool(subject_stems and subject_stems.intersection(stems(text)))


def _apply_subject_locks(
    scenes: list[dict[str, Any]],
    intent: dict[str, Any],
) -> list[dict[str, Any]]:
    if intent.get("mode_hint") != "subject_portrait":
        return scenes
    subject = str(intent.get("primary_subject_hint", "")).strip()
    if not subject:
        return scenes
    for scene in scenes:
        if scene.get("recognizable_subject") is not True:
            continue
        anchor = str(scene.get("visual_anchor", "")).strip()
        evidence = str(scene.get("subject_evidence", "")).strip()
        lock = (
            f"Primary subject lock: this frame must be unmistakably {subject}. "
            f"Show the identifying anchor {anchor}. Visible evidence: {evidence}."
        )
        prompt = str(scene.get("image_prompt", "")).strip()
        if lock not in prompt:
            scene["image_prompt"] = f"{prompt} {lock}".strip()
    return scenes


def _sequence_plan_covers(
    sequences: list[dict[str, Any]],
    expected: set[int],
) -> bool:
    covered: list[int] = []
    identifiers: list[str] = []
    lengths: list[int] = []
    for sequence in sequences:
        try:
            start = int(sequence.get("start_source_index", -1))
            end = int(sequence.get("end_source_index", -1))
        except (TypeError, ValueError):
            return False
        if start < 1 or end < start:
            return False
        identifier = str(sequence.get("sequence_id", "")).strip()
        if not identifier:
            return False
        identifiers.append(identifier)
        lengths.append(end - start + 1)
        covered.extend(range(start, end + 1))
    if len(set(identifiers)) != len(identifiers):
        return False
    if set(covered) != expected or len(covered) != len(expected):
        return False
    if len(expected) >= 6:
        if any(length < 2 or length > 8 for length in lengths):
            return False
        if len(sequences) > math.ceil(len(expected) / 3):
            return False
    return True


def _continuity_manifest(scene: dict[str, Any] | None) -> dict[str, Any]:
    if not scene:
        return {}
    keys = (
        "index",
        "sequence_id",
        "location",
        "camera_axis",
        "screen_direction",
        "subject_orientation",
        "eyeline",
        "action_state_out",
        "prop_state",
        "shot_size",
    )
    return {key: scene.get(key, "") for key in keys}


def _canonical_direction(value: Any) -> str:
    text = " ".join(str(value or "").lower().replace("_", " ").split())
    if any(token in text for token in ("left to right", "left-to-right", "screen right")):
        return "left-to-right"
    if any(token in text for token in ("right to left", "right-to-left", "screen left")):
        return "right-to-left"
    if any(token in text for token in ("toward camera", "towards camera", "approaches camera")):
        return "toward-camera"
    if any(token in text for token in ("away from camera", "recedes")):
        return "away-from-camera"
    return "static" if not text or "static" in text or "stationary" in text else text[:80]


def _directional_action(scene: dict[str, Any]) -> bool:
    text = " ".join(
        str(scene.get(key, "")).lower()
        for key in ("shot_description", "action_state_in", "action_state_out", "image_prompt")
    )
    return any(
        token in text
        for token in (
            "walk",
            "run",
            "ride",
            "bicycle",
            "bike",
            "drive",
            "travel",
            "cross",
            "move across",
            "moving",
        )
    )


def _enforce_scene_continuity(
    scenes: list[dict[str, Any]],
    previous_scene: dict[str, Any] | None = None,
    slots: list[dict[str, Any]] | None = None,
    sequences: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    ordered = sorted(scenes, key=lambda item: int(item.get("index", 0)))
    slot_by_index = {
        int(slot.get("index", -1)): slot
        for slot in (slots or [])
        if int(slot.get("index", -1)) >= 0
    }
    previous = deepcopy(previous_scene) if previous_scene else None
    for scene in ordered:
        slot = slot_by_index.get(int(scene.get("index", -1)), {})
        source_index = int(slot.get("source_index", slot.get("index", -1)))
        planned_sequence = _sequence_for_source(sequences or [], source_index)
        if planned_sequence:
            for key in ("sequence_id", "location", "camera_axis", "screen_direction"):
                if planned_sequence.get(key):
                    scene[key] = planned_sequence[key]
        scene["sequence_id"] = str(scene.get("sequence_id", "")).strip() or (
            str(previous.get("sequence_id", "")) if previous else "SEQ-01"
        )
        scene["screen_direction"] = _canonical_direction(scene.get("screen_direction"))
        same_sequence = bool(
            previous
            and scene["sequence_id"] == str(previous.get("sequence_id", "")).strip()
        )
        if same_sequence and previous:
            for key in ("location", "camera_axis"):
                if previous.get(key):
                    scene[key] = previous[key]
            previous_direction = _canonical_direction(previous.get("screen_direction"))
            current_direction = _canonical_direction(scene.get("screen_direction"))
            lateral = {"left-to-right", "right-to-left"}
            if (
                previous_direction in lateral
                and _directional_action(scene)
                and current_direction != previous_direction
            ):
                scene["screen_direction"] = previous_direction
            if previous.get("action_state_out"):
                scene["action_state_in"] = previous["action_state_out"]
        scene["continuity_lock"] = _continuity_manifest(scene)
        scene["image_prompt"] = _append_continuity_lock(scene)
        previous = scene
    return ordered


def _sequence_for_source(
    sequences: list[dict[str, Any]],
    source_index: int,
) -> dict[str, Any] | None:
    for sequence in sequences:
        try:
            start = int(sequence.get("start_source_index", -1))
            end = int(sequence.get("end_source_index", -1))
        except (TypeError, ValueError):
            continue
        if start <= source_index <= end:
            return sequence
    return None


def _append_continuity_lock(scene: dict[str, Any]) -> str:
    prompt = " ".join(str(scene.get("image_prompt", "")).split()).strip()
    details = [
        f"sequence {scene.get('sequence_id', '')}",
        f"location remains {scene.get('location', '')}",
        f"camera stays on {scene.get('camera_axis', '')}",
        f"screen direction remains {scene.get('screen_direction', '')}",
        f"subject orientation is {scene.get('subject_orientation', '')}",
        f"eyeline is {scene.get('eyeline', '')}",
        f"action begins from {scene.get('action_state_in', '')}",
        f"visible prop state is {scene.get('prop_state', '')}",
    ]
    lock = ". ".join(detail for detail in details if not detail.endswith(" "))
    return f"{prompt} Continuity lock: {lock}.".strip()


def _clamp_score(value: Any, default: float = 70.0) -> float:
    try:
        return round(max(0.0, min(100.0, float(value))), 1)
    except (TypeError, ValueError):
        return default


def _motion_risk(scene: dict[str, Any], item: dict[str, Any]) -> str:
    declared = str(item.get("motion_risk", "")).strip().lower()
    complexity = str(scene.get("motion_complexity", "")).strip().lower()
    text = " ".join(
        str(value).lower()
        for value in (
            scene.get("shot_description", ""),
            scene.get("editorial_intent", ""),
            item.get("subject_motion", ""),
        )
    )
    high_tokens = (
        "finger",
        "hand",
        "latch",
        "button",
        "bicycle",
        "bike",
        "pedal",
        "sprint",
        "run",
        "jump",
        "dance",
        "embrace",
        "grapple",
        "two people",
        "crowd",
    )
    medium_tokens = ("walk", "turns", "reaches", "lifts", "picks up", "vehicle")
    if complexity == "high" or declared == "high" or any(token in text for token in high_tokens):
        return "high"
    if complexity == "medium" or declared == "medium" or any(token in text for token in medium_tokens):
        return "medium"
    return "low"


def _single_motion_clause(value: Any, fallback: str, maximum_words: int = 16) -> str:
    text = " ".join(str(value or "").replace("\n", " ").split()).strip()
    if not text:
        text = fallback
    text = re.split(
        r"[;.!?]|\bthen\b|\bfollowed by\b|\bwhile\b|\bfinally\b|\bbefore\b|\bafter\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,:-")
    words = text.split()[:maximum_words]
    clause = " ".join(words).strip()
    if not clause:
        clause = fallback
    return clause[0].upper() + clause[1:].rstrip(". ") + "."


def _safe_camera_instruction(scene: dict[str, Any], risk: str) -> tuple[str, str]:
    index = max(1, int(scene.get("index", 1)))
    bucket = ((index - 1) * 37) % 100
    direction = _canonical_direction(scene.get("screen_direction"))
    if risk == "high" or bucket < 48:
        return "locked", "The locked-off camera remains still."
    if bucket < 78:
        return "push_in", "The camera slowly pushes in."
    if bucket < 90:
        return "pull_back", "The camera slowly pulls back."
    if direction == "left-to-right":
        return "track_right", "The camera gently tracks from left to right with the subject."
    if direction == "right-to-left":
        return "track_left", "The camera gently tracks from right to left with the subject."
    return "locked", "The locked-off camera remains still."


def _apply_safe_motion_plan(scene: dict[str, Any], item: dict[str, Any]) -> None:
    source_quality = _clamp_score(item.get("source_quality"))
    risk = _motion_risk(scene, item)
    camera_profile, camera = _safe_camera_instruction(scene, risk)
    subject = _single_motion_clause(
        item.get("subject_motion"),
        "The subject makes one small natural movement",
    )
    environment = ""
    if risk == "low":
        environment = _single_motion_clause(
            item.get("environment_motion"),
            "",
            maximum_words=10,
        ) if str(item.get("environment_motion", "")).strip() else ""
    prompt_parts = [camera, subject]
    if environment:
        prompt_parts.append(environment)
    prompt_parts.append("Continuous, seamless shot.")
    fallback = bool(item.get("fallback_recommended")) or source_quality < 45
    candidate_count = 0 if fallback else 1
    scene.update(
        {
            "motion_prompt": " ".join(prompt_parts),
            "motion_risk": risk,
            "source_quality": source_quality,
            "camera_motion_profile": camera_profile,
            "video_strategy": "still_fallback" if fallback else "candidate_selection",
            "candidate_count": candidate_count,
            "qc_required": True,
        }
    )


def _valid_image_scene(scene: dict[str, Any]) -> bool:
    return bool(scene.get("image_prompt") and scene.get("shot_description"))


_STRUCTURAL_SCENE_FIELDS = {
    "index",
    "start",
    "end",
    "duration",
    "pace",
    "energy",
    "section",
    "lyric",
    "cut_reason",
    "source_index",
    "subshot",
    "editorial_intent",
    "split_motivation",
}


def _merge_scene_slots(
    scene_slots: list[dict[str, Any]],
    existing_scenes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    existing_by_identity = {
        _scene_identity(scene): scene
        for scene in existing_scenes
        if isinstance(scene, dict)
    }
    merged_slots: list[dict[str, Any]] = []
    for slot in scene_slots:
        merged = deepcopy(slot)
        existing = existing_by_identity.get(_scene_identity(slot), {})
        for key, value in existing.items():
            if key not in _STRUCTURAL_SCENE_FIELDS:
                merged[key] = deepcopy(value)
        merged_slots.append(merged)
    return merged_slots


def _scene_identity(scene: dict[str, Any]) -> tuple[int, str, float, float]:
    return (
        int(scene.get("source_index", scene.get("index", -1))),
        str(scene.get("subshot", "")),
        round(float(scene.get("start", 0)), 3),
        round(float(scene.get("end", 0)), 3),
    )


def apply_editorial_splits(
    base_scenes: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    peak_times: list[float],
    edit_dynamics: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dynamics = clamp_setting(edit_dynamics) / 100.0
    by_source = {
        int(item.get("source_index", -1)): item
        for item in decisions
        if isinstance(item, dict)
    }
    candidates: list[tuple[float, int]] = []
    for scene in base_scenes:
        source_index = int(scene["index"])
        decision = by_source.get(source_index, {})
        if bool(decision.get("split")) and float(scene.get("duration", 0)) >= 7.0:
            confidence = max(0.0, min(1.0, float(decision.get("split_confidence", 0.5))))
            candidates.append((confidence, source_index))

    split_share = 0.04 + 0.24 * dynamics
    budget = min(len(candidates), max(0, round(len(base_scenes) * split_share)))
    if candidates and dynamics >= 0.35:
        budget = max(1, budget)
    selected = {
        source_index
        for _, source_index in sorted(candidates, reverse=True)[:budget]
    }

    slots: list[dict[str, Any]] = []
    split_sources: list[int] = []
    minimum_part = 3.0 + 0.75 * (1.0 - dynamics)
    for source in base_scenes:
        source_index = int(source["index"])
        decision = by_source.get(source_index, {})
        start = float(source["start"])
        end = float(source["end"])
        if source_index not in selected or end - start < minimum_part * 2:
            slot = deepcopy(source)
            slot["source_index"] = source_index
            slot["subshot"] = ""
            slot["editorial_intent"] = str(
                decision.get("first_beat") or decision.get("cut_motivation") or ""
            ).strip()
            slots.append(slot)
            continue

        split_at = _best_split_point(start, end, peak_times, minimum_part)
        intents = (
            str(decision.get("first_beat", "")).strip(),
            str(decision.get("second_beat", "")).strip(),
        )
        for part, left, right, intent in (
            ("A", start, split_at, intents[0]),
            ("B", split_at, end, intents[1]),
        ):
            slot = deepcopy(source)
            slot.update(
                {
                    "start": round(left, 3),
                    "end": round(right, 3),
                    "duration": round(right - left, 3),
                    "pace": "fast" if right - left <= 4.25 else "medium",
                    "source_index": source_index,
                    "subshot": part,
                    "editorial_intent": intent,
                    "split_motivation": str(decision.get("cut_motivation", "")).strip(),
                    "cut_reason": "directorial_split" if part == "A" else source.get(
                        "cut_reason", "timing_balance"
                    ),
                }
            )
            slots.append(slot)
        split_sources.append(source_index)

    for index, slot in enumerate(slots, start=1):
        slot["index"] = index
    return slots, {
        "strategy": "semantic_music_edit",
        "edit_dynamics": round(dynamics * 100),
        "source_scene_count": len(base_scenes),
        "scene_count": len(slots),
        "split_count": len(split_sources),
        "split_sources": split_sources,
        "decisions": decisions,
    }


def _best_split_point(
    start: float,
    end: float,
    peak_times: list[float],
    minimum_part: float,
) -> float:
    midpoint = (start + end) / 2
    allowed = [
        float(value)
        for value in peak_times
        if start + minimum_part <= float(value) <= end - minimum_part
    ]
    if not allowed:
        return midpoint
    return min(allowed, key=lambda value: math.fabs(value - midpoint))
