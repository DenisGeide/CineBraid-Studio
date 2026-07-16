from __future__ import annotations

import json
from typing import Any, Callable

from .config import PipelineConfig
from .directing import (
    EDITING_RULES,
    NARRATIVE_RULES,
    creative_brief,
    infer_director_intent,
    intent_contract_text,
    subject_matches,
)
from .llm import QualityLLM, StructuredGenerationError, object_schema
from .state import ProjectStore

STRING = {"type": "string"}
NUMBER = {"type": "number"}
DEVELOPMENT_INTENT_VERSION = 3

MUSIC_BEAT_SCHEMA = object_schema(
    {
        "start": NUMBER,
        "end": NUMBER,
        "section": STRING,
        "dramatic_purpose": STRING,
        "visual_action": STRING,
        "editing_rhythm": STRING,
    }
)

LYRIC_OBLIGATION_SCHEMA = object_schema(
    {
        "lyric": STRING,
        "meaning": STRING,
        "visual_evidence": STRING,
        "start": NUMBER,
        "end": NUMBER,
    }
)

TREATMENT_SCHEMA = object_schema(
    {
        "concept_mode": {
            "type": "string",
            "enum": [
                "subject_portrait",
                "narrative_story",
                "performance",
                "documentary",
                "abstract",
            ],
        },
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
        "lyric_obligations": {"type": "array", "items": LYRIC_OBLIGATION_SCHEMA},
        "logline": STRING,
        "dramatic_question": STRING,
        "core_idea": STRING,
        "full_treatment": STRING,
        "dramaturgy": STRING,
        "turning_points": {"type": "array", "items": STRING},
        "setup_payoffs": {
            "type": "array",
            "items": object_schema({"setup": STRING, "payoff": STRING}),
        },
        "ending_payoff": STRING,
        "characters_and_world": STRING,
        "visual_language": STRING,
        "camera_and_editing": STRING,
        "color_and_light": STRING,
        "continuity_rules": {"type": "array", "items": STRING},
        "music_sync": {"type": "array", "items": MUSIC_BEAT_SCHEMA},
    }
)


class DevelopmentService:
    def __init__(
        self,
        config: PipelineConfig,
        store: ProjectStore,
        project_id: str,
        logger: Callable[[str], None],
    ) -> None:
        self.store = store
        self.project_id = project_id
        self.paths = store.paths(project_id)
        self.logger = logger
        self.llm = QualityLLM(
            config,
            self.paths.root,
            logger,
            timeout_minutes=float(config.get("concept_timeout_minutes", 6)),
            reasoning_effort=str(config.get("concept_reasoning_effort", "medium")),
            fallback_to_ollama=False,
        )

    def create_treatment(
        self,
        analysis: dict[str, Any],
        lyrics: str,
        stop: Callable[[], None],
    ) -> str:
        state = self.store.load(self.project_id)
        brief_path = self.paths.root / state["inputs"]["brief"]
        existing = brief_path.read_text(encoding="utf-8").strip()
        previous = state.get("development", {})
        looks_generated = bool(previous.get("generated")) and not bool(
            previous.get("reviewed")
        )
        intent = infer_director_intent(
            state.get("settings", {}),
            state.get("title", ""),
            "" if looks_generated else existing,
            lyrics,
        )
        if existing and not looks_generated:
            self._save(
                existing,
                {
                    "generated": False,
                    "reviewed": True,
                    "concept_mode": intent["mode_hint"],
                    "primary_subject": intent["primary_subject_hint"],
                    "user_intent_summary": intent["binding_user_direction"],
                    "story_scope": _normalized_story_scope(intent),
                    "user_must_haves": [intent["binding_user_direction"]]
                    if intent["binding_user_direction"]
                    else [],
                    "user_optional_examples": [],
                    "invented_elements": [],
                    "user_idea_coverage_percent": intent[
                        "minimum_user_idea_coverage_percent"
                    ],
                    "recognizable_subject_percent": intent[
                        "minimum_recognizable_subject_percent"
                    ],
                },
            )
            return existing

        stop()
        slots = [
            {
                "index": item["index"],
                "start": item["start"],
                "end": item["end"],
                "duration": item["duration"],
                "energy": item.get("energy", 0),
                "transition_strength": item.get("transition_strength", 0),
                "lyric": item.get("lyric", ""),
            }
            for item in analysis.get("scenes", [])
        ]
        intent_rules = intent_contract_text(intent)
        prompt = _build_treatment_prompt(state, analysis, slots, lyrics, intent, intent_rules)
        result: dict[str, Any] | None = None
        last_error: Exception | None = None
        for _attempt in range(2):
            candidate = self.llm.generate_json(
                prompt,
                TREATMENT_SCHEMA,
                check_cancel=stop,
            )
            _normalize_treatment_intent(candidate, intent)
            if _treatment_honors_intent(candidate, intent, bool(lyrics.strip())):
                result = candidate
                break
            last_error = StructuredGenerationError(
                "director concept did not preserve the binding user intent"
            )
            prompt += (
                "\nCORRECTION: The previous concept drifted from the binding user intent. "
                "Remove invented protagonists and prop-driven quests, restore the literal primary "
                "subject, obey the maximum story scope, label optional examples correctly, meet the "
                "minimum user-idea coverage, provide concrete anchors and cover every lyrical section."
            )
        if result is None:
            raise StructuredGenerationError(f"Could not ground director concept: {last_error}")
        stop()
        treatment = render_treatment(result)
        (self.paths.source / "director-treatment.md").write_text(
            treatment,
            encoding="utf-8",
        )
        self._save(treatment, {**result, "generated": True})
        return treatment

    def _save(self, treatment: str, values: dict[str, Any]) -> None:
        def mutate(state: dict[str, Any]) -> None:
            transcription = state.get("development", {}).get("transcription", {})
            state["development"] = {
                **values,
                "intent_contract_version": DEVELOPMENT_INTENT_VERSION,
                "status": "ready",
                "treatment_text": treatment,
                "transcription": transcription,
            }

        self.store.update(self.project_id, mutate)


def _normalize_treatment_intent(
    result: dict[str, Any],
    intent: dict[str, Any],
) -> None:
    result["story_scope"] = _normalized_story_scope(intent)
    minimum_idea_coverage = float(
        intent.get("minimum_user_idea_coverage_percent", 72)
    )
    try:
        current_idea_coverage = float(result.get("user_idea_coverage_percent", 0))
    except (TypeError, ValueError):
        current_idea_coverage = 0
    result["user_idea_coverage_percent"] = max(
        minimum_idea_coverage,
        current_idea_coverage,
    )
    if intent.get("mode_hint") != "subject_portrait":
        return
    result["concept_mode"] = "subject_portrait"
    if subject := str(intent.get("primary_subject_hint", "")).strip():
        result["primary_subject"] = subject
    minimum = float(intent.get("minimum_recognizable_subject_percent", 70))
    try:
        current = float(result.get("recognizable_subject_percent", 0))
    except (TypeError, ValueError):
        current = 0
    result["recognizable_subject_percent"] = max(minimum, current)


def _normalized_story_scope(intent: dict[str, Any]) -> str:
    hint = str(intent.get("story_scope_hint", "simple_arc"))
    if hint in {"visual_progression", "simple_arc", "full_narrative"}:
        return hint
    return "simple_arc"


def _build_treatment_prompt(
    state: dict[str, Any],
    analysis: dict[str, Any],
    slots: list[dict[str, Any]],
    lyrics: str,
    intent: dict[str, Any],
    intent_rules: str,
) -> str:
    project_data = {
        "title": state.get("title", ""),
        "duration": analysis.get("duration"),
        "bpm": analysis.get("bpm"),
        "aspect_ratio": state.get("settings", {}).get("aspect_ratio", "16:9"),
        "style": state.get("settings", {}).get("style", "cinematic realism"),
    }
    return f"""
You are the lead director and editor of a premium music video. Return the structured fields in
Russian. Build a practical director treatment that can be converted directly into still-image and
image-to-video prompts. The user's explicit idea, song vibe, and literal lyrics are binding source
requirements, not optional inspiration.

{intent_rules}

FORM AND STORY RULES
- The user's brief is the premise. First extract its must-have images, actions, places, emotional
  promises and repeated motifs. Build outward from those items; do not merely preserve their mood.
- Items introduced as examples (например, допустим, к примеру, for example, maybe) belong in
  user_optional_examples unless the user explicitly says they are required. They may be used when
  useful, but may not crowd out the actual request.
- Select the form that serves the input. Do not force a conventional hero plot into a place portrait,
  anthem, documentary observation, performance, or abstract concept.
- When mode_hint is subject_portrait, concept_mode must be subject_portrait and the named subject is
  the protagonist. Progress through sustained sequences that reveal geography, scale, daily life,
  architecture, history, detail, people-in-context, time, and emotional intensity.
- Do not invent a named lead, job, mission, recorder, bicycle, vehicle failure, repair, race, DJ set,
  performance, or prop-driven subplot unless the user or lyrics explicitly require it.
- Preserve neighboring geography, time, light, screen direction, wardrobe, props, and action state.
  A sequence should normally remain in one place for 3-7 shots instead of jumping universes.
- End with the clearest fulfillment of the opening visual promise. A portrait needs accumulation and
  resolution, not an artificial accident or crisis.
- visual_progression develops the user's subject through images, place, scale, ordinary life, light,
  detail and emotion; it does not need a hero, conflict, quest or denouement.
- simple_arc permits one easy-to-read evolution of a user-provided motif or action. Keep it cheap to
  generate and understandable in isolated stills and short image-to-video shots.
- full_narrative permits conventional character dramaturgy only when the deterministic intent allows
  it. Even then, its premise and major beats must come from the user rather than a director template.

MEASURABLE OUTPUT RULES
- primary_subject must be the literal subject the viewer should recognize without a caption.
- user_intent_summary must faithfully restate the user's direction without adding a substitute plot.
- story_scope must equal the deterministic story_scope_hint. Never exceed maximum_story_scope.
- user_must_haves lists literal requirements from the brief and lyrics. user_optional_examples lists
  suggestions marked as examples. invented_elements lists every substantive director addition; each
  addition must only connect, vary or intensify a must-have.
- user_idea_coverage_percent must meet the deterministic minimum. It measures major concept and scene
  beats grounded directly in user_must_haves or lyrics, not merely sharing a similar mood.
- mandatory_visual_anchors must contain at least five concrete, filmable, recognizable anchors.
- forbidden_detours must contain at least three concrete deviations that would break this project.
- recognizable_subject_percent must meet or exceed the deterministic minimum.
- lyric_obligations must cover every non-empty lyrical time slot. Each obligation needs the lyric's
  faithful meaning, concrete visible evidence, and real start/end seconds.
- full_treatment length follows story_scope: 250-450 words for visual_progression, 350-600 for
  simple_arc, and 600-900 for full_narrative. It is a practical progression, not screenplay padding.
  For visual_progression, dramatic_question means the opening visual promise and ending_payoff means
  its clearest fulfillment; no artificial conflict is required.
- Do not use celebrities, protected fictional characters, logos, readable signage, or propaganda.

{NARRATIVE_RULES}

{EDITING_RULES}

DETERMINISTIC INTENT:
{json.dumps(intent, ensure_ascii=False)}

CREATIVE PROFILE:
{creative_brief(state.get('settings', {}))}

PROJECT DATA:
{json.dumps(project_data, ensure_ascii=False)}

LYRICS WITH TIMECODES:
{lyrics[:30000] or '(instrumental or no reliable transcription)'}

MUSICAL SLOTS:
{json.dumps(slots, ensure_ascii=False)}
""".strip()


def _treatment_honors_intent(
    result: dict[str, Any],
    intent: dict[str, Any],
    has_lyrics: bool,
) -> bool:
    primary_subject = str(result.get("primary_subject", "")).strip()
    if not primary_subject:
        return False
    expected_subject = str(intent.get("primary_subject_hint", "")).strip()
    if expected_subject and not subject_matches(primary_subject, expected_subject):
        return False
    if len(str(result.get("user_intent_summary", "")).strip()) < 8:
        return False
    expected_scope = _normalized_story_scope(intent)
    if result.get("story_scope") != expected_scope:
        return False
    minimum_idea_coverage = float(
        intent.get("minimum_user_idea_coverage_percent", 72)
    )
    try:
        if float(result.get("user_idea_coverage_percent", 0)) < minimum_idea_coverage:
            return False
    except (TypeError, ValueError):
        return False
    if not result.get("user_must_haves"):
        return False
    if not isinstance(result.get("user_optional_examples"), list):
        return False
    if not isinstance(result.get("invented_elements"), list):
        return False
    if intent.get("mode_hint") == "subject_portrait":
        if result.get("concept_mode") != "subject_portrait":
            return False
        minimum = float(intent.get("minimum_recognizable_subject_percent", 70))
        try:
            if float(result.get("recognizable_subject_percent", 0)) < minimum:
                return False
        except (TypeError, ValueError):
            return False
        if len(result.get("mandatory_visual_anchors", [])) < 5:
            return False
        if len(result.get("forbidden_detours", [])) < 3:
            return False
    if has_lyrics and not result.get("lyric_obligations"):
        return False
    return True


def render_treatment(value: dict[str, Any]) -> str:
    sections = [
        ("Режим концепции", value.get("concept_mode", "")),
        ("Масштаб сюжета", value.get("story_scope", "")),
        ("Главный объект", value.get("primary_subject", "")),
        ("Обязательный замысел пользователя", value.get("user_intent_summary", "")),
        ("Логлайн", value.get("logline", "")),
        ("Драматический вопрос", value.get("dramatic_question", "")),
        ("Главная идея", value.get("core_idea", "")),
        ("Полный сценарный тритмент", value.get("full_treatment", "")),
        ("Драматургия", value.get("dramaturgy", "")),
        ("Герои и мир", value.get("characters_and_world", "")),
        ("Визуальный язык", value.get("visual_language", "")),
        ("Камера и монтаж", value.get("camera_and_editing", "")),
        ("Цвет и свет", value.get("color_and_light", "")),
        ("Финальный payoff", value.get("ending_payoff", "")),
    ]
    lines: list[str] = []
    for title, content in sections:
        lines.extend((f"## {title}", str(content).strip(), ""))
    coverage = value.get("recognizable_subject_percent")
    if coverage is not None:
        lines.extend(("## Узнаваемость главного объекта", f"{coverage}% кадров", ""))
    idea_coverage = value.get("user_idea_coverage_percent")
    if idea_coverage is not None:
        lines.extend(
            (
                "## Доля замысла пользователя",
                f"{idea_coverage}% основных решений",
                "",
            )
        )
    lines.append("## Обязательные элементы из запроса")
    lines.extend(f"- {str(item).strip()}" for item in value.get("user_must_haves", []))
    lines.extend(("", "## Необязательные примеры пользователя"))
    lines.extend(
        f"- {str(item).strip()}" for item in value.get("user_optional_examples", [])
    )
    lines.extend(("", "## Добавления режиссёра"))
    lines.extend(f"- {str(item).strip()}" for item in value.get("invented_elements", []))
    lines.append("")
    lines.append("## Обязательные визуальные якоря")
    lines.extend(
        f"- {str(item).strip()}" for item in value.get("mandatory_visual_anchors", [])
    )
    lines.extend(("", "## Запрещённые смысловые отклонения"))
    lines.extend(f"- {str(item).strip()}" for item in value.get("forbidden_detours", []))
    lines.extend(("", "## Связь текста песни с изображением"))
    for item in value.get("lyric_obligations", []):
        start = _clock(float(item.get("start", 0)))
        end = _clock(float(item.get("end", 0)))
        lines.append(
            f"- **{start}-{end} | {str(item.get('lyric', '')).strip()}**: "
            f"{str(item.get('meaning', '')).strip()} "
            f"В кадре: {str(item.get('visual_evidence', '')).strip()}"
        )
    lines.append("## Поворотные точки")
    lines.extend(f"- {str(item).strip()}" for item in value.get("turning_points", []))
    lines.extend(("", "## Setup и payoff"))
    for item in value.get("setup_payoffs", []):
        lines.append(
            f"- **Setup:** {str(item.get('setup', '')).strip()} "
            f"**Payoff:** {str(item.get('payoff', '')).strip()}"
        )
    lines.extend(("", "## Правила непрерывности"))
    lines.extend(f"- {str(item).strip()}" for item in value.get("continuity_rules", []))
    lines.extend(("", "## Синхронизация с музыкой"))
    for beat in value.get("music_sync", []):
        start = _clock(float(beat.get("start", 0)))
        end = _clock(float(beat.get("end", 0)))
        lines.append(
            f"- **{start}-{end} | {beat.get('section', '')}**: "
            f"{beat.get('dramatic_purpose', '')} {beat.get('visual_action', '')} "
            f"Монтаж: {beat.get('editing_rhythm', '')}"
        )
    return "\n".join(lines).strip() + "\n"


def _clock(seconds: float) -> str:
    value = max(0.0, seconds)
    return f"{int(value // 60):02d}:{value % 60:05.2f}"
