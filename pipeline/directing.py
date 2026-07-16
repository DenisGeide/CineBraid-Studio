from __future__ import annotations

import re
from collections import Counter
from typing import Any

ASPECT_RATIOS = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (960, 960),
    "4:3": (1104, 832),
    "3:4": (832, 1104),
    "21:9": (1584, 672),
}
STORYBOARD_INTENT_VERSION = 4

STYLE_PROFILES: dict[str, dict[str, str]] = {
    "auto": {
        "name": "director's choice",
        "story": "Choose one coherent visual grammar from the music and story, then commit to it.",
        "image": "Use a deliberate cinematic or photographic language appropriate to the track.",
        "motion": "Let movement follow the chosen visual grammar and the emotional tempo.",
    },
    "cinematic_realism": {
        "name": "cinematic realism",
        "story": "Ground the drama in believable behavior, tactile locations, and restrained symbolism.",
        "image": "Natural skin and materials, motivated light, controlled contrast, filmic depth and lenses.",
        "motion": "Motivated dolly, pan, handheld, or locked-off movement with realistic inertia.",
    },
    "vibrant_pop": {
        "name": "vibrant pop spectacle",
        "story": "Favor bold transformations, rhythmic visual hooks, playful scale, and clean emotional beats.",
        "image": "Saturated but separated colors, graphic silhouettes, fashion-editorial light, crisp geometry.",
        "motion": "Precise energetic moves, rhythmic reveals, parallax, and clean performance gestures.",
    },
    "animation": {
        "name": "stylized animated film",
        "story": "Use visual metaphor and designed transitions while preserving character and world rules.",
        "image": "Authored animation design, readable silhouettes, expressive staging, consistent materials.",
        "motion": "Clear arcs, anticipation and follow-through, controlled secondary animation, no morphing.",
    },
    "neo_noir": {
        "name": "neo-noir",
        "story": "Build tension through withheld information, moral pressure, visual clues, and reversals.",
        "image": "Low-key motivated light, negative space, reflections, practical color contrast, deep shadows.",
        "motion": "Measured tracking, surveillance-like holds, slow reveals, and decisive motivated reframes.",
    },
    "dreamlike": {
        "name": "poetic dream logic",
        "story": "Connect surreal changes through emotion, recurring motifs, and clear visual cause and effect.",
        "image": "Elegant surrealism, tactile impossible details, layered depth, coherent light and perspective.",
        "motion": "Floating but physically legible movement, match transformations, controlled temporal shifts.",
    },
    "documentary": {
        "name": "observational documentary",
        "story": "Find drama in authentic decisions, environment, behavior, and accumulated human detail.",
        "image": "Available or motivated light, honest texture, observational framing, restrained grading.",
        "motion": "Patient handheld or locked observation, small reframes, natural subject-led movement.",
    },
    "retro_film": {
        "name": "analog period film",
        "story": "Use era-specific behavior, objects, and social detail with a strong beginning-to-end motif.",
        "image": "Period lenses and lighting, subtle grain, practical production design, disciplined palette.",
        "motion": "Classical dolly, crane, tripod, and restrained zoom language appropriate to the era.",
    },
}


NARRATIVE_RULES = """
DIRECTOR CONTRACT
- Choose the narrative form from the user's actual intent. Never force a fictional protagonist,
  mission, obstacle, accident, repair, vehicle, performance, or prop-driven quest into a portrait,
  anthem, place study, documentary observation, or other subject-led clip.
- In story mode, give the protagonist a concrete want, an obstacle, escalating choices, and a visible
  change. Use story mode only when the user or lyrics genuinely ask for a character story.
- In subject-portrait mode, the named place, person, community, object, or idea is the protagonist.
  Progress through scale, geography, time, detail, contrast, people, memory, and emotional intensity;
  no artificial crisis is required.
- Treat the user's described images, actions, places, and motifs as the material of the clip. Directing
  may arrange, connect, vary, and intensify that material, but may not replace it with a new premise.
- Words introduced as examples (for example, "например", "допустим", or "к примеру") are options,
  not mandatory beats, unless the user explicitly marks them as required.
- Establish a governing question or visual promise early; every sequence must add new information,
  perspective, place, time, scale, or emotion about the primary subject.
- Plant visual setups before their payoffs. Do not introduce a solution or major motif only at the end.
- Build clear cause and effect between neighboring scenes; avoid interchangeable mood montage.
- End by answering the governing question or completing the opening visual promise.
- Preserve identity, geography, screen direction, time of day, props, wardrobe, and action continuity.
""".strip()


_LITERAL_SUBJECT_PATTERNS = (
    re.compile(
        r"(?i:(?:показать|покажи|показывать|посвятить|увидеть|снять))\s+"
        r"(?i:(?:именно\s+)?(?:сам(?:у|ого|о|их)?\s+)?(?:город\s+)?)"
        r"(?:[а-яё][\wё-]*\s+){0,4}([А-ЯЁA-Z][\wЁё-]{2,})",
    ),
    re.compile(
        r"(?i:(?:клип|видео|песня|ролик|история|сюжет))\s+"
        r"(?i:(?:именно\s+)?про\s+(?:город\s+)?)"
        r"(?:[а-яё][\wё-]*\s+){0,4}([А-ЯЁA-Z][\wЁё-]{2,})",
    ),
    re.compile(
        r"(?i:(?:show|depict|feature|celebrate))\s+"
        r"(?i:(?:the\s+)?(?:city\s+of\s+)?)"
        r"(?:[a-z][\w-]*\s+){0,4}([A-Z][\w-]{2,}(?:\s+[A-Z][\w-]{2,})?)",
    ),
)

STORY_MODES = {"auto", "visual", "simple", "full"}
_FULL_STORY_PATTERN = re.compile(
    r"(?:полноценн\w*\s+сюжет|конфликт\w*|развязк\w*|кульминац\w*|"
    r"твист\w*|сюжетн\w*\s+поворот\w*|препятств\w*|мисси\w*|"
    r"главн\w*\s+геро\w*|protagonist|conflict|climax|twist|mission)",
    re.IGNORECASE,
)
_SIMPLE_STORY_PATTERN = re.compile(
    r"(?:хочу\s+(?:сюжет|истори)|придумай\s+(?:сюжет|истори)|история\s+о|"
    r"прост\w*\s+(?:сюжет|истори)|simple\s+story|story\s+about)",
    re.IGNORECASE,
)


def _story_scope(settings: dict[str, Any], directive: str, subject: str) -> dict[str, Any]:
    requested = str(settings.get("story_mode", "auto")).strip().lower()
    if requested not in STORY_MODES:
        requested = "auto"
    full_markers = {match.casefold() for match in _FULL_STORY_PATTERN.findall(directive)}
    explicit_full = bool(
        re.search(r"полноценн\w*\s+сюжет|full\s+(?:story|narrative)", directive, re.I)
        or len(full_markers) >= 2
    )
    explicit_simple = bool(_SIMPLE_STORY_PATTERN.search(directive))

    if requested == "visual":
        hint, ceiling = "visual_progression", "visual_progression"
    elif requested == "simple":
        hint, ceiling = "simple_arc", "simple_arc"
    elif requested == "full":
        hint, ceiling = "full_narrative", "full_narrative"
    elif explicit_full:
        hint, ceiling = "full_narrative", "full_narrative"
    elif explicit_simple:
        hint, ceiling = "simple_arc", "simple_arc"
    elif subject:
        hint, ceiling = "visual_progression", "simple_arc"
    else:
        hint, ceiling = "director_choice", "simple_arc"

    minimum_coverage = {
        "visual_progression": 80,
        "simple_arc": 72,
        "full_narrative": 65,
        "director_choice": 72,
    }[hint]
    return {
        "story_mode_requested": requested,
        "story_scope_hint": hint,
        "maximum_story_scope": ceiling,
        "minimum_user_idea_coverage_percent": minimum_coverage,
        "invention_budget_percent": 100 - minimum_coverage,
        "explicit_narrative_requested": explicit_full or explicit_simple,
    }


def infer_director_intent(
    settings: dict[str, Any],
    title: str,
    user_brief: str,
    lyrics: str,
) -> dict[str, Any]:
    vibe = " ".join(str(settings.get("vibe", "")).split())[:3000]
    directive = "\n".join(item for item in (user_brief.strip(), vibe) if item)
    subject = ""
    for pattern in _LITERAL_SUBJECT_PATTERNS:
        match = pattern.search(directive)
        if match:
            subject = " ".join(match.group(1).split()).strip(" .,!?;:")
            break
    if subject and " " not in subject:
        stem = subject.casefold()[:5] if len(subject) >= 6 else subject.casefold()
        variants = [
            word
            for word in re.findall(r"[^\W\d_]+", f"{title}\n{directive}\n{lyrics}")
            if word.casefold().startswith(stem)
        ]
        if variants:
            counts = Counter(word.casefold() for word in variants)

            def variant_score(word: str) -> tuple[int, int, int]:
                lowered = word.casefold()
                grammatical_score = 0
                if lowered.endswith(("а", "я")):
                    grammatical_score += 3
                if lowered.endswith(("у", "ю", "ой", "ей", "ом", "ем")):
                    grammatical_score -= 2
                return counts[lowered], grammatical_score, -len(word)

            subject = max(variants, key=variant_score)
    mode = "subject_portrait" if subject else "director_choice"
    story = _story_scope(settings, directive, subject)
    return {
        "mode_hint": mode,
        "primary_subject_hint": subject,
        "minimum_recognizable_subject_percent": 70 if subject else 45,
        "binding_user_direction": directive[:5000],
        "project_title": title.strip(),
        "has_lyrics": bool(lyrics.strip()),
        **story,
    }


def subject_matches(text: str, subject: str) -> bool:
    ignored = {"city", "the", "сам", "сама", "само", "саму", "самого", "город"}

    def stems(value: str) -> set[str]:
        words = re.findall(r"[^\W\d_]+", value.casefold(), flags=re.UNICODE)
        return {
            word[:5] if len(word) >= 6 else word
            for word in words
            if len(word) >= 4 and word not in ignored
        }

    subject_stems = stems(subject)
    return bool(subject_stems and subject_stems.intersection(stems(text)))


def intent_contract_text(intent: dict[str, Any]) -> str:
    subject = str(intent.get("primary_subject_hint", "")).strip()
    mode = str(intent.get("mode_hint", "director_choice"))
    minimum = int(intent.get("minimum_recognizable_subject_percent", 45))
    story_hint = str(intent.get("story_scope_hint", "director_choice"))
    story_ceiling = str(intent.get("maximum_story_scope", "simple_arc"))
    idea_coverage = int(intent.get("minimum_user_idea_coverage_percent", 72))
    forced = (
        f"The user explicitly asked to show {subject}. Use subject_portrait mode. "
        f"At least {minimum}% of scenes must contain concrete, recognizable visual evidence of "
        f"{subject}; generic people, props, interiors, roads, or mood do not count by themselves."
        if subject
        else "Choose the form that most literally serves the user direction and lyrics."
    )
    return f"""
BINDING USER-INTENT CONTRACT
- Authority order is: explicit user brief and song vibe, then literal lyrics, then music structure,
  then style preferences. Lower-priority craft rules may never replace a higher-priority subject.
- Treat direct phrases such as "show", "must", "the main idea", and named lyric subjects as
  instructions, not loose inspiration.
- Parse spoken filler away without weakening meaning. Treat ideas introduced by "например",
  "допустим", "к примеру", "for example", or "maybe" as optional examples unless the user also
  says they are mandatory.
- {forced}
- Story scope hint: {story_hint}. Maximum permitted story scope: {story_ceiling}. At least
  {idea_coverage}% of the concept and scene beats must come directly from the user's description or
  lyrics. Director inventions may connect or heighten those beats, never replace the premise.
- visual_progression means evolving images, scale, places, daily life, motifs, light and emotion with
  no required hero, mission, conflict or denouement. simple_arc allows one readable motif or action to
  evolve. full_narrative is allowed only when the user asks for it.
- Mode hint: {mode}. A subject portrait may have recurring ordinary people, but it must not invent a
  named lead, mission, MacGuffin, breakdown, repair, race, DJ set, or unrelated subplot unless the
  user explicitly requested it.
- Map every lyrical section to visible evidence. Repeated choruses need fresh views of the same core
  subject, not a detour to a different story.
- A subject portrait may include ordinary life, animals, human details and atmospheric inserts when
  they clearly belong to the requested world; not every frame must be a landmark postcard.
- State the primary subject, mandatory visual anchors, forbidden detours, and measurable coverage in
  the structured response. A beautiful shot that does not serve the user intent is a failed shot.
""".strip()


PHOTOGRAPHY_RULES = """
IMAGE CONTRACT
- Choose one dominant subject and one readable emotional action per frame.
- Use foreground, subject plane, and background to create depth; keep silhouettes and eyelines legible.
- Apply thirds, centered symmetry, leading lines, frames-within-frames, or negative space only when motivated.
- Respect headroom, look room, screen direction, perspective, lens behavior, and believable scale.
- Use motivated key light, controlled fill, separation, practicals, and intentional color contrast.
- Adjacent shots must differ meaningfully in size, angle, height, lens, or composition unless repetition is the point.
- Preserve the 180-degree line and change camera angle by at least 30 degrees across conventional cuts.
""".strip()


EDITING_RULES = """
EDITING CONTRACT
- Cut first for story, emotion, and new information; use musical rhythm to refine the exact frame.
- Vary shot length deliberately. Hold a strong performance or reveal, then use shorter inserts, reactions,
  and action phases only when they create clear cause and effect. Never force every source clip to eight seconds.
- In continuous space, preserve screen direction, eyelines, the 180-degree line, action phase, and useful
  30-degree changes. Avoid accidental jump cuts and repeated neighboring shot scales.
- Prefer motivated hard cuts, cuts on action, eyeline cuts, match cuts, and sound-led bridges. Use dissolves,
  flashes, fades, speed changes, or other visible effects only when light, time, memory, motion, or music earns them.
- Alternate orientation, development, escalation, release, and visual punctuation so the sequence breathes.
  Do not cut on every beat, repeat decorative coverage, or let an effect replace narrative progression.
- Give every shot a readable entrance and an edit-friendly exit. The last image must resolve the opening image.
""".strip()


MOTION_RULES = """
MOTION CONTRACT
- Use one primary motivated camera move; never stack contradictory moves or speed changes.
- Describe a clear start state, subject action, restrained secondary motion, and an edit-friendly end state.
- Keep inertia, weight, anatomy, architecture, faces, wardrobe, light direction, and perspective stable.
- Match motion intensity to shot duration and music; reserve fast moves for readable actions and accents.
- Favor reveal, pursuit, reaction, emphasis, or transition. Movement without narrative purpose stays locked off.
""".strip()


def clamp_setting(value: Any, default: int = 55) -> int:
    try:
        return max(0, min(100, int(value)))
    except (TypeError, ValueError):
        return default


def style_profile(value: Any) -> dict[str, str]:
    key = str(value or "auto").strip()
    if key in STYLE_PROFILES:
        return {"key": key, **STYLE_PROFILES[key]}
    custom = key[:80] or "director's choice"
    return {
        "key": "custom",
        "name": custom,
        "story": f"Interpret the requested style '{custom}' as one coherent dramatic grammar.",
        "image": f"Render the project consistently in the requested style '{custom}'.",
        "motion": f"Keep all movement compatible with the requested style '{custom}'.",
    }


def creative_brief(settings: dict[str, Any]) -> str:
    profile = style_profile(settings.get("style"))
    variation = clamp_setting(settings.get("variation"))
    dynamics = clamp_setting(settings.get("edit_dynamics"))
    vibe = " ".join(str(settings.get("vibe", "")).split())[:3000]
    story_mode = str(settings.get("story_mode", "auto")).strip().lower()
    story_direction = {
        "visual": "Use visual progression only; do not invent a conventional plot.",
        "simple": "Use one simple readable arc built from the user's own images and motifs.",
        "full": "A complete narrative is allowed, but its premise and major beats must remain user-led.",
        "auto": "Infer the lightest story structure that fully expresses the user's description.",
    }.get(story_mode, "Infer the lightest story structure that fully expresses the user's description.")
    variation_note = (
        "restrained and classical; prioritize continuity over novelty"
        if variation < 35
        else "bold but coherent; seek surprising images without breaking continuity"
        if variation > 70
        else "balanced; vary visual ideas while keeping a strong recurring grammar"
    )
    dynamics_note = (
        "patient; hold strong frames and split only for essential cause-and-effect"
        if dynamics < 35
        else "energetic; use more short setups, reactions, details, and motivated cut points"
        if dynamics > 70
        else "balanced; alternate sustained shots with selective short visual pairs"
    )
    vibe_direction = (
        f"""USER SONG VIBE (highest emotional priority): {vibe}
Apply this directly to story attitude, emotional temperature, time of day, weather, palette, light,
contrast, performance energy and ending. Do not drift darker, gloomier, colder or more nocturnal than
the user requested. If the style profile conflicts with the vibe, the vibe controls mood and color;
the style profile controls craft, lenses, texture and staging."""
        if vibe
        else """SONG VIBE: infer it from the music and lyrics, but do not default to gloom, darkness,
night, rain or desaturation unless the track clearly supports that choice."""
    )
    anti_slop = bool(settings.get("anti_slop", True))
    quality_direction = (
        """ANTI-SLOP MODE (binding): build sequences instead of unrelated spectacle. Preserve screen
direction, camera axis, eyelines, action and prop state across neighboring shots. Prefer one readable
action per frame, restrained coverage and shots that can be animated with one simple physical motion.
Complex hands, locomotion and multi-person interaction require conservative staging and fallback coverage."""
        if anti_slop
        else "EXPERIMENTAL MODE: freer visual and motion variation is allowed."
    )
    return f"""
{vibe_direction}
{quality_direction}
STYLE: {profile['name']}
Story scope control: {story_mode}. {story_direction}
Story direction: {profile['story']}
Image direction: {profile['image']}
Motion direction: {profile['motion']}
Visual variation {variation}/100: {variation_note}.
Editing dynamics {dynamics}/100: {dynamics_note}.
Frame format: {settings.get('aspect_ratio', '16:9')}.
""".strip()


def output_dimensions(aspect_ratio: str, fallback: tuple[int, int]) -> tuple[int, int]:
    return ASPECT_RATIOS.get(aspect_ratio, fallback)
