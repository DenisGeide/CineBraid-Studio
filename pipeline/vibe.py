from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .audio import decode_audio

_MAJOR_PROFILE = np.asarray(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float32,
)
_MINOR_PROFILE = np.asarray(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float32,
)
_FILLER_PATTERN = re.compile(
    r"(?iu)(?<!\w)(?:ээ+|эм+|мм+|ну|вот|типа|короче|как\s+бы|в\s+общем|"
    r"значит|собственно|блин|бля(?:дь)?|сука)(?!\w)[,\s]*"
)


_PRESETS: dict[str, list[dict[str, str]]] = {
    "sunny": [
        {
            "key": "sunny_free",
            "label": "Солнечный и свободный",
            "icon": "sun",
            "text": (
                "Жизнерадостный, солнечный и свободный вайб. Тёплый дневной свет, "
                "чистые живые цвета, воздух, движение вперёд и искренняя лёгкость. "
                "Не уходить в мрачные ночные сцены, тяжёлую драму и грязный серый цвет."
            ),
        },
        {
            "key": "color_drive",
            "label": "Красочный драйв",
            "icon": "sparkles",
            "text": (
                "Энергичный и красочный поп-вайб: смелые, но чистые цвета, ритмичные "
                "перемещения, ощущение праздника и визуальные сюрпризы. Свет яркий и "
                "выразительный, настроение уверенное и позитивное."
            ),
        },
        {
            "key": "warm_memory",
            "label": "Тёплая ностальгия",
            "icon": "sunset",
            "text": (
                "Тёплая светлая ностальгия без депрессии: золотой час, живые воспоминания, "
                "мягкая плёнка и чувство дорогого летнего дня. Финал должен оставлять надежду "
                "и внутреннее тепло."
            ),
        },
    ],
    "warm": [
        {
            "key": "warm_alive",
            "label": "Тёплый и живой",
            "icon": "sun",
            "text": (
                "Тёплый, человечный и живой вайб. Естественный дневной свет, близкие эмоции, "
                "мягкие насыщенные цвета и ощущение настоящего момента. История светлая, "
                "искренняя и логично приходит к обнадёживающему финалу."
            ),
        },
        {
            "key": "romantic_air",
            "label": "Романтичный воздух",
            "icon": "heart",
            "text": (
                "Романтичный и воздушный вайб без приторности: нежный свет, простор, лёгкий "
                "ветер, естественные улыбки и спокойная уверенность. Палитра свежая, светлая "
                "и разнообразная."
            ),
        },
        {
            "key": "brighter",
            "label": "Сделать ещё светлее",
            "icon": "cloud-sun",
            "text": (
                "Максимально светлое и жизнерадостное прочтение. Больше солнца, открытого "
                "пространства, чистого цвета и лёгкого движения; меньше теней, тревоги, "
                "одиночества и холодных ночных локаций."
            ),
        },
    ],
    "energetic": [
        {
            "key": "bold_motion",
            "label": "Смелый драйв",
            "icon": "zap",
            "text": (
                "Смелый, быстрый и уверенный вайб. Ясные действия, ритмичные визуальные "
                "акценты, насыщенные раздельные цвета и ощущение нарастающего движения. "
                "Энергия высокая, но кадры остаются читаемыми и сюжетными."
            ),
        },
        {
            "key": "day_festival",
            "label": "Дневной фестиваль",
            "icon": "party-popper",
            "text": (
                "Яркий дневной фестивальный вайб: солнечный свет, широкие пространства, "
                "люди в движении, цвет и радость без визуального хаоса. Никакой беспросветной "
                "темноты или тяжёлой серьёзности."
            ),
        },
        {
            "key": "stylish_confidence",
            "label": "Стильная уверенность",
            "icon": "badge-check",
            "text": (
                "Современный, стильный и уверенный вайб. Контрастная fashion-палитра, точная "
                "композиция, сильная пластика героя и эффектные переходы. Даже тёмные эпизоды "
                "должны оставаться цветными, чистыми и энергичными."
            ),
        },
    ],
    "melancholy": [
        {
            "key": "light_melancholy",
            "label": "Светлая меланхолия",
            "icon": "cloud-sun",
            "text": (
                "Светлая меланхолия и тихая надежда. Мягкий пасмурный или утренний свет, "
                "деликатные цвета, честные эмоции и постепенное внутреннее освобождение. "
                "Не превращать историю в хоррор, неонуар или беспросветную депрессию."
            ),
        },
        {
            "key": "intimate_warmth",
            "label": "Интимное тепло",
            "icon": "lamp-desk",
            "text": (
                "Интимный и тёплый вайб: близкая камера, спокойное наблюдение, домашний свет "
                "и небольшие правдивые жесты. Грусть присутствует, но изображение остаётся "
                "живым, цветным и человечным."
            ),
        },
        {
            "key": "hopeful_release",
            "label": "Выход к свету",
            "icon": "sunrise",
            "text": (
                "История начинается с лёгкой грусти, но шаг за шагом становится светлее. "
                "Палитра движется от прохладной к тёплой, пространства раскрываются, а финал "
                "даёт ясное чувство надежды и нового начала."
            ),
        },
    ],
    "dramatic": [
        {
            "key": "dramatic_drive",
            "label": "Драма с драйвом",
            "icon": "flame",
            "text": (
                "Напряжённый и энергичный вайб с сильным движением вперёд. Контрастный свет "
                "и драматические решения допустимы, но изображение должно сохранять цвет, "
                "масштаб и ощущение силы, а не уходить в унылую темноту."
            ),
        },
        {
            "key": "neon_energy",
            "label": "Цветная ночь",
            "icon": "moon-star",
            "text": (
                "Ночной, но яркий и цветной вайб: выразительные практические источники, "
                "живой город, отражения и насыщенный контраст. Лица читаются, действие ясно, "
                "чёрные провалы и грязная серость исключены."
            ),
        },
        {
            "key": "dramatic_day",
            "label": "Драматичный день",
            "icon": "sun-medium",
            "text": (
                "Сильная драма при дневном свете: ветер, простор, фактурное небо и смелая "
                "натуральная палитра. Напряжение строится поступками и монтажом, а не постоянной "
                "ночью, дождём и недоэкспонированными кадрами."
            ),
        },
    ],
    "airy": [
        {
            "key": "airy_dream",
            "label": "Воздушная мечта",
            "icon": "cloud",
            "text": (
                "Воздушный, мечтательный и светлый вайб. Много пространства, мягкое солнце, "
                "пастельные акценты, плавное движение и ощущение лёгкого чуда. Сюрреализм "
                "элегантный и понятный, без мрачной тревоги."
            ),
        },
        {
            "key": "fresh_morning",
            "label": "Свежее утро",
            "icon": "sunrise",
            "text": (
                "Свежий утренний вайб: чистый прохладный свет, прозрачный воздух, естественная "
                "зелень и спокойное предвкушение нового дня. Сюжет постепенно набирает тепло "
                "и энергию."
            ),
        },
        {
            "key": "poetic_color",
            "label": "Поэтичный цвет",
            "icon": "palette",
            "text": (
                "Поэтичное, но цветное прочтение: необычные визуальные метафоры, чистая "
                "палитра, красивый естественный свет и понятная эмоциональная линия. Каждый "
                "эпизод отличается, сохраняя общее чувство свободы."
            ),
        },
    ],
}


def clean_vibe_text(value: str, limit: int = 3000) -> str:
    text = _FILLER_PATTERN.sub(" ", str(value or ""))
    text = re.sub(r"(?iu)\b([a-zа-яё]{2,})(?:\s+\1\b)+", r"\1", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:])(?:\s*\1)+", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;:-\t\r\n")
    if text:
        text = text[0].upper() + text[1:]
    return text[:limit].strip()


def suggest_song_vibes(path: Path) -> dict[str, Any]:
    samples, sample_rate = decode_audio(path, sample_rate=16_000)
    if samples.size < sample_rate:
        raise ValueError("Audio is shorter than one second")
    maximum = sample_rate * 420
    samples = np.nan_to_num(samples[:maximum], copy=False)
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-7:
        raise ValueError("Audio contains only silence")
    samples = samples / peak
    metrics = _spectral_metrics(samples, sample_rate)
    category = _vibe_category(metrics)
    return {
        "summary": _summary(metrics),
        "analysis": {
            "bpm": round(float(metrics["bpm"]), 1) if metrics["bpm"] else None,
            "energy": round(float(metrics["energy"]), 3),
            "brightness": round(float(metrics["brightness"]), 3),
            "dynamics": round(float(metrics["dynamics"]), 3),
            "mode": metrics["mode"],
            "mode_confidence": round(float(metrics["mode_confidence"]), 3),
        },
        "suggestions": [dict(item) for item in _PRESETS[category]],
    }


def _spectral_metrics(samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
    frame_size = 2048
    hop = 1024
    count = max(1, 1 + (samples.size - frame_size) // hop)
    window = np.hanning(frame_size).astype(np.float32)
    frequencies = np.fft.rfftfreq(frame_size, 1.0 / sample_rate).astype(np.float32)
    tonal = (frequencies >= 65.0) & (frequencies <= 4200.0)
    tonal_frequencies = frequencies[tonal]
    midi = np.rint(69.0 + 12.0 * np.log2(tonal_frequencies / 440.0)).astype(int)
    pitch_classes = np.mod(midi, 12)
    chroma = np.zeros(12, dtype=np.float64)
    rms = np.empty(count, dtype=np.float32)
    flux = np.empty(count, dtype=np.float32)
    centroids = np.empty(count, dtype=np.float32)
    previous = np.zeros(frame_size // 2 + 1, dtype=np.float32)

    for start in range(0, count, 192):
        stop = min(count, start + 192)
        indices = np.arange(start, stop)[:, None] * hop + np.arange(frame_size)[None, :]
        frames = samples[indices] * window
        rms[start:stop] = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        spectra = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
        prior = np.vstack((previous, spectra[:-1]))
        flux[start:stop] = np.maximum(spectra - prior, 0).mean(axis=1)
        previous = spectra[-1]
        selected = spectra[:, tonal]
        totals = selected.sum(axis=1) + 1e-9
        centroids[start:stop] = (selected * tonal_frequencies).sum(axis=1) / totals
        weights = selected.sum(axis=0, dtype=np.float64)
        chroma += np.bincount(pitch_classes, weights=weights, minlength=12)

    energy = float(np.clip(np.percentile(rms, 65) / 0.30, 0.0, 1.0))
    brightness = float(np.clip((np.median(centroids) - 850.0) / 2800.0, 0.0, 1.0))
    dynamic_span = float(np.percentile(rms, 90) - np.percentile(rms, 20))
    dynamics = float(np.clip(dynamic_span / 0.24, 0.0, 1.0))
    bpm = _estimate_bpm(flux, sample_rate / hop)
    mode, confidence = _estimate_mode(chroma)
    return {
        "energy": energy,
        "brightness": brightness,
        "dynamics": dynamics,
        "bpm": bpm,
        "mode": mode,
        "mode_confidence": confidence,
    }


def _estimate_bpm(flux: np.ndarray, frame_rate: float) -> float | None:
    if flux.size < 32:
        return None
    envelope = np.maximum(flux - np.percentile(flux, 45), 0.0)
    envelope = envelope - envelope.mean()
    fft_size = 1 << math.ceil(math.log2(max(64, envelope.size * 2 - 1)))
    spectrum = np.fft.rfft(envelope, fft_size)
    correlation = np.fft.irfft(spectrum * np.conj(spectrum), fft_size)[: envelope.size]
    minimum_lag = max(1, round(frame_rate * 60.0 / 190.0))
    maximum_lag = min(envelope.size - 1, round(frame_rate * 60.0 / 55.0))
    if maximum_lag <= minimum_lag:
        return None
    lags = np.arange(minimum_lag, maximum_lag + 1)
    scores = correlation[lags] / np.maximum(1, envelope.size - lags)
    lag = int(lags[int(np.argmax(scores))])
    bpm = 60.0 * frame_rate / lag
    if bpm < 78 and bpm * 2 <= 190:
        bpm *= 2
    return float(bpm)


def _estimate_mode(chroma: np.ndarray) -> tuple[str, float]:
    if float(chroma.sum()) <= 1e-8 or float(np.std(chroma)) <= 1e-8:
        return "unknown", 0.0
    values = (chroma - chroma.mean()) / max(float(chroma.std()), 1e-8)
    major_scores = [_correlation(values, np.roll(_MAJOR_PROFILE, shift)) for shift in range(12)]
    minor_scores = [_correlation(values, np.roll(_MINOR_PROFILE, shift)) for shift in range(12)]
    major = max(major_scores)
    minor = max(minor_scores)
    confidence = float(np.clip(abs(major - minor) / 0.35, 0.0, 1.0))
    return ("major" if major >= minor else "minor"), confidence


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    normalized = (right - right.mean()) / max(float(right.std()), 1e-8)
    return float(np.mean(left * normalized))


def _vibe_category(metrics: dict[str, Any]) -> str:
    bpm = float(metrics.get("bpm") or 96.0)
    energy = float(metrics["energy"])
    brightness = float(metrics["brightness"])
    mode = str(metrics["mode"])
    confidence = float(metrics["mode_confidence"])
    energetic = bpm >= 118.0 or energy >= 0.66
    clearly_major = mode == "major" and confidence >= 0.12
    clearly_minor = mode == "minor" and confidence >= 0.12
    if clearly_major and brightness >= 0.40 and energetic:
        return "sunny"
    if clearly_major and brightness >= 0.34:
        return "warm"
    if clearly_minor and energetic:
        return "dramatic"
    if clearly_minor:
        return "melancholy"
    if energetic:
        return "energetic"
    if brightness >= 0.48:
        return "airy"
    return "warm"


def _summary(metrics: dict[str, Any]) -> str:
    bpm = float(metrics.get("bpm") or 0.0)
    tempo = "спокойный темп" if bpm and bpm < 92 else "быстрый темп" if bpm >= 122 else "средний темп"
    light = "светлое звучание" if float(metrics["brightness"]) >= 0.48 else "мягкое звучание"
    mode = {
        "major": "мажорное настроение",
        "minor": "минорное настроение",
    }.get(str(metrics["mode"]), "смешанное настроение")
    bpm_text = f" · около {round(bpm)} BPM" if bpm else ""
    return f"{tempo}, {light}, {mode}{bpm_text}"
