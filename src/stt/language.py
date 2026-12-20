"""Strict English (`en`) and Farsi/Persian (`fa`) language selection logic."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

LanguageMode = Literal["auto_en_fa", "en", "fa"]

ALLOWED_LANGUAGES: tuple[str, str] = ("en", "fa")
ALLOWED_MODES: tuple[LanguageMode, ...] = ("auto_en_fa", "en", "fa")


@dataclass(frozen=True)
class LanguageDecision:
    """Result of resolving a transcription language within ``{en, fa}``."""

    language: Literal["en", "fa"]
    confidence: float
    mode: LanguageMode
    en_prob: float
    fa_prob: float
    raw_top_language: str | None = None
    raw_top_confidence: float | None = None


def normalize_language_mode(value: str) -> LanguageMode:
    """Validate and normalize a language mode string."""
    cleaned = value.strip().lower()
    if cleaned not in ALLOWED_MODES:
        raise ValueError(
            f"Unsupported language mode '{value}'. Allowed modes: {', '.join(ALLOWED_MODES)}."
        )
    return cleaned  # type: ignore[return-value]


def _to_prob_dict(
    lang_probs: Iterable[tuple[str, float]] | Mapping[str, float],
) -> dict[str, float]:
    items = lang_probs.items() if isinstance(lang_probs, Mapping) else lang_probs
    probs: dict[str, float] = {}
    for code, prob in items:
        probs[str(code).strip().lower()] = max(0.0, float(prob))
    return probs


def choose_language_from_probs(
    mode: LanguageMode,
    lang_probs: Iterable[tuple[str, float]] | Mapping[str, float] | None = None,
) -> LanguageDecision:
    """Choose ``en`` or ``fa`` strictly, ignoring every other language token."""
    normalized_mode = normalize_language_mode(mode)

    if normalized_mode == "en":
        return LanguageDecision(
            language="en",
            confidence=1.0,
            mode=normalized_mode,
            en_prob=1.0,
            fa_prob=0.0,
            raw_top_language="en",
            raw_top_confidence=1.0,
        )

    if normalized_mode == "fa":
        return LanguageDecision(
            language="fa",
            confidence=1.0,
            mode=normalized_mode,
            en_prob=0.0,
            fa_prob=1.0,
            raw_top_language="fa",
            raw_top_confidence=1.0,
        )

    probs = _to_prob_dict(lang_probs) if lang_probs is not None else {}
    raw_top_lang: str | None = None
    raw_top_conf: float | None = None
    if probs:
        raw_top_lang, raw_top_conf = max(probs.items(), key=lambda pair: pair[1])

    en_prob = probs.get("en", 0.0)
    fa_prob = probs.get("fa", 0.0)
    pair_sum = en_prob + fa_prob

    if pair_sum <= 0.0:
        # Neither en nor fa received probability mass; default conservatively to en.
        return LanguageDecision(
            language="en",
            confidence=0.0,
            mode=normalized_mode,
            en_prob=0.0,
            fa_prob=0.0,
            raw_top_language=raw_top_lang,
            raw_top_confidence=raw_top_conf,
        )

    chosen: Literal["en", "fa"] = "fa" if fa_prob > en_prob else "en"
    chosen_prob = fa_prob if chosen == "fa" else en_prob
    return LanguageDecision(
        language=chosen,
        confidence=chosen_prob / pair_sum,
        mode=normalized_mode,
        en_prob=en_prob,
        fa_prob=fa_prob,
        raw_top_language=raw_top_lang,
        raw_top_confidence=raw_top_conf,
    )
