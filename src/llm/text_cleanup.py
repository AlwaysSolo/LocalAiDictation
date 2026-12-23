"""Fast regex-only cleanup for RAW/AI dictation (0 ms latency, zero LLM cost).

Removes Whisper placeholder/noise tags and strips stray trailing periods on
standalone URLs, emails, numbers, phone numbers, and single plain words while
preserving normal sentences, bullet-list newlines, and Farsi ZWNJ (``\\u200c``).
"""

from __future__ import annotations

import re

_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[(?:BLANK_AUDIO|SILENCE)\]"),
    re.compile(r"<\|nospeech\|>"),
    re.compile(r"\[\s*S\s*\]"),
)

_NOISE_TERMS: tuple[str, ...] = (
    "applause",
    "background noise",
    "blank audio",
    "breathing",
    "cough",
    "coughing",
    "exhale",
    "heartbeat",
    "indistinct",
    "inaudible",
    "inhale",
    "laughing",
    "laughter",
    "loud noise",
    "muffled speech",
    "music",
    "noise",
    "silence",
    "sigh",
    "sighs",
    "sniffing",
    "static",
    "unclear speech",
    "unintelligible",
    "wind",
    "wind blowing",
    "wind noise",
)

_NOISE_LABEL_RE = re.compile(
    r"[\[(]\s*(?:" + "|".join(re.escape(t) for t in _NOISE_TERMS) + r")\s*[\])]",
    flags=re.IGNORECASE,
)

_INLINE_SPACES_RE = re.compile(r"[^\S\n]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[^\S\n]+([,.;:!?،؟])")

_NUMBER_RE = re.compile(r"^\+?\(?\d(?:[\d\s.,\-()/:]*\d)?$")
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", flags=re.IGNORECASE)
_URL_RE = re.compile(
    r"^(?:[a-z][a-z0-9+.\-]*://\S+|www\.\S+\.\S+|[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,}(?:[/:?#]\S*)?)$",
    flags=re.IGNORECASE,
)


def strip_noise_tags(text: str) -> str:
    """Remove Whisper placeholder tokens and bracketed/parenthesized noise labels."""
    if not text:
        return ""
    out = text
    for pat in _PLACEHOLDER_PATTERNS:
        out = pat.sub(" ", out)
    out = _NOISE_LABEL_RE.sub(" ", out)
    # Collapse horizontal spaces per line while preserving list newlines and ZWNJ.
    lines = [_INLINE_SPACES_RE.sub(" ", line).strip() for line in out.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out = "\n".join(lines).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def strip_trailing_period(text: str) -> str:
    """Drop the stray period Whisper appends to non-prose tokens (email, URL, number, single word)."""
    stripped = text.strip()
    if not stripped.endswith("."):
        return text
    candidate = stripped[:-1]
    if not candidate or candidate.endswith("."):
        return text
    # Multi-line text or sentences containing spaces keep their period unless purely numeric/phone.
    if "\n" in candidate:
        return text
    is_plain_token = not any(ch.isspace() or ch == "." for ch in candidate)
    if (
        _NUMBER_RE.match(candidate)
        or _EMAIL_RE.match(candidate)
        or _URL_RE.match(candidate)
        or is_plain_token
    ):
        return candidate
    return text


def cleanup_dictation_text(
    text: str,
    *,
    strip_noise: bool = True,
    smart_punctuation: bool = True,
) -> str:
    """Apply zero-cost post-cleanup (noise tag removal + smart trailing period stripping)."""
    out = strip_noise_tags(text) if strip_noise else text.strip()
    if not out:
        return ""
    if smart_punctuation:
        out = strip_trailing_period(out)
    return out
