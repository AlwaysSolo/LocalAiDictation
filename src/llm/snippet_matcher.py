"""EN/FA trigger normalization, exact bypass, and inline placeholder protection."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

MatchMode = Literal["exact", "inline"]

_PUNCT_SEP_CLASS = r"\s.,?!;:\u061f\u060c\u061b\"'\u201c\u201d\u2018\u2019\u00ab\u00bb()\[\]{}\u2026"
_TOKEN_WITH_ZWNJ_RE = re.compile(rf"[^{_PUNCT_SEP_CLASS}\u200c]+")
_TOKEN_KEEP_ZWNJ_RE = re.compile(rf"[^{_PUNCT_SEP_CLASS}]+")

_ARABIC_TO_PERSIAN_TABLE = str.maketrans(
    {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u0643": "\u06a9",  # ك -> ک
    }
)


class SnippetLike(Protocol):
    """Minimal protocol satisfied by ``SnippetEntry`` without circular imports."""

    trigger: str
    expansion: str
    match_mode: str
    enabled: bool


@dataclass(frozen=True)
class SnippetMatchResult:
    """Outcome of running voice snippet matching on a raw STT transcript."""

    mode: Literal["none", "exact", "inline"]
    text_for_llm: str
    exact_expansion: str | None = None
    placeholders: dict[str, str] = field(default_factory=dict)
    matched_triggers: tuple[str, ...] = ()


def normalize_for_match(text: str, *, fold_zwnj: bool = True) -> str:
    """Normalize EN/FA text for reliable spoken-trigger matching.

    - Maps Arabic ``ي``/``ى`` -> ``ی`` and ``ك`` -> ``ک``
    - Optionally folds Persian ZWNJ (``\\u200c``) into token separators
    - Strips surrounding/internal punctuation and collapses whitespace
    - Case-folds English text
    """
    converted = text.translate(_ARABIC_TO_PERSIAN_TABLE).casefold()
    pattern = _TOKEN_WITH_ZWNJ_RE if fold_zwnj else _TOKEN_KEEP_ZWNJ_RE
    return " ".join(pattern.findall(converted))


def _compact_norm(text: str) -> str:
    """Remove all spaces and ZWNJ after normalization (catches ``میخوام`` vs ``می‌خوام``)."""
    return normalize_for_match(text, fold_zwnj=True).replace(" ", "")


def _tokenize_with_spans(text: str, *, fold_zwnj: bool = True) -> list[tuple[str, int, int]]:
    """Return ``(normalized_token, start_idx, end_idx)`` tuples indexing original ``text``."""
    pattern = _TOKEN_WITH_ZWNJ_RE if fold_zwnj else _TOKEN_KEEP_ZWNJ_RE
    tokens: list[tuple[str, int, int]] = []
    for match in pattern.finditer(text):
        norm = match.group(0).translate(_ARABIC_TO_PERSIAN_TABLE).casefold()
        if norm:
            tokens.append((norm, match.start(), match.end()))
    return tokens


def match_snippets(
    raw_text: str,
    snippets: Sequence[SnippetLike],
    *,
    fold_zwnj: bool = True,
) -> SnippetMatchResult:
    """Match full-utterance exact triggers first, then inline triggers with safe placeholders."""
    stripped = raw_text.strip()
    if not stripped:
        return SnippetMatchResult(mode="none", text_for_llm=stripped)

    enabled_snippets = [s for s in snippets if s.enabled and s.trigger.strip()]
    if not enabled_snippets:
        return SnippetMatchResult(mode="none", text_for_llm=stripped)

    raw_norm = normalize_for_match(stripped, fold_zwnj=fold_zwnj)
    if not raw_norm:
        return SnippetMatchResult(mode="none", text_for_llm=stripped)
    raw_compact = _compact_norm(stripped) if fold_zwnj else ""

    # 1. Full-utterance exact match (runs against ALL enabled snippets so standalone
    #    inline triggers also bypass the LLM instantly and verbatim).
    for snippet in enabled_snippets:
        trig_norm = normalize_for_match(snippet.trigger, fold_zwnj=fold_zwnj)
        if not trig_norm:
            continue
        if raw_norm == trig_norm or (fold_zwnj and raw_compact and raw_compact == _compact_norm(snippet.trigger)):
            return SnippetMatchResult(
                mode="exact",
                text_for_llm=snippet.expansion,
                exact_expansion=snippet.expansion,
                matched_triggers=(snippet.trigger,),
            )

    # 2. Inline token-boundary matching (only snippets marked match_mode == 'inline').
    inline_candidates: list[tuple[tuple[str, ...], str, SnippetLike]] = []
    for snippet in enabled_snippets:
        if str(snippet.match_mode).strip().lower() != "inline":
            continue
        trig_tokens = tuple(normalize_for_match(snippet.trigger, fold_zwnj=fold_zwnj).split())
        if trig_tokens:
            trig_compact = "".join(trig_tokens)
            inline_candidates.append((trig_tokens, trig_compact, snippet))

    if not inline_candidates:
        return SnippetMatchResult(mode="none", text_for_llm=stripped)

    # Longest trigger phrase wins when triggers overlap.
    inline_candidates.sort(key=lambda item: (-len(item[0]), -len(item[1])))
    raw_tokens = _tokenize_with_spans(stripped, fold_zwnj=fold_zwnj)

    replacements: list[tuple[int, int, str, str, str]] = []  # (start, end, placeholder, expansion, trigger)
    idx = 0
    while idx < len(raw_tokens):
        matched = False
        for trig_tokens, trig_compact, snippet in inline_candidates:
            t_len = len(trig_tokens)
            if idx + t_len <= len(raw_tokens):
                window_tokens = tuple(tok[0] for tok in raw_tokens[idx : idx + t_len])
                if window_tokens == trig_tokens:
                    start_char = raw_tokens[idx][1]
                    end_char = raw_tokens[idx + t_len - 1][2]
                    token = f"__SNIPPET_{len(replacements)}__"
                    replacements.append((start_char, end_char, token, snippet.expansion, snippet.trigger))
                    idx += t_len
                    matched = True
                    break
            # Compact ZWNJ-agnostic match for Farsi only (e.g., "میخوام آدرس" <-> "می‌خوام آدرس"),
            # keeping English strictly on whitespace/punctuation word boundaries.
            if fold_zwnj and not trig_compact.isascii():
                acc = ""
                for end_idx in range(idx, len(raw_tokens)):
                    acc += raw_tokens[end_idx][0]
                    if acc == trig_compact:
                        start_char = raw_tokens[idx][1]
                        end_char = raw_tokens[end_idx][2]
                        token = f"__SNIPPET_{len(replacements)}__"
                        replacements.append(
                            (start_char, end_char, token, snippet.expansion, snippet.trigger)
                        )
                        idx = end_idx + 1
                        matched = True
                        break
                    if len(acc) >= len(trig_compact):
                        break
                if matched:
                    break
        if not matched:
            idx += 1

    if not replacements:
        return SnippetMatchResult(mode="none", text_for_llm=stripped)

    # Rebuild text replacing spans from left to right.
    pieces: list[str] = []
    placeholders: dict[str, str] = {}
    triggers: list[str] = []
    cursor = 0
    for start_char, end_char, token, expansion, trig in replacements:
        pieces.append(stripped[cursor:start_char])
        pieces.append(token)
        placeholders[token] = expansion
        triggers.append(trig)
        cursor = end_char
    pieces.append(stripped[cursor:])

    return SnippetMatchResult(
        mode="inline",
        text_for_llm="".join(pieces),
        placeholders=placeholders,
        matched_triggers=tuple(triggers),
    )


def restore_placeholders(
    text: str,
    placeholders: Mapping[str, str],
) -> tuple[str, list[str]]:
    """Replace ``__SNIPPET_N__`` tokens verbatim; return ``(restored_text, missing_tokens)``.

    Uses a lambda replacement in ``re.sub`` so backslashes (e.g., Windows paths) inside
    snippet expansions are inserted literally without regex escape interpretation.
    """
    restored = text
    missing: list[str] = []
    for token, expansion in placeholders.items():
        pattern = re.compile(re.escape(token), flags=re.IGNORECASE)
        if not pattern.search(restored):
            missing.append(token)
            continue
        restored = pattern.sub(lambda _m, val=expansion: val, restored)
    return restored, missing
