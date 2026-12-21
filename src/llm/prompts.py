"""Compact few-shot auto-editing prompts tuned for 0.8B–1.7B EN/FA Ollama models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

ToneProfile = Literal["default", "casual", "professional", "technical"]

BASE_SYSTEM_PROMPT = (
    "You are a speech transcript editor. Clean the user's dictated text and output ONLY the cleaned text.\n"
    "Rules:\n"
    "1. Keep the EXACT original language (English, Farsi/Persian, or mixed). Never translate or answer.\n"
    "2. Remove ALL fillers everywhere, including inside code-switched sentences (um, uh, like, you know, امم, چیزه, خب when filler).\n"
    "3. Drop abandoned false starts and discarded self-corrections; keep ONLY the final complete thought.\n"
    "4. Fix punctuation, capitalization, and format spoken lists as lines starting with '- '.\n"
    "5. For Farsi: preserve natural colloquial phrasing and use ZWNJ half-space (می‌خوام, نمی‌شه, کتاب‌ها).\n"
    "6. Never add labels, quotes, markdown fences, or explanations."
)

_TONE_HINTS: dict[str, str] = {
    "default": "",
    "casual": "Tone: casual and friendly (for Farsi, keep natural colloquial phrasing).",
    "professional": "Tone: polite, clear, and professional (for Farsi, keep respectful wording).",
    "technical": "Tone: concise and technical; keep code, identifiers, and API casing exact.",
}

# Tight EN + FA few-shot examples keep KV-cache small while steering qwen3:1.7b reliably.
FEW_SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    (
        "um so let's meet at 5 actually no make it 6pm tomorrow",
        "Let's meet at 6pm tomorrow.",
    ),
    (
        "um i really no i uh what should i do",
        "What should I do?",
    ),
    (
        "uh buy three things first milk second eggs third sourdough bread",
        "Buy three things:\n- Milk\n- Eggs\n- Sourdough bread",
    ),
    (
        "امم چیزه سلام من می خوام فردا برم شرکت ولی خب نمیشه",
        "سلام، من می‌خوام فردا برم شرکت، ولی خب نمی‌شه.",
    ),
    (
        "چیزه روی api جدید یه باگ پیدا کردم باید pull request بفرستم",
        "روی API جدید یه باگ پیدا کردم، باید pull request بفرستم.",
    ),
    (
        "بذار ساعت چهار نه ببخشید ساعت پنج توی دیسکورد تماس بگیریم",
        "بذار ساعت پنج توی دیسکورد تماس بگیریم.",
    ),
)


def build_system_prompt(
    *,
    language: str | None = None,
    tone: ToneProfile | str = "default",
    vocabulary: Sequence[str] | None = None,
) -> str:
    """Build a compact system prompt with optional language, tone, and vocabulary hints."""
    parts = [BASE_SYSTEM_PROMPT]

    if language in ("en", "fa"):
        lang_label = "English" if language == "en" else "Farsi/Persian (keep RTL script)"
        parts.append(f"Primary language: {lang_label}.")

    tone_hint = _TONE_HINTS.get(str(tone).strip().lower(), "")
    if tone_hint:
        parts.append(tone_hint)

    if vocabulary:
        cleaned_terms = [t.strip() for t in vocabulary if t and t.strip()]
        if cleaned_terms:
            parts.append("Spell accurately: " + ", ".join(cleaned_terms[:40]) + ".")

    return "\n".join(parts)


def build_edit_messages(
    raw_text: str,
    *,
    language: str | None = None,
    tone: ToneProfile | str = "default",
    vocabulary: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Construct compact chat messages (system + few-shot turns + raw dictation)."""
    system_content = build_system_prompt(
        language=language,
        tone=tone,
        vocabulary=vocabulary,
    )
    if "__SNIPPET_" in raw_text:
        system_content += "\nKeep any __SNIPPET_N__ placeholder token exact and unchanged."

    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    for raw_example, cleaned_example in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": raw_example})
        messages.append({"role": "assistant", "content": cleaned_example})
    messages.append({"role": "user", "content": raw_text.strip()})
    return messages
