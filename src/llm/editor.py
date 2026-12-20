"""Auto-editing pipeline wrapping OllamaClient with strict output sanitization."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from src.llm.ollama_client import OllamaClient, OllamaConfig, OllamaError, OllamaOfflineError
from src.llm.prompts import ToneProfile, build_edit_messages

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL)

_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:here(?:'s| is) the (?:edited|cleaned|corrected|revised) (?:text|transcript)|"
        r"edited text|cleaned text|corrected text|output|result)\s*:\s*",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"^(?:متن\s*(?:اصلاح[\u200c ]?شده|ویرایش[\u200c ]?شده|تمیز[\u200c ]?شده)|خروجی)\s*:\s*"
    ),
)

_WRAPPING_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u00ab", "\u00bb"),
)


@dataclass(frozen=True)
class EditResult:
    """Cleaned transcript and runtime metadata returned by ``AutoEditor``."""

    text: str
    raw_text: str
    used_fallback: bool = False
    fallback_reason: str | None = None
    model: str = ""
    latency_s: float = 0.0
    load_s: float = 0.0
    num_gpu: int | None = None
    thinking_stripped: bool = False


def _strip_outer_quotes(text: str) -> str:
    """Strip one outer matching quote pair only when it wraps the entire output."""
    if len(text) < 2:
        return text
    for left, right in _WRAPPING_QUOTE_PAIRS:
        if text.startswith(left) and text.endswith(right):
            inner = text[1:-1]
            # Preserve text when quotes belong to separate quoted phrases inside.
            if left == right and inner.count(left) > 0:
                continue
            if left != right and (left in inner or right in inner):
                continue
            return inner.strip()
    return text


def clean_llm_output(text: str) -> tuple[str, bool]:
    """Strip accidental ``<think>`` blocks, fences, labels, and wrapping quotes.

    Preserves internal newlines (lists) and Farsi ZWNJ (``\\u200c``).
    """
    thinking_stripped = False
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    if "<think>" in cleaned.lower():
        new_cleaned = _THINK_BLOCK_RE.sub("", cleaned)
        new_cleaned = _UNCLOSED_THINK_RE.sub("", new_cleaned)
        if new_cleaned != cleaned:
            thinking_stripped = True
        cleaned = new_cleaned

    cleaned = cleaned.strip()

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    for pattern in _PREFIX_PATTERNS:
        stripped = pattern.sub("", cleaned, count=1)
        if stripped != cleaned:
            cleaned = stripped.strip()
            break

    cleaned = _strip_outer_quotes(cleaned)
    # Collapse excessive blank lines while keeping bullet list structure intact.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), thinking_stripped


class AutoEditor:
    """Transforms raw EN/FA STT text into clean written text via local Ollama."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        config: OllamaConfig | None = None,
    ) -> None:
        self.config = config or (client.config if client is not None else OllamaConfig())
        self.client = client or OllamaClient(self.config)

    def edit(
        self,
        raw_text: str,
        *,
        language: str | None = None,
        tone: ToneProfile | str = "default",
        vocabulary: Sequence[str] | None = None,
        model: str | None = None,
        num_gpu: int | None = None,
        override_num_gpu: bool = False,
        keep_alive: str | int | None = None,
    ) -> EditResult:
        """Auto-edit ``raw_text``; gracefully fall back to raw text if Ollama fails."""
        stripped_raw = raw_text.strip()
        target_model = model or self.config.model
        effective_num_gpu = num_gpu if override_num_gpu else (
            self.config.num_gpu if num_gpu is None else num_gpu
        )

        if not stripped_raw:
            return EditResult(
                text="",
                raw_text=raw_text,
                model=target_model,
                num_gpu=effective_num_gpu,
            )

        messages = build_edit_messages(
            stripped_raw,
            language=language,
            tone=tone,
            vocabulary=vocabulary,
        )

        t0 = time.perf_counter()
        try:
            response = self.client.chat(
                messages,
                model=target_model,
                keep_alive=keep_alive,
                num_gpu=effective_num_gpu,
                use_default_num_gpu=not override_num_gpu,
            )
        except (OllamaOfflineError, OllamaError) as exc:
            logger.warning("AutoEditor falling back to raw transcript: %s", exc)
            return EditResult(
                text=stripped_raw,
                raw_text=raw_text,
                used_fallback=True,
                fallback_reason=str(exc),
                model=target_model,
                latency_s=time.perf_counter() - t0,
                num_gpu=effective_num_gpu,
            )

        latency_s = time.perf_counter() - t0
        cleaned, thinking_stripped = clean_llm_output(response.text)
        if not cleaned:
            return EditResult(
                text=stripped_raw,
                raw_text=raw_text,
                used_fallback=True,
                fallback_reason="empty_llm_output",
                model=response.model,
                latency_s=latency_s,
                load_s=response.load_duration_s,
                num_gpu=effective_num_gpu,
                thinking_stripped=thinking_stripped,
            )

        return EditResult(
            text=cleaned,
            raw_text=raw_text,
            used_fallback=False,
            model=response.model,
            latency_s=latency_s,
            load_s=response.load_duration_s,
            num_gpu=effective_num_gpu,
            thinking_stripped=thinking_stripped,
        )
