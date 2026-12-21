"""Map-reduce local meeting summarizer tuned for 1.7B EN/FA Ollama models.

Enforces low KV-cache VRAM (``num_ctx=4096``), immediate VRAM release
(``keep_alive="30s"``), ``"think": false``, and ``<think>`` block stripping.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.llm.editor import clean_llm_output
from src.llm.ollama_client import OllamaClient, OllamaError, OllamaOfflineError

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]

DEFAULT_SUMMARY_NUM_CTX = 4096
DEFAULT_SUMMARY_KEEP_ALIVE = "30s"
# Conservative budget leaving room for system prompt + output inside num_ctx=4096
# (Persian/Farsi script averages fewer characters per token than English).
DEFAULT_MAX_CHUNK_CHARS = 6000
DEFAULT_OVERLAP_LINES = 2
DEFAULT_MAX_REDUCE_DEPTH = 4


@dataclass(frozen=True)
class SummarizerConfig:
    """Resource-bounded parameters for local meeting summarization."""

    num_ctx: int = DEFAULT_SUMMARY_NUM_CTX
    keep_alive: str | int = DEFAULT_SUMMARY_KEEP_ALIVE
    temperature: float = 0.1
    think: bool = False
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    overlap_lines: int = DEFAULT_OVERLAP_LINES
    num_gpu: int | None = None
    override_num_gpu: bool = False


@dataclass(frozen=True)
class SummaryResult:
    """Structured output returned by ``MeetingSummarizer.summarize``."""

    summary_md: str
    language: str
    chunks_processed: int = 0
    used_map_reduce: bool = False
    used_fallback: bool = False
    fallback_reason: str | None = None
    model: str = ""
    latency_s: float = 0.0
    thinking_stripped: bool = False


def contains_persian_ratio(text: str) -> float:
    """Return fraction of alphabetic characters that fall in Arabic/Persian Unicode blocks."""
    persian = 0
    alpha = 0
    for ch in text:
        if ch.isalpha():
            alpha += 1
            code = ord(ch)
            if (0x0600 <= code <= 0x06FF) or (0xFB50 <= code <= 0xFDFF) or (0xFE70 <= code <= 0xFEFF):
                persian += 1
    return (persian / alpha) if alpha > 0 else 0.0


def detect_primary_language(
    transcript_md: str,
    segment_languages: Sequence[tuple[str, int]] | None = None,
) -> str:
    """Pick the meeting's primary language strictly from ``{"en", "fa"}``."""
    if segment_languages:
        scores = {"en": 0, "fa": 0}
        for lang, weight in segment_languages:
            if lang in scores and weight > 0:
                scores[lang] += int(weight)
        if scores["fa"] > 0 or scores["en"] > 0:
            return "fa" if scores["fa"] > scores["en"] else "en"
    return "fa" if contains_persian_ratio(transcript_md) >= 0.30 else "en"


def _split_long_line(line: str, max_chars: int) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    pieces: list[str] = []
    start = 0
    while start < len(line):
        end = min(len(line), start + max_chars)
        if end < len(line):
            split_at = line.rfind(" ", start, end)
            if split_at > start + max_chars // 2:
                end = split_at
        piece = line[start:end].strip()
        if piece:
            pieces.append(piece)
        start = end
    return pieces


def chunk_transcript(
    transcript_md: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[str]:
    """Split a speaker-labeled transcript into overlapping chunks within ``max_chars``."""
    text = transcript_md.strip()
    if not text:
        return []
    limit = max(200, int(max_chars))
    if len(text) <= limit:
        return [text]

    raw_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw_lines.extend(_split_long_line(stripped, limit))

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0
    overlap = max(0, int(overlap_lines))

    for line in raw_lines:
        added_len = len(line) + (1 if current_lines else 0)
        if current_lines and current_len + added_len > limit:
            chunks.append("\n".join(current_lines))
            if overlap > 0:
                carry: list[str] = []
                carry_len = 0
                for prev in reversed(current_lines[-overlap:]):
                    # Keep overlap compact so it never eats >25% of the next chunk.
                    extra = len(prev) + (1 if carry else 0)
                    if carry_len + extra > limit // 4:
                        break
                    if carry_len + extra + len(line) + 1 > limit:
                        break
                    carry.append(prev)
                    carry_len += extra
                carry.reverse()
                current_lines = carry
                current_len = carry_len
            else:
                current_lines = []
                current_len = 0

        current_lines.append(line)
        current_len += len(line) + (1 if len(current_lines) > 1 else 0)

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def _build_map_messages(chunk: str, *, language: str, chunk_index: int, total_chunks: int) -> list[dict[str, str]]:
    if language == "fa":
        system = (
            "تو یک دستیار یادداشت‌بردار جلسه هستی. فقط از متن داده‌شده یادداشت دقیق و کوتاه به فارسی بنویس.\n"
            "قواعد:\n"
            "1. فقط نکات مهم، تصمیم‌ها و اقدامات بعدی را به صورت بولت ('- ') بنویس.\n"
            "2. گویندگان ('You' و 'Others') را در صورت مرتبط بودن حفظ کن.\n"
            "3. هیچ چیز اضافه یا حدسی ننویس. زبان خروجی فقط فارسی باشد (با نیم‌فاصله درست).\n"
            "4. هیچ مقدمه، کدبلاک یا توضیح اضافه ننویس."
        )
        user = f"بخش {chunk_index} از {total_chunks} متن جلسه:\n\n{chunk}"
    else:
        system = (
            "You are a concise meeting note assistant. Extract factual notes from this transcript excerpt.\n"
            "Rules:\n"
            "1. Output ONLY short '- ' bullets covering main points, decisions, and action items.\n"
            "2. Preserve speaker attribution ('You' vs 'Others') when relevant.\n"
            "3. Do NOT invent facts or translate away from English.\n"
            "4. Output NO preamble, labels, or markdown code fences."
        )
        user = f"Transcript part {chunk_index} of {total_chunks}:\n\n{chunk}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_final_messages(content: str, *, language: str, is_reduce: bool) -> list[dict[str, str]]:
    source_label_en = "combined section notes" if is_reduce else "speaker-labeled meeting transcript"
    source_label_fa = "یادداشت‌های بخش‌های جلسه" if is_reduce else "متن کامل جلسه"
    if language == "fa":
        system = (
            "تو یک دستیار خلاصه‌ساز جلسه هستی. خروجی را فقط به فارسی و با نیم‌فاصله درست بنویس.\n"
            "فقط دقیقاً از این سه تیتر Markdown استفاده کن:\n"
            "## خلاصه\n"
            "## تصمیم‌های کلیدی\n"
            "## اقدامات بعدی\n"
            "قواعد:\n"
            "1. خلاصه در ۲ تا ۴ جمله کوتاه.\n"
            "2. برای تصمیم‌ها و اقدامات بعدی از بولت '- ' استفاده کن؛ اگر موردی نیست بنویس '- موردی ثبت نشد.'.\n"
            "3. از اطلاعات خارج از متن چیزی اضافه نکن و هیچ کدبلاک یا توضیح اضافه‌ای ننویس."
        )
        user = f"{source_label_fa}:\n\n{content}"
    else:
        system = (
            "You are a meeting note summarizer. Output clean Markdown in English ONLY.\n"
            "Use EXACTLY these three headings:\n"
            "## Overview\n"
            "## Key Decisions\n"
            "## Action Items\n"
            "Rules:\n"
            "1. Write 2-4 crisp sentences under Overview.\n"
            "2. Use '- ' bullets under Key Decisions and Action Items (include owner You/Others if stated; write '- None noted.' if empty).\n"
            "3. Only state facts grounded in the source. No preamble, quotes, or code fences."
        )
        user = f"Here is the {source_label_en}:\n\n{content}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class MeetingSummarizer:
    """Low-VRAM sequential map-reduce summarizer backed by local Ollama."""

    def __init__(
        self,
        client: OllamaClient,
        *,
        config: SummarizerConfig | None = None,
    ) -> None:
        self.client = client
        self.config = config or SummarizerConfig()

    def _call_chat(self, messages: list[dict[str, str]]) -> tuple[str, str, bool]:
        response = self.client.chat(
            messages,
            keep_alive=self.config.keep_alive,
            num_ctx=self.config.num_ctx,
            num_gpu=self.config.num_gpu,
            use_default_num_gpu=not self.config.override_num_gpu,
            temperature=self.config.temperature,
            think=self.config.think,
        )
        cleaned, stripped = clean_llm_output(response.text)
        return cleaned, response.model, stripped

    def summarize(
        self,
        transcript_md: str,
        *,
        language: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> SummaryResult:
        """Summarize ``transcript_md`` using single-pass or recursive map-reduce."""
        cleaned_input = transcript_md.strip()
        lang = language if language in ("en", "fa") else detect_primary_language(cleaned_input)

        if not cleaned_input:
            return SummaryResult(
                summary_md="",
                language=lang,
                chunks_processed=0,
                used_fallback=True,
                fallback_reason="empty_transcript",
            )

        chunks = chunk_transcript(
            cleaned_input,
            max_chars=self.config.max_chunk_chars,
            overlap_lines=self.config.overlap_lines,
        )
        used_map_reduce = len(chunks) > 1
        t0 = time.perf_counter()
        any_thinking_stripped = False
        model_used = self.client.config.model

        try:
            if not used_map_reduce:
                if on_progress is not None:
                    on_progress(1, 1, "Summarizing…")
                final_text, model_used, stripped = self._call_chat(
                    _build_final_messages(chunks[0], language=lang, is_reduce=False)
                )
                any_thinking_stripped = stripped
                chunks_done = 1
            else:
                total_steps = len(chunks) + 1
                notes: list[str] = []
                for idx, chunk in enumerate(chunks, start=1):
                    if on_progress is not None:
                        on_progress(idx, total_steps, f"Summarizing chunk {idx}/{len(chunks)}…")
                    note, model_used, stripped = self._call_chat(
                        _build_map_messages(chunk, language=lang, chunk_index=idx, total_chunks=len(chunks))
                    )
                    any_thinking_stripped = any_thinking_stripped or stripped
                    if note:
                        notes.append(f"### Part {idx}\n{note}")

                combined = "\n\n".join(notes).strip()
                if not combined:
                    return SummaryResult(
                        summary_md="",
                        language=lang,
                        chunks_processed=len(chunks),
                        used_map_reduce=True,
                        used_fallback=True,
                        fallback_reason="empty_map_notes",
                        model=model_used,
                        latency_s=time.perf_counter() - t0,
                        thinking_stripped=any_thinking_stripped,
                    )

                # Recursive reduce pass if combined map notes still exceed context budget.
                reduce_depth = 0
                while len(combined) > self.config.max_chunk_chars and reduce_depth < DEFAULT_MAX_REDUCE_DEPTH:
                    reduce_depth += 1
                    sub_chunks = chunk_transcript(
                        combined,
                        max_chars=self.config.max_chunk_chars,
                        overlap_lines=0,
                    )
                    if len(sub_chunks) <= 1:
                        break
                    reduced_notes: list[str] = []
                    for s_idx, sub in enumerate(sub_chunks, start=1):
                        note, model_used, stripped = self._call_chat(
                            _build_map_messages(sub, language=lang, chunk_index=s_idx, total_chunks=len(sub_chunks))
                        )
                        any_thinking_stripped = any_thinking_stripped or stripped
                        if note:
                            reduced_notes.append(note)
                    combined = "\n\n".join(reduced_notes).strip()

                if on_progress is not None:
                    on_progress(total_steps, total_steps, "Synthesizing summary…")
                final_text, model_used, stripped = self._call_chat(
                    _build_final_messages(combined, language=lang, is_reduce=True)
                )
                any_thinking_stripped = any_thinking_stripped or stripped
                chunks_done = len(chunks)
        except (OllamaOfflineError, OllamaError) as exc:
            logger.warning("Meeting summarization failed; keeping transcript only: %s", exc)
            return SummaryResult(
                summary_md="",
                language=lang,
                chunks_processed=len(chunks),
                used_map_reduce=used_map_reduce,
                used_fallback=True,
                fallback_reason=str(exc),
                model=model_used,
                latency_s=time.perf_counter() - t0,
                thinking_stripped=any_thinking_stripped,
            )

        latency_s = time.perf_counter() - t0
        if not final_text:
            return SummaryResult(
                summary_md="",
                language=lang,
                chunks_processed=chunks_done,
                used_map_reduce=used_map_reduce,
                used_fallback=True,
                fallback_reason="empty_llm_output",
                model=model_used,
                latency_s=latency_s,
                thinking_stripped=any_thinking_stripped,
            )

        return SummaryResult(
            summary_md=final_text,
            language=lang,
            chunks_processed=chunks_done,
            used_map_reduce=used_map_reduce,
            used_fallback=False,
            model=model_used,
            latency_s=latency_s,
            thinking_stripped=any_thinking_stripped,
        )
