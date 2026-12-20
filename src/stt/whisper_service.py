"""Local faster-whisper STT engine with strict EN/FA filtering and idle unloading."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from src.audio.silence import SilenceConfig, is_silent_or_too_short, normalize_audio, trim_silence
from src.stt.cuda_env import bootstrap_cuda_dlls
from src.stt.language import (
    LanguageDecision,
    LanguageMode,
    choose_language_from_probs,
    normalize_language_mode,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "deepdml/whisper-large-v3-turbo-ct2"
DEFAULT_IDLE_UNLOAD_SECONDS = 300.0
ComputeDevice = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class WhisperConfig:
    """Configuration for the local faster-whisper engine (Eco CUDA int8 defaults)."""

    model_name: str = DEFAULT_MODEL_NAME
    device: ComputeDevice = "cuda"
    compute_type: str = "int8"
    cpu_threads: int = 8
    language_mode: LanguageMode = "auto_en_fa"
    beam_size: int = 5
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    idle_unload_seconds: float | None = DEFAULT_IDLE_UNLOAD_SECONDS
    allow_cpu_fallback: bool = True
    silence_config: SilenceConfig = field(default_factory=SilenceConfig)


@dataclass(frozen=True)
class SegmentInfo:
    """Single transcribed segment."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Full output and runtime telemetry for a transcription call."""

    text: str
    language: str
    language_confidence: float
    language_mode: LanguageMode
    duration_s: float
    trimmed_duration_s: float
    load_time_s: float
    transcribe_time_s: float
    skipped: bool = False
    skip_reason: str | None = None
    device_used: str = ""
    compute_type_used: str = ""
    fallback_used: bool = False
    raw_top_language: str | None = None
    en_prob: float = 0.0
    fa_prob: float = 0.0
    segments: list[SegmentInfo] = field(default_factory=list)
    warning: str | None = None


ModelFactory = Callable[[WhisperConfig, ComputeDevice, str], Any]


def _default_model_factory(
    config: WhisperConfig,
    device: ComputeDevice,
    compute_type: str,
) -> Any:
    """Bootstrap Windows CUDA DLLs before importing faster-whisper, then construct model."""
    bootstrap_cuda_dlls()
    from faster_whisper import WhisperModel

    kwargs: dict[str, Any] = {
        "device": device,
        "compute_type": compute_type,
    }
    if device == "cpu":
        kwargs["cpu_threads"] = max(1, int(config.cpu_threads))
    return WhisperModel(config.model_name, **kwargs)


class WhisperService:
    """Lazy-loading, thread-safe EN/FA-only faster-whisper transcription service."""

    def __init__(
        self,
        config: WhisperConfig | None = None,
        *,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.config = config or WhisperConfig()
        normalize_language_mode(self.config.language_mode)
        self._model_factory: ModelFactory = model_factory or _default_model_factory
        self._lock = threading.RLock()
        self._model: Any | None = None
        self._device_used: str = ""
        self._compute_type_used: str = ""
        self._fallback_used = False
        self._last_warning: str | None = None
        self._generation = 0
        self._idle_timer: threading.Timer | None = None

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def device_used(self) -> str:
        with self._lock:
            return self._device_used

    @property
    def compute_type_used(self) -> str:
        with self._lock:
            return self._compute_type_used

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_timer_locked()
        delay = self.config.idle_unload_seconds
        if delay is None or delay <= 0 or self._model is None:
            return
        expected_gen = self._generation

        def _on_idle() -> None:
            with self._lock:
                if self._generation == expected_gen and self._model is not None:
                    logger.info(
                        "Unloading STT model '%s' after %.1fs idle.",
                        self.config.model_name,
                        delay,
                    )
                    self._unload_locked()

        timer = threading.Timer(delay, _on_idle)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _unload_locked(self) -> None:
        self._cancel_idle_timer_locked()
        if self._model is not None:
            self._model = None
        self._device_used = ""
        self._compute_type_used = ""
        self._generation += 1
        gc.collect()

    def unload(self) -> None:
        """Explicitly release the Whisper model and trigger garbage collection."""
        with self._lock:
            self._unload_locked()

    def _load_locked(self) -> tuple[Any, float]:
        if self._model is not None:
            return self._model, 0.0

        start = time.perf_counter()
        self._last_warning = None
        self._fallback_used = False

        try:
            model = self._model_factory(self.config, self.config.device, self.config.compute_type)
            self._device_used = self.config.device
            self._compute_type_used = self.config.compute_type
        except Exception as exc:
            if self.config.device == "cuda" and self.config.allow_cpu_fallback:
                warning = (
                    f"CUDA load failed ({exc}); falling back to CPU int8 "
                    f"(cpu_threads={self.config.cpu_threads})."
                )
                logger.warning(warning)
                model = self._model_factory(self.config, "cpu", "int8")
                self._device_used = "cpu"
                self._compute_type_used = "int8"
                self._fallback_used = True
                self._last_warning = warning
            else:
                raise

        self._model = model
        self._generation += 1
        elapsed = time.perf_counter() - start
        self._schedule_idle_unload_locked()
        return model, elapsed

    def load(self) -> float:
        """Eagerly load the model (if not already loaded) and return load time in seconds."""
        with self._lock:
            _, load_time = self._load_locked()
            return load_time

    def _run_model_inference(
        self,
        model: Any,
        trimmed_audio: np.ndarray,
        mode: LanguageMode,
        initial_prompt: str | None,
    ) -> tuple[str, list[SegmentInfo], LanguageDecision]:
        if mode == "auto_en_fa":
            detect_result = model.detect_language(trimmed_audio)
            # faster-whisper returns (lang, prob, all_language_probs).
            all_probs = detect_result[2] if isinstance(detect_result, tuple) and len(detect_result) >= 3 else []
            decision = choose_language_from_probs(mode, all_probs)
        else:
            decision = choose_language_from_probs(mode, None)

        kwargs: dict[str, Any] = {
            "language": decision.language,
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
            "condition_on_previous_text": self.config.condition_on_previous_text,
        }
        if initial_prompt and initial_prompt.strip():
            kwargs["initial_prompt"] = initial_prompt.strip()

        raw_segments, _info = model.transcribe(trimmed_audio, **kwargs)
        segments: list[SegmentInfo] = []
        text_parts: list[str] = []
        for seg in raw_segments:
            seg_text = str(getattr(seg, "text", "")).strip()
            if seg_text:
                text_parts.append(seg_text)
            segments.append(
                SegmentInfo(
                    start=float(getattr(seg, "start", 0.0)),
                    end=float(getattr(seg, "end", 0.0)),
                    text=seg_text,
                )
            )
        return " ".join(text_parts).strip(), segments, decision

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language_mode: LanguageMode | None = None,
        initial_prompt: str | None = None,
    ) -> TranscriptionResult:
        """Gate silence, trim edges, constrain detection to EN/FA, and transcribe."""
        mode = normalize_language_mode(language_mode or self.config.language_mode)
        samples = normalize_audio(audio)
        sr = self.config.silence_config.sample_rate
        duration_s = samples.size / float(sr) if sr > 0 else 0.0

        skip, reason = is_silent_or_too_short(samples, self.config.silence_config)
        if skip:
            return TranscriptionResult(
                text="",
                language=mode if mode in ("en", "fa") else "en",
                language_confidence=0.0,
                language_mode=mode,
                duration_s=duration_s,
                trimmed_duration_s=0.0,
                load_time_s=0.0,
                transcribe_time_s=0.0,
                skipped=True,
                skip_reason=reason,
                device_used=self.device_used,
                compute_type_used=self.compute_type_used,
            )

        trimmed = trim_silence(samples, self.config.silence_config)
        if trimmed.size == 0:
            return TranscriptionResult(
                text="",
                language=mode if mode in ("en", "fa") else "en",
                language_confidence=0.0,
                language_mode=mode,
                duration_s=duration_s,
                trimmed_duration_s=0.0,
                load_time_s=0.0,
                transcribe_time_s=0.0,
                skipped=True,
                skip_reason="no_voiced_frames",
                device_used=self.device_used,
                compute_type_used=self.compute_type_used,
            )

        trimmed_duration_s = trimmed.size / float(sr) if sr > 0 else 0.0

        with self._lock:
            model, load_time_s = self._load_locked()
            self._cancel_idle_timer_locked()
            warning = self._last_warning
            fallback_used = self._fallback_used

            t0 = time.perf_counter()
            try:
                text, segments, decision = self._run_model_inference(
                    model,
                    trimmed,
                    mode,
                    initial_prompt,
                )
            except Exception as exc:
                if self._device_used == "cuda" and self.config.allow_cpu_fallback:
                    fallback_warn = (
                        f"CUDA inference failed ({exc}); reloading on CPU int8 "
                        f"(cpu_threads={self.config.cpu_threads})."
                    )
                    logger.warning(fallback_warn)
                    self._unload_locked()
                    reload_start = time.perf_counter()
                    model = self._model_factory(self.config, "cpu", "int8")
                    load_time_s += time.perf_counter() - reload_start
                    self._model = model
                    self._device_used = "cpu"
                    self._compute_type_used = "int8"
                    self._fallback_used = True
                    fallback_used = True
                    warning = fallback_warn if warning is None else f"{warning} | {fallback_warn}"
                    self._generation += 1
                    t0 = time.perf_counter()
                    text, segments, decision = self._run_model_inference(
                        model,
                        trimmed,
                        mode,
                        initial_prompt,
                    )
                else:
                    self._schedule_idle_unload_locked()
                    raise

            transcribe_time_s = time.perf_counter() - t0
            device_used = self._device_used
            compute_type_used = self._compute_type_used
            self._schedule_idle_unload_locked()

        return TranscriptionResult(
            text=text,
            language=decision.language,
            language_confidence=decision.confidence,
            language_mode=mode,
            duration_s=duration_s,
            trimmed_duration_s=trimmed_duration_s,
            load_time_s=load_time_s,
            transcribe_time_s=transcribe_time_s,
            skipped=False,
            skip_reason=None,
            device_used=device_used,
            compute_type_used=compute_type_used,
            fallback_used=fallback_used,
            raw_top_language=decision.raw_top_language,
            en_prob=decision.en_prob,
            fa_prob=decision.fa_prob,
            segments=segments,
            warning=warning,
        )
