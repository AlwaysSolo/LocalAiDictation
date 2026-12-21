"""Dual-channel Meeting Recorder (Mic + WASAPI Loopback) with Zero AI Models.

Stores temporary 16 kHz mono WAVs inside ``data/meetings/`` (gitignored), segments
each channel into timestamped ``You`` / ``Others`` speech turns, and enforces the
strict zero-stacking pipeline:

    Stop Recording -> Transcribe Both Channels -> stt.unload() -> Summarize -> Save
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.audio.devices import (
    AudioDeviceError,
    AudioDeviceInfo,
    list_input_devices,
    select_preferred_input_device,
)
from src.audio.loopback import (
    TARGET_SAMPLE_RATE,
    LevelCallback,
    LoopbackDeviceInfo,
    LoopbackRecorder,
    TimestampedChunk,
)
from src.audio.recorder import write_wav
from src.audio.silence import SilenceConfig, compute_rms, normalize_audio, resample_linear
from src.llm.summarizer import MeetingSummarizer, detect_primary_language
from src.storage.meetings import MeetingRecord, MeetingRepository, format_duration
from src.stt.language import LanguageMode

logger = logging.getLogger(__name__)

SpeakerLabel = Literal["You", "Others"]
DEFAULT_MEETINGS_DIR = Path("data") / "meetings"
StageCallback = Callable[[str, str], None]


@dataclass(frozen=True)
class SegmentationConfig:
    """Energy/silence segmentation settings tuned for meeting turns & YouTube clips."""

    sample_rate: int = TARGET_SAMPLE_RATE
    frame_ms: int = 30
    frame_rms_threshold: float = 0.008
    pad_ms: int = 150
    max_pause_s: float = 0.70
    min_segment_s: float = 0.35
    max_segment_s: float = 25.0


@dataclass(frozen=True)
class SpeechSegment:
    """One timestamped speech chunk belonging to ``You`` (mic) or ``Others`` (system)."""

    speaker: SpeakerLabel
    start_s: float
    end_s: float
    audio: np.ndarray


@dataclass(frozen=True)
class TranscriptTurn:
    """One chronological speaker-labeled utterance."""

    speaker: SpeakerLabel
    start_s: float
    end_s: float
    text: str
    language: str = "en"


@dataclass(frozen=True)
class MeetingRecordingResult:
    """Artifacts returned by ``MeetingRecorder.stop()`` (zero AI models loaded yet)."""

    session_dir: Path
    mic_wav_path: Path
    system_wav_path: Path
    duration_s: float
    mic_audio: np.ndarray
    system_audio: np.ndarray
    mic_device_name: str
    loopback_device_name: str

    def cleanup_files(self) -> None:
        """Delete temporary WAV files created for this recording session."""
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir, ignore_errors=True)


def render_aligned_channel(
    chunks: Sequence[TimestampedChunk],
    total_duration_s: float,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    snap_tolerance_s: float = 0.12,
) -> np.ndarray:
    """Place timestamped chunks onto a monotonic timeline, preserving true silence gaps.

    Small scheduling jitter (<= ``snap_tolerance_s``) appends seamlessly so continuous
    audio stays click-free; larger gaps insert zeros (critical for WASAPI loopback).
    """
    if not chunks:
        total_len = max(0, int(round(max(0.0, total_duration_s) * sample_rate)))
        return np.zeros(total_len, dtype=np.float32)

    ordered = sorted(chunks, key=lambda c: c.start_s)
    snap_samples = max(0, int(round(snap_tolerance_s * sample_rate)))

    placements: list[tuple[int, np.ndarray]] = []
    cursor = 0
    max_end = max(0, int(round(max(0.0, total_duration_s) * sample_rate)))
    for chunk in ordered:
        audio = normalize_audio(chunk.audio)
        if audio.size == 0:
            continue
        target = max(0, int(round(chunk.start_s * sample_rate)))
        if cursor > 0 and abs(target - cursor) <= snap_samples:
            place_at = cursor
        else:
            place_at = max(target, cursor) if target >= cursor else target
        placements.append((place_at, audio))
        end_at = place_at + audio.size
        cursor = max(cursor, end_at)
        max_end = max(max_end, end_at)

    if max_end == 0:
        return np.empty(0, dtype=np.float32)

    timeline = np.zeros(max_end, dtype=np.float32)
    for place_at, audio in placements:
        timeline[place_at : place_at + audio.size] = audio
    return np.ascontiguousarray(timeline, dtype=np.float32)


def _split_long_segment(
    samples: np.ndarray,
    frame_rms: np.ndarray,
    start_frame: int,
    end_frame: int,
    frame_len: int,
    max_frames: int,
) -> list[tuple[int, int]]:
    """Split segments longer than ``max_frames`` near the quietest local frame."""
    ranges: list[tuple[int, int]] = []
    cur = start_frame
    while (end_frame - cur) > max_frames:
        search_lo = cur + max(1, int(max_frames * 0.7))
        search_hi = min(end_frame, cur + max_frames)
        if search_hi <= search_lo:
            cut = min(end_frame, cur + max_frames)
        else:
            local = frame_rms[search_lo:search_hi]
            cut = search_lo + int(np.argmin(local))
            if cut <= cur:
                cut = min(end_frame, cur + max_frames)
        ranges.append((cur, cut))
        cur = cut
    if end_frame > cur:
        ranges.append((cur, end_frame))
    return ranges


def segment_channel_audio(
    audio: np.ndarray,
    *,
    speaker: SpeakerLabel,
    config: SegmentationConfig | None = None,
) -> list[SpeechSegment]:
    """Segment a 16 kHz mono track on silence/energy boundaries into timestamped turns."""
    cfg = config or SegmentationConfig()
    samples = normalize_audio(audio)
    if samples.size == 0 or cfg.sample_rate <= 0:
        return []

    frame_len = max(1, int(round(cfg.sample_rate * cfg.frame_ms / 1000.0)))
    num_frames = int(np.ceil(samples.size / frame_len))
    padded_len = num_frames * frame_len
    padded = np.pad(samples, (0, padded_len - samples.size), mode="constant") if padded_len > samples.size else samples
    frames = padded.reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    voiced = np.flatnonzero(frame_rms >= cfg.frame_rms_threshold)
    if voiced.size == 0:
        return []

    max_pause_frames = max(0, int(round(cfg.max_pause_s * 1000.0 / cfg.frame_ms)))
    min_seg_samples = max(1, int(round(cfg.min_segment_s * cfg.sample_rate)))
    max_seg_frames = max(10, int(round(cfg.max_segment_s * 1000.0 / cfg.frame_ms)))
    pad_samples = max(0, int(round(cfg.pad_ms * cfg.sample_rate / 1000.0)))

    # Group voiced frames bridging short inter-word pauses.
    groups: list[tuple[int, int]] = []
    g_start = int(voiced[0])
    g_end = g_start + 1
    for idx in voiced[1:]:
        f_idx = int(idx)
        if (f_idx - g_end) <= max_pause_frames:
            g_end = f_idx + 1
        else:
            groups.append((g_start, g_end))
            g_start = f_idx
            g_end = f_idx + 1
    groups.append((g_start, g_end))

    segments: list[SpeechSegment] = []
    for raw_start, raw_end in groups:
        sub_ranges = _split_long_segment(samples, frame_rms, raw_start, raw_end, frame_len, max_seg_frames)
        for s_frame, e_frame in sub_ranges:
            s_sample = max(0, s_frame * frame_len - pad_samples)
            e_sample = min(samples.size, e_frame * frame_len + pad_samples)
            if (e_sample - s_sample) < min_seg_samples:
                continue
            clip = np.ascontiguousarray(samples[s_sample:e_sample], dtype=np.float32)
            segments.append(
                SpeechSegment(
                    speaker=speaker,
                    start_s=s_sample / float(cfg.sample_rate),
                    end_s=e_sample / float(cfg.sample_rate),
                    audio=clip,
                )
            )
    return segments


def merge_and_format_transcript(
    turns: Sequence[TranscriptTurn],
    *,
    coalesce_gap_s: float = 2.0,
) -> str:
    """Sort turns chronologically, merge tight same-speaker runs, and format Markdown."""
    cleaned = [t for t in turns if t.text and t.text.strip()]
    if not cleaned:
        return ""

    ordered = sorted(cleaned, key=lambda t: (t.start_s, 0 if t.speaker == "You" else 1))
    merged: list[TranscriptTurn] = []
    for turn in ordered:
        text = turn.text.strip()
        if (
            merged
            and merged[-1].speaker == turn.speaker
            and (turn.start_s - merged[-1].end_s) <= coalesce_gap_s
        ):
            prev = merged[-1]
            merged[-1] = TranscriptTurn(
                speaker=prev.speaker,
                start_s=prev.start_s,
                end_s=max(prev.end_s, turn.end_s),
                text=f"{prev.text} {text}",
                language=prev.language,
            )
        else:
            merged.append(
                TranscriptTurn(
                    speaker=turn.speaker,
                    start_s=turn.start_s,
                    end_s=turn.end_s,
                    text=text,
                    language=turn.language,
                )
            )

    lines = [
        f"**[{format_duration(t.start_s)}] {t.speaker}:** {t.text}"
        for t in merged
    ]
    return "\n\n".join(lines)


class _TimestampedMicCapture:
    """Lightweight sounddevice mic recorder stamping chunks against a shared clock."""

    def __init__(
        self,
        *,
        device_name: str | None = None,
        device_hostapi: str | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        block_duration_s: float = 0.05,
        on_level: LevelCallback | None = None,
        sounddevice_module: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._device_name = device_name
        self._device_hostapi = device_hostapi
        self._target_sr = sample_rate
        self._block_duration_s = block_duration_s
        self._on_level = on_level
        self._sd = sounddevice_module
        self._clock = clock

        self._lock = threading.Lock()
        self._stream: Any | None = None
        self._active_sr = sample_rate
        self._origin_ts = 0.0
        self._chunks: list[TimestampedChunk] = []
        self._selected_device: AudioDeviceInfo | None = None

    @property
    def selected_device(self) -> AudioDeviceInfo | None:
        return self._selected_device

    def _get_sd(self) -> Any:
        if self._sd is None:
            try:
                import sounddevice as sd

                self._sd = sd
            except Exception as exc:
                raise AudioDeviceError(f"sounddevice unavailable: {exc}") from exc
        return self._sd

    def _resolve_device(self, sd: Any) -> AudioDeviceInfo:
        if self._sd is not None and not hasattr(sd, "query_devices"):
            return AudioDeviceInfo(
                index=0,
                name=self._device_name or "mock-mic",
                hostapi="mock",
                max_input_channels=1,
                default_samplerate=float(self._target_sr),
                is_default=True,
            )
        devices = list_input_devices(raw_devices=sd.query_devices(), hostapis=sd.query_hostapis())
        return select_preferred_input_device(
            devices,
            preferred_name=self._device_name,
            preferred_hostapi=self._device_hostapi,
        )

    def start(self, *, origin_monotonic: float) -> AudioDeviceInfo:
        with self._lock:
            if self._stream is not None:
                return self._selected_device  # type: ignore[return-value]
            self._chunks.clear()
            self._origin_ts = origin_monotonic

        sd = self._get_sd()
        device = self._resolve_device(sd)
        active_sr = self._target_sr

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:  # noqa: ARG001
            mono = normalize_audio(np.array(indata, copy=True))
            if mono.size == 0:
                return
            now = self._clock()
            dur_s = mono.size / float(active_sr)
            end_s = max(dur_s, now - origin_monotonic)
            start_s = max(0.0, end_s - dur_s)
            with self._lock:
                self._chunks.append(TimestampedChunk(start_s=start_s, end_s=end_s, audio=mono))
            if self._on_level is not None:
                try:
                    self._on_level(compute_rms(mono))
                except Exception:
                    pass

        def _open(sr: int) -> Any:
            blocksize = max(1, int(round(sr * self._block_duration_s)))
            return sd.InputStream(
                samplerate=sr,
                channels=1,
                dtype="float32",
                device=device.index,
                blocksize=blocksize,
                callback=_callback,
            )

        try:
            stream = _open(active_sr)
        except Exception as first_exc:
            fallback_sr = int(round(device.default_samplerate))
            if fallback_sr <= 0 or fallback_sr == active_sr:
                raise AudioDeviceError(
                    f"Failed to open microphone '{device.name}': {first_exc}"
                ) from first_exc
            active_sr = fallback_sr
            try:
                stream = _open(active_sr)
            except Exception as second_exc:
                raise AudioDeviceError(
                    f"Failed to open microphone '{device.name}' at {self._target_sr} or {fallback_sr} Hz: {second_exc}"
                ) from second_exc

        try:
            stream.start()
        except Exception as exc:
            try:
                stream.close()
            except Exception:
                pass
            raise AudioDeviceError(f"Failed to start microphone '{device.name}': {exc}") from exc

        with self._lock:
            self._stream = stream
            self._active_sr = active_sr
            self._selected_device = device
        return device

    def stop(self) -> list[TimestampedChunk]:
        with self._lock:
            stream = self._stream
            self._stream = None
            active_sr = self._active_sr

        if stream is not None:
            try:
                stream.stop()
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        with self._lock:
            raw_chunks = list(self._chunks)
            self._chunks.clear()

        if active_sr == self._target_sr:
            return raw_chunks
        return [
            TimestampedChunk(
                start_s=c.start_s,
                end_s=c.end_s,
                audio=resample_linear(c.audio, active_sr, self._target_sr),
            )
            for c in raw_chunks
        ]


class MeetingRecorder:
    """Simultaneous Mic + WASAPI Loopback recorder sharing one monotonic clock."""

    def __init__(
        self,
        *,
        meetings_dir: Path | str = DEFAULT_MEETINGS_DIR,
        mic_name: str | None = None,
        mic_hostapi: str | None = None,
        loopback_device_name: str | None = None,
        loopback_device_index: int | None = None,
        on_mic_level: LevelCallback | None = None,
        on_system_level: LevelCallback | None = None,
        sounddevice_module: Any | None = None,
        pyaudio_module: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._meetings_dir = Path(meetings_dir)
        self._mic_name = mic_name
        self._mic_hostapi = mic_hostapi
        self._loopback_name = loopback_device_name
        self._loopback_index = loopback_device_index
        self._on_mic_level = on_mic_level
        self._on_system_level = on_system_level
        self._sd = sounddevice_module
        self._pa = pyaudio_module
        self._clock = clock

        self._lock = threading.Lock()
        self._recording = False
        self._origin_ts = 0.0
        self._session_dir: Path | None = None
        self._mic: _TimestampedMicCapture | None = None
        self._loopback: LoopbackRecorder | None = None
        self._mic_dev_name = ""
        self._loopback_dev_name = ""

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if not self._recording:
                return 0.0
            return max(0.0, self._clock() - self._origin_ts)

    @property
    def last_system_callback_ts(self) -> float:
        with self._lock:
            lb = self._loopback
        return lb.last_callback_ts if lb is not None else 0.0

    def start(
        self,
        *,
        loopback_device_name: str | None = None,
        loopback_device_index: int | None = None,
    ) -> tuple[AudioDeviceInfo, LoopbackDeviceInfo]:
        """Start Mic + WASAPI loopback simultaneously (zero AI models loaded)."""
        with self._lock:
            if self._recording:
                raise RuntimeError("Meeting recording is already active.")

        origin_ts = self._clock()
        lb_name = loopback_device_name if loopback_device_name is not None else self._loopback_name
        lb_idx = loopback_device_index if loopback_device_index is not None else self._loopback_index

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = self._meetings_dir / f"{stamp}_{uuid.uuid4().hex[:6]}"
        session_dir.mkdir(parents=True, exist_ok=True)

        mic = _TimestampedMicCapture(
            device_name=self._mic_name,
            device_hostapi=self._mic_hostapi,
            on_level=self._on_mic_level,
            sounddevice_module=self._sd,
            clock=self._clock,
        )
        loopback = LoopbackRecorder(
            preferred_device_name=lb_name,
            preferred_device_index=lb_idx,
            on_level=self._on_system_level,
            pyaudio_module=self._pa,
            clock=self._clock,
        )

        mic_dev = mic.start(origin_monotonic=origin_ts)
        try:
            lb_dev = loopback.start(origin_monotonic=origin_ts)
        except Exception:
            mic.stop()
            shutil.rmtree(session_dir, ignore_errors=True)
            raise

        with self._lock:
            self._origin_ts = origin_ts
            self._session_dir = session_dir
            self._mic = mic
            self._loopback = loopback
            self._mic_dev_name = mic_dev.name
            self._loopback_dev_name = lb_dev.name
            self._recording = True
        logger.info(
            "Meeting recording started | mic=%s | loopback=%s | dir=%s",
            mic_dev.name,
            lb_dev.name,
            session_dir,
        )
        return mic_dev, lb_dev

    def stop(self) -> MeetingRecordingResult:
        """Stop both channels independently, align onto monotonic timeline, save temp WAVs."""
        with self._lock:
            if not self._recording:
                raise RuntimeError("Meeting recording is not active.")
            self._recording = False
            origin_ts = self._origin_ts
            session_dir = self._session_dir or (self._meetings_dir / "session")
            mic = self._mic
            loopback = self._loopback
            mic_dev_name = self._mic_dev_name
            lb_dev_name = self._loopback_dev_name
            self._mic = None
            self._loopback = None

        mic_chunks: list[TimestampedChunk] = []
        lb_chunks: list[TimestampedChunk] = []

        def _stop_mic() -> None:
            nonlocal mic_chunks
            if mic is not None:
                mic_chunks = mic.stop()

        def _stop_lb() -> None:
            nonlocal lb_chunks
            if loopback is not None:
                lb_chunks = loopback.stop()

        t_mic = threading.Thread(target=_stop_mic, daemon=True, name="localflow-meeting-mic-stop")
        t_lb = threading.Thread(target=_stop_lb, daemon=True, name="localflow-meeting-lb-stop")
        t_mic.start()
        t_lb.start()
        t_mic.join(timeout=3.0)
        t_lb.join(timeout=3.0)

        duration_s = max(0.0, self._clock() - origin_ts)
        mic_audio = render_aligned_channel(mic_chunks, duration_s)
        system_audio = render_aligned_channel(lb_chunks, duration_s)

        mic_wav = write_wav(session_dir / "mic.wav", mic_audio, sample_rate=TARGET_SAMPLE_RATE)
        sys_wav = write_wav(session_dir / "system.wav", system_audio, sample_rate=TARGET_SAMPLE_RATE)

        return MeetingRecordingResult(
            session_dir=session_dir,
            mic_wav_path=mic_wav,
            system_wav_path=sys_wav,
            duration_s=duration_s,
            mic_audio=mic_audio,
            system_audio=system_audio,
            mic_device_name=mic_dev_name,
            loopback_device_name=lb_dev_name,
        )


def run_meeting_pipeline(
    recording: MeetingRecordingResult,
    *,
    title: str,
    stt: Any,
    summarizer: MeetingSummarizer,
    meetings_repo: MeetingRepository,
    language_mode: LanguageMode = "auto_en_fa",
    initial_prompt: str | None = None,
    delete_audio_after: bool = True,
    segmentation_config: SegmentationConfig | None = None,
    on_stage: StageCallback | None = None,
) -> MeetingRecord:
    """Strict Zero-Stacking pipeline: STT -> ``stt.unload()`` -> Summarizer -> SQLite."""
    seg_cfg = segmentation_config or SegmentationConfig()
    mic_segments = segment_channel_audio(recording.mic_audio, speaker="You", config=seg_cfg)
    sys_segments = segment_channel_audio(recording.system_audio, speaker="Others", config=seg_cfg)
    all_segments = sorted(
        [*mic_segments, *sys_segments],
        key=lambda s: (s.start_s, 0 if s.speaker == "You" else 1),
    )

    turns: list[TranscriptTurn] = []
    lang_weights: list[tuple[str, int]] = []
    total_segs = len(all_segments)

    try:
        for idx, seg in enumerate(all_segments, start=1):
            if on_stage is not None:
                on_stage("transcribing", f"Transcribing {idx}/{total_segs} ({seg.speaker})…")
            kwargs: dict[str, Any] = {"language_mode": language_mode}
            if initial_prompt and initial_prompt.strip():
                kwargs["initial_prompt"] = initial_prompt.strip()
            result = stt.transcribe(seg.audio, **kwargs)
            if result.skipped or not result.text.strip():
                continue
            text = result.text.strip()
            lang = result.language if result.language in ("en", "fa") else "en"
            turns.append(
                TranscriptTurn(
                    speaker=seg.speaker,
                    start_s=seg.start_s,
                    end_s=seg.end_s,
                    text=text,
                    language=lang,
                )
            )
            lang_weights.append((lang, len(text)))
    finally:
        # MANDATORY ZERO-STACKING GUARANTEE: release Whisper VRAM BEFORE calling Ollama.
        try:
            stt.unload()
        except Exception as exc:
            logger.warning("Explicit STT unload warning after meeting transcription: %s", exc)

    transcript_md = merge_and_format_transcript(turns)
    primary_lang = (
        language_mode
        if language_mode in ("en", "fa")
        else detect_primary_language(transcript_md, lang_weights)
    )

    if delete_audio_after:
        recording.cleanup_files()

    if not transcript_md:
        return meetings_repo.create(
            title,
            duration_s=recording.duration_s,
            language=primary_lang,
            transcript_md="",
            summary_md="",
            status="transcript_only",
        )

    if on_stage is not None:
        on_stage("summarizing", "Summarizing…")

    summary_res = summarizer.summarize(
        transcript_md,
        language=primary_lang,
        on_progress=(
            (lambda step, total, label: on_stage("summarizing", label))
            if on_stage is not None
            else None
        ),
    )

    if summary_res.used_fallback:
        status = "transcript_only"
        summary_md = ""
    else:
        status = "completed"
        summary_md = summary_res.summary_md

    return meetings_repo.create(
        title,
        duration_s=recording.duration_s,
        language=primary_lang,
        transcript_md=transcript_md,
        summary_md=summary_md,
        status=status,
    )
