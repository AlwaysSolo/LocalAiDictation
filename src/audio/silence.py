"""Audio normalization, RMS calculation, silence gating, and trimming."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SilenceConfig:
    """Thresholds controlling silence gating and pre-detection trimming."""

    sample_rate: int = 16000
    min_duration_s: float = 0.30
    silence_rms_threshold: float = 0.0015
    frame_rms_threshold: float = 0.002
    frame_ms: int = 30
    pad_ms: int = 450
    min_voiced_frames: int = 2


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Convert arbitrary PCM/float audio into contiguous 1D float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    # Scale integer PCM BEFORE averaging channels (np.mean promotes int to float64).
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        # Handle both (samples, channels) and (channels, samples) conservatively.
        if arr.shape[1] <= 8:
            arr = arr.mean(axis=1)
        elif arr.shape[0] <= 8:
            arr = arr.mean(axis=0)
        else:
            arr = arr.reshape(-1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def compute_rms(audio: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a normalized signal."""
    samples = normalize_audio(audio)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1D float32 audio (fast anti-aliased decimation for integer ratios)."""
    samples = normalize_audio(audio)
    if samples.size == 0 or src_rate == dst_rate:
        return samples
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Invalid sample rates: src={src_rate}, dst={dst_rate}")

    # Fast exact integer downsampling (e.g. 48 kHz WASAPI -> 16 kHz Whisper = 3:1).
    if src_rate > dst_rate and src_rate % dst_rate == 0:
        factor = src_rate // dst_rate
        usable = (samples.size // factor) * factor
        if usable > 0:
            decimated = samples[:usable].reshape(-1, factor).mean(axis=1)
            return np.ascontiguousarray(decimated, dtype=np.float32)

    duration = samples.size / float(src_rate)
    target_len = max(1, int(round(duration * dst_rate)))
    src_positions = np.linspace(0.0, float(samples.size - 1), num=target_len, dtype=np.float64)
    src_indices = np.arange(samples.size, dtype=np.float64)
    resampled = np.interp(src_positions, src_indices, samples.astype(np.float64))
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _frame_voiced_indices(samples: np.ndarray, config: SilenceConfig) -> tuple[np.ndarray, int]:
    """Return indices of voiced frames using a soft-tail-safe adaptive floor."""
    frame_len = max(1, int(round(config.sample_rate * config.frame_ms / 1000.0)))
    if samples.size == 0:
        return np.empty(0, dtype=np.int64), frame_len

    num_frames = int(np.ceil(samples.size / frame_len))
    padded_len = num_frames * frame_len
    if padded_len > samples.size:
        padded = np.pad(samples, (0, padded_len - samples.size), mode="constant")
    else:
        padded = samples

    frames = padded.reshape(num_frames, frame_len)
    rms_per_frame = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    threshold = config.frame_rms_threshold
    if rms_per_frame.size >= 10:
        # Adapt gently to ambient hum while capping so soft trailing words stay intact.
        noise_floor = float(np.percentile(rms_per_frame, 10))
        threshold = max(threshold, min(0.006, noise_floor * 3.0))
    voiced = np.flatnonzero(rms_per_frame >= threshold)
    return voiced, frame_len


def find_speech_bounds(
    audio: np.ndarray,
    config: SilenceConfig | None = None,
) -> tuple[int, int] | None:
    """Locate ``(start_sample, end_sample)`` around voiced speech with padding."""
    cfg = config or SilenceConfig()
    samples = normalize_audio(audio)
    voiced, frame_len = _frame_voiced_indices(samples, cfg)
    if voiced.size < cfg.min_voiced_frames:
        return None

    pad_samples = max(0, int(round(cfg.sample_rate * cfg.pad_ms / 1000.0)))
    start = max(0, int(voiced[0]) * frame_len - pad_samples)
    end = min(samples.size, (int(voiced[-1]) + 1) * frame_len + pad_samples)
    if end <= start:
        return None
    return start, end


def is_silent_or_too_short(
    audio: np.ndarray,
    config: SilenceConfig | None = None,
) -> tuple[bool, str | None]:
    """Return ``(should_skip, reason)`` to gate Whisper away from silent/short clips."""
    cfg = config or SilenceConfig()
    samples = normalize_audio(audio)
    if samples.size == 0:
        return True, "empty"

    duration_s = samples.size / float(cfg.sample_rate)
    if duration_s < cfg.min_duration_s:
        return True, "too_short"

    rms = compute_rms(samples)
    if rms < cfg.silence_rms_threshold:
        return True, "below_rms_threshold"

    if find_speech_bounds(samples, cfg) is None:
        return True, "no_voiced_frames"

    return False, None


def trim_silence(
    audio: np.ndarray,
    config: SilenceConfig | None = None,
) -> np.ndarray:
    """Trim leading and trailing silence while preserving configured edge padding."""
    cfg = config or SilenceConfig()
    samples = normalize_audio(audio)
    bounds = find_speech_bounds(samples, cfg)
    if bounds is None:
        return np.empty(0, dtype=np.float32)
    start, end = bounds
    return np.ascontiguousarray(samples[start:end], dtype=np.float32)
