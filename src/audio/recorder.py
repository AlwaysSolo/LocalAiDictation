"""Microphone audio recording (sounddevice) and PCM WAV helpers."""

from __future__ import annotations

import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.audio.devices import (
    AudioDeviceError,
    AudioDeviceInfo,
    list_input_devices,
    select_preferred_input_device,
)
from src.audio.silence import compute_rms, normalize_audio, resample_linear

LevelCallback = Callable[[float], None]


@dataclass(frozen=True)
class MicRecorderConfig:
    """Configuration for 16 kHz mono microphone recording."""

    sample_rate: int = 16000
    channels: int = 1
    device_name: str | None = None
    device_hostapi: str | None = None
    device_index: int | None = None
    block_duration_s: float = 0.02
    tail_drain_ms: int = 40


class MicRecorder:
    """Thread-safe microphone recorder yielding 16 kHz mono float32 numpy arrays."""

    def __init__(
        self,
        config: MicRecorderConfig | None = None,
        *,
        on_level: LevelCallback | None = None,
        sounddevice_module: Any | None = None,
    ) -> None:
        self.config = config or MicRecorderConfig()
        self._on_level = on_level
        self._sd = sounddevice_module
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._stream: Any | None = None
        self._active_sample_rate = self.config.sample_rate
        self._selected_device: AudioDeviceInfo | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._stream is not None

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
                index=self.config.device_index or 0,
                name=self.config.device_name or "mock-mic",
                hostapi="mock",
                max_input_channels=1,
                default_samplerate=float(self.config.sample_rate),
                is_default=True,
            )
        raw_devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        devices = list_input_devices(raw_devices=raw_devices, hostapis=hostapis)
        return select_preferred_input_device(
            devices,
            preferred_name=self.config.device_name,
            preferred_hostapi=self.config.device_hostapi,
            preferred_index=self.config.device_index,
        )

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,  # noqa: ARG002 - required by sounddevice callback signature
        time_info: Any,  # noqa: ARG002 - required by sounddevice callback signature
        status: Any,  # noqa: ARG002 - ignored unless needed for telemetry later
    ) -> None:
        chunk = normalize_audio(np.array(indata, copy=True))
        if chunk.size == 0:
            return
        with self._lock:
            self._chunks.append(chunk)
        if self._on_level is not None:
            try:
                self._on_level(compute_rms(chunk))
            except Exception:
                # UI level meter errors must never break recording capture.
                pass

    def _open_stream(self, sd: Any, device: AudioDeviceInfo, sample_rate: int) -> Any:
        blocksize = max(1, int(round(sample_rate * self.config.block_duration_s)))
        return sd.InputStream(
            samplerate=sample_rate,
            channels=self.config.channels,
            dtype="float32",
            device=device.index,
            blocksize=blocksize,
            callback=self._audio_callback,
        )

    def start(self) -> AudioDeviceInfo:
        """Open and start microphone capture, returning the selected device."""
        with self._lock:
            if self._stream is not None:
                return self._selected_device  # type: ignore[return-value]
            self._chunks.clear()

        sd = self._get_sd()
        device = self._resolve_device(sd)

        sample_rate = self.config.sample_rate
        stream: Any
        try:
            stream = self._open_stream(sd, device, sample_rate)
        except Exception as first_exc:
            fallback_rate = int(round(device.default_samplerate))
            if fallback_rate <= 0 or fallback_rate == sample_rate:
                raise AudioDeviceError(
                    f"Failed to open microphone '{device.name}' (index {device.index}): {first_exc}"
                ) from first_exc
            try:
                stream = self._open_stream(sd, device, fallback_rate)
                sample_rate = fallback_rate
            except Exception as second_exc:
                raise AudioDeviceError(
                    f"Failed to open microphone '{device.name}' at {self.config.sample_rate} Hz "
                    f"or {fallback_rate} Hz: {second_exc}"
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
            self._active_sample_rate = sample_rate
            self._selected_device = device
        return device

    def stop(self) -> np.ndarray:
        """Stop capture and return contiguous 1D float32 audio at target sample_rate."""
        with self._lock:
            stream = self._stream
            device = self._selected_device
            active_rate = self._active_sample_rate

        if stream is not None:
            # Give in-flight audio frames a brief moment to reach the callback before stop.
            drain_ms = self.config.tail_drain_ms
            if self._sd is not None and device is not None and device.hostapi == "mock":
                drain_ms = 0
            elif device is not None and device.hostapi == "MME" and drain_ms > 0:
                drain_ms = max(drain_ms, 80)
            if drain_ms > 0:
                time.sleep(drain_ms / 1000.0)

        with self._lock:
            stream = self._stream
            self._stream = None
            active_rate = self._active_sample_rate

        if stream is not None:
            try:
                stream.stop()
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()

        if not chunks:
            return np.empty(0, dtype=np.float32)

        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        if active_rate != self.config.sample_rate:
            audio = resample_linear(audio, active_rate, self.config.sample_rate)
        return np.ascontiguousarray(audio, dtype=np.float32)

    def record_seconds(self, seconds: float) -> np.ndarray:
        """Blocking helper to capture audio for ``seconds`` seconds."""
        if seconds <= 0:
            raise ValueError(f"seconds must be > 0, got {seconds}")
        self.start()
        try:
            time.sleep(seconds)
        finally:
            audio = self.stop()
        return audio

    def __enter__(self) -> MicRecorder:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def write_wav(path: Path | str, audio: np.ndarray, sample_rate: int = 16000) -> Path:
    """Save normalized float32 audio as a 16-bit mono PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = normalize_audio(audio)
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return out_path


def read_wav(
    path: Path | str,
    *,
    target_sample_rate: int | None = 16000,
) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file into 1D float32 mono audio, optionally resampling."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        raw = np.frombuffer(frames, dtype="<i2")
    elif sampwidth == 4:
        raw = np.frombuffer(frames, dtype="<i4")
    elif sampwidth == 1:
        raw = (np.frombuffer(frames, dtype=np.uint8).astype(np.int16) - 128) * 256
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        raw = raw.reshape(-1, channels)

    audio = normalize_audio(raw)
    if target_sample_rate is not None and sample_rate != target_sample_rate:
        audio = resample_linear(audio, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate
    return audio, sample_rate
