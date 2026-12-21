"""Windows WASAPI loopback discovery and silence-safe callback capture (PyAudioWPatch)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.audio.devices import AudioDeviceError
from src.audio.silence import compute_rms, normalize_audio, resample_linear

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
LevelCallback = Callable[[float], None]
ChunkCallback = Callable[[float, float, np.ndarray], None]

_BT_HFP_LOOPBACK_PATTERNS = (
    "hands-free",
    "hfp",
    "ag audio",
    "headset earphone",
    "bthhfenum",
)

_VIRTUAL_LOOPBACK_PATTERNS = (
    "virtual",
    "voice changer",
    "vb-audio",
    "vb-cable",
    "voicemeeter",
    "cable input",
    "nvidia broadcast",
    "mfdriver",
)


@dataclass(frozen=True)
class LoopbackDeviceInfo:
    """Metadata for a Windows WASAPI loopback (system audio) endpoint."""

    index: int
    name: str
    channels: int
    default_samplerate: float
    is_default: bool = False
    is_bluetooth_hfp: bool = False
    is_virtual: bool = False

    @property
    def display_label(self) -> str:
        tags: list[str] = []
        if self.is_default:
            tags.append("Default")
        if self.is_bluetooth_hfp:
            tags.append("BT-HFP — avoid")
        if self.is_virtual:
            tags.append("Virtual")
        suffix = f" [{' | '.join(tags)}]" if tags else ""
        return f"{self.name}{suffix}"


@dataclass(frozen=True)
class TimestampedChunk:
    """One 16 kHz mono audio chunk anchored to a shared ``time.monotonic()`` origin."""

    start_s: float
    end_s: float
    audio: np.ndarray


def _is_bt_hfp_output(name: str) -> bool:
    lowered = name.lower()
    return any(pat in lowered for pat in _BT_HFP_LOOPBACK_PATTERNS)


def _is_virtual_output(name: str) -> bool:
    lowered = name.lower()
    return any(pat in lowered for pat in _VIRTUAL_LOOPBACK_PATTERNS)


def _import_pyaudio() -> Any:
    try:
        import pyaudiowpatch as pyaudio

        return pyaudio
    except Exception as exc:
        raise AudioDeviceError(f"PyAudioWPatch is unavailable: {exc}") from exc


def list_loopback_devices(*, pyaudio_module: Any | None = None) -> list[LoopbackDeviceInfo]:
    """Enumerate Windows WASAPI loopback devices, tagging default, BT-HFP, and virtual."""
    pa_mod = pyaudio_module or _import_pyaudio()
    pa = pa_mod.PyAudio()
    try:
        default_idx: int | None = None
        try:
            default_dev = pa.get_default_wasapi_loopback()
            if isinstance(default_dev, dict) and "index" in default_dev:
                default_idx = int(default_dev["index"])
        except Exception:
            default_idx = None

        devices: list[LoopbackDeviceInfo] = []
        for dev in pa.get_loopback_device_info_generator():
            if not dev.get("isLoopbackDevice", True):
                continue
            idx = int(dev["index"])
            name = str(dev.get("name", f"Loopback {idx}")).strip()
            channels = max(1, int(dev.get("maxInputChannels", 2) or 2))
            sr = float(dev.get("defaultSampleRate", 48000.0) or 48000.0)
            devices.append(
                LoopbackDeviceInfo(
                    index=idx,
                    name=name,
                    channels=channels,
                    default_samplerate=sr,
                    is_default=(default_idx == idx),
                    is_bluetooth_hfp=_is_bt_hfp_output(name),
                    is_virtual=_is_virtual_output(name),
                )
            )
        return devices
    except AudioDeviceError:
        raise
    except Exception as exc:
        raise AudioDeviceError(f"Failed to enumerate WASAPI loopback devices: {exc}") from exc
    finally:
        try:
            pa.terminate()
        except Exception:
            pass


def _loopback_sort_key(dev: LoopbackDeviceInfo) -> tuple[int, int, int, str]:
    return (
        0 if dev.is_default else 1,
        1 if dev.is_bluetooth_hfp else 0,
        1 if dev.is_virtual else 0,
        dev.name.lower(),
    )


def resolve_loopback_device(
    devices: list[LoopbackDeviceInfo],
    *,
    preferred_name: str | None = None,
    preferred_index: int | None = None,
) -> LoopbackDeviceInfo:
    """Resolve loopback device preferring stable name, then index, then active default."""
    if not devices:
        raise AudioDeviceError("No Windows WASAPI loopback devices found.")

    if preferred_name:
        needle = preferred_name.strip().lower()
        exact = [d for d in devices if d.name.strip().lower() == needle]
        matches = exact or [d for d in devices if needle in d.name.lower()]
        if matches:
            return sorted(matches, key=_loopback_sort_key)[0]

    if preferred_index is not None:
        for dev in devices:
            if dev.index == preferred_index:
                return dev
        raise AudioDeviceError(f"Loopback device index {preferred_index} not found.")

    # Prefer active Windows default render endpoint unless it is not present.
    defaults = [d for d in devices if d.is_default]
    if defaults:
        return defaults[0]
    return sorted(devices, key=_loopback_sort_key)[0]


def decode_loopback_bytes(
    in_data: bytes,
    *,
    channels: int,
    sample_format: str,
    src_sample_rate: int,
    dst_sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Decode interleaved raw PyAudio PCM bytes into 16 kHz mono float32 audio."""
    if not in_data:
        return np.empty(0, dtype=np.float32)

    if sample_format == "float32":
        raw = np.frombuffer(in_data, dtype="<f4")
    elif sample_format == "int16":
        raw = np.frombuffer(in_data, dtype="<i2")
    else:
        raise ValueError(f"Unsupported loopback sample format: {sample_format}")

    if raw.size == 0:
        return np.empty(0, dtype=np.float32)

    ch = max(1, int(channels))
    usable = (raw.size // ch) * ch
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    shaped = raw[:usable].reshape(-1, ch) if ch > 1 else raw[:usable]
    mono = normalize_audio(shaped)
    if src_sample_rate != dst_sample_rate:
        mono = resample_linear(mono, src_sample_rate, dst_sample_rate)
    return mono


class LoopbackRecorder:
    """Callback-driven WASAPI loopback recorder resilient to Windows silence stalls.

    Windows stops firing WASAPI loopback callbacks while system audio is silent.
    Using callback mode (never blocking ``stream.read()``) plus monotonic timestamps
    ensures ``stop()`` never hangs and silent gaps stay accurately aligned with the mic.
    """

    def __init__(
        self,
        *,
        preferred_device_name: str | None = None,
        preferred_device_index: int | None = None,
        target_sample_rate: int = TARGET_SAMPLE_RATE,
        on_level: LevelCallback | None = None,
        on_chunk: ChunkCallback | None = None,
        pyaudio_module: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        stop_timeout_s: float = 2.0,
    ) -> None:
        self._preferred_name = preferred_device_name
        self._preferred_index = preferred_device_index
        self._target_sr = target_sample_rate
        self._on_level = on_level
        self._on_chunk = on_chunk
        self._pa_mod = pyaudio_module
        self._clock = clock
        self._stop_timeout_s = max(0.2, float(stop_timeout_s))

        self._lock = threading.Lock()
        self._stopping = False
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._selected_device: LoopbackDeviceInfo | None = None
        self._origin_ts: float = 0.0
        self._last_callback_ts: float = 0.0
        self._chunks: list[TimestampedChunk] = []

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._stream is not None and not self._stopping

    @property
    def selected_device(self) -> LoopbackDeviceInfo | None:
        return self._selected_device

    @property
    def last_callback_ts(self) -> float:
        with self._lock:
            return self._last_callback_ts

    def start(self, *, origin_monotonic: float | None = None) -> LoopbackDeviceInfo:
        """Open WASAPI loopback stream in callback mode."""
        with self._lock:
            if self._stream is not None:
                return self._selected_device  # type: ignore[return-value]
            self._chunks.clear()
            self._stopping = False

        pa_mod = self._pa_mod or _import_pyaudio()
        devices = list_loopback_devices(pyaudio_module=pa_mod)
        device = resolve_loopback_device(
            devices,
            preferred_name=self._preferred_name,
            preferred_index=self._preferred_index,
        )

        pa = pa_mod.PyAudio()
        src_sr = int(round(device.default_samplerate))
        channels = max(1, device.channels)
        frames_per_buffer = max(256, int(round(src_sr * 0.05)))
        origin_ts = self._clock() if origin_monotonic is None else float(origin_monotonic)

        def _make_callback(fmt_name: str, continue_flag: Any, complete_flag: Any) -> Callable[..., tuple[None, Any]]:
            def _callback(
                in_data: bytes,
                frame_count: int,  # noqa: ARG001 - required by PyAudio signature
                time_info: Any,  # noqa: ARG001
                status_flags: int,  # noqa: ARG001
            ) -> tuple[None, Any]:
                with self._lock:
                    if self._stopping:
                        return None, complete_flag
                now = self._clock()
                mono = decode_loopback_bytes(
                    in_data,
                    channels=channels,
                    sample_format=fmt_name,
                    src_sample_rate=src_sr,
                    dst_sample_rate=self._target_sr,
                )
                if mono.size == 0:
                    return None, continue_flag
                dur_s = mono.size / float(self._target_sr)
                end_s = max(dur_s, now - origin_ts)
                start_s = max(0.0, end_s - dur_s)
                chunk = TimestampedChunk(start_s=start_s, end_s=end_s, audio=mono)
                with self._lock:
                    if self._stopping:
                        return None, complete_flag
                    self._last_callback_ts = now
                    self._chunks.append(chunk)
                if self._on_chunk is not None:
                    try:
                        self._on_chunk(start_s, end_s, mono)
                    except Exception:
                        pass
                if self._on_level is not None:
                    try:
                        self._on_level(compute_rms(mono))
                    except Exception:
                        pass
                return None, continue_flag

            return _callback

        format_candidates: list[tuple[str, Any]] = [
            ("float32", pa_mod.paFloat32),
            ("int16", pa_mod.paInt16),
        ]
        stream: Any | None = None
        last_exc: Exception | None = None
        for fmt_name, pa_fmt in format_candidates:
            try:
                cb = _make_callback(fmt_name, pa_mod.paContinue, pa_mod.paComplete)
                stream = pa.open(
                    format=pa_fmt,
                    channels=channels,
                    rate=src_sr,
                    frames_per_buffer=frames_per_buffer,
                    input=True,
                    input_device_index=device.index,
                    stream_callback=cb,
                )
                break
            except Exception as exc:
                last_exc = exc
                stream = None

        if stream is None:
            try:
                pa.terminate()
            except Exception:
                pass
            raise AudioDeviceError(
                f"Failed to open WASAPI loopback '{device.name}' (index {device.index}): {last_exc}"
            ) from last_exc

        try:
            stream.start_stream()
        except Exception as exc:
            try:
                stream.close()
            except Exception:
                pass
            try:
                pa.terminate()
            except Exception:
                pass
            raise AudioDeviceError(f"Failed to start WASAPI loopback '{device.name}': {exc}") from exc

        with self._lock:
            self._pa = pa
            self._stream = stream
            self._selected_device = device
            self._origin_ts = origin_ts
            self._last_callback_ts = origin_ts
        return device

    def stop(self) -> list[TimestampedChunk]:
        """Timeout-safe stop returning all captured timestamped 16 kHz mono chunks."""
        with self._lock:
            self._stopping = True
            stream = self._stream
            pa = self._pa
            self._stream = None
            self._pa = None

        if stream is not None or pa is not None:
            closed_ok = threading.Event()

            def _teardown() -> None:
                try:
                    if stream is not None:
                        try:
                            stream.stop_stream()
                        finally:
                            stream.close()
                except Exception as exc:
                    logger.debug("WASAPI loopback teardown warning: %s", exc)
                finally:
                    if pa is not None:
                        try:
                            pa.terminate()
                        except Exception:
                            pass
                    closed_ok.set()

            teardown_thread = threading.Thread(
                target=_teardown,
                daemon=True,
                name="localflow-loopback-stop",
            )
            teardown_thread.start()
            if not closed_ok.wait(timeout=self._stop_timeout_s):
                logger.warning(
                    "WASAPI loopback stream teardown exceeded %.1fs (system silence quirk); continuing.",
                    self._stop_timeout_s,
                )

        with self._lock:
            chunks = list(self._chunks)
            self._chunks.clear()
        return chunks
