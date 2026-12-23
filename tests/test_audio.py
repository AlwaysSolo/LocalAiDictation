"""Unit tests for Phase 1 audio device selection, silence gating, and recording."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.audio.devices import (
    AudioDeviceError,
    list_input_devices,
    select_preferred_input_device,
)
from src.audio.recorder import MicRecorder, MicRecorderConfig, read_wav, write_wav
from src.audio.silence import (
    SilenceConfig,
    compute_rms,
    is_silent_or_too_short,
    normalize_audio,
    resample_linear,
    trim_silence,
)


def _make_speech_clip(
    *,
    lead_s: float = 0.5,
    speech_s: float = 0.6,
    trail_s: float = 0.5,
    sample_rate: int = 16000,
    amp: float = 0.25,
) -> np.ndarray:
    lead = np.zeros(int(lead_s * sample_rate), dtype=np.float32)
    t = np.arange(int(speech_s * sample_rate), dtype=np.float32) / sample_rate
    speech = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    trail = np.zeros(int(trail_s * sample_rate), dtype=np.float32)
    return np.concatenate([lead, speech, trail])


def _sample_windows_devices() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hostapis = [
        {"name": "MME"},
        {"name": "Windows DirectSound"},
        {"name": "Windows WASAPI"},
        {"name": "Windows WDM-KS"},
    ]
    raw_devices = [
        {"name": "Microsoft Sound Mapper - Input", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
        {"name": "Microphone (WH-XB900N)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 44100.0},
        {"name": "Microphone (USB2.0 Device)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 44100.0},
        {"name": "Microphone (Voice Changer Virtual Audio Device (WDM))", "hostapi": 0, "max_input_channels": 2, "default_samplerate": 44100.0},
        {"name": "Speakers (Realtek)", "hostapi": 0, "max_input_channels": 0, "default_samplerate": 48000.0},
        {"name": "Microphone (USB2.0 Device)", "hostapi": 2, "max_input_channels": 1, "default_samplerate": 48000.0},
        {"name": "Microphone (USB2.0 Device)", "hostapi": 3, "max_input_channels": 1, "default_samplerate": 48000.0},
        {"name": "Headset (@System32\\drivers\\bthhfenum.sys,#2;%1 Hands-Free%0\r\n;(WH-XB900N))", "hostapi": 3, "max_input_channels": 1, "default_samplerate": 16000.0},
    ]
    return raw_devices, hostapis


def test_list_and_select_prefers_usb_wasapi_over_bt_virtual_and_wdmks() -> None:
    raw_devices, hostapis = _sample_windows_devices()
    devices = list_input_devices(raw_devices=raw_devices, hostapis=hostapis, default_input_index=1)

    # Output-only speaker endpoint must be excluded.
    assert all("Speakers" not in d.name for d in devices)

    by_idx = {d.index: d for d in devices}
    assert by_idx[0].is_mapper is True
    assert by_idx[1].is_default is True
    assert by_idx[1].is_bluetooth_hfp is True
    assert by_idx[3].is_virtual is True
    assert by_idx[2].is_virtual is False
    assert by_idx[2].is_bluetooth_hfp is False

    preferred = select_preferred_input_device(devices)
    assert preferred.index == 5
    assert preferred.name == "Microphone (USB2.0 Device)"
    assert preferred.hostapi == "Windows WASAPI"


def test_select_device_prefers_name_and_hostapi_even_when_indices_swap() -> None:
    raw_devices, hostapis = _sample_windows_devices()
    devices = list_input_devices(raw_devices=raw_devices, hostapis=hostapis)

    # Simulate Windows swapping indices: name + hostapi takes precedence over stale index.
    assert (
        select_preferred_input_device(
            devices,
            preferred_name="Microphone (USB2.0 Device)",
            preferred_hostapi="Windows WASAPI",
            preferred_index=2,
        ).index
        == 5
    )
    assert select_preferred_input_device(devices, preferred_name="usb2.0").index == 5
    assert select_preferred_input_device(devices, preferred_index=2).index == 2

    with pytest.raises(AudioDeviceError):
        select_preferred_input_device([])
    with pytest.raises(AudioDeviceError):
        select_preferred_input_device(devices, preferred_index=999)


def test_normalize_rms_and_resample() -> None:
    assert normalize_audio(np.array([], dtype=np.float32)).size == 0
    assert compute_rms(np.zeros(100, dtype=np.float32)) == 0.0

    int16_stereo = np.full((160, 2), 16384, dtype=np.int16)
    mono = normalize_audio(int16_stereo)
    assert mono.dtype == np.float32
    assert mono.shape == (160,)
    assert np.isclose(compute_rms(mono), 0.5, atol=1e-2)

    clipped = normalize_audio(np.array([-2.0, 0.5, 3.0], dtype=np.float64))
    assert np.allclose(clipped, [-1.0, 0.5, 1.0])

    clip_48k = np.sin(2.0 * np.pi * 440.0 * np.arange(48000) / 48000.0).astype(np.float32)
    clip_16k = resample_linear(clip_48k, 48000, 16000)
    assert clip_16k.shape == (16000,)
    assert clip_16k.dtype == np.float32

    with pytest.raises(ValueError):
        resample_linear(clip_16k, 0, 16000)


def test_silence_gate_and_trim_silence() -> None:
    cfg = SilenceConfig(sample_rate=16000, min_duration_s=0.30, pad_ms=100)

    assert is_silent_or_too_short(np.array([], dtype=np.float32), cfg) == (True, "empty")
    assert is_silent_or_too_short(np.full(1600, 0.1, dtype=np.float32), cfg) == (True, "too_short")
    assert is_silent_or_too_short(np.full(16000, 0.001, dtype=np.float32), cfg) == (True, "below_rms_threshold")

    # Single tiny click has high overall RMS if loud enough, but only 1 voiced frame.
    spike = np.zeros(16000, dtype=np.float32)
    spike[:200] = 0.9
    assert is_silent_or_too_short(spike, cfg) == (True, "no_voiced_frames")

    clip = _make_speech_clip(lead_s=1.0, speech_s=0.5, trail_s=1.0, sample_rate=16000)
    assert is_silent_or_too_short(clip, cfg) == (False, None)

    trimmed = trim_silence(clip, cfg)
    # 0.5s speech + 0.1s pad on each side ~ 0.7s (allow small frame rounding tolerance).
    trimmed_s = trimmed.size / 16000.0
    assert 0.65 <= trimmed_s <= 0.80


def test_default_silence_config_preserves_soft_trailing_words() -> None:
    sr = 16000
    t_loud = np.arange(int(1.0 * sr), dtype=np.float32) / sr
    t_soft = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    noise = np.full(int(0.5 * sr), 0.0003, dtype=np.float32)
    loud = (0.08 * np.sin(2.0 * np.pi * 220.0 * t_loud)).astype(np.float32)
    # RMS ~ 0.0046 (would have been clipped by old 0.008 threshold).
    soft_tail = (0.0065 * np.sin(2.0 * np.pi * 220.0 * t_soft)).astype(np.float32)
    trail_silence = np.zeros(int(2.0 * sr), dtype=np.float32)
    clip = np.concatenate([noise, loud, soft_tail, trail_silence])

    cfg = SilenceConfig()
    trimmed = trim_silence(clip, cfg)
    # Speech runs from 0.5s to 2.7s (2.2s); trimmed audio must retain all of the soft tail.
    assert trimmed.size / sr >= 2.5
    # End of trimmed clip must reach past the soft tail + padding (at least 3.0s into raw clip).
    assert trimmed.size >= int(2.6 * sr)


def test_fast_integer_ratio_decimation_48k_to_16k() -> None:
    t = np.arange(48000, dtype=np.float32) / 48000.0
    wave_48k = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wave_16k = resample_linear(wave_48k, 48000, 16000)
    assert wave_16k.shape == (16000,)
    assert wave_16k.dtype == np.float32
    assert np.isclose(compute_rms(wave_16k), compute_rms(wave_48k), atol=0.01)


def test_wav_round_trip_and_stereo_resample(tmp_path: Path) -> None:
    audio = _make_speech_clip(lead_s=0.1, speech_s=0.4, trail_s=0.1, sample_rate=16000)
    wav_path = write_wav(tmp_path / "nested" / "sample.wav", audio, sample_rate=16000)
    loaded, sr = read_wav(wav_path, target_sample_rate=16000)
    assert sr == 16000
    assert loaded.shape == audio.shape
    assert np.allclose(loaded, audio, atol=1e-3)

    # 48 kHz mono -> auto-resampled to 16 kHz.
    audio_48k = _make_speech_clip(lead_s=0.1, speech_s=0.4, trail_s=0.1, sample_rate=48000)
    wav_48k = write_wav(tmp_path / "sample_48k.wav", audio_48k, sample_rate=48000)
    loaded_16k, sr2 = read_wav(wav_48k, target_sample_rate=16000)
    assert sr2 == 16000
    assert abs(loaded_16k.size - audio.size) <= 2


class _FakeStream:
    def __init__(self, callback: Any, samplerate: int) -> None:
        self.callback = callback
        self.samplerate = samplerate
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True
        chunk = np.full((int(self.samplerate * 0.1), 1), 0.2, dtype=np.float32)
        self.callback(chunk, chunk.shape[0], None, None)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeSoundDevice:
    def __init__(self, *, reject_16k: bool = False, fail_all: bool = False) -> None:
        self.reject_16k = reject_16k
        self.fail_all = fail_all
        self.opened_rates: list[int] = []

    def query_devices(self) -> list[dict[str, Any]]:
        return [
            {"name": "Microphone (USB2.0 Device)", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000.0},
        ]

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": "Windows WASAPI"}]

    def InputStream(self, *, samplerate: int, callback: Any, **kwargs: Any) -> _FakeStream:  # noqa: N802
        self.opened_rates.append(samplerate)
        if self.fail_all:
            raise RuntimeError("device unplugged")
        if self.reject_16k and samplerate == 16000:
            raise RuntimeError("invalid sample rate")
        return _FakeStream(callback, samplerate)


def test_mic_recorder_fallback_resample_and_error_handling() -> None:
    levels: list[float] = []

    def _on_level(rms: float) -> None:
        levels.append(rms)
        if len(levels) == 1:
            raise RuntimeError("meter error should not crash capture")

    fake_sd = _FakeSoundDevice(reject_16k=True)
    recorder = MicRecorder(
        MicRecorderConfig(sample_rate=16000),
        on_level=_on_level,
        sounddevice_module=fake_sd,
    )
    device = recorder.start()
    assert device.name == "Microphone (USB2.0 Device)"
    assert recorder.is_recording is True
    assert fake_sd.opened_rates == [16000, 48000]

    captured = recorder.stop()
    assert recorder.is_recording is False
    # 0.1s at 48 kHz resampled back to 16 kHz -> 1600 samples.
    assert captured.shape == (1600,)
    assert np.isclose(compute_rms(captured), 0.2, atol=1e-2)
    assert len(levels) == 1

    broken_recorder = MicRecorder(sounddevice_module=_FakeSoundDevice(fail_all=True))
    with pytest.raises(AudioDeviceError):
        broken_recorder.start()
