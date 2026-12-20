"""Unit tests for Phase 1 CUDA DLL bootstrapper, EN/FA language filter, and WhisperService."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.audio.silence import SilenceConfig
from src.stt.cli_test import build_parser
from src.stt.cuda_env import bootstrap_cuda_dlls, discover_cuda_bin_dirs
from src.stt.language import choose_language_from_probs, normalize_language_mode
from src.stt.whisper_service import WhisperConfig, WhisperService


def _speech_clip(lead_s: float = 0.6, speech_s: float = 0.5, trail_s: float = 0.6) -> np.ndarray:
    sr = 16000
    t = np.arange(int(speech_s * sr), dtype=np.float32) / sr
    return np.concatenate(
        [
            np.zeros(int(lead_s * sr), dtype=np.float32),
            (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32),
            np.zeros(int(trail_s * sr), dtype=np.float32),
        ]
    )


@dataclass
class _FakeSegment:
    start: float
    end: float
    text: str


class _FakeWhisperModel:
    def __init__(
        self,
        *,
        probs: list[tuple[str, float]] | None = None,
        texts: list[str] | None = None,
        fail_on_transcribe: bool = False,
    ) -> None:
        self.probs = probs or [("en", 0.9), ("fa", 0.05), ("fr", 0.05)]
        self.texts = texts or ["Hello world."]
        self.fail_on_transcribe = fail_on_transcribe
        self.detect_calls: list[np.ndarray] = []
        self.transcribe_calls: list[dict[str, Any]] = []

    def detect_language(self, audio: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        self.detect_calls.append(audio)
        top_lang, top_prob = max(self.probs, key=lambda p: p[1])
        return top_lang, top_prob, self.probs

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        if self.fail_on_transcribe:
            raise RuntimeError("CUDA out of memory")
        self.transcribe_calls.append({"audio_len": audio.size, **kwargs})

        def _gen() -> Any:
            for idx, txt in enumerate(self.texts):
                yield _FakeSegment(start=float(idx), end=float(idx + 1), text=txt)

        return _gen(), {"language": kwargs.get("language")}


def test_cuda_env_discovers_and_registers_dirs_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    # Non-bin folder should be ignored.
    (tmp_path / "nvidia" / "misc" / "include").mkdir(parents=True)

    discovered = discover_cuda_bin_dirs(site_packages=[tmp_path], include_cuda_path=False)
    assert discovered == [cublas_bin, cudnn_bin]

    added_via_os: list[str] = []

    def _fake_add_dll_directory(path: str) -> object:
        added_via_os.append(path)
        if "cudnn" in path:
            raise OSError("permission denied")
        return object()

    monkeypatch.setattr(os, "add_dll_directory", _fake_add_dll_directory, raising=False)
    monkeypatch.setenv("PATH", "C:\\Windows\\System32")

    res = bootstrap_cuda_dlls(site_packages=[tmp_path], include_cuda_path=False, force=True)
    assert res.added_dirs == (cublas_bin,)
    assert str(cublas_bin.resolve()) in os.environ["PATH"]
    assert len(added_via_os) == 2

    # Second call with same dir and force=False should not duplicate.
    res2 = bootstrap_cuda_dlls(site_packages=[tmp_path], include_cuda_path=False, force=False)
    assert res2.added_dirs == ()


def test_language_restriction_en_fa_only() -> None:
    assert normalize_language_mode(" AUTO_EN_FA ") == "auto_en_fa"
    assert normalize_language_mode("fa") == "fa"
    with pytest.raises(ValueError):
        normalize_language_mode("ar")

    # Forced modes ignore probability lists completely.
    forced_fa = choose_language_from_probs("fa", [("en", 0.99)])
    assert forced_fa.language == "fa"
    assert forced_fa.confidence == 1.0

    # Higher probability for Arabic MUST be ignored; Farsi beats English.
    decision_fa = choose_language_from_probs(
        "auto_en_fa",
        [("ar", 0.70), ("fa", 0.20), ("en", 0.05), ("ur", 0.05)],
    )
    assert decision_fa.language == "fa"
    assert decision_fa.raw_top_language == "ar"
    assert np.isclose(decision_fa.confidence, 0.80)

    # Higher probability for German MUST be ignored; English beats Farsi.
    decision_en = choose_language_from_probs(
        "auto_en_fa",
        {"de": 0.80, "en": 0.15, "fa": 0.05},
    )
    assert decision_en.language == "en"
    assert decision_en.raw_top_language == "de"

    # Zero mass on en/fa defaults conservatively to en with 0 confidence.
    decision_none = choose_language_from_probs("auto_en_fa", [("ja", 0.99)])
    assert decision_none.language == "en"
    assert decision_none.confidence == 0.0


def test_whisper_service_silence_gate_skips_loading_model() -> None:
    calls = 0

    def _factory(cfg: WhisperConfig, device: str, compute_type: str) -> Any:
        nonlocal calls
        calls += 1
        return _FakeWhisperModel()

    service = WhisperService(model_factory=_factory)
    assert service.is_loaded is False

    res = service.transcribe(np.zeros(16000, dtype=np.float32))
    assert res.skipped is True
    assert res.skip_reason == "below_rms_threshold"
    assert calls == 0
    assert service.is_loaded is False


def test_whisper_service_trims_before_detect_preserves_zwnj_and_guard_flags() -> None:
    fake_model = _FakeWhisperModel(
        probs=[("ar", 0.65), ("fa", 0.30), ("en", 0.05)],
        texts=["سلام،", "می\u200cخواهم تست کنم."],
    )
    load_devices: list[tuple[str, str]] = []

    def _factory(cfg: WhisperConfig, device: str, compute_type: str) -> Any:
        load_devices.append((device, compute_type))
        return fake_model

    cfg = WhisperConfig(
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        language_mode="auto_en_fa",
        silence_config=SilenceConfig(pad_ms=100),
    )
    service = WhisperService(cfg, model_factory=_factory)
    clip = _speech_clip(lead_s=1.0, speech_s=0.5, trail_s=1.0)  # 2.5s raw -> ~0.7s trimmed

    res = service.transcribe(clip, initial_prompt="LocalFlow, می\u200cخواهم")
    assert load_devices == [("cpu", "int8")]
    assert res.skipped is False
    assert res.language == "fa"
    assert res.raw_top_language == "ar"
    assert res.text == "سلام، می\u200cخواهم تست کنم."
    assert "\u200c" in res.text
    assert res.trimmed_duration_s < res.duration_s
    # detect_language received the trimmed clip, not raw 40,000 samples.
    assert len(fake_model.detect_calls) == 1
    assert fake_model.detect_calls[0].size < clip.size
    # condition_on_previous_text=False enforced; initial_prompt passed through.
    assert fake_model.transcribe_calls[0]["condition_on_previous_text"] is False
    assert fake_model.transcribe_calls[0]["language"] == "fa"
    assert fake_model.transcribe_calls[0]["initial_prompt"] == "LocalFlow, می\u200cخواهم"

    # Forced mode skips detect_language entirely and reuses cached model.
    res2 = service.transcribe(clip, language_mode="en")
    assert res2.language == "en"
    assert len(load_devices) == 1
    assert len(fake_model.detect_calls) == 1


def test_whisper_service_cuda_fallbacks_on_load_and_inference_errors() -> None:
    # 1. Load-time CUDA failure -> CPU int8 fallback.
    attempts: list[tuple[str, str]] = []

    def _load_fail_factory(cfg: WhisperConfig, device: str, compute_type: str) -> Any:
        attempts.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("cublas64_12.dll missing")
        return _FakeWhisperModel(texts=["Fallback works."])

    svc = WhisperService(WhisperConfig(device="cuda", compute_type="int8"), model_factory=_load_fail_factory)
    res = svc.transcribe(_speech_clip())
    assert attempts == [("cuda", "int8"), ("cpu", "int8")]
    assert res.fallback_used is True
    assert res.device_used == "cpu"
    assert res.compute_type_used == "int8"
    assert res.warning is not None
    assert res.text == "Fallback works."

    # 2. Inference-time CUDA failure -> reload CPU int8 fallback.
    attempts2: list[tuple[str, str]] = []

    def _infer_fail_factory(cfg: WhisperConfig, device: str, compute_type: str) -> Any:
        attempts2.append((device, compute_type))
        if device == "cuda":
            return _FakeWhisperModel(fail_on_transcribe=True)
        return _FakeWhisperModel(texts=["Recovered on CPU."])

    svc2 = WhisperService(WhisperConfig(device="cuda", compute_type="int8"), model_factory=_infer_fail_factory)
    res2 = svc2.transcribe(_speech_clip())
    assert attempts2 == [("cuda", "int8"), ("cpu", "int8")]
    assert res2.fallback_used is True
    assert res2.device_used == "cpu"
    assert res2.text == "Recovered on CPU."


def test_whisper_service_idle_auto_unload_and_manual_unload() -> None:
    service = WhisperService(
        WhisperConfig(idle_unload_seconds=0.15),
        model_factory=lambda cfg, dev, ct: _FakeWhisperModel(),
    )
    service.load()
    assert service.is_loaded is True

    time.sleep(0.30)
    assert service.is_loaded is False

    service.load()
    assert service.is_loaded is True
    service.unload()
    assert service.is_loaded is False


def test_cli_parser_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["--seconds", "5", "--mode", "fa", "--benchmark", "--save-wav", "data/fa.wav"]
    )
    assert args.seconds == 5.0
    assert args.mode == "fa"
    assert args.benchmark is True
    assert args.save_wav == Path("data/fa.wav")
