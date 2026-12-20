"""CLI recording and STT benchmark tool for Phase 1 verification.

Examples:
    .\\.venv\\Scripts\\python.exe -m src.stt.cli_test --list-devices
    .\\.venv\\Scripts\\python.exe -m src.stt.cli_test --seconds 5 --mode auto_en_fa --save-wav data\\sample_en.wav
    .\\.venv\\Scripts\\python.exe -m src.stt.cli_test --input-wav data\\sample_en.wav --benchmark
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.audio.devices import list_input_devices, select_preferred_input_device
from src.audio.recorder import MicRecorder, MicRecorderConfig, read_wav, write_wav
from src.audio.silence import compute_rms
from src.stt.cuda_env import bootstrap_cuda_dlls, get_missing_cuda_dlls
from src.stt.language import LanguageMode
from src.stt.whisper_service import DEFAULT_MODEL_NAME, ComputeDevice, WhisperConfig, WhisperService


@dataclass(frozen=True)
class BenchmarkCandidate:
    """STT model/device configuration compared by ``--benchmark``."""

    label: str
    model_name: str
    device: ComputeDevice
    compute_type: str
    cpu_threads: int = 8


BENCHMARK_CANDIDATES: tuple[BenchmarkCandidate, ...] = (
    BenchmarkCandidate(
        label="turbo cpu int8",
        model_name=DEFAULT_MODEL_NAME,
        device="cpu",
        compute_type="int8",
        cpu_threads=8,
    ),
    BenchmarkCandidate(
        label="turbo cuda int8",
        model_name=DEFAULT_MODEL_NAME,
        device="cuda",
        compute_type="int8",
    ),
    BenchmarkCandidate(
        label="small cuda int8",
        model_name="Systran/faster-whisper-small",
        device="cuda",
        compute_type="int8",
    ),
)


def _configure_utf8_console() -> None:
    """Ensure Farsi/Unicode text prints safely in Windows cmd/PowerShell."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _get_process_rss_mb() -> float:
    """Return current process RSS memory in MiB without extra dependencies."""
    if sys.platform != "win32":
        return 0.0
    try:
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle,
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            return 0.0
        return counters.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _get_gpu_vram_used_mb() -> int | None:
    """Query used GPU memory in MiB via ``nvidia-smi``, if available."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


def _print_devices() -> None:
    devices = list_input_devices()
    if not devices:
        print("No audio input devices found.")
        return
    preferred = select_preferred_input_device(devices)
    print("Available audio input devices:")
    for dev in devices:
        tags: list[str] = []
        if dev.index == preferred.index:
            tags.append("PREFERRED")
        if dev.is_default:
            tags.append("OS-DEFAULT")
        if dev.is_virtual:
            tags.append("VIRTUAL")
        if dev.is_bluetooth_hfp:
            tags.append("BT-HFP")
        if dev.is_mapper:
            tags.append("MAPPER")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        print(
            f"  [{dev.index:>2}] {dev.name} | {dev.hostapi} | "
            f"ch={dev.max_input_channels} | sr={int(dev.default_samplerate)}{tag_str}"
        )


def _acquire_audio(args: argparse.Namespace) -> np.ndarray:
    if args.input_wav:
        audio, sr = read_wav(args.input_wav, target_sample_rate=16000)
        print(
            f"Loaded WAV: {args.input_wav} "
            f"({audio.size / sr:.2f}s, rms={compute_rms(audio):.4f})"
        )
        return audio

    recorder = MicRecorder(
        MicRecorderConfig(
            sample_rate=16000,
            device_name=args.device_name,
            device_hostapi=args.device_hostapi,
            device_index=args.device_index,
        )
    )
    device = recorder.start()
    print(f"Recording {args.seconds:.1f}s from [{device.index}] {device.name} ({device.hostapi})...")
    print("Speak now!")
    import time

    try:
        time.sleep(args.seconds)
    finally:
        audio = recorder.stop()
    print(f"Captured {audio.size / 16000.0:.2f}s (rms={compute_rms(audio):.4f}).")

    if args.save_wav:
        out_path = write_wav(args.save_wav, audio, sample_rate=16000)
        print(f"Saved WAV to: {out_path}")
    return audio


def _run_single(
    audio: np.ndarray,
    *,
    model_name: str,
    device: ComputeDevice,
    compute_type: str,
    cpu_threads: int,
    mode: LanguageMode,
    initial_prompt: str | None = None,
) -> None:
    vram_before = _get_gpu_vram_used_mb()
    rss_before = _get_process_rss_mb()

    service = WhisperService(
        WhisperConfig(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            language_mode=mode,
        )
    )
    try:
        result = service.transcribe(audio, language_mode=mode, initial_prompt=initial_prompt)
        vram_loaded = _get_gpu_vram_used_mb()
        rss_loaded = _get_process_rss_mb()
    finally:
        service.unload()
    vram_after = _get_gpu_vram_used_mb()

    print("\n=== Transcription Result ===")
    if result.warning:
        print(f"WARNING: {result.warning}")
    if result.skipped:
        print(f"SKIPPED ({result.skip_reason}) — duration={result.duration_s:.2f}s")
        return

    rtf = result.transcribe_time_s / result.trimmed_duration_s if result.trimmed_duration_s > 0 else 0.0
    print(f"Model      : {model_name}")
    print(f"Backend    : {result.device_used} / {result.compute_type_used}" + (" (FALLBACK)" if result.fallback_used else ""))
    print(
        f"Language   : {result.language} (conf={result.language_confidence:.2f}, "
        f"en={result.en_prob:.2f}, fa={result.fa_prob:.2f}, raw_top={result.raw_top_language})"
    )
    print(
        f"Duration   : raw={result.duration_s:.2f}s, trimmed={result.trimmed_duration_s:.2f}s"
    )
    print(
        f"Latency    : load={result.load_time_s:.2f}s, transcribe={result.transcribe_time_s:.2f}s, RTF={rtf:.2f}"
    )
    if rss_before > 0:
        print(f"RAM (RSS)  : {rss_before:.0f} MiB -> {rss_loaded:.0f} MiB (+{rss_loaded - rss_before:.0f} MiB)")
    if vram_before is not None and vram_loaded is not None:
        after_str = f" -> unloaded={vram_after} MiB" if vram_after is not None else ""
        print(
            f"GPU VRAM   : {vram_before} MiB -> {vram_loaded} MiB "
            f"(+{vram_loaded - vram_before} MiB){after_str}"
        )
    print(f"Transcript : {result.text}")


def _run_benchmark(audio: np.ndarray, mode: LanguageMode) -> None:
    bootstrap_cuda_dlls()
    missing_dlls = get_missing_cuda_dlls()
    if missing_dlls:
        print(
            "NOTE: Missing CUDA runtime DLLs on search path: "
            + ", ".join(missing_dlls)
        )
        print(
            "      CUDA runs will gracefully fall back to CPU int8 unless you install:\n"
            "      uv pip install --python .\\.venv\\Scripts\\python.exe nvidia-cublas-cu12 nvidia-cudnn-cu12\n"
        )

    rows: list[str] = []
    for candidate in BENCHMARK_CANDIDATES:
        print(f"\n--- Benchmarking: {candidate.label} ({candidate.model_name}, {candidate.device}/{candidate.compute_type}) ---")
        vram_before = _get_gpu_vram_used_mb()
        rss_before = _get_process_rss_mb()

        service = WhisperService(
            WhisperConfig(
                model_name=candidate.model_name,
                device=candidate.device,
                compute_type=candidate.compute_type,
                cpu_threads=candidate.cpu_threads,
                language_mode=mode,
            )
        )
        try:
            result = service.transcribe(audio, language_mode=mode)
            vram_peak = _get_gpu_vram_used_mb()
            rss_peak = _get_process_rss_mb()
        finally:
            service.unload()

        if result.warning:
            print(f"WARNING: {result.warning}")
        if result.skipped:
            print(f"SKIPPED ({result.skip_reason}) — record louder/longer audio to benchmark.")
            return

        vram_delta = (
            f"{vram_peak - vram_before:+d} MiB"
            if vram_before is not None and vram_peak is not None
            else "n/a"
        )
        rss_delta = f"{rss_peak - rss_before:+.0f} MiB" if rss_before > 0 else "n/a"
        rtf = result.transcribe_time_s / result.trimmed_duration_s if result.trimmed_duration_s > 0 else 0.0
        backend = f"{result.device_used}/{result.compute_type_used}"
        if result.fallback_used:
            backend += "*"
        rows.append(
            f"{candidate.label:<16} | {backend:<10} | {result.language:<4} | "
            f"{result.load_time_s:>5.2f}s | {result.transcribe_time_s:>5.2f}s | {rtf:>4.2f} | "
            f"{vram_delta:>10} | {rss_delta:>10} | {result.text}"
        )

    print("\n=== Benchmark Summary ===")
    print(
        f"{'Candidate':<16} | {'Backend':<10} | {'Lang':<4} | "
        f"{'Load':>6} | {'STT':>6} | {'RTF':>4} | {'VRAM Δ':>10} | {'RAM Δ':>10} | Transcript"
    )
    print("-" * 110)
    for row in rows:
        print(row)
    print("(* indicates automatic fallback to CPU int8)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LocalFlow Phase 1 mic + STT CLI test")
    parser.add_argument("--list-devices", action="store_true", help="List available microphones and exit")
    parser.add_argument("--seconds", type=float, default=5.0, help="Recording duration in seconds (default: 5)")
    parser.add_argument("--device-index", type=int, default=None, help="Fallback sounddevice input index")
    parser.add_argument("--device-name", type=str, default=None, help="Preferred mic name (resolved stably with host API)")
    parser.add_argument("--device-hostapi", type=str, default=None, help="Preferred host API (e.g., MME, Windows WASAPI)")
    parser.add_argument(
        "--mode",
        choices=("auto_en_fa", "en", "fa"),
        default="auto_en_fa",
        help="Language mode restricted to en/fa (default: auto_en_fa)",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="HuggingFace CT2 model ID")
    parser.add_argument("--compute-device", choices=("cpu", "cuda"), default="cuda", help="Inference device (Eco default: cuda)")
    parser.add_argument("--compute-type", type=str, default="int8", help="CTranslate2 compute_type")
    parser.add_argument("--cpu-threads", type=int, default=8, help="CPU threads for CPU int8 mode")
    parser.add_argument("--initial-prompt", type=str, default=None, help="Optional vocabulary prompt")
    parser.add_argument("--save-wav", type=Path, default=None, help="Save captured audio to WAV")
    parser.add_argument("--input-wav", type=Path, default=None, help="Transcribe an existing WAV file")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compare turbo cpu int8 vs turbo cuda int8 vs small cuda int8 on the same clip",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)

    if args.list_devices:
        _print_devices()
        return 0

    audio = _acquire_audio(args)
    if args.benchmark:
        _run_benchmark(audio, args.mode)
    else:
        _run_single(
            audio,
            model_name=args.model,
            device=args.compute_device,
            compute_type=args.compute_type,
            cpu_threads=args.cpu_threads,
            mode=args.mode,
            initial_prompt=args.initial_prompt,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
