"""CLI test and benchmark tool for Phase 2 local Ollama auto-editing.

Examples:
    .\\.venv\\Scripts\\python.exe -m src.llm.cli_test --text "um meet at 5 actually 6pm tomorrow"
    .\\.venv\\Scripts\\python.exe -m src.llm.cli_test --mic --seconds 5 --model qwen3:1.7b --num-gpu 0
    .\\.venv\\Scripts\\python.exe -m src.llm.cli_test --benchmark
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from src.llm.editor import AutoEditor
from src.llm.ollama_client import OllamaClient, OllamaConfig, OllamaOfflineError

BENCHMARK_MODELS: tuple[str, ...] = (
    "gemma3:1b",
    "qwen3.5:0.8b",
    "qwen3:1.7b",
)

_PERSIAN_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_WRAPPER_RE = re.compile(
    r"(?:here(?:'s| is) the (?:edited|cleaned)|edited text:|cleaned text:|متن اصلاح|متن ویرایش)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchmarkCase:
    """Single English or Farsi auto-editing edge case."""

    name: str
    language: str  # "en" or "fa"
    raw_text: str
    must_contain_all: tuple[str, ...] = ()
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    require_zwnj: bool = False
    require_multiline: bool = False
    require_question_mark: bool = False


DEFAULT_BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    BenchmarkCase(
        name="en_fillers",
        language="en",
        raw_text="um so uh like you know we need to ship the build today",
        must_contain_all=("ship", "today"),
        must_not_contain=("um", "uh", "you know"),
    ),
    BenchmarkCase(
        name="en_self_correction_time",
        language="en",
        raw_text="let's meet at 5pm actually wait no make it 6pm tomorrow",
        must_contain_all=("6", "tomorrow"),
        must_not_contain=("5pm", "actually"),
    ),
    BenchmarkCase(
        name="en_list_formatting",
        language="en",
        raw_text="okay grab three items first coffee second oat milk third bananas",
        must_contain_all=("coffee", "milk", "bananas"),
        require_multiline=True,
    ),
    BenchmarkCase(
        name="en_tech_casing",
        language="en",
        raw_text="uh please push the fix to github and update the api documentation",
        must_contain_all=("github", "api"),
        must_not_contain=("uh",),
    ),
    BenchmarkCase(
        name="en_number_correction",
        language="en",
        raw_text="order 12 licenses no sorry make that 20 licenses for the team",
        must_contain_all=("20", "licenses"),
        must_not_contain=("12",),
    ),
    BenchmarkCase(
        name="en_abandoned_false_start",
        language="en",
        raw_text="um i really no i uh what should i do",
        must_contain_all=("what should i do",),
        must_not_contain=("really", "um", "uh"),
        require_question_mark=True,
    ),
    BenchmarkCase(
        name="en_question_punct",
        language="en",
        raw_text="um are we still doing the demo on friday afternoon",
        must_contain_all=("demo", "friday"),
        must_not_contain=("um",),
        require_question_mark=True,
    ),
    BenchmarkCase(
        name="fa_fillers_zwnj",
        language="fa",
        raw_text="امم چیزه سلام من می خوام فردا برم دفتر ولی خب نمیشه",
        must_contain_any=("می\u200cخوام", "نمی\u200cشه"),
        must_not_contain=("امم", "چیزه"),
        require_zwnj=True,
    ),
    BenchmarkCase(
        name="fa_self_correction_time",
        language="fa",
        raw_text="بذار ساعت چهار نه ببخشید ساعت پنج جلسه رو بذاریم",
        must_contain_any=("پنج", "۵", "5"),
        must_not_contain=("چهار", "ببخشید"),
    ),
    BenchmarkCase(
        name="fa_colloquial_keep",
        language="fa",
        raw_text="امم چطوری رفیق امروز خیلی سرم شلوغه ولی شب حتما میام",
        must_contain_all=("رفیق", "شب"),
        must_not_contain=("امم",),
    ),
    BenchmarkCase(
        name="fa_code_switch",
        language="fa",
        raw_text="چیزه روی api جدید یه باگ پیدا کردم باید pull request بفرستم",
        must_contain_all=("api", "باگ", "pull request"),
        must_not_contain=("چیزه",),
    ),
    BenchmarkCase(
        name="fa_list_formatting",
        language="fa",
        raw_text="سه تا چیز لازم دارم اول نون دوم شیر سوم پنیر",
        must_contain_all=("نون", "شیر", "پنیر"),
        require_multiline=True,
    ),
    BenchmarkCase(
        name="fa_question_punct",
        language="fa",
        raw_text="امم فردا صبح ساعت نه جلسه داریم",
        must_contain_all=("فردا", "جلسه"),
        must_not_contain=("امم",),
        require_question_mark=True,
    ),
)


def _configure_utf8_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _contains_token(haystack: str, token: str) -> bool:
    hay_low = haystack.lower()
    tok_low = token.lower()
    # Numeric tokens should match "6pm" / "6:00" but not "16" or "200".
    if tok_low.isascii() and tok_low.isdigit():
        return re.search(rf"(?<!\d){re.escape(tok_low)}(?!\d)", hay_low) is not None
    # Use word boundary for short ASCII words so "um" does not match "summary".
    if tok_low.isascii() and tok_low.isalnum() and len(tok_low) <= 4:
        return re.search(rf"\b{re.escape(tok_low)}\b", hay_low) is not None
    return tok_low in hay_low


def evaluate_case(case: BenchmarkCase, output: str) -> tuple[bool, list[str]]:
    """Evaluate an edited transcript against deterministic quality assertions."""
    reasons: list[str] = []
    cleaned = output.strip()
    if not cleaned:
        return False, ["empty output"]

    if "<think>" in cleaned.lower() or "</think>" in cleaned.lower():
        reasons.append("leaked <think> tag")
    if _WRAPPER_RE.search(cleaned):
        reasons.append("leaked wrapper label")

    if case.language == "fa" and not _PERSIAN_CHAR_RE.search(cleaned):
        reasons.append("lost Farsi script")
    if case.language == "en" and _PERSIAN_CHAR_RE.search(cleaned):
        reasons.append("unexpected Farsi script in English output")

    for req in case.must_contain_all:
        if not _contains_token(cleaned, req):
            reasons.append(f"missing '{req}'")

    if case.must_contain_any and not any(_contains_token(cleaned, tok) for tok in case.must_contain_any):
        reasons.append(f"missing any of {case.must_contain_any}")

    for bad in case.must_not_contain:
        if _contains_token(cleaned, bad):
            reasons.append(f"kept forbidden '{bad}'")

    if case.require_zwnj and "\u200c" not in cleaned:
        reasons.append("missing ZWNJ half-space")

    if case.require_multiline and "\n" not in cleaned:
        reasons.append("not formatted across lines")

    if case.require_question_mark and ("?" not in cleaned and "؟" not in cleaned):
        reasons.append("missing question mark")

    return len(reasons) == 0, reasons


def _query_ollama_ps() -> str:
    """Return compact ``ollama ps`` line for the active loaded model."""
    try:
        proc = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return "n/a"
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            return "unloaded"
        # Columns: NAME  ID  SIZE  PROCESSOR  CONTEXT  UNTIL
        parts = re.split(r"\s{2,}", lines[1])
        if len(parts) >= 4:
            return f"{parts[2]} ({parts[3]})"
        return lines[1]
    except Exception:
        return "n/a"


def _query_gpu_vram_mb() -> int | None:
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
        return int(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None


def _model_is_installed(target: str, installed: Sequence[str]) -> bool:
    if target in installed:
        return True
    if ":" not in target and f"{target}:latest" in installed:
        return True
    return False


def _run_single_text(editor: AutoEditor, text: str, *, language: str | None, tone: str) -> int:
    result = editor.edit(text, language=language, tone=tone)
    print(f"Model      : {result.model}")
    print(f"num_gpu    : {result.num_gpu if result.num_gpu is not None else 'auto (GPU)'}")
    print(f"Latency    : {result.latency_s:.2f}s (load={result.load_s:.2f}s)")
    print(f"Fallback   : {result.used_fallback}" + (f" ({result.fallback_reason})" if result.fallback_reason else ""))
    print(f"ThinkStrip : {result.thinking_stripped}")
    print(f"Raw        : {result.raw_text}")
    print(f"Cleaned    : {result.text}")
    return 0


def _run_mic_pipeline(
    editor: AutoEditor,
    *,
    seconds: float,
    stt_mode: str,
    stt_device: str,
    language: str | None,
    tone: str,
) -> int:
    import time

    from src.audio.recorder import MicRecorder, MicRecorderConfig
    from src.audio.silence import compute_rms
    from src.stt.whisper_service import WhisperConfig, WhisperService

    recorder = MicRecorder(MicRecorderConfig(sample_rate=16000))
    device = recorder.start()
    print(f"Recording {seconds:.1f}s from {device.name} ({device.hostapi})...")
    print("Speak now!")
    try:
        time.sleep(seconds)
    finally:
        audio = recorder.stop()
    print(f"Captured {audio.size / 16000.0:.2f}s (rms={compute_rms(audio):.4f}).")

    stt = WhisperService(WhisperConfig(device=stt_device, compute_type="int8", language_mode=stt_mode))  # type: ignore[arg-type]
    vram_before = _query_gpu_vram_mb()
    try:
        stt_res = stt.transcribe(audio, language_mode=stt_mode)  # type: ignore[arg-type]
        if stt_res.skipped:
            print(f"STT skipped ({stt_res.skip_reason}).")
            return 0
        print(
            f"Raw STT    : [{stt_res.language}, {stt_res.transcribe_time_s:.2f}s, "
            f"{stt_res.device_used}/{stt_res.compute_type_used}] {stt_res.text}"
        )
        edit_res = editor.edit(stt_res.text, language=language or stt_res.language, tone=tone)
        vram_peak = _query_gpu_vram_mb()
        print(
            f"Cleaned    : [{edit_res.model}, {edit_res.latency_s:.2f}s, "
            f"fallback={edit_res.used_fallback}] {edit_res.text}"
        )
        print(f"ollama ps  : {_query_ollama_ps()}")
        if vram_before is not None and vram_peak is not None:
            print(f"GPU VRAM   : {vram_before} MiB -> {vram_peak} MiB ({vram_peak - vram_before:+d} MiB)")
        print(f"Total STT+LLM: {stt_res.transcribe_time_s + edit_res.latency_s:.2f}s")
    finally:
        stt.unload()
    return 0


def _run_benchmark(
    client: OllamaClient,
    models: Sequence[str],
    *,
    keep_alive: str | int,
) -> int:
    try:
        installed = client.list_models()
    except OllamaOfflineError as exc:
        print(f"ERROR: {exc}")
        print("Start Ollama first (e.g. `ollama serve` or launch the Ollama app), then re-run.")
        return 1

    editor = AutoEditor(client)
    rows: list[str] = []
    failure_notes: list[str] = []

    run_modes: tuple[tuple[str, int | None], ...] = (
        ("CPU (num_gpu=0)", 0),
        ("GPU (auto)", None),
    )

    for model_name in models:
        if not _model_is_installed(model_name, installed):
            print(f"SKIP {model_name}: not pulled locally (run: ollama pull {model_name})")
            rows.append(f"{model_name:<15} | {'missing':<16} | {'-':>7} | {'-':>8} | {'-':>8} | {'pull required'}")
            continue

        for mode_label, num_gpu in run_modes:
            print(f"\n--- Benchmarking {model_name} | {mode_label} ---")
            vram_before = _query_gpu_vram_mb()
            passed = 0
            latencies: list[float] = []
            cold_load = 0.0
            ps_info = "n/a"

            try:
                for idx, case in enumerate(DEFAULT_BENCHMARK_CASES):
                    res = editor.edit(
                        case.raw_text,
                        language=case.language,
                        model=model_name,
                        num_gpu=num_gpu,
                        override_num_gpu=True,
                        keep_alive=keep_alive,
                    )
                    if idx == 0:
                        cold_load = res.load_s
                        ps_info = _query_ollama_ps()
                    else:
                        latencies.append(res.latency_s)

                    ok, reasons = evaluate_case(case, res.text)
                    if res.used_fallback:
                        ok = False
                        reasons = [f"fallback:{res.fallback_reason}"]
                    if ok:
                        passed += 1
                    else:
                        failure_notes.append(
                            f"  [{model_name} | {mode_label}] {case.name}: {', '.join(reasons)} | out={res.text!r}"
                        )
                    status_char = "PASS" if ok else "FAIL"
                    print(f"  {status_char} {case.name:<24} {res.latency_s:>5.2f}s  -> {res.text}")

                vram_peak = _query_gpu_vram_mb()
                vram_delta = (
                    f"{vram_peak - vram_before:+d} MiB"
                    if vram_before is not None and vram_peak is not None
                    else "n/a"
                )
                avg_warm = (sum(latencies) / len(latencies)) if latencies else 0.0
                rows.append(
                    f"{model_name:<15} | {mode_label:<16} | {passed:>2}/{len(DEFAULT_BENCHMARK_CASES):<4} | "
                    f"{avg_warm:>6.2f}s | {cold_load:>6.2f}s | {ps_info} | VRAM {vram_delta}"
                )
            finally:
                client.unload_model(model_name)

    print("\n=== Phase 2 Benchmark Summary ===")
    print(f"{'Model':<15} | {'Mode':<16} | {'Pass':>7} | {'WarmAvg':>7} | {'Load':>7} | ollama ps / VRAM")
    print("-" * 105)
    for row in rows:
        print(row)

    if failure_notes:
        print("\n=== Failed Case Details ===")
        for note in failure_notes:
            print(note)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LocalFlow Phase 2 Ollama auto-editor CLI")
    parser.add_argument("--base-url", type=str, default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--model", type=str, default="qwen3:1.7b", help="Ollama model name")
    parser.add_argument("--keep-alive", type=str, default="2m", help="Ollama keep_alive duration (default: 2m)")
    parser.add_argument("--num-gpu", type=int, default=None, help="Set 0 to force CPU/RAM mode")
    parser.add_argument("--lang", choices=("en", "fa"), default=None, help="Optional language hint")
    parser.add_argument("--tone", choices=("default", "casual", "professional", "technical"), default="default")
    parser.add_argument("--text", type=str, default=None, help="Single raw transcript to edit")
    parser.add_argument("--mic", action="store_true", help="Record from mic -> STT -> AutoEditor")
    parser.add_argument("--seconds", type=float, default=5.0, help="Mic recording duration (default: 5)")
    parser.add_argument("--stt-mode", choices=("auto_en_fa", "en", "fa"), default="auto_en_fa")
    parser.add_argument("--stt-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark candidate models on CPU vs GPU")
    parser.add_argument("--models", nargs="+", default=list(BENCHMARK_MODELS), help="Models for --benchmark")
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = build_parser().parse_args(argv)

    config = OllamaConfig(
        base_url=args.base_url,
        model=args.model,
        keep_alive=args.keep_alive,
        num_gpu=args.num_gpu,
    )
    with OllamaClient(config) as client:
        if args.benchmark:
            return _run_benchmark(client, args.models, keep_alive=args.keep_alive)

        editor = AutoEditor(client)
        if args.mic:
            return _run_mic_pipeline(
                editor,
                seconds=args.seconds,
                stt_mode=args.stt_mode,
                stt_device=args.stt_device,
                language=args.lang,
                tone=args.tone,
            )

        if args.text is not None:
            return _run_single_text(editor, args.text, language=args.lang, tone=args.tone)

        build_parser().print_help()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
