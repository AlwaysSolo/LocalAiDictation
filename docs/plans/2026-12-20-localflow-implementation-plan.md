# LocalFlow Implementation Plan — Low-Resource / Low-VRAM First

> Canonical repository plan. Keep synchronized with `AGENTS.md` as phases progress.

**Goal:** Build **LocalFlow**, a free, 100% local, open-source Windows desktop application replicating Wispr Flow's core dictation and meeting-notetaker workflows for **English (`en`)** and **Farsi/Persian (`fa`)** with **~1.0–1.5 GB peak VRAM** and **0 GB idle VRAM**.

**Tech Stack:** Python 3.12.6 (`.venv`), `PySide6`, `faster-whisper` (CTranslate2), `sounddevice`, `PyAudioWPatch`, `httpx`, `pywin32`, `psutil`, `pynput`, `numpy`, `SQLite`, `pytest`.

## Audited Environment (2026-12-20)
- **OS:** Windows 11 Pro (Build `10.0.26300`)
- **CPU / RAM:** Intel Core i7-10700F (8C/16T, 2.90 GHz), 63.8 GB RAM (~25.7 GB free)
- **GPU:** NVIDIA GeForce RTX 4060 Ti (16,380 MiB VRAM, ~11.5 GB free at idle), Driver `621.24`, CUDA Toolkit `12.8` (`V12.8.93`)
- **Python:** `C:\Python312\python.exe` (3.12.6) used for `.venv`; bare `python` on `PATH` is Miniconda 3.10.18 (do not use)
- **Ollama:** CLI `0.15.6` installed (update `v0.40.25` available; not running persistently at audit time). Only `huihui_ai/qwen3-vl-abliterated:8b` installed
- **HF Cache:** `Systran/faster-whisper-medium.en` is English-only — do not use for multilingual EN/FA dictation
- **Audio Inputs:** `Microphone (USB2.0 Device)` (recommended), `Microphone (WH-XB900N)`, `Microphone (Voice Changer Virtual Audio Device (WDM))`
- **Audio Outputs:** `Headphones (WH-XB900N)`, `Headset Earphone (WH-XB900N Hands-Free)`, `Realtek Digital Output`, `Dell AW2720HF`, `S27E590`, `Speakers (Voice Changer Virtual Audio Device)`
- **Disk Free:** `C:` 536.8 GB, `F:` 146.8 GB

## Resource Profiles & Model Defaults (Locked from Phase 1 & Phase 2 Benchmarks)
*Phase 1 RTX 4060 Ti benchmark:* **`turbo cuda int8` = 0.76 s (EN) / 0.57 s (FA), ~900–988 MiB VRAM (< 1 GB)**, best accuracy; `turbo cpu int8` = ~14.8–14.9 s; `small cuda int8` = ~0.55 s, worse Farsi accuracy.
*Phase 2 Ollama benchmark:* **`qwen3:1.7b` WINNER (10/12; 6/6 EN, 4/6 FA)** — ~1.49 s warm on CPU `num_gpu=0` (**0 extra LLM VRAM**, +900 MiB total live with Whisper), or **0.10–0.25 s** warm on GPU (~1.5 GB VRAM). Dropped `gemma3:1b` (6/12, language hallucinations) and `qwen3.5:0.8b` (7/12, translated Farsi list into English).

1. **`Eco (Ultra-Low VRAM)` [DEFAULT] — ~1.0 GB Peak VRAM Total, 0 GB Idle**
   - **STT:** `deepdml/whisper-large-v3-turbo-ct2` (`cuda`, `int8`, ~900–988 MiB VRAM) + idle auto-unload **5 min** (`del model; gc.collect()`)
   - **LLM:** **`qwen3:1.7b`** (`num_gpu=0` CPU/RAM, **0 MB extra VRAM**, `num_ctx=2048`, `think: false`, `keep_alive="2m"`, timeout `45.0s`)
2. **`Fast GPU Mode` — ~2.5 GB Peak VRAM, 0 GB Idle**
   - **STT:** `deepdml/whisper-large-v3-turbo-ct2` (`cuda`, `int8`, ~900–988 MiB VRAM) + idle auto-unload **5 min**
   - **LLM:** **`qwen3:1.7b`** on GPU (`num_gpu=None`, ~1.5 GB VRAM, ~0.10–0.25 s warm, `think: false`, `keep_alive="2m"`)
3. **`Zero-VRAM / Gaming Mode` — 0 MB VRAM Always**
   - **STT:** `deepdml/whisper-large-v3-turbo-ct2` (`cpu`, `int8`, `cpu_threads=6`–`8`, ~14.8 s)
   - **LLM:** **`qwen3:1.7b`** (`num_gpu=0`, `keep_alive="2m"`) — **0 MB VRAM**

> Note: Check Ollama version before pulling `qwen3.5:0.8b` / `qwen3.5:2b` in Phase 2 (update from `0.15.6` if unsupported).

## Key Architectural Safeguards
- **Windows CUDA DLL Bootstrapping (`src/stt/cuda_env.py`, Phase 1):** Call `os.add_dll_directory()` on pip-installed `nvidia/*/bin` dirs under `.venv/Lib/site-packages` before importing `faster_whisper`/`ctranslate2`.
- **Silence Gate & Pre-Detection Trimming (Phase 1):** Skip near-silent/too-short clips; trim leading/trailing silence before `detect_language()` in `auto_en_fa` mode; restrict detection strictly to `{"en", "fa"}`; default `condition_on_previous_text=False`.
- **Compact Few-Shot Prompts (Phase 2):** Short system prompt, `temperature=0.05`–`0.1`, 2–3 tight EN/FA few-shot examples, `"think": false` (when supported), strip `<think>...</think>` blocks and wrapping quotes/fences, preserve Farsi ZWNJ `\u200c`, degrade cleanly if Ollama is offline.
- **Hotkey Deduplication & Early Context Capture (Phases 3–4):** Deduplicate Windows OS key-repeat `on_press` events in Push-to-Talk mode; Windows-safe default hotkey (`Right Ctrl` or `Ctrl+Alt+Space`, configurable); capture foreground window (`exe` + title) at **hotkey press (recording start)**.
- **Clean Clipboard Exclusion (Phase 3):** Set `ExcludeClipboardContentFromMonitorProcessing` and `CanIncludeInClipboardHistory` = `DWORD(0)` so dictations do not clutter Windows 11 `Win+V` history; configurable `clipboard_restore_delay_ms=200`.
- **Sequential Meeting Notetaker & Map-Reduce Summarization (Phase 6):** Load zero AI models during recording (~30 MB RAM, 0 GB VRAM). After stopping: transcribe -> explicitly unload STT (`del model; gc.collect()`) -> summarize with Ollama (`num_ctx=4096`, `keep_alive="30s"`), using map-reduce chunking if transcript exceeds `4096` tokens.
- **Lightweight Telemetry (Phase 7):** Show active Resource Profile (`Eco` / `Zero-VRAM` / `Fast GPU`) and model load status in the Tray menu and Settings dashboard.

## Phases & Verification Gates
- **Phase 0:** Environment audit, `AGENTS.md`, modular scaffolding, `.venv` (Python 3.12.6) + `pytest` smoke test.
- **Phase 1:** `src/stt/cuda_env.py`, mic recorder (`sounddevice`), silence gate/trimming, `faster-whisper` EN/FA engine, CPU `int8` vs. CUDA `int8` vs. `small` CUDA `int8` benchmark CLI.
- **Phase 2:** Ollama client (`keep_alive`, `num_gpu: 0`, `think: false`), compact few-shot prompts, `<think>`/quote stripping, 10+ EN/FA edge-case benchmark CLI (`qwen3:1.7b`, `gemma3:1b`, `qwen3.5:0.8b`).
- **Phase 3:** System tray (with Resource Profile switcher), deduplicated Push-to-Talk & Toggle hotkeys, non-focus-stealing HUD (`WS_EX_NOACTIVATE`), Win+V-excluded clipboard-preserving UTF-16 `SendInput` paste (`clipboard_restore_delay_ms=200`).
- **Phase 4:** Early active-window capture (at recording start), tone profiles, SQLite custom vocabulary wired into Whisper `initial_prompt` & LLM prompt.
- **Phase 5:** Voice Snippets SQLite manager & case/punctuation-tolerant matcher.
- **Phase 6:** AI Meeting Notetaker (zero models during recording, `PyAudioWPatch` WASAPI loopback + Mic, sequential STT -> unload -> map-reduce Ollama summary at `num_ctx=4096`, `keep_alive="30s"`, SQLite search & export).
- **Phase 7:** Unified `PySide6` Settings UI (profiles, models, timers, hotkey, `clipboard_restore_delay_ms`, audio devices, rules, dictionary, snippets, Start with Windows), lightweight telemetry, error notifications, `run.bat` / `run_silent.vbs`.

## Mandatory Step-by-Step Rules
1. One phase per turn only.
2. Always use `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe` (never bare `python`).
3. Run phase tests + all prior tests with `pytest` and report exact output.
4. Provide exact Manual Test Checklist commands (EN, FA, latency, VRAM).
5. Hard stop until explicit user approval: `"Phase X verified, proceed to Phase X+1"`.
