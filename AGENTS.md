# AGENTS.md — LocalFlow Repository Guidelines

## 1. Project Overview
**LocalFlow** is a free, 100% local, open-source Windows desktop application replicating Wispr Flow's core dictation and AI meeting-notetaker features for **English (`en`)** and **Farsi/Persian (`fa`) ONLY**.
- **#1 Architecture Priority: Low-Resource / Low-VRAM First** — target **~1.0–1.5 GB peak VRAM** and **0 GB idle VRAM**.
- No paid APIs, no cloud inference, runs fully offline once models are downloaded.
- Target environment: Windows 11 Pro (`10.0.26300`), Intel i7-10700F (8C/16T), 63.8 GB RAM, NVIDIA RTX 4060 Ti 16 GB, CUDA Toolkit 12.8.

## 2. Architecture & Folder Structure
```text
src/
  audio/      # Mic recording (sounddevice), levels, silence gate/trim, WASAPI loopback (PyAudioWPatch)
  stt/        # cuda_env.py DLL bootstrap, faster-whisper engine, EN/FA-only detection, benchmark CLI
  llm/        # Local Ollama client (http://localhost:11434), compact few-shot prompts, map-reduce summarizer
  win32/      # Deduplicated hotkeys, Win+V-excluded clipboard backup/restore, SendInput, early window capture, startup
  ui/         # PySide6 system tray (profile switcher + status), non-focus-stealing HUD, Notetaker, Settings
  storage/    # SQLite repositories (vocabulary, tone rules, snippets, meeting notes) + JSON config
tests/        # pytest unit & integration tests (mirrors src/ modules)
docs/plans/   # Canonical phased implementation plan & decisions
data/         # Runtime SQLite DB, config.json, temp WAVs (gitignored — never commit)
```

## 3. Environment & Python Interpreter Rules (CRITICAL)
- Bare `python` on `PATH` points to Miniconda Python **3.10.18** — **DO NOT USE IT.**
- Always use the project virtual environment created from **`C:\Python312\python.exe` (Python 3.12.6)**:
  - Python: `.\.venv\Scripts\python.exe`
  - Pytest: `.\.venv\Scripts\pytest.exe`
  - Install: `uv pip install --python .\.venv\Scripts\python.exe ...`
- Do not use the cached `Systran/faster-whisper-medium.en` model for multilingual dictation (`.en` is English-only).

## 4. Resource Profiles & Model Defaults (DO NOT revert to 7B/fp16 defaults)
- **`Eco (Ultra-Low VRAM)` [DEFAULT] — ~1.0 GB peak VRAM total, 0 GB idle:**
  - STT: `deepdml/whisper-large-v3-turbo-ct2` (`device="cuda"`, `compute_type="int8"`, **~900–988 MiB VRAM**, 0.57–0.76 s latency on RTX 4060 Ti) with idle auto-unload timer (default **5 min**, `del model; gc.collect()`).
  - LLM: **`qwen3:1.7b`** (Phase 2 winner: 10/12 passed, 6/6 EN, 4/6 FA) with `num_gpu=0` (**0 MB extra LLM VRAM**, ~1.49 s warm on i7-10700F), `num_ctx=2048`, `think: false`, `keep_alive="2m"`, cold-load timeout `45.0s`.
- **`Fast GPU Mode` — ~2.5 GB peak VRAM, 0 GB idle:**
  - STT: `deepdml/whisper-large-v3-turbo-ct2` (`cuda`, `int8`, ~900–988 MiB VRAM) with idle auto-unload timer (default **5 min**, `del model; gc.collect()`)
  - LLM: **`qwen3:1.7b`** on GPU (`num_gpu=None`, ~1.5 GB VRAM, ~0.10–0.25 s warm, `think: false`, `keep_alive="2m"`).
- **`Zero-VRAM / Gaming Mode` — 0 MB VRAM always:**
  - STT: `deepdml/whisper-large-v3-turbo-ct2` (`device="cpu"`, `compute_type="int8"`, `cpu_threads=6`–`8`; ~14.8 s on i7-10700F, 0 MB VRAM)
  - LLM: **`qwen3:1.7b`** with `options: {"num_gpu": 0}`, `keep_alive="2m"` (0 MB VRAM)
- *Dropped candidates from Phase 2 benchmark:* `gemma3:1b` (6/12, language hallucinations), `qwen3.5:0.8b` (7/12, translated Farsi list into English). Optional future upgrade: `qwen3.5:2b`.
- **Language Constraint:** Strictly `en` and `fa` (`auto_en_fa`, `en`, `fa`). Trim silence before `model.detect_language(audio)`, filter probabilities solely to `{"en", "fa"}`, pick `argmax`, then call `transcribe(..., language=chosen, condition_on_previous_text=False)`.
- **Audio Hardware Note:** Prefer `Microphone (USB2.0 Device)` over Bluetooth HFP mic (`Microphone (WH-XB900N)`) so headphones stay in A2DP stereo mode. Resolve mic preference by **device name + host API** (not numeric index, since Windows can reorder indices between runs). Avoid defaulting to virtual audio devices.

## 5. Coding Conventions & Architectural Safeguards
- **Python 3.12+** with full type hints (`from __future__ import annotations`), `pathlib.Path`, and `dataclasses`.
- **Windows CUDA DLLs:** Import/call `src/stt/cuda_env.py` (`os.add_dll_directory` for `.venv/Lib/site-packages/nvidia/*/bin`) **before** importing `faster_whisper` or `ctranslate2`.
- **Silence Gate & Hallucination Guard:** Skip Whisper on near-silent/too-short clips; default `condition_on_previous_text=False`.
- **Compact Few-Shot LLM Prompts:** Keep auto-edit prompts ultra-concise (`temperature=0.05`–`0.1`) with 2–3 tight EN/FA few-shot examples. Send `"think": false` (when supported), strip accidental `<think>...</think>` blocks, code fences, and wrapping quotes. Output ONLY cleaned text; preserve Farsi ZWNJ (`\u200c`).
- **Sequential Meeting Notetaker:** Load **zero** AI models during recording. After stopping: transcribe -> explicitly unload STT (`del model; gc.collect()`) -> summarize via Ollama (`num_ctx=4096`, `keep_alive="30s"`) using map-reduce chunking when transcript exceeds context.
- **Hotkeys & Early Context Capture:** Deduplicate Windows key-repeat `on_press` events in Push-to-Talk mode. Capture active foreground window (`exe` + title) at **hotkey press (recording start)**, not paste time. Use a Windows-safe default hotkey (`Right Ctrl` or `Ctrl+Alt+Space`, configurable).
- **Clipboard & Unicode Safety:** Use UTF-8 internally and UTF-16 (`CF_UNICODETEXT`) at the Win32 boundary. Set `ExcludeClipboardContentFromMonitorProcessing` and `CanIncludeInClipboardHistory` = `DWORD(0)` to avoid polluting Windows 11 `Win+V` history. Default `clipboard_restore_delay_ms=200` (configurable for Electron apps).
- **UI Thread Safety & Focus:** Never run audio I/O, Whisper, or Ollama on the Qt main thread. Floating HUD must never steal focus (`Qt.WindowDoesNotAcceptFocus`, `Qt.WA_ShowWithoutActivating`, Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`).
- **Graceful Degradation & Testing:** Never crash if Ollama is offline, a mic is unplugged, or CUDA fails. Mock external hardware/Ollama/Whisper in `pytest` so tests stay fast and offline.

## 6. Test & Development Commands
```powershell
# Run full test suite
.\.venv\Scripts\pytest.exe

# Run specific test file
.\.venv\Scripts\pytest.exe tests\test_smoke.py
```

## 7. Git Rules (MANDATORY)
- **Never commit** `.venv/`, `data/`, audio files (`*.wav`, `*.mp3`, `*.flac`, `*.m4a`), or local model caches.
- Keep commits scoped strictly to **one verified phase** using clean **Conventional Commits** (e.g., `feat(stt): phase 1 mic recorder and EN/FA whisper engine`).
- **Do NOT commit or push automatically** before manual user verification; wait until the user confirms a phase works, then create the commit so the user can review and `git push`.

## 8. Strict Step-by-Step Phase Rules (MANDATORY)
Follow `docs/plans/2026-12-20-localflow-implementation-plan.md`:
1. **One Phase Per Turn Only** — never implement future phases ahead of schedule.
2. **Project `.venv` Only** — always `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe`.
3. **Automated Tests First** — run phase tests + all prior tests for zero regressions and report exact results.
4. **Manual Test Checklist** — provide exact commands + 2–4 checks covering English, Farsi, latency, and VRAM.
5. **Hard Stop** — STOP and wait for explicit approval (`"Phase X verified, proceed to Phase X+1"`) before starting the next phase.
