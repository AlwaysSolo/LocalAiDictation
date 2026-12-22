# LocalFlow

**LocalFlow** is a free, open-source, **100% local** Windows desktop dictation and AI meeting-notetaker app inspired by Wispr Flow — built strictly for **English (`en`)** and **Farsi/Persian (`fa`)** with a **Low-VRAM First** architecture (**~1.0 GB peak VRAM, 0 GB idle**).

No cloud APIs. No subscriptions. Runs completely offline once models are downloaded.

---

## Demo

> _Add a short screen recording GIF or screenshot here (e.g. `docs/assets/demo.gif`) showing Push-to-Talk dictation in English/Farsi, the floating HUD, and the Meeting Notetaker._
>
> `![LocalFlow Demo](docs/assets/demo.gif)`

---

## Key Features

- **System-Wide Dictation (EN & FA Only):** Press and hold `Right Ctrl` (configurable Push-to-Talk or Toggle) to dictate directly into any Windows app (Chrome, Slack, Outlook, VS Code, Notion, WhatsApp, etc.). Language detection is locked strictly to `{"en", "fa"}` so Whisper never hallucinates other languages, with full UTF-16 Unicode and Farsi RTL/ZWNJ (`\u200c`) support.
- **Non-Focus-Stealing Floating HUD:** Frameless, always-on-top overlay (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`) with live audio bars, active language badge, `AI` / `RAW` mode badge, and Resource Profile pill.
- **Win+V-Safe Clipboard Injection:** Backs up and restores the clipboard across `SendInput` (`Ctrl+V`) while setting Windows 11 history exclusion flags (`ExcludeClipboardContentFromMonitorProcessing`, `CanIncludeInClipboardHistory`) so dictations never clutter `Win+V`.
- **Auto-Edit (AI Cleanup) vs. Instant RAW Mode:** One-click tray toggle bypasses Ollama completely when you want sub-second raw dictation, or runs `qwen3:1.7b` with compact few-shot prompts to remove EN/FA fillers (`um`, `uh`, `امم`, `چیزه`), drop abandoned false starts, fix punctuation/lists, and resolve mid-sentence self-corrections.
- **Active-Window Tone Adaptation & Custom Dictionary:** Captures the foreground app executable and browser tab title **at hotkey press** (Casual for WhatsApp/Discord/Slack, Professional for Outlook/Gmail/Word, Technical for VS Code/Terminal/GitHub). Custom EN/FA vocabulary injects into both Whisper `initial_prompt` (even in `RAW` mode) and the LLM prompt.
- **Voice Snippets (`exact` & `inline`):** Normalizes case, punctuation, Arabic/Persian variants (`ي`/`ك` → `ی`/`ک`), and Farsi ZWNJ. Full-utterance `exact` snippets bypass Ollama instantaneously; `inline` snippets protect URLs/emails/templates via `__SNIPPET_N__` placeholders during AI cleanup.
- **AI Meeting Notetaker (Zero-Stacking VRAM):** Captures **Microphone (`You`)** + **Windows System Audio (`Others`)** simultaneously via `PyAudioWPatch` WASAPI loopback with **zero AI models loaded**. After clicking Stop: transcribes both channels → explicitly unloads Whisper → summarizes with Ollama map-reduce (`num_ctx=4096`, `keep_alive="30s"`) into `Overview`, `Key Decisions`, and `Action Items`, stored in FTS5-searchable SQLite with `.md` export and offline `Retry Summary`.
- **Unified Settings UI & Windows Launchers:** Tabbed `PySide6` Settings dashboard with live apply (no restart needed), per-user **Start with Windows** registry toggle (`HKCU\...\Run`), `run.bat` (console logs), and `run_silent.vbs` (windowless tray startup).

---

## Architecture Overview

```mermaid
flowchart LR
    HK["Global Hotkey<br/>(PTT / Toggle)"] --> AW["Early Window Capture<br/>(exe + title → Tone)"]
    HK --> MIC["Mic Capture<br/>(sounddevice, 16 kHz)"]
    MIC --> STT["faster-whisper<br/>large-v3-turbo int8<br/>(EN/FA + vocab prompt)"]
    STT --> SNIP["Voice Snippet Matcher<br/>(exact bypass / __SNIPPET_N__)"]
    SNIP -->|RAW or exact| INJ["Win32 SendInput<br/>(UTF-16, Win+V excluded)"]
    SNIP -->|AI mode| LLM["Ollama qwen3:1.7b<br/>(think: false, ZWNJ-safe)"]
    LLM --> INJ

    MTG["Meeting Notetaker<br/>(Mic + WASAPI Loopback<br/>0 GB VRAM)"] --> MSTT["Whisper<br/>(You / Others)"]
    MSTT --> UNLOAD["Explicit stt.unload()"]
    UNLOAD --> SUM["Map-Reduce Summarizer<br/>(num_ctx=4096, keep_alive=30s)"]
    SUM --> DB["SQLite + FTS5<br/>(data/localflow.db)"]
```

---

## Real Benchmarks (RTX 4060 Ti 16 GB, i7-10700F, 64 GB RAM)

### Speech-to-Text (`faster-whisper`)
| Configuration | EN Latency | FA Latency | VRAM | Notes |
| --- | --- | --- | --- | --- |
| **`large-v3-turbo` (`cuda`, `int8`) [Default]** | **0.76 s** | **0.57 s** | **~900–988 MiB** | Best EN & FA accuracy; 5-min idle unload |
| `large-v3-turbo` (`cpu`, `int8`, 8 threads) | ~14.8 s | ~14.9 s | 0 MiB | Used in Zero-VRAM / Gaming Mode |
| `small` (`cuda`, `int8`) | ~0.55 s | ~0.55 s | ~234–385 MiB | Dropped (noticeably weaker Farsi) |

### Auto-Edit LLM (Ollama, 12 EN/FA Edge-Case Suite)
| Model | Pass Rate | Warm Latency | Extra VRAM | Status |
| --- | --- | --- | --- | --- |
| **`qwen3:1.7b` (`num_gpu=0`) [Eco Default]** | **10/12 (6/6 EN, 4/6 FA)** | **~1.49 s** | **0 MiB** | **~1.0 GB peak app VRAM total** |
| **`qwen3:1.7b` (GPU) [Fast GPU Mode]** | **10/12 (6/6 EN, 4/6 FA)** | **0.10–0.25 s** | **~1.5 GiB** | **~2.5 GB peak app VRAM total** |
| `qwen3.5:0.8b` | 7/12 | — | ~1.2 GiB | Dropped (translated FA list to EN) |
| `gemma3:1b` | 6/12 | — | ~1.0 GiB | Dropped (language hallucinations) |

### Resource Profiles
| Profile | Peak VRAM | Idle VRAM | STT Backend | LLM Backend |
| --- | --- | --- | --- | --- |
| **`Eco` [Default]** | **~1.0 GB** | **0 GB** | `cuda / int8` (5 min unload) | `qwen3:1.7b` CPU (`num_gpu=0`) |
| **`Fast GPU`** | **~2.5 GB** | **0 GB** | `cuda / int8` (5 min unload) | `qwen3:1.7b` GPU (`keep_alive=2m`) |
| **`Zero-VRAM / Gaming`** | **0 MB** | **0 MB** | `cpu / int8` (`threads=8`) | `qwen3:1.7b` CPU (`num_gpu=0`) |

---

## Setup & Quickstart (Windows 11 / 10)

### Prerequisites
- Windows 10/11 (x64)
- **Python 3.12+** (e.g., `C:\Python312\python.exe`)
- [Ollama](https://ollama.com/) installed locally (optional if you only use `RAW` mode)
- Optional: NVIDIA GPU with CUDA 12 drivers (`nvidia-cudnn-cu12` installs automatically from `requirements.txt`)

### 1. Create the virtual environment & install dependencies
```powershell
C:\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
```
*(Or with `uv`: `uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt`.)*

### 2. Pull the default local LLM
```powershell
ollama pull qwen3:1.7b
```
*(Optional higher-quality alternative in Settings: `ollama pull qwen3.5:2b`.)*

### 3. Launch LocalFlow
- **With console logs (troubleshooting):** double-click **`run.bat`** (or run `.\.venv\Scripts\python.exe -m src.ui.app`).
- **Silent system-tray mode (everyday use):** double-click **`run_silent.vbs`**.
- **Run automatically on sign-in:** right-click the tray icon → **Settings…** → **General** → enable **Start with Windows**.

### 4. Run Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Repository Structure

```text
src/
  audio/      # Device discovery, silence gate, sounddevice mic, PyAudioWPatch WASAPI loopback, meeting recorder
  stt/        # CUDA DLL bootstrapper, EN/FA language lock, faster-whisper service, benchmark CLI
  llm/        # Ollama client, compact EN/FA prompts, auto-editor, snippet matcher, map-reduce summarizer
  win32/      # Active-window capture, Win+V-safe clipboard, SendInput injector, hotkeys, Startup registry
  ui/         # System tray, non-focus-stealing HUD, Meeting Notetaker, Settings dashboard, notifications
  storage/    # JSON config, SQLite schema v3 (tone rules, vocabulary, snippets, meetings + FTS5), CLI
tests/        # Offline pytest suite covering Phases 0–7 (100+ tests)
docs/plans/   # Canonical phased implementation plan & benchmarks
```

---

## CLI Utilities

```powershell
# Manage dictionary, tone rules, snippets, active-window check, and config
.\.venv\Scripts\python.exe -m src.storage.cli vocab add "LocalFlow" --lang en
.\.venv\Scripts\python.exe -m src.storage.cli tones list
.\.venv\Scripts\python.exe -m src.storage.cli snippets list
.\.venv\Scripts\python.exe -m src.storage.cli active --delay 3

# Benchmark STT & Ollama locally
.\.venv\Scripts\python.exe -m src.stt.cli_test --list-devices
.\.venv\Scripts\python.exe -m src.llm.cli_test --benchmark
```

Runtime files (`data/config.json`, `data/localflow.db`, `data/meetings/*.wav`) stay local and gitignored.

---

## License

Released under the [MIT License](LICENSE).
