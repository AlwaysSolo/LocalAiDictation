"""Unit & integration tests for Phase 6 AI Meeting Notetaker.

Covers:
- Non-destructive SQLite v2 -> v3 migration preserving tone_rules, vocabulary, snippets
- MeetingRepository CRUD, FTS5 + LIKE search, and Markdown export
- PyAudioWPatch loopback classification (BT-HFP / Virtual / Default), decoding & silence timeout
- Monotonic timeline alignment preserving silence gaps and snapping jitter
- Energy segmentation, chronological You/Others merging, and temp WAV cleanup
- Map-reduce summarizer (num_ctx=4096, keep_alive="30s", think=false, <think> strip, EN/FA)
- Strict Zero-Stacking pipeline order: transcribe -> stt.unload() -> summarize -> save
- Ollama offline fallback saving transcript_only
- Offscreen PySide6 Notetaker RTL & tray entry smoke check
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.audio.loopback import (
    LoopbackRecorder,
    TimestampedChunk,
    decode_loopback_bytes,
    list_loopback_devices,
    resolve_loopback_device,
)
from src.audio.meeting_recorder import (
    MeetingRecorder,
    MeetingRecordingResult,
    SegmentationConfig,
    TranscriptTurn,
    merge_and_format_transcript,
    render_aligned_channel,
    run_meeting_pipeline,
    segment_channel_audio,
)
from src.llm.ollama_client import OllamaConfig, OllamaOfflineError, OllamaResponse
from src.llm.summarizer import (
    MeetingSummarizer,
    SummarizerConfig,
    chunk_transcript,
    detect_primary_language,
)
from src.storage.database import SCHEMA_VERSION, Database
from src.storage.meetings import MeetingRepository, format_meeting_markdown
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


def _tone(duration_s: float, amp: float = 0.2, sr: int = 16000) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_database_migrates_v2_to_v3_non_destructively(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_v2.db"
    conn = sqlite3.connect(str(db_file))
    conn.executescript(
        """
        CREATE TABLE settings_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE tone_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, exe_pattern TEXT NOT NULL DEFAULT '',
            title_pattern TEXT NOT NULL DEFAULT '', tone TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 100, enabled INTEGER NOT NULL DEFAULT 1,
            is_builtin INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        CREATE TABLE vocabulary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            term TEXT NOT NULL, term_norm TEXT NOT NULL UNIQUE,
            language TEXT NOT NULL DEFAULT 'both', notes TEXT NOT NULL DEFAULT '',
            enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL
        );
        CREATE TABLE snippets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trigger TEXT NOT NULL, trigger_norm TEXT NOT NULL UNIQUE,
            expansion TEXT NOT NULL, match_mode TEXT NOT NULL DEFAULT 'exact',
            enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        INSERT INTO settings_meta (key, value) VALUES ('schema_version', '2');
        INSERT INTO settings_meta (key, value) VALUES ('tone_rules_seeded', '1');
        INSERT INTO tone_rules (name, exe_pattern, title_pattern, tone, priority, enabled, is_builtin, created_at)
            VALUES ('CustomApp', 'custom.exe', '', 'technical', 5, 1, 0, '2026-12-20T00:00:00+00:00');
        INSERT INTO vocabulary (term, term_norm, language, notes, enabled, created_at)
            VALUES ('LocalFlow', 'localflow', 'en', 'Keep me', 1, '2026-12-20T00:00:00+00:00');
        INSERT INTO snippets (trigger, trigger_norm, expansion, match_mode, enabled, created_at, updated_at)
            VALUES ('my cal', 'my cal', 'https://cal.example.com', 'exact', 1, '2026-12-20T00:00:00+00:00', '2026-12-20T00:00:00+00:00');
        """
    )
    conn.commit()
    conn.close()

    with Database(db_file) as db:
        assert db.get_schema_version() == SCHEMA_VERSION
        assert SCHEMA_VERSION >= 3
        assert [t.name for t in ToneRulesRepository(db).list_rules()] == ["CustomApp"]
        assert [v.term for v in VocabularyRepository(db).list_entries()] == ["LocalFlow"]
        assert [s.trigger for s in SnippetRepository(db).list_entries()] == ["my cal"]

        repo = MeetingRepository(db)
        rec = repo.create("Kickoff", duration_s=125.0, language="en", transcript_md="**[00:00] You:** Hi")
        assert rec.id > 0
        assert repo.get_by_id(rec.id) is not None


def test_meeting_repository_crud_search_like_fallback_and_export(tmp_path: Path) -> None:
    with Database(":memory:") as db:
        repo = MeetingRepository(db)
        m1 = repo.create(
            "Sprint Planning",
            duration_s=620.0,
            language="en",
            transcript_md="**[00:05] You:** Let's ship C++ plugin v2.",
            summary_md="## Overview\nPlanned release timeline.",
            status="completed",
            created_at="2026-12-20T10:00:00+00:00",
        )
        m2 = repo.create(
            "جلسه تیم",
            duration_s=310.0,
            language="fa",
            transcript_md="**[00:01] You:** سلام بچه‌ها، درباره بودجه صحبت کنیم.",
            summary_md="## خلاصه\nتوافق روی زمان‌بندی جدید.",
            status="completed",
            created_at="2026-12-21T10:00:00+00:00",
        )

        # Newest first.
        listed = repo.list_meetings()
        assert [m.id for m in listed] == [m2.id, m1.id]

        # Punctuation-safe FTS5 search + Farsi search.
        assert [m.id for m in repo.search("C++ (plugin):?")] == [m1.id]
        assert [m.id for m in repo.search("بودجه")] == [m2.id]
        assert len(repo.search("   ")) == 2

        # Update & re-index in FTS.
        repo.update(m1.id, summary_md="## Overview\nShipped alpha build.", status="completed")
        assert [m.id for m in repo.search("alpha")] == [m1.id]

        # Simulate SQLite build without FTS5 -> LIKE fallback works cleanly.
        db._has_meetings_fts = False
        assert [m.id for m in repo.search("بودجه")] == [m2.id]

        # Markdown export.
        md_path = repo.export_markdown(m2.id, tmp_path / "exports" / "team.md")
        content = md_path.read_text(encoding="utf-8")
        assert "# جلسه تیم" in content
        assert "Farsi (fa)" in content
        assert "توافق روی زمان‌بندی جدید" in content
        assert format_meeting_markdown(m1).startswith("# Sprint Planning")

        assert repo.delete(m1.id) is True
        assert repo.delete(9999) is False


def test_loopback_device_classification_and_resolution() -> None:
    fake_devices = [
        {"index": 10, "name": "Headphones (WH-XB900N) [Loopback]", "maxInputChannels": 2, "defaultSampleRate": 48000.0, "isLoopbackDevice": True},
        {"index": 11, "name": "Headset Earphone (WH-XB900N Hands-Free) [Loopback]", "maxInputChannels": 1, "defaultSampleRate": 16000.0, "isLoopbackDevice": True},
        {"index": 12, "name": "Speakers (Voice Changer Virtual Audio Device) [Loopback]", "maxInputChannels": 2, "defaultSampleRate": 48000.0, "isLoopbackDevice": True},
    ]

    class _FakePA:
        def get_default_wasapi_loopback(self) -> dict[str, Any]:
            return fake_devices[0]

        def get_loopback_device_info_generator(self) -> list[dict[str, Any]]:
            return fake_devices

        def terminate(self) -> None:
            pass

    fake_mod = SimpleNamespace(PyAudio=_FakePA)
    devices = list_loopback_devices(pyaudio_module=fake_mod)
    assert len(devices) == 3

    hp, hfp, virt = devices
    assert hp.is_default is True
    assert hp.is_bluetooth_hfp is False
    assert "[Default]" in hp.display_label
    assert hfp.is_bluetooth_hfp is True
    assert "BT-HFP" in hfp.display_label
    assert virt.is_virtual is True
    assert "[Virtual]" in virt.display_label

    # Default resolves to active default endpoint; name lookup overrides stale index.
    assert resolve_loopback_device(devices).index == 10
    assert resolve_loopback_device(devices, preferred_name="Headphones (WH-XB900N) [Loopback]", preferred_index=12).index == 10


def test_decode_loopback_bytes_stereo_48k_to_mono_16k() -> None:
    n = 4800  # 100 ms at 48 kHz
    t = np.arange(n, dtype=np.float32) / 48000.0
    left = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_f32 = np.column_stack([left, left]).astype("<f4")
    mono_f32 = decode_loopback_bytes(
        stereo_f32.tobytes(),
        channels=2,
        sample_format="float32",
        src_sample_rate=48000,
        dst_sample_rate=16000,
    )
    assert mono_f32.dtype == np.float32
    assert abs(mono_f32.size - 1600) <= 1

    stereo_i16 = np.clip(stereo_f32 * 32767.0, -32768, 32767).astype("<i2")
    mono_i16 = decode_loopback_bytes(
        stereo_i16.tobytes(),
        channels=2,
        sample_format="int16",
        src_sample_rate=48000,
        dst_sample_rate=16000,
    )
    assert mono_i16.dtype == np.float32
    assert abs(mono_i16.size - 1600) <= 1
    assert float(np.max(np.abs(mono_i16))) <= 0.52


def test_loopback_silence_quirk_stop_timeout_never_hangs() -> None:
    clock = _FakeClock()
    release_hang = threading.Event()
    fake_dev = {
        "index": 30,
        "name": "Headphones (WH-XB900N) [Loopback]",
        "maxInputChannels": 2,
        "defaultSampleRate": 48000.0,
        "isLoopbackDevice": True,
    }

    class _HangingStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start_stream(self) -> None:
            # Deliver one stereo chunk, then simulate Windows silence (no more callbacks).
            stereo = np.zeros((2400, 2), dtype="<f4")
            stereo[:, 0] = 0.25
            stereo[:, 1] = 0.25
            clock.advance(0.05)
            self._cb(stereo.tobytes(), 2400, {}, 0)

        def stop_stream(self) -> None:
            # Simulate stalled Windows loopback teardown.
            release_hang.wait(timeout=3.0)

        def close(self) -> None:
            pass

    class _FakePA:
        def get_default_wasapi_loopback(self) -> dict[str, Any]:
            return fake_dev

        def get_loopback_device_info_generator(self) -> list[dict[str, Any]]:
            return [fake_dev]

        def open(self, **kwargs: Any) -> _HangingStream:
            return _HangingStream(kwargs["stream_callback"])

        def terminate(self) -> None:
            pass

    fake_mod = SimpleNamespace(
        PyAudio=_FakePA,
        paFloat32="f32",
        paInt16="i16",
        paContinue=0,
        paComplete=1,
    )
    recorder = LoopbackRecorder(pyaudio_module=fake_mod, clock=clock, stop_timeout_s=0.25)
    recorder.start(origin_monotonic=clock())
    t0 = time.perf_counter()
    chunks = recorder.stop()
    elapsed = time.perf_counter() - t0
    release_hang.set()

    assert elapsed < 1.2
    assert len(chunks) == 1
    assert chunks[0].audio.size == 800  # 50 ms at 16 kHz


def test_render_aligned_channel_preserves_silence_gaps_and_snaps_jitter() -> None:
    c1 = TimestampedChunk(start_s=0.0, end_s=0.1, audio=np.full(1600, 0.2, dtype=np.float32))
    # 10 ms jitter should snap cleanly without inserting zeros.
    c2 = TimestampedChunk(start_s=0.11, end_s=0.21, audio=np.full(1600, 0.3, dtype=np.float32))
    # 2.0 s gap (Windows WASAPI silence stall) MUST stay zeros in between.
    c3 = TimestampedChunk(start_s=2.2, end_s=2.3, audio=np.full(1600, 0.4, dtype=np.float32))

    timeline = render_aligned_channel([c1, c2, c3], total_duration_s=2.5, sample_rate=16000)
    assert timeline.size == int(2.5 * 16000)
    assert float(timeline[1600]) == pytest.approx(0.3, abs=1e-4)  # snapped seamlessly
    assert float(np.max(np.abs(timeline[4000:34000]))) == 0.0  # true silence preserved
    assert float(timeline[int(2.2 * 16000) + 10]) == pytest.approx(0.4, abs=1e-4)


def test_segment_and_merge_chronological_turns() -> None:
    # 0.5 s speech, 1.2 s silence, 0.5 s speech -> 2 segments.
    audio = np.concatenate([_tone(0.5), np.zeros(int(1.2 * 16000), dtype=np.float32), _tone(0.5)])
    segs = segment_channel_audio(audio, speaker="Others", config=SegmentationConfig())
    assert len(segs) == 2
    assert segs[0].speaker == "Others"
    assert segs[1].start_s > 1.5

    # Long monologue splits near max_segment_s.
    long_audio = _tone(12.0)
    split = segment_channel_audio(
        long_audio,
        speaker="You",
        config=SegmentationConfig(max_segment_s=5.0),
    )
    assert len(split) >= 3

    md = merge_and_format_transcript(
        [
            TranscriptTurn("Others", 10.0, 12.0, "Agreed on Friday."),
            TranscriptTurn("You", 1.0, 3.0, "Hello everyone."),
            TranscriptTurn("You", 4.0, 5.5, "Let's review the roadmap."),
            TranscriptTurn("You", 15.0, 16.0, "Thanks!"),
        ]
    )
    lines = [ln for ln in md.split("\n\n") if ln.strip()]
    assert len(lines) == 3
    assert lines[0] == "**[00:01] You:** Hello everyone. Let's review the roadmap."
    assert lines[1] == "**[00:10] Others:** Agreed on Friday."
    assert lines[2] == "**[00:15] You:** Thanks!"


def test_meeting_recorder_dual_channel_writes_temp_wavs_and_cleans_up(tmp_path: Path) -> None:
    clock = _FakeClock()

    class _FakeSDStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start(self) -> None:
            clock.advance(0.05)
            self._cb(_tone(0.05).reshape(-1, 1), 800, {}, None)

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    fake_sd = SimpleNamespace(
        InputStream=lambda **kwargs: _FakeSDStream(kwargs["callback"]),
    )

    fake_dev = {
        "index": 1,
        "name": "Headphones (WH-XB900N) [Loopback]",
        "maxInputChannels": 2,
        "defaultSampleRate": 48000.0,
        "isLoopbackDevice": True,
    }

    class _FakePAStream:
        def __init__(self, callback: Any) -> None:
            self._cb = callback

        def start_stream(self) -> None:
            stereo = np.column_stack([_tone(0.05, sr=48000), _tone(0.05, sr=48000)]).astype("<f4")
            clock.advance(0.05)
            self._cb(stereo.tobytes(), 2400, {}, 0)

        def stop_stream(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakePA:
        def get_default_wasapi_loopback(self) -> dict[str, Any]:
            return fake_dev

        def get_loopback_device_info_generator(self) -> list[dict[str, Any]]:
            return [fake_dev]

        def open(self, **kwargs: Any) -> _FakePAStream:
            return _FakePAStream(kwargs["stream_callback"])

        def terminate(self) -> None:
            pass

    fake_pa = SimpleNamespace(PyAudio=_FakePA, paFloat32="f32", paInt16="i16", paContinue=0, paComplete=1)

    rec = MeetingRecorder(
        meetings_dir=tmp_path / "meetings",
        sounddevice_module=fake_sd,
        pyaudio_module=fake_pa,
        clock=clock,
    )
    mic_dev, lb_dev = rec.start()
    assert mic_dev.name == "mock-mic"
    assert "WH-XB900N" in lb_dev.name
    clock.advance(0.5)
    result = rec.stop()
    assert result.mic_wav_path.is_file()
    assert result.system_wav_path.is_file()
    assert result.duration_s >= 0.5
    result.cleanup_files()
    assert not result.session_dir.exists()


def test_summarizer_low_vram_options_map_reduce_and_offline() -> None:
    calls: list[dict[str, Any]] = []

    class _FakeClient:
        config = OllamaConfig(model="qwen3:1.7b", num_gpu=0)

        def chat(self, messages: Any, **kwargs: Any) -> OllamaResponse:
            calls.append({"messages": messages, **kwargs})
            content = messages[-1]["content"]
            if "Transcript part" in content:
                return OllamaResponse(text="<think>plan</think>\n- Noted key milestone.", model="qwen3:1.7b")
            return OllamaResponse(
                text="<think>draft</think>\n## Overview\nTeam aligned.\n\n## Key Decisions\n- Ship v1.\n\n## Action Items\n- You: Test.",
                model="qwen3:1.7b",
            )

    summarizer = MeetingSummarizer(
        _FakeClient(),  # type: ignore[arg-type]
        config=SummarizerConfig(num_ctx=4096, keep_alive="30s", max_chunk_chars=300, overlap_lines=1),
    )

    # Single-pass short transcript.
    short = "**[00:00] You:** Let's ship v1."
    res_short = summarizer.summarize(short)
    assert res_short.used_map_reduce is False
    assert res_short.thinking_stripped is True
    assert "<think>" not in res_short.summary_md
    assert "## Overview" in res_short.summary_md
    assert calls[0]["num_ctx"] == 4096
    assert calls[0]["keep_alive"] == "30s"
    assert calls[0]["think"] is False
    assert calls[0]["use_default_num_gpu"] is True  # inherits Eco num_gpu=0

    # Multi-chunk map-reduce.
    long_lines = [f"**[00:{i:02d}] You:** Discussed deployment step {i} with rollback plan." for i in range(15)]
    long_md = "\n".join(long_lines)
    chunks = chunk_transcript(long_md, max_chars=300, overlap_lines=1)
    assert len(chunks) >= 3
    calls.clear()
    res_long = summarizer.summarize(long_md)
    assert res_long.used_map_reduce is True
    assert res_long.chunks_processed == len(chunks)
    assert len(calls) == len(chunks) + 1  # map per chunk + reduce final
    assert detect_primary_language("سلام امروز درباره پروژه صحبت کردیم.") == "fa"

    # Offline fallback returns used_fallback=True without raising.
    class _OfflineClient:
        config = OllamaConfig(model="qwen3:1.7b")

        def chat(self, messages: Any, **kwargs: Any) -> OllamaResponse:
            raise OllamaOfflineError("connection refused")

    res_off = MeetingSummarizer(_OfflineClient()).summarize(short)  # type: ignore[arg-type]
    assert res_off.used_fallback is True
    assert res_off.summary_md == ""
    assert "connection refused" in (res_off.fallback_reason or "")


def test_run_meeting_pipeline_strict_zero_stacking_and_offline_fallback(tmp_path: Path) -> None:
    events: list[str] = []
    session_dir = tmp_path / "m1"
    session_dir.mkdir()
    mic_wav = session_dir / "mic.wav"
    sys_wav = session_dir / "system.wav"
    mic_wav.write_bytes(b"fake")
    sys_wav.write_bytes(b"fake")

    recording = MeetingRecordingResult(
        session_dir=session_dir,
        mic_wav_path=mic_wav,
        system_wav_path=sys_wav,
        duration_s=4.0,
        mic_audio=np.concatenate([_tone(0.6), np.zeros(int(3.4 * 16000), dtype=np.float32)]),
        system_audio=np.concatenate([np.zeros(int(1.5 * 16000), dtype=np.float32), _tone(0.6), np.zeros(int(1.9 * 16000), dtype=np.float32)]),
        mic_device_name="USB Mic",
        loopback_device_name="WH-XB900N",
    )

    class _FakeSTT:
        def __init__(self) -> None:
            self.n = 0

        def transcribe(self, audio: np.ndarray, **kwargs: Any) -> Any:
            self.n += 1
            events.append(f"transcribe_{self.n}")
            txt = "Let's start." if self.n == 1 else "Agreed, let's ship Friday."
            return SimpleNamespace(text=txt, language="en", skipped=False)

        def unload(self) -> None:
            events.append("stt_unload")

    class _FakeSummarizer:
        def summarize(self, transcript_md: str, **kwargs: Any) -> Any:
            events.append("summarize")
            assert "**[00:00] You:**" in transcript_md
            assert "**[00:01] Others:**" in transcript_md
            return SimpleNamespace(
                summary_md="## Overview\nReady to ship.",
                used_fallback=False,
                fallback_reason=None,
            )

    with Database(":memory:") as db:
        repo = MeetingRepository(db)
        saved = run_meeting_pipeline(
            recording,
            title="Sync",
            stt=_FakeSTT(),
            summarizer=_FakeSummarizer(),  # type: ignore[arg-type]
            meetings_repo=repo,
            delete_audio_after=True,
        )
        # Strict Zero-Stacking invariant: unload MUST happen after STT and BEFORE summarize.
        assert events == ["transcribe_1", "transcribe_2", "stt_unload", "summarize"]
        assert saved.status == "completed"
        assert "## Overview" in saved.summary_md
        assert not session_dir.exists()

        # Verify stt.unload() STILL runs if transcription fails mid-way.
        events.clear()

        class _ExplodingSTT:
            def transcribe(self, audio: np.ndarray, **kwargs: Any) -> Any:
                events.append("transcribe_fail")
                raise RuntimeError("CUDA OOM")

            def unload(self) -> None:
                events.append("stt_unload")

        with pytest.raises(RuntimeError, match="CUDA OOM"):
            run_meeting_pipeline(
                recording,
                title="Fail",
                stt=_ExplodingSTT(),
                summarizer=_FakeSummarizer(),  # type: ignore[arg-type]
                meetings_repo=repo,
                delete_audio_after=False,
            )
        assert events == ["transcribe_fail", "stt_unload"]

        # Verify Ollama offline still persists full transcript as transcript_only.
        class _OfflineSummarizer:
            def summarize(self, transcript_md: str, **kwargs: Any) -> Any:
                return SimpleNamespace(summary_md="", used_fallback=True, fallback_reason="offline")

        saved_offline = run_meeting_pipeline(
            recording,
            title="Offline Sync",
            stt=_FakeSTT(),
            summarizer=_OfflineSummarizer(),  # type: ignore[arg-type]
            meetings_repo=repo,
            delete_audio_after=False,
        )
        assert saved_offline.status == "transcript_only"
        assert saved_offline.summary_md == ""
        assert "Agreed, let's ship Friday." in saved_offline.transcript_md


def test_notetaker_window_rtl_and_tray_menu_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    import src.ui.notetaker as notetaker_mod
    from src.ui.tray import LocalFlowTray

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(notetaker_mod, "list_loopback_devices", lambda: [])

    tray = LocalFlowTray()
    labels = [act.text() for act in tray._menu.actions()]
    assert "Open Meeting Notetaker" in labels

    with Database(":memory:") as db:
        repo = MeetingRepository(db)
        fa_rec = repo.create(
            "جلسه فارسی",
            duration_s=120.0,
            language="fa",
            transcript_md="**[00:00] You:** سلام، این یک تست است.",
            summary_md="## خلاصه\nتست موفق بود.",
            status="completed",
        )
        win = notetaker_mod.MeetingNotetakerWindow(
            meetings_repo=repo,
            get_stt=lambda: None,
            get_ollama_client=lambda: None,  # type: ignore[return-value]
            get_language_mode=lambda: "auto_en_fa",
            get_whisper_prompt=lambda: None,
            get_mic_config=lambda: (None, None),
        )
        win._display_meeting(fa_rec.id)
        assert win.summary_view.layoutDirection() == Qt.LayoutDirection.RightToLeft
        assert win.transcript_view.layoutDirection() == Qt.LayoutDirection.RightToLeft
        win.close()
