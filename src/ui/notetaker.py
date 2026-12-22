"""PySide6 AI Meeting Notetaker window (dual-channel capture, search, RTL view, export)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.audio.devices import AudioDeviceError
from src.audio.loopback import LoopbackDeviceInfo, list_loopback_devices
from src.audio.meeting_recorder import (
    DEFAULT_MEETINGS_DIR,
    MeetingRecorder,
    run_meeting_pipeline,
)
from src.llm.ollama_client import OllamaClient
from src.llm.summarizer import (
    MeetingSummarizer,
    SummarizerConfig,
    contains_persian_ratio,
)
from src.storage.meetings import MeetingRecord, MeetingRepository, format_duration
from src.stt.language import LanguageMode

logger = logging.getLogger(__name__)


class _NotetakerBridge(QObject):
    mic_level = Signal(float)
    system_level = Signal(float)
    stage_changed = Signal(str, str)
    meeting_saved = Signal(int, str)
    summary_retried = Signal(int, bool, str)
    error_occurred = Signal(str)
    recording_started = Signal(str, str)


def _apply_bidi_alignment(browser: QTextBrowser, text: str, language: str) -> None:
    is_rtl = language == "fa" or contains_persian_ratio(text) >= 0.30
    direction = Qt.LayoutDirection.RightToLeft if is_rtl else Qt.LayoutDirection.LeftToRight
    browser.setLayoutDirection(direction)
    option = browser.document().defaultTextOption()
    option.setTextDirection(direction)
    option.setAlignment(
        Qt.AlignmentFlag.AlignRight if is_rtl else Qt.AlignmentFlag.AlignLeft
    )
    browser.document().setDefaultTextOption(option)


class MeetingNotetakerWindow(QWidget):
    """Companion window for recording, searching, viewing, retrying, and exporting meetings."""

    busy_changed = Signal(bool)
    notify_requested = Signal(str, str)

    def __init__(
        self,
        *,
        meetings_repo: MeetingRepository,
        get_stt: Callable[[], Any],
        get_ollama_client: Callable[[], OllamaClient],
        get_language_mode: Callable[[], LanguageMode],
        get_whisper_prompt: Callable[[], str | None],
        get_mic_config: Callable[[], tuple[str | None, str | None]],
        get_default_loopback: Callable[[], str | None] | None = None,
        meetings_dir: Path | str = DEFAULT_MEETINGS_DIR,
    ) -> None:
        super().__init__(None)
        self._repo = meetings_repo
        self._get_stt = get_stt
        self._get_ollama_client = get_ollama_client
        self._get_language_mode = get_language_mode
        self._get_whisper_prompt = get_whisper_prompt
        self._get_mic_config = get_mic_config
        self._get_default_loopback = get_default_loopback
        self._meetings_dir = Path(meetings_dir)

        self._bridge = _NotetakerBridge()
        self._state_lock = threading.Lock()
        self._recorder: MeetingRecorder | None = None
        self._recording = False
        self._processing = False
        self._selected_meeting_id: int | None = None
        self._mic_bar_target = 0.0
        self._sys_bar_target = 0.0
        self._last_sys_level_ts = 0.0
        self._loopback_devices: list[LoopbackDeviceInfo] = []

        self.setWindowTitle("LocalFlow — AI Meeting Notetaker")
        self.resize(960, 640)
        self.setMinimumSize(780, 520)

        self._build_ui()
        self._wire_signals()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(120)
        self._ui_timer.timeout.connect(self._on_ui_tick)

        self.refresh_devices()
        self.refresh_meetings()

    @property
    def is_recording(self) -> bool:
        with self._state_lock:
            return self._recording

    @property
    def is_busy(self) -> bool:
        with self._state_lock:
            return self._recording or self._processing

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background-color: #11131a;
                color: #e5e7eb;
                font-family: 'Segoe UI';
                font-size: 12px;
            }
            QLineEdit, QComboBox, QListWidget, QTextBrowser {
                background-color: #191c26;
                border: 1px solid #2b3042;
                border-radius: 6px;
                padding: 5px 8px;
                color: #f3f4f6;
            }
            QPushButton {
                background-color: #252a3b;
                border: 1px solid #343b52;
                border-radius: 6px;
                padding: 6px 12px;
                color: #f3f4f6;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #2f354a; }
            QPushButton:disabled { color: #64748b; background-color: #1a1d28; }
            QPushButton#recordBtn {
                background-color: #4f46e5;
                border-color: #6366f1;
                color: #ffffff;
                padding: 7px 16px;
            }
            QPushButton#recordBtn[recording="true"] {
                background-color: #dc2626;
                border-color: #ef4444;
            }
            QPushButton#dangerBtn {
                background-color: #3f1d24;
                border-color: #7f1d1d;
                color: #fecaca;
            }
            QProgressBar {
                background-color: #1f2433;
                border: 1px solid #2d3347;
                border-radius: 4px;
                height: 10px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #6366f1;
                border-radius: 3px;
            }
            QTabWidget::pane {
                border: 1px solid #2b3042;
                border-radius: 6px;
                background-color: #191c26;
            }
            QTabBar::tab {
                background-color: #161923;
                border: 1px solid #2b3042;
                padding: 6px 14px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background-color: #252a3b;
                color: #ffffff;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # Row 1: Title + Loopback selector + Refresh + Record button
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Meeting title (optional — auto-named by timestamp)")
        self.title_input.setMinimumWidth(220)
        top_row.addWidget(self.title_input, stretch=2)

        top_row.addWidget(QLabel("System Audio:"))
        self.loopback_combo = QComboBox()
        self.loopback_combo.setMinimumWidth(260)
        top_row.addWidget(self.loopback_combo, stretch=2)

        self.refresh_dev_btn = QPushButton("Refresh")
        top_row.addWidget(self.refresh_dev_btn)

        self.record_btn = QPushButton("Start Recording")
        self.record_btn.setObjectName("recordBtn")
        self.record_btn.setProperty("recording", False)
        top_row.addWidget(self.record_btn)
        root.addLayout(top_row)

        # Row 2: Timer + Dual level meters + Keep WAVs + Status badge
        meter_row = QHBoxLayout()
        meter_row.setSpacing(10)

        self.timer_label = QLabel("00:00")
        timer_font = QFont("Consolas", 13, QFont.Weight.Bold)
        self.timer_label.setFont(timer_font)
        self.timer_label.setMinimumWidth(58)
        meter_row.addWidget(self.timer_label)

        meter_row.addWidget(QLabel("Mic (You)"))
        self.mic_bar = QProgressBar()
        self.mic_bar.setRange(0, 100)
        self.mic_bar.setTextVisible(False)
        self.mic_bar.setFixedWidth(120)
        meter_row.addWidget(self.mic_bar)

        meter_row.addWidget(QLabel("System (Others)"))
        self.sys_bar = QProgressBar()
        self.sys_bar.setRange(0, 100)
        self.sys_bar.setTextVisible(False)
        self.sys_bar.setFixedWidth(120)
        self.sys_bar.setStyleSheet("QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }")
        meter_row.addWidget(self.sys_bar)

        self.keep_wavs_cb = QCheckBox("Keep temp WAVs")
        self.keep_wavs_cb.setToolTip("Keep mic.wav and system.wav inside data/meetings/ after transcription.")
        meter_row.addWidget(self.keep_wavs_cb)

        meter_row.addStretch(1)

        self.status_label = QLabel("Idle")
        self.status_label.setStyleSheet(
            "background-color: #1f2433; border: 1px solid #30374c; border-radius: 10px; "
            "padding: 3px 10px; font-weight: 600; color: #cbd5e1;"
        )
        meter_row.addWidget(self.status_label)
        root.addLayout(meter_row)

        # Split pane: searchable meetings list (left) + Summary/Transcript viewer (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(6)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search meetings, transcripts, summaries…")
        left_layout.addWidget(self.search_input)

        self.meeting_list = QListWidget()
        left_layout.addWidget(self.meeting_list, stretch=1)
        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)

        header_row = QHBoxLayout()
        meta_col = QVBoxLayout()
        meta_col.setSpacing(2)
        self.detail_title = QLabel("Select a meeting")
        self.detail_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f8fafc;")
        meta_col.addWidget(self.detail_title)
        self.detail_meta = QLabel("")
        self.detail_meta.setStyleSheet("font-size: 11px; color: #94a3b8;")
        meta_col.addWidget(self.detail_meta)
        header_row.addLayout(meta_col, stretch=1)

        self.retry_btn = QPushButton("Retry Summary")
        self.retry_btn.setEnabled(False)
        header_row.addWidget(self.retry_btn)

        self.export_btn = QPushButton("Export Markdown")
        self.export_btn.setEnabled(False)
        header_row.addWidget(self.export_btn)

        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("dangerBtn")
        self.delete_btn.setEnabled(False)
        header_row.addWidget(self.delete_btn)
        right_layout.addLayout(header_row)

        self.viewer_tabs = QTabWidget()
        self.summary_view = QTextBrowser()
        self.summary_view.setOpenExternalLinks(True)
        self.transcript_view = QTextBrowser()
        self.transcript_view.setOpenExternalLinks(True)
        self.viewer_tabs.addTab(self.summary_view, "Summary")
        self.viewer_tabs.addTab(self.transcript_view, "Transcript")
        right_layout.addWidget(self.viewer_tabs, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([300, 640])
        root.addWidget(splitter, stretch=1)

    def _wire_signals(self) -> None:
        self.refresh_dev_btn.clicked.connect(self.refresh_devices)
        self.record_btn.clicked.connect(self._on_record_button_clicked)
        self.search_input.textChanged.connect(lambda _: self.refresh_meetings())
        self.meeting_list.currentItemChanged.connect(self._on_meeting_selected)
        self.retry_btn.clicked.connect(self._on_retry_summary_clicked)
        self.export_btn.clicked.connect(self._on_export_clicked)
        self.delete_btn.clicked.connect(self._on_delete_clicked)

        self._bridge.mic_level.connect(self._on_mic_level)
        self._bridge.system_level.connect(self._on_system_level)
        self._bridge.stage_changed.connect(self._set_status_badge)
        self._bridge.recording_started.connect(self._on_recording_started_ui)
        self._bridge.meeting_saved.connect(self._on_meeting_saved)
        self._bridge.summary_retried.connect(self._on_summary_retried)
        self._bridge.error_occurred.connect(self._on_error)

    def _set_status_badge(self, state: str, text: str) -> None:
        colors = {
            "idle": ("#1f2433", "#30374c", "#cbd5e1"),
            "recording": ("#451a1a", "#dc2626", "#fecaca"),
            "transcribing": ("#422006", "#f59e0b", "#fde68a"),
            "summarizing": ("#0c4a6e", "#38bdf8", "#bae6fd"),
            "done": ("#14532d", "#22c55e", "#bbf7d0"),
            "warning": ("#431407", "#f97316", "#fed7aa"),
            "error": ("#450a0a", "#ef4444", "#fecaca"),
        }
        bg, border, fg = colors.get(state, colors["idle"])
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; border-radius: 10px; "
            f"padding: 3px 10px; font-weight: 600; color: {fg};"
        )

    def _update_record_button(self) -> None:
        with self._state_lock:
            is_rec = self._recording
            is_proc = self._processing
        if is_rec:
            self.record_btn.setText("Stop && Summarize")
            self.record_btn.setProperty("recording", True)
            self.record_btn.setEnabled(True)
        elif is_proc:
            self.record_btn.setText("Processing…")
            self.record_btn.setProperty("recording", False)
            self.record_btn.setEnabled(False)
        else:
            self.record_btn.setText("Start Recording")
            self.record_btn.setProperty("recording", False)
            self.record_btn.setEnabled(True)
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)
        self.loopback_combo.setEnabled(not is_rec and not is_proc)
        self.refresh_dev_btn.setEnabled(not is_rec and not is_proc)

    def refresh_devices(self) -> None:
        prev_name = self.loopback_combo.currentData() or (
            self._get_default_loopback() if self._get_default_loopback is not None else None
        )
        self.loopback_combo.clear()
        try:
            devices = list_loopback_devices()
        except AudioDeviceError as exc:
            self._loopback_devices = []
            self.loopback_combo.addItem(f"No WASAPI loopback ({exc})", None)
            return

        self._loopback_devices = devices
        selected_idx = 0
        for i, dev in enumerate(devices):
            self.loopback_combo.addItem(dev.display_label, dev.name)
            if prev_name and dev.name == prev_name:
                selected_idx = i
            elif not prev_name and dev.is_default:
                selected_idx = i
        if devices:
            self.loopback_combo.setCurrentIndex(selected_idx)

    def refresh_meetings(self, *, select_id: int | None = None) -> None:
        query = self.search_input.text().strip()
        records = self._repo.search(query) if query else self._repo.list_meetings()
        target_id = select_id if select_id is not None else self._selected_meeting_id

        self.meeting_list.blockSignals(True)
        try:
            self.meeting_list.clear()
            restore_row = -1
            for row, rec in enumerate(records):
                badge = "OK" if rec.status == "completed" else "TXT"
                date_short = rec.created_at[:16].replace("T", " ")
                lang_tag = rec.language.upper()
                item = QListWidgetItem(
                    f"{rec.title}\n{date_short} • {format_duration(rec.duration_s)} • {lang_tag} • {badge}"
                )
                item.setData(Qt.ItemDataRole.UserRole, rec.id)
                self.meeting_list.addItem(item)
                if target_id is not None and rec.id == target_id:
                    restore_row = row
            if restore_row >= 0:
                self.meeting_list.setCurrentRow(restore_row)
            elif records:
                self.meeting_list.setCurrentRow(0)
        finally:
            self.meeting_list.blockSignals(False)

        current = self.meeting_list.currentItem()
        if current is not None:
            self._display_meeting(int(current.data(Qt.ItemDataRole.UserRole)))
        else:
            self._clear_detail_view()

    def _clear_detail_view(self) -> None:
        self._selected_meeting_id = None
        self.detail_title.setText("No meeting selected")
        self.detail_meta.setText("")
        self.summary_view.clear()
        self.transcript_view.clear()
        self.retry_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.delete_btn.setEnabled(False)

    def _display_meeting(self, meeting_id: int) -> None:
        rec = self._repo.get_by_id(meeting_id)
        if rec is None:
            self._clear_detail_view()
            return
        self._selected_meeting_id = rec.id
        self.detail_title.setText(rec.title)
        date_short = rec.created_at[:19].replace("T", " ")
        status_label = (
            "Summary complete"
            if rec.status == "completed"
            else "Transcript only (Retry Summary available)"
            if rec.status == "transcript_only"
            else rec.status
        )
        self.detail_meta.setText(
            f"{date_short} UTC  •  Duration: {format_duration(rec.duration_s)}  •  "
            f"Language: {rec.language.upper()}  •  {status_label}"
        )

        if rec.summary_md.strip():
            self.summary_view.setMarkdown(rec.summary_md)
            _apply_bidi_alignment(self.summary_view, rec.summary_md, rec.language)
        else:
            placeholder = (
                "_No summary available yet. If Ollama is running, click **Retry Summary**._"
            )
            self.summary_view.setMarkdown(placeholder)
            _apply_bidi_alignment(self.summary_view, placeholder, "en")

        if rec.transcript_md.strip():
            self.transcript_view.setMarkdown(rec.transcript_md)
            _apply_bidi_alignment(self.transcript_view, rec.transcript_md, rec.language)
        else:
            self.transcript_view.setMarkdown("_No speech detected in this recording._")
            _apply_bidi_alignment(self.transcript_view, "", "en")

        is_proc = self.is_busy
        self.retry_btn.setEnabled(bool(rec.transcript_md.strip()) and not is_proc)
        self.export_btn.setEnabled(True)
        self.delete_btn.setEnabled(not is_proc)

    def _on_meeting_selected(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            self._clear_detail_view()
            return
        self._display_meeting(int(current.data(Qt.ItemDataRole.UserRole)))

    def _on_mic_level(self, rms: float) -> None:
        scaled = min(100.0, max(0.0, rms * 350.0))
        self._mic_bar_target = max(scaled, self._mic_bar_target * 0.6)

    def _on_system_level(self, rms: float) -> None:
        scaled = min(100.0, max(0.0, rms * 350.0))
        self._sys_bar_target = max(scaled, self._sys_bar_target * 0.6)
        self._last_sys_level_ts = time.monotonic()

    def _on_ui_tick(self) -> None:
        with self._state_lock:
            rec = self._recorder
            is_recording = self._recording
        if is_recording and rec is not None:
            self.timer_label.setText(format_duration(rec.elapsed_seconds))
        self._mic_bar_target *= 0.72
        if (time.monotonic() - self._last_sys_level_ts) > 0.22:
            # Windows WASAPI loopback sends no callbacks during silence -> decay cleanly to 0.
            self._sys_bar_target *= 0.55
        else:
            self._sys_bar_target *= 0.78
        self.mic_bar.setValue(int(round(self._mic_bar_target)))
        self.sys_bar.setValue(int(round(self._sys_bar_target)))

    def _on_record_button_clicked(self) -> None:
        if self.is_recording:
            self.stop_recording_and_process()
        else:
            self.start_recording()

    def start_recording(self) -> None:
        with self._state_lock:
            if self._recording or self._processing:
                return
            self._recording = True

        self.busy_changed.emit(True)
        self._update_record_button()
        self._set_status_badge("recording", "Starting capture…")

        loopback_name = self.loopback_combo.currentData()
        mic_name, mic_hostapi = self._get_mic_config()

        def _start_worker() -> None:
            # Guarantee 0 GB VRAM during recording by unloading any idle models first.
            try:
                self._get_stt().unload()
            except Exception:
                pass
            try:
                self._get_ollama_client().unload_model()
            except Exception:
                pass

            recorder = MeetingRecorder(
                meetings_dir=self._meetings_dir,
                mic_name=mic_name,
                mic_hostapi=mic_hostapi,
                loopback_device_name=loopback_name,
                on_mic_level=self._bridge.mic_level.emit,
                on_system_level=self._bridge.system_level.emit,
            )
            try:
                mic_dev, lb_dev = recorder.start()
            except Exception as exc:
                with self._state_lock:
                    self._recording = False
                    self._recorder = None
                self._bridge.error_occurred.emit(f"Failed to start meeting recording: {exc}")
                return

            with self._state_lock:
                self._recorder = recorder
            self._bridge.recording_started.emit(mic_dev.name, lb_dev.name)

        threading.Thread(target=_start_worker, daemon=True, name="localflow-meeting-start").start()

    def _on_recording_started_ui(self, mic_name: str, lb_name: str) -> None:
        self.timer_label.setText("00:00")
        self._mic_bar_target = 0.0
        self._sys_bar_target = 0.0
        self._ui_timer.start()
        self._set_status_badge("recording", "Recording (0 GB VRAM)")
        self._update_record_button()
        logger.info("Notetaker active: mic=%s | loopback=%s", mic_name, lb_name)

    def stop_recording_and_process(self) -> None:
        with self._state_lock:
            if not self._recording:
                return
            self._recording = False
            self._processing = True
            recorder = self._recorder
            self._recorder = None

        self._ui_timer.stop()
        self.mic_bar.setValue(0)
        self.sys_bar.setValue(0)
        self._update_record_button()
        self._set_status_badge("transcribing", "Stopping & preparing…")

        raw_title = self.title_input.text().strip()
        title = raw_title or f"Meeting {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        delete_audio = not self.keep_wavs_cb.isChecked()
        lang_mode = self._get_language_mode()
        whisper_prompt = self._get_whisper_prompt()

        def _process_worker() -> None:
            try:
                if recorder is None:
                    raise RuntimeError("No active meeting recorder.")
                recording = recorder.stop()
                stt = self._get_stt()
                ollama_client = self._get_ollama_client()
                summarizer = MeetingSummarizer(
                    ollama_client,
                    config=SummarizerConfig(num_ctx=4096, keep_alive="30s"),
                )
                saved = run_meeting_pipeline(
                    recording,
                    title=title,
                    stt=stt,
                    summarizer=summarizer,
                    meetings_repo=self._repo,
                    language_mode=lang_mode,
                    initial_prompt=whisper_prompt,
                    delete_audio_after=delete_audio,
                    on_stage=lambda stage, label: self._bridge.stage_changed.emit(stage, label),
                )
                self._bridge.meeting_saved.emit(saved.id, saved.status)
            except Exception as exc:
                logger.exception("Meeting pipeline failed: %s", exc)
                self._bridge.error_occurred.emit(str(exc))

        threading.Thread(target=_process_worker, daemon=True, name="localflow-meeting-pipeline").start()

    def _on_meeting_saved(self, meeting_id: int, status: str) -> None:
        with self._state_lock:
            self._processing = False
        self.title_input.clear()
        self.busy_changed.emit(False)
        self._update_record_button()
        self.refresh_meetings(select_id=meeting_id)
        if status == "completed":
            self._set_status_badge("done", "Saved")
            self.viewer_tabs.setCurrentIndex(0)
        else:
            self._set_status_badge("warning", "Transcript only")
            self.viewer_tabs.setCurrentIndex(1)
            self.notify_requested.emit(
                "LocalFlow Notetaker",
                "Transcript saved, but summary was skipped (Ollama offline or no speech). You can click Retry Summary later.",
            )

    def _on_retry_summary_clicked(self) -> None:
        if self._selected_meeting_id is None or self.is_busy:
            return
        rec = self._repo.get_by_id(self._selected_meeting_id)
        if rec is None or not rec.transcript_md.strip():
            return

        with self._state_lock:
            self._processing = True
        self.busy_changed.emit(True)
        self._update_record_button()
        self._set_status_badge("summarizing", "Retrying summary…")
        self.retry_btn.setEnabled(False)
        self.delete_btn.setEnabled(False)

        def _retry_worker() -> None:
            try:
                # Never stack VRAM with Whisper during summary retry.
                try:
                    self._get_stt().unload()
                except Exception:
                    pass
                summarizer = MeetingSummarizer(
                    self._get_ollama_client(),
                    config=SummarizerConfig(num_ctx=4096, keep_alive="30s"),
                )
                result = summarizer.summarize(
                    rec.transcript_md,
                    language=rec.language,
                    on_progress=lambda _s, _t, label: self._bridge.stage_changed.emit("summarizing", label),
                )
                if result.used_fallback:
                    self._repo.update(rec.id, status="transcript_only")
                    self._bridge.summary_retried.emit(
                        rec.id,
                        False,
                        result.fallback_reason or "Ollama unavailable",
                    )
                else:
                    self._repo.update(
                        rec.id,
                        summary_md=result.summary_md,
                        language=result.language,
                        status="completed",
                    )
                    self._bridge.summary_retried.emit(rec.id, True, "")
            except Exception as exc:
                self._bridge.summary_retried.emit(rec.id, False, str(exc))

        threading.Thread(target=_retry_worker, daemon=True, name="localflow-meeting-retry").start()

    def _on_summary_retried(self, meeting_id: int, ok: bool, reason: str) -> None:
        with self._state_lock:
            self._processing = False
        self.busy_changed.emit(False)
        self._update_record_button()
        self.refresh_meetings(select_id=meeting_id)
        if ok:
            self._set_status_badge("done", "Summary updated")
            self.viewer_tabs.setCurrentIndex(0)
        else:
            self._set_status_badge("warning", "Summary failed")
            self.notify_requested.emit("LocalFlow Notetaker", f"Retry Summary failed: {reason}")

    def _on_export_clicked(self) -> None:
        if self._selected_meeting_id is None:
            return
        rec = self._repo.get_by_id(self._selected_meeting_id)
        if rec is None:
            return
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_", " ") else "_" for ch in rec.title).strip()
        default_name = f"{safe_name or 'meeting'}.md"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Meeting Note as Markdown",
            default_name,
            "Markdown Files (*.md);;All Files (*)",
        )
        if not out_path:
            return
        try:
            self._repo.export_markdown(rec.id, out_path)
            self._set_status_badge("done", "Exported .md")
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))

    def _on_delete_clicked(self) -> None:
        if self._selected_meeting_id is None or self.is_busy:
            return
        rec = self._repo.get_by_id(self._selected_meeting_id)
        if rec is None:
            return
        reply = QMessageBox.question(
            self,
            "Delete Meeting",
            f"Delete '{rec.title}' permanently?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._repo.delete(rec.id)
        self._selected_meeting_id = None
        self.refresh_meetings()
        self._set_status_badge("idle", "Deleted")

    def _on_error(self, message: str) -> None:
        with self._state_lock:
            self._recording = False
            self._processing = False
        self._ui_timer.stop()
        self.mic_bar.setValue(0)
        self.sys_bar.setValue(0)
        self.busy_changed.emit(False)
        self._update_record_button()
        self._set_status_badge("error", "Error")
        self.notify_requested.emit("LocalFlow Notetaker Error", message)

    def force_stop_for_shutdown(self) -> None:
        """Stop active recording cleanly during application exit."""
        with self._state_lock:
            recorder = self._recorder
            self._recorder = None
            self._recording = False
        self._ui_timer.stop()
        if recorder is not None and recorder.is_recording:
            try:
                res = recorder.stop()
                res.cleanup_files()
            except Exception:
                pass

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.is_recording:
            self.notify_requested.emit(
                "LocalFlow Notetaker",
                "Meeting recording continues in the background. Open Meeting Notetaker from the tray to stop.",
            )
        event.accept()
