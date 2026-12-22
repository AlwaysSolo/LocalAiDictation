"""Offline unit & offscreen UI tests for optional OpenRouter.ai LLM backend."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from src.llm.editor import AutoEditor
from src.llm.ollama_client import OllamaClient, OllamaConfig, OllamaOfflineError
from src.llm.openrouter_client import OpenRouterClient, OpenRouterConfig
from src.storage.config import AppConfig, load_config, save_config
from src.storage.database import Database
from src.storage.snippets import SnippetRepository
from src.storage.tone_rules import ToneRulesRepository
from src.storage.vocabulary import VocabularyRepository
from src.ui.app import build_llm_client


def test_openrouter_chat_payload_auth_and_think_strip() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        body = json.loads(request.content.decode("utf-8"))
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-or-test-key"
        # Ollama-only keys must NOT be sent to OpenRouter.
        for forbidden in ("keep_alive", "num_gpu", "num_ctx", "think"):
            assert forbidden not in body
        return httpx.Response(
            200,
            json={
                "model": "google/gemma-4-26b-a4b-it:free",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "<think>cleanup</think>\nMeet at 6pm tomorrow.",
                        },
                    }
                ],
                "usage": {"completion_tokens": 6},
            },
        )

    client = OpenRouterClient(
        OpenRouterConfig(api_key="sk-or-test-key", model="google/gemma-4-26b-a4b-it:free"),
        transport=httpx.MockTransport(handler),
    )
    editor = AutoEditor(client)
    res = editor.edit("um meet at 5 actually no 6pm tomorrow", language="en")
    client.close()

    assert len(captured) == 1
    assert res.used_fallback is False
    assert res.text == "Meet at 6pm tomorrow."
    assert res.thinking_stripped is True
    assert res.model == "google/gemma-4-26b-a4b-it:free"


def test_openrouter_missing_key_env_fallback_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = OpenRouterClient(OpenRouterConfig(api_key=""))
    editor = AutoEditor(client)
    res = editor.edit("hello world", language="en")
    client.close()
    assert res.used_fallback is True
    assert res.text == "hello world"
    assert "api key" in (res.fallback_reason or "").lower()

    # Env var fallback works.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env-secret")

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-or-env-secret"
        return httpx.Response(429, text="Rate limited for key sk-or-env-secret")

    client2 = OpenRouterClient(
        OpenRouterConfig(api_key=""),
        transport=httpx.MockTransport(rate_limit_handler),
    )
    with pytest.raises(OllamaOfflineError) as exc_info:
        client2.chat([{"role": "user", "content": "hi"}])
    client2.close()
    assert "sk-or-env-secret" not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_openrouter_list_free_models_filters_paid_and_media() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "openai/gpt-5", "pricing": {"prompt": "0.00001", "completion": "0.00002"}},
                    {"id": "google/lyria-4", "pricing": {"prompt": "0", "completion": "0"}},
                    {"id": "z-ai/glm-5.3:free", "pricing": {"prompt": "0", "completion": "0"}},
                    {"id": "openrouter/free", "pricing": {"prompt": "0", "completion": "0"}},
                    {"id": "google/gemma-4-26b-a4b-it:free", "pricing": {"prompt": "0", "completion": "0"}},
                ]
            },
        )

    with OpenRouterClient(
        OpenRouterConfig(api_key=""),
        transport=httpx.MockTransport(handler),
    ) as client:
        free = client.list_models(free_only=True)
    assert free == [
        "openrouter/free",
        "google/gemma-4-26b-a4b-it:free",
        "z-ai/glm-5.3:free",
    ]


def test_config_and_build_llm_client_switch_providers(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-local",
        openrouter_model="google/gemma-4-26b-a4b-it:free",
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.llm_provider == "openrouter"
    assert loaded.openrouter_api_key == "sk-or-local"
    assert loaded.openrouter_model == "google/gemma-4-26b-a4b-it:free"

    or_client = build_llm_client(loaded, OllamaConfig())
    assert isinstance(or_client, OpenRouterClient)
    or_client.close()

    default_client = build_llm_client(AppConfig(), OllamaConfig())
    assert isinstance(default_client, OllamaClient)
    default_client.close()

    # Invalid provider sanitizes back to local ollama.
    cfg_path.write_text(json.dumps({"llm_provider": "bogus"}), encoding="utf-8")
    assert load_config(cfg_path).llm_provider == "ollama"


def test_settings_window_openrouter_provider_and_probe_offscreen() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit

    from src.ui.settings_window import SettingsWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    emitted: list[AppConfig] = []
    with Database(":memory:") as db:
        win = SettingsWindow(
            config=AppConfig(),
            tone_repo=ToneRulesRepository(db),
            vocab_repo=VocabularyRepository(db),
            snippets_repo=SnippetRepository(db),
            mic_lister=lambda: [],
            loopback_lister=lambda: [],
            openrouter_probe=lambda _url, _key: ["openrouter/free", "liquid/lfm-3-1.7b:free"],
            startup_getter=lambda: False,
            startup_setter=lambda _v: True,
        )
        win.config_applied.connect(emitted.append)

        # Both sections stay enabled so users can paste keys & test before switching.
        assert win.ollama_grp.isEnabled() is True
        assert win.openrouter_grp.isEnabled() is True
        assert "Active Provider" in win.ollama_grp.title()
        assert "Active Provider" not in win.openrouter_grp.title()
        assert win.openrouter_key_input.echoMode() == QLineEdit.EchoMode.Password

        win.show_or_key_btn.setChecked(True)
        assert win.openrouter_key_input.echoMode() == QLineEdit.EchoMode.Normal

        # Paste key & choose model before switching provider, then switch & apply.
        win.openrouter_key_input.setText("sk-or-demo-key")
        win.openrouter_model_combo.setEditText("liquid/lfm-3-1.7b:free")
        idx = win.llm_provider_combo.findData("openrouter")
        win.llm_provider_combo.setCurrentIndex(idx)
        assert win.ollama_grp.isEnabled() is True
        assert win.openrouter_grp.isEnabled() is True
        assert "Active Provider" in win.openrouter_grp.title()
        assert "Active Provider" not in win.ollama_grp.title()
        win._on_openrouter_checked(True, "Online (2 free models)", ["openrouter/free", "liquid/lfm-3-1.7b:free"])
        assert "Online" in win.openrouter_status_label.text()

        assert win.apply_and_save() is True
        assert len(emitted) == 1
        assert emitted[0].llm_provider == "openrouter"
        assert emitted[0].openrouter_api_key == "sk-or-demo-key"
        assert emitted[0].openrouter_model == "liquid/lfm-3-1.7b:free"
        win.close()
