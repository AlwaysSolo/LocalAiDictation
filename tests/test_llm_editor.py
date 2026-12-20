"""Unit tests for Phase 2 local Ollama auto-editor (mocked HTTP, offline-safe)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from src.llm.cli_test import DEFAULT_BENCHMARK_CASES, build_parser, evaluate_case
from src.llm.editor import AutoEditor, clean_llm_output
from src.llm.ollama_client import OllamaClient, OllamaConfig, OllamaOfflineError
from src.llm.prompts import build_edit_messages


def _make_chat_transport(
    reply_text: str,
    *,
    captured_payloads: list[dict[str, Any]] | None = None,
    reject_think_once: bool = False,
    model_name: str = "qwen3:1.7b",
) -> httpx.MockTransport:
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": model_name}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})

        payload = json.loads(request.content.decode("utf-8"))
        if captured_payloads is not None:
            captured_payloads.append(payload)

        attempts["count"] += 1
        if reject_think_once and "think" in payload and attempts["count"] == 1:
            return httpx.Response(400, json={"error": "unknown field 'think'"})

        return httpx.Response(
            200,
            json={
                "model": payload.get("model", model_name),
                "message": {"role": "assistant", "content": reply_text},
                "done_reason": "stop",
                "total_duration": 250_000_000,
                "load_duration": 50_000_000,
                "eval_count": 12,
            },
        )

    return httpx.MockTransport(_handler)


@pytest.mark.parametrize(
    ("raw_output", "expected_clean", "expected_think_stripped"),
    [
        ("<think>let me check fillers</think>Let's meet at 6pm.", "Let's meet at 6pm.", True),
        ("<THINK>reasoning\nmultiline</THINK>\nسلام، من می\u200cخوام بیام.", "سلام، من می\u200cخوام بیام.", True),
        ("Clean text.<think>truncated tail never closed", "Clean text.", True),
        ("Here is the edited text: Let's ship today.", "Let's ship today.", False),
        ("Here's the cleaned text:\n- Milk\n- Eggs", "- Milk\n- Eggs", False),
        ("متن اصلاح\u200cشده: بذار ساعت پنج تماس بگیریم.", "بذار ساعت پنج تماس بگیریم.", False),
        ('"Let\'s meet at 6pm tomorrow."', "Let's meet at 6pm tomorrow.", False),
        ("«سلام، فردا می\u200cآی؟»", "سلام، فردا می\u200cآی؟", False),
        ('He said "hi" and "bye".', 'He said "hi" and "bye".', False),
        ("```markdown\nBuy groceries:\n- Milk\n- Bread\n```", "Buy groceries:\n- Milk\n- Bread", False),
    ],
)
def test_clean_llm_output_sanitizes_wrappers_and_preserves_zwnj(
    raw_output: str,
    expected_clean: str,
    expected_think_stripped: bool,
) -> None:
    cleaned, think_stripped = clean_llm_output(raw_output)
    assert cleaned == expected_clean
    assert think_stripped is expected_think_stripped


@pytest.mark.parametrize(
    ("case_name", "simulated_llm_output"),
    [
        ("en_fillers", "We need to ship the build today."),
        ("en_self_correction_time", "Let's meet at 6pm tomorrow."),
        ("en_list_formatting", "Grab three items:\n- Coffee\n- Oat milk\n- Bananas"),
        ("en_tech_casing", "Please push the fix to GitHub and update the API documentation."),
        ("en_number_correction", "Order 20 licenses for the team."),
        ("en_abandoned_false_start", "What should I do?"),
        ("en_question_punct", "Are we still doing the demo on Friday afternoon?"),
        ("fa_fillers_zwnj", "سلام، من می\u200cخوام فردا برم دفتر، ولی خب نمی\u200cشه."),
        ("fa_self_correction_time", "بذار ساعت پنج جلسه رو بذاریم."),
        ("fa_colloquial_keep", "چطوری رفیق؟ امروز خیلی سرم شلوغه ولی شب حتما میام."),
        ("fa_code_switch", "روی API جدید یه باگ پیدا کردم، باید pull request بفرستم."),
        ("fa_list_formatting", "سه تا چیز لازم دارم:\n- نون\n- شیر\n- پنیر"),
        ("fa_question_punct", "فردا صبح ساعت نه جلسه داریم؟"),
    ],
)
def test_editor_edge_cases_en_and_fa_scenarios(
    case_name: str,
    simulated_llm_output: str,
) -> None:
    case = next(c for c in DEFAULT_BENCHMARK_CASES if c.name == case_name)
    transport = _make_chat_transport(simulated_llm_output)
    client = OllamaClient(OllamaConfig(model="qwen3:1.7b", keep_alive="2m"), transport=transport)
    editor = AutoEditor(client)

    result = editor.edit(case.raw_text, language=case.language)
    assert result.used_fallback is False
    ok, reasons = evaluate_case(case, result.text)
    assert ok is True, f"Case {case.name} failed: {reasons}"


def test_ollama_payload_sends_think_false_keep_alive_and_num_gpu() -> None:
    captured: list[dict[str, Any]] = []
    transport = _make_chat_transport("Let's meet at 6pm.", captured_payloads=captured)
    cfg = OllamaConfig(model="qwen3:1.7b", keep_alive="2m", num_ctx=2048, num_gpu=0, temperature=0.05)
    client = OllamaClient(cfg, transport=transport)
    editor = AutoEditor(client)

    res = editor.edit("um meet at 5 actually 6pm", language="en", vocabulary=["LocalFlow"])
    assert res.text == "Let's meet at 6pm."
    assert len(captured) == 1
    payload = captured[0]
    assert payload["think"] is False
    assert payload["keep_alive"] == "2m"
    assert payload["options"]["num_ctx"] == 2048
    assert payload["options"]["num_gpu"] == 0
    assert payload["options"]["temperature"] == 0.05
    # System prompt stays compact and includes vocabulary hint.
    sys_msg = payload["messages"][0]["content"]
    assert "LocalFlow" in sys_msg
    assert "false starts" in sys_msg.lower()
    assert len(sys_msg) < 1000
    assert OllamaConfig().timeout_s == 45.0
    assert OllamaConfig().num_gpu == 0

    # GPU override (num_gpu=None) omits num_gpu so Ollama uses GPU.
    editor.edit("hello there", num_gpu=None, override_num_gpu=True)
    assert "num_gpu" not in captured[1]["options"]


def test_ollama_retries_without_think_when_model_rejects_field() -> None:
    captured: list[dict[str, Any]] = []
    transport = _make_chat_transport(
        "Clean output.",
        captured_payloads=captured,
        reject_think_once=True,
        model_name="gemma3:1b",
    )
    client = OllamaClient(OllamaConfig(model="gemma3:1b", think=False), transport=transport)
    editor = AutoEditor(client)

    res1 = editor.edit("um clean output", model="gemma3:1b")
    assert res1.text == "Clean output."
    assert "think" in captured[0]
    assert "think" not in captured[1]

    # Second call skips 'think' immediately based on cached model compatibility.
    res2 = editor.edit("uh second call", model="gemma3:1b")
    assert res2.text == "Clean output."
    assert "think" not in captured[2]


def test_offline_empty_and_think_only_fallback_gracefully() -> None:
    def _offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    offline_client = OllamaClient(transport=httpx.MockTransport(_offline_handler))
    assert offline_client.health_check() is False
    with pytest.raises(OllamaOfflineError):
        offline_client.list_models()

    editor = AutoEditor(offline_client)
    res = editor.edit("  سلام این یک تست است  ", language="fa")
    assert res.used_fallback is True
    assert res.text == "سلام این یک تست است"

    # Empty / whitespace input short-circuits with no HTTP call.
    res_empty = editor.edit("   \n  ")
    assert res_empty.text == ""
    assert res_empty.used_fallback is False

    # Model returning only <think>...</think> falls back to raw text.
    think_only = OllamaClient(transport=_make_chat_transport("<think>only thoughts</think>"))
    res_think = AutoEditor(think_only).edit("Raw words stay safe.")
    assert res_think.used_fallback is True
    assert res_think.fallback_reason == "empty_llm_output"
    assert res_think.thinking_stripped is True
    assert res_think.text == "Raw words stay safe."


def test_chat_stream_and_prompts_and_cli_parser() -> None:
    def _stream_handler(request: httpx.Request) -> httpx.Response:
        body = (
            '{"message":{"content":"Let\'s "}}\n'
            '{"message":{"content":"meet at 6pm."}}\n'
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(transport=httpx.MockTransport(_stream_handler))
    msgs = build_edit_messages("um meet at 5 actually 6pm", language="en", tone="casual")
    assert msgs[0]["role"] == "system"
    assert msgs[-1] == {"role": "user", "content": "um meet at 5 actually 6pm"}
    assert "".join(client.chat_stream(msgs)) == "Let's meet at 6pm."

    args = build_parser().parse_args(["--benchmark", "--models", "gemma3:1b", "qwen3:1.7b"])
    assert args.benchmark is True
    assert args.models == ["gemma3:1b", "qwen3:1.7b"]

    assert len(DEFAULT_BENCHMARK_CASES) >= 10
    bad_ok, bad_reasons = evaluate_case(DEFAULT_BENCHMARK_CASES[0], "Here is the edited text: um ship today")
    assert bad_ok is False
    assert any("wrapper" in r for r in bad_reasons)
