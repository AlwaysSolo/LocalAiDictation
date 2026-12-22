"""Optional OpenRouter.ai HTTP client matching OllamaClient's chat interface.

Defaults remain 100% local Ollama; OpenRouter is opt-in via Settings or config.
Never logs or leaks the API key in error messages.
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from src.llm.ollama_client import ChatMessage, OllamaError, OllamaOfflineError, OllamaResponse

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

RECOMMENDED_FREE_MODELS: tuple[str, ...] = (
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "liquid/lfm-3-1.7b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "z-ai/glm-5.3:free",
)


@dataclass(frozen=True)
class OpenRouterConfig:
    """Configuration for optional OpenRouter cloud auto-editing and summarization."""

    base_url: str = DEFAULT_OPENROUTER_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_OPENROUTER_MODEL
    temperature: float = 0.05
    timeout_s: float = 15.0
    app_title: str = "LocalFlow"
    http_referer: str = "https://github.com/AlwaysSolo/LocalAiDictation"
    num_gpu: int | None = None  # Compatibility attribute for AutoEditor.


def resolve_openrouter_api_key(configured_key: str = "") -> str:
    """Return configured key, falling back to ``OPENROUTER_API_KEY`` env var."""
    cleaned = (configured_key or "").strip()
    if cleaned:
        return cleaned
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def _extract_message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


class OpenRouterClient:
    """Sync OpenAI-compatible client for ``https://openrouter.ai/api/v1``.

    Implements the same ``chat`` / ``list_models`` / ``health_check`` / ``unload_model``
    surface as ``OllamaClient`` so ``AutoEditor`` and ``MeetingSummarizer`` work
    unchanged and fall back gracefully on missing keys, timeouts, or 429 rate limits.
    """

    def __init__(
        self,
        config: OpenRouterConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or OpenRouterConfig()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.config.base_url.rstrip("/"),
            timeout=self.config.timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenRouterClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _effective_api_key(self) -> str:
        return resolve_openrouter_api_key(self.config.api_key)

    def _headers(self, api_key: str | None = None) -> dict[str, str]:
        headers = {
            "HTTP-Referer": self.config.http_referer,
            "X-Title": self.config.app_title,
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _redact(self, text: str, api_key: str) -> str:
        if api_key and api_key in text:
            return text.replace(api_key, "***")
        return text

    def health_check(self) -> bool:
        """Return True if OpenRouter's model catalog endpoint responds with HTTP 200."""
        try:
            resp = self._client.get(
                "/models",
                headers=self._headers(self._effective_api_key() or None),
                timeout=min(self.config.timeout_s, 5.0),
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self, *, free_only: bool = True) -> list[str]:
        """List available OpenRouter text models (free tier only by default)."""
        api_key = self._effective_api_key()
        try:
            resp = self._client.get(
                "/models",
                headers=self._headers(api_key or None),
                timeout=min(self.config.timeout_s, 8.0),
            )
        except httpx.HTTPError as exc:
            raise OllamaOfflineError(
                f"OpenRouter is unreachable: {self._redact(str(exc), api_key)}"
            ) from exc

        if resp.status_code != 200:
            raise OllamaError(
                f"OpenRouter /models returned HTTP {resp.status_code}: "
                f"{self._redact(resp.text[:200], api_key)}"
            )

        data = resp.json()
        raw_models = data.get("data", []) if isinstance(data, dict) else []
        results: list[str] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            model_id = str(entry.get("id", "")).strip()
            if not model_id:
                continue
            if free_only:
                if model_id != "openrouter/free" and not model_id.endswith(":free"):
                    continue
            results.append(model_id)

        results.sort(key=lambda mid: (0 if mid == "openrouter/free" else 1, mid))
        return results

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        keep_alive: str | int | None = None,  # noqa: ARG002 - Ollama compatibility
        num_ctx: int | None = None,  # noqa: ARG002 - Ollama compatibility
        num_gpu: int | None = None,  # noqa: ARG002 - Ollama compatibility
        use_default_num_gpu: bool = True,  # noqa: ARG002 - Ollama compatibility
        temperature: float | None = None,
        think: bool | None = None,  # noqa: ARG002 - Ollama compatibility
    ) -> OllamaResponse:
        """Send a non-streaming ``/chat/completions`` request to OpenRouter."""
        api_key = self._effective_api_key()
        if not api_key:
            raise OllamaOfflineError(
                "OpenRouter API key is missing (set it in Settings or OPENROUTER_API_KEY)."
            )

        target_model = (model or self.config.model).strip() or DEFAULT_OPENROUTER_MODEL
        effective_temp = self.config.temperature if temperature is None else temperature
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": list(messages),
            "temperature": effective_temp,
        }

        t0 = time.perf_counter()
        try:
            resp = self._client.post(
                "/chat/completions",
                headers=self._headers(api_key),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise OllamaOfflineError(
                f"OpenRouter unreachable or timed out: {self._redact(str(exc), api_key)}"
            ) from exc
        elapsed = time.perf_counter() - t0

        if resp.status_code == 429 or resp.status_code >= 500:
            raise OllamaOfflineError(
                f"OpenRouter temporarily unavailable (HTTP {resp.status_code}): "
                f"{self._redact(resp.text[:200], api_key)}"
            )
        if resp.status_code != 200:
            raise OllamaError(
                f"OpenRouter /chat/completions failed (HTTP {resp.status_code}) "
                f"for '{target_model}': {self._redact(resp.text[:200], api_key)}"
            )

        data = resp.json()
        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        content = _extract_message_text(message)
        usage = data.get("usage") or {}
        eval_count = int(usage.get("completion_tokens", 0) or 0)
        return OllamaResponse(
            text=content,
            model=str(data.get("model", target_model)),
            done_reason=first.get("finish_reason"),
            total_duration_s=elapsed,
            load_duration_s=0.0,
            eval_count=eval_count,
        )

    def unload_model(self, model: str | None = None) -> bool:  # noqa: ARG002
        """No-op for cloud provider (uses 0 MB local VRAM)."""
        return True
