"""Local Ollama HTTP client with keep_alive, num_gpu, think=false, and offline handling."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import httpx


class OllamaError(RuntimeError):
    """Base error for local Ollama API failures."""


class OllamaOfflineError(OllamaError):
    """Raised when Ollama cannot be reached or times out."""


@dataclass(frozen=True)
class OllamaConfig:
    """Configuration for local Ollama dictation and summarization (Eco defaults)."""

    base_url: str = "http://localhost:11434"
    model: str = "qwen3:1.7b"
    keep_alive: str | int = "2m"
    num_ctx: int = 2048
    num_gpu: int | None = 0  # Eco default: 0 keeps LLM on CPU/RAM (~1.0 GB total app VRAM).
    temperature: float = 0.05
    think: bool = False
    timeout_s: float = 45.0


@dataclass(frozen=True)
class OllamaResponse:
    """Normalized response from Ollama ``/api/chat``."""

    text: str
    model: str
    done_reason: str | None = None
    total_duration_s: float = 0.0
    load_duration_s: float = 0.0
    eval_count: int = 0


ChatMessage = dict[str, str]


class OllamaClient:
    """Sync HTTP client for ``http://localhost:11434`` with graceful error handling."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or OllamaConfig()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            base_url=self.config.base_url.rstrip("/"),
            timeout=self.config.timeout_s,
            transport=transport,
        )
        # Remember models that reject the top-level ``think`` parameter.
        self._no_think_models: set[str] = set()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _build_chat_payload(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
        stream: bool,
        keep_alive: str | int,
        num_ctx: int,
        num_gpu: int | None,
        temperature: float,
        think: bool | None,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": num_ctx,
        }
        if num_gpu is not None:
            options["num_gpu"] = int(num_gpu)

        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": stream,
            "keep_alive": keep_alive,
            "options": options,
        }
        if think is not None and model not in self._no_think_models:
            payload["think"] = think
        return payload

    def _is_think_unsupported_error(self, response: httpx.Response) -> bool:
        if response.status_code != 400:
            return False
        body = response.text.lower()
        return "think" in body

    def _wrap_request_error(self, exc: Exception) -> OllamaOfflineError:
        return OllamaOfflineError(
            f"Ollama is offline or unreachable at {self.config.base_url}: {exc}"
        )

    def health_check(self) -> bool:
        """Return True if the local Ollama daemon responds to ``/api/tags``."""
        try:
            resp = self._client.get("/api/tags", timeout=min(self.config.timeout_s, 3.0))
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        """Return names of locally pulled Ollama models."""
        try:
            resp = self._client.get("/api/tags", timeout=min(self.config.timeout_s, 5.0))
        except httpx.HTTPError as exc:
            raise self._wrap_request_error(exc) from exc
        if resp.status_code != 200:
            raise OllamaError(f"Ollama /api/tags returned HTTP {resp.status_code}: {resp.text}")
        data = resp.json()
        models = data.get("models", [])
        return [str(entry.get("name", "")) for entry in models if entry.get("name")]

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        keep_alive: str | int | None = None,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
        use_default_num_gpu: bool = True,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> OllamaResponse:
        """Send a non-streaming ``/api/chat`` request with automatic ``think`` fallback."""
        target_model = model or self.config.model
        effective_keep_alive = self.config.keep_alive if keep_alive is None else keep_alive
        effective_num_ctx = self.config.num_ctx if num_ctx is None else num_ctx
        effective_num_gpu = self.config.num_gpu if (num_gpu is None and use_default_num_gpu) else num_gpu
        effective_temp = self.config.temperature if temperature is None else temperature
        effective_think = self.config.think if think is None else think

        payload = self._build_chat_payload(
            messages,
            model=target_model,
            stream=False,
            keep_alive=effective_keep_alive,
            num_ctx=effective_num_ctx,
            num_gpu=effective_num_gpu,
            temperature=effective_temp,
            think=effective_think,
        )

        t0 = time.perf_counter()
        try:
            resp = self._client.post("/api/chat", json=payload)
            if "think" in payload and self._is_think_unsupported_error(resp):
                self._no_think_models.add(target_model)
                payload.pop("think", None)
                resp = self._client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise self._wrap_request_error(exc) from exc

        elapsed = time.perf_counter() - t0
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama /api/chat failed (HTTP {resp.status_code}) for '{target_model}': {resp.text}"
            )

        data = resp.json()
        message = data.get("message") or {}
        content = str(message.get("content", ""))
        total_ns = data.get("total_duration")
        load_ns = data.get("load_duration")
        total_s = (float(total_ns) / 1e9) if isinstance(total_ns, (int, float)) else elapsed
        load_s = (float(load_ns) / 1e9) if isinstance(load_ns, (int, float)) else 0.0
        return OllamaResponse(
            text=content,
            model=str(data.get("model", target_model)),
            done_reason=data.get("done_reason"),
            total_duration_s=total_s,
            load_duration_s=load_s,
            eval_count=int(data.get("eval_count", 0) or 0),
        )

    def chat_stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        keep_alive: str | int | None = None,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
        use_default_num_gpu: bool = True,
        temperature: float | None = None,
        think: bool | None = None,
    ) -> Iterator[str]:
        """Yield streamed text chunks from Ollama ``/api/chat``."""
        target_model = model or self.config.model
        effective_keep_alive = self.config.keep_alive if keep_alive is None else keep_alive
        effective_num_ctx = self.config.num_ctx if num_ctx is None else num_ctx
        effective_num_gpu = self.config.num_gpu if (num_gpu is None and use_default_num_gpu) else num_gpu
        effective_temp = self.config.temperature if temperature is None else temperature
        effective_think = self.config.think if think is None else think

        payload = self._build_chat_payload(
            messages,
            model=target_model,
            stream=True,
            keep_alive=effective_keep_alive,
            num_ctx=effective_num_ctx,
            num_gpu=effective_num_gpu,
            temperature=effective_temp,
            think=effective_think,
        )

        try:
            with self._client.stream("POST", "/api/chat", json=payload) as resp:
                if "think" in payload and self._is_think_unsupported_error(resp):
                    self._no_think_models.add(target_model)
                    payload.pop("think", None)
                    resp.read()
                    yield from self.chat_stream(
                        messages,
                        model=target_model,
                        keep_alive=effective_keep_alive,
                        num_ctx=effective_num_ctx,
                        num_gpu=effective_num_gpu,
                        use_default_num_gpu=False,
                        temperature=effective_temp,
                        think=None,
                    )
                    return

                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise OllamaError(
                        f"Ollama /api/chat stream failed (HTTP {resp.status_code}): {body}"
                    )

                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    delta = str(msg.get("content", ""))
                    if delta:
                        yield delta
        except httpx.HTTPError as exc:
            raise self._wrap_request_error(exc) from exc

    def unload_model(self, model: str | None = None) -> bool:
        """Ask Ollama to unload ``model`` immediately (``keep_alive=0``)."""
        target_model = model or self.config.model
        try:
            resp = self._client.post(
                "/api/generate",
                json={"model": target_model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=min(self.config.timeout_s, 10.0),
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
