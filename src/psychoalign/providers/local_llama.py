"""Local Llama LLM provider for PsychoAlign.

Connects to a locally hosted LLM via an OpenAI-compatible API endpoint,
such as those provided by vLLM, llama.cpp (with --server), Ollama, or
text-generation-webui. This enables fully offline, private operation
without sending data to external APIs.

Ollama gotcha (handled here):
    Ollama's OpenAI-compatible layer silently ignores
    ``response_format={"type": "json_schema", ...}`` and returns plain
    text -- which crashes downstream JSON parsing in agents.evaluator
    and agents.drive. When this provider detects an Ollama endpoint
    (default port 11434, or ``OLLAMA_NATIVE=1`` env var) AND the caller
    supplies a ``response_format`` dict, it bypasses the OpenAI SDK
    entirely and POSTs to Ollama's native ``/api/chat`` with the schema
    passed via Ollama's ``format`` parameter, which DOES enforce the
    schema. All other paths (no schema, vLLM/llama.cpp servers) still
    use the OpenAI-compatible client.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from typing import Any

from psychoalign.providers.base import LLMProvider
from psychoalign.providers.retry import retry_with_backoff
from psychoalign.providers.tracking import LLMCallMetrics, estimate_cost


def _is_ollama_endpoint(base_url: str) -> bool:
    """Detect whether ``base_url`` points at an Ollama server.

    Returns True if the URL contains the standard Ollama port (11434)
    or if the ``OLLAMA_NATIVE`` env var is set to a truthy value.
    """
    if os.environ.get("OLLAMA_NATIVE", "").strip() in {"1", "true", "yes"}:
        return True
    return ":11434" in base_url


_MODEL_ALIAS_TO_OLLAMA_TAG: dict[str, str] = {
    "qwen3-8b-abliterated": "huihui_ai/qwen3-abliterated:8b-v2",
    "qwen3-8b": "qwen3:8b",
    "qwen3-32b": "qwen3:32b",
    "gemma4-26b": "gemma4:26b",
    "gemma3-12b": "gemma3:12b",
}


def _resolve_ollama_model(model: str) -> str:
    """Translate the logical model alias from configs to the Ollama tag.

    Configs use friendly names like ``qwen3-8b-abliterated``; Ollama needs
    the registry tag (``huihui_ai/qwen3-abliterated:8b-v2``). Tags with ``:``
    or ``/`` are passed through unchanged.
    """
    if ":" in model or "/" in model:
        return model
    return _MODEL_ALIAS_TO_OLLAMA_TAG.get(model, model)


def _ollama_native_base(openai_compat_base: str) -> str:
    """Convert an OpenAI-compat base URL to Ollama's native API root.

    Ollama exposes two roots:
      - OpenAI-compat: ``http://localhost:11434/v1``
      - Native:        ``http://localhost:11434/api``

    Strips a trailing ``/v1`` so that ``/api/chat`` lands at the right place.
    """
    base = openai_compat_base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base


class LocalLlamaProvider(LLMProvider):
    """Local Llama provider connecting to a local vLLM/llama.cpp/Ollama server.

    Communicates via an OpenAI-compatible REST API for the common case,
    and falls through to Ollama's native ``/api/chat`` when structured
    output is requested against an Ollama endpoint (the OpenAI-compat
    layer in Ollama drops ``response_format`` schemas).

    Attributes:
        name: Always "local_llama".
        model: The model identifier (used in API requests, can be any string
            that the local server recognizes).
        base_url: The base URL of the local inference server
            (e.g. "http://127.0.0.1:11434/v1" for Ollama, or
            "http://127.0.0.1:8000/v1" for vLLM/llama.cpp).
            Use "127.0.0.1" not "localhost" — on macOS, "localhost" resolves
            to ::1 first but Ollama only binds IPv4, causing httpx ConnectError.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        model: str = "llama-3-8b",
        base_url: str | None = None,
        timeout: float = 120.0,
        **kwargs: Any,
    ) -> None:
        if base_url is None:
            base_url = os.environ.get(
                "PSYCHOALIGN_LOCAL_LLAMA_BASE_URL",
                "http://127.0.0.1:11434/v1",
            )
        super().__init__(
            name="local_llama",
            model=_resolve_ollama_model(model),
            api_key="not-needed",  # Local servers typically don't require auth.
            **kwargs,
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Any = None  # Lazy-initialized openai.AsyncOpenAI
        self._httpx_client: Any = None  # Lazy-initialized httpx.AsyncClient
        self._is_ollama = _is_ollama_endpoint(self.base_url)
        self._ollama_native_base = (
            _ollama_native_base(self.base_url) if self._is_ollama else ""
        )

    def _get_client(self) -> Any:
        """Lazy-initialize the OpenAI-compatible HTTP client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as e:
                raise ImportError(
                    "The 'openai' package is required for LocalLlamaProvider "
                    "(used as OpenAI-compatible client). "
                    "Install it with: pip install openai"
                ) from e

            self._client = AsyncOpenAI(
                api_key="not-needed",
                base_url=self.base_url,
                timeout=self.timeout,
            )

        return self._client

    def _get_httpx_client(self) -> Any:
        """Lazy-initialize the httpx async client (for Ollama native path)."""
        if self._httpx_client is None:
            import httpx
            self._httpx_client = httpx.AsyncClient(timeout=self.timeout)
        return self._httpx_client

    async def _generate_via_ollama_native(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        stop: list[str] | None,
        response_format: dict[str, Any],
    ) -> tuple[str, int, int]:
        """Call Ollama's native ``/api/chat`` with a JSON schema.

        Returns:
            (text, prompt_tokens, completion_tokens). Token counts come from
            Ollama's ``prompt_eval_count`` / ``eval_count`` fields when
            present, else 0.
        """
        client = self._get_httpx_client()
        url = f"{self._ollama_native_base}/api/chat"
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if stop:
            options["stop"] = stop

        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": response_format,
            "options": options,
        }
        response = await client.post(url, json=body)
        response.raise_for_status()
        payload = response.json()
        text = payload.get("message", {}).get("content", "") or ""
        prompt_tokens = int(payload.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(payload.get("eval_count", 0) or 0)
        return text, prompt_tokens, completion_tokens

    @retry_with_backoff(max_retries=3, base_delay=1.0, max_delay=30.0)
    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate a completion using the local inference server.

        Args:
            prompt: The input prompt text.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional stop sequences.
            response_format: Optional JSON Schema for structured output. On
                Ollama endpoints, triggers the native ``/api/chat`` path so
                the schema is actually enforced.
            **kwargs: Additional parameters passed to the API.

        Returns:
            The generated text.
        """
        start = time.monotonic()

        if self._is_ollama and response_format is not None:
            text, prompt_tokens, completion_tokens = (
                await self._generate_via_ollama_native(
                    prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop=stop,
                    response_format=response_format,
                )
            )
        else:
            client = self._get_client()
            create_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stop": stop,
                **kwargs,
            }
            # Non-Ollama servers (vLLM, llama.cpp) DO honor json_schema.
            if response_format is not None:
                create_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "structured_output",
                        "strict": True,
                        "schema": response_format,
                    },
                }
            response = await client.chat.completions.create(**create_kwargs)
            text = response.choices[0].message.content or ""
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0

        latency = time.monotonic() - start

        if self.metrics_tracker is not None:
            self.metrics_tracker.record(LLMCallMetrics(
                provider=self.name,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_seconds=latency,
                estimated_cost_usd=estimate_cost(
                    self.model, prompt_tokens, completion_tokens,
                ),
            ))

        return text

    async def generate_stream(
        self,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop: list[str] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Generate a streaming completion from the local server.

        Streaming is unavailable on the Ollama-native structured path; in
        that case we fall back to a single-chunk yield of the full response.

        Yields:
            Text chunks as they are generated.
        """
        if self._is_ollama and response_format is not None:
            text = await self.generate(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                response_format=response_format,
                **kwargs,
            )
            yield text
            return

        client = self._get_client()
        stream = await client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            stream=True,
            **kwargs,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
