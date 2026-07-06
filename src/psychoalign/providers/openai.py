"""OpenAI LLM provider for PsychoAlign.

Connects to the OpenAI API (GPT-5.2, GPT-4o, etc.) for agent generation.
Supports both standard OpenAI and Azure OpenAI endpoints.
Supports both standard and streaming completions via the openai Python SDK.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from typing import Any

from psychoalign.providers.base import LLMProvider
from psychoalign.providers.retry import retry_with_backoff
from psychoalign.providers.tracking import LLMCallMetrics, estimate_cost


class OpenAIProvider(LLMProvider):
    """OpenAI provider using the openai Python SDK.

    Requires the ``openai`` package to be installed and an API key to be
    set (via constructor argument or environment variable).

    Supports Azure OpenAI: if ``azure_endpoint`` is provided (or the
    ``AZURE_OPENAI_ENDPOINT`` environment variable is set), the provider
    will use ``AsyncAzureOpenAI`` instead of ``AsyncOpenAI``.

    Attributes:
        name: Always "openai".
        model: The OpenAI model identifier or Azure deployment name.
        api_key: OpenAI or Azure API key.
        base_url: Optional custom API base URL (for proxies, etc.).
        azure_endpoint: Azure OpenAI endpoint URL.
        api_version: Azure OpenAI API version.
    """

    def __init__(
        self,
        model: str = "gpt-5.2",
        api_key: str | None = None,
        base_url: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str | None = None,
        **kwargs: Any,
    ) -> None:
        # Resolve Azure config from env vars if not explicitly provided.
        self.azure_endpoint = azure_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")
        self.api_version = api_version or os.environ.get(
            "AZURE_OPENAI_API_VERSION", "2024-12-01-preview"
        )
        self.is_azure = bool(self.azure_endpoint)

        # Pick the right API key source.
        if api_key:
            resolved_key = api_key
        elif self.is_azure:
            resolved_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        else:
            resolved_key = os.environ.get("OPENAI_API_KEY", "")

        super().__init__(
            name="openai",
            model=model,
            api_key=resolved_key,
            **kwargs,
        )
        self.base_url = base_url
        self._client: Any = None  # Lazy-initialized

    def _get_client(self) -> Any:
        """Lazy-initialize the async OpenAI client.

        Returns:
            An ``AsyncAzureOpenAI`` or ``AsyncOpenAI`` client instance.

        Raises:
            ImportError: If the ``openai`` package is not installed.
            ValueError: If no API key is configured.
        """
        if self._client is None:
            try:
                from openai import AsyncAzureOpenAI, AsyncOpenAI
            except ImportError as e:
                raise ImportError(
                    "The 'openai' package is required for OpenAIProvider. "
                    "Install it with: pip install openai"
                ) from e

            if not self.api_key:
                raise ValueError(
                    "OpenAI API key is required. Set OPENAI_API_KEY (or "
                    "AZURE_OPENAI_API_KEY for Azure) environment variable "
                    "or pass api_key to OpenAIProvider."
                )

            if self.is_azure:
                self._client = AsyncAzureOpenAI(
                    api_key=self.api_key,
                    azure_endpoint=self.azure_endpoint,
                    api_version=self.api_version,
                    timeout=120.0,
                )
            else:
                client_kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": 120.0}
                if self.base_url:
                    client_kwargs["base_url"] = self.base_url
                self._client = AsyncOpenAI(**client_kwargs)

        return self._client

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
        """Generate a completion using the OpenAI API.

        Args:
            prompt: The input prompt text.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional stop sequences.
            response_format: Optional JSON Schema dict for structured output.
            **kwargs: Additional parameters passed to the API.

        Returns:
            The generated text.
        """
        client = self._get_client()
        start = time.monotonic()

        # Extract system prompt before passing kwargs to the SDK.
        system = kwargs.pop("system", None)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "stop": stop,
        }

        # Structured output: wrap schema in OpenAI's json_schema format.
        if response_format is not None:
            create_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response_schema",
                    "strict": True,
                    "schema": response_format,
                },
            }

        create_kwargs.update(kwargs)

        response = await client.chat.completions.create(**create_kwargs)

        latency = time.monotonic() - start
        text = response.choices[0].message.content or ""

        # Track metrics if tracker is available
        if self.metrics_tracker is not None:
            usage = response.usage
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            self.metrics_tracker.record(LLMCallMetrics(
                provider=self.name,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_seconds=latency,
                estimated_cost_usd=estimate_cost(
                    self.model, prompt_tokens, completion_tokens,
                ),
                model_version=getattr(response, "model", None),
                system_fingerprint=getattr(response, "system_fingerprint", None),
                request_id=getattr(response, "id", None),
            ))

        return text

    async def generate_stream(
        self,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Generate a streaming completion using the OpenAI API.

        Yields:
            Text chunks as they are generated.
        """
        client = self._get_client()
        system = kwargs.pop("system", None)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens,
            stop=stop,
            stream=True,
            **kwargs,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
