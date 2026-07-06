"""Anthropic LLM provider for PsychoAlign.

Connects to the Anthropic API (Claude models) for agent generation.
Supports both direct Anthropic API and Azure AI Foundry endpoints.
Supports both standard and streaming completions via the anthropic Python SDK.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from typing import Any

from psychoalign.providers.base import LLMProvider
from psychoalign.providers.tracking import LLMCallMetrics, estimate_cost


class AnthropicProvider(LLMProvider):
    """Anthropic provider using the anthropic Python SDK.

    Requires the ``anthropic`` package to be installed and an API key to be
    set (via constructor argument or environment variable).

    Supports Azure AI Foundry: if ``azure_endpoint`` is provided (or the
    ``AZURE_ANTHROPIC_ENDPOINT`` environment variable is set), the provider
    will use ``AsyncAnthropicFoundry`` for Azure-hosted Claude models.

    The Anthropic SDK has built-in retry logic, so we rely on that rather
    than adding our own retry decorator.

    Attributes:
        name: Always "anthropic".
        model: The Anthropic model identifier (e.g. "claude-opus-4-6").
        api_key: Anthropic or Azure API key.
        max_retries: Maximum number of API retries on transient errors.
        azure_endpoint: Azure AI Foundry endpoint URL.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        max_retries: int = 3,
        azure_endpoint: str | None = None,
        **kwargs: Any,
    ) -> None:
        # Resolve Azure config from env vars if not explicitly provided.
        self.azure_endpoint = azure_endpoint or os.environ.get("AZURE_ANTHROPIC_ENDPOINT")
        self.is_azure = bool(self.azure_endpoint)

        # Pick the right API key source.
        if api_key:
            resolved_key = api_key
        elif self.is_azure:
            resolved_key = os.environ.get("AZURE_ANTHROPIC_API_KEY", "")
        else:
            resolved_key = os.environ.get("ANTHROPIC_API_KEY", "")

        super().__init__(
            name="anthropic",
            model=model,
            api_key=resolved_key,
            **kwargs,
        )
        self.max_retries = max_retries
        self._client: Any = None  # Lazy-initialized

    def _get_client(self) -> Any:
        """Lazy-initialize the async Anthropic client.

        Returns:
            An ``AsyncAnthropicFoundry`` (Azure) or ``AsyncAnthropic`` client.

        Raises:
            ImportError: If the ``anthropic`` package is not installed.
            ValueError: If no API key is configured.
        """
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as e:
                raise ImportError(
                    "The 'anthropic' package is required for AnthropicProvider. "
                    "Install it with: pip install anthropic"
                ) from e

            if not self.api_key:
                raise ValueError(
                    "Anthropic API key is required. Set ANTHROPIC_API_KEY (or "
                    "AZURE_ANTHROPIC_API_KEY for Azure) environment variable "
                    "or pass api_key to AnthropicProvider."
                )

            if self.is_azure:
                # Azure AI Foundry endpoint (e.g. https://...services.ai.azure.com/anthropic/).
                # The Anthropic SDK appends /v1/messages to the base_url automatically.
                base_url = self.azure_endpoint.rstrip("/")
                self._client = AsyncAnthropic(
                    api_key=self.api_key,
                    base_url=base_url,
                    max_retries=self.max_retries,
                    timeout=120.0,
                )
            else:
                self._client = AsyncAnthropic(
                    api_key=self.api_key,
                    max_retries=self.max_retries,
                    timeout=120.0,
                )

        return self._client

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
        """Generate a completion using the Anthropic API.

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

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if stop:
            create_kwargs["stop_sequences"] = stop

        # Structured output: SDK v0.78+ uses output_config for both
        # direct and Azure endpoints.
        if response_format is not None:
            schema_payload = {"type": "json_schema", "schema": response_format}
            create_kwargs["output_config"] = {"format": schema_payload}
            if self.is_azure:
                # Azure may require the beta header for structured outputs.
                extra_headers = kwargs.pop("extra_headers", {})
                extra_headers["anthropic-beta"] = "structured-outputs-2025-11-13"
                kwargs["extra_headers"] = extra_headers

        create_kwargs.update(kwargs)

        response = await client.messages.create(**create_kwargs)

        latency = time.monotonic() - start

        # Extract text from the response content blocks.
        text_parts = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)
        text = "".join(text_parts)

        # Track metrics if tracker is available
        if self.metrics_tracker is not None:
            usage = response.usage
            prompt_tokens = usage.input_tokens if usage else 0
            completion_tokens = usage.output_tokens if usage else 0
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
        """Generate a streaming completion using the Anthropic API.

        Yields:
            Text chunks as they are generated.
        """
        client = self._get_client()

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if stop:
            create_kwargs["stop_sequences"] = stop
        create_kwargs.update(kwargs)

        async with client.messages.stream(**create_kwargs) as stream:
            async for text in stream.text_stream:
                yield text
