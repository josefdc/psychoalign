"""Google LLM provider for PsychoAlign.

Connects to the Google Generative AI API (Gemini models) for agent generation.
Supports both standard and streaming completions via the google-genai Python SDK.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any

logger = logging.getLogger(__name__)

from psychoalign.providers.base import LLMProvider
from psychoalign.providers.retry import retry_with_backoff
from psychoalign.providers.tracking import LLMCallMetrics, estimate_cost


class GoogleProvider(LLMProvider):
    """Google Generative AI (Gemini) provider.

    Requires the ``google-genai`` package to be installed and an API
    key to be set (via constructor argument or ``GOOGLE_API_KEY`` environment
    variable).

    Attributes:
        name: Always "google".
        model: The Gemini model identifier (e.g. "gemini-3-flash", "gemini-3-pro").
        api_key: Google API key.
    """

    def __init__(
        self,
        model: str = "gemini-3-flash-preview",
        api_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="google",
            model=model,
            api_key=api_key or os.environ.get("GOOGLE_API_KEY"),
            **kwargs,
        )
        self._client: Any = None  # Lazy-initialized genai.Client

    def _get_client(self) -> Any:
        """Lazy-initialize the Google GenAI client.

        Returns:
            A ``google.genai.Client`` instance.

        Raises:
            ImportError: If the ``google-genai`` package is not installed.
            ValueError: If no API key is configured.
        """
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:
                raise ImportError(
                    "The 'google-genai' package is required for GoogleProvider. "
                    "Install it with: pip install google-genai"
                ) from e

            if not self.api_key:
                raise ValueError(
                    "Google API key is required. Set GOOGLE_API_KEY environment "
                    "variable or pass api_key to GoogleProvider."
                )

            self._client = genai.Client(api_key=self.api_key)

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
        """Generate a completion using the Google Generative AI API.

        Args:
            prompt: The input prompt text.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional stop sequences.
            response_format: Optional JSON Schema dict for structured output.
            **kwargs: Additional parameters.

        Returns:
            The generated text.
        """
        client = self._get_client()
        start = time.monotonic()

        try:
            from google.genai import types
        except ImportError:
            types = None  # type: ignore[assignment]

        # Extract system prompt before passing kwargs to the SDK.
        system = kwargs.pop("system", None)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if stop:
            config_kwargs["stop_sequences"] = stop
        if system:
            config_kwargs["system_instruction"] = system

        # Structured output: force JSON with schema.
        if response_format is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_json_schema"] = response_format
            logger.debug("Gemini structured output enabled: %s", list(response_format.get("properties", {}).keys()))

        if types is not None:
            gen_config = types.GenerateContentConfig(**config_kwargs)
        else:
            gen_config = config_kwargs  # type: ignore[assignment]

        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=gen_config,
                **kwargs,
            ),
            timeout=120.0,
        )

        latency = time.monotonic() - start
        text = response.text or ""

        # Track metrics if tracker is available
        if self.metrics_tracker is not None:
            prompt_tokens = 0
            completion_tokens = 0
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                prompt_tokens = getattr(
                    response.usage_metadata, "prompt_token_count", 0
                ) or 0
                completion_tokens = getattr(
                    response.usage_metadata, "candidates_token_count", 0
                ) or 0
            model_version = None
            if hasattr(response, "model_version"):
                model_version = response.model_version
            self.metrics_tracker.record(LLMCallMetrics(
                provider=self.name,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_seconds=latency,
                estimated_cost_usd=estimate_cost(
                    self.model, prompt_tokens, completion_tokens,
                ),
                model_version=model_version,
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
        """Generate a streaming completion using the Google Generative AI API.

        Yields:
            Text chunks as they are generated.
        """
        client = self._get_client()

        try:
            from google.genai import types
        except ImportError:
            types = None  # type: ignore[assignment]

        # Extract system prompt before passing kwargs to the SDK.
        system = kwargs.pop("system", None)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if stop:
            config_kwargs["stop_sequences"] = stop
        if system:
            config_kwargs["system_instruction"] = system

        if types is not None:
            gen_config = types.GenerateContentConfig(**config_kwargs)
        else:
            gen_config = config_kwargs  # type: ignore[assignment]

        async for chunk in await client.aio.models.generate_content_stream(
            model=self.model,
            contents=prompt,
            config=gen_config,
            **kwargs,
        ):
            if chunk.text:
                yield chunk.text
