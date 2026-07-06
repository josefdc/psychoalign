"""Base class for LLM providers in PsychoAlign.

Providers abstract the interface to different LLM backends (OpenAI, Anthropic,
Google, local models), allowing agents to be backend-agnostic. Each provider
implements generation with optional streaming support.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class LLMProvider(ABC):
    """Abstract base class for LLM providers.

    All providers must implement the ``generate`` method. Streaming is
    supported through ``generate_stream`` (optional; defaults to falling
    back to non-streaming generation).

    Attributes:
        name: Human-readable name of the provider (e.g. "openai", "anthropic").
        model: The default model identifier to use.
        api_key: API key for authentication (if applicable).
    """

    def __init__(
        self,
        name: str,
        model: str,
        api_key: str | None = None,
        metrics_tracker: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.name = name
        self.model = model
        self.api_key = api_key
        self.metrics_tracker = metrics_tracker
        self._extra_config = kwargs

    @abstractmethod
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
        """Generate a completion for the given prompt.

        Args:
            prompt: The input prompt or message to send to the model.
            temperature: Sampling temperature (0.0 = deterministic, higher = more random).
            max_tokens: Maximum number of tokens to generate.
            stop: Optional list of stop sequences.
            response_format: Optional JSON Schema dict to enforce structured
                output. When provided, the model is constrained to return
                valid JSON matching the schema. Each provider translates
                this to its native structured-output API. Example::

                    {"type": "object",
                     "properties": {"score": {"type": "number"}},
                     "required": ["score"],
                     "additionalProperties": False}
            **kwargs: Additional provider-specific parameters.

        Returns:
            The generated text completion.
        """
        ...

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
        """Generate a streaming completion.

        Yields chunks of text as they are generated. The default
        implementation falls back to non-streaming generation and
        yields the complete result as a single chunk.

        Args:
            prompt: The input prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens.
            stop: Stop sequences.
            response_format: Optional JSON Schema dict for structured output.
            **kwargs: Additional parameters.

        Yields:
            Text chunks as they are generated.
        """
        # Default fallback: non-streaming generation.
        result = await self.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            response_format=response_format,
            **kwargs,
        )
        yield result

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} model={self.model!r}>"
