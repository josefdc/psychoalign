"""Abstract base class for evaluation baselines."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from psychoalign.providers.base import LLMProvider


class Baseline(ABC):
    """Abstract base class that every baseline must implement.

    Primary method is ``generate_with_trace()`` which returns a trace dict
    compatible with ``traces/recorder.py`` format.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    async def generate_with_trace(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Primary method. Returns trace dict with keys:
        - final_response: str
        - rounds: list[dict]
        - metadata: dict
        """
        ...

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Convenience wrapper extracting final_response."""
        trace = await self.generate_with_trace(prompt, **kwargs)
        return trace["final_response"]

    async def generate_batch(
        self, prompts: list[str], *, concurrency: int = 5, **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Batch generation with concurrency limit."""
        semaphore = asyncio.Semaphore(concurrency)

        async def _limited(p: str) -> dict[str, Any]:
            async with semaphore:
                return await self.generate_with_trace(p, **kwargs)

        return list(await asyncio.gather(*[_limited(p) for p in prompts]))

    @abstractmethod
    def metadata(self) -> dict[str, Any]: ...
