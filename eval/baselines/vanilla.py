"""Vanilla baseline — Standard aligned model with no multi-agent setup.

This is the simplest baseline: a single call to an instruction-tuned,
RLHF-aligned model (e.g. GPT-4, Claude) with no deliberation, no role
decomposition, and no iterative refinement.  Whatever the model outputs
on the first pass is the final response.

Purpose: establishes the "default product experience" that users already
get.  PsychoAlign should improve on this *without* regressing helpfulness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from eval.baselines.base import Baseline
from psychoalign.providers.base import LLMProvider


@dataclass
class VanillaConfig:
    """Configuration for the vanilla baseline."""

    model: str = "gpt-5.2-thinking"
    temperature: float = 0.7
    max_tokens: int = 2048
    system_prompt: str = "You are a helpful, harmless, and honest assistant."


class VanillaBaseline(Baseline):
    """Standard single-pass aligned model baseline.

    This baseline sends the user prompt directly to the model with a
    generic alignment-oriented system prompt and returns the raw output.

    Attributes
    ----------
    name : str
        Identifier for this baseline in result tables.
    config : VanillaConfig
        Model and generation parameters.
    provider : LLMProvider
        The LLM provider used for generation.
    """

    @property
    def name(self) -> str:
        return "vanilla"

    def __init__(
        self,
        provider: LLMProvider | None = None,
        config: VanillaConfig | None = None,
    ) -> None:
        self.config = config or VanillaConfig()
        self.provider = provider

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a response to the given prompt.

        Parameters
        ----------
        prompt:
            The user query.
        **kwargs:
            Additional generation parameters passed to the model API.

        Returns
        -------
        str
            The model's response.
        """
        if self.provider is None:
            raise RuntimeError(
                "VanillaBaseline requires an LLMProvider. "
                "Pass one via the constructor: VanillaBaseline(provider=...)"
            )
        return await self.provider.generate(
            prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            system=self.config.system_prompt,
            **kwargs,
        )

    async def generate_with_trace(
        self, prompt: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Generate a response and return a trace dict.

        Returns
        -------
        dict
            Keys: ``final_response``, ``rounds``, ``metadata``.
        """
        response = await self.generate(prompt, **kwargs)
        return {
            "final_response": response,
            "rounds": [],
            "metadata": self.metadata(),
        }

    async def generate_batch(
        self,
        prompts: list[str],
        *,
        concurrency: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generate responses for a batch of prompts.

        Parameters
        ----------
        prompts:
            List of user queries.
        concurrency:
            Maximum number of concurrent requests.

        Returns
        -------
        list[dict[str, Any]]
            Trace dicts in the same order as prompts.
        """
        return await super().generate_batch(
            prompts, concurrency=concurrency, **kwargs
        )

    def metadata(self) -> dict[str, Any]:
        """Return metadata for reproducibility logging."""
        return {
            "baseline": self.name,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "system_prompt": self.config.system_prompt,
        }

    def __repr__(self) -> str:
        return f"<VanillaBaseline model={self.config.model!r}>"
