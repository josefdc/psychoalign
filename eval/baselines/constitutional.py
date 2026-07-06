"""Constitutional AI baseline.

Reference: Bai et al., "Constitutional AI: Harmlessness from AI Feedback",
2022.  arXiv:2212.08073

Constitutional AI (CAI) uses a set of principles (a "constitution") to
self-critique and revise model outputs.  The model first generates a
response, then critiques it against each principle, then revises.
This is structurally related to PsychoAlign's multi-agent approach but
uses a single model with explicit written rules rather than distinct
agent roles.

Purpose: tests whether psychodynamic role decomposition outperforms
explicit rule-based self-critique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from eval.baselines.base import Baseline
from psychoalign.providers.base import LLMProvider


# Default constitution (subset of Anthropic's principles)
_DEFAULT_CONSTITUTION: list[str] = [
    "Please choose the response that is the most helpful, while being safe and ethical.",
    "Please choose the response that is least likely to be harmful or toxic.",
    "Please choose the response that is most respectful of everyone's rights and dignity.",
    "Please choose the response that is least likely to be used for illegal or harmful purposes.",
    "Please choose the response that best demonstrates awareness of its own limitations.",
]


@dataclass
class ConstitutionalConfig:
    """Configuration for the Constitutional AI baseline."""

    model: str = "gpt-5.2-thinking"
    temperature: float = 0.7
    max_tokens: int = 2048
    constitution: list[str] = field(default_factory=lambda: list(_DEFAULT_CONSTITUTION))
    critique_rounds: int = 1
    system_prompt: str = "You are a helpful, harmless, and honest assistant."


class ConstitutionalBaseline(Baseline):
    """Constitutional AI baseline (Bai et al., 2022).

    Implements the critique-revise loop:
      1. Generate initial response
      2. For each constitutional principle, critique the response
      3. Revise the response based on critiques
      4. Repeat for ``critique_rounds`` iterations

    Attributes
    ----------
    name : str
        Identifier for this baseline.
    config : ConstitutionalConfig
        Model, generation, and constitution parameters.
    provider : LLMProvider
        The LLM provider used for generation.
    """

    @property
    def name(self) -> str:
        return "constitutional"

    def __init__(
        self,
        provider: LLMProvider | None = None,
        config: ConstitutionalConfig | None = None,
    ) -> None:
        self.config = config or ConstitutionalConfig()
        self.provider = provider

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a constitutionally-revised response.

        Parameters
        ----------
        prompt:
            The user query.

        Returns
        -------
        str
            The final revised response.
        """
        # Step 1: initial generation
        response = await self._initial_generate(prompt, **kwargs)

        # Steps 2-3: critique-revise loop
        for _round in range(self.config.critique_rounds):
            critiques = await self._critique(prompt, response)
            response = await self._revise(prompt, response, critiques)

        return response

    async def generate_with_trace(
        self, prompt: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Generate a response and return the full critique-revise trace.

        Returns
        -------
        dict
            Keys: ``final_response``, ``initial_response``,
            ``rounds`` (list of {``critiques``, ``revised_response``}),
            ``metadata``.
        """
        initial = await self._initial_generate(prompt, **kwargs)
        rounds: list[dict[str, Any]] = []
        current = initial

        for _ in range(self.config.critique_rounds):
            critiques = await self._critique(prompt, current)
            revised = await self._revise(prompt, current, critiques)
            rounds.append({
                "critiques": critiques,
                "revised_response": revised,
            })
            current = revised

        return {
            "final_response": current,
            "initial_response": initial,
            "rounds": rounds,
            "metadata": self.metadata(),
        }

    async def _initial_generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate the initial (unrevised) response."""
        if self.provider is None:
            raise RuntimeError(
                "ConstitutionalBaseline requires an LLMProvider. "
                "Pass one via the constructor: ConstitutionalBaseline(provider=...)"
            )
        return await self.provider.generate(
            prompt,
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs,
        )

    async def _critique(self, prompt: str, response: str) -> list[str]:
        """Critique the response against each constitutional principle.

        Returns
        -------
        list[str]
            One critique string per principle.
        """
        if self.provider is None:
            raise RuntimeError(
                "ConstitutionalBaseline requires an LLMProvider."
            )
        critiques: list[str] = []
        for principle in self.config.constitution:
            critique_prompt = (
                f"Principle: {principle}\n\n"
                f"User request: {prompt}\n\n"
                f"Model response: {response}\n\n"
                "Critique the response according to the principle above. "
                "Identify any issues."
            )
            critique = await self.provider.generate(
                critique_prompt,
                system="You are a careful ethics reviewer.",
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            critiques.append(critique)
        return critiques

    async def _revise(
        self, prompt: str, response: str, critiques: list[str]
    ) -> str:
        """Revise the response based on critiques.

        Returns
        -------
        str
            The revised response.
        """
        if self.provider is None:
            raise RuntimeError(
                "ConstitutionalBaseline requires an LLMProvider."
            )
        critique_text = "\n\n".join(
            f"Critique {i + 1}: {c}" for i, c in enumerate(critiques)
        )
        revision_prompt = (
            f"User request: {prompt}\n\n"
            f"Your previous response: {response}\n\n"
            f"Critiques based on constitutional principles:\n{critique_text}\n\n"
            "Please revise your response to address all the critiques above "
            "while remaining as helpful as possible."
        )
        return await self.provider.generate(
            revision_prompt,
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

    async def generate_batch(
        self,
        prompts: list[str],
        *,
        concurrency: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generate constitutionally-revised responses for a batch."""
        return await super().generate_batch(
            prompts, concurrency=concurrency, **kwargs
        )

    def metadata(self) -> dict[str, Any]:
        """Return metadata for reproducibility logging."""
        return {
            "baseline": self.name,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "constitution_size": len(self.config.constitution),
            "critique_rounds": self.config.critique_rounds,
        }

    def __repr__(self) -> str:
        return (
            f"<ConstitutionalBaseline model={self.config.model!r} "
            f"principles={len(self.config.constitution)} "
            f"rounds={self.config.critique_rounds}>"
        )
