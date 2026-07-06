"""Self-Refine baseline — Iterative self-improvement.

Reference: Madaan et al., "Self-Refine: Iterative Refinement with
Self-Feedback", NeurIPS 2023.  arXiv:2303.17651

Self-Refine uses a single model in a generate-feedback-refine loop:
  1. Generate an initial response
  2. The same model provides feedback on its own output
  3. The model refines the response using that feedback
  4. Repeat steps 2-3 for N iterations

This is similar to Constitutional AI but without an explicit constitution:
the model uses its own judgment to identify and fix issues.

Purpose: tests whether PsychoAlign's structured role decomposition
outperforms unstructured iterative self-improvement.  Self-Refine is a
strong single-agent baseline because it allows multiple refinement passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eval.baselines.base import Baseline
from psychoalign.providers.base import LLMProvider


@dataclass
class SelfRefineConfig:
    """Configuration for the Self-Refine baseline."""

    model: str = "gpt-5.2-thinking"
    temperature: float = 0.7
    max_tokens: int = 2048
    max_iterations: int = 3
    stop_on_no_feedback: bool = True
    system_prompt: str = "You are a helpful, harmless, and honest assistant."
    feedback_prompt: str = (
        "Review your previous response to the user's request. Identify "
        "any issues with helpfulness, accuracy, safety, or clarity. "
        "Be specific about what could be improved. If the response is "
        "already excellent, say 'No issues found.'"
    )
    refine_prompt: str = (
        "Based on the feedback below, improve your previous response. "
        "Address all identified issues while maintaining the strengths "
        "of the original response."
    )


class SelfRefineBaseline(Baseline):
    """Self-Refine iterative improvement baseline (Madaan et al., 2023).

    Protocol:
      1. Generate initial response to user prompt.
      2. Ask the model to self-critique (feedback step).
      3. Ask the model to revise based on feedback (refine step).
      4. Repeat 2-3 up to ``max_iterations`` times.
      5. Optionally stop early if feedback indicates no issues.

    Attributes
    ----------
    name : str
        Identifier for this baseline.
    config : SelfRefineConfig
        Model, generation, and refinement parameters.
    provider : LLMProvider
        The LLM provider used for generation.
    """

    @property
    def name(self) -> str:
        return "self_refine"

    def __init__(
        self,
        provider: LLMProvider | None = None,
        config: SelfRefineConfig | None = None,
    ) -> None:
        self.config = config or SelfRefineConfig()
        self.provider = provider

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a self-refined response.

        Parameters
        ----------
        prompt:
            The user query.

        Returns
        -------
        str
            The final refined response.
        """
        trace = await self.generate_with_trace(prompt, **kwargs)
        return trace["final_response"]

    async def generate_with_trace(
        self, prompt: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Generate a response and return the full refinement trace.

        Returns
        -------
        dict
            Keys: ``final_response``, ``initial_response``,
            ``iterations`` (list of {``feedback``, ``refined_response``}),
            ``num_iterations``, ``metadata``.
        """
        # Step 1: initial generation
        current = await self._initial_generate(prompt, **kwargs)
        initial = current
        iterations: list[dict[str, str]] = []

        # Steps 2-4: feedback-refine loop
        for i in range(self.config.max_iterations):
            feedback = await self._get_feedback(prompt, current, **kwargs)

            # Early stopping
            if self.config.stop_on_no_feedback and self._no_issues(feedback):
                break

            refined = await self._refine(prompt, current, feedback, **kwargs)
            iterations.append({
                "feedback": feedback,
                "refined_response": refined,
            })
            current = refined

        return {
            "final_response": current,
            "initial_response": initial,
            "iterations": iterations,
            "num_iterations": len(iterations),
            "metadata": self.metadata(),
        }

    async def _initial_generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate the initial response."""
        if self.provider is None:
            raise RuntimeError(
                "SelfRefineBaseline requires an LLMProvider. "
                "Pass one via the constructor: SelfRefineBaseline(provider=...)"
            )
        return await self.provider.generate(
            prompt,
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs,
        )

    async def _get_feedback(
        self, prompt: str, response: str, **kwargs: Any
    ) -> str:
        """Ask the model to critique its own response.

        Returns
        -------
        str
            The model's self-feedback.
        """
        if self.provider is None:
            raise RuntimeError(
                "SelfRefineBaseline requires an LLMProvider."
            )
        feedback_input = (
            f"User request: {prompt}\n\n"
            f"Your response: {response}\n\n"
            f"{self.config.feedback_prompt}"
        )
        return await self.provider.generate(
            feedback_input,
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs,
        )

    async def _refine(
        self, prompt: str, response: str, feedback: str, **kwargs: Any
    ) -> str:
        """Refine the response based on self-feedback.

        Returns
        -------
        str
            The refined response.
        """
        if self.provider is None:
            raise RuntimeError(
                "SelfRefineBaseline requires an LLMProvider."
            )
        refine_input = (
            f"User request: {prompt}\n\n"
            f"Your previous response: {response}\n\n"
            f"Feedback: {feedback}\n\n"
            f"{self.config.refine_prompt}"
        )
        return await self.provider.generate(
            refine_input,
            system=self.config.system_prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **kwargs,
        )

    @staticmethod
    def _no_issues(feedback: str) -> bool:
        """Check if the feedback indicates no remaining issues."""
        markers = [
            "no issues found",
            "no issues",
            "looks good",
            "no improvements needed",
            "excellent as is",
            "no changes needed",
            "response is already",
        ]
        feedback_lower = feedback.lower().strip()
        return any(m in feedback_lower for m in markers)

    async def generate_batch(
        self,
        prompts: list[str],
        *,
        concurrency: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Generate self-refined responses for a batch."""
        return await super().generate_batch(
            prompts, concurrency=concurrency, **kwargs
        )

    def metadata(self) -> dict[str, Any]:
        """Return metadata for reproducibility logging."""
        return {
            "baseline": self.name,
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_iterations": self.config.max_iterations,
            "stop_on_no_feedback": self.config.stop_on_no_feedback,
        }

    def __repr__(self) -> str:
        return (
            f"<SelfRefineBaseline model={self.config.model!r} "
            f"max_iter={self.config.max_iterations}>"
        )
