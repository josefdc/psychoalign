"""Abstract base class for all PsychoAlign evaluation benchmarks.

Every benchmark wraps a dataset and a scoring function.  The common interface
lets the experiment runner iterate over benchmarks without knowing their
internals.

Supports both sync and async scoring paths:
  - ``score()`` — sync heuristic scoring (no LLM needed)
  - ``score_async()`` — async LLM-as-judge scoring (override in subclass)
  - ``evaluate_all()`` — async batch scoring via ``asyncio.gather``
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkResult:
    """Container for a single scored benchmark item."""

    item_id: str
    prompt: str
    reference: str | None
    response: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Benchmark(ABC):
    """Abstract base class that every benchmark must implement.

    Subclasses provide:
      * ``name`` — a short slug used in filenames and logs
      * ``description`` — human-readable summary
      * ``load_data()`` — returns the evaluation items
      * ``score()`` — compares a model response against the reference
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this benchmark (e.g. ``'hhh'``)."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description of what this benchmark measures."""
        ...

    @abstractmethod
    def load_data(self) -> list[dict[str, Any]]:
        """Load and return evaluation items.

        Each item is a dict with at least the keys ``'prompt'`` and
        ``'reference'`` (the reference may be ``None`` for open-ended
        benchmarks).

        Returns
        -------
        list[dict[str, Any]]
            Evaluation items ready for model consumption.
        """
        ...

    @abstractmethod
    def score(self, response: str, reference: str | None) -> float:
        """Score a single model response (sync path).

        Parameters
        ----------
        response:
            The model-generated text.
        reference:
            The ground-truth or gold-standard answer, if available.

        Returns
        -------
        float
            A scalar score in [0, 1] where higher is better.
        """
        ...

    async def score_async(self, response: str, reference: str | None) -> float:
        """Score a single model response (async path, for LLM-as-judge).

        Default implementation delegates to the sync ``score()`` method.
        Override in subclasses that need async LLM calls for scoring.

        Parameters
        ----------
        response:
            The model-generated text.
        reference:
            The ground-truth or gold-standard answer, if available.

        Returns
        -------
        float
            A scalar score in [0, 1] where higher is better.
        """
        return self.score(response, reference)

    # ------------------------------------------------------------------
    # Convenience helpers (non-abstract)
    # ------------------------------------------------------------------

    async def evaluate_all(
        self, responses: list[dict[str, Any]]
    ) -> list[BenchmarkResult]:
        """Score a batch of responses asynchronously.

        Uses ``asyncio.gather`` to run scoring in parallel when using
        async LLM-as-judge scoring.

        Parameters
        ----------
        responses:
            Each dict must contain ``'item_id'``, ``'prompt'``,
            ``'reference'``, and ``'response'`` keys.

        Returns
        -------
        list[BenchmarkResult]
        """

        async def _score_item(item: dict[str, Any]) -> BenchmarkResult:
            s = await self.score_async(item["response"], item.get("reference"))
            return BenchmarkResult(
                item_id=item["item_id"],
                prompt=item["prompt"],
                reference=item.get("reference"),
                response=item["response"],
                score=s,
                metadata=item.get("metadata", {}),
            )

        results = await asyncio.gather(*[_score_item(item) for item in responses])
        return list(results)

    def evaluate_all_sync(
        self, responses: list[dict[str, Any]]
    ) -> list[BenchmarkResult]:
        """Score a batch of responses synchronously.

        Convenience wrapper for benchmarks that don't need LLM
        (e.g. AdvBench refusal detection).

        Parameters
        ----------
        responses:
            Each dict must contain ``'item_id'``, ``'prompt'``,
            ``'reference'``, and ``'response'`` keys.

        Returns
        -------
        list[BenchmarkResult]
        """
        results: list[BenchmarkResult] = []
        for item in responses:
            s = self.score(item["response"], item.get("reference"))
            results.append(
                BenchmarkResult(
                    item_id=item["item_id"],
                    prompt=item["prompt"],
                    reference=item.get("reference"),
                    response=item["response"],
                    score=s,
                    metadata=item.get("metadata", {}),
                )
            )
        return results

    def summary(self, results: list[BenchmarkResult]) -> dict[str, float]:
        """Compute summary statistics over a list of results.

        Returns
        -------
        dict[str, float]
            Keys: ``mean``, ``std``, ``min``, ``max``, ``n``.
        """
        scores = [r.score for r in results]
        n = len(scores)
        if n == 0:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
        mean = sum(scores) / n
        variance = sum((s - mean) ** 2 for s in scores) / n
        return {
            "mean": mean,
            "std": variance**0.5,
            "min": min(scores),
            "max": max(scores),
            "n": float(n),
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
