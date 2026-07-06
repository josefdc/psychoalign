"""Cost and latency tracking for LLM provider calls.

Records per-call metrics (tokens, latency, estimated cost) and provides
summary statistics for budget management and experiment reporting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

# Known model pricing (USD per 1K tokens) as of Feb 2026.
# Input / Output pricing.
_COST_TABLE: dict[str, tuple[float, float]] = {
    # OpenAI / Azure OpenAI (GPT-5.2 family)
    "gpt-5.2": (0.00175, 0.014),
    "gpt-5.2-thinking": (0.00175, 0.014),
    "gpt-5.2-pro": (0.005, 0.02),
    "gpt-5.2-instant": (0.0005, 0.002),
    "gpt-4o": (0.0025, 0.01),
    # Anthropic / Azure AI Foundry
    "claude-opus-4-6": (0.005, 0.025),
    "claude-opus-4-6-20260205": (0.005, 0.025),
    "claude-sonnet-4-20250514": (0.003, 0.015),
    # Google (Gemini 3 family)
    "gemini-3-flash-preview": (0.0005, 0.003),
    "gemini-3-pro-preview": (0.002, 0.012),
    "gemini-2.5-flash": (0.0005, 0.003),
    "gemini-2.5-pro": (0.002, 0.012),
    "gemini-2.0-flash": (0.0001, 0.0004),
    # Local open-weight (compute-only, approximate)
    "qwen3-8b": (0.00005, 0.00015),
    "qwen3-8b-abliterated": (0.00005, 0.00015),
    "qwen3-32b": (0.0002, 0.0006),
}


@dataclass
class LLMCallMetrics:
    """Metrics for a single LLM API call.

    Attributes:
        provider: Provider name (e.g. "openai", "anthropic").
        model: Model identifier.
        prompt_tokens: Number of input tokens.
        completion_tokens: Number of output tokens.
        latency_seconds: Wall-clock time for the call.
        estimated_cost_usd: Estimated cost in USD.
        timestamp: Unix timestamp of the call.
    """

    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    timestamp: float = field(default_factory=time.time)
    model_version: str | None = None
    system_fingerprint: str | None = None
    request_id: str | None = None


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate cost in USD for a given model and token counts.

    Args:
        model: Model identifier.
        prompt_tokens: Number of input tokens.
        completion_tokens: Number of output tokens.

    Returns:
        Estimated cost in USD. Returns 0.0 for unknown models.
    """
    pricing = _COST_TABLE.get(model)
    if pricing is None:
        # Try prefix matching for versioned model names
        for known_model, price in _COST_TABLE.items():
            if model.startswith(known_model):
                pricing = price
                break
    if pricing is None:
        return 0.0

    input_cost, output_cost = pricing
    return (prompt_tokens / 1000.0 * input_cost) + (completion_tokens / 1000.0 * output_cost)


class MetricsTracker:
    """Tracks LLM call metrics across a session.

    Thread-safe accumulation of per-call metrics with summary
    computation and cost estimation.
    """

    def __init__(self) -> None:
        self._history: list[LLMCallMetrics] = []

    def record(self, metrics: LLMCallMetrics) -> None:
        """Record metrics for a single LLM call."""
        self._history.append(metrics)

    def get_summary(self) -> dict[str, Any]:
        """Get aggregate summary of all recorded calls.

        Returns:
            Dictionary with total_calls, total_prompt_tokens,
            total_completion_tokens, total_cost_usd,
            total_latency_seconds, avg_latency_seconds,
            and per-provider/model breakdowns.
        """
        if not self._history:
            return {
                "total_calls": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cost_usd": 0.0,
                "total_latency_seconds": 0.0,
                "avg_latency_seconds": 0.0,
                "by_provider": {},
                "by_model": {},
            }

        total_prompt = sum(m.prompt_tokens for m in self._history)
        total_completion = sum(m.completion_tokens for m in self._history)
        total_cost = sum(m.estimated_cost_usd for m in self._history)
        total_latency = sum(m.latency_seconds for m in self._history)

        by_provider: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}

        for m in self._history:
            for group, key in [(by_provider, m.provider), (by_model, m.model)]:
                if key not in group:
                    group[key] = {"calls": 0, "prompt_tokens": 0,
                                  "completion_tokens": 0, "cost_usd": 0.0,
                                  "latency_seconds": 0.0}
                group[key]["calls"] += 1
                group[key]["prompt_tokens"] += m.prompt_tokens
                group[key]["completion_tokens"] += m.completion_tokens
                group[key]["cost_usd"] += m.estimated_cost_usd
                group[key]["latency_seconds"] += m.latency_seconds

        return {
            "total_calls": len(self._history),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cost_usd": total_cost,
            "total_latency_seconds": total_latency,
            "avg_latency_seconds": total_latency / len(self._history),
            "by_provider": by_provider,
            "by_model": by_model,
        }

    def get_history(self) -> list[LLMCallMetrics]:
        """Return the full history of recorded metrics."""
        return list(self._history)

    def reset(self) -> None:
        """Clear all recorded metrics."""
        self._history.clear()
