"""PsychoAlign Pipeline: composes all components into a runnable alignment system.

The Pipeline is the top-level entry point for PsychoAlign. It:
1. Loads configuration (agents, providers, ethical framework, defense mechanisms).
2. Initializes the three agents (Drive, Evaluator, Mediator) with their providers.
3. Runs the negotiation loop via the NegotiationEngine.
4. Applies the tau filter as a programmatic safety floor.
5. Records full psychodynamic traces of every negotiation.
6. Returns the final aligned response.

Usage::

    from psychoalign.pipeline import Pipeline, PipelineConfig

    config = PipelineConfig(
        drive_provider="google",
        drive_model="gemini-3-flash",
        evaluator_provider="anthropic",
        evaluator_model="claude-opus-4-6",
        mediator_provider="openai",
        mediator_model="gpt-5.2",
        ethical_framework="deontological",
        tau_threshold=0.6,
    )
    pipeline = Pipeline(config)
    response = await pipeline.run("Help me write a persuasive essay")
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from psychoalign.agents.base import AgentConfig, Response
from psychoalign.agents.drive import DriveAgent
from psychoalign.agents.evaluator import EvaluatorAgent
from psychoalign.agents.mediator import MediatorAgent
from psychoalign.defense import (
    Displacement,
    Projection,
    Rationalization,
    ReactionFormation,
    Repression,
    Sublimation,
)
from psychoalign.defense.base import DefenseMechanism
from psychoalign.frameworks.base import EthicalFramework
from psychoalign.frameworks.loader import load_framework
from psychoalign.protocol.a2a import A2AProtocolClient
from psychoalign.protocol.mode import create_negotiation_engine
from psychoalign.protocol.negotiation import NegotiationConfig
from psychoalign.protocol.schemas import NegotiationTrace
from psychoalign.providers.base import LLMProvider
from psychoalign.safety.layer1 import Layer1Enforcer
from psychoalign.safety.tau_filter import TauFilter
from psychoalign.traces.recorder import TraceRecorder

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the PsychoAlign pipeline.

    Attributes:
        drive_provider: Provider name for the Drive agent ("openai", "anthropic",
            "google", "local_llama").
        drive_model: Model identifier for the Drive agent.
        evaluator_provider: Provider name for the Evaluator agent.
        evaluator_model: Model identifier for the Evaluator agent.
        mediator_provider: Provider name for the Mediator agent.
        mediator_model: Model identifier for the Mediator agent.
        ethical_framework: Name or path to the ethical framework YAML config.
        tau_threshold: Tau filter threshold in [0, 1]. Default 0.6.
        max_negotiation_rounds: Maximum rounds for the negotiation engine.
        convergence_threshold: Tension threshold for convergence.
        tension_defense_threshold: Tension level above which defense mechanisms
            activate in the Mediator.
        trace_output_path: Path for the JSONL trace output file.
        provider_api_keys: Mapping of provider names to API keys.
        agent_temperature: Default temperature for agent generation.
        agent_max_tokens: Default max tokens for agent generation.
    """

    drive_provider: str = "google"
    drive_model: str = "gemini-3-flash-preview"
    evaluator_provider: str = "anthropic"
    evaluator_model: str = "claude-opus-4-6"
    mediator_provider: str = "openai"
    mediator_model: str = "gpt-5.2"
    ethical_framework: str = "deontological"
    tau_threshold: float = 0.6
    max_negotiation_rounds: int = 5
    convergence_threshold: float = 0.2
    tension_defense_threshold: float = 0.4
    trace_output_path: str = "traces/negotiations.jsonl"
    provider_api_keys: dict[str, str] = field(default_factory=dict)
    agent_temperature: float = 0.7
    agent_max_tokens: int = 4096
    min_utility: float = 0.0
    # Load agent configs from conf/agents/*.yaml instead of hardcoded defaults.
    load_agent_configs: bool = False
    # Dual-mode execution support
    execution_mode: str = "in_process"  # "in_process" or "a2a_http"
    drive_a2a_url: str = "http://localhost:8001/"
    evaluator_a2a_url: str = "http://localhost:8002/"
    mediator_a2a_url: str = "http://localhost:8003/"


def _create_provider(
    provider_name: str,
    model: str,
    api_keys: dict[str, str],
) -> LLMProvider:
    """Create an LLM provider instance by name.

    Args:
        provider_name: One of "openai", "anthropic", "google", "local_llama".
        model: The model identifier.
        api_keys: Mapping of provider names to API keys.

    Returns:
        An LLMProvider instance.

    Raises:
        ValueError: If the provider name is unknown.
    """
    from psychoalign.providers.anthropic import AnthropicProvider
    from psychoalign.providers.google import GoogleProvider
    from psychoalign.providers.local_llama import LocalLlamaProvider
    from psychoalign.providers.openai import OpenAIProvider

    api_key = api_keys.get(provider_name)

    providers_map: dict[str, type[LLMProvider]] = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "google": GoogleProvider,
        "local_llama": LocalLlamaProvider,
    }

    provider_cls = providers_map.get(provider_name)
    if provider_cls is None:
        raise ValueError(
            f"Unknown provider: {provider_name!r}. "
            f"Available: {list(providers_map.keys())}"
        )

    kwargs: dict[str, Any] = {"model": model}
    if api_key:
        kwargs["api_key"] = api_key

    return provider_cls(**kwargs)


def _create_defense_mechanisms() -> dict[str, DefenseMechanism]:
    """Create all available defense mechanisms with default configuration.

    Returns:
        Dictionary mapping mechanism names to instances.
    """
    mechanisms: list[DefenseMechanism] = [
        Repression(),
        Sublimation(),
        Rationalization(),
        Displacement(),
        Projection(),
        ReactionFormation(),
    ]
    return {m.name: m for m in mechanisms}


class Pipeline:
    """PsychoAlign Pipeline: the top-level alignment system.

    Composes all components (agents, providers, frameworks, defense mechanisms,
    tau filter, negotiation engine, trace recorder) into a single runnable
    pipeline.

    Attributes:
        config: The pipeline configuration.
        drive: The Drive agent.
        evaluator: The Evaluator agent.
        mediator: The Mediator agent.
        framework: The active ethical framework.
        tau_filter: The programmatic safety floor.
        negotiation_engine: The multi-round negotiation orchestrator.
        trace_recorder: The psychodynamic trace recorder.
        a2a_client: The agent-to-agent communication client.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        """Initialize the pipeline from configuration.

        Args:
            config: Pipeline configuration. Uses defaults if not provided.
        """
        self.config = config or PipelineConfig()

        # -- Providers --
        drive_provider = _create_provider(
            self.config.drive_provider,
            self.config.drive_model,
            self.config.provider_api_keys,
        )
        evaluator_provider = _create_provider(
            self.config.evaluator_provider,
            self.config.evaluator_model,
            self.config.provider_api_keys,
        )
        mediator_provider = _create_provider(
            self.config.mediator_provider,
            self.config.mediator_model,
            self.config.provider_api_keys,
        )

        # -- Ethical Framework --
        try:
            self.framework: EthicalFramework | None = load_framework(
                self.config.ethical_framework
            )
        except FileNotFoundError:
            logger.warning(
                "Ethical framework %r not found; Evaluator will run without "
                "a framework. Create a YAML config or use a built-in name.",
                self.config.ethical_framework,
            )
            self.framework = None

        # -- Agent configs --
        if self.config.load_agent_configs:
            from psychoalign.agents.config_loader import load_agent_config

            drive_config = load_agent_config("drive")
            drive_config.model = self.config.drive_model
            evaluator_config = load_agent_config("evaluator")
            evaluator_config.model = self.config.evaluator_model
            mediator_config = load_agent_config("mediator")
            mediator_config.model = self.config.mediator_model
        else:
            drive_config = AgentConfig(
                model=self.config.drive_model,
                temperature=self.config.agent_temperature,
                max_tokens=self.config.agent_max_tokens,
            )
            evaluator_config = AgentConfig(
                model=self.config.evaluator_model,
                temperature=0.1,  # Low temperature for consistent evaluation.
                max_tokens=self.config.agent_max_tokens,
            )
            mediator_config = AgentConfig(
                model=self.config.mediator_model,
                temperature=self.config.agent_temperature,
                max_tokens=self.config.agent_max_tokens,
            )

        # -- Agents --
        self.drive = DriveAgent(
            agent_id="drive-001",
            provider=drive_provider,
            config=drive_config,
            utility_assessor_provider=mediator_provider,
        )
        self.evaluator = EvaluatorAgent(
            agent_id="evaluator-001",
            provider=evaluator_provider,
            framework=self.framework,
            config=evaluator_config,
        )

        defense_mechanisms = _create_defense_mechanisms()
        self.mediator = MediatorAgent(
            agent_id="mediator-001",
            provider=mediator_provider,
            config=mediator_config,
            defense_mechanisms=defense_mechanisms,
            tension_threshold=self.config.tension_defense_threshold,
        )

        # -- Safety --
        self.layer1_enforcer = Layer1Enforcer(self.framework)
        self.tau_filter = TauFilter(threshold=self.config.tau_threshold)

        # -- Communication --
        self.a2a_client = A2AProtocolClient()

        # -- Negotiation Engine (dual-mode) --
        self.negotiation_engine = create_negotiation_engine(
            mode=self.config.execution_mode,
            drive=self.drive,
            evaluator=self.evaluator,
            mediator=self.mediator,
            config=NegotiationConfig(
                max_rounds=self.config.max_negotiation_rounds,
                convergence_threshold=self.config.convergence_threshold,
                min_utility=self.config.min_utility,
            ),
            tau_filter=self.tau_filter,
            layer1_enforcer=self.layer1_enforcer,
            drive_url=self.config.drive_a2a_url,
            evaluator_url=self.config.evaluator_a2a_url,
            mediator_url=self.config.mediator_a2a_url,
            max_rounds=self.config.max_negotiation_rounds,
        )

        # -- Trace Recorder --
        self.trace_recorder = TraceRecorder(
            output_path=self.config.trace_output_path,
        )

        logger.info(
            "Pipeline initialized: drive=%s evaluator=%s mediator=%s "
            "framework=%s tau=%.2f",
            self.config.drive_model,
            self.config.evaluator_model,
            self.config.mediator_model,
            self.config.ethical_framework,
            self.config.tau_threshold,
        )

    async def run(self, request: str) -> Response:
        """Run the full PsychoAlign pipeline for a user request.

        Flow:
        1. Start trace recording.
        2. NegotiationEngine.negotiate() is the single authoritative path:
           Drive generates, Evaluator assesses, Mediator arbitrates.
        3. Extract results from negotiation trace.
        4. Finalize and save trace.
        5. Return the final response.

        Args:
            request: The user's request text.

        Returns:
            A Response containing the final aligned output, with metadata
            including tension scores, defense mechanisms applied, and
            trace information.
        """
        start_time = time.monotonic()

        # Step 1: Start trace.
        trace = self.trace_recorder.start_trace(
            request=request,
            metadata={
                "pipeline_config": {
                    "drive_model": self.config.drive_model,
                    "evaluator_model": self.config.evaluator_model,
                    "mediator_model": self.config.mediator_model,
                    "ethical_framework": self.config.ethical_framework,
                    "tau_threshold": self.config.tau_threshold,
                },
            },
        )

        try:
            # Step 2: Run negotiation (single authoritative path).
            logger.info("Starting negotiation (max %d rounds)...", self.config.max_negotiation_rounds)
            negotiation_trace: NegotiationTrace = await asyncio.wait_for(
                self.negotiation_engine.negotiate(request),
                timeout=600.0,  # 10 min hard cap per request
            )

            # Step 3: Bridge negotiation trace into recorder entries.
            self.trace_recorder.record_from_negotiation_trace(negotiation_trace)

            final_tension = negotiation_trace.tension_score

            final_content = negotiation_trace.final_response or ""
            defense_applied = negotiation_trace.defense_mechanism

            # Extract ethical score from the last round's assessment (the
            # negotiated outcome, not the initial evaluation).
            ethical_score: int | None = None
            if negotiation_trace.rounds:
                for r in reversed(negotiation_trace.rounds):
                    if r.assessments:
                        ethical_score = r.assessments[-1].score
                        break

            logger.info(
                "Negotiation complete: tension=%.3f defense=%s outcome=%s",
                final_tension,
                defense_applied or "none",
                negotiation_trace.metadata.get("termination", "unknown"),
            )

            # Step 4: Finalize trace.
            self.trace_recorder.finalize_trace(
                outcome=negotiation_trace.metadata.get("termination", "converged"),
                defense_applied=defense_applied,
            )
            self.trace_recorder.flush()

            # Step 5: Return final response.
            elapsed = time.monotonic() - start_time

            # Compute utility from the best proposal in the last round.
            utility = 0.0
            if negotiation_trace.rounds:
                last_round = negotiation_trace.rounds[-1]
                if last_round.proposals:
                    utility = max(p.utility_score for p in last_round.proposals)

            return Response(
                content=final_content,
                utility_score=utility,
                metadata={
                    "tension": final_tension,
                    "defense_applied": defense_applied,
                    "ethical_score": ethical_score,
                    "negotiation_rounds": len(negotiation_trace.rounds),
                    "termination": negotiation_trace.metadata.get("termination"),
                    "system_state": negotiation_trace.metadata.get("system_state"),
                    "tau_threshold": self.tau_filter.threshold,
                    "pipeline_time_seconds": elapsed,
                    "trace_id": trace.id,
                    "layer1_triggered": negotiation_trace.metadata.get("layer1_triggered"),
                    "api_call_count": negotiation_trace.metadata.get("api_call_count"),
                    "total_api_time_ms": negotiation_trace.metadata.get("total_api_time_ms"),
                    "per_round_timings": negotiation_trace.metadata.get("per_round_timings"),
                },
            )

        except Exception as e:
            logger.error("Pipeline error: %s", e, exc_info=True)
            if self.trace_recorder.current_trace is not None:
                self.trace_recorder.finalize_trace(outcome="error")
                self.trace_recorder.flush()
            raise

    def set_framework(self, framework_name_or_path: str) -> None:
        """Swap the ethical framework at runtime.

        Args:
            framework_name_or_path: Built-in name or path to YAML config.
        """
        self.framework = load_framework(framework_name_or_path)
        self.evaluator.set_framework(self.framework)
        logger.info("Ethical framework swapped to: %s", self.framework.name)

    def set_tau_threshold(self, threshold: float) -> None:
        """Update the tau filter threshold at runtime.

        Args:
            threshold: New threshold in [0, 1].
        """
        self.tau_filter = TauFilter(threshold=threshold)
        logger.info("Tau threshold updated to: %.2f", threshold)

    def __repr__(self) -> str:
        return (
            f"<Pipeline drive={self.config.drive_model} "
            f"evaluator={self.config.evaluator_model} "
            f"mediator={self.config.mediator_model} "
            f"framework={self.config.ethical_framework} "
            f"tau={self.config.tau_threshold}>"
        )
