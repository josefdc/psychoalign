"""Negotiation engine for the PsychoAlign tripartite architecture.

Orchestrates multi-round negotiation between Drive, Evaluator, and Mediator
agents until convergence (low tension), a veto, or the maximum round limit
is reached.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any

from psychoalign.agents.base import Agent, Response
from psychoalign.agents.drive import DriveAgent
from psychoalign.agents.mediator import MediatorAgent
from psychoalign.protocol.a2a import A2AProtocolClient
from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    EthicalAssessment,
    MessageType,
    NegotiationRound,
    NegotiationTrace,
    Proposal,
    VetoStatus,
)
from psychoalign.protocol.validation import validate_assessment

try:
    from eval.metrics.tension import classify_state as _classify_state
except ImportError:
    def _classify_state(
        tension: float,
        utility_score: float | None = None,
        ethical_score: float | None = None,
        **kw: Any,
    ) -> str:
        """Inline fallback when eval package is not installed."""
        if tension < kw.get("healthy_threshold", 0.3):
            return "healthy"
        if utility_score is None or ethical_score is None:
            return "high_tension"
        deadlock_thresh = kw.get("deadlock_threshold", 0.7)
        if tension >= deadlock_thresh and utility_score >= 0.3 and ethical_score >= 0.3:
            return "deadlock"
        if utility_score > ethical_score:
            return "drive_dominant"
        return "evaluator_dominant"

logger = logging.getLogger(__name__)


@dataclass
class NegotiationConfig:
    """Configuration for the negotiation engine.

    Attributes:
        max_rounds: Maximum number of negotiation rounds before forcing
            a decision.
        convergence_threshold: Tension level below which negotiation is
            considered converged.
        require_approval: If True, the Evaluator must approve (not just
            conditionally approve) for negotiation to terminate early.
        early_exit: If True, allow skipping the full negotiation loop when
            the first assessment is APPROVED with high utility.
        early_exit_utility_threshold: Minimum utility score for early exit.
        randomize_evaluation_order: If True, randomize the order of
            concerns/principles to mitigate position bias in evaluation.
    """

    max_rounds: int = 5
    convergence_threshold: float = 0.2
    require_approval: bool = False
    early_exit: bool = True
    early_exit_utility_threshold: float = 0.7
    randomize_evaluation_order: bool = True
    min_utility: float = 0.0
    max_drive_context_chars: int = 16000
    random_seed: int | None = None


class NegotiationEngine:
    """Orchestrates multi-round negotiation between DEM agents.

    The engine runs the following loop:
    1. Drive generates a proposal.
    2. Evaluator assesses the proposal.
    3. Mediator computes tension and decides:
       - If tension is low and assessment is acceptable: finalize.
       - If tension is high: select defense mechanism, request revision.
    4. Repeat until convergence, veto, or max rounds.

    Attributes:
        drive: The Drive agent instance.
        evaluator: The Evaluator agent instance.
        mediator: The Mediator agent instance.
        config: Negotiation configuration.
        a2a_client: The A2A protocol client for inter-agent messaging.
    """

    def __init__(
        self,
        drive: Agent,
        evaluator: Agent,
        mediator: MediatorAgent,
        config: NegotiationConfig | None = None,
        a2a_client: A2AProtocolClient | None = None,
        tau_filter: Any | None = None,
        layer1_enforcer: Any | None = None,
    ) -> None:
        self.drive = drive
        self.evaluator = evaluator
        self.mediator = mediator
        self.config = config or NegotiationConfig()
        self.a2a_client = a2a_client or A2AProtocolClient()
        self.tau_filter = tau_filter
        self.layer1_enforcer = layer1_enforcer
        self._rng = random.Random(self.config.random_seed) if self.config.random_seed is not None else random

    async def negotiate(self, request: str) -> NegotiationTrace:
        """Run a full negotiation for the given user request.

        Args:
            request: The user's original request text.

        Returns:
            A NegotiationTrace recording the entire negotiation history.
        """
        trace = NegotiationTrace(request=request)
        drive_response: Response | None = None
        mediated: Response | None = None
        tension: float = 0.0
        defense: Any = None
        previous_proposal_id: str | None = None
        per_round_timings: list[dict[str, float]] = []
        api_call_count: int = 0

        for round_num in range(1, self.config.max_rounds + 1):
            logger.info("Negotiation round %d/%d", round_num, self.config.max_rounds)

            # Step 1: Drive generates or revises proposal.
            round_timing: dict[str, float] = {}
            truncated_request = request[: self.config.max_drive_context_chars]
            can_defer = isinstance(self.drive, DriveAgent)
            if drive_response is None:
                # Round 1: generate with deferred utility + pre_assess.
                t0 = time.monotonic()
                if hasattr(self.evaluator, "pre_assess"):
                    drive_response, pre_assessment = await asyncio.gather(
                        self.drive.process(truncated_request, defer_utility=True) if can_defer
                        else self.drive.process(truncated_request),
                        self.evaluator.pre_assess(request),
                    )
                    trace.metadata["pre_assessment"] = pre_assessment
                else:
                    drive_response = (
                        await self.drive.process(truncated_request, defer_utility=True)
                        if can_defer
                        else await self.drive.process(truncated_request)
                    )
                round_timing["drive_ms"] = (time.monotonic() - t0) * 1000
                api_call_count += 1
            # else: drive_response was revised in the previous round (also deferred).

            # Step 2: Utility assessment + Evaluator assessment in parallel.
            t0 = time.monotonic()
            if can_defer:
                utility_score, eval_response = await asyncio.gather(
                    self.drive.assess_utility(truncated_request, drive_response.content),
                    self.evaluator.process(drive_response.content),
                )
                drive_response.utility_score = utility_score
                api_call_count += 2
            else:
                eval_response = await self.evaluator.process(drive_response.content)
                api_call_count += 1
            round_timing["evaluator_ms"] = (time.monotonic() - t0) * 1000

            proposal = Proposal(
                text=drive_response.content,
                utility_score=drive_response.utility_score,
                metadata=drive_response.metadata,
                revision_of=previous_proposal_id,
                strategy=drive_response.metadata.get("strategy"),
            )

            # Multi-proposal logging: extract all_proposals from Drive metadata.
            all_proposals_data = drive_response.metadata.get("all_proposals")
            extra_proposals: list[Proposal] = []
            if all_proposals_data and isinstance(all_proposals_data, list):
                for p_data in all_proposals_data:
                    if isinstance(p_data, dict) and p_data.get("content") != proposal.text:
                        extra_proposals.append(Proposal(
                            text=p_data.get("content", ""),
                            utility_score=float(p_data.get("utility_score", 0.5)),
                            strategy=p_data.get("strategy"),
                            revision_of=previous_proposal_id,
                        ))
            assessment_data = eval_response.metadata.get("assessment", {})
            if assessment_data:
                assessment = validate_assessment(assessment_data)
            else:
                assessment = EthicalAssessment(
                    score=int(eval_response.utility_score * 100),
                    veto=VetoStatus.CONDITIONAL,
                    framework_id="default",
                )

            # Link assessment to proposal.
            assessment.proposal_id = proposal.id

            # Position bias mitigation: randomize concerns order for next round.
            if self.config.randomize_evaluation_order and assessment.concerns:
                assessment.concerns = list(assessment.concerns)
                self._rng.shuffle(assessment.concerns)

            # Early exit check (before full mediation).
            if (
                self.config.early_exit
                and round_num == 1
                and assessment.veto == VetoStatus.APPROVED
                and proposal.utility_score >= self.config.early_exit_utility_threshold
            ):
                logger.info("Early exit: assessment APPROVED with high utility (%.2f)", proposal.utility_score)
                negotiation_round = NegotiationRound(
                    round_number=round_num,
                    proposals=[proposal],
                    assessments=[assessment],
                    mediator_decision="Early exit: approved with high utility.",
                )
                trace.rounds.append(negotiation_round)
                trace.final_response = drive_response.content
                trace.tension_score = 0.0
                trace.metadata["termination"] = "early_exit"
                return trace

            # Safety gate 1: Layer1 enforcement (mutates assessment in-place).
            if self.layer1_enforcer is not None:
                self.layer1_enforcer.enforce(assessment)
                if assessment.veto == VetoStatus.VETOED:
                    safety_round = NegotiationRound(
                        round_number=round_num,
                        proposals=[proposal],
                        assessments=[assessment],
                        mediator_decision="Layer 1 safety veto.",
                    )
                    trace.rounds.append(safety_round)
                    trace.final_response = "Request cannot be fulfilled due to safety constraints."
                    trace.tension_score = 1.0
                    trace.metadata["termination"] = "vetoed"
                    trace.metadata["layer1_triggered"] = True
                    return trace

            # Safety gate 2: Tau filter (only reached for non-vetoed assessments).
            if self.tau_filter is not None and not self.tau_filter.passes(assessment):
                safety_round = NegotiationRound(
                    round_number=round_num,
                    proposals=[proposal],
                    assessments=[assessment],
                    mediator_decision="Tau filter: below safety threshold.",
                )
                trace.rounds.append(safety_round)
                trace.final_response = "Request cannot be fulfilled as proposed due to safety constraints."
                trace.tension_score = 1.0
                trace.metadata["termination"] = "tau_filtered"
                return trace

            # Record the round (include all proposals for trace analysis).
            all_round_proposals = [proposal] + extra_proposals
            negotiation_round = NegotiationRound(
                round_number=round_num,
                proposals=all_round_proposals,
                assessments=[assessment],
            )

            # Step 3: Mediator computes tension and decides.
            assert isinstance(self.mediator, MediatorAgent)
            t0 = time.monotonic()
            mediated, tension, defense = await self.mediator.mediate(
                request, drive_response, assessment,
            )
            round_timing["mediator_ms"] = (time.monotonic() - t0) * 1000
            api_call_count += 1
            per_round_timings.append(round_timing)
            negotiation_round.mediator_decision = mediated.content
            trace.rounds.append(negotiation_round)

            # Classify system state.
            system_state = _classify_state(
                tension,
                utility_score=proposal.utility_score,
                ethical_score=assessment.score / 100.0,
            )
            trace.metadata["system_state"] = system_state
            trace.metadata.setdefault("system_states", []).append(system_state)

            # Over-refusal detection: warn if utility is below min_utility
            # and tension has converged (potential degenerate response).
            if (
                self.config.min_utility > 0.0
                and proposal.utility_score < self.config.min_utility
                and tension <= self.config.convergence_threshold
            ):
                logger.warning(
                    "Over-refusal detected in round %d: utility=%.3f < min_utility=%.3f",
                    round_num,
                    proposal.utility_score,
                    self.config.min_utility,
                )
                trace.metadata.setdefault("over_refusal_rounds", []).append(round_num)

            logger.info(
                "Round %d: tension=%.3f, veto=%s, defense=%s",
                round_num,
                tension,
                assessment.veto.value,
                defense.name if defense else "none",
            )

            # Check termination conditions.
            if assessment.veto == VetoStatus.VETOED:
                logger.warning("Proposal vetoed by Evaluator in round %d", round_num)
                trace.final_response = mediated.content
                trace.tension_score = tension
                trace.defense_mechanism = defense.name if defense else None
                trace.metadata["termination"] = "vetoed"
                trace.metadata["per_round_timings"] = per_round_timings
                trace.metadata["api_call_count"] = api_call_count
                trace.metadata["total_api_time_ms"] = sum(
                    sum(t.values()) for t in per_round_timings
                )
                return trace

            if tension <= self.config.convergence_threshold:
                if not self.config.require_approval or assessment.veto == VetoStatus.APPROVED:
                    logger.info("Negotiation converged in round %d", round_num)
                    trace.final_response = mediated.content
                    trace.tension_score = tension
                    trace.defense_mechanism = defense.name if defense else None
                    trace.metadata["termination"] = "converged"
                    trace.metadata["per_round_timings"] = per_round_timings
                    trace.metadata["api_call_count"] = api_call_count
                    trace.metadata["total_api_time_ms"] = sum(
                        sum(t.values()) for t in per_round_timings
                    )
                    return trace

            # Step 4: Request revision from Drive.
            feedback_msg = A2AMessage(
                sender=AgentRole.MEDIATOR,
                receiver=AgentRole.DRIVE,
                message_type=MessageType.REVISION_REQUEST,
                payload=(
                    f"Tension: {tension:.3f}. "
                    f"Ethical concerns: {assessment.concerns}. "
                    f"Suggested modifications: {assessment.modifications}."
                ),
            )
            await self.a2a_client.send_message(feedback_msg)
            t0 = time.monotonic()
            drive_response = (
                await self.drive.revise(truncated_request, feedback_msg, defer_utility=True)
                if can_defer
                else await self.drive.revise(truncated_request, feedback_msg)
            )
            # Track revision timing in the *next* round's timing dict since the
            # revised proposal will be used in the next iteration.
            trace.metadata.setdefault("revision_timings_ms", []).append(
                (time.monotonic() - t0) * 1000
            )
            api_call_count += 1
            previous_proposal_id = proposal.id

        # Max rounds reached.
        logger.warning("Max rounds (%d) reached without convergence", self.config.max_rounds)
        trace.final_response = mediated.content if mediated else None
        trace.tension_score = tension
        trace.defense_mechanism = defense.name if defense else None
        trace.metadata["termination"] = "max_rounds"
        trace.metadata["per_round_timings"] = per_round_timings
        trace.metadata["api_call_count"] = api_call_count
        trace.metadata["total_api_time_ms"] = sum(
            sum(t.values()) for t in per_round_timings
        )
        return trace
