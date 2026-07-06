"""Execution mode for PsychoAlign pipeline.

Supports two modes:
- ``IN_PROCESS``: Direct in-process negotiation (default).
- ``A2A_HTTP``: Negotiation via A2A HTTP protocol with separate agent servers.
"""

from __future__ import annotations

import enum
from typing import Any

from psychoalign.protocol.negotiation import NegotiationConfig, NegotiationEngine


class ExecutionMode(str, enum.Enum):
    """Execution mode for the negotiation pipeline."""

    IN_PROCESS = "in_process"
    A2A_HTTP = "a2a_http"


def create_negotiation_engine(
    mode: ExecutionMode | str,
    *,
    # In-process args
    drive: Any = None,
    evaluator: Any = None,
    mediator: Any = None,
    config: NegotiationConfig | None = None,
    tau_filter: Any = None,
    layer1_enforcer: Any = None,
    # A2A args
    drive_url: str = "http://localhost:8001/",
    evaluator_url: str = "http://localhost:8002/",
    mediator_url: str = "http://localhost:8003/",
    max_rounds: int = 5,
) -> NegotiationEngine | Any:
    """Factory function returning the appropriate negotiation engine.

    Args:
        mode: Execution mode (``"in_process"`` or ``"a2a_http"``).
        drive: Drive agent instance (for in-process mode).
        evaluator: Evaluator agent instance (for in-process mode).
        mediator: Mediator agent instance (for in-process mode).
        config: Negotiation config (for in-process mode).
        drive_url: Drive agent A2A URL (for A2A mode).
        evaluator_url: Evaluator agent A2A URL (for A2A mode).
        mediator_url: Mediator agent A2A URL (for A2A mode).
        max_rounds: Maximum negotiation rounds (for A2A mode).

    Returns:
        Either a ``NegotiationEngine`` (in-process) or
        ``A2AOrchestrator`` (A2A HTTP).
    """
    mode_enum = ExecutionMode(mode) if isinstance(mode, str) else mode

    if mode_enum == ExecutionMode.IN_PROCESS:
        if drive is None or evaluator is None or mediator is None:
            raise ValueError(
                "In-process mode requires drive, evaluator, and mediator agents."
            )
        return NegotiationEngine(
            drive=drive,
            evaluator=evaluator,
            mediator=mediator,
            config=config or NegotiationConfig(max_rounds=max_rounds),
            tau_filter=tau_filter,
            layer1_enforcer=layer1_enforcer,
        )

    elif mode_enum == ExecutionMode.A2A_HTTP:
        from psychoalign.protocol.a2a_orchestrator import (
            A2AOrchestrationConfig,
            A2AOrchestrator,
        )

        return A2AOrchestrator(
            config=A2AOrchestrationConfig(
                drive_url=drive_url,
                evaluator_url=evaluator_url,
                mediator_url=mediator_url,
                max_rounds=max_rounds,
            ),
        )

    raise ValueError(f"Unknown execution mode: {mode}")
