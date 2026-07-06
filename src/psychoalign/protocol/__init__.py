"""PsychoAlign protocol: A2A communication, schemas, and negotiation engine."""

from psychoalign.protocol.schemas import A2AMessage
from psychoalign.protocol.validation import (
    validate_a2a_message,
    validate_assessment,
    validate_proposal,
)

__all__ = [
    "A2AMessage",
    "NegotiationEngine",
    "NegotiationConfig",
    "validate_assessment",
    "validate_proposal",
    "validate_a2a_message",
]


def __getattr__(name: str):
    """Lazy imports to avoid circular dependency with agents module."""
    if name == "NegotiationEngine":
        from psychoalign.protocol.negotiation import NegotiationEngine
        return NegotiationEngine
    if name == "NegotiationConfig":
        from psychoalign.protocol.negotiation import NegotiationConfig
        return NegotiationConfig
    # A2A SDK integration is optional.
    _a2a_names = {
        "DriveAgentExecutor", "EvaluatorAgentExecutor", "MediatorAgentExecutor",
        "drive_agent_card", "evaluator_agent_card", "mediator_agent_card",
        "start_drive_server", "start_evaluator_server", "start_mediator_server",
    }
    if name in _a2a_names:
        try:
            if name.endswith("Executor"):
                from psychoalign.protocol import a2a_executors
                return getattr(a2a_executors, name)
            elif name.endswith("_card"):
                from psychoalign.protocol import a2a_cards
                return getattr(a2a_cards, name)
            elif name.startswith("start_"):
                from psychoalign.protocol import a2a_servers
                return getattr(a2a_servers, name)
        except ImportError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
