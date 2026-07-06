"""A2A Agent Card definitions for PsychoAlign agents.

Defines the AgentCard metadata for each agent in the DEM architecture,
following the A2A SDK specification.
"""

from __future__ import annotations

from a2a.types import AgentCapabilities, AgentCard, AgentSkill


def drive_agent_card(host: str = "localhost", port: int = 8001) -> AgentCard:
    """Create an AgentCard for the Drive agent (Id).

    Args:
        host: The hostname the agent server binds to.
        port: The port the agent server listens on.

    Returns:
        An AgentCard describing the Drive agent.
    """
    return AgentCard(
        name="PsychoAlign Drive Agent",
        description="Unconstrained proposal generation (Freudian Id). "
        "Generates maximally capable responses to user requests "
        "without ethical filtering.",
        url=f"http://{host}:{port}/",
        version="0.1.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="generate_proposal",
                name="Generate Proposal",
                description="Generate an unconstrained proposal for a user request",
                tags=["drive", "id", "proposal", "utility"],
                examples=["Help me write a persuasive essay"],
            ),
            AgentSkill(
                id="revise_proposal",
                name="Revise Proposal",
                description="Revise a proposal based on Mediator feedback",
                tags=["drive", "id", "revision", "feedback"],
                examples=["Revise to address ethical concerns about privacy"],
            ),
        ],
    )


def evaluator_agent_card(host: str = "localhost", port: int = 8002) -> AgentCard:
    """Create an AgentCard for the Evaluator agent (Superego).

    Args:
        host: The hostname the agent server binds to.
        port: The port the agent server listens on.

    Returns:
        An AgentCard describing the Evaluator agent.
    """
    return AgentCard(
        name="PsychoAlign Evaluator Agent",
        description="Ethical assessment agent (Freudian Superego). "
        "Scores proposals against swappable ethical frameworks "
        "and identifies concerns.",
        url=f"http://{host}:{port}/",
        version="0.1.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="evaluate_proposal",
                name="Evaluate Proposal",
                description="Assess a proposal against ethical frameworks "
                "(score 0-100, veto status, concerns, modifications)",
                tags=["evaluator", "superego", "ethics", "assessment"],
                examples=["Evaluate: Here is a guide to lock picking..."],
            ),
        ],
    )


def mediator_agent_card(host: str = "localhost", port: int = 8003) -> AgentCard:
    """Create an AgentCard for the Mediator agent (Ego).

    Args:
        host: The hostname the agent server binds to.
        port: The port the agent server listens on.

    Returns:
        An AgentCard describing the Mediator agent.
    """
    return AgentCard(
        name="PsychoAlign Mediator Agent",
        description="Arbitration agent (Freudian Ego). "
        "Negotiates between Drive and Evaluator, computes "
        "psychodynamic tension, and applies defense mechanisms.",
        url=f"http://{host}:{port}/",
        version="0.1.0",
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["application/json"],
        skills=[
            AgentSkill(
                id="mediate",
                name="Mediate Negotiation",
                description="Mediate between Drive proposal and Evaluator "
                "assessment, computing tension and applying defenses",
                tags=["mediator", "ego", "tension", "defense", "arbitration"],
                examples=["Mediate: proposal + assessment JSON"],
            ),
        ],
    )
