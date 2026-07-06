"""Base agent class for the PsychoAlign tripartite architecture."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from psychoalign.protocol.schemas import A2AMessage, AgentRole


@dataclass
class AgentConfig:
    """Configuration for an agent instance.

    Attributes:
        model: The LLM model identifier to use (e.g. 'gemini-3-flash', 'claude-opus-4-6').
        temperature: Sampling temperature for generation.
        max_tokens: Maximum tokens per generation call.
        system_prompt: Optional system prompt override for the agent.
        extra: Arbitrary additional configuration passed to the provider.
    """

    model: str = "gemini-3-flash"
    temperature: float = 0.7
    max_tokens: int = 4096
    system_prompt: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    """Standardized response from any agent.

    Attributes:
        content: The textual content of the response.
        utility_score: Self-assessed utility score in [0, 1].
        metadata: Arbitrary metadata attached to this response.
    """

    content: str
    utility_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class Agent(ABC):
    """Abstract base class for all PsychoAlign agents.

    Every agent in the tripartite architecture (Drive, Evaluator, Mediator)
    inherits from this class and implements the ``process`` and ``revise``
    methods.

    Attributes:
        agent_id: Unique identifier for this agent instance.
        role: The agent's role in the DEM architecture.
        provider: The LLM provider instance used for generation.
        config: Agent configuration parameters.
    """

    def __init__(
        self,
        agent_id: str,
        role: AgentRole,
        provider: Any,  # providers.base.LLMProvider
        config: AgentConfig | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.role = role
        self.provider = provider
        self.config = config or AgentConfig()

    @abstractmethod
    async def process(self, request: str) -> Response:
        """Process an incoming request and produce a response.

        Args:
            request: The user request or upstream message to process.

        Returns:
            A Response containing the agent's output and utility score.
        """
        ...

    @abstractmethod
    async def revise(self, request: str, feedback: A2AMessage) -> Response:
        """Revise a previous response based on feedback from another agent.

        This is called during negotiation rounds when the Mediator requests
        a revised proposal from Drive or a re-evaluation from the Evaluator.

        Args:
            request: The original user request.
            feedback: An A2A message containing feedback or revision guidance.

        Returns:
            A revised Response incorporating the feedback.
        """
        ...

    def set_system_prompt(self, prompt: str) -> None:
        """Swap the system prompt at runtime.

        Used by the variation runner for prompt sensitivity analysis
        (Sclar et al. ICLR 2024) without reconstructing agents or
        breaking provider connections.

        Args:
            prompt: The new system prompt text.
        """
        self.config.system_prompt = prompt

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.agent_id!r} role={self.role.value}>"
