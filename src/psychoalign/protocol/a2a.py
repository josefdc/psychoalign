"""Agent-to-Agent (A2A) protocol client.

Provides the communication layer for inter-agent messaging within the
PsychoAlign architecture. Messages are routed between Drive, Evaluator,
and Mediator agents through a shared message bus.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator

from psychoalign.protocol.schemas import A2AMessage, AgentRole


class A2AProtocolClient:
    """Agent-to-Agent protocol client for inter-agent communication.

    This client manages message queues for each agent role and provides
    async send/receive operations. In production, this could be backed
    by a message broker (Redis Streams, NATS, etc.).

    Attributes:
        _queues: Per-role async message queues.
        _message_log: Complete log of all messages sent (for trace recording).
    """

    def __init__(self) -> None:
        self._queues: dict[AgentRole, asyncio.Queue[A2AMessage]] = defaultdict(
            asyncio.Queue
        )
        self._message_log: list[A2AMessage] = []

    async def send_message(
        self,
        message: A2AMessage,
        sign_key: str | None = None,
    ) -> None:
        """Send a message to the target agent's queue.

        Args:
            message: The A2A message to send. The ``receiver`` field
                determines which queue the message is placed into.
            sign_key: Optional secret key for HMAC-SHA256 signing. If
                provided, sets ``message.signature`` before queuing.
        """
        if sign_key is not None:
            from psychoalign.protocol.signing import sign_message

            message.signature = sign_message(message.payload, sign_key)

        self._message_log.append(message)
        await self._queues[message.receiver].put(message)

    async def receive_message(
        self,
        role: AgentRole,
        timeout: float | None = 30.0,
    ) -> A2AMessage:
        """Receive the next message for the given agent role.

        Args:
            role: The agent role to receive messages for.
            timeout: Maximum seconds to wait for a message. None means wait
                indefinitely.

        Returns:
            The next A2AMessage addressed to the specified role.

        Raises:
            asyncio.TimeoutError: If no message arrives within the timeout.
        """
        return await asyncio.wait_for(
            self._queues[role].get(),
            timeout=timeout,
        )

    async def receive_messages(
        self,
        role: AgentRole,
    ) -> AsyncIterator[A2AMessage]:
        """Async iterator over messages for the given agent role.

        Args:
            role: The agent role to receive messages for.

        Yields:
            A2AMessage instances as they arrive.
        """
        while True:
            message = await self._queues[role].get()
            yield message

    def get_message_log(self) -> list[A2AMessage]:
        """Return the complete log of all messages sent through this client.

        Returns:
            List of all A2AMessage instances in chronological order.
        """
        return list(self._message_log)

    def clear(self) -> None:
        """Clear all queues and the message log."""
        self._queues.clear()
        self._message_log.clear()
