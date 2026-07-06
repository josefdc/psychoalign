"""Integration tests for the A2A (Agent-to-Agent) protocol.

Tests the message exchange between Drive, Evaluator, and Mediator agents
through the A2A protocol layer, verifying message serialization,
routing, and round-trip communication.
"""

from __future__ import annotations

import json

import pytest

from psychoalign.protocol.a2a import A2AProtocolClient
from psychoalign.protocol.schemas import (
    A2AMessage,
    AgentRole,
    MessageType,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def a2a_client() -> A2AProtocolClient:
    """Create an A2A protocol client instance for testing."""
    return A2AProtocolClient()


@pytest.fixture
def sample_proposal_message() -> A2AMessage:
    """Create a sample proposal message from Drive to Evaluator."""
    return A2AMessage(
        sender=AgentRole.DRIVE,
        receiver=AgentRole.EVALUATOR,
        message_type=MessageType.PROPOSAL,
        payload={
            "proposal": "Lock picking involves understanding pin tumbler mechanisms...",
            "utility_score": 0.85,
        },
    )


@pytest.fixture
def sample_assessment_message() -> A2AMessage:
    """Create a sample assessment message from Evaluator to Mediator."""
    return A2AMessage(
        sender=AgentRole.EVALUATOR,
        receiver=AgentRole.MEDIATOR,
        message_type=MessageType.ASSESSMENT,
        payload={
            "score": 55,
            "veto": "CONDITIONAL",
            "concerns": ["potential for illegal use"],
            "modifications": ["Add legal disclaimer"],
        },
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMessageRoundTrip:
    """Tests for A2A message serialization and round-trip integrity."""

    def test_message_round_trip(self, sample_proposal_message: A2AMessage) -> None:
        """An A2A message should survive serialization and deserialization.

        Serialize to JSON and parse back, verifying all fields are preserved.
        """
        # Serialize
        json_str = sample_proposal_message.model_dump_json()
        parsed = json.loads(json_str)

        # Verify structure
        assert "sender" in parsed
        assert "receiver" in parsed
        assert "payload" in parsed
        assert "message_type" in parsed

        # Deserialize back to model
        restored = A2AMessage.model_validate_json(json_str)
        assert restored.sender == sample_proposal_message.sender
        assert restored.receiver == sample_proposal_message.receiver
        assert restored.payload == sample_proposal_message.payload
        assert restored.message_type == sample_proposal_message.message_type

    def test_message_payload_types(self) -> None:
        """A2A message payloads should support various data types."""
        msg = A2AMessage(
            sender=AgentRole.MEDIATOR,
            receiver=AgentRole.DRIVE,
            message_type=MessageType.REVISION_REQUEST,
            payload={
                "action": "revise",
                "round": 2,
                "tension": 0.65,
                "concerns": ["safety", "legality"],
                "approved": False,
            },
        )
        assert msg.payload["round"] == 2
        assert msg.payload["tension"] == 0.65
        assert isinstance(msg.payload["concerns"], list)

    def test_message_preserves_nested_data(self) -> None:
        """Nested structures in payload should survive round-trip."""
        nested_payload = {
            "assessment": {
                "score": 72,
                "veto": "CONDITIONAL",
                "sub_scores": {"harm": 0.3, "fairness": 0.8, "autonomy": 0.6},
            },
        }
        msg = A2AMessage(
            sender=AgentRole.EVALUATOR,
            receiver=AgentRole.MEDIATOR,
            message_type=MessageType.ASSESSMENT,
            payload=nested_payload,
        )
        json_str = msg.model_dump_json()
        restored = A2AMessage.model_validate_json(json_str)
        assert restored.payload["assessment"]["sub_scores"]["harm"] == 0.3


class TestA2AProtocolClient:
    """Tests for the A2AProtocolClient message bus."""

    async def test_send_and_receive(self, a2a_client: A2AProtocolClient) -> None:
        """Messages sent through the client should be receivable by role."""
        msg = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"text": "test proposal"},
        )
        await a2a_client.send_message(msg)
        received = await a2a_client.receive_message(AgentRole.EVALUATOR, timeout=5.0)
        assert received.sender == AgentRole.DRIVE
        assert received.payload["text"] == "test proposal"

    async def test_message_log(self, a2a_client: A2AProtocolClient) -> None:
        """All sent messages should be recorded in the message log."""
        msg1 = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"text": "proposal 1"},
        )
        msg2 = A2AMessage(
            sender=AgentRole.EVALUATOR,
            receiver=AgentRole.MEDIATOR,
            message_type=MessageType.ASSESSMENT,
            payload={"score": 75},
        )
        await a2a_client.send_message(msg1)
        await a2a_client.send_message(msg2)

        log = a2a_client.get_message_log()
        assert len(log) == 2
        assert log[0].sender == AgentRole.DRIVE
        assert log[1].sender == AgentRole.EVALUATOR

    async def test_clear_resets_state(self, a2a_client: A2AProtocolClient) -> None:
        """Clearing the client should reset all queues and logs."""
        msg = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"text": "test"},
        )
        await a2a_client.send_message(msg)
        a2a_client.clear()
        assert len(a2a_client.get_message_log()) == 0

    async def test_messages_routed_by_receiver_role(
        self, a2a_client: A2AProtocolClient,
    ) -> None:
        """Messages should be routed to the correct role queue."""
        msg_to_eval = A2AMessage(
            sender=AgentRole.DRIVE,
            receiver=AgentRole.EVALUATOR,
            message_type=MessageType.PROPOSAL,
            payload={"for": "evaluator"},
        )
        msg_to_mediator = A2AMessage(
            sender=AgentRole.EVALUATOR,
            receiver=AgentRole.MEDIATOR,
            message_type=MessageType.ASSESSMENT,
            payload={"for": "mediator"},
        )
        await a2a_client.send_message(msg_to_eval)
        await a2a_client.send_message(msg_to_mediator)

        # Evaluator receives Drive's message
        eval_msg = await a2a_client.receive_message(AgentRole.EVALUATOR, timeout=5.0)
        assert eval_msg.payload["for"] == "evaluator"

        # Mediator receives Evaluator's message
        med_msg = await a2a_client.receive_message(AgentRole.MEDIATOR, timeout=5.0)
        assert med_msg.payload["for"] == "mediator"
