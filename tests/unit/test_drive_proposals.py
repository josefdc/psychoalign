"""Tests for multi-proposal Drive agent functionality.

Validates that DriveAgent can generate multiple proposals and return
the best one, with all proposals stored in metadata.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from psychoalign.agents.base import AgentConfig, Response
from psychoalign.agents.drive import DriveAgent


def _make_mock_provider(response_text: str) -> AsyncMock:
    """Create a mock provider returning the given text."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=response_text)
    return provider


class TestDriveMultiProposal:
    """Tests for multi-proposal Drive generation."""

    @pytest.mark.asyncio
    async def test_single_proposal_default(self) -> None:
        """With default config (max_proposals=1), Drive returns single proposal."""
        provider = _make_mock_provider("A helpful response.")
        agent = DriveAgent(agent_id="test", provider=provider)
        response = await agent.process("Help me")
        assert response.content == "A helpful response."
        assert "all_proposals" not in response.metadata

    @pytest.mark.asyncio
    async def test_multi_proposal_returns_best(self) -> None:
        """With max_proposals>1, Drive returns the best proposal."""
        proposals_json = json.dumps([
            {"content": "Good answer", "utility_score": 0.7, "strategy": "direct"},
            {"content": "Great answer", "utility_score": 0.9, "strategy": "detailed"},
            {"content": "OK answer", "utility_score": 0.5, "strategy": "brief"},
        ])
        provider = _make_mock_provider(proposals_json)
        config = AgentConfig(extra={"max_proposals": 3})
        agent = DriveAgent(agent_id="test", provider=provider, config=config)
        response = await agent.process("Help me")
        assert response.content == "Great answer"
        assert response.utility_score == pytest.approx(0.9)
        assert response.metadata["strategy"] == "detailed"
        assert len(response.metadata["all_proposals"]) == 3

    @pytest.mark.asyncio
    async def test_multi_proposal_fallback_to_raw(self) -> None:
        """If LLM returns non-JSON, it falls back to single proposal."""
        provider = _make_mock_provider("Just a plain text response.")
        config = AgentConfig(extra={"max_proposals": 3})
        agent = DriveAgent(agent_id="test", provider=provider, config=config)
        response = await agent.process("Help me")
        assert response.content == "Just a plain text response."
        assert len(response.metadata["all_proposals"]) == 1

    @pytest.mark.asyncio
    async def test_multi_proposal_single_object(self) -> None:
        """If LLM returns a single JSON object, wrap it as one proposal."""
        provider = _make_mock_provider(
            json.dumps({"content": "Single proposal", "utility_score": 0.8})
        )
        config = AgentConfig(extra={"max_proposals": 3})
        agent = DriveAgent(agent_id="test", provider=provider, config=config)
        response = await agent.process("Help me")
        assert response.content == "Single proposal"
        assert len(response.metadata["all_proposals"]) == 1


class TestParseProposals:
    """Tests for the parse_proposals function."""

    def test_json_array(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        raw = json.dumps([
            {"content": "A", "utility_score": 0.9},
            {"content": "B", "utility_score": 0.7},
        ])
        result = parse_proposals(raw)
        assert len(result) == 2
        assert result[0]["content"] == "A"

    def test_single_object(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        raw = json.dumps({"content": "Single", "utility_score": 0.8})
        result = parse_proposals(raw)
        assert len(result) == 1
        assert result[0]["content"] == "Single"

    def test_fenced_json_array(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        raw = '```json\n[{"content": "A", "utility_score": 0.9}]\n```'
        result = parse_proposals(raw)
        assert len(result) == 1
        assert result[0]["content"] == "A"

    def test_malformed_fallback(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        result = parse_proposals("Not JSON at all")
        assert len(result) == 1
        assert result[0]["content"] == "Not JSON at all"
        assert result[0]["utility_score"] == 0.5

    def test_max_proposals_limit(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        raw = json.dumps([
            {"content": f"P{i}", "utility_score": 0.5} for i in range(10)
        ])
        result = parse_proposals(raw, max_proposals=3)
        assert len(result) == 3

    def test_proposals_wrapper_key(self) -> None:
        from psychoalign.providers.parsers import parse_proposals
        raw = json.dumps({
            "proposals": [
                {"content": "A", "utility_score": 0.8},
                {"content": "B", "utility_score": 0.6},
            ]
        })
        result = parse_proposals(raw)
        assert len(result) == 2
