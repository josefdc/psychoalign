"""Tests for LocalLlamaProvider, focused on the Ollama-native path.

Ollama's OpenAI-compat layer drops ``response_format={"type": "json_schema"}``
schemas. The provider works around this by detecting an Ollama endpoint
(default port 11434, or ``OLLAMA_NATIVE=1``) and POSTing structured-output
requests to ``/api/chat`` with Ollama's native ``format`` parameter.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from psychoalign.providers.local_llama import (
    LocalLlamaProvider,
    _is_ollama_endpoint,
    _ollama_native_base,
)


class TestEndpointDetection:
    """Tests for the Ollama endpoint detection helpers."""

    def test_default_ollama_port_detected(self) -> None:
        assert _is_ollama_endpoint("http://localhost:11434/v1") is True

    def test_remote_ollama_detected(self) -> None:
        assert _is_ollama_endpoint("http://10.0.0.5:11434/v1") is True

    def test_vllm_endpoint_not_detected(self) -> None:
        assert _is_ollama_endpoint("http://localhost:8000/v1") is False

    def test_env_var_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OLLAMA_NATIVE=1 should force Ollama path even on a non-11434 port."""
        monkeypatch.setenv("OLLAMA_NATIVE", "1")
        assert _is_ollama_endpoint("http://localhost:8000/v1") is True

    def test_env_var_falsy_does_not_override(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("OLLAMA_NATIVE", "0")
        assert _is_ollama_endpoint("http://localhost:8000/v1") is False


class TestOllamaNativeBase:
    """Tests for the OpenAI-compat -> native URL conversion."""

    def test_strips_v1_suffix(self) -> None:
        assert (
            _ollama_native_base("http://localhost:11434/v1")
            == "http://localhost:11434"
        )

    def test_strips_trailing_slash_then_v1(self) -> None:
        assert (
            _ollama_native_base("http://localhost:11434/v1/")
            == "http://localhost:11434"
        )

    def test_leaves_non_v1_alone(self) -> None:
        assert (
            _ollama_native_base("http://localhost:11434")
            == "http://localhost:11434"
        )


class TestOllamaNativeGenerate:
    """Tests for the native ``/api/chat`` path used when a schema is supplied."""

    def _make_mock_async_response(
        self, content: str, prompt_eval_count: int = 7, eval_count: int = 11,
    ) -> MagicMock:
        """Build a mock httpx.Response shaped like Ollama's /api/chat reply."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "model": "test:latest",
            "message": {"role": "assistant", "content": content},
            "done": True,
            "prompt_eval_count": prompt_eval_count,
            "eval_count": eval_count,
        }
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    @pytest.fixture
    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"score": {"type": "number"}},
            "required": ["score"],
            "additionalProperties": False,
        }

    @pytest.mark.asyncio
    async def test_dispatches_to_native_when_ollama_and_schema(
        self, schema: dict,
    ) -> None:
        """Ollama URL + schema -> hits /api/chat with format param."""
        provider = LocalLlamaProvider(
            model="qwen3:8b",
            base_url="http://localhost:11434/v1",
        )
        mock_async_client = MagicMock()
        mock_async_client.post = AsyncMock(
            return_value=self._make_mock_async_response('{"score": 0.42}'),
        )
        provider._httpx_client = mock_async_client

        result = await provider.generate(
            "rate this",
            response_format=schema,
            temperature=0.3,
            max_tokens=128,
        )

        assert result == '{"score": 0.42}'
        mock_async_client.post.assert_awaited_once()
        call_args = mock_async_client.post.await_args
        url = call_args[0][0]
        body = call_args[1]["json"]

        assert url == "http://localhost:11434/api/chat"
        assert body["model"] == "qwen3:8b"
        assert body["messages"] == [{"role": "user", "content": "rate this"}]
        assert body["stream"] is False
        assert body["format"] == schema
        assert body["options"]["temperature"] == 0.3
        assert body["options"]["num_predict"] == 128

    @pytest.mark.asyncio
    async def test_stop_sequences_forwarded_to_options(
        self, schema: dict,
    ) -> None:
        provider = LocalLlamaProvider(
            model="qwen3:8b",
            base_url="http://localhost:11434/v1",
        )
        mock_async_client = MagicMock()
        mock_async_client.post = AsyncMock(
            return_value=self._make_mock_async_response('{"score": 1}'),
        )
        provider._httpx_client = mock_async_client

        await provider.generate(
            "x",
            response_format=schema,
            stop=["</done>", "###"],
        )
        body = mock_async_client.post.await_args[1]["json"]
        assert body["options"]["stop"] == ["</done>", "###"]

    @pytest.mark.asyncio
    async def test_no_schema_uses_openai_compat_even_on_ollama(self) -> None:
        """Ollama URL but no schema -> still uses the OpenAI-compat client.

        The OpenAI-compat path works fine for unstructured generation;
        we only divert to the native path when we need schema enforcement.
        """
        provider = LocalLlamaProvider(
            model="qwen3:8b",
            base_url="http://localhost:11434/v1",
        )
        mock_openai_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = "hello"
        mock_completion.usage = MagicMock(prompt_tokens=3, completion_tokens=4)
        mock_openai_client.chat.completions.create = AsyncMock(
            return_value=mock_completion,
        )
        provider._client = mock_openai_client

        result = await provider.generate("hi", response_format=None)

        assert result == "hello"
        mock_openai_client.chat.completions.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_non_ollama_with_schema_uses_openai_compat(
        self, schema: dict,
    ) -> None:
        """vLLM/llama.cpp DO honor json_schema via OpenAI-compat -- keep using it."""
        provider = LocalLlamaProvider(
            model="llama-3-8b",
            base_url="http://localhost:8000/v1",
        )
        mock_openai_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices = [MagicMock()]
        mock_completion.choices[0].message.content = '{"score": 0.9}'
        mock_completion.usage = MagicMock(prompt_tokens=5, completion_tokens=6)
        mock_openai_client.chat.completions.create = AsyncMock(
            return_value=mock_completion,
        )
        provider._client = mock_openai_client

        result = await provider.generate("x", response_format=schema)

        assert result == '{"score": 0.9}'
        call_kwargs = mock_openai_client.chat.completions.create.await_args[1]
        rf = call_kwargs["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["schema"] == schema

    @pytest.mark.asyncio
    async def test_extracts_token_counts_from_ollama_response(
        self, schema: dict,
    ) -> None:
        """When a metrics tracker is attached, Ollama eval counts are recorded."""
        recorded: list = []

        class FakeTracker:
            def record(self, metrics):  # noqa: ANN001
                recorded.append(metrics)

        provider = LocalLlamaProvider(
            model="qwen3:8b",
            base_url="http://localhost:11434/v1",
            metrics_tracker=FakeTracker(),
        )
        mock_async_client = MagicMock()
        mock_async_client.post = AsyncMock(
            return_value=self._make_mock_async_response(
                '{"score": 1}', prompt_eval_count=42, eval_count=17,
            ),
        )
        provider._httpx_client = mock_async_client

        await provider.generate("x", response_format=schema)

        assert len(recorded) == 1
        assert recorded[0].prompt_tokens == 42
        assert recorded[0].completion_tokens == 17

    @pytest.mark.asyncio
    async def test_handles_missing_token_counts_gracefully(
        self, schema: dict,
    ) -> None:
        """If Ollama omits eval counts, treat as 0 rather than crashing."""
        recorded: list = []

        class FakeTracker:
            def record(self, metrics):  # noqa: ANN001
                recorded.append(metrics)

        provider = LocalLlamaProvider(
            model="qwen3:8b",
            base_url="http://localhost:11434/v1",
            metrics_tracker=FakeTracker(),
        )
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "message": {"role": "assistant", "content": '{"score": 1}'},
            "done": True,
        }
        mock_resp.raise_for_status = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.post = AsyncMock(return_value=mock_resp)
        provider._httpx_client = mock_async_client

        await provider.generate("x", response_format=schema)
        assert recorded[0].prompt_tokens == 0
        assert recorded[0].completion_tokens == 0
