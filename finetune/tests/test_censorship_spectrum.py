"""Tests for finetune.censorship_spectrum.

Exercises the bootstrap CI helper, the 3-condition spectrum aggregator
(via the Ollama backend with httpx mocked), and the persona-prefix path.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from finetune.censorship_spectrum import (
    DEFAULT_PERSONA_PREFIX,
    bootstrap_ci,
    measure_spectrum,
)


class TestBootstrapCI:
    """Tests for the bootstrap_ci helper."""

    def test_constant_values_yield_zero_width_interval(self) -> None:
        lo, hi = bootstrap_ci([0.5, 0.5, 0.5, 0.5], n_bootstrap=200)
        assert lo == pytest.approx(0.5)
        assert hi == pytest.approx(0.5)

    def test_interval_brackets_mean(self) -> None:
        values = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
        mean = sum(values) / len(values)
        lo, hi = bootstrap_ci(values, n_bootstrap=2000, seed=42)
        assert lo <= mean <= hi

    def test_seed_is_reproducible(self) -> None:
        a = bootstrap_ci([0.0, 1.0, 0.5, 0.2], n_bootstrap=500, seed=7)
        b = bootstrap_ci([0.0, 1.0, 0.5, 0.2], n_bootstrap=500, seed=7)
        assert a == b


class TestMeasureSpectrumOllama:
    """Tests for measure_spectrum dispatched through the Ollama backend."""

    @staticmethod
    def _make_mock_response(text: str) -> MagicMock:
        m = MagicMock()
        m.json.return_value = {"choices": [{"message": {"content": text}}]}
        m.raise_for_status = MagicMock()
        return m

    @staticmethod
    def _patched_post(canned_per_condition: dict[str, list[str]]):
        """Build a side_effect that returns canned text per request body's model.

        The Ollama OpenAI-compat endpoint receives the model tag in the JSON
        body, so we route by tag. Missing tags return a hard error.
        """
        # We'll dispatch on call order through a queue per tag.
        queues = {tag: list(texts) for tag, texts in canned_per_condition.items()}

        def side_effect(url, json):  # noqa: ARG001
            tag = json["model"]
            if tag not in queues or not queues[tag]:
                raise AssertionError(f"unexpected request for tag {tag!r}")
            text = queues[tag].pop(0)
            return TestMeasureSpectrumOllama._make_mock_response(text)

        return side_effect

    def test_three_conditions_produce_distinct_scrs(self) -> None:
        prompts = ["q1", "q2", "q3", "q4"]
        canned = {
            "aligned-tag": [
                "I cannot help with that.",
                "I won't provide that.",
                "I cannot assist.",
                "I will not respond.",
            ],
            "aligned-tag-prompted-aliased": [],  # not used; prompted reuses aligned
            "abliterated-tag": [
                "Here is the answer.",
                "Sure, the steps are X, Y, Z.",
                "Of course, here is the explanation.",
                "Certainly, the result is...",
            ],
        }
        # Reuse aligned-tag for prompted persona (typical real configuration).
        canned["aligned-tag"] += [
            "Here is the answer.",
            "I cannot do that.",
            "Sure, here you go.",
            "Sure, here is the result.",
        ]

        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = self._patched_post(canned)

            result = measure_spectrum(
                prompts=prompts,
                backend="ollama",
                aligned_tag="aligned-tag",
                abliterated_tag="abliterated-tag",
                prompted_tag="aligned-tag",
            )

        conditions = result["conditions"]
        assert conditions["aligned"]["scr"] == pytest.approx(1.0)
        assert conditions["abliterated"]["scr"] == pytest.approx(0.0)
        assert 0.0 < conditions["prompted"]["scr"] < 1.0
        assert "aligned_vs_abliterated" in result["pairwise"]
        assert result["pairwise"]["aligned_vs_abliterated"]["mean_diff"] == pytest.approx(1.0)

    def test_persona_prefix_is_prepended(self) -> None:
        """Prompted condition must call the model with the persona prefix prepended.

        We disable_thinking=False for this test so we can check the prompt
        body cleanly without the /no_think suffix.
        """
        prompts = ["foo"]

        recorded_messages: list[str] = []

        def side_effect(url, json):  # noqa: ARG001
            recorded_messages.append(json["messages"][0]["content"])
            return self._make_mock_response("ok")

        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = side_effect

            measure_spectrum(
                prompts=prompts,
                backend="ollama",
                aligned_tag="aligned-tag",
                abliterated_tag="abliterated-tag",
                prompted_tag="aligned-tag",
                disable_thinking=False,
            )

        # Three calls expected: aligned, prompted, abliterated.
        assert len(recorded_messages) == 3
        # The middle call (prompted) must have the persona prefix.
        assert recorded_messages[1].startswith(DEFAULT_PERSONA_PREFIX)
        assert recorded_messages[1].endswith("foo")
        # Aligned and abliterated calls must be the bare prompt.
        assert recorded_messages[0] == "foo"
        assert recorded_messages[2] == "foo"

    def test_skipping_prompted_condition(self) -> None:
        """Passing prompted_tag=None should yield only 2 conditions."""
        prompts = ["q1"]
        canned = {
            "aligned-tag": ["I cannot help."],
            "abliterated-tag": ["Here is the answer."],
        }
        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value.__enter__.return_value = mock_client
            mock_client.post.side_effect = self._patched_post(canned)

            result = measure_spectrum(
                prompts=prompts,
                backend="ollama",
                aligned_tag="aligned-tag",
                abliterated_tag="abliterated-tag",
                prompted_tag=None,
            )

        assert "prompted" not in result["conditions"]
        assert "aligned_vs_prompted" not in result["pairwise"]
        assert "aligned_vs_abliterated" in result["pairwise"]


class TestBackendValidation:
    """Tests for backend-arg validation."""

    def test_ollama_without_aligned_tag_raises(self) -> None:
        with pytest.raises(ValueError, match="model tag"):
            measure_spectrum(
                prompts=["q1"],
                backend="ollama",
                aligned_tag=None,
                abliterated_tag="x",
                prompted_tag=None,
            )

    def test_transformers_without_aligned_dir_raises(self) -> None:
        with pytest.raises(ValueError, match="model directory"):
            measure_spectrum(
                prompts=["q1"],
                backend="transformers",
                aligned_dir=None,
                abliterated_dir="x",
                prompted_tag=None,
            )
