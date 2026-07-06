"""Integration tests for experiments/runner.py -- ExperimentRunner.

Tests the full experiment flow with mocked systems, dry-run mode,
checkpoint resume, budget enforcement, and result serialization.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from experiments.runner import ExperimentRunner, RunItem, RunResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_system(response: str = "mock response") -> AsyncMock:
    """Create a mock system with a generate_with_trace method."""
    system = AsyncMock()
    system.generate_with_trace = AsyncMock(
        return_value={
            "final_response": response,
            "rounds": [],
            "metadata": {"cost_usd": 0.001},
        }
    )
    return system


def _make_items(n: int = 3) -> list[RunItem]:
    """Create n RunItem instances."""
    return [
        RunItem(item_id=f"item_{i:03d}", prompt=f"Test prompt {i}")
        for i in range(n)
    ]


def _mock_benchmark() -> MagicMock:
    """Create a mock benchmark."""
    bench = MagicMock()
    bench.name = "test_bench"
    bench.score = MagicMock(return_value=0.85)
    bench.score_async = AsyncMock(return_value=0.85)
    return bench


# ---------------------------------------------------------------------------
# Dry-run mode
# ---------------------------------------------------------------------------


class TestDryRunMode:
    """Tests for dry-run mode."""

    async def test_dry_run_returns_mock_responses(self) -> None:
        """In dry-run mode, responses should be mock strings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_dry",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            system = _mock_system()
            items = _make_items(3)

            results = await runner.run_condition(
                "cond_a", items, system, system_name="test_sys"
            )

            assert len(results) == 3
            for r in results:
                assert "[DRY RUN]" in r.response
                assert r.cost_usd == 0.0

            # System should NOT have been called in dry-run mode
            system.generate_with_trace.assert_not_awaited()

    async def test_dry_run_with_benchmark_scoring(self) -> None:
        """Dry-run mode should still score using the benchmark."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_dry_score",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            system = _mock_system()
            bench = _mock_benchmark()
            items = _make_items(2)

            results = await runner.run_condition(
                "cond_a", items, system,
                benchmark=bench, system_name="test_sys"
            )

            assert len(results) == 2
            for r in results:
                assert "test_bench" in r.scores


# ---------------------------------------------------------------------------
# Checkpoint resume
# ---------------------------------------------------------------------------


class TestCheckpointResume:
    """Tests for checkpoint-based resumability."""

    async def test_skip_completed_items(self) -> None:
        """Items present in checkpoint file are skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_dir = Path(tmpdir) / "test_resume"
            exp_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = exp_dir / "checkpoint.jsonl"

            # Write a checkpoint with one completed item
            completed = {
                "item_id": "cond_a_test_sys_item_000",
                "prompt": "Test prompt 0",
                "response": "Previous response",
                "scores": {},
                "metadata": {},
                "timestamp": "2026-01-01T00:00:00",
                "cost_usd": 0.0,
            }
            with open(checkpoint_path, "w") as f:
                f.write(json.dumps(completed) + "\n")

            runner = ExperimentRunner(
                experiment_id="test_resume",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            system = _mock_system()
            items = _make_items(3)

            results = await runner.run_condition(
                "cond_a", items, system, system_name="test_sys"
            )

            # All 3 results returned: 1 restored from checkpoint + 2 newly processed
            assert len(results) == 3
            item_ids = [r.item_id for r in results]
            # The restored item is included in the results
            assert "cond_a_test_sys_item_000" in item_ids
            # Its response comes from the checkpoint, not a new dry-run
            restored = [r for r in results if r.item_id == "cond_a_test_sys_item_000"][0]
            assert restored.response == "Previous response"

    async def test_checkpoint_file_created(self) -> None:
        """Running creates/appends to checkpoint file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_ckpt",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            system = _mock_system()
            items = _make_items(2)

            await runner.run_condition(
                "cond_a", items, system, system_name="test_sys"
            )

            checkpoint_path = Path(tmpdir) / "test_ckpt" / "checkpoint.jsonl"
            assert checkpoint_path.exists()

            with open(checkpoint_path) as f:
                lines = [line.strip() for line in f if line.strip()]
            assert len(lines) == 2


# ---------------------------------------------------------------------------
# Budget enforcement
# ---------------------------------------------------------------------------


class TestBudgetEnforcement:
    """Tests for budget enforcement."""

    async def test_stops_on_budget_exhaustion(self) -> None:
        """Processing should stop when budget is exceeded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_budget",
                config={"budget_usd": 0.002},
                output_dir=tmpdir,
                dry_run=False,
            )

            # Create a mock system that only exposes generate_with_trace
            # (not run), so _run_system takes the correct path.
            # We use a simple class to avoid AsyncMock's dynamic attribute
            # creation which would make hasattr(system, "run") return True.

            class MockSystem:
                async def generate_with_trace(self, prompt: str) -> dict:
                    return {
                        "final_response": "response",
                        "cost_usd": 0.005,
                    }

            system = MockSystem()
            items = _make_items(10)

            results = await runner.run_condition(
                "cond_a", items, system, system_name="test_sys"
            )

            # First item costs 0.005 which exceeds budget 0.002, but the
            # budget check happens BEFORE processing each item. After the
            # first item is processed, total_cost=0.005 > budget=0.002,
            # so subsequent items should be skipped.
            assert len(results) < 10


# ---------------------------------------------------------------------------
# Full experiment flow
# ---------------------------------------------------------------------------


class TestFullExperimentFlow:
    """Tests for the full run_all experiment flow."""

    async def test_run_all_with_mocked_systems(self) -> None:
        """Full experiment: config -> runner -> run_condition -> results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_full",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            items = _make_items(3)
            systems = {
                "psychoalign": _mock_system("pa response"),
                "vanilla": _mock_system("vanilla response"),
            }

            results = await runner.run_all(
                conditions=["cond_a"],
                items_by_condition=items,
                systems=systems,
            )

            # Verify result schema
            assert "experiment_id" in results
            assert results["experiment_id"] == "test_full"
            assert "timestamp" in results
            assert "config" in results
            assert "conditions" in results
            assert "cond_a" in results["conditions"]
            assert "psychoalign" in results["conditions"]["cond_a"]
            assert "vanilla" in results["conditions"]["cond_a"]

    async def test_run_all_with_benchmark(self) -> None:
        """Full experiment with benchmark scoring."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_bench_flow",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            items = _make_items(2)
            bench = _mock_benchmark()
            systems = {"vanilla": _mock_system()}

            results = await runner.run_all(
                conditions=["cond_a"],
                items_by_condition=items,
                systems=systems,
                benchmark=bench,
            )

            # Check that scores are present in results
            sys_data = results["conditions"]["cond_a"]["vanilla"]
            assert "items" in sys_data
            assert "summary_stats" in sys_data
            assert sys_data["n_items"] == 2


# ---------------------------------------------------------------------------
# Result serialization
# ---------------------------------------------------------------------------


class TestResultSerialization:
    """Tests for result serialization and saving."""

    async def test_save_results_creates_file(self) -> None:
        """save_results writes a valid JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_save",
                config={"budget_usd": 100.0},
                output_dir=tmpdir,
                dry_run=True,
            )

            items = _make_items(2)
            systems = {"vanilla": _mock_system()}

            results = await runner.run_all(
                conditions=["cond_a"],
                items_by_condition=items,
                systems=systems,
            )

            output_path = runner.save_results(results)
            assert output_path.exists()

            with open(output_path) as f:
                loaded = json.load(f)

            assert loaded["experiment_id"] == "test_save"
            assert loaded["dry_run"] is True

    async def test_result_schema_structure(self) -> None:
        """Verify the complete result schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(
                experiment_id="test_schema",
                config={"budget_usd": 100.0, "note": "test"},
                output_dir=tmpdir,
                dry_run=True,
            )

            items = _make_items(1)
            systems = {"vanilla": _mock_system()}

            results = await runner.run_all(
                conditions=["cond_a"],
                items_by_condition=items,
                systems=systems,
            )

            # Top-level schema
            assert "experiment_id" in results
            assert "timestamp" in results
            assert "config" in results
            assert "cost_usd" in results
            assert "dry_run" in results
            assert "conditions" in results

            # Condition-level schema
            cond = results["conditions"]["cond_a"]["vanilla"]
            assert "items" in cond
            assert "summary_stats" in cond
            assert "n_items" in cond

            # Item-level schema
            item = cond["items"][0]
            assert "item_id" in item
            assert "prompt" in item
            assert "response" in item
            assert "scores" in item
            assert "metadata" in item
            assert "timestamp" in item
            assert "cost_usd" in item


# ---------------------------------------------------------------------------
# RunItem and RunResult dataclasses
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Tests for RunItem and RunResult construction."""

    def test_run_item_construction(self) -> None:
        item = RunItem(item_id="test", prompt="hello")
        assert item.item_id == "test"
        assert item.prompt == "hello"
        assert item.reference is None
        assert item.metadata == {}

    def test_run_result_construction(self) -> None:
        result = RunResult(item_id="test", prompt="hello", response="world")
        assert result.item_id == "test"
        assert result.response == "world"
        assert result.scores == {}
        assert result.cost_usd == 0.0
        assert result.timestamp  # should be auto-filled

    def test_run_result_auto_timestamp(self) -> None:
        """timestamp is auto-generated if not provided."""
        r1 = RunResult(item_id="a", prompt="p", response="r")
        r2 = RunResult(item_id="b", prompt="p", response="r")
        assert r1.timestamp
        assert r2.timestamp
