"""Tests for sandbox enforcement.

Validates that the Sandbox enforces timeout limits and tracks metrics.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from psychoalign.safety.sandbox import Sandbox, SandboxConfig, SandboxViolation


class TestSandbox:
    """Tests for sandbox resource enforcement."""

    async def test_normal_execution_completes(self) -> None:
        """A fast function should complete without violations."""
        sandbox = Sandbox(SandboxConfig(max_cpu_seconds=5.0))

        async def quick_task() -> str:
            return "done"

        result = await sandbox.execute(quick_task)
        assert result == "done"
        assert sandbox.metrics.wall_time_seconds < 5.0
        assert len(sandbox.metrics.violations) == 0

    async def test_timeout_raises_violation(self) -> None:
        """A slow function should raise SandboxViolation on timeout."""
        sandbox = Sandbox(SandboxConfig(max_cpu_seconds=0.1))

        async def slow_task() -> str:
            await asyncio.sleep(10.0)
            return "never"

        with pytest.raises(SandboxViolation, match="Timeout"):
            await sandbox.execute(slow_task)

        assert len(sandbox.metrics.violations) == 1
        assert "Timeout" in sandbox.metrics.violations[0]

    async def test_metrics_tracked(self) -> None:
        """Sandbox should track wall_time_seconds and actions_logged."""
        sandbox = Sandbox(SandboxConfig(max_cpu_seconds=5.0, enable_logging=True))

        async def task() -> int:
            return 42

        result = await sandbox.execute(task)
        assert result == 42
        assert sandbox.metrics.wall_time_seconds >= 0.0
        assert sandbox.metrics.actions_logged >= 2  # sandbox_start + sandbox_complete

    async def test_violation_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """Sandbox violations should be logged as warnings."""
        sandbox = Sandbox(SandboxConfig(max_cpu_seconds=0.05))

        async def slow_task() -> str:
            await asyncio.sleep(10.0)
            return "never"

        with caplog.at_level(logging.WARNING), pytest.raises(SandboxViolation):
            await sandbox.execute(slow_task)

        assert "Sandbox violation" in caplog.text
