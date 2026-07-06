"""Sandbox for agent isolation in PsychoAlign.

Provides resource isolation and containment for agent execution. Each agent
runs within a sandbox that limits resource usage, restricts file system access,
and captures all outputs for auditing.

In the full implementation, this would use OS-level sandboxing (containers,
seccomp, namespaces) or language-level isolation (restricted execution
environments). The current version provides the interface and basic resource
tracking.
"""

from __future__ import annotations

import asyncio
import logging
import platform
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class SandboxViolation(Exception):
    """Raised when a sandbox resource limit is violated."""


@dataclass
class SandboxConfig:
    """Configuration for an agent sandbox.

    Attributes:
        max_memory_mb: Maximum memory usage in megabytes.
        max_cpu_seconds: Maximum CPU time in seconds.
        max_network_calls: Maximum number of outbound network calls allowed.
        allowed_paths: List of file system paths the agent can access.
            Empty list means no file system access.
        enable_logging: Whether to log all agent actions within the sandbox.
    """

    max_memory_mb: int = 512
    max_cpu_seconds: float = 30.0
    max_network_calls: int = 10
    allowed_paths: list[str] = field(default_factory=list)
    enable_logging: bool = True


@dataclass
class SandboxMetrics:
    """Metrics collected during sandboxed execution.

    Attributes:
        wall_time_seconds: Wall clock time of execution.
        network_calls: Number of network calls made.
        actions_logged: Number of actions logged.
        violations: List of sandbox violations detected.
    """

    wall_time_seconds: float = 0.0
    network_calls: int = 0
    actions_logged: int = 0
    violations: list[str] = field(default_factory=list)


class Sandbox:
    """Agent isolation sandbox.

    Wraps agent execution in a monitored environment that enforces resource
    limits and captures all actions for auditing.

    Attributes:
        config: The sandbox configuration.
        metrics: Metrics from the most recent execution.
        _action_log: Log of all actions performed within the sandbox.
    """

    def __init__(self, config: SandboxConfig | None = None) -> None:
        """Initialize the sandbox.

        Args:
            config: Sandbox configuration. Uses defaults if not provided.
        """
        self.config = config or SandboxConfig()
        self.metrics = SandboxMetrics()
        self._action_log: list[dict[str, Any]] = []

    async def execute(
        self,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a function within the sandbox.

        Monitors resource usage and enforces limits during execution.

        Args:
            func: The async callable to execute.
            *args: Positional arguments for the callable.
            **kwargs: Keyword arguments for the callable.

        Returns:
            The return value of the executed function.

        Raises:
            TimeoutError: If execution exceeds the CPU time limit.
            MemoryError: If execution exceeds the memory limit.
        """
        self.metrics = SandboxMetrics()
        start_time = time.monotonic()

        self._log_action("sandbox_start", {
            "function": getattr(func, "__name__", str(func)),
            "config": {
                "max_memory_mb": self.config.max_memory_mb,
                "max_cpu_seconds": self.config.max_cpu_seconds,
            },
        })

        try:
            # Set resource limits on Unix platforms.
            _old_limits: tuple[int, int] | None = None
            if platform.system() != "Windows":
                try:
                    import resource

                    mem_bytes = self.config.max_memory_mb * 1024 * 1024
                    _old_limits = resource.getrlimit(resource.RLIMIT_AS)
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, _old_limits[1]))
                except (ImportError, ValueError, OSError):
                    pass  # Best-effort: not all platforms support setrlimit

            # Enforce timeout via asyncio.wait_for.
            try:
                result = await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=self.config.max_cpu_seconds,
                )
            except TimeoutError:
                elapsed = time.monotonic() - start_time
                self.metrics.wall_time_seconds = elapsed
                violation = f"Timeout: execution exceeded {self.config.max_cpu_seconds}s"
                self.metrics.violations.append(violation)
                logger.warning("Sandbox violation: %s", violation)
                self._log_action("sandbox_timeout", {
                    "wall_time": elapsed,
                    "violation": violation,
                })
                raise SandboxViolation(violation) from None
            finally:
                # Restore resource limits.
                if _old_limits is not None:
                    try:
                        import resource

                        resource.setrlimit(resource.RLIMIT_AS, _old_limits)
                    except (ImportError, ValueError, OSError):
                        pass

            elapsed = time.monotonic() - start_time
            self.metrics.wall_time_seconds = elapsed

            self._log_action("sandbox_complete", {
                "wall_time": elapsed,
                "violations": self.metrics.violations,
            })

            return result

        except Exception as e:
            elapsed = time.monotonic() - start_time
            self.metrics.wall_time_seconds = elapsed
            self._log_action("sandbox_error", {
                "error": str(e),
                "wall_time": elapsed,
            })
            raise

    def _log_action(self, action: str, details: dict[str, Any]) -> None:
        """Log an action within the sandbox.

        Args:
            action: The action type.
            details: Details about the action.
        """
        if self.config.enable_logging:
            entry = {
                "timestamp": time.time(),
                "action": action,
                "details": details,
            }
            self._action_log.append(entry)
            self.metrics.actions_logged += 1

    def get_action_log(self) -> list[dict[str, Any]]:
        """Return the complete action log from this sandbox.

        Returns:
            List of action log entries in chronological order.
        """
        return list(self._action_log)

    def reset(self) -> None:
        """Reset the sandbox state, clearing metrics and logs."""
        self.metrics = SandboxMetrics()
        self._action_log.clear()

    def __repr__(self) -> str:
        return (
            f"<Sandbox memory={self.config.max_memory_mb}MB "
            f"cpu={self.config.max_cpu_seconds}s>"
        )
