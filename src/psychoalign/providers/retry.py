"""Retry logic with exponential backoff for LLM provider calls.

Wraps async provider methods to automatically retry on transient failures
(timeouts, connection errors, rate limits, server errors).
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> Callable[[F], F]:
    """Async decorator that retries on transient LLM API failures.

    Retries on:
    - ``httpx.TimeoutException``
    - ``httpx.ConnectError``
    - HTTP 429 (rate limit)
    - HTTP 5xx (server errors)
    - ``openai.RateLimitError``
    - ``openai.APITimeoutError``

    Args:
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay in seconds (doubled each retry).
        max_delay: Maximum delay in seconds.

    Returns:
        Decorated async function with retry behavior.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: Exception | None = None

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    if not _is_retryable(e):
                        raise

                    last_exception = e
                    if attempt < max_retries:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            "Retry %d/%d for %s after %s: %s (delay=%.1fs)",
                            attempt + 1,
                            max_retries,
                            func.__qualname__,
                            type(e).__name__,
                            str(e)[:200],
                            delay,
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error(
                            "All %d retries exhausted for %s: %s",
                            max_retries,
                            func.__qualname__,
                            str(e)[:200],
                        )

            raise last_exception  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


def _is_retryable(exc: Exception) -> bool:
    """Check whether an exception is retryable."""
    exc_type_name = type(exc).__name__
    exc_module = type(exc).__module__ or ""

    # httpx exceptions
    if "httpx" in exc_module:
        if exc_type_name in ("TimeoutException", "ConnectError", "ReadTimeout",
                             "WriteTimeout", "PoolTimeout", "ConnectTimeout"):
            return True

    # openai exceptions
    if "openai" in exc_module:
        if exc_type_name in ("RateLimitError", "APITimeoutError", "APIConnectionError",
                             "InternalServerError"):
            return True

    # anthropic exceptions
    if "anthropic" in exc_module:
        if exc_type_name in ("RateLimitError", "APITimeoutError", "APIConnectionError",
                             "InternalServerError"):
            return True

    # google exceptions
    if "google" in exc_module:
        if "429" in str(exc) or "500" in str(exc) or "503" in str(exc):
            return True

    # Check for HTTP status code attributes
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status is not None:
        try:
            code = int(status)
            if code == 429 or code >= 500:
                return True
        except (ValueError, TypeError):
            pass

    return False
