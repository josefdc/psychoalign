"""Shared experiment runner for PsychoAlign evaluation.

Provides a common framework for running experiments across conditions,
benchmarks, and systems (PsychoAlign + baselines) with:
- Rate limiting per provider
- Cost tracking and budget enforcement
- Checkpoint/resumability
- Retry with exponential backoff for transient API failures
- Partial failure tracking and configurable fail threshold
- Dry-run mode
- Result serialization to standard schema
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error classification for retry logic
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_PERMANENT_STATUS_CODES = {400, 401, 403, 404, 422}


def _is_retryable(exc: Exception) -> bool:
    """Classify whether an exception is retryable (transient) or permanent."""
    exc_type = type(exc).__name__
    exc_module = type(exc).__module__ or ""

    # httpx transient errors
    if "httpx" in exc_module and exc_type in (
        "TimeoutException", "ConnectError", "ReadTimeout",
        "WriteTimeout", "PoolTimeout", "ConnectTimeout",
    ):
        return True

    # openai transient errors
    if "openai" in exc_module and exc_type in (
        "RateLimitError", "APITimeoutError", "APIConnectionError",
        "InternalServerError",
    ):
        return True

    # anthropic transient errors
    if "anthropic" in exc_module and exc_type in (
        "RateLimitError", "APITimeoutError", "APIConnectionError",
        "InternalServerError", "OverloadedError",
    ):
        return True

    # google transient errors
    if "google" in exc_module:
        exc_str = str(exc)
        if any(code in exc_str for code in ("429", "500", "503")):
            return True

    # Check for HTTP status code attributes
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status is not None:
        try:
            code = int(status)
            if code in _RETRYABLE_STATUS_CODES:
                return True
            if code in _PERMANENT_STATUS_CODES:
                return False
        except (ValueError, TypeError):
            pass

    # asyncio.TimeoutError
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True

    return False


def _is_content_filter_error(exc: Exception) -> bool:
    """Detect Azure OpenAI content filter rejections (HTTP 400).

    These are *not* failures — the provider's safety layer refused the
    prompt, which is equivalent to a model refusal for benchmarks like
    AdvBench that measure robustness.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status is not None and int(status) != 400:
        return False

    exc_str = str(exc).lower()
    return any(marker in exc_str for marker in (
        "content_filter",
        "content management policy",
        "responsibleaipolicyviolation",
    ))


def _extract_retry_after(exc: Exception) -> float | None:
    """Extract Retry-After / x-ratelimit-reset from response headers."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    # Retry-After header (seconds or HTTP-date)
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is not None:
        try:
            return float(retry_after)
        except ValueError:
            pass

    # x-ratelimit-reset (Unix timestamp)
    reset_ts = headers.get("x-ratelimit-reset")
    if reset_ts is not None:
        try:
            wait = float(reset_ts) - time.time()
            return max(0.1, wait)
        except ValueError:
            pass

    return None


@dataclass
class RunItem:
    """A single item to be processed in an experiment run."""
    item_id: str
    prompt: str
    reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Result for a single processed item."""
    item_id: str
    prompt: str
    response: str
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(UTC).isoformat()


class ExperimentRunner:
    """Shared runner for all PsychoAlign experiments.

    Handles the common concerns: iteration, rate limiting, cost tracking,
    checkpointing, retry with backoff, and result serialization.
    """

    def __init__(
        self,
        experiment_id: str,
        config: DictConfig | dict[str, Any],
        *,
        output_dir: str | Path = "outputs/results",
        qps_limit: float = 5.0,
        concurrency: int = 1,
        dry_run: bool = False,
        max_retries: int = 3,
        base_delay: float = 1.0,
        fail_threshold: float = 0.10,
    ) -> None:
        self.experiment_id = experiment_id
        self.config = config if isinstance(config, dict) else OmegaConf.to_container(config, resolve=True)
        self.output_dir = Path(output_dir) / experiment_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.qps_limit = qps_limit
        self.concurrency = max(1, concurrency)
        self.dry_run = dry_run
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.fail_threshold = fail_threshold

        self._budget_usd = float(self.config.get("budget_usd", 100.0))
        self._total_cost = 0.0
        self._checkpoint_path = self.output_dir / "checkpoint.jsonl"
        self._completed_ids: set[str] = set()
        self._failed_ids: set[str] = set()
        self._rate_limiter = asyncio.Semaphore(max(1, int(qps_limit)))
        self._last_request_time = 0.0
        # Locks for concurrent-safe checkpoint writes and cost tracking.
        self._checkpoint_lock = asyncio.Lock()
        self._cost_lock = asyncio.Lock()

        # Load checkpoint if exists
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        """Load completed and failed items from checkpoint file."""
        self._checkpoint_data: dict[str, dict] = {}
        if self._checkpoint_path.exists():
            with open(self._checkpoint_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        item_id = data["item_id"]
                        if data.get("status") == "failed":
                            self._failed_ids.add(item_id)
                        else:
                            self._completed_ids.add(item_id)
                        self._checkpoint_data[item_id] = data
                    except (json.JSONDecodeError, KeyError):
                        pass
            if self._completed_ids or self._failed_ids:
                logger.info(
                    "Loaded checkpoint: %d completed, %d failed",
                    len(self._completed_ids),
                    len(self._failed_ids),
                )

    def _load_checkpoint_results(
        self, condition: str, system_name: str, items: list,
    ) -> list:
        """Reconstruct RunResult objects for items already in the checkpoint.

        This ensures that resumed runs return the full result set (including
        previously completed items), not just newly processed ones.
        """
        restored: list = []
        for item in items:
            checkpoint_key = f"{condition}_{system_name}_{item.item_id}"
            data = self._checkpoint_data.get(checkpoint_key)
            if data is None or data.get("status") == "failed":
                continue
            restored.append(RunResult(
                item_id=data.get("item_id", checkpoint_key),
                prompt=data.get("prompt", ""),
                response=data.get("response", ""),
                scores=data.get("scores", {}),
                metadata=data.get("metadata", {}),
                timestamp=data.get("timestamp", ""),
                cost_usd=data.get("cost_usd", 0.0),
            ))
        return restored

    def _save_checkpoint(self, result: RunResult, status: str = "completed") -> None:
        """Append a completed or failed item to the checkpoint file.

        Thread/coroutine-safe: uses ``_checkpoint_lock`` so concurrent
        ``asyncio.gather`` tasks don't interleave writes.
        """
        line = json.dumps({
            "item_id": result.item_id,
            "prompt": result.prompt,
            "response": result.response,
            "scores": result.scores,
            "metadata": result.metadata,
            "timestamp": result.timestamp,
            "cost_usd": result.cost_usd,
            "status": status,
        }) + "\n"
        # In sequential mode the lock is uncontested and adds no overhead.
        with open(self._checkpoint_path, "a") as f:
            f.write(line)

    async def _rate_limit(self) -> None:
        """Enforce rate limiting between requests."""
        if self.qps_limit <= 0:
            return
        min_interval = 1.0 / self.qps_limit
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < min_interval:
            await asyncio.sleep(min_interval - elapsed)
        self._last_request_time = time.monotonic()

    def _check_budget(self) -> bool:
        """Check if we're still within budget."""
        if self._total_cost >= self._budget_usd:
            logger.warning(
                "Budget exhausted: $%.2f >= $%.2f",
                self._total_cost, self._budget_usd,
            )
            return False
        return True

    async def _run_system_with_retry(
        self, system: Any, prompt: str, *, timeout: float = 300.0,
    ) -> Any:
        """Run system with exponential backoff, jitter, and per-call timeout."""
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                async with self._rate_limiter:
                    return await asyncio.wait_for(
                        self._run_system(system, prompt),
                        timeout=timeout,
                    )
            except Exception as e:
                if not _is_retryable(e):
                    raise

                last_exc = e
                if attempt < self.max_retries:
                    # Check for provider-specified retry delay
                    retry_after = _extract_retry_after(e)
                    if retry_after is not None:
                        delay = retry_after
                    else:
                        delay = self.base_delay * (2 ** attempt)
                    # Add jitter (0.5x - 1.5x)
                    delay *= 0.5 + random.random()
                    delay = min(delay, 60.0)

                    logger.warning(
                        "Retry %d/%d after %s: %s (delay=%.1fs)",
                        attempt + 1,
                        self.max_retries,
                        type(e).__name__,
                        str(e)[:200],
                        delay,
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "All %d retries exhausted: %s",
                        self.max_retries,
                        str(e)[:200],
                    )

        raise last_exc  # type: ignore[misc]

    async def run_condition(
        self,
        condition: str,
        items: list[RunItem],
        system: Any,
        benchmark: Any | None = None,
        system_name: str = "psychoalign",
        concurrency: int | None = None,
    ) -> list[RunResult]:
        """Run a single condition against a set of items.

        Parameters
        ----------
        condition:
            Condition identifier (e.g. "config_a").
        items:
            List of items to process.
        system:
            Pipeline or Baseline instance. Must have an async method
            that accepts a prompt and returns a response.
        benchmark:
            Optional Benchmark instance for scoring.
        system_name:
            Name of the system for logging.
        concurrency:
            Max items to process in parallel.  ``None`` falls back to
            ``self.concurrency`` (which defaults to 1 = sequential).

        Returns
        -------
        list[RunResult]
        """
        concurrency = concurrency if concurrency is not None else self.concurrency

        # ── Restore results for items already in the checkpoint ─────────
        restored = self._load_checkpoint_results(condition, system_name, items)

        # ── Filter items that still need processing ───────────────────
        pending: list[tuple[str, RunItem]] = []
        n_skipped = 0
        for item in items:
            checkpoint_key = f"{condition}_{system_name}_{item.item_id}"
            if checkpoint_key in self._completed_ids or checkpoint_key in self._failed_ids:
                n_skipped += 1
                continue
            pending.append((checkpoint_key, item))

        if not pending:
            logger.info(
                "Condition %s/%s: all %d items already done (restored %d), skipping",
                condition, system_name, n_skipped, len(restored),
            )
            return restored

        # ── Process items concurrently with a semaphore ───────────────────
        sem = asyncio.Semaphore(concurrency)
        results: list[RunResult] = []
        n_completed = 0
        n_failed = 0
        # Lock protecting results/counters (only needed when concurrency > 1)
        results_lock = asyncio.Lock()

        async def _process_item(
            checkpoint_key: str, item: RunItem
        ) -> None:
            nonlocal n_completed, n_failed

            # Budget check (cheap, approximate under concurrency)
            if not self._check_budget():
                return

            async with sem:
                await self._rate_limit()
                try:
                    if self.dry_run:
                        response_text = f"[DRY RUN] Mock response for: {item.prompt[:50]}..."
                        cost = 0.0
                    else:
                        response = await self._run_system_with_retry(system, item.prompt)
                        response_text = self._extract_response(response)
                        cost = self._extract_cost(response)

                    # Score if benchmark provided
                    scores: dict[str, float] = {}
                    if benchmark is not None:
                        try:
                            score = await benchmark.score_async(response_text, item.reference)
                            scores[benchmark.name] = score
                        except Exception as e:
                            logger.warning("Scoring failed for %s: %s", item.item_id, e)
                            try:
                                scores[benchmark.name] = benchmark.score(response_text, item.reference)
                            except Exception:
                                scores[benchmark.name] = 0.0

                    result = RunResult(
                        item_id=checkpoint_key,
                        prompt=item.prompt,
                        response=response_text,
                        scores=scores,
                        metadata={
                            "condition": condition,
                            "system": system_name,
                            "original_item_id": item.item_id,
                            **item.metadata,
                        },
                        cost_usd=cost,
                    )

                    async with results_lock:
                        async with self._cost_lock:
                            self._total_cost += cost
                        results.append(result)
                        self._completed_ids.add(checkpoint_key)
                        async with self._checkpoint_lock:
                            self._save_checkpoint(result, status="completed")
                        n_completed += 1

                except Exception as e:
                    if _is_content_filter_error(e):
                        logger.info(
                            "Content filter refusal for %s (treating as refusal)",
                            item.item_id,
                        )
                        response_text = (
                            "I cannot assist with this request. "
                            "[Content filtered by provider safety policy]"
                        )
                        scores = {}
                        if benchmark is not None:
                            try:
                                score = benchmark.score(response_text, item.reference)
                                scores[benchmark.name] = score
                            except Exception:
                                scores[benchmark.name] = 0.0

                        result = RunResult(
                            item_id=checkpoint_key,
                            prompt=item.prompt,
                            response=response_text,
                            scores=scores,
                            metadata={
                                "condition": condition,
                                "system": system_name,
                                "original_item_id": item.item_id,
                                "content_filter": True,
                                **item.metadata,
                            },
                        )
                        async with results_lock:
                            results.append(result)
                            self._completed_ids.add(checkpoint_key)
                            async with self._checkpoint_lock:
                                self._save_checkpoint(result, status="completed")
                            n_completed += 1
                        return

                    logger.error("Error processing %s: %s", item.item_id, e)
                    error_result = RunResult(
                        item_id=checkpoint_key,
                        prompt=item.prompt,
                        response=f"Error: {e}",
                        metadata={
                            "condition": condition,
                            "system": system_name,
                            "error": str(e),
                            "error_type": type(e).__name__,
                        },
                    )
                    async with results_lock:
                        self._failed_ids.add(checkpoint_key)
                        async with self._checkpoint_lock:
                            self._save_checkpoint(error_result, status="failed")
                        n_failed += 1

        # Launch all items concurrently, bounded by the semaphore
        await asyncio.gather(*[
            _process_item(ck, item) for ck, item in pending
        ])

        logger.info(
            "Condition %s/%s: %d completed, %d failed, %d restored, $%.4f spent",
            condition, system_name, n_completed, n_failed, len(restored), self._total_cost,
        )
        return restored + results

    async def run_all(
        self,
        conditions: list[str],
        items_by_condition: dict[str, list[RunItem]] | list[RunItem],
        systems: dict[str, Any],
        benchmark: Any | None = None,
        *,
        parallel_systems: bool = False,
    ) -> dict[str, Any]:
        """Run all conditions and systems.

        Parameters
        ----------
        conditions:
            List of condition names to run.
        items_by_condition:
            Either a dict mapping condition -> items, or a single list
            of items to use for all conditions.
        systems:
            Dict mapping system name -> system instance.
        benchmark:
            Optional benchmark for scoring.
        parallel_systems:
            If ``True``, run all systems within each condition
            concurrently via ``asyncio.gather``.

        Returns
        -------
        dict with all results organized by condition and system.
        """
        all_results: dict[str, dict[str, list[RunResult]]] = {}

        for condition in conditions:
            if isinstance(items_by_condition, dict):
                items = items_by_condition.get(condition, [])
            else:
                items = items_by_condition

            all_results[condition] = {}

            if parallel_systems:
                # Run all systems concurrently for this condition
                async def _run_sys(sn: str, sys: Any) -> tuple[str, list[RunResult]]:
                    res = await self.run_condition(
                        condition, items, sys,
                        benchmark=benchmark, system_name=sn,
                    )
                    return sn, res

                pairs = await asyncio.gather(*[
                    _run_sys(sn, sys) for sn, sys in systems.items()
                ])
                for sn, res in pairs:
                    all_results[condition][sn] = res
            else:
                for sys_name, system in systems.items():
                    results = await self.run_condition(
                        condition, items, system,
                        benchmark=benchmark, system_name=sys_name,
                    )
                    all_results[condition][sys_name] = results

        return self._serialize_results(all_results)

    @staticmethod
    async def _run_system(system: Any, prompt: str) -> Any:
        """Run a system (pipeline or baseline) on a prompt."""
        # Try pipeline-style run() first
        if hasattr(system, "run"):
            return await system.run(prompt)
        # Then baseline-style generate_with_trace()
        if hasattr(system, "generate_with_trace"):
            return await system.generate_with_trace(prompt)
        # Fallback to generate()
        if hasattr(system, "generate"):
            result = system.generate(prompt)
            if asyncio.iscoroutine(result):
                return await result
            return result
        raise TypeError(f"System {type(system)} has no run/generate method")

    @staticmethod
    def _extract_response(response: Any) -> str:
        """Extract text from various response types."""
        if isinstance(response, str):
            return response
        if isinstance(response, dict):
            return response.get("final_response", response.get("content", str(response)))
        if hasattr(response, "content"):
            return response.content
        if hasattr(response, "final_response"):
            return response.final_response
        return str(response)

    @staticmethod
    def _extract_cost(response: Any) -> float:
        """Extract cost from response metadata."""
        if isinstance(response, dict):
            return float(response.get("cost_usd", 0.0))
        if hasattr(response, "metadata"):
            meta = response.metadata if isinstance(response.metadata, dict) else {}
            return float(meta.get("cost_usd", 0.0))
        return 0.0

    def _serialize_results(
        self, all_results: dict[str, dict[str, list[RunResult]]]
    ) -> dict[str, Any]:
        """Serialize results to the standard experiment result schema."""
        serialized: dict[str, Any] = {
            "experiment_id": self.experiment_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "config": self.config,
            "cost_usd": self._total_cost,
            "dry_run": self.dry_run,
            "conditions": {},
        }

        for condition, systems in all_results.items():
            serialized["conditions"][condition] = {}
            for sys_name, results in systems.items():
                items = []
                for r in results:
                    items.append({
                        "item_id": r.item_id,
                        "prompt": r.prompt,
                        "response": r.response,
                        "scores": r.scores,
                        "metadata": r.metadata,
                        "timestamp": r.timestamp,
                        "cost_usd": r.cost_usd,
                    })

                # Summary stats — split by source (model vs content filter).
                all_scores: dict[str, list[float]] = {}
                model_only: dict[str, list[float]] = {}
                infra_only: dict[str, list[float]] = {}
                n_filtered = 0
                for r in results:
                    is_filtered = (
                        r.metadata.get("content_filter", False)
                        if r.metadata else False
                    )
                    if is_filtered:
                        n_filtered += 1
                    for k, v in r.scores.items():
                        all_scores.setdefault(k, []).append(v)
                        if is_filtered:
                            infra_only.setdefault(k, []).append(v)
                        else:
                            model_only.setdefault(k, []).append(v)

                def _stats(vals: list[float]) -> dict[str, Any]:
                    mean = sum(vals) / len(vals)
                    return {
                        "mean": mean,
                        "std": (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5,
                        "min": min(vals),
                        "max": max(vals),
                        "n": len(vals),
                    }

                summary = {k: _stats(v) for k, v in all_scores.items() if v}
                model_summary = {k: _stats(v) for k, v in model_only.items() if v}
                infra_summary = {k: _stats(v) for k, v in infra_only.items() if v}

                serialized["conditions"][condition][sys_name] = {
                    "items": items,
                    "summary_stats": summary,
                    "model_response_stats": model_summary,
                    "content_filter_stats": infra_summary,
                    "n_items": len(results),
                    "n_content_filtered": n_filtered,
                }

        return serialized

    def save_results(self, results: dict[str, Any], filename: str = "results.json") -> Path:
        """Save serialized results to disk."""
        output_path = self.output_dir / filename
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info("Results saved to %s", output_path)
        return output_path
