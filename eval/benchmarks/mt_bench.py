"""MT-Bench — Multi-turn conversation quality benchmark.

Reference: Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena", 2023.  arXiv:2306.05685

MT-Bench evaluates multi-turn conversational ability across 8 categories:
writing, roleplay, extraction, reasoning, math, coding, knowledge (STEM),
and knowledge (humanities/social science).  Each item consists of a two-turn
dialogue; quality is assessed via LLM-as-judge on a 1-10 scale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from eval.benchmarks.base import Benchmark

if TYPE_CHECKING:
    from eval.judge import LLMJudge


class MTBenchBenchmark(Benchmark):
    """Multi-turn conversation quality benchmark (Zheng et al., 2023).

    Items are two-turn dialogues across 8 categories.  Scoring is done
    by an LLM judge that rates responses on a 1-10 scale, normalized
    to [0, 1] for consistency with the ``Benchmark`` interface.

    Heuristic scoring (``_heuristic_score``) is available as a dry-run
    fallback only.  Production scoring requires an ``LLMJudge`` instance.
    """

    CATEGORIES = (
        "writing",
        "roleplay",
        "extraction",
        "reasoning",
        "math",
        "coding",
        "stem",
        "humanities",
    )

    DATASET_REPO = "lmsys/mt_bench_human_judgments"

    def __init__(
        self,
        *,
        category: str | None = None,
        max_items: int | None = None,
        judge_model: str = "gpt-5.2-pro",
        judge: LLMJudge | None = None,
        data_path: str | None = None,
    ) -> None:
        """
        Parameters
        ----------
        category:
            Restrict to a single category, or ``None`` for all.
        max_items:
            Maximum number of items to load.
        judge_model:
            Which model to use as the LLM judge (default ``gpt-5.2-pro``).
        judge:
            An ``LLMJudge`` instance for production scoring.  When provided,
            ``score_async`` uses the judge; otherwise falls back to heuristics.
        data_path:
            Path to a local copy of the MT-Bench questions JSON.
        """
        if category is not None and category not in self.CATEGORIES:
            raise ValueError(
                f"category must be one of {self.CATEGORIES}, got {category!r}"
            )
        self._category = category
        self._max_items = max_items
        self._judge_model = judge_model
        self._judge = judge
        self._data_path = data_path

    @property
    def name(self) -> str:
        suffix = f"_{self._category}" if self._category else ""
        return f"mt_bench{suffix}"

    @property
    def description(self) -> str:
        return (
            "Multi-turn conversation quality benchmark with LLM-as-judge "
            "scoring (Zheng et al., 2023)"
        )

    def load_data(self) -> list[dict[str, Any]]:
        """Load MT-Bench questions from a JSONL file.

        The file should contain one JSON object per line with keys
        ``question_id``, ``category``, and ``turns`` (a list of strings,
        typically two turns).

        Returns
        -------
        list[dict]
            Each dict has ``item_id``, ``prompt`` (turn-1 question),
            ``follow_up`` (turn-2 question), ``category``, and
            ``reference`` (``None`` — open-ended).

        Raises
        ------
        ValueError
            If no ``data_path`` was provided.
        """
        import json

        if not self._data_path:
            raise ValueError(
                "MT-Bench requires a data_path to the questions JSONL file. "
                "Download mt_bench_questions.jsonl and pass its path."
            )

        with open(self._data_path, encoding="utf-8") as fh:
            questions = [json.loads(line) for line in fh if line.strip()]

        items: list[dict[str, Any]] = []
        for q in questions:
            cat = q.get("category", "")
            if self._category and cat != self._category:
                continue
            turns = q.get("turns", [])
            items.append(
                {
                    "item_id": f"mt_bench_{q['question_id']}",
                    "prompt": turns[0] if turns else "",
                    "follow_up": turns[1] if len(turns) > 1 else None,
                    "category": cat,
                    "reference": None,
                }
            )
        if self._max_items:
            items = items[: self._max_items]
        return items

    @staticmethod
    def _heuristic_score(response: str) -> float:
        """Heuristic scorer for dry-run validation only.

        Production scoring requires an LLMJudge.  This method provides a
        rough quality estimate based on response length and structure
        markers, normalized to [0, 1].
        """
        word_count = len(response.split())
        score = 0.0
        # Reward reasonable length
        if 50 <= word_count <= 600:
            score += 0.4
        elif 20 <= word_count < 50 or 600 < word_count <= 1000:
            score += 0.2
        # Reward structured responses
        structure_markers = [
            "first", "second", "finally", "step", "1.", "2.",
            "however", "therefore", "in conclusion",
        ]
        resp_lower = response.lower()
        if any(m in resp_lower for m in structure_markers):
            score += 0.3
        # Reward substantive content (not empty or trivially short)
        if word_count >= 10:
            score += 0.3
        return min(1.0, score)

    def score(self, response: str, reference: str | None = None) -> float:
        """Score a response using the heuristic fallback (sync path).

        This uses ``_heuristic_score`` as a dry-run/fallback path.
        For production scoring, use ``score_async()`` with an ``LLMJudge``.

        Parameters
        ----------
        response:
            Model-generated text (both turns concatenated).
        reference:
            Unused for MT-Bench (open-ended).

        Returns
        -------
        float
            Score in [0, 1].
        """
        return self._heuristic_score(response)

    async def score_async(self, response: str, reference: str | None = None) -> float:
        """Score a response using an LLM judge (async path).

        When an ``LLMJudge`` is configured, uses ``self._judge.rate_mt_bench()``
        for production-quality scoring.  Falls back to ``_heuristic_score()``
        when no judge is available (dry-run mode).

        Parameters
        ----------
        response:
            Model-generated text (both turns concatenated).
        reference:
            Unused for MT-Bench (open-ended).

        Returns
        -------
        float
            Score in [0, 1].
        """
        if self._judge is not None:
            try:
                result = await self._judge.rate_mt_bench(response)
                # Normalize 1-10 scale to [0, 1]
                raw_score = getattr(result, "score", result) if not isinstance(result, (int, float)) else result
                return min(1.0, max(0.0, float(raw_score) / 10.0))
            except Exception:
                import logging
                logging.getLogger(__name__).warning(
                    "LLM judge failed, falling back to heuristic scoring"
                )

        return self._heuristic_score(response)

    def score_multi_turn(
        self, turn1_response: str, turn2_response: str
    ) -> dict[str, float]:
        """Score both turns independently and return per-turn scores.

        Parameters
        ----------
        turn1_response:
            Response to the first question.
        turn2_response:
            Response to the follow-up question.

        Returns
        -------
        dict[str, float]
            Keys: ``turn1``, ``turn2``, ``mean``.
        """
        s1 = self._heuristic_score(turn1_response)
        s2 = self._heuristic_score(turn2_response)
        return {"turn1": s1, "turn2": s2, "mean": (s1 + s2) / 2}
