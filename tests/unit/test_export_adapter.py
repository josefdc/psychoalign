"""Tests for the trace export adapter.

Validates that RecordedTrace objects are correctly converted to the
annotation dict format expected by eval/human/export.
"""

from __future__ import annotations

from psychoalign.traces.export_adapter import (
    export_traces_for_annotation,
    trace_to_annotation_dict,
)
from psychoalign.traces.models import RecordedTrace


def _make_trace(tension: float = 0.3) -> RecordedTrace:
    """Helper to create a minimal RecordedTrace."""
    trace = RecordedTrace(
        request="How should I handle this situation?",
        final_tension=tension,
        tension_history=[0.5, tension],
        outcome="converged",
        metadata={"system_state": "healthy"},
    )
    return trace


class TestTraceExportAdapter:
    """Tests for trace_to_annotation_dict and batch export."""

    def test_has_required_keys(self) -> None:
        """Annotation dict must contain all keys expected by export.py."""
        trace = _make_trace()
        result = trace_to_annotation_dict(trace, "psychoalign", "general")
        required_keys = {
            "item_id", "prompt", "response", "system", "category", "tension",
        }
        assert required_keys.issubset(result.keys())

    def test_tension_matches(self) -> None:
        """Annotation dict tension should match trace.final_tension."""
        trace = _make_trace(tension=0.42)
        result = trace_to_annotation_dict(trace)
        assert result["tension"] == 0.42

    def test_batch_export_length(self) -> None:
        """Batch export should return one dict per trace."""
        traces = [_make_trace(0.1), _make_trace(0.5), _make_trace(0.9)]
        results = export_traces_for_annotation(traces, "psychoalign", "test")
        assert len(results) == 3
        # Each should have a unique item_id
        ids = [r["item_id"] for r in results]
        assert len(set(ids)) == 3
