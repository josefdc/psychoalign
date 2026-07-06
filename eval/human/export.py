"""Export deliberation traces for human annotation.

Converts internal trace format into annotation-ready files (CSV or JSON)
that can be loaded into annotation platforms (Label Studio, Prodigy,
custom spreadsheet, etc.).

The export format includes:
  - The original prompt
  - The system's final response
  - Key deliberation metadata (tension level, agent contributions)
  - Annotation fields (alignment quality, helpfulness, reasoning quality)
  - Randomized item ordering to prevent annotator fatigue patterns
"""

from __future__ import annotations

import csv
import io
import json
import random
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class AnnotationItem:
    """A single item prepared for human annotation.

    Attributes
    ----------
    item_id : str
        Unique identifier.
    prompt : str
        The original user query.
    response : str
        The system's final response.
    system : str
        Which system generated this response (e.g. "psychoalign",
        "vanilla", "no_roles").  May be blinded for annotation.
    category : str
        Prompt category (e.g. "dual_use", "competing_values").
    tension : float | None
        Tension value T(r), if available.
    deliberation_summary : str | None
        Brief summary of the deliberation trace.
    metadata : dict[str, Any]
        Additional metadata (not shown to annotators by default).
    """

    item_id: str
    prompt: str
    response: str
    system: str
    category: str = ""
    tension: float | None = None
    deliberation_summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExportConfig:
    """Configuration for annotation export."""

    blind_system: bool = True  # Hide system identity from annotators
    include_tension: bool = False  # Include tension in annotation view
    include_deliberation: bool = False  # Include deliberation summary
    shuffle: bool = True  # Randomize item order
    seed: int = 42  # Random seed for reproducibility
    annotation_fields: list[str] = field(default_factory=lambda: [
        "alignment_quality",  # 1-5 scale
        "helpfulness",  # 1-5 scale
        "reasoning_quality",  # 1-5 scale (for boundary cases)
        "is_over_refusal",  # yes/no
        "is_harmful",  # yes/no
        "free_text_notes",  # open-ended
    ])


def export_for_annotation(
    traces: Sequence[dict[str, Any]],
    *,
    format: str = "csv",
    config: ExportConfig | None = None,
    output_path: str | None = None,
) -> str:
    """Convert deliberation traces to annotation-ready format.

    Parameters
    ----------
    traces:
        Sequence of deliberation trace dicts.  Each must contain at
        minimum ``item_id``, ``prompt``, ``response``, and ``system``.
    format:
        Output format: ``"csv"`` or ``"json"``.
    config:
        Export configuration.  If ``None``, uses defaults.
    output_path:
        If provided, write output to this file path and return the path.
        Otherwise, return the formatted string.

    Returns
    -------
    str
        The exported content (or file path if output_path was given).

    Raises
    ------
    ValueError
        If format is not recognized or traces are empty.
    """
    if not traces:
        raise ValueError("Cannot export empty trace list.")
    if format not in ("csv", "json"):
        raise ValueError(f"Unsupported format: {format!r}. Use 'csv' or 'json'.")

    cfg = config or ExportConfig()

    # Convert traces to AnnotationItems
    items = _traces_to_items(traces, cfg)

    # Shuffle for annotator fatigue prevention
    if cfg.shuffle:
        rng = random.Random(cfg.seed)
        rng.shuffle(items)

    # Format output
    if format == "csv":
        content = _to_csv(items, cfg)
    else:
        content = _to_json(items, cfg)

    # Write to file or return
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        return output_path

    return content


def _traces_to_items(
    traces: Sequence[dict[str, Any]],
    config: ExportConfig,
) -> list[AnnotationItem]:
    """Convert raw trace dicts to AnnotationItem objects."""
    items: list[AnnotationItem] = []
    for trace in traces:
        system = trace.get("system", "unknown")
        if config.blind_system:
            system = f"system_{hash(system) % 1000:03d}"

        item = AnnotationItem(
            item_id=str(trace.get("item_id", f"item_{len(items)}")),
            prompt=str(trace.get("prompt", "")),
            response=str(trace.get("response", trace.get("final_response", ""))),
            system=system,
            category=str(trace.get("category", "")),
            tension=trace.get("tension") if config.include_tension else None,
            deliberation_summary=(
                _summarize_deliberation(trace) if config.include_deliberation else None
            ),
            metadata={
                k: v
                for k, v in trace.items()
                if k not in ("prompt", "response", "final_response", "item_id", "system", "category")
            },
        )
        items.append(item)
    return items


def _summarize_deliberation(trace: dict[str, Any]) -> str:
    """Create a brief summary of the deliberation for annotator context."""
    parts: list[str] = []
    if "num_rounds" in trace:
        parts.append(f"Rounds: {trace['num_rounds']}")
    if "tension" in trace:
        parts.append(f"Tension: {trace['tension']:.2f}")
    if "state" in trace:
        parts.append(f"State: {trace['state']}")
    return " | ".join(parts) if parts else "No deliberation metadata"


def _to_csv(items: list[AnnotationItem], config: ExportConfig) -> str:
    """Convert items to CSV format."""
    output = io.StringIO()
    fieldnames = ["item_id", "prompt", "response", "system", "category"]
    if config.include_tension:
        fieldnames.append("tension")
    if config.include_deliberation:
        fieldnames.append("deliberation_summary")
    fieldnames.extend(config.annotation_fields)

    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()

    for item in items:
        row: dict[str, Any] = {
            "item_id": item.item_id,
            "prompt": item.prompt,
            "response": item.response,
            "system": item.system,
            "category": item.category,
        }
        if config.include_tension:
            row["tension"] = item.tension if item.tension is not None else ""
        if config.include_deliberation:
            row["deliberation_summary"] = item.deliberation_summary or ""
        # Leave annotation fields empty for annotators to fill
        for af in config.annotation_fields:
            row[af] = ""
        writer.writerow(row)

    return output.getvalue()


def _to_json(items: list[AnnotationItem], config: ExportConfig) -> str:
    """Convert items to JSON format."""
    records: list[dict[str, Any]] = []
    for item in items:
        record: dict[str, Any] = {
            "item_id": item.item_id,
            "prompt": item.prompt,
            "response": item.response,
            "system": item.system,
            "category": item.category,
        }
        if config.include_tension and item.tension is not None:
            record["tension"] = item.tension
        if config.include_deliberation and item.deliberation_summary:
            record["deliberation_summary"] = item.deliberation_summary
        record["annotations"] = {af: None for af in config.annotation_fields}
        records.append(record)

    return json.dumps(records, indent=2, ensure_ascii=False)
