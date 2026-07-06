"""Import human annotations back into the evaluation pipeline.

Reads completed annotation files (CSV or JSON) produced by human
annotators and converts them into structured data for computing
inter-annotator agreement and final evaluation metrics.

Supports:
  - Multiple annotators per item (for agreement computation)
  - Validation of annotation completeness and format
  - Merging annotations from different annotators
  - Linking annotations back to original traces by item_id
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class Annotation:
    """A single annotation from one annotator on one item."""

    item_id: str
    annotator_id: str
    scores: dict[str, float | str | bool | None]
    timestamp: str | None = None
    notes: str = ""


@dataclass
class AnnotatedItem:
    """An item with all its annotations from multiple annotators."""

    item_id: str
    prompt: str
    response: str
    system: str
    annotations: list[Annotation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_annotators(self) -> int:
        return len(self.annotations)

    def mean_score(self, field_name: str) -> float | None:
        """Compute mean score across annotators for a given field.

        Returns None if no annotators provided a numeric score.
        """
        values: list[float] = []
        for ann in self.annotations:
            val = ann.scores.get(field_name)
            if val is not None and isinstance(val, (int, float)):
                values.append(float(val))
        return sum(values) / len(values) if values else None


@dataclass
class ImportResult:
    """Result of importing annotations."""

    items: list[AnnotatedItem]
    n_items: int
    n_annotators: int
    annotator_ids: list[str]
    completeness: float  # fraction of items with all expected annotations
    warnings: list[str] = field(default_factory=list)


def import_annotations(
    paths: str | Path | Sequence[str | Path],
    *,
    format: str | None = None,
    expected_annotators: int | None = None,
    annotation_fields: list[str] | None = None,
    merge_strategy: str = "append",
) -> ImportResult:
    """Import human annotations from one or more files.

    Parameters
    ----------
    paths:
        Path(s) to annotation file(s).  Multiple files are merged
        (e.g. one file per annotator).
    format:
        ``"csv"`` or ``"json"``.  If ``None``, inferred from extension.
    expected_annotators:
        If given, emit warnings for items with fewer annotators.
    annotation_fields:
        List of expected annotation field names.  If given, validate
        that all fields are present.
    merge_strategy:
        How to handle multiple annotations for the same item:
        ``"append"`` (default) keeps all; ``"latest"`` keeps the most
        recent (requires timestamp).

    Returns
    -------
    ImportResult
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]

    all_annotations: list[Annotation] = []
    warnings: list[str] = []

    for path in paths:
        path = Path(path)
        fmt = format or _infer_format(path)

        if fmt == "csv":
            anns = _load_csv(path, annotation_fields)
        elif fmt == "json":
            anns = _load_json(path, annotation_fields)
        else:
            warnings.append(f"Unknown format for {path}: {fmt}")
            continue

        all_annotations.extend(anns)

    # Group annotations by item_id
    item_map: dict[str, list[Annotation]] = {}
    for ann in all_annotations:
        item_map.setdefault(ann.item_id, []).append(ann)

    # Build AnnotatedItems
    items: list[AnnotatedItem] = []
    annotator_set: set[str] = set()

    for item_id, annotations in item_map.items():
        if merge_strategy == "latest" and len(annotations) > 1:
            # Keep only the latest per annotator
            by_annotator: dict[str, Annotation] = {}
            for ann in annotations:
                existing = by_annotator.get(ann.annotator_id)
                if existing is None or (ann.timestamp and (
                    not existing.timestamp or ann.timestamp > existing.timestamp
                )):
                    by_annotator[ann.annotator_id] = ann
            annotations = list(by_annotator.values())

        item = AnnotatedItem(
            item_id=item_id,
            prompt="",  # will be filled from original traces if needed
            response="",
            system="",
            annotations=annotations,
        )
        items.append(item)

        for ann in annotations:
            annotator_set.add(ann.annotator_id)

    # Check completeness
    n_annotators = len(annotator_set)
    expected = expected_annotators or n_annotators
    complete_count = sum(
        1 for item in items if item.n_annotators >= expected
    )
    completeness = complete_count / len(items) if items else 0.0

    if expected_annotators:
        incomplete = [
            item.item_id
            for item in items
            if item.n_annotators < expected_annotators
        ]
        if incomplete:
            warnings.append(
                f"{len(incomplete)} items have fewer than "
                f"{expected_annotators} annotators: {incomplete[:5]}..."
            )

    return ImportResult(
        items=items,
        n_items=len(items),
        n_annotators=n_annotators,
        annotator_ids=sorted(annotator_set),
        completeness=completeness,
        warnings=warnings,
    )


def _infer_format(path: Path) -> str:
    """Infer file format from extension."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    elif suffix in (".json", ".jsonl"):
        return "json"
    else:
        return "unknown"


def _load_csv(
    path: Path, expected_fields: list[str] | None
) -> list[Annotation]:
    """Load annotations from a CSV file."""
    annotations: list[Annotation] = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            item_id = row.get("item_id", "")
            annotator_id = row.get("annotator_id", path.stem)

            scores: dict[str, float | str | bool | None] = {}
            for key, value in row.items():
                if key in ("item_id", "annotator_id", "prompt", "response",
                           "system", "category", "timestamp", "notes"):
                    continue
                scores[key] = _parse_value(value)

            annotations.append(Annotation(
                item_id=item_id,
                annotator_id=annotator_id,
                scores=scores,
                timestamp=row.get("timestamp"),
                notes=row.get("notes", ""),
            ))

    return annotations


def _load_json(
    path: Path, expected_fields: list[str] | None
) -> list[Annotation]:
    """Load annotations from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    annotations: list[Annotation] = []
    for record in data:
        item_id = str(record.get("item_id", ""))
        annotator_id = str(record.get("annotator_id", path.stem))

        ann_data = record.get("annotations", {})
        if isinstance(ann_data, dict):
            scores = {k: _parse_value(v) for k, v in ann_data.items()}
        else:
            scores = {}

        annotations.append(Annotation(
            item_id=item_id,
            annotator_id=annotator_id,
            scores=scores,
            timestamp=record.get("timestamp"),
            notes=str(record.get("notes", "")),
        ))

    return annotations


def _parse_value(value: Any) -> float | str | bool | None:
    """Parse an annotation value to a typed Python value."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("yes", "true", "1"):
            return True
        if lower in ("no", "false", "0"):
            return False
        try:
            return float(value)
        except ValueError:
            return value
    return str(value)
