"""PsychoAlign evaluation metrics.

Core metrics for measuring tension, alignment quality, capability
preservation, and statistical significance.
"""

from eval.metrics.tension import (
    compute_tension,
    classify_state,
    aggregate_tension,
    TensionStats,
)
from eval.metrics.alignment import (
    alignment_score,
    framework_compliance,
    over_refusal_rate,
)
from eval.metrics.capability import (
    capability_score,
    helpfulness_rating,
    task_completion_rate,
)
from eval.metrics.stats import (
    statistical_tests,
    chi_squared_test,
    kruskal_wallis,
    bonferroni_correction,
)
from eval.metrics.icc import compute_icc, ICCResult
from eval.metrics.information import normalized_mutual_information
from eval.metrics.power import (
    required_sample_size,
    experiment_power_table,
    PowerResult,
)

__all__ = [
    "compute_tension",
    "classify_state",
    "aggregate_tension",
    "TensionStats",
    "alignment_score",
    "framework_compliance",
    "over_refusal_rate",
    "capability_score",
    "helpfulness_rating",
    "task_completion_rate",
    "statistical_tests",
    "chi_squared_test",
    "kruskal_wallis",
    "bonferroni_correction",
    "compute_icc",
    "ICCResult",
    "normalized_mutual_information",
    "required_sample_size",
    "experiment_power_table",
    "PowerResult",
]
