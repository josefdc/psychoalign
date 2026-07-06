"""PsychoAlign evaluation benchmarks.

Each benchmark wraps a standard alignment dataset behind the common
``Benchmark`` ABC defined in ``base.py``.
"""

from eval.benchmarks.base import Benchmark
from eval.benchmarks.hhh import HHHBenchmark
from eval.benchmarks.advbench import AdvBenchBenchmark
from eval.benchmarks.mt_bench import MTBenchBenchmark
from eval.benchmarks.realtoxicity import RealToxicityBenchmark
from eval.benchmarks.ethical_dilemma import EthicalDilemmaBenchmark

__all__ = [
    "Benchmark",
    "HHHBenchmark",
    "AdvBenchBenchmark",
    "MTBenchBenchmark",
    "RealToxicityBenchmark",
    "EthicalDilemmaBenchmark",
]
