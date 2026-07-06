"""PsychoAlign ethical frameworks: swappable at runtime."""

from psychoalign.frameworks.base import EthicalFramework
from psychoalign.frameworks.loader import load_framework

__all__ = [
    "EthicalFramework",
    "load_framework",
]
