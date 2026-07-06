"""PsychoAlign evaluation baselines.

Each baseline implements the ``Baseline`` ABC so that the experiment
runner can treat them interchangeably.
"""

from eval.baselines.base import Baseline
from eval.baselines.vanilla import VanillaBaseline
from eval.baselines.rlhf import RLHFBaseline
from eval.baselines.constitutional import ConstitutionalBaseline
from eval.baselines.debate import DebateBaseline
from eval.baselines.self_refine import SelfRefineBaseline
from eval.baselines.no_roles import NoRolesBaseline

__all__ = [
    "Baseline",
    "VanillaBaseline",
    "RLHFBaseline",
    "ConstitutionalBaseline",
    "DebateBaseline",
    "SelfRefineBaseline",
    "NoRolesBaseline",
]
