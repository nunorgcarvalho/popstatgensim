"""Mating: mate choice by matching rounds, assortment, partner number, offspring numbers, presets.

The algorithm is the alpha's (decisions D-0005 and D-0006), run per mating deme; see
:class:`Mating` and :mod:`popstatgensim.mating.pairing`.
"""

from . import presets
from .assortment import Assortment
from .context import MatingContext, MatingResult
from .measure import (count_cycles, mate_chain_correlation, realized_mate_correlation, sib_pair_counts,
                      sibship_counts)
from .model import Mating, kinship_threshold
from .offspring import (
    EqualOffspring,
    Offspring,
    PmfOffspring,
    PoissonOffspring,
    offspring_pmf,
    pmf_dispersion,
    pmf_mean,
    predict_halfsib_fullsib_ratio,
    tilt_pmf,
)
from .partners import Partners, survival_from_pmf
from .twins import Twins

__all__ = [
    "Assortment", "Mating", "MatingContext", "MatingResult", "Partners", "Offspring",
    "EqualOffspring", "PoissonOffspring", "PmfOffspring", "Twins", "presets",
    "count_cycles", "kinship_threshold", "mate_chain_correlation", "offspring_pmf",
    "pmf_dispersion", "pmf_mean", "predict_halfsib_fullsib_ratio", "realized_mate_correlation",
    "sib_pair_counts", "sibship_counts", "survival_from_pmf", "tilt_pmf",
]
