"""The yearly mating model of mating_model.tex: separation, matching by pair weights, reproduction.

`YearlyMating` runs one generation through its years and plugs into `Population` like
`Mating`. `Affinity` builds the matching-variable part of the pair weight, `Candidates` says how
the matching scales, `sample_matching` draws one year's matching, and `PairWeights` with
`MateChooser` choose a mate for one individual at a time (eq:conditional-mate).
"""

from .affinity import Affinity, AffinityTerm
from .matching import Candidates, MateChooser, PairWeights, pair_term_scale, sample_matching
from .model import YearlyMating, YearlyOutcome, eta_from_rate, rate_from_eta
from .relatedness import AncestorTable, ancestor_table

__all__ = [
    "Affinity", "AffinityTerm", "AncestorTable", "Candidates", "MateChooser", "PairWeights",
    "YearlyMating", "YearlyOutcome", "ancestor_table", "eta_from_rate", "pair_term_scale",
    "rate_from_eta", "sample_matching",
]
