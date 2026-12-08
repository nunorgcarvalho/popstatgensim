"""Deprecated: the random numbers of the sampling code before the stage language.

Private and slated for removal. Nothing in the library calls it; it exists so that a test can
show that the stage engine, given the old order of random numbers (one per person at risk, in
index order, from the stream ``"sampling"`` with keys 0, 1, 2 for the base draw, the relatives
and the mates; ``("cohort:ascertain", n)`` for `Cohort.ascertain`), draws exactly the members
the old code drew. Use `sample_cohort` and `Cohort.ascertain`.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..core.rng import Streams
from .ascertainment import Ascertainment, Stage, Values, _FixedStreams, ascertain

_KEYS = {"stream": "sampling", "keys": {"base": 0, "relatives": 1, "mates": 2}}


def _warn() -> None:
    warnings.warn("the legacy sampling random numbers are deprecated and will be removed; "
                  "sample_cohort and Cohort.ascertain use per-person numbers",
                  DeprecationWarning, stacklevel=3)


def legacy_sample_cohort(pop, design, *, seed: int | None = None):
    """`sample_cohort` of a `SamplingDesign` (or preset name or dict) with the old numbers."""
    from .sampling import SamplingDesign, _sampled

    _warn()
    if isinstance(design, str):
        design = SamplingDesign.preset(design)
    elif not isinstance(design, SamplingDesign):
        design = SamplingDesign.from_dict(design)
    streams = Streams(seed) if seed is not None else pop.streams
    res = ascertain(pop, design.to_ascertainment(), streams=streams, _legacy=_KEYS)
    return _sampled(pop, design, res)


def legacy_cohort_ascertain(cohort, prob, rng=None, *, seed: int | None = None):
    """`Cohort.ascertain(prob)` with the old numbers."""
    from .cohort import Cohort

    _warn()
    p = prob(cohort) if callable(prob) else prob
    p = np.broadcast_to(np.asarray(p, dtype=np.float64), (cohort.n,))
    rng = cohort._rng(rng, seed, "cohort:ascertain", cohort.n)
    design = Ascertainment(name="ascertain", stages=(
        Stage(name="ascertain", link="identity", terms=(Values(values=p),)),))
    res = ascertain(cohort.pop, design, universe=cohort.idx, streams=_FixedStreams(rng),
                    _legacy={"stream": "cohort:ascertain", "keys": {}})
    return Cohort(cohort.pop, res.members)
