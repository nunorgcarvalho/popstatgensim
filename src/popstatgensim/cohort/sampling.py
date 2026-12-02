"""Sampling designs: who of a population is recruited into a cohort, by birth year.

A `SamplingDesign` recruits from the individuals born in a window of years (the recruitment
window of a biobank: UK Biobank recruited people born 1937-1970), each independently with a
sampling fraction, and optionally adds first-degree relatives (parents, children and full
siblings) of the recruited, as family-based recruitment does. It needs birth years
(`popstatgensim.population.assign_birth_years`); the window is on the year of birth as
released, ``floor(birth_year)``, inclusive at both ends.

Presets (calendar years assume the default `BirthYearModel`, whose latest generation is born
around 1985, so the generation before is born around 1955 and the one before that around 1925):

* ``sparse_window``: a 30-year window, 1940-1969, sampling fraction 1% (like UK Biobank: mostly
  one generation, so few parent-offspring pairs and many siblings and cousins);
* ``sparse_all_ages``: everyone aged 18 to 90 in 2015 (born 1925-1997), 1%;
* ``dense``: the same ages, 20% (like a founder biobank; pair it with a small population).

The sampled cohort's size is the fraction times the number eligible, so scale the population to
the cohort you want (10^4 sampled at 1% needs about 10^6 eligible).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.errors import MissingDataError
from ..core.rng import Streams
from ..core.spec import Spec

__all__ = ["SamplingDesign", "SampledCohort", "sample_cohort", "DESIGNS"]

#: Preset designs by name (keyword arguments of `SamplingDesign`).
DESIGNS: dict[str, dict] = {
    "sparse_window": {"birth_window": (1940, 1969), "fraction": 0.01},
    "sparse_all_ages": {"birth_window": (1925, 1997), "fraction": 0.01},
    "dense": {"birth_window": (1925, 1997), "fraction": 0.2},
}


class SamplingDesign(Spec):
    """How a cohort is recruited from a population (see the module notes).

    Parameters
    ----------
    name : str
        A label (the preset's name for presets).
    birth_window : (int, int) or None
        First and last year of birth eligible (inclusive; None: everyone with a birth year).
    fraction : float
        Probability that each eligible individual is recruited.
    n : int, optional
        Recruit exactly ``n`` eligible individuals at random instead of a fraction.
    enrich : float
        Probability that each eligible first-degree relative (parent, child, full sibling) of a
        recruited individual is added too, independently per recruited relative (one round:
        the added do not recruit further).
    """

    name: str = "custom"
    birth_window: tuple[int, int] | None = None
    fraction: float = 0.01
    n: int | None = None
    enrich: float = 0.0

    def validate(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {self.fraction}")
        if not 0.0 <= self.enrich <= 1.0:
            raise ValueError(f"enrich must be in [0, 1], got {self.enrich}")
        if self.n is not None and self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        if self.birth_window is not None and self.birth_window[0] > self.birth_window[1]:
            raise ValueError(f"birth_window must be (first, last), got {self.birth_window}")

    @classmethod
    def preset(cls, name: str, **overrides) -> "SamplingDesign":
        """The preset ``name`` (`DESIGNS`), with any field overridden."""
        if name not in DESIGNS:
            raise KeyError(f"no sampling design {name!r}; presets: {sorted(DESIGNS)}")
        return cls(**{"name": name, **DESIGNS[name], **overrides})

    @classmethod
    def sparse_window(cls, **overrides) -> "SamplingDesign":
        return cls.preset("sparse_window", **overrides)

    @classmethod
    def sparse_all_ages(cls, **overrides) -> "SamplingDesign":
        return cls.preset("sparse_all_ages", **overrides)

    @classmethod
    def dense(cls, **overrides) -> "SamplingDesign":
        return cls.preset("dense", **overrides)


@dataclass(frozen=True)
class SampledCohort:
    """A cohort recruited by a design (`sample_cohort`).

    Attributes
    ----------
    cohort : Cohort
        The recruited, in increasing global index.
    enriched : (n,) bool
        Members added as relatives of the recruited (False: recruited by the base draw).
    n_eligible : int
        Individuals eligible by birth year.
    design : SamplingDesign
    """

    cohort: object
    enriched: np.ndarray
    n_eligible: int
    design: SamplingDesign


def _first_degree_hits(ind, members: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """(n,) int64: for every individual, how many members are its parent, child or full
    sibling (0 outside ``eligible``)."""
    n = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    is_m = np.zeros(n, dtype=bool)
    is_m[members] = True
    hits = np.zeros(n, dtype=np.int64)
    # parents of members
    for par in (mo[members], fa[members]):
        par = par[par >= 0]
        hits += np.bincount(par, minlength=n)
    # children of members
    child = np.flatnonzero((mo >= 0) & (fa >= 0))
    hits[child] += is_m[mo[child]].astype(np.int64) + is_m[fa[child]].astype(np.int64)
    # full siblings of members (same couple)
    key = mo[child] * np.int64(n) + fa[child]
    keys, inv = np.unique(key, return_inverse=True)
    per = np.bincount(inv, weights=is_m[child], minlength=keys.size).astype(np.int64)
    hits[child] += per[inv] - is_m[child]
    hits[~eligible] = 0
    hits[members] = 0
    return hits


def sample_cohort(pop, design: SamplingDesign | dict | str, *, seed: int | None = None
                  ) -> SampledCohort:
    """Recruit a cohort from ``pop`` by ``design`` (a `SamplingDesign`, its dict, or a preset
    name).

    Draws come from the population's stream ``"sampling"`` (or ``seed``), so they are
    reproducible. Needs the population's birth years (`population.assign_birth_years`).
    """
    from .cohort import Cohort

    if isinstance(design, str):
        design = SamplingDesign.preset(design)
    elif not isinstance(design, SamplingDesign):
        design = SamplingDesign.from_dict(design)
    ind = pop.individuals
    attrs = ind.attrs
    if "birth_year" not in attrs:
        raise MissingDataError("sampling designs need birth years: call "
                               "popstatgensim.population.assign_birth_years(pop) first")
    year = np.asarray(attrs["birth_year"])
    known = np.isfinite(year)
    eligible = known.copy()
    if design.birth_window is not None:
        yob = np.floor(np.where(known, year, 0.0))
        eligible &= (yob >= design.birth_window[0]) & (yob <= design.birth_window[1])
    pool = np.flatnonzero(eligible)
    streams = Streams(seed) if seed is not None else pop.streams
    rng = streams.get("sampling", 0)
    if design.n is not None:
        if design.n > pool.size:
            raise ValueError(f"cannot recruit {design.n} of {pool.size} eligible individuals")
        base = np.sort(rng.choice(pool, size=design.n, replace=False))
    else:
        base = pool[rng.random(pool.size) < design.fraction]
    added = np.zeros(0, dtype=np.int64)
    if design.enrich > 0 and base.size:
        hits = _first_degree_hits(ind, base, eligible)
        cand = np.flatnonzero(hits)
        p = 1.0 - (1.0 - design.enrich) ** hits[cand]
        added = cand[streams.get("sampling", 1).random(cand.size) < p]
    members = np.union1d(base, added)
    enriched = np.isin(members, added)
    return SampledCohort(cohort=Cohort(pop, members), enriched=enriched,
                         n_eligible=int(pool.size), design=design)
