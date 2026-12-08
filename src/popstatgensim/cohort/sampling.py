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
* ``dense``: the same ages, 20% (like a founder biobank; pair it with a small population);
* ``ukb_like_families``: UK Biobank's window (born 1937-1970) with a base fraction and enrichment
  of siblings, parents and children, and partners fitted to UK Biobank's family structure. The fit
  holds for the population of `cohort.ukb_like` version 1 (its mating and birth years), the
  design of ``ukb_like_cohort(version=1)``.
* ``ukb_like_families_v2``: the same knobs refitted for `cohort.ukb_like` version 2 (the default
  version), with UK Biobank's age-specific participation (``year_quantiles``); use
  `cohort.ukb_like_cohort` to get the population and this design together.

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
    # version 1, fitted in docs/architecture/ukb_like_cohort.md (cohort.ukb_like version=1)
    "ukb_like_families": {"birth_window": (1937, 1970), "fraction": 0.026, "enrich": 0.015,
                          "enrich_mates": 0.32},
    # version 2 (fitted; the default of cohort.ukb_like): age-specific
    # participation (UK Biobank's birth-year deciles, mating.presets.UKB_BIRTH_YEAR_DECILES)
    "ukb_like_families_v2": {"birth_window": (1937, 1970), "fraction": 0.0254,
                             "enrich_siblings": 0.0054, "enrich_parent_offspring": 0.016,
                             "enrich_mates": 0.29,
                             "year_quantiles": (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956,
                                                1960, 1964, 1971)},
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
    enrich_siblings, enrich_parent_offspring : float, optional
        The same probability for full siblings only, and for parents and children only
        (default None: ``enrich``). Family-based recruitment differs by relationship: siblings
        of one generation are recruited together more readily than parents and children.
    enrich_mates : float
        Probability that each eligible mate (a partner in any union, with or without
        offspring) of a member, recruited or added as a relative, is added too (a second
        round after the relatives; default 0). Spouses who take part together are what make
        both parents of a member genotyped.
    year_quantiles : tuple of float, optional
        Age-specific participation: equally spaced quantiles (first and last included, e.g. the
        deciles 0, 0.1, ..., 1 as 11 years) of the birth years the base draw should have. Each
        eligible individual's chance is then proportional to the target density of its birth
        year (uniform between quantiles) over the population's density of eligible births in
        that year, scaled so that the expected base draw is still ``fraction`` of the eligible
        (or ``n``). Relatives added by enrichment shift the cohort's years slightly. Default
        None: the same chance for every eligible birth year.
    """

    name: str = "custom"
    birth_window: tuple[int, int] | None = None
    fraction: float = 0.01
    n: int | None = None
    enrich: float = 0.0
    enrich_siblings: float | None = None
    enrich_parent_offspring: float | None = None
    enrich_mates: float = 0.0
    year_quantiles: tuple[float, ...] | None = None

    def validate(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {self.fraction}")
        for name in ("enrich", "enrich_siblings", "enrich_parent_offspring", "enrich_mates"):
            v = getattr(self, name)
            if v is not None and not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if self.n is not None and self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        if self.birth_window is not None and self.birth_window[0] > self.birth_window[1]:
            raise ValueError(f"birth_window must be (first, last), got {self.birth_window}")
        if self.year_quantiles is not None:
            yq = np.asarray(self.year_quantiles, dtype=float)
            if yq.ndim != 1 or yq.size < 2 or np.any(np.diff(yq) <= 0):
                raise ValueError("year_quantiles must be at least two increasing years")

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

    @classmethod
    def ukb_like_families(cls, **overrides) -> "SamplingDesign":
        return cls.preset("ukb_like_families", **overrides)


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


def _year_weights(yob: np.ndarray, quantiles) -> np.ndarray:
    """Relative participation weights (mean 1 over ``yob``) that give the integer birth years
    ``yob`` the distribution with equally spaced ``quantiles`` (uniform between them)."""
    qs = np.asarray(quantiles, dtype=float)
    years = np.arange(np.floor(qs[0]), np.ceil(qs[-1]))
    # target mass of [y, y + 1): the piecewise-linear quantile function's CDF
    cdf = np.interp(np.append(years, years[-1] + 1), qs, np.linspace(0.0, 1.0, qs.size))
    target = np.diff(cdf)
    yi = yob.astype(np.int64)
    lo = int(years[0])
    have = np.bincount(np.clip(yi - lo, 0, years.size), minlength=years.size + 1)[:years.size]
    dens = np.zeros(years.size)
    ok = have > 0
    dens[ok] = target[ok] / (have[ok] / yob.size)
    k = yi - lo
    inside = (k >= 0) & (k < years.size)
    w = np.zeros(yob.size)
    w[inside] = dens[k[inside]]
    m = w.mean()
    if m <= 0:
        raise ValueError("no eligible birth year inside year_quantiles")
    return w / m


def _first_degree_hits(ind, members: np.ndarray, eligible: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Two (n,) int64 arrays: for every individual, how many members are its parent or child,
    and how many are its full sibling (0 outside ``eligible`` and for members)."""
    n = ind.n
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    is_m = np.zeros(n, dtype=bool)
    is_m[members] = True
    po = np.zeros(n, dtype=np.int64)
    # parents of members
    for par in (mo[members], fa[members]):
        par = par[par >= 0]
        po += np.bincount(par, minlength=n)
    # children of members
    child = np.flatnonzero((mo >= 0) & (fa >= 0))
    po[child] += is_m[mo[child]].astype(np.int64) + is_m[fa[child]].astype(np.int64)
    # full siblings of members (same couple)
    fs = np.zeros(n, dtype=np.int64)
    key = mo[child] * np.int64(n) + fa[child]
    keys, inv = np.unique(key, return_inverse=True)
    per = np.bincount(inv, weights=is_m[child], minlength=keys.size).astype(np.int64)
    fs[child] += per[inv] - is_m[child]
    for h in (po, fs):
        h[~eligible] = 0
        h[members] = 0
    return po, fs


def _mate_hits(unions, members: np.ndarray, eligible: np.ndarray, n: int) -> np.ndarray:
    """(n,) int64: for every individual, how many members are its mates (0 outside
    ``eligible`` and for members)."""
    um, uf = np.asarray(unions.mother), np.asarray(unions.father)
    is_m = np.zeros(n, dtype=bool)
    is_m[members] = True
    hits = (np.bincount(um, weights=is_m[uf], minlength=n)
            + np.bincount(uf, weights=is_m[um], minlength=n)).astype(np.int64)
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
    w = (None if design.year_quantiles is None
         else _year_weights(np.floor(year[pool]), design.year_quantiles))
    if design.n is not None:
        if design.n > pool.size:
            raise ValueError(f"cannot recruit {design.n} of {pool.size} eligible individuals")
        p = None if w is None else w / w.sum()
        base = np.sort(rng.choice(pool, size=design.n, replace=False, p=p))
    else:
        p = design.fraction if w is None else np.minimum(1.0, design.fraction * w)
        base = pool[rng.random(pool.size) < p]
    added = np.zeros(0, dtype=np.int64)
    e_fs = design.enrich if design.enrich_siblings is None else design.enrich_siblings
    e_po = (design.enrich if design.enrich_parent_offspring is None
            else design.enrich_parent_offspring)
    if (e_fs > 0 or e_po > 0) and base.size:
        h_po, h_fs = _first_degree_hits(ind, base, eligible)
        cand = np.flatnonzero(h_po + h_fs)
        p = 1.0 - (1.0 - e_po) ** h_po[cand] * (1.0 - e_fs) ** h_fs[cand]
        added = cand[streams.get("sampling", 1).random(cand.size) < p]
    if design.enrich_mates > 0 and base.size:
        so_far = np.union1d(base, added)
        hits = _mate_hits(pop.unions, so_far, eligible, ind.n)
        cand = np.flatnonzero(hits)
        p = 1.0 - (1.0 - design.enrich_mates) ** hits[cand]
        added = np.union1d(added, cand[streams.get("sampling", 2).random(cand.size) < p])
    members = np.union1d(base, added)
    enriched = np.isin(members, added)
    return SampledCohort(cohort=Cohort(pop, members), enriched=enriched,
                         n_eligible=int(pool.size), design=design)
