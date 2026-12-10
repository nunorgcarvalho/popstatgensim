"""Sampling designs: who of a population is recruited into a cohort, by birth year.

How a sample is drawn is specified in the stage language of `cohort.ascertainment`
(`Ascertainment`); `sample_cohort` draws every design through its engine. A `SamplingDesign` is a
compact way to write the most common design, and compiles to one (`SamplingDesign.
to_ascertainment`): a filter stage ``eligible`` on the birth window, a stage ``base`` (the
sampling fraction under a ``log`` link, with a ``match`` term for ``year_quantiles``, or exactly
``n``), a referral stage ``relatives`` (``noisy_or`` on parents and children, and full siblings,
counting the base draw) and a referral stage ``mates`` (``noisy_or`` on mates, counting the base
draw and the relatives added). Draws use the engine's per-person random numbers, so a preset's
members under a given seed differ from those drawn before the stage language (same design, same
distribution).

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
  version until 2026-12-09; version 3's design is `cohort.ukb_like.UKBLikeDesign`), with UK Biobank's age-specific participation (``year_quantiles``); use
  `cohort.ukb_like_cohort` to get the population and this design together.

The sampled cohort's size is the fraction times the number eligible, so scale the population to
the cohort you want (10^4 sampled at 1% needs about 10^6 eligible).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from ..core.spec import Spec
from .ascertainment import (Ascertainment, AscertainmentResult, AtRisk, Base, Draw, Match,
                            RelativesIn, Stage, ascertain)

__all__ = ["SamplingDesign", "SampledCohort", "sample_cohort", "as_ascertainment", "DESIGNS"]

#: Preset designs by name (keyword arguments of `SamplingDesign`).
DESIGNS: dict[str, dict] = {
    "sparse_window": {"birth_window": (1940, 1969), "fraction": 0.01},
    "sparse_all_ages": {"birth_window": (1925, 1997), "fraction": 0.01},
    "dense": {"birth_window": (1925, 1997), "fraction": 0.2},
    # version 1, fitted in docs/architecture/ukb_like_cohort.md (cohort.ukb_like version=1)
    "ukb_like_families": {"birth_window": (1937, 1970), "fraction": 0.026, "enrich": 0.015,
                          "enrich_mates": 0.32},
    # version 2 (fitted; the default of cohort.ukb_like until 2026-12-09): age-specific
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
    enrich_twins : float
        Probability that the eligible co-twin of a recruited twin (`mating.Twins`) is added too,
        on top of being a full sibling (default 0; when positive, a ``twins`` term in the stage
        ``relatives``). UK Biobank's identical twins take part together more often than its
        full siblings.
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
        None: the same chance for every eligible birth year. The rate is solved on the
        eligible: a ``fraction`` that the target distribution cannot meet (a year would need more
        people than it has) is refused.
    """

    name: str = "custom"
    birth_window: tuple[int, int] | None = None
    fraction: float = 0.01
    n: int | None = None
    enrich: float = 0.0
    enrich_siblings: float | None = None
    enrich_parent_offspring: float | None = None
    enrich_twins: float = 0.0
    enrich_mates: float = 0.0
    year_quantiles: tuple[float, ...] | None = None

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if not self.enrich_twins:   # a design without the twin term keeps the dict it had
            del out["enrich_twins"]
        return out

    def validate(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1], got {self.fraction}")
        for name in ("enrich", "enrich_siblings", "enrich_parent_offspring", "enrich_twins",
                     "enrich_mates"):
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

    def to_ascertainment(self) -> Ascertainment:
        """This design in the stage language (see the module notes)."""
        stages = [Stage(name="eligible", at_risk=AtRisk(birth_year=self.birth_window
                                                        or (None, None)))]
        terms = (() if self.year_quantiles is None
                 else (Match(on="birth_year", quantiles=self.year_quantiles),))
        stages.append(Stage(name="base", at_risk=AtRisk(stage="eligible"), link="log",
                            base=None if self.n is not None else Base(rate=self.fraction),
                            terms=terms, draw=None if self.n is None else Draw(n=self.n)))
        e_fs = self.enrich if self.enrich_siblings is None else self.enrich_siblings
        e_po = (self.enrich if self.enrich_parent_offspring is None
                else self.enrich_parent_offspring)
        referrers = ["base"]
        if e_fs > 0 or e_po > 0 or self.enrich_twins > 0:
            relations = ("parent_offspring", "full_siblings")
            terms = (RelativesIn(relation="parent_offspring", prob=e_po),
                     RelativesIn(relation="full_siblings", prob=e_fs))
            if self.enrich_twins > 0:
                relations += ("twins",)
                terms += (RelativesIn(relation="twins", prob=self.enrich_twins),)
            stages.append(Stage(
                name="relatives", link="noisy_or",
                at_risk=AtRisk(stage="eligible", relative_of="base", relations=relations),
                terms=terms))
            referrers.append("relatives")
        if self.enrich_mates > 0:
            stages.append(Stage(
                name="mates", link="noisy_or",
                at_risk=AtRisk(stage="eligible", relative_of=tuple(referrers), relations="mates"),
                terms=(RelativesIn(relation="mates", prob=self.enrich_mates),)))
        return Ascertainment(name=self.name, stages=tuple(stages),
                             sample=tuple(s.name for s in stages[1:]))


@dataclass(frozen=True)
class SampledCohort:
    """A cohort recruited by a design (`sample_cohort`).

    Attributes
    ----------
    cohort : Cohort
        The recruited, in increasing global index.
    enriched : (n,) bool
        Members not included by the first stage of the design's ``sample`` (for a
        `SamplingDesign`: added as relatives of the recruited; False: recruited by the base
        draw).
    n_eligible : int
        Individuals at risk at the first stage of ``sample`` (for a `SamplingDesign`: eligible
        by birth year).
    design : SamplingDesign or Ascertainment
        As given.
    result : AscertainmentResult
        What each stage drew (the compiled design is ``result.design``).
    profile_build : dict or None
        The build record when drawn through an ascertainment or simulation profile
        (`profiles.build_record`); saved in the ascertainment record's ``info``.
    """

    cohort: object
    enriched: np.ndarray
    n_eligible: int
    design: object
    result: AscertainmentResult | None = None
    loaded_record: object = None
    profile_build: dict | None = None

    def ascertainment_record(self, *, person: bool = False):
        """The `AscertainmentRecord` of the draw, with the composition of the population (counts
        by sex, community and birth year). A cohort read by `load` returns the record it was
        saved with."""
        if self.result is None:
            if self.loaded_record is None:
                raise ValueError("this cohort has no draw to record")
            return self.loaded_record
        rec = self.result.to_record(self.cohort.pop, person=person)
        if self.profile_build is not None:
            rec.info["profile_build"] = self.profile_build
        return rec

    def card(self) -> str:
        """The ascertainment card (markdown): the design and its realized counts."""
        return self.ascertainment_record().card()

    def save(self, path, *, person: bool = False) -> None:
        """Save the cohort with its ascertainment record (``.npz``; `load` reads it back).
        ``person=True`` adds the population-sized arrays of the record."""
        self.ascertainment_record(person=person).save(path)

    @staticmethod
    def load(path, pop) -> "SampledCohort":
        """The sampled cohort saved by `save`, on the population it was drawn from."""
        from .ascertainment_record import AscertainmentRecord

        rec = AscertainmentRecord.load(path)
        design = rec.design
        n_e = int(next(s["at_risk"] for s in rec.info["stages"]
                       if s["name"] == design.sample[0]))
        cohort = rec.cohort(pop)
        cohort._ascertainment = rec
        return SampledCohort(cohort=cohort, enriched=rec.included_by != 0,
                             n_eligible=n_e, design=design, result=None, loaded_record=rec,
                             profile_build=rec.info.get("profile_build"))


def _year_weights(yob: np.ndarray, quantiles) -> np.ndarray:
    """Relative participation weights (mean 1 over ``yob``) that give the integer birth years
    ``yob`` the distribution with equally spaced ``quantiles`` (uniform between them): the
    factors of a ``match`` term on birth years, normalized."""
    qs = np.asarray(quantiles, dtype=float)
    years = np.arange(np.floor(qs[0]), np.ceil(qs[-1]))
    cdf = np.interp(np.append(years, years[-1] + 1), qs, np.linspace(0.0, 1.0, qs.size))
    target = np.diff(cdf)
    k = yob.astype(np.int64) - int(years[0])
    inside = (k >= 0) & (k < years.size)
    have = np.bincount(k[inside], minlength=years.size)[:years.size]
    dens = np.zeros(years.size)
    ok = have > 0
    dens[ok] = target[ok] / (have[ok] / yob.size)
    w = np.zeros(yob.size)
    w[inside] = dens[k[inside]]
    m = w.mean()
    if m <= 0:
        raise ValueError("no eligible birth year inside year_quantiles")
    return w / m


def as_ascertainment(design: Ascertainment | SamplingDesign | dict | str) -> Ascertainment:
    """A design in the stage language: an `Ascertainment` as is, a `SamplingDesign` (or its
    dict, or a preset name of `DESIGNS`) compiled, a dict with ``stages`` read as a design."""
    if isinstance(design, Ascertainment):
        return design
    if isinstance(design, str):
        design = SamplingDesign.preset(design)
    elif isinstance(design, dict):
        design = (Ascertainment.from_dict(design) if "stages" in design
                  else SamplingDesign.from_dict(design))
    return design if isinstance(design, Ascertainment) else design.to_ascertainment()


def sample_cohort(pop, design: Ascertainment | SamplingDesign | dict | str, *,
                  seed: int | None = None) -> SampledCohort:
    """Recruit a cohort from ``pop`` by ``design`` (an `Ascertainment`, a `SamplingDesign`, the
    dict of either, or a preset name), through the stage engine (`ascertainment.ascertain`).

    An ascertainment profile (`profiles.AscertainmentProfile`, or its kind-qualified reference
    ``"ascertainment:<name>@<version>"``) is drawn by its `sample`: compatibility checked and a
    build record kept.

    Draws come from the population's streams (or ``seed``), so they are reproducible. A
    `SamplingDesign` needs the population's birth years (`population.assign_birth_years`).
    """
    if isinstance(design, str) and design.startswith("ascertainment:"):
        from .. import profiles

        design = profiles.ascertainment(design)
    base = sys.modules.get("popstatgensim.profiles.base")   # loaded if a profile exists
    if base is not None and isinstance(design, base.AscertainmentProfile):
        return design.sample(pop, seed=seed)
    return _sample_design(pop, design, seed=seed)


def _sample_design(pop, design, *, seed: int | None = None) -> SampledCohort:
    """`sample_cohort` for a design that is not a profile."""
    if isinstance(design, str):
        design = SamplingDesign.preset(design)
    elif isinstance(design, dict) and "stages" not in design:
        design = SamplingDesign.from_dict(design)
    return _sampled(pop, design, ascertain(pop, as_ascertainment(design), seed=seed))


def _sampled(pop, design, res: AscertainmentResult) -> SampledCohort:
    from .cohort import Cohort

    first = res.design.sample[0]
    cohort = Cohort(pop, res.members)
    cohort._ascertainment = res
    return SampledCohort(cohort=cohort, enriched=res.included_by != 0,
                         n_eligible=int(res.at_risk[first].sum()), design=design, result=res)
