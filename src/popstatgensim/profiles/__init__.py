"""Simulation profiles: population profiles, ascertainment profiles, and their pairs.

A **population profile** is a named, versioned recipe for a population (given a size and a seed,
it builds a `Population`); an **ascertainment profile** is a named, versioned ascertainment
function (it writes a design in the stage language, `cohort.ascertainment`); a **simulation
profile** pairs one of each with the joint fit and the yield, so a cohort that matches a
well-used biobank is one call. Design: ``docs/architecture/profiles_design.md`` (D-0119);
authoring guide: ``docs/profiles/authoring.md``.

References always name their kind (D-0125): ``population:uk_1900_1970@3``,
``ascertainment:ukb_like@3``, ``simulation:ukb_like@3``, ``targets:ukb_family_counts@1``. The
accessors below imply the kind, so ``profiles.simulation("ukb_like")`` (the default version) and
``profiles.simulation("ukb_like@3")`` also work::

    from popstatgensim import profiles

    profiles.list()                                  # rows: kind, name, versions, default, status
    sim = profiles.simulation("ukb_like")            # default version
    sc = sim.cohort(20_000, seed=1)                  # population built, run, cohort drawn
    profiles.build_record(sc)                        # how: refs, digests, seeds, notes

    P = profiles.population("uk_1900_1970@3")
    pop = P.build(1_000_000, seed=1, traits=arch)    # a slot; run through its generations
    P2 = P.modify(family_moves=None)                 # a modified profile (+mods), overrides kept
    A = profiles.ascertainment("ukb_like@3")
    A.check(pop)                                     # compatibility: hard / soft findings
    sc = A.sample(pop, seed=2)                       # transported if pop is another population

The parts:

* `refs`: `Ref`, the kinds and statuses, `ProfileError`, `IncompatibleError`;
* `base`: the family base classes (`PopulationFamily`, `AscertainmentFamily`) and the profile
  classes (`PopulationProfile`, `AscertainmentProfile`, `SimulationProfile`), digests, integrity;
* `registry`: `Registry` (roots, defaults, listing, validation);
* `requirements`: the ``provides``/``requires`` vocabulary and the matcher (`Compatibility`);
* `targets`: `TargetSet`, `Target`, `register_statistic`;
* `build`: `BuildRecord`, `build_record`, `derive_seeds`, `size_from_yield`;
* `data`: `Dataset` (named data a profile refers to);
* `fit`: `FitRecord` (how a simulation profile was fitted), the fit driver `fit.fit`;
* `fit_tables`: markdown tables generated from fit records;
* `cards`: `statements` (the population, sampling and joint predicates of a profile, computed)
  and `card` (a markdown summary: parts, targets, fit, statements);
* `families`: the package's families (added by later work).

The module-level functions use the default registry (`registry()`, the package's own profiles);
`use_registry` swaps it, for profiles of one's own or for tests.
"""

from __future__ import annotations

import builtins
from contextlib import contextmanager

from .base import (AscertainmentFamily, AscertainmentProfile, PopulationFamily,
                   PopulationProfile, Profile, SimulationProfile)
from .build import BuildRecord, build_record, derive_seeds, size_from_yield
from .data import Dataset
from .fit import FitRecord
from .refs import KINDS, STATUSES, IncompatibleError, ProfileError, Ref
from .registry import Registry
from .requirements import Compatibility, Finding, match, observe, register_feature
from .targets import Target, TargetSet, register_statistic

__all__ = [
    "AscertainmentFamily", "AscertainmentProfile", "BuildRecord", "Compatibility", "Dataset",
    "Finding", "FitRecord", "IncompatibleError", "KINDS", "PopulationFamily", "PopulationProfile", "Profile",
    "ProfileError", "Ref", "Registry", "STATUSES", "SimulationProfile", "Target", "TargetSet",
    "ascertainment", "build_record", "card", "check", "derive_seeds", "fit_record", "get", "list", "match",
    "matched_null",
    "observe", "plain_null", "population", "register_feature", "register_statistic", "registry", "simulation",
    "size_from_yield", "statements", "targets", "use_registry",
]

_REGISTRY: Registry | None = None


def registry() -> Registry:
    """The default registry (the package's profiles), read on first use."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = Registry()
    return _REGISTRY


@contextmanager
def use_registry(reg: Registry):
    """Make ``reg`` the default registry inside a ``with`` block."""
    global _REGISTRY
    old, _REGISTRY = _REGISTRY, reg
    try:
        yield reg
    finally:
        _REGISTRY = old


def get(ref: str | Ref):
    """The profile or target set a kind-qualified reference names."""
    return registry().get(ref)


def population(ref: str | Ref, **params) -> PopulationProfile:
    """A population profile (``"uk_1900_1970@3"``, or a bare name for the default version);
    ``params`` change its parameters (`PopulationProfile.modify`)."""
    return registry().population(ref, **params)


def ascertainment(ref: str | Ref, **params) -> AscertainmentProfile:
    """An ascertainment profile; ``params`` fill its free parameters or override fixed ones."""
    return registry().ascertainment(ref, **params)


def simulation(ref: str | Ref) -> SimulationProfile:
    """A simulation profile."""
    return registry().simulation(ref)


def targets(ref: str | Ref) -> TargetSet:
    """A target set."""
    return registry().targets(ref)


def fit_record(ref: str | Ref) -> FitRecord | None:
    """The fit record of a simulation profile (`SimulationProfile.fit_record`), or None."""
    return simulation(ref).fit_record()


def list(kind: str | None = None, *, include_retired: bool = False) -> builtins.list[dict]:  # noqa: A001
    """One row per profile of the default registry (`Registry.list`)."""
    return registry().list(kind, include_retired=include_retired)


def check(pop, asc: str | Ref | AscertainmentProfile) -> Compatibility:
    """The compatibility of an ascertainment profile with a population (or a population
    profile)."""
    a = asc if isinstance(asc, AscertainmentProfile) else ascertainment(asc)
    return a.check(pop)


def matched_null(design, sample=None, **size):
    """The matched null of a design (D-0128): a uniform sample with the design's eligibility and
    size (`families.uniform.matched_null`)."""
    from .families.uniform import matched_null as f

    return f(design, sample, **size)


def plain_null(**kwargs):
    """The plain null: a uniform sample of the latest generations or a calendar window
    (`families.uniform.plain_null`)."""
    from .families.uniform import plain_null as f

    return f(**kwargs)


def statements(ref):
    """The statements of a profile, computed from its specification (`cards.statements`)."""
    from .cards import statements as f

    return f(ref)


def card(ref) -> str:
    """The card of a profile as markdown: parts, targets, fit and statements (`cards.card`)."""
    from .cards import card as f

    return f(ref)
