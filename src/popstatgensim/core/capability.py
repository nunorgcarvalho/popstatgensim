"""What the simulator can do at all (integration design, section 4.2).

``capabilities()`` is the one place that says which modeling features psgs has. An assumption
that no psgs simulation can violate is written as a predicate on a capability and reported as
``by_construction`` (:mod:`popstatgensim.checks.predicates`). When psgs gains a feature, its
capability flips here and the same predicate starts reading the spec instead.

A capability that a simulation turns on with a parameter is derived from that parameter when a
spec is given: ``mutation`` is True exactly when the spec's ``population.mutation_rate`` is
positive somewhere (de novo mutation, `Population(mutation_rate=...)`). At rate 0 (the default)
no mutation code runs, so No-mutation still holds by construction.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["capabilities"]

_CAPABILITIES = {
    # de novo mutation is off by default (mutation_rate 0): every transmitted allele copies a
    # parental allele; derived from the spec's mutation_rate when a spec is given
    "mutation": False,
    # every individual of generation t+1 has both parents in generation t
    "overlapping_generations": False,
    # alleles are 0/1
    "multiallelic": False,
    # individuals are diploid
    "ploidy": 2,
    # a trait value is evaluated once, at birth, and never updated
    "values_change_after_birth": False,
    # a gamete copies one of the parent's two strands per segment, with no transmission bias
    "meiotic_drive": False,
    # founder haplotypes carry distinct identifiers (no two founder alleles are IBD since the
    # founders, which are generation 0)
    "founder_alleles_identical_by_descent": False,
}


def _positive_rate(rate: Any) -> bool:
    """Whether a spec's mutation rate (None, a number or per-site numbers) is positive anywhere."""
    if rate is None:
        return False
    if isinstance(rate, (list, tuple)):
        return any(_positive_rate(r) for r in rate)
    try:
        return float(rate) > 0
    except (TypeError, ValueError):
        return True            # not a rate: do not claim the guarantee


def capabilities(spec: Mapping | None = None) -> dict:
    """The simulator's capabilities, as a fresh dict (see the module notes).

    Keys: ``mutation``, ``overlapping_generations``, ``multiallelic``, ``values_change_after_birth``,
    ``meiotic_drive`` and ``founder_alleles_identical_by_descent`` (all False without a spec), and
    ``ploidy`` (2).

    Parameters
    ----------
    spec : Mapping, optional
        A study spec (with ``population``) or a population spec. Capabilities a simulation turns
        on with a parameter are then read from it: ``mutation`` is True when
        ``population.mutation_rate`` is positive (at any site).
    """
    out = dict(_CAPABILITIES)
    if spec is not None:
        pop = spec.get("population", spec) if isinstance(spec, Mapping) else None
        if isinstance(pop, Mapping) and _positive_rate(pop.get("mutation_rate")):
            out["mutation"] = True
    return out
