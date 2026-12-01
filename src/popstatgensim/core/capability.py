"""What the simulator can do at all (integration design, section 4.2).

``capabilities()`` is the one place that says which modeling features psgs has. An assumption
that no psgs simulation can violate is written as a predicate on a capability and reported as
``by_construction`` (:mod:`popstatgensim.checks.predicates`). When psgs gains a feature, its
capability flips here and the same predicate starts reading the spec instead.
"""

from __future__ import annotations

__all__ = ["capabilities"]

_CAPABILITIES = {
    # no de novo mutation model: every transmitted allele copies a parental allele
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


def capabilities() -> dict:
    """The simulator's capabilities, as a fresh dict (see the module notes).

    Keys: ``mutation``, ``overlapping_generations``, ``multiallelic``, ``values_change_after_birth``,
    ``meiotic_drive`` and ``founder_alleles_identical_by_descent`` (all False today), and
    ``ploidy`` (2).
    """
    return dict(_CAPABILITIES)
