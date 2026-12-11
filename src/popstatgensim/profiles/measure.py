"""Measurements recorded with a profile version: the hand-off ratio (D-0142, D-0152).

A version's ``measured`` block holds numbers measured on it that other parts of the package read,
for example::

    measured:
      handoff_ratio: {value: 0.82, method: one_generation_exact, ...}

``measured`` is metadata, like ``provenance``: it is not part of the digest, so a released version
can gain a measurement without becoming a new version.

**The hand-off ratio** is the short time scale's effective size over its census size, ``Ne / N``.
The long time scale's size just above the hand-off must be the short time scale's effective size
(D-0142), so founders from a coalescent history take ``handoff_size = handoff_ratio * N``. It
depends on the mating model (numbers of mates and offspring, twins), so it is measured per
profile version and stored with it (D-0152), not set as a constant. `handoff_ratio` measures it:
the population is built with a token genome and run, and in each generation ``g`` the chance that
two distinct genes copy the same parental gene is counted exactly from every parent's number of
children (a parent passes one gene to each child; two children copy the same one with
probability 1/2, monozygotic co-twins with probability 1). ``Ne_g = 1 / (2 rate_g)``. The value
is the median of ``Ne_g / N_g`` over the generations, rounded to two decimals. Stage 1b
(``validation/deep_time/stage1b_fit.md`` section 1) found it flat across generations and cohort
sizes, and equal to the rate of lineages traced back through the pedigree with its geography.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["pedigree_ne", "handoff_ratio", "KEEPS_HANDOFF_RATIO"]

#: Population parameters that leave the per-generation mating law alone: the founders'
#: genotypes, meioses, a move after the children are born, and the number of generations run
#: (``Ne / N`` is flat across generations; stage 1b measured it over 50). A version modified only
#: in these keeps its measured ratio.
KEEPS_HANDOFF_RATIO = frozenset({"founders", "coalescent", "interference_nu", "later_move",
                                 "generations"})


def pedigree_ne(pedigree) -> list[dict[str, Any]]:
    """Per generation ``g >= 1`` of ``pedigree``: ``N`` (its size), the exact one-generation
    coalescence rate of two distinct genes, ``Ne = 1 / (2 rate)`` and ``Ne / N`` (module notes).
    Aggregates only."""
    gen = np.asarray(pedigree.generation)
    mo = np.asarray(pedigree.mother, dtype=np.int64)
    fa = np.asarray(pedigree.father, dtype=np.int64)
    alias = np.arange(gen.size, dtype=np.int64)
    if getattr(pedigree, "mz_alias", None) is not None:
        alias = np.asarray(pedigree.mz_alias, dtype=np.int64)
    out = []
    for g in range(1, int(gen.max()) + 1):
        kids = np.flatnonzero(gen == g)
        n = int(kids.size)
        if n < 2:
            continue
        km = np.bincount(mo[kids] - mo[kids].min())
        kf = np.bincount(fa[kids] - fa[kids].min())
        same_parent = float((km * (km - 1.0)).sum() + (kf * (kf - 1.0)).sum())
        twins = int((alias[kids] != kids).sum())         # MZ pairs whose later member is here
        pairs = same_parent / 2.0 + 2.0 * twins          # ordered gene pairs copying one gene
        rate = pairs / ((2.0 * n) * (2.0 * n - 1.0))
        ne = 1.0 / (2.0 * rate) if rate > 0 else float("inf")
        out.append({"generation": g, "N": n, "rate": rate, "Ne": ne, "Ne_over_N": ne / n})
    return out


def handoff_ratio(profile, *, n_per_generation: int | None = None, n_cohort: int | None = None,
                  generations: int | None = None, seed: int = 1) -> dict[str, Any]:
    """Measure the hand-off ratio of a population or simulation profile (module notes).

    Parameters
    ----------
    profile : PopulationProfile, SimulationProfile or str
        The version measured (a reference such as ``"simulation:ukb_like@5"``).
    n_per_generation, n_cohort : int
        The size: per generation, or (simulation profiles) a cohort size through the yield.
        Default: a 5,000 cohort for a simulation profile, 20,000 per generation otherwise.
    generations : int, optional
        Generations run (default: the version's ``generations``, else 10).
    seed : int

    Returns a dict for the version's ``measured.handoff_ratio``: ``value`` (the median of
    ``Ne / N``, two decimals), ``median``, ``min``, ``max``, ``n_per_generation``,
    ``generations``, ``seed``, ``method`` and ``per_generation`` (the rows of `pedigree_ne`).
    """
    from ..genome.map import GenomeMap
    from . import population as _population, simulation as _simulation
    from .base import SimulationProfile

    if isinstance(profile, str):
        profile = (_simulation(profile) if profile.startswith("simulation:")
                   else _population(profile))
    pp = profile.population_profile if isinstance(profile, SimulationProfile) else profile
    if n_per_generation is None:
        if isinstance(profile, SimulationProfile):
            n_per_generation = profile.population_size(5000 if n_cohort is None else n_cohort)
        else:
            n_per_generation = 20_000
    elif n_cohort is not None:
        raise ValueError("give n_per_generation or n_cohort, not both")
    fam = pp.family
    G = int(generations if generations is not None else getattr(fam, "generations", 10))
    slots = {}
    if "genome" in pp.slots:
        slots["genome"] = GenomeMap.human_like(200)       # the genealogy does not read the genome
    if "storage_options" in pp.slots:
        slots["storage_options"] = {"lazy_founders": True}
    if getattr(fam, "founders", None) == "coalescent":
        pp = pp.modify(founders="independent", coalescent=None)
    pop = pp.build(int(n_per_generation), seed=seed, run=False, **slots)
    pop.run(G)
    rows = pedigree_ne(pop.pedigree)
    r = np.array([x["Ne_over_N"] for x in rows])
    med = float(np.median(r))
    return {"value": round(med, 2), "median": med, "min": float(r.min()), "max": float(r.max()),
            "n_per_generation": int(n_per_generation), "generations": G, "seed": int(seed),
            "method": "one_generation_exact", "profile": pp.label, "per_generation": rows}
