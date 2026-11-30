"""Shared builders for the mating tests: founder tables with trait values, and contexts."""

from __future__ import annotations

import numpy as np

from popstatgensim.core import Streams
from popstatgensim.mating import MatingContext
from popstatgensim.population import Individuals, Unions
from popstatgensim.traits import TraitValues


def founders(n: int, seed: int = 0, deme=0, traits=("y",), balanced: bool = True):
    """Founder table of ``n`` (sex exactly balanced, randomly placed) with N(0, 1) traits.

    Returns (individuals, unions, values). Trait values are standardized exactly.
    """
    rng = np.random.default_rng(seed)
    if balanced:
        sex = np.zeros(n, np.int8)
        sex[n // 2:] = 1
        sex = rng.permutation(sex)
    else:
        sex = rng.integers(0, 2, n).astype(np.int8)
    ind = Individuals()
    ind.append(sex=sex, mother=-1, father=-1, union=-1, deme=deme)
    values = TraitValues(ind)
    for t in traits:
        y = rng.normal(size=n)
        values.set_generation(t, None, 0, (y - y.mean()) / y.std())
    return ind, Unions(), values


def context(ind, values, seed=1, structure=None, unions=None) -> MatingContext:
    return MatingContext.from_tables(ind, Streams(seed), values=values, structure=structure,
                                     unions=unions)


def run_generations(mating, n, generations, seed=0, structure=None, deme=0, trait_fn=None):
    """Mate ``generations`` times; offspring trait ``y`` is drawn by ``trait_fn`` (default N(0,1)).

    Returns (individuals, unions, values, results).
    """
    ind, unions, values = founders(n, seed, deme=deme)
    rng = np.random.default_rng(seed + 1000)
    results = []
    for g in range(generations):
        ctx = MatingContext.from_tables(ind, Streams(seed), values=values, structure=structure,
                                        unions=unions)
        res = mating.pair(ctx)
        rows = res.append_to(ind, unions)
        k = rows.stop - rows.start
        y = rng.normal(size=k) if trait_fn is None else trait_fn(ind, values, rows, rng)
        values.set_generation("y", None, rows, y)
        results.append(res)
    return ind, unions, values, results
