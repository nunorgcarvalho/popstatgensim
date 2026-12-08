"""Twin births: which children of a union are born together, and which pairs are identical.

A :class:`Twins` model, given to `Mating` as ``twins=``, turns some pairs of children of the same
union into twins after the offspring numbers are drawn, so the population's size and every
union's number of children stay as the offspring model made them. The children of each union
are taken in the order they were made; each child with a younger sibling of the same union still
unpaired starts a **twin birth** with probability ``mz + dz``, taking that sibling as its co-twin,
and the birth is **monozygotic** (identical) with probability ``mz / (mz + dz)``.

For an identical pair the population copies the first twin's two gametes to the second
(`GenomeStore.add_generation` with ``clone=``), so the two have one genome, and gives the second
the first's sex; the pair also gets one birth year when birth years are drawn during the run.
A fraternal pair is two ordinary full siblings born together (same birth year).

``mz`` and ``dz`` are chances per child that has an unpaired younger sibling of its union, not
per maternity: an only child, or the last child of a union, cannot start a twin birth, and a
child already taken as a co-twin does not start one. The realized share of maternities that are
twin births is therefore a little below ``mz + dz``; it is reported in the mating diagnostics
(``diagnostics["twins"]``), with the numbers of identical and fraternal pairs and the share of
children who are twins. Triplets are not made.

Draws come from their own stream, ``("twins", g)``, one uniform pair per child, so a population
without twins draws exactly what it drew before twins existed, and one with twins draws every
other stream unchanged.

Each child's co-twin is recorded as the individual attributes ``"co_twin"`` (the co-twin's global
index, -1 for none) and ``"twin_mz"`` (1 identical, 0 fraternal, -1 not a twin); both columns
exist only in a population that made twins (`twin_columns`).
"""

from __future__ import annotations

import numpy as np

from ..core.spec import Spec

__all__ = ["Twins", "CO_TWIN_ATTR", "TWIN_MZ_ATTR", "twin_columns"]

#: Individual attribute: the global index of the co-twin, -1 for none.
CO_TWIN_ATTR = "co_twin"
#: Individual attribute: 1 for an identical (monozygotic) twin, 0 fraternal, -1 not a twin.
TWIN_MZ_ATTR = "twin_mz"


class Twins(Spec):
    """Twin births per child that has an unpaired younger sibling of its union.

    Parameters
    ----------
    mz : float
        Chance that such a child starts an identical (monozygotic) twin birth.
    dz : float
        Chance that it starts a fraternal (dizygotic) twin birth. ``mz + dz`` must be at most 1.

    Examples
    --------
    >>> Twins(mz=0.004, dz=0.008)        # about 1.2% of maternities twin births, a third identical
    """

    mz: float = 0.0
    dz: float = 0.0

    def validate(self):
        for name, v in (("mz", self.mz), ("dz", self.dz)):
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"{name} must be a finite chance >= 0, got {v}")
        if self.mz + self.dz > 1:
            raise ValueError(f"mz + dz must be at most 1, got {self.mz + self.dz}")

    @property
    def rate(self) -> float:
        """``mz + dz``: the chance of a twin birth per child that can start one."""
        return float(self.mz + self.dz)

    def draw(self, union: np.ndarray, rng: np.random.Generator):
        """Pair children of the same union into twins.

        Parameters
        ----------
        union : (n,) int
            The union of each child of the generation, in the generation's order.
        rng : numpy.random.Generator
            Normally ``streams.get("twins", g)``; exactly two uniforms are drawn per child.

        Returns
        -------
        co_twin : (n,) int64
            Position (in the generation) of each child's co-twin, -1 for none.
        mz : (n,) int8
            1 identical, 0 fraternal, -1 not a twin.
        diagnostics : dict
            ``births`` (maternities), ``twin_births``, ``mz_pairs``, ``dz_pairs``,
            ``twin_birth_share`` (of maternities) and ``twin_share`` (of children).
        """
        union = np.asarray(union, dtype=np.int64)
        n = union.size
        u = rng.random(n)
        v = rng.random(n)
        co = np.full(n, -1, dtype=np.int64)
        kind = np.full(n, -1, dtype=np.int8)
        if n >= 2 and self.rate > 0:
            order = np.argsort(union, kind="stable")      # children of a union in birth order
            us = union[order]
            can = np.zeros(n, dtype=bool)
            can[:-1] = us[1:] == us[:-1]                   # a younger sibling of the union follows
            cand = can & (u[order] < self.rate)
            # consecutive candidates form runs; take every other one from each run's start, so a
            # child already taken as a co-twin never starts a birth of its own
            k = np.flatnonzero(cand)
            if k.size:
                new_run = np.ones(k.size, dtype=bool)
                new_run[1:] = k[1:] != k[:-1] + 1
                run_start = np.maximum.accumulate(np.where(new_run, np.arange(k.size), 0))
                first = k[((np.arange(k.size) - run_start) % 2) == 0]
                a, b = order[first], order[first + 1]
                co[a], co[b] = b, a
                is_mz = (v[a] * self.rate < self.mz).astype(np.int8)
                kind[a] = kind[b] = is_mz
        n_pairs = int((co >= 0).sum()) // 2
        n_mz = int((kind == 1).sum()) // 2
        births = n - n_pairs
        diag = {"births": int(births), "twin_births": n_pairs, "mz_pairs": n_mz,
                "dz_pairs": n_pairs - n_mz,
                "twin_birth_share": float(n_pairs / births) if births else 0.0,
                "twin_share": float(2 * n_pairs / n) if n else 0.0}
        return co, kind, diag


def twin_columns(individuals):
    """``(co_twin, twin_mz)`` arrays of an `Individuals` table (global indices), or None when the
    population made no twins."""
    attrs = individuals.attrs
    if CO_TWIN_ATTR not in attrs:
        return None
    return (np.asarray(attrs[CO_TWIN_ATTR], dtype=np.int64),
            np.asarray(attrs[TWIN_MZ_ATTR], dtype=np.int8))
