"""Mate-pair histories: when each mate pair formed and when it separated.

The pedigree records only mate pairs that had offspring, and not when they were together. A
mating model that runs in calendar time (the yearly mechanism of the ``mating_model`` writeup)
can record each pair's spell; the outcome statistics that need it (parental separation,
re-mating, `popstatgensim.population.outcomes`) read it from here and report "not available"
when a population has none (the rounds-based `mating.Mating` records none).

The interface
-------------
A population carries its history as ``pop.mate_history``: a :class:`MatePairHistory`, or
``None`` (or no such attribute) when the mating model records none. One row is one **spell** of
one mate pair:

=============  =========  ===============================================================
column         dtype      meaning
=============  =========  ===============================================================
``female``     int64      global index of the female member
``male``       int64      global index of the male member
``formed``     float64    calendar year the pair formed (same scale as the individuals'
                          ``birth_year`` attribute)
``separated``  float64    calendar year the pair separated; ``NaN`` when it did not
                          separate while recorded (together until the record ends, or ended
                          by death if the model has death)
=============  =========  ===============================================================

Rows cover every pair the model formed, childless ones included, in any order. A pair that
separates and forms again has one row per spell. Years may be fractional. ``separated >=
formed`` where both are given. Build one with :class:`MatePairHistory` (it checks the columns),
join per-generation pieces with :meth:`MatePairHistory.concat`, and attach it with
``pop.mate_history = history``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MatePairHistory", "mate_history_of"]


@dataclass(frozen=True)
class MatePairHistory:
    """Spells of mate pairs (see the module notes for the columns)."""

    female: np.ndarray
    male: np.ndarray
    formed: np.ndarray
    separated: np.ndarray

    def __post_init__(self) -> None:
        f = np.ascontiguousarray(np.asarray(self.female, dtype=np.int64).ravel())
        m = np.ascontiguousarray(np.asarray(self.male, dtype=np.int64).ravel())
        a = np.ascontiguousarray(np.asarray(self.formed, dtype=np.float64).ravel())
        s = np.ascontiguousarray(np.asarray(self.separated, dtype=np.float64).ravel())
        if not (f.size == m.size == a.size == s.size):
            raise ValueError("female, male, formed and separated must have the same length")
        if f.size and (f.min() < 0 or m.min() < 0):
            raise ValueError("female and male are global indices (>= 0)")
        if np.isnan(a).any():
            raise ValueError("every spell needs its formation year")
        both = ~np.isnan(s)
        if np.any(s[both] < a[both]):
            raise ValueError("a pair cannot separate before it formed")
        for name, v in (("female", f), ("male", m), ("formed", a), ("separated", s)):
            v.flags.writeable = False
            object.__setattr__(self, name, v)

    @property
    def n(self) -> int:
        return int(self.female.size)

    def __len__(self) -> int:
        return self.n

    @classmethod
    def empty(cls) -> "MatePairHistory":
        z = np.zeros(0)
        return cls(z.astype(np.int64), z.astype(np.int64), z, z)

    @classmethod
    def concat(cls, parts) -> "MatePairHistory":
        """One history from several (for example one per generation); ``None`` parts are
        skipped."""
        parts = [p for p in parts if p is not None]
        if not parts:
            return cls.empty()
        return cls(*(np.concatenate([getattr(p, c) for p in parts])
                     for c in ("female", "male", "formed", "separated")))

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The four columns by name (as `Population.save` writes them)."""
        return {c: getattr(self, c) for c in ("female", "male", "formed", "separated")}

    def __repr__(self) -> str:
        return f"MatePairHistory(n={self.n})"

    def spell_of_birth(self, mother, father, birth_year) -> np.ndarray:
        """Row of the spell each birth belongs to, ``-1`` when the parents have no spell.

        The spell of the pair ``(mother, father)`` with the latest formation year at or before
        the birth; when every spell of the pair formed after the birth, its earliest spell.
        """
        mother = np.asarray(mother, dtype=np.int64)
        father = np.asarray(father, dtype=np.int64)
        birth = np.asarray(birth_year, dtype=np.float64)
        out = np.full(mother.size, -1, dtype=np.int64)
        if self.n == 0 or mother.size == 0:
            return out
        width = np.int64(max(int(self.male.max()), int(father.max(initial=0))) + 1)
        key = self.female * width + self.male
        order = np.lexsort((self.formed, key))                  # by pair, then formation year
        ks, fs = key[order], self.formed[order]
        ok = (mother >= 0) & (father >= 0)
        q = np.where(ok, mother * width + father, -1)
        lo = np.searchsorted(ks, q, "left")
        hi = np.searchsorted(ks, q, "right")
        rows = np.flatnonzero(ok & (hi > lo))
        if rows.size == 0:
            return out
        # merge spells and births by (pair, year), a spell before a birth of the same year, and
        # carry the position of the latest spell forward: a birth's is the latest spell of its
        # pair formed at or before it, if that spell belongs to the pair
        m = ks.size
        all_key = np.concatenate([ks, q[rows]])
        all_year = np.concatenate([fs, birth[rows]])
        kind = np.concatenate([np.zeros(m, np.int8), np.ones(rows.size, np.int8)])
        o = np.lexsort((kind, all_year, all_key))
        spell_pos = np.where(o < m, o, -1)
        last = np.maximum.accumulate(spell_pos)
        is_birth = o >= m
        b_rows = rows[o[is_birth] - m]
        cand = last[is_birth]
        good = (cand >= 0) & (ks[np.maximum(cand, 0)] == q[b_rows])
        pos = np.where(good, cand, lo[b_rows])                   # else the pair's earliest spell
        out[b_rows] = order[pos]
        return out


def mate_history_of(source) -> MatePairHistory | None:
    """The mate-pair history a population carries (``source.mate_history``), else ``None``."""
    h = getattr(source, "mate_history", None)
    if h is None:
        return None
    if not isinstance(h, MatePairHistory):
        raise TypeError(f"mate_history must be a MatePairHistory, got {type(h).__name__}")
    return h
