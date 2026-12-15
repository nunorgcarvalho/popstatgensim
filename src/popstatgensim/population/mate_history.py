"""Mate-pair histories: when each mate pair formed and separated.

A mating model that runs through years (`mating.YearlyMating`) records one row per **spell** of
a mate pair, childless pairs included; the population keeps them as ``pop.mate_history``
(None when the mating model records none). Births are linked to spells by the rule: a birth
belongs to its parents' latest spell formed at or before the birth year.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

__all__ = ["MatePairHistory"]


@dataclass(frozen=True)
class MatePairHistory:
    """One row per spell of a mate pair.

    Attributes
    ----------
    female, male : (u,) int64
        Global indices of the two mates.
    formed : (u,) float64
        Calendar year the pair formed (the scale of ``individuals.attrs["birth_year"]``).
    separated : (u,) float64
        Year the pair separated; NaN if it did not separate while recorded (still together at
        the end, or ended because a mate left the fertile window).
    """

    female: np.ndarray
    male: np.ndarray
    formed: np.ndarray
    separated: np.ndarray

    def __post_init__(self) -> None:
        cols = {}
        for name, dt in (("female", np.int64), ("male", np.int64), ("formed", np.float64),
                         ("separated", np.float64)):
            a = np.ascontiguousarray(getattr(self, name), dtype=dt)
            if a.ndim != 1:
                raise ValueError(f"{name} must be 1-d")
            a.flags.writeable = False
            cols[name] = a
            object.__setattr__(self, name, a)
        n = cols["female"].size
        if any(a.size != n for a in cols.values()):
            raise ValueError("female, male, formed and separated must have equal lengths")
        if np.isnan(cols["formed"]).any():
            raise ValueError("formed must not be NaN")
        sep = cols["separated"]
        ok = ~np.isnan(sep)
        if (sep[ok] < cols["formed"][ok]).any():
            raise ValueError("separated must be >= formed")

    @property
    def n(self) -> int:
        return int(self.female.size)

    def __len__(self) -> int:
        return self.n

    @classmethod
    def empty(cls) -> "MatePairHistory":
        z = np.zeros(0)
        return cls(np.zeros(0, np.int64), np.zeros(0, np.int64), z, z)

    @classmethod
    def concat(cls, parts: Iterable["MatePairHistory | None"]) -> "MatePairHistory":
        parts = [p for p in parts if p is not None]
        if not parts:
            return cls.empty()
        return cls(*(np.concatenate([getattr(p, c) for p in parts])
                     for c in ("female", "male", "formed", "separated")))

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {c: getattr(self, c) for c in ("female", "male", "formed", "separated")}

    def __repr__(self) -> str:
        return f"MatePairHistory(n={self.n})"
