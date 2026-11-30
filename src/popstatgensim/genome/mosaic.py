"""Mosaics: haplotypes as lists of founder segments (design section 4.5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lazy import kernels as _k
from .transmission import Transmission, _as_rows, _csr_take, _ro_view

__all__ = ["Mosaic", "compose"]


@dataclass(frozen=True)
class Mosaic:
    """Founder-segment representation of ``n_haps`` haplotypes (CSR layout).

    Attributes
    ----------
    offsets : (n_haps+1,) int64
        Haplotype ``h``'s segments are ``offsets[h]:offsets[h+1]`` (at least one each).
    left : (S,) uint32
        Segment start tick; a haplotype's first segment starts at 0, and starts are strictly
        increasing within a haplotype.
    founder : (S,) int32
        Founder haplotype id copied on ``[left[s], left[s+1])`` (the last segment of a
        haplotype runs to the end of the genome).

    Arrays are stored as read-only views. Construction checks shapes and dtypes only; call
    `validate` for the full invariants.
    """

    offsets: np.ndarray
    left: np.ndarray
    founder: np.ndarray

    def __post_init__(self) -> None:
        offsets = np.asarray(self.offsets)
        left = np.asarray(self.left)
        founder = np.asarray(self.founder)
        if offsets.ndim != 1 or left.ndim != 1 or founder.ndim != 1:
            raise ValueError("offsets, left and founder must be 1-D")
        if offsets.shape[0] < 1 or offsets[0] != 0 or offsets[-1] != left.shape[0]:
            raise ValueError("offsets must run from 0 to the number of segments")
        if left.shape[0] != founder.shape[0]:
            raise ValueError("left and founder must have the same length")
        if offsets.shape[0] > 1 and np.diff(offsets).min() < 1:
            raise ValueError("every haplotype needs at least one segment")
        set_ = object.__setattr__
        set_(self, "offsets", _ro_view(offsets.astype(np.int64, copy=False)))
        set_(self, "left", _ro_view(left.astype(np.uint32, copy=False)))
        set_(self, "founder", _ro_view(founder.astype(np.int32, copy=False)))

    @property
    def n_haps(self) -> int:
        """Number of haplotypes."""
        return int(self.offsets.shape[0] - 1)

    @property
    def n_segments(self) -> int:
        """Total number of segments ``S``."""
        return int(self.left.shape[0])

    @classmethod
    def identity(cls, n_founder_haps: int) -> "Mosaic":
        """Haplotype ``h`` copies founder haplotype ``h`` everywhere."""
        k = int(n_founder_haps)
        if k < 0:
            raise ValueError("n_founder_haps must be non-negative")
        return cls(np.arange(k + 1, dtype=np.int64), np.zeros(k, dtype=np.uint32),
                   np.arange(k, dtype=np.int32))

    def take(self, haps) -> "Mosaic":
        """The given haplotypes, in that order."""
        rows = _as_rows(haps, self.n_haps)
        off, left = _csr_take(self.offsets, self.left, rows)
        _, founder = _csr_take(self.offsets, self.founder, rows)
        return Mosaic(off, left, founder)

    def segments(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        """``(left, founder)`` of haplotype ``h``."""
        a, b = self.offsets[h], self.offsets[h + 1]
        return self.left[a:b], self.founder[a:b]

    def validate(self, total_ticks: int | None = None) -> None:
        """Raise ``ValueError`` unless every haplotype is a minimal cover of the axis.

        Checks: first segment at tick 0, starts strictly increasing (and below ``total_ticks``
        if given), no two adjacent segments with the same founder.
        """
        first = self.offsets[:-1]
        if np.any(self.left[first] != 0):
            raise ValueError("a haplotype's first segment does not start at tick 0")
        inner = np.ones(self.n_segments, dtype=bool)
        inner[first] = False            # segment s is compared with s-1 unless it starts a hap
        idx = np.flatnonzero(inner)
        if np.any(self.left[idx].astype(np.int64) <= self.left[idx - 1]):
            raise ValueError("segment starts are not strictly increasing")
        if np.any(self.founder[idx] == self.founder[idx - 1]):
            raise ValueError("adjacent segments copy the same founder (not minimal)")
        if total_ticks is not None and self.n_segments and self.left.max() >= total_ticks:
            raise ValueError("a segment starts beyond the end of the tick axis")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mosaic):
            return NotImplemented
        return (np.array_equal(self.offsets, other.offsets)
                and np.array_equal(self.left, other.left)
                and np.array_equal(self.founder, other.founder))


def concat(mosaics: list[Mosaic]) -> Mosaic:
    """Stack the haplotypes of several mosaics, in order."""
    if not mosaics:
        return Mosaic.identity(0)
    if len(mosaics) == 1:
        return mosaics[0]
    offs = [np.zeros(1, dtype=np.int64)]
    base = 0
    for m in mosaics:
        offs.append(m.offsets[1:] + base)
        base += m.n_segments
    return Mosaic(np.concatenate(offs), np.concatenate([m.left for m in mosaics]),
                  np.concatenate([m.founder for m in mosaics]))


def compose(parents: Mosaic, parent_of_gamete: np.ndarray, t: Transmission) -> Mosaic:
    """Mosaics of the gametes transmitted by ``parents`` under the records ``t``.

    Gamete ``q`` copies, from individual ``p = parent_of_gamete[q]`` (an index into
    ``parents``, whose haplotypes are rows ``2p`` and ``2p+1``), strand ``t.start[q]`` up to its
    first switch, then the other strand, and so on. Adjacent segments with the same founder are
    merged, so the result is minimal when ``parents`` is.

    Parameters
    ----------
    parents : Mosaic with an even number of haplotypes
    parent_of_gamete : (G,) int array
    t : Transmission with ``G`` gametes

    Returns
    -------
    Mosaic with ``G`` haplotypes.
    """
    if not isinstance(t, Transmission):
        raise TypeError("t must be a Transmission")
    if parents.n_haps % 2:
        raise ValueError("parents must hold two haplotypes per individual")
    pog = _as_rows(parent_of_gamete, parents.n_haps // 2)
    g = pog.shape[0]
    if g != t.n_gametes:
        raise ValueError("parent_of_gamete and t must have the same number of gametes")
    counts = np.empty(g, dtype=np.int64)
    if g:
        _k.compose_count(parents.offsets, parents.left, parents.founder, pog, t.start,
                         t.offsets, t.switches, counts)
    off = np.zeros(g + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    left = np.empty(int(off[-1]), dtype=np.uint32)
    founder = np.empty(int(off[-1]), dtype=np.int32)
    if g:
        _k.compose_fill(parents.offsets, parents.left, parents.founder, pog, t.start,
                        t.offsets, t.switches, off, left, founder)
    return Mosaic(off, left, founder)
