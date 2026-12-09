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

    flip_offsets, flip_sites : (n_haps+1,) int64 and (F,) uint32, or None
        Mutated sites (`genome.mutation`): haplotype ``h`` carries the other allele than its
        founder segment at sites ``flip_sites[flip_offsets[h]:flip_offsets[h+1]]`` (strictly
        increasing). None (the default, and always without mutation) means no flips. Flips
        change alleles only: segments, origins and IBD are those of the founder segments.

    Arrays are stored as read-only views. Construction checks shapes and dtypes only; call
    `validate` for the full invariants.
    """

    offsets: np.ndarray
    left: np.ndarray
    founder: np.ndarray
    flip_offsets: np.ndarray | None = None
    flip_sites: np.ndarray | None = None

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
        if (self.flip_offsets is None) != (self.flip_sites is None):
            raise ValueError("flip_offsets and flip_sites go together")
        if self.flip_offsets is not None:
            fo = np.asarray(self.flip_offsets)
            fs = np.asarray(self.flip_sites)
            if fo.ndim != 1 or fs.ndim != 1:
                raise ValueError("flip_offsets and flip_sites must be 1-D")
            if fo.shape[0] != offsets.shape[0] or fo[0] != 0 or fo[-1] != fs.shape[0]:
                raise ValueError("flip_offsets must have one entry per haplotype plus one and "
                                 "run from 0 to the number of flips")
            set_(self, "flip_offsets", _ro_view(fo.astype(np.int64, copy=False)))
            set_(self, "flip_sites", _ro_view(fs.astype(np.uint32, copy=False)))

    @property
    def n_haps(self) -> int:
        """Number of haplotypes."""
        return int(self.offsets.shape[0] - 1)

    @property
    def n_segments(self) -> int:
        """Total number of segments ``S``."""
        return int(self.left.shape[0])

    @property
    def has_flips(self) -> bool:
        """Whether any haplotype carries a mutated site."""
        return self.flip_sites is not None and self.flip_sites.shape[0] > 0

    @property
    def n_flips(self) -> int:
        """Total number of mutated sites over all haplotypes."""
        return 0 if self.flip_sites is None else int(self.flip_sites.shape[0])

    def flips(self, h: int) -> np.ndarray:
        """Mutated sites of haplotype ``h`` (empty without flips)."""
        if self.flip_offsets is None:
            return np.zeros(0, dtype=np.uint32)
        return self.flip_sites[self.flip_offsets[h]:self.flip_offsets[h + 1]]

    def _flip_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """``(flip_offsets, flip_sites)``, all-empty when the mosaic has none."""
        if self.flip_offsets is None:
            return np.zeros(self.n_haps + 1, dtype=np.int64), np.zeros(0, dtype=np.uint32)
        return self.flip_offsets, self.flip_sites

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
        if self.flip_offsets is None:
            return Mosaic(off, left, founder)
        f_off, f_sites = _csr_take(self.flip_offsets, self.flip_sites, rows)
        return Mosaic(off, left, founder, f_off, f_sites)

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
        if self.n_flips:
            fo, fs = self.flip_offsets, self.flip_sites
            first = np.zeros(fs.shape[0], dtype=bool)
            first[fo[:-1][np.diff(fo) > 0]] = True
            idx = np.flatnonzero(~first)
            if np.any(fs[idx].astype(np.int64) <= fs[idx - 1]):
                raise ValueError("flipped sites are not strictly increasing within a haplotype")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mosaic):
            return NotImplemented
        if not (np.array_equal(self.offsets, other.offsets)
                and np.array_equal(self.left, other.left)
                and np.array_equal(self.founder, other.founder)):
            return False
        if self.n_flips == 0 and other.n_flips == 0:
            return True
        return all(np.array_equal(a, b) for a, b in zip(self._flip_arrays(), other._flip_arrays()))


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
    offsets = np.concatenate(offs)
    left = np.concatenate([m.left for m in mosaics])
    founder = np.concatenate([m.founder for m in mosaics])
    if all(m.flip_offsets is None for m in mosaics):
        return Mosaic(offsets, left, founder)
    f_offs = [np.zeros(1, dtype=np.int64)]
    base = 0
    f_sites = []
    for m in mosaics:
        fo, fs = m._flip_arrays()
        f_offs.append(fo[1:] + base)
        f_sites.append(fs)
        base += fs.shape[0]
    return Mosaic(offsets, left, founder, np.concatenate(f_offs), np.concatenate(f_sites))


def compose(parents: Mosaic, parent_of_gamete: np.ndarray, t: Transmission,
            mutations=None, site_ticks: np.ndarray | None = None) -> Mosaic:
    """Mosaics of the gametes transmitted by ``parents`` under the records ``t``.

    Gamete ``q`` copies, from individual ``p = parent_of_gamete[q]`` (an index into
    ``parents``, whose haplotypes are rows ``2p`` and ``2p+1``), strand ``t.start[q]`` up to its
    first switch, then the other strand, and so on. Adjacent segments with the same founder are
    merged, so the result is minimal when ``parents`` is.

    Flips (mutated sites) are carried with the strand copied at each site, and the gamete's own
    de novo ``mutations`` flip those sites once more. Without flips in ``parents`` and without
    ``mutations`` the result has no flips (and nothing more is computed).

    Parameters
    ----------
    parents : Mosaic with an even number of haplotypes
    parent_of_gamete : (G,) int array
    t : Transmission with ``G`` gametes
    mutations : `genome.mutation.Mutations` with ``G`` gametes, optional
    site_ticks : (M,) uint32, the map's site ticks
        Needed when ``parents`` has flips or ``mutations`` is given.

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
    if parents.flip_offsets is None and mutations is None:
        return Mosaic(off, left, founder)
    if site_ticks is None:
        raise ValueError("composing flips or mutations needs site_ticks")
    if mutations is None:
        m_off, m_sites = np.zeros(g + 1, dtype=np.int64), np.zeros(0, dtype=np.uint32)
    else:
        if mutations.n_gametes != g:
            raise ValueError("mutations and t must have the same number of gametes")
        m_off, m_sites = mutations.offsets, mutations.sites
    pf_off, pf_sites = parents._flip_arrays()
    f_counts = np.empty(g, dtype=np.int64)
    if g:
        _k.compose_flips_count(pf_off, pf_sites, site_ticks, pog, t.start, t.offsets,
                               t.switches, m_off, m_sites, f_counts)
    f_off = np.zeros(g + 1, dtype=np.int64)
    np.cumsum(f_counts, out=f_off[1:])
    f_sites = np.empty(int(f_off[-1]), dtype=np.uint32)
    if g:
        _k.compose_flips_fill(pf_off, pf_sites, site_ticks, pog, t.start, t.offsets,
                              t.switches, m_off, m_sites, f_off, f_sites)
    return Mosaic(off, left, founder, f_off, f_sites)
