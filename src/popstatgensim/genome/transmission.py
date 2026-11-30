"""Transmission records: the recombination outcome of every meiosis (design section 4.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lazy import kernels as _k
from .map import GenomeMap

__all__ = [
    "Transmission",
    "UnlinkedTransmission",
    "draw_transmission",
    "draw_unlinked_transmission",
]

#: Gametes drawn per chunk in `draw_transmission` (bounds the temporary memory). Part of the
#: random-number order: changing it changes the draws for a given seed.
DRAW_CHUNK = 2**17


def _ro_view(a: np.ndarray) -> np.ndarray:
    v = a.view()
    v.setflags(write=False)
    return v


def _as_rows(rows, n: int) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.ndim != 1:
        raise ValueError("indices must be a 1-D integer array")
    if rows.size == 0:
        return np.zeros(0, dtype=np.int64)
    if rows.dtype.kind not in "iu":
        raise TypeError("indices must be integers")
    rows = rows.astype(np.int64, copy=False)
    if rows.min() < 0 or rows.max() >= n:
        raise IndexError(f"index out of range [0, {n})")
    return rows


def _csr_take(offsets: np.ndarray, values: np.ndarray, rows: np.ndarray):
    lengths = offsets[rows + 1] - offsets[rows]
    new_off = np.zeros(rows.shape[0] + 1, dtype=np.int64)
    np.cumsum(lengths, out=new_off[1:])
    out = np.empty(int(new_off[-1]), dtype=values.dtype)
    if rows.shape[0]:
        _k.csr_take(offsets, values, rows, new_off, out)
    return new_off, out


@dataclass(frozen=True)
class Transmission:
    """Recombination outcome of ``n_gametes`` meioses on a linked map (CSR layout).

    Attributes
    ----------
    start : (n_gametes,) uint8
        Parental haplotype (0/1) copied at tick 0.
    offsets : (n_gametes+1,) int64
        Gamete ``q``'s switches are ``switches[offsets[q]:offsets[q+1]]``.
    switches : (offsets[-1],) uint32
        Ticks at which the copied strand switches, strictly increasing within a gamete and
        greater than 0 (a switch at tick 0 is expressed by flipping ``start``).

    Gamete ``2*j`` of a generation's record is the maternal gamete of offspring ``j``, gamete
    ``2*j+1`` the paternal one. Arrays are stored as read-only views (not copied).
    """

    start: np.ndarray
    offsets: np.ndarray
    switches: np.ndarray

    def __post_init__(self) -> None:
        start = np.asarray(self.start)
        offsets = np.asarray(self.offsets)
        switches = np.asarray(self.switches)
        if start.ndim != 1 or offsets.ndim != 1 or switches.ndim != 1:
            raise ValueError("start, offsets and switches must be 1-D")
        if start.dtype.kind not in "biu" or offsets.dtype.kind not in "iu" \
                or switches.dtype.kind not in "iu":
            raise TypeError("start, offsets and switches must hold integers")
        g = start.shape[0]
        if offsets.shape[0] != g + 1 or offsets[0] != 0 or offsets[-1] != switches.shape[0]:
            raise ValueError("offsets must have n_gametes+1 entries from 0 to len(switches)")
        if g and np.any(np.diff(offsets) < 0):
            raise ValueError("offsets must be non-decreasing")
        if g and (start.min() < 0 or start.max() > 1):
            raise ValueError("start must be 0 or 1")
        if switches.size:
            if switches.min() <= 0 or switches.max() > np.iinfo(np.uint32).max:
                raise ValueError("switches must be ticks in (0, 2**32)")
            bad = np.diff(switches.astype(np.int64)) <= 0
            inner = offsets[1:-1]
            inner = inner[(inner > 0) & (inner < switches.shape[0])]
            bad[inner - 1] = False
            if np.any(bad):
                raise ValueError("switches must be strictly increasing within each gamete")
        set_ = object.__setattr__
        set_(self, "start", _ro_view(start.astype(np.uint8, copy=False)))
        set_(self, "offsets", _ro_view(offsets.astype(np.int64, copy=False)))
        set_(self, "switches", _ro_view(switches.astype(np.uint32, copy=False)))

    @property
    def n_gametes(self) -> int:
        """Number of gametes."""
        return int(self.start.shape[0])

    @property
    def n_switches(self) -> np.ndarray:
        """(n_gametes,) int64 number of switches of each gamete."""
        return np.diff(self.offsets)

    def take(self, gametes) -> "Transmission":
        """The records of the given gametes, in that order."""
        rows = _as_rows(gametes, self.n_gametes)
        off, sw = _csr_take(self.offsets, self.switches, rows)
        return Transmission(self.start[rows], off, sw)

    def strand(self, ticks: np.ndarray) -> np.ndarray:
        """(n_gametes, len(ticks)) uint8 strand copied at each tick (a plain-numpy reference)."""
        ticks = np.asarray(ticks, dtype=np.int64)
        out = np.empty((self.n_gametes, ticks.shape[0]), dtype=np.uint8)
        for q in range(self.n_gametes):
            sw = self.switches[self.offsets[q]:self.offsets[q + 1]]
            out[q] = (self.start[q] + np.searchsorted(sw, ticks, side="right")) & 1
        return out

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transmission):
            return NotImplemented
        return (np.array_equal(self.start, other.start)
                and np.array_equal(self.offsets, other.offsets)
                and np.array_equal(self.switches, other.switches))


@dataclass(frozen=True)
class UnlinkedTransmission:
    """Transmission on an unlinked map: the strand copied at every site, bit-packed.

    Attributes
    ----------
    strand_bits : (n_gametes, ceil(M/8)) uint8
        ``np.packbits`` (big-endian bit order) of the strand per site.
    """

    strand_bits: np.ndarray

    def __post_init__(self) -> None:
        bits = np.asarray(self.strand_bits)
        if bits.ndim != 2 or bits.dtype != np.uint8:
            raise ValueError("strand_bits must be a 2-D uint8 array")
        object.__setattr__(self, "strand_bits", _ro_view(np.ascontiguousarray(bits)))

    @property
    def n_gametes(self) -> int:
        """Number of gametes."""
        return int(self.strand_bits.shape[0])

    def take(self, gametes) -> "UnlinkedTransmission":
        """The records of the given gametes, in that order."""
        rows = _as_rows(gametes, self.n_gametes)
        return UnlinkedTransmission(self.strand_bits[rows])

    def strand(self, n_sites: int) -> np.ndarray:
        """(n_gametes, n_sites) uint8 strand copied at each site."""
        return np.unpackbits(self.strand_bits, axis=1, count=int(n_sites))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnlinkedTransmission):
            return NotImplemented
        return np.array_equal(self.strand_bits, other.strand_bits)


def draw_transmission(map: GenomeMap, n_gametes: int, rng: np.random.Generator) -> Transmission:
    """Draw the recombination outcome of ``n_gametes`` independent meioses on a linked map.

    On each chromosome the number of crossovers is Poisson with mean its length in Morgans
    (``chrom_cm / 100``), at positions uniform on the chromosome's ticks; at every chromosome
    boundary except the first the strand switches with probability 1/2. Coincident switches
    cancel in pairs, and a switch at tick 0 is folded into ``start`` (Bernoulli(1/2)).

    Random-number order: ``start`` for all gametes, then per chunk of `DRAW_CHUNK` gametes the
    crossover counts ``(chunk, C)``, the crossover uniforms, and the boundary bits ``(chunk, C-1)``.
    """
    if map.unlinked:
        raise ValueError("draw_transmission needs a linked map; use draw_unlinked_transmission")
    n_gametes = int(n_gametes)
    if n_gametes < 0:
        raise ValueError("n_gametes must be non-negative")
    lam = map.chrom_cm / 100.0
    n_c = map.n_chrom
    chrom_ticks = map.chrom_ticks
    start = rng.integers(0, 2, size=n_gametes, dtype=np.uint8)
    n_out = np.empty(n_gametes, dtype=np.int64)
    pieces = []
    for g0 in range(0, n_gametes, DRAW_CHUNK):
        g1 = min(n_gametes, g0 + DRAW_CHUNK)
        cg = g1 - g0
        counts = rng.poisson(lam, size=(cg, n_c))
        per = counts.sum(axis=1)
        u = rng.random(int(per.sum()))
        bnd = rng.integers(0, 2, size=(cg, n_c - 1), dtype=np.uint8)
        u_off = np.zeros(cg, dtype=np.int64)
        np.cumsum(per[:-1], out=u_off[1:])
        ub = per + bnd.sum(axis=1, dtype=np.int64)
        ub_off = np.zeros(cg, dtype=np.int64)
        np.cumsum(ub[:-1], out=ub_off[1:])
        buf = np.empty(int(ub.sum()), dtype=np.uint32)
        st = start[g0:g1]
        _k.assemble_switches(counts, u, u_off, bnd, chrom_ticks, st, ub_off, buf, n_out[g0:g1])
        off = np.zeros(cg + 1, dtype=np.int64)
        np.cumsum(n_out[g0:g1], out=off[1:])
        sw = np.empty(int(off[-1]), dtype=np.uint32)
        _k.compact_rows(buf, ub_off, off, sw)
        pieces.append(sw)
    offsets = np.zeros(n_gametes + 1, dtype=np.int64)
    np.cumsum(n_out, out=offsets[1:])
    switches = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint32)
    return Transmission(start, offsets, switches)


def draw_unlinked_transmission(n_sites: int, n_gametes: int,
                               rng: np.random.Generator) -> UnlinkedTransmission:
    """Draw independent fair strands at every site for ``n_gametes`` gametes (padding bits 0)."""
    n_sites, n_gametes = int(n_sites), int(n_gametes)
    if n_sites < 1 or n_gametes < 0:
        raise ValueError("n_sites must be positive and n_gametes non-negative")
    nb = (n_sites + 7) // 8
    bits = rng.integers(0, 256, size=(n_gametes, nb), dtype=np.uint8)
    if n_sites % 8:
        bits[:, -1] &= np.uint8((0xFF << (8 - n_sites % 8)) & 0xFF)
    return UnlinkedTransmission(bits)
