"""Transmission records: the recombination outcome of every meiosis (design section 4.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lazy import kernels as _k
from .map import GenomeMap

__all__ = [
    "KeyedTransmission",
    "Transmission",
    "UnlinkedTransmission",
    "draw_transmission",
    "draw_keyed_transmission",
    "draw_unlinked_transmission",
]

#: Gametes drawn per chunk in `draw_transmission` (bounds the temporary memory). Part of the
#: random-number order: changing it changes the draws for a given seed.
DRAW_CHUNK = 2**17


#: Messages of the checks of `Transmission` (codes of `kernels.check_transmission`).
_RECORD_ERRORS = {1: "offsets must be non-decreasing", 2: "start must be 0 or 1",
                  3: "switches must be ticks in (0, 2**32)",
                  4: "switches must be strictly increasing within each gamete"}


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
        if start.dtype == np.uint8 and offsets.dtype == np.int64 and switches.dtype == np.uint32:
            # the layout every record of the package has: one compiled pass, no temporaries
            code = _k.check_transmission(start, offsets, switches)
            if code:
                raise ValueError(_RECORD_ERRORS[code])
        else:
            self._check_numpy(start, offsets, switches)
        set_ = object.__setattr__
        set_(self, "start", _ro_view(start.astype(np.uint8, copy=False)))
        set_(self, "offsets", _ro_view(offsets.astype(np.int64, copy=False)))
        set_(self, "switches", _ro_view(switches.astype(np.uint32, copy=False)))

    @staticmethod
    def _check_numpy(start, offsets, switches) -> None:
        g = start.shape[0]
        if g and np.any(np.diff(offsets) < 0):
            raise ValueError(_RECORD_ERRORS[1])
        if g and (start.min() < 0 or start.max() > 1):
            raise ValueError(_RECORD_ERRORS[2])
        if switches.size:
            if switches.min() <= 0 or switches.max() > np.iinfo(np.uint32).max:
                raise ValueError(_RECORD_ERRORS[3])
            bad = np.diff(switches.astype(np.int64)) <= 0
            inner = offsets[1:-1]
            inner = inner[(inner > 0) & (inner < switches.shape[0])]
            bad[inner - 1] = False
            if np.any(bad):
                raise ValueError(_RECORD_ERRORS[4])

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


#: Uniforms drawn per call within a chunk (bounds the temporary memory of a very long map). Not
#: part of the random-number order: consecutive draws of float64 uniforms concatenate exactly.
UNIFORM_BLOCK = 2**22


def _uniform_blocks(per: np.ndarray, limit: int):
    """Gamete ranges ``[a, b)`` of a chunk with at most ``limit`` uniforms each (at least one
    gamete), with ``cum`` the running uniform counts."""
    n = per.shape[0]
    cum = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(per, out=cum[1:])
    a = 0
    while a < n:
        b = max(a + 1, int(np.searchsorted(cum, cum[a] + limit, side="right")) - 1)
        yield a, b, cum
        a = b


def _parent_sex(map: GenomeMap, n_gametes: int, parent_sex) -> np.ndarray | None:
    """(n_gametes,) int8 sex (0 female, 1 male) of each gamete's parent, or None when the map
    has no sex-specific maps (every meiosis then uses the sex-averaged map)."""
    if not map.sex_specific:
        return None
    if parent_sex is None:
        return (np.arange(n_gametes) & 1).astype(np.int8)   # maternal, paternal, ...
    sex = np.asarray(parent_sex)
    if sex.shape != (n_gametes,):
        raise ValueError(f"parent_sex must have one entry per gamete ({n_gametes})")
    if sex.size and (sex.dtype.kind not in "biu" or sex.min() < 0 or sex.max() > 1):
        raise ValueError("parent_sex must hold 0 (female) or 1 (male)")
    return sex.astype(np.int8)


def _to_average_axis(map: GenomeMap, u: np.ndarray, counts: np.ndarray, sex: np.ndarray
                     ) -> np.ndarray:
    """Turn crossover uniforms on the sex-specific maps into uniforms on the sex-averaged one.

    ``u`` holds the uniforms of gametes with crossover counts ``counts`` (G, C) and parent
    sexes ``sex`` (G,), gamete-major then by chromosome (the order of the kernels). A uniform is
    the crossover's fraction of its chromosome's sex-specific length; the result is the
    fraction of the sex-averaged length at the same place (piecewise linear between the
    knots of `GenomeMap._sex_axis`), clipped into ``[0, 1)``.
    """
    n_g, n_c = counts.shape
    chrom = np.repeat(np.tile(np.arange(n_c), n_g), counts.ravel())
    usex = np.repeat(np.repeat(sex, n_c), counts.ravel())
    out = np.empty_like(u)
    for k in (0, 1):
        sel = usex == k
        if not sel.any():
            continue
        x, y, x_off, y_off, x_len, y_len = map._sex_axis(k)
        c = chrom[sel]
        pos = np.interp(x_off[c] + u[sel] * x_len[c], x, y)
        frac = np.divide(pos - y_off[c], y_len[c], out=np.zeros_like(pos), where=y_len[c] > 0)
        out[sel] = frac
    np.clip(out, 0.0, np.nextafter(1.0, 0.0), out=out)
    return out


def _draw(map: GenomeMap, n_gametes: int, rng: np.random.Generator, sink,
          parent_sex=None) -> np.ndarray:
    """The random-number order of `draw_transmission`, with the uniforms drawn in blocks.

    Draws ``start`` for all gametes, then per chunk ``[g0, g1)`` of `DRAW_CHUNK` gametes the
    crossover counts ``(chunk, C)``, the uniforms (gamete-major, in blocks of at most
    `UNIFORM_BLOCK`) and the boundary bits ``(chunk, C-1)``, handing them to ``sink``:
    ``sink.chunk(g0, g1, counts, per)``, then ``sink.uniforms(a, b, u, u_off)`` per block of
    chunk gametes ``[a, b)``, then ``sink.boundaries(bnd)``. Returns ``start`` (the sink may
    update it in place).

    On a sex-specific map the counts of a gamete have the means of its parent's map, and its
    uniforms are moved onto the sex-averaged axis (`_to_average_axis`; not needed for
    proportional maps) before the sink sees them; the random numbers drawn are the same calls
    in the same order.

    With crossover interference (`GenomeMap.interference_nu`) the counts and uniforms of a
    chunk come from `kernels.gamma_crossovers` instead (its own random-number order) and are
    handed to the sink in the same blocks.
    """
    sex = _parent_sex(map, n_gametes, parent_sex)
    lam = map.chrom_cm / 100.0
    proportional = True
    if sex is not None:
        lam_sex = np.stack([map.chrom_cm_female, map.chrom_cm_male]) / 100.0
        proportional = map._sex_axis(0) is None
    n_c = map.n_chrom
    start = rng.integers(0, 2, size=n_gametes, dtype=np.uint8)
    sink.start = start
    nu = map.interference_nu
    if nu is not None:
        lengths = np.ascontiguousarray(lam[None, :] if sex is None else lam_sex)
        sex_rows = np.zeros(n_gametes, dtype=np.int8) if sex is None else sex
        expected = float(lengths.sum(axis=1).max())
    for g0 in range(0, n_gametes, DRAW_CHUNK):
        g1 = min(n_gametes, g0 + DRAW_CHUNK)
        if nu is not None:
            counts = np.empty((g1 - g0, n_c), dtype=np.int64)
            u_all = _k.gamma_crossovers(rng, lengths, sex_rows[g0:g1], nu, counts,
                                        int((g1 - g0) * (expected * 1.25 + 8)))
            per = counts.sum(axis=1)
            sink.chunk(g0, g1, counts, per)
            for a, b, cum in _uniform_blocks(per, UNIFORM_BLOCK):
                u = u_all[cum[a]:cum[b]]
                if sex is not None and not proportional:
                    u = _to_average_axis(map, u, counts[a:b], sex[g0 + a:g0 + b])
                sink.uniforms(a, b, u, cum[a:b] - cum[a])
            sink.boundaries(rng.integers(0, 2, size=(g1 - g0, n_c - 1), dtype=np.uint8))
            continue
        if sex is None:
            counts = rng.poisson(lam, size=(g1 - g0, n_c))
        else:
            counts = rng.poisson(lam_sex[sex[g0:g1]], size=(g1 - g0, n_c))
        per = counts.sum(axis=1)
        sink.chunk(g0, g1, counts, per)
        for a, b, cum in _uniform_blocks(per, UNIFORM_BLOCK):
            u = rng.random(int(cum[b] - cum[a]))
            if sex is not None and not proportional:
                u = _to_average_axis(map, u, counts[a:b], sex[g0 + a:g0 + b])
            sink.uniforms(a, b, u, cum[a:b] - cum[a])
        sink.boundaries(rng.integers(0, 2, size=(g1 - g0, n_c - 1), dtype=np.uint8))
    return start


class _SwitchSink:
    """Builds the switch lists of `draw_transmission` (see `kernels.place_crossovers`)."""

    def __init__(self, map: GenomeMap, n_gametes: int) -> None:
        self.chrom_ticks = map.chrom_ticks
        self.lead = map.n_chrom - 1           # free slots per gamete for boundary switches
        self.n_out = np.empty(n_gametes, dtype=np.int64)
        self.pieces: list[np.ndarray] = []

    def chunk(self, g0, g1, counts, per) -> None:
        self.g0, self.g1, self.counts = g0, g1, counts
        ub = per + self.lead
        self.ub_off = np.zeros(g1 - g0, dtype=np.int64)
        np.cumsum(ub[:-1], out=self.ub_off[1:])
        self.buf = np.empty(int(ub.sum()), dtype=np.uint32)

    def uniforms(self, a, b, u, u_off) -> None:
        _k.place_crossovers(self.counts[a:b], u, u_off, self.chrom_ticks, self.ub_off[a:b],
                            self.lead, self.buf)

    def boundaries(self, bnd) -> None:
        g0, g1 = self.g0, self.g1
        n_out = self.n_out[g0:g1]
        _k.merge_boundaries(self.counts, bnd, self.chrom_ticks, self.start[g0:g1], self.ub_off,
                            self.lead, self.buf, n_out)
        off = np.zeros(g1 - g0 + 1, dtype=np.int64)
        np.cumsum(n_out, out=off[1:])
        sw = np.empty(int(off[-1]), dtype=np.uint32)
        _k.compact_rows(self.buf, self.ub_off, off, sw)
        self.buf = None
        self.pieces.append(sw)


class _RowsSwitchSink:
    """`_SwitchSink` for the gametes ``rows`` (sorted, unique) only: their switch lists are
    those of a full draw, and the other gametes' crossovers are drawn but not placed."""

    def __init__(self, map: GenomeMap, rows: np.ndarray) -> None:
        self.chrom_ticks = map.chrom_ticks
        self.lead = map.n_chrom - 1
        self.rows = rows
        self.n_out = np.empty(rows.shape[0], dtype=np.int64)
        self.pieces: list[np.ndarray] = []
        self.start_rows = np.zeros(rows.shape[0], dtype=np.uint8)

    @property
    def start(self):
        return self.start_rows

    @start.setter
    def start(self, start) -> None:          # every gamete's start, drawn first
        self.start_rows = start[self.rows].copy()

    def chunk(self, g0, g1, counts, per) -> None:
        self.r0, self.r1 = (int(x) for x in np.searchsorted(self.rows, [g0, g1]))
        self.loc = self.rows[self.r0:self.r1] - g0
        self.counts = np.ascontiguousarray(counts[self.loc])
        ub = per[self.loc] + self.lead
        self.ub_off = np.zeros(self.loc.shape[0], dtype=np.int64)
        np.cumsum(ub[:-1], out=self.ub_off[1:])
        self.buf = np.empty(int(ub.sum()), dtype=np.uint32)

    def uniforms(self, a, b, u, u_off) -> None:
        i0, i1 = (int(x) for x in np.searchsorted(self.loc, [a, b]))
        if i1 > i0:
            off = np.ascontiguousarray(u_off[self.loc[i0:i1] - a])
            _k.place_crossovers(self.counts[i0:i1], u, off, self.chrom_ticks,
                                self.ub_off[i0:i1], self.lead, self.buf)

    def boundaries(self, bnd) -> None:
        n_out = self.n_out[self.r0:self.r1]
        _k.merge_boundaries(self.counts, np.ascontiguousarray(bnd[self.loc]), self.chrom_ticks,
                            self.start_rows[self.r0:self.r1], self.ub_off, self.lead, self.buf,
                            n_out)
        off = np.zeros(self.loc.shape[0] + 1, dtype=np.int64)
        np.cumsum(n_out, out=off[1:])
        sw = np.empty(int(off[-1]), dtype=np.uint32)
        _k.compact_rows(self.buf, self.ub_off, off, sw)
        self.buf = None
        self.pieces.append(sw)


def draw_transmission_rows(map: GenomeMap, n_gametes: int, rng: np.random.Generator,
                           rows) -> Transmission:
    """The records of gametes ``rows`` of ``draw_transmission(map, n_gametes, rng)``, in that
    order: the same random numbers are drawn (all of them), but only these gametes'
    crossovers are placed."""
    n_gametes = _check_draw(map, n_gametes)
    rows = _as_rows(rows, n_gametes)
    uniq, inv = np.unique(rows, return_inverse=True)
    sink = _RowsSwitchSink(map, uniq)
    _draw(map, n_gametes, rng, sink)
    offsets = np.zeros(uniq.shape[0] + 1, dtype=np.int64)
    np.cumsum(sink.n_out, out=offsets[1:])
    switches = (np.concatenate(sink.pieces) if sink.pieces else np.zeros(0, dtype=np.uint32))
    t = Transmission(sink.start_rows, offsets, switches)
    if uniq.shape[0] == rows.shape[0] and np.array_equal(uniq, rows):
        return t
    return t.take(inv.reshape(-1))


class _StrandSink:
    """Builds per-site strand bits from the draws of `draw_transmission` (site resolution)."""

    def __init__(self, map: GenomeMap, n_gametes: int) -> None:
        self.chrom_ticks = map.chrom_ticks
        self.ticks = map.ticks
        self.chrom_sites = map.chrom_sites
        self.m = map.n_sites
        self.bits = np.zeros((n_gametes, (self.m + 7) // 8), dtype=np.uint8)

    def chunk(self, g0, g1, counts, per) -> None:
        self.g0, self.g1, self.counts = g0, g1, counts

    def uniforms(self, a, b, u, u_off) -> None:
        g0 = self.g0
        _k.site_parity_crossovers(self.counts[a:b], u, u_off, self.chrom_ticks, self.ticks,
                                  self.chrom_sites, self.bits[g0 + a:g0 + b])

    def boundaries(self, bnd) -> None:
        g0, g1 = self.g0, self.g1
        _k.site_strands_finish(bnd, self.chrom_sites, self.start[g0:g1], self.m,
                               self.bits[g0:g1])


def _check_draw(map: GenomeMap, n_gametes) -> int:
    if map.unlinked:
        raise ValueError("draw_transmission needs a linked map; use draw_unlinked_transmission")
    n_gametes = int(n_gametes)
    if n_gametes < 0:
        raise ValueError("n_gametes must be non-negative")
    return n_gametes


def draw_transmission(map: GenomeMap, n_gametes: int, rng: np.random.Generator,
                      parent_sex=None) -> Transmission:
    """Draw the recombination outcome of ``n_gametes`` independent meioses on a linked map.

    On each chromosome the number of crossovers is Poisson with mean its length in Morgans
    (``chrom_cm / 100``), at positions uniform on the chromosome's ticks; at every chromosome
    boundary except the first the strand switches with probability 1/2. Coincident switches
    cancel in pairs, and a switch at tick 0 is folded into ``start`` (Bernoulli(1/2)).

    On a sex-specific map (`GenomeMap.sex_specific`) each meiosis uses its parent's map: the
    counts have mean the sex-specific lengths and the positions are uniform in sex-specific cM,
    placed on the (sex-averaged) tick axis as `GenomeMap` describes. ``parent_sex`` (n_gametes,)
    gives each gamete's parent sex, 0 female or 1 male; by default gametes alternate
    female, male, ..., the layout of a generation's record (gamete ``2*j`` maternal). It is
    ignored on a map without sex-specific maps, whose draws are unchanged.

    Random-number order: ``start`` for all gametes, then per chunk of `DRAW_CHUNK` gametes the
    crossover counts ``(chunk, C)``, the crossover uniforms, and the boundary bits ``(chunk, C-1)``.
    The uniforms are drawn in blocks of at most `UNIFORM_BLOCK` (the same numbers as one draw),
    so the temporary memory beyond the result is bounded.

    **Crossover interference.** On a map with ``interference_nu = nu`` (`GenomeMap`) the
    crossovers of each chromosome are instead those of a gamma-renewal chiasma model: chiasmata
    of the bivalent at 2 per Morgan with gamma(``nu``, rate ``2 nu``) spacings, stationary (the
    first at ``U * Gamma(nu + 1, 2 nu)``), each a crossover of this gamete with probability 1/2
    (no chromatid interference); the chi-square model of Zhao, Speed and McPeek (1995) for
    integer ``nu``, and the gamma model of Broman and Weber (2000) and of Ped-sim (Caballero et
    al. 2019) without its escape fraction. The mean number of crossovers per chromosome is still
    its length in Morgans; their count is less variable than Poisson and they are spread more
    evenly (the map function is `map.recombination_fraction`). On a sex-specific map each sex's
    process runs on its own map, with the same ``nu``. Random-number order: ``start`` for all
    gametes, then per chunk the draws of `kernels.gamma_crossovers` (per gamete, then
    chromosome) and the boundary bits. A map without the field (``None``, the default) draws
    exactly as before.
    """
    n_gametes = _check_draw(map, n_gametes)
    sink = _SwitchSink(map, n_gametes)
    start = _draw(map, n_gametes, rng, sink, parent_sex)
    offsets = np.zeros(n_gametes + 1, dtype=np.int64)
    np.cumsum(sink.n_out, out=offsets[1:])
    if len(sink.pieces) == 1:
        switches = sink.pieces[0]
    elif sink.pieces:
        switches = np.concatenate(sink.pieces)
    else:
        switches = np.zeros(0, dtype=np.uint32)
    return Transmission(start, offsets, switches)


def _keyed_cap(expected: float) -> int:
    """Uniforms buffered per gamete in a keyed draw (a gamete with more is redrawn alone; not
    part of the random-number order)."""
    return int(expected + 6.0 * np.sqrt(expected) + 8)


def _draw_keyed(map: GenomeMap, key: np.ndarray, gametes: np.ndarray, sink) -> np.ndarray:
    """`_draw` for keyed records: gamete ``q`` of ``gametes`` (local gamete ids of a
    generation, ``2*child + parent``) drawn from its own generator (`kernels.keyed_crossovers`),
    handed to ``sink`` in the same chunks and blocks. Returns ``start``."""
    n = gametes.shape[0]
    child = np.ascontiguousarray(gametes >> 1, dtype=np.int64)
    parent = np.ascontiguousarray(gametes & 1, dtype=np.int64)
    lam = map.chrom_cm / 100.0
    if map.sex_specific:
        lengths = np.ascontiguousarray(np.stack([map.chrom_cm_female, map.chrom_cm_male]) / 100.0)
        sex = parent.astype(np.int8)                 # the maternal gamete's parent is female
        proportional = map._sex_axis(0) is None
    else:
        lengths = np.ascontiguousarray(lam[None, :])
        sex = np.zeros(n, dtype=np.int8)
        proportional = True
    nu = 0.0 if map.interference_nu is None else float(map.interference_nu)
    k0, k1 = np.uint64(key[0]), np.uint64(key[1])
    n_c = map.n_chrom
    start = np.empty(n, dtype=np.uint8)
    sink.start = start
    expected = float(lengths.sum(axis=1).max())
    cap = _keyed_cap(expected)
    chunk = max(1, min(DRAW_CHUNK, 2**25 // cap))    # bounds the uniform buffer (256 MB)
    for g0 in range(0, n, chunk):
        g1 = min(n, g0 + chunk)
        counts = np.empty((g1 - g0, n_c), dtype=np.int64)
        bnd = np.empty((g1 - g0, n_c - 1), dtype=np.uint8)
        ubuf = np.empty((g1 - g0, cap), dtype=np.float64)
        per = np.empty(g1 - g0, dtype=np.int64)
        _k.keyed_crossovers(k0, k1, child[g0:g1], parent[g0:g1], lengths, sex[g0:g1], nu,
                            counts, start[g0:g1], bnd, ubuf, per)
        u_off = np.zeros(g1 - g0 + 1, dtype=np.int64)
        np.cumsum(per, out=u_off[1:])
        u_all = np.empty(int(u_off[-1]), dtype=np.float64)
        _k.keyed_gather(ubuf, per, u_off, u_all)
        del ubuf
        for i in np.flatnonzero(per > cap):          # rare: more crossovers than the buffer
            row = np.empty((1, int(per[i])), dtype=np.float64)
            _k.keyed_crossovers(k0, k1, child[g0 + i:g0 + i + 1], parent[g0 + i:g0 + i + 1],
                                lengths, sex[g0 + i:g0 + i + 1], nu, counts[i:i + 1].copy(),
                                np.empty(1, np.uint8), bnd[i:i + 1].copy(), row,
                                np.empty(1, np.int64))
            u_all[u_off[i]:u_off[i + 1]] = row[0]
        sink.chunk(g0, g1, counts, per)
        for a, b, cum in _uniform_blocks(per, UNIFORM_BLOCK):
            u = u_all[cum[a]:cum[b]]
            if not proportional:
                u = _to_average_axis(map, u, counts[a:b], sex[g0 + a:g0 + b])
            sink.uniforms(a, b, u, cum[a:b] - cum[a])
        sink.boundaries(bnd)
    return start


def draw_keyed_transmission(map: GenomeMap, key, gametes, site: bool = False
                            ) -> Transmission | UnlinkedTransmission:
    """The records of local gametes ``gametes`` of a generation whose meioses are keyed.

    Gamete ``q = 2*child + parent`` (``parent`` 0 maternal, 1 paternal) is drawn from numpy's
    Philox4x64-10 with key ``key`` (two uint64 words, the generation's) and counter
    ``(0, 0, child, parent)``, so its record is a function of the key and ``q`` alone: any set
    of gametes, in any order and any batch, gives each gamete the same record. The law is that
    of `draw_transmission` (Haldane, or the gamma-renewal model on a map with
    ``interference_nu``; each meiosis on its parent's map on a sex-specific map, the parent's
    sex being its slot), with different numbers. Per gamete: a uniform for ``start``, then
    per chromosome a Poisson count by inversion and the uniform positions (or the draws of the
    gamma model in the order of `kernels.gamma_crossovers`), then the boundary bits.

    Returns a `Transmission` (rows in the order of ``gametes``), or with ``site`` the strand
    bits at the sites (what `draw_site_strands` gives).
    """
    n = _check_draw(map, np.asarray(gametes).shape[0])
    gam = np.ascontiguousarray(np.asarray(gametes, dtype=np.int64).reshape(-1))
    if gam.size and gam.min() < 0:
        raise ValueError("gametes must be non-negative local gamete ids")
    key = np.asarray(key, dtype=np.uint64).reshape(-1)
    if key.shape != (2,):
        raise ValueError("key must hold two uint64 words")
    if site:
        sink = _StrandSink(map, n)
        _draw_keyed(map, key, gam, sink)
        return UnlinkedTransmission(sink.bits)
    sink = _SwitchSink(map, n)
    start = _draw_keyed(map, key, gam, sink)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(sink.n_out, out=offsets[1:])
    if len(sink.pieces) == 1:
        switches = sink.pieces[0]
    elif sink.pieces:
        switches = np.concatenate(sink.pieces)
    else:
        switches = np.zeros(0, dtype=np.uint32)
    return Transmission(start, offsets, switches)


class KeyedTransmission:
    """The records of a generation drawn on lookup (``MosaicStore(crossover_draw="keyed")``).

    Holds the generation's key and, for identical twins, which gamete's key each gamete uses;
    no crossovers. `take` draws the records of the gametes asked for with
    `draw_keyed_transmission`, in the form the store keeps (``site``): the same records
    whatever else is asked for, before or after.

    Attributes
    ----------
    map : GenomeMap
    key : (2,) uint64
    n_gametes : int
    source : (n_gametes,) int64 or None
        Gamete ``q`` is drawn as gamete ``source[q]`` (None: as itself).
    site : bool
        Return strand bits at the sites (a site-resolution store) instead of switch lists.
    """

    def __init__(self, map: GenomeMap, key, n_gametes: int, source=None,
                 site: bool = False) -> None:
        self.map = map
        key = np.asarray(key, dtype=np.uint64).reshape(-1).copy()
        if key.shape != (2,):
            raise ValueError("key must hold two uint64 words")
        key.setflags(write=False)
        self.key = key
        self.n_gametes = int(n_gametes)
        if source is not None:
            source = np.asarray(source, dtype=np.int64).copy()
            if source.shape != (self.n_gametes,):
                raise ValueError("source must have one entry per gamete")
            source.setflags(write=False)
        self.source = source
        self.site = bool(site)

    def select(self, gametes) -> "KeyedTransmission":
        """The keyed records of the given gametes, in that order, still undrawn (identical
        twins take their co-twin's gametes this way)."""
        rows = _as_rows(gametes, self.n_gametes)
        src = rows if self.source is None else self.source[rows]
        return KeyedTransmission(self.map, self.key, rows.shape[0], src, self.site)

    def with_site(self, site: bool) -> "KeyedTransmission":
        """The same keyed records, returned at site resolution or not."""
        return KeyedTransmission(self.map, self.key, self.n_gametes, self.source, site)

    def take(self, gametes) -> Transmission | UnlinkedTransmission:
        """The records of the given gametes, in that order (drawn now)."""
        rows = _as_rows(gametes, self.n_gametes)
        if self.source is not None:
            rows = self.source[rows]
        return draw_keyed_transmission(self.map, self.key, rows, site=self.site)

    def full(self) -> Transmission | UnlinkedTransmission:
        """Every gamete's record (drawn now)."""
        return self.take(np.arange(self.n_gametes, dtype=np.int64))

    def __repr__(self) -> str:
        return (f"KeyedTransmission(n_gametes={self.n_gametes}, key={self.key.tolist()}, "
                f"site={self.site})")


def draw_site_strands(map: GenomeMap, n_gametes: int, rng: np.random.Generator,
                      parent_sex=None) -> UnlinkedTransmission:
    """The strands at the sites of `draw_transmission`'s meioses, without their switch lists.

    Consumes exactly the random numbers of ``draw_transmission(map, n_gametes, rng,
    parent_sex)`` and
    returns, as strand bits, ``UnlinkedTransmission`` of its records' strands at the sites
    (``Transmission.strand(map.ticks)``, packed): what a site-resolution `MosaicStore` keeps.
    Memory is the bit matrix plus one block of uniforms, whatever the map's length.
    """
    n_gametes = _check_draw(map, n_gametes)
    sink = _StrandSink(map, n_gametes)
    _draw(map, n_gametes, rng, sink, parent_sex)
    return UnlinkedTransmission(sink.bits)


def strand_bits_of(t: Transmission, map: GenomeMap) -> UnlinkedTransmission:
    """Strand bits at the sites of ``map`` of linked records ``t`` (site resolution)."""
    bits = np.zeros((t.n_gametes, (map.n_sites + 7) // 8), dtype=np.uint8)
    if t.n_gametes:
        _k.transmission_strand_bits(t.start, t.offsets, t.switches, map.ticks, bits)
    return UnlinkedTransmission(bits)


def site_bounds(map: GenomeMap) -> np.ndarray:
    """(M,) uint32 tick where a site-resolution segment starting at site ``x`` begins.

    0 for site 0; the chromosome's start tick for the first site of a chromosome; otherwise the
    midpoint ``ceil((ticks[x-1] + ticks[x]) / 2)`` (equal to ``ticks[x]`` for sites sharing a
    tick, where no switch can fall). Every site lies in its own segment's span, so decoding is
    unchanged, and each site owns the half of the interval on its side of each neighbor.
    """
    t = map.ticks.astype(np.int64)
    out = np.empty(map.n_sites, dtype=np.int64)
    out[0] = 0
    if map.n_sites > 1:
        out[1:] = (t[:-1] + t[1:] + 1) // 2
        new = np.flatnonzero(map.chrom[1:] != map.chrom[:-1]) + 1
        out[new] = map.chrom_ticks[map.chrom[new]]
    out = out.astype(np.uint32)
    out.setflags(write=False)
    return out


def site_transmission(bits: UnlinkedTransmission, map: GenomeMap) -> Transmission:
    """The site-resolution `Transmission` of strand bits: ``start`` the strand at site 0 and a
    switch at ``site_bounds(map)[x]`` wherever the strand changes at site ``x``."""
    m = map.n_sites
    g = bits.n_gametes
    counts = np.empty(g, dtype=np.int64)
    if g:
        _k.strand_switch_count(bits.strand_bits, m, counts)
    off = np.zeros(g + 1, dtype=np.int64)
    np.cumsum(counts, out=off[1:])
    start = np.empty(g, dtype=np.uint8)
    sw = np.empty(int(off[-1]), dtype=np.uint32)
    if g:
        _k.strand_switch_fill(bits.strand_bits, m, site_bounds(map), off, start, sw)
    return Transmission(start, off, sw)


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
