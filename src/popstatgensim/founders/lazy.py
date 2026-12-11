"""Founder alleles drawn on demand (design note ``genomes_on_demand_design.md``, part A).

`lazy_founders` replaces the full draw of a frequency-model founder spec (`Independent`,
`Structured`) by a *layout pass*: it draws the layout and the leaf frequencies as `generate`
does, records the allele stream's state at the start of every stream block and jumps over the
blocks without drawing (`founders._pcg.founder_stream`). The haplotypes it returns,
`LazyFounderHaplotypes`, draw the (haplotype, stream block) pieces a read touches when it is
made, from those states, with the compiled PCG64 of `founders._pcg`. Every allele is the one
the full draw gives for the same seed: the same uniform is compared with the same threshold
(module docstring of `founders.base`).

Reads come in two shapes, chosen per request:

- **sparse rows** (a cohort's founder haplotypes): each piece jumps from its block's start
  state by two table lookups (`_draw_table`); optionally (``cache_bytes > 0``; off by default)
  the pieces go into a cache bounded in bytes (packed bits, per stream block, least recently
  used block evicted first), so reading the same people again draws nothing;
- **dense rows** (a run of consecutive haplotypes, or all of them): the rows' uniforms are
  consecutive in each block's stream, so they are drawn in one sweep from one jump
  (`_draw_range`), and not cached;
- **bulk**: once the pieces drawn so far (sparse and dense reads together) reach
  `BULK_TRIGGER` times the whole matrix (haplotypes x stream blocks) -- a run that reads
  every generation at every site -- the whole matrix is drawn once, in sweeps, and kept packed
  (``bulk_bytes`` bounds it; over the bound nothing is kept and reads stay on demand). Later
  reads are served from it by `FounderHaplotypes`. A workload that reads little never reaches
  the trigger and never holds more than the sparse path does.

The founders' reference frequency ``p0`` is the model's root frequency (`Founders.freq`,
user decisions D-0099 and D-0101), known from the layout pass, so nothing is counted at construction. The
realized frequencies are counted on demand for the stream blocks holding the sites asked for
(`LazyFounderHaplotypes.allele_freq`, `Founders.realized_freq`), without storing alleles.

`Copying` founders are drawn on demand their own way (`founders.copying.CopyingHaplotypes`:
the panels are drawn up front, each haplotype copied from them when read); `lazy_founders`
returns those for a `Copying` spec.

Not eligible (`lazy_founders` returns None, and the caller draws eagerly): `FromArrays` and
`Coalescent`, frequency models whose allele stream's bit generator cannot jump (not PCG64 or
PCG64DXSM), and admixed founders whose per-row thresholds would exceed ``max_admixed_bytes``.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from numba import njit, prange

from ..genome.founders import FounderHaplotypes, _as_index
from ..genome.map import GenomeMap
from . import _pcg
from ._pcg import _RADIX, _coeffs, _muladd128, _mult, _next, _piece, _radix_tables

__all__ = ["LazyFounderHaplotypes", "lazy_founders", "lazy_eligible"]

#: Default bound on the piece cache (packed bits). Off: in the UK Biobank-like cohort decode
#: (G-2 benchmarks) drawing was about a quarter of the decode once jumps went through tables,
#: and the cache's bookkeeping cost more than a re-read saved.
CACHE_BYTES = 0
#: Default bound on the whole drawn founder matrix kept after bulk reads (packed bits).
BULK_BYTES = 2**30
#: Drawn pieces, as a multiple of the whole matrix, after which the matrix is kept (see above).
BULK_TRIGGER = 1.0
#: Bound on the unpacked temporary of one dense sweep (rows x sites, uint8).
_SWEEP_BYTES = 2**27
#: Default `LazyFounderHaplotypes.decode_width` (sites). UK Biobank-like cohort (21,194 people,
#: 10,000 sites, 8-site stream blocks): 23 s at 8, 9.4 s at 32, 7.4 s at 64, 6.8 s at 128.
DECODE_WIDTH = 128
#: Default bound on the per-row thresholds of admixed founders (5 bytes per row and site).
MAX_ADMIXED_BYTES = 2**28


# ---------------------------------------------------------------------------------------------
# Kernels: consecutive rows of a stream block in one sweep
# ---------------------------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _sweep_start(states, i, w, r0, dxsm):
    """State and half-draw flag at uniform ``r0 * w`` of block ``i``: (x, sh, sl, half), where
    ``half`` = 1 means the next uniform is the high half of ``x``."""
    m_hi, m_lo = _mult(dxsm)
    ih, il = states[0, 2], states[0, 3]
    k0 = r0 * w
    ah, al, ch, cl = _coeffs(np.uint64(0), np.uint64(k0 >> 1), m_hi, m_lo, ih, il)
    sh, sl = _muladd128(states[i, 0], states[i, 1], ah, al, ch, cl)
    x = np.uint64(0)
    half = 0
    if k0 & 1:
        x, sh, sl = _next(sh, sl, ih, il, dxsm)
        half = 1
    return x, sh, sl, half


@njit(cache=True, parallel=True)
def _draw_range(states, starts, widths, blocks, cols, r0, r1, row_thr, thr, full, dxsm, out):
    """Alleles of rows ``r0:r1`` in stream blocks ``blocks`` into ``out[:, cols[b]:...]``."""
    ih, il = states[0, 2], states[0, 3]
    for b in prange(blocks.shape[0]):
        i = blocks[b]
        w = widths[i]
        a = starts[i]
        col = cols[b]
        x, sh, sl, half = _sweep_start(states, i, w, r0, dxsm)
        for r in range(r0, r1):
            t = row_thr[r]
            for j in range(w):
                if half == 0:
                    x, sh, sl = _next(sh, sl, ih, il, dxsm)
                    u = np.uint32(x & np.uint64(0xFFFFFFFF))
                    half = 1
                else:
                    u = np.uint32(x >> np.uint64(32))
                    half = 0
                out[r - r0, col + j] = np.uint8(u < thr[t, a + j]) | full[t, a + j]


@njit(cache=True, parallel=True)
def _sweep_select(states, starts, widths, blocks, ptr, jpos, ocol, r0, r1, row_thr, thr, full,
                  dxsm, out):
    """Rows ``r0:r1`` at selected sites only: block ``blocks[b]``'s in-block positions
    ``jpos[ptr[b]:ptr[b+1]]`` go to columns ``ocol[...]`` of ``out``. Every uniform of the rows
    is drawn (the stream is sequential), but only the selected ones are compared and stored."""
    ih, il = states[0, 2], states[0, 3]
    wmax = 0
    for b in range(blocks.shape[0]):
        wmax = max(wmax, widths[blocks[b]])
    for b in prange(blocks.shape[0]):
        i = blocks[b]
        w = widths[i]
        a = starts[i]
        buf = np.empty(wmax, dtype=np.uint32)
        x, sh, sl, half = _sweep_start(states, i, w, r0, dxsm)
        for r in range(r0, r1):
            t = row_thr[r]
            for j in range(w):
                if half == 0:
                    x, sh, sl = _next(sh, sl, ih, il, dxsm)
                    buf[j] = np.uint32(x & np.uint64(0xFFFFFFFF))
                    half = 1
                else:
                    buf[j] = np.uint32(x >> np.uint64(32))
                    half = 0
            for q in range(ptr[b], ptr[b + 1]):
                j = jpos[q]
                out[r - r0, ocol[q]] = np.uint8(buf[j] < thr[t, a + j]) | full[t, a + j]


@njit(cache=True, parallel=True)
def _count_blocks(states, starts, widths, blocks, n_rows, row_thr, thr, full, dxsm, counts):
    """Count allele 1 over all ``n_rows`` rows at every site of ``blocks`` into ``counts``."""
    ih, il = states[0, 2], states[0, 3]
    for b in prange(blocks.shape[0]):
        i = blocks[b]
        w = widths[i]
        a = starts[i]
        x, sh, sl, half = _sweep_start(states, i, w, 0, dxsm)
        for r in range(n_rows):
            t = row_thr[r]
            for j in range(w):
                if half == 0:
                    x, sh, sl = _next(sh, sl, ih, il, dxsm)
                    u = np.uint32(x & np.uint64(0xFFFFFFFF))
                    half = 1
                else:
                    u = np.uint32(x >> np.uint64(32))
                    half = 0
                counts[a + j] += np.int64((u < thr[t, a + j]) | (full[t, a + j] != 0))


@njit(cache=True, parallel=True)
def _draw_table(states, starts, widths, rows, blocks, cols, wclass, lo_tab, hi_tab, row_thr,
                thr, full, dxsm, out):
    """Rows ``rows`` (any) in ``blocks``: each piece jumps from its block's start state by two
    table lookups (offsets ``r mod 1024`` and ``r div 1024`` rows, per even width class), or
    directly for an odd-width (partial last) block."""
    ih, il = states[0, 2], states[0, 3]
    m_hi, m_lo = _mult(dxsm)
    for k in prange(rows.shape[0]):
        r = rows[k]
        t = row_thr[r]
        for b in range(blocks.shape[0]):
            i = blocks[b]
            w = widths[i]
            sh, sl = states[i, 0], states[i, 1]
            c = wclass[b]
            if c >= 0:
                e = lo_tab[c, r % _RADIX]
                sh, sl = _muladd128(sh, sl, e[0], e[1], e[2], e[3])
                e = hi_tab[c, r // _RADIX]
                sh, sl = _muladd128(sh, sl, e[0], e[1], e[2], e[3])
            else:
                ah, al, ch, cl = _coeffs(np.uint64(0), np.uint64((r * w) >> 1), m_hi, m_lo, ih, il)
                sh, sl = _muladd128(sh, sl, ah, al, ch, cl)
            _piece(sh, sl, ih, il, r, w, starts[i], t, thr, full, out, k, cols[b], dxsm)


# ---------------------------------------------------------------------------------------------
# The haplotypes
# ---------------------------------------------------------------------------------------------

class LazyFounderHaplotypes(FounderHaplotypes):
    """`FounderHaplotypes` whose alleles are drawn when read (see the module docstring).

    Reads (`block`, `take`, `allele_freq`) return exactly what the eagerly drawn store of the
    same spec and seed returns. `packed` is True, so decoders read only the founder rows they
    need. Build with `lazy_founders`.

    Parameters
    ----------
    stream : founders._pcg.FounderStream
        The layout pass's result.
    cache_bytes : int
        Bound on the cache of drawn pieces (packed bits); 0 disables it.
    bulk_bytes : int
        Bound on the whole drawn matrix kept once reads have drawn `BULK_TRIGGER` times its
        pieces (packed bits, ``n_haplotypes * ceil(n_sites / 8)``); 0 disables it.
    """

    def __init__(self, stream: _pcg.FounderStream, cache_bytes: int = CACHE_BYTES,
                 bulk_bytes: int = BULK_BYTES) -> None:
        self._stream = stream
        self._n_haps = stream.n_haplotypes
        self._n_sites = stream.n_sites
        self._bits = None
        self._alleles = None
        self._starts = np.ascontiguousarray(stream.starts, dtype=np.int64)
        self._widths = np.ascontiguousarray(stream.widths, dtype=np.int64)
        self._states = np.ascontiguousarray(stream.states, dtype=np.uint64)
        self._row_thr = np.ascontiguousarray(stream.row_thr, dtype=np.int64)
        self._thr = np.ascontiguousarray(stream.thr, dtype=np.uint32)
        self._full = np.ascontiguousarray(stream.full, dtype=np.uint8)
        self.cache_bytes = int(cache_bytes)
        self._cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._cached = 0
        self.bulk_bytes = int(bulk_bytes)
        self._bulk: FounderHaplotypes | None = None   # the whole matrix, once kept
        self._bulk_building = False
        self._counts: np.ndarray | None = None      # realized counts of the counted blocks
        self._counted: np.ndarray | None = None     # (n_blocks,) bool
        self._jump_tables = None
        #: Pieces drawn so far (rows x stream blocks), sparse and dense reads together.
        self.pieces_drawn = 0
        #: Sites per window that mosaic decoders read at a time (`genome.store`): a window
        #: reads every row its segments name in every stream block it overlaps, so narrow
        #: windows draw fewer pieces, at more per-window overhead.
        self.decode_width = DECODE_WIDTH

    # -- shape ------------------------------------------------------------------------------

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        """Always True: alleles are drawn on demand."""
        return True

    @property
    def n_blocks(self) -> int:
        """Number of stream blocks."""
        return int(self._starts.shape[0])

    @property
    def nbytes(self) -> int:
        """Bytes held: block states, thresholds and the piece cache."""
        return int(self._states.nbytes + self._thr.nbytes + self._full.nbytes
                   + self._row_thr.nbytes + self._cached
                   + (self._bulk.nbytes if self._bulk is not None else 0))

    @property
    def cached_bytes(self) -> int:
        """Bytes held by the piece cache."""
        return int(self._cached)

    def clear_cache(self) -> None:
        """Drop every cached piece and the kept matrix."""
        self._cache.clear()
        self._cached = 0
        self._bulk = None

    # -- bulk -------------------------------------------------------------------------------

    @property
    def bulk(self) -> bool:
        """Whether the whole matrix is kept (after bulk reads)."""
        return self._bulk is not None

    def _maybe_bulk(self) -> bool:
        """Keep the whole matrix when reads have drawn enough pieces and it fits the bound;
        True if it is kept (so reads are served from it)."""
        if self._bulk is not None:
            return True
        if self._bulk_building or not self.bulk_bytes:
            return False
        if self.pieces_drawn < BULK_TRIGGER * self._n_haps * self.n_blocks:
            return False
        if self._n_haps * ((self._n_sites + 7) // 8) > self.bulk_bytes:
            self.bulk_bytes = 0                  # does not fit: stop asking
            return False
        self._bulk_building = True
        try:
            k, m = self._n_haps, self._n_sites
            bits = np.empty((k, (m + 7) // 8), dtype=np.uint8)
            step = max(1, _SWEEP_BYTES // max(m, 1))
            blocks = np.arange(self.n_blocks, dtype=np.int64)
            for r0 in range(0, k, step):
                r1 = min(k, r0 + step)
                bits[r0:r1] = np.packbits(self._read(np.arange(r0, r1), blocks), axis=1)
            self._bulk = FounderHaplotypes.from_packed(bits, m, copy=False)
        finally:
            self._bulk_building = False
        self._cache.clear()
        self._cached = 0
        return True

    # -- drawing ----------------------------------------------------------------------------

    def _block_of(self, sites: np.ndarray) -> np.ndarray:
        return np.searchsorted(self._starts, sites, side="right") - 1

    def _cols(self, blocks: np.ndarray) -> np.ndarray:
        w = self._widths[blocks]
        return np.concatenate([[0], np.cumsum(w)[:-1]]).astype(np.int64)

    def _sweep(self, r0: int, r1: int, blocks: np.ndarray) -> np.ndarray:
        """Rows ``r0:r1`` in ``blocks``, drawn in one sweep per block: (r1 - r0, W) uint8."""
        out = np.empty((r1 - r0, int(self._widths[blocks].sum())), dtype=np.uint8)
        _draw_range(self._states, self._starts, self._widths, blocks, self._cols(blocks),
                    np.int64(r0), np.int64(r1), self._row_thr, self._thr, self._full,
                    self._stream.dxsm, out)
        self.pieces_drawn += (r1 - r0) * blocks.shape[0]
        return out

    def _tables(self):
        """Jump tables by row offset for each even block width (built once)."""
        if self._jump_tables is None:
            even = np.unique(self._widths[self._widths % 2 == 0]).astype(np.int64)
            lo = np.empty((even.shape[0], _RADIX, 4), dtype=np.uint64)
            hi = np.empty((even.shape[0], (self._n_haps + _RADIX - 1) // _RADIX, 4),
                          dtype=np.uint64)
            _radix_tables(even, self._states[0, 2], self._states[0, 3], self._stream.dxsm, lo, hi)
            self._jump_tables = even, lo, hi
        return self._jump_tables

    def _jump(self, rows: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        """Rows ``rows`` in ``blocks``, each piece jumped to: (len(rows), W) uint8."""
        even, lo, hi = self._tables()
        w = self._widths[blocks]
        wclass = np.full(blocks.shape[0], -1, dtype=np.int64)
        m = w % 2 == 0
        wclass[m] = np.searchsorted(even, w[m])
        out = np.empty((rows.shape[0], int(w.sum())), dtype=np.uint8)
        _draw_table(self._states, self._starts, self._widths, rows, blocks, self._cols(blocks),
                    wclass, lo, hi, self._row_thr, self._thr, self._full, self._stream.dxsm, out)
        self.pieces_drawn += rows.shape[0] * blocks.shape[0]
        return out

    def _draw(self, rows: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        """Sorted unique ``rows`` in ``blocks``, without the cache."""
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        if r1 - r0 <= 2 * rows.shape[0]:         # dense enough: sweep the span
            out = self._sweep(r0, r1, blocks)
            return out if r1 - r0 == rows.shape[0] else out[rows - r0]
        return self._jump(rows, blocks)

    def _pieces(self, rows: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        """Alleles of sorted unique ``rows`` over stream ``blocks`` (sorted, unique):
        (len(rows), sum of the blocks' widths) uint8, read through the cache when it fits."""
        if rows.shape[0] == 0 or blocks.shape[0] == 0:
            return np.zeros((rows.shape[0], int(self._widths[blocks].sum())), dtype=np.uint8)
        need = rows.shape[0] * int(((self._widths[blocks] + 7) // 8).sum())
        if 2 * need > self.cache_bytes:
            return self._draw(rows, blocks)
        # rows missing from each block's cache entry
        miss_rows, miss_blocks = [], []
        fresh = True                             # no block has a cache entry yet
        for i in blocks.tolist():
            ent = self._cache.get(i)
            if ent is None:
                miss = rows
            else:
                fresh = False
                pos = np.searchsorted(ent[0], rows)
                pos[pos == ent[0].shape[0]] = 0
                miss = rows[ent[0][pos] != rows]
            if miss.shape[0]:
                miss_rows.append(miss)
                miss_blocks.append(i)
        if miss_blocks:
            u = np.unique(np.concatenate(miss_rows))
            mb = np.asarray(miss_blocks, dtype=np.int64)
            drawn = self._draw(u, mb)
            col = 0
            for i in miss_blocks:
                w = int(self._widths[i])
                self._store(i, u, drawn[:, col:col + w])
                col += w
            if fresh:                            # drawn is the answer: same rows and blocks
                self._evict()
                return drawn
        out = np.empty((rows.shape[0], int(self._widths[blocks].sum())), dtype=np.uint8)
        col = 0
        for i in blocks.tolist():
            w = int(self._widths[i])
            crow, cbits = self._cache[i]
            self._cache.move_to_end(i)
            pos = np.searchsorted(crow, rows)
            out[:, col:col + w] = np.unpackbits(cbits[pos], axis=1, count=w)
            col += w
        self._evict()
        return out

    def _store(self, i: int, rows: np.ndarray, alleles: np.ndarray) -> None:
        bits = np.packbits(alleles, axis=1)
        ent = self._cache.get(i)
        if ent is not None:
            crow, cbits = ent
            new = ~np.isin(rows, crow, assume_unique=True)
            rows = np.concatenate([crow, rows[new]])
            bits = np.concatenate([cbits, bits[new]])
            order = np.argsort(rows, kind="stable")
            rows, bits = rows[order], bits[order]
            self._cached -= crow.nbytes + cbits.nbytes
        self._cache[i] = (rows, bits)
        self._cache.move_to_end(i)
        self._cached += rows.nbytes + bits.nbytes

    def _evict(self) -> None:
        while self._cached > self.cache_bytes and self._cache:
            _, (crow, cbits) = self._cache.popitem(last=False)
            self._cached -= crow.nbytes + cbits.nbytes

    def _read(self, rows, block_list: np.ndarray) -> np.ndarray:
        """Unique sorted blocks ``block_list``, rows ``rows`` (any order, repeats; None: all):
        (len(rows), sum of widths) uint8."""
        if rows is None:
            urows, inv = np.arange(self._n_haps, dtype=np.int64), None
        else:
            urows, inv = np.unique(rows, return_inverse=True)
            if urows.shape[0] == rows.shape[0]:
                inv = None if np.array_equal(urows, rows) else inv
        # slabs of blocks that bound the temporary
        parts = []
        per = max(1, _SWEEP_BYTES // max(1, urows.shape[0] * int(self._widths[block_list].max())))
        for s in range(0, block_list.shape[0], per):
            parts.append(self._pieces(urows, block_list[s:s + per]))
        out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        return out if inv is None else out[inv.reshape(-1)]

    # -- reads ------------------------------------------------------------------------------

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        """Alleles at sites ``start:stop`` as (K, stop-start) uint8 (rows ``rows`` if given)."""
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if self._maybe_bulk():
            return self._bulk.block(start, stop, rows)
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        if stop == start or k == 0:
            return np.zeros((k, stop - start), dtype=np.uint8)
        b0, b1 = self._block_of(np.array([start, stop - 1]))
        blocks = np.arange(b0, b1 + 1, dtype=np.int64)
        out = self._read(rows, blocks)
        off = start - int(self._starts[b0])
        if off or out.shape[1] != stop - start:
            out = np.ascontiguousarray(out[:, off:off + stop - start])
        return out

    def take(self, sites, rows=None) -> np.ndarray:
        """Alleles at the given sites as (K, len(sites)) uint8 (rows ``rows`` if given)."""
        if self._maybe_bulk():
            return self._bulk.take(sites, rows)
        sites = _as_index(sites, self._n_sites, "sites")
        if rows is not None:
            rows = _as_index(rows, self._n_haps, "rows")
        k = self._n_haps if rows is None else rows.shape[0]
        out = np.empty((k, sites.shape[0]), dtype=np.uint8)
        if sites.shape[0] == 0 or k == 0:
            return out
        blk = self._block_of(sites)
        if rows is None or (rows.shape[0] and np.all(np.diff(rows) == 1)):
            # a run of consecutive rows: one sweep per block, storing only the sites asked for
            r0 = 0 if rows is None else int(rows[0])
            order = np.argsort(blk, kind="stable")
            ublocks, first = np.unique(blk[order], return_index=True)
            ptr = np.append(first, order.shape[0]).astype(np.int64)
            jpos = (sites[order] - self._starts[blk[order]]).astype(np.int64)
            _sweep_select(self._states, self._starts, self._widths, ublocks.astype(np.int64), ptr,
                          jpos, order.astype(np.int64), np.int64(r0), np.int64(r0 + k),
                          self._row_thr, self._thr, self._full, self._stream.dxsm, out)
            self.pieces_drawn += k * ublocks.shape[0]
            return out
        ublocks = np.unique(blk)
        # slabs of blocks bounding the temporary (k rows x the slab's widths)
        per = max(1, _SWEEP_BYTES // max(1, k * int(self._widths.max())))
        for s in range(0, ublocks.shape[0], per):
            sb = ublocks[s:s + per]
            got = self._read(rows, sb)
            cols = self._cols(sb)
            sel = np.flatnonzero((blk >= sb[0]) & (blk <= sb[-1]))
            sel = sel[np.isin(blk[sel], sb)]
            j = cols[np.searchsorted(sb, blk[sel])] + (sites[sel] - self._starts[blk[sel]])
            out[:, sel] = got[:, j]
        return out

    # -- frequencies ------------------------------------------------------------------------

    def allele_freq(self, sites=None) -> np.ndarray:
        """Float64 realized frequency of allele 1 over the ``K`` founder haplotypes: at every
        site (``(M,)``, the default) or at ``sites`` (an int array).

        Counts every haplotype in the stream blocks that hold the sites asked for, in one
        sweep per block (nothing stored but the counts); counted blocks are kept, so asking
        again costs nothing. The founders' reference frequency ``p0`` is not this but the
        model's root frequency (`Founders.freq`); this is for diagnostics and tests.
        """
        if sites is None:
            need = np.arange(self.n_blocks, dtype=np.int64)
        else:
            sites = _as_index(sites, self._n_sites, "sites")
            need = np.unique(self._block_of(sites)).astype(np.int64)
        if self._counted is None:
            self._counts = np.zeros(self._n_sites, dtype=np.int64)
            self._counted = np.zeros(self.n_blocks, dtype=bool)
        need = need[~self._counted[need]]
        if need.size:
            _count_blocks(self._states, self._starts, self._widths, need,
                          np.int64(self._n_haps), self._row_thr, self._thr, self._full,
                          self._stream.dxsm, self._counts)
            self._counted[need] = True
        c = self._counts if sites is None else self._counts[sites]
        return c / self._n_haps

    def materialize(self, packed: bool | None = None) -> FounderHaplotypes:
        """The same alleles in an eager `FounderHaplotypes` (draws everything)."""
        k, m = self._n_haps, self._n_sites
        if packed is None:
            packed = True
        if not packed:
            return FounderHaplotypes(self.block(0, m), packed=False)
        bits = np.empty((k, (m + 7) // 8), dtype=np.uint8)
        step = max(1, _SWEEP_BYTES // max(m, 1))
        for r0 in range(0, k, step):
            r1 = min(k, r0 + step)
            bits[r0:r1] = np.packbits(self.block(0, m, np.arange(r0, r1)), axis=1)
        return FounderHaplotypes.from_packed(bits, m, copy=False)

    def __repr__(self) -> str:
        return (f"LazyFounderHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"blocks={self.n_blocks}, cached={self._cached} B)")


# ---------------------------------------------------------------------------------------------
# Building lazy founders
# ---------------------------------------------------------------------------------------------

def lazy_eligible(spec, rng: np.random.Generator | None = None) -> bool:
    """Whether ``spec`` can draw its founders on demand: `Copying`, or a frequency model
    (`Independent`, `Structured`) whose allele stream (spawned from ``rng``) can jump."""
    from .base import _FrequencyModel
    from .copying import Copying

    if isinstance(spec, Copying):
        return True
    if not isinstance(spec, _FrequencyModel):
        return False
    if rng is not None and type(rng.bit_generator) not in (np.random.PCG64, np.random.PCG64DXSM):
        return False
    return True


def lazy_founders(spec, map: GenomeMap, rng: np.random.Generator, *,
                  packed: bool | None = None, cache_bytes: int = CACHE_BYTES,
                  bulk_bytes: int = BULK_BYTES,
                  max_admixed_bytes: int = MAX_ADMIXED_BYTES):
    """Founders of ``spec`` on ``map`` with alleles drawn on demand, or None if not eligible.

    Takes ``rng`` as ``spec.generate`` would and gives the same founders (same layout, demes,
    attributes, alleles and reference frequencies ``freq``, the model's root ones).

    Returns None, leaving ``rng`` untouched, when `lazy_eligible` is False. Admixed founders
    whose per-row thresholds (5 bytes per haplotype row and site) would exceed
    ``max_admixed_bytes`` are drawn eagerly from the same substreams (``packed`` applies
    then), so the result is always the founders of ``spec.generate(map, rng)``.
    """
    from .copying import Copying

    if not lazy_eligible(spec, rng):
        return None
    if isinstance(spec, Copying):
        f = spec.generate(map, rng, lazy=True)
        f.haplotypes.bulk_bytes = int(bulk_bytes)
        return f
    r_layout, r_freq, r_alleles = rng.spawn(3)
    layout = spec._layout(r_layout)
    if layout.n_admixed and 2 * layout.n_admixed * map.n_sites * 5 > max_admixed_bytes:
        return spec._generate_from(map, layout, r_freq, r_alleles, packed)
    stream = _pcg._stream_from(spec, map.n_sites, layout, r_freq, r_alleles)
    return layout.founders(LazyFounderHaplotypes(stream, cache_bytes=cache_bytes,
                                                    bulk_bytes=bulk_bytes),
                           stream.root_freq)
