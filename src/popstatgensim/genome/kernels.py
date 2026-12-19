"""Numba kernels of the genome layer.

Every kernel takes and returns plain arrays and draws no random numbers: randomness is drawn
with numpy in the calling module and passed in. The exceptions are `gamma_crossovers`, which
draws from the numpy generator it is given, and the keyed-crossover kernels, which run their own
counter-based generator (numpy's Philox4x64-10, bit for bit) per gamete. Positions are ticks on the genome's integer
axis (``GenomeMap.ticks``); a switch or segment start *at* tick ``x`` applies to every position
``>= x``.

CSR conventions used throughout: row ``r`` of a CSR array owns ``values[offsets[r]:offsets[r+1]]``.
A mosaic row (one haplotype) is a list of segments; segment ``s`` copies founder haplotype
``founder[s]`` on ``[left[s], left[s+1])`` (the last segment runs to the end of the genome), and
the first segment of every row starts at tick 0.

Each kernel has a plain numpy/Python reference implementation in ``tests/genome``.
"""

from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic

# A tick sentinel above every uint32 tick, compared in int64.
_BIG = np.int64(1) << np.int64(40)


# ---------------------------------------------------------------------------------------------
# Binary searches on sorted ranges
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def _upper_bound(a, lo, hi, x):
    """First index ``i`` in ``[lo, hi)`` with ``a[i] > x`` (``hi`` when none)."""
    while lo < hi:
        mid = (lo + hi) >> 1
        if np.int64(a[mid]) <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _lower_bound(a, lo, hi, x):
    """First index ``i`` in ``[lo, hi)`` with ``a[i] >= x`` (``hi`` when none)."""
    while lo < hi:
        mid = (lo + hi) >> 1
        if np.int64(a[mid]) < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _segment_at(left, s, s1, t):
    """Index of the segment of a mosaic row containing tick ``t``, searching from segment ``s``.

    ``left[s] <= t`` must hold. Checks the next segment before falling back to a binary search,
    since a scan over sorted sites usually moves to the adjacent segment.
    """
    if s + 1 >= s1 or np.int64(left[s + 1]) > t:
        return s
    if s + 2 >= s1 or np.int64(left[s + 2]) > t:
        return s + 1
    return _upper_bound(left, s + 2, s1, t) - 1


@njit(cache=True)
def build_tick_index(ticks, shift, table):
    """Fill ``table[b]`` = first ``j`` with ``ticks[j] >= ticks[0] + (b << shift)``.

    A bucket index over sorted ticks: with about one bucket per site, `_tick_lower_bound` needs
    one or two probes instead of a binary search over the whole block.
    """
    w = ticks.shape[0]
    base = np.int64(ticks[0])
    j = 0
    for b in range(table.shape[0]):
        thr = base + (np.int64(b) << shift)
        while j < w and np.int64(ticks[j]) < thr:
            j += 1
        table[b] = j


@njit(cache=True)
def _tick_lower_bound(ticks, table, shift, x):
    """First ``j`` with ``ticks[j] >= x``, using the bucket index built by `build_tick_index`."""
    base = np.int64(ticks[0])
    if x <= base:
        return 0
    b = (x - base) >> shift
    if b >= table.shape[0] - 1:
        return ticks.shape[0]
    return _lower_bound(ticks, table[b], table[b + 1], x)


# ---------------------------------------------------------------------------------------------
# Transmission records
# ---------------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def assemble_switches(counts, u, u_off, bnd, chrom_ticks, start, ub_off, buf, n_out):
    """Turn pre-drawn crossover counts and uniforms into per-gamete sorted switch lists.

    Parameters
    ----------
    counts : (G, C) int array
        Crossovers of gamete ``g`` on chromosome ``c``.
    u : (sum(counts),) float64
        Uniforms in [0, 1), gamete-major then chromosome-major (the order of ``counts.ravel()``).
    u_off : (G,) int64
        Index in ``u`` of gamete ``g``'s first uniform.
    bnd : (G, C-1) uint8
        1 where the strand switches at the start of chromosome ``c+1``.
    chrom_ticks : (C+1,) uint32
        Chromosome boundaries on the tick axis.
    start : (G,) uint8
        Starting strands; updated in place when a switch lands on tick 0 (folded into the start).
    ub_off : (G,) int64
        Offset of gamete ``g``'s scratch space in ``buf`` (an upper bound on its switch count).
    buf : uint32 scratch, written
        On return gamete ``g``'s final switches are ``buf[ub_off[g]:ub_off[g]+n_out[g]]``.
    n_out : (G,) int64, written
        Number of switches kept per gamete after canceling coincident pairs.
    """
    n_g = counts.shape[0]
    n_c = counts.shape[1]
    for g in prange(n_g):
        w0 = ub_off[g]
        n = 0
        ui = u_off[g]
        for c in range(n_c):
            lo = np.int64(chrom_ticks[c])
            width = np.int64(chrom_ticks[c + 1]) - lo
            if c > 0 and bnd[g, c - 1] != 0:
                buf[w0 + n] = lo
                n += 1
            first = n
            for _ in range(counts[g, c]):
                off = np.int64(u[ui] * width)
                if off >= width:
                    off = width - 1
                x = lo + off
                ui += 1
                # insertion sort within this chromosome (a handful of crossovers)
                p = n
                while p > first and np.int64(buf[w0 + p - 1]) > x:
                    buf[w0 + p] = buf[w0 + p - 1]
                    p -= 1
                buf[w0 + p] = x
                n += 1
        # cancel coincident switches in pairs; a surviving switch at tick 0 flips the start
        s = start[g]
        m = 0
        i = 0
        while i < n:
            x = buf[w0 + i]
            j = i + 1
            while j < n and buf[w0 + j] == x:
                j += 1
            if (j - i) & 1:
                if x == 0:
                    s ^= 1
                else:
                    buf[w0 + m] = x
                    m += 1
            i = j
        start[g] = s
        n_out[g] = m


@njit(cache=True, parallel=True)
def compact_rows(buf, src_off, offsets, out):
    """Copy row ``r`` from ``buf[src_off[r]:...]`` to ``out[offsets[r]:offsets[r+1]]``."""
    for r in prange(offsets.shape[0] - 1):
        a = src_off[r]
        b = offsets[r]
        for k in range(offsets[r + 1] - b):
            out[b + k] = buf[a + k]


@njit(cache=True)
def check_transmission(start, offsets, switches):
    """First failing check of a transmission record (uint8 ``start``, int64 ``offsets``, uint32
    ``switches``; shapes and the end offsets already checked), in the order of
    `Transmission.__post_init__`: 1 offsets decrease, 2 a start above 1, 3 a switch at tick 0,
    4 switches not strictly increasing within a gamete; 0 when the record is valid."""
    g = start.shape[0]
    for q in range(g):
        if offsets[q + 1] < offsets[q]:
            return 1
    for q in range(g):
        if start[q] > 1:
            return 2
    for i in range(switches.shape[0]):
        if switches[i] == 0:
            return 3
    for q in range(g):
        for i in range(offsets[q] + 1, offsets[q + 1]):
            if switches[i] <= switches[i - 1]:
                return 4
    return 0


@njit(cache=True, parallel=True)
def csr_take(offsets, values, rows, new_offsets, out):
    """Gather CSR rows: ``out`` row ``i`` is ``values`` row ``rows[i]``."""
    for i in prange(rows.shape[0]):
        a = offsets[rows[i]]
        b = new_offsets[i]
        for k in range(new_offsets[i + 1] - b):
            out[b + k] = values[a + k]


# ---------------------------------------------------------------------------------------------
# Mosaic composition
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def _compose_one(p_off, p_left, p_founder, h_a, h_b, sw, k0, k1, out_left, out_founder, w0, write):
    """Compose one gamete; return its number of output segments (and write them if ``write``).

    The gamete copies parent haplotype ``h_a`` on ``[0, sw[k0])``, ``h_b`` on
    ``[sw[k0], sw[k0+1])``, and so on. Output segments with equal adjacent founders are merged.
    """
    a1 = p_off[h_a + 1]
    b1 = p_off[h_b + 1]
    ptr_a = p_off[h_a]          # segment of h_a containing the current position
    ptr_b = p_off[h_b]
    cur = 0
    pos = np.int64(0)
    last = np.int64(-1)
    n = 0
    k = k0
    while True:
        if k < k1:
            nxt = np.int64(sw[k])
        else:
            nxt = _BIG
        if cur == 0:
            s = ptr_a
            e = a1
        else:
            s = ptr_b
            e = b1
        while s + 1 < e and np.int64(p_left[s + 1]) <= pos:
            s += 1
        f = np.int64(p_founder[s])
        if f != last:
            if write:
                out_left[w0 + n] = pos
                out_founder[w0 + n] = f
            n += 1
            last = f
        s += 1
        while s < e and np.int64(p_left[s]) < nxt:
            f = np.int64(p_founder[s])
            if f != last:
                if write:
                    out_left[w0 + n] = p_left[s]
                    out_founder[w0 + n] = f
                n += 1
                last = f
            s += 1
        s -= 1
        if cur == 0:
            ptr_a = s
        else:
            ptr_b = s
        if k >= k1:
            break
        pos = nxt
        cur ^= 1
        k += 1
    return n


@njit(cache=True, parallel=True)
def compose_count(p_off, p_left, p_founder, pog, start, t_off, sw, counts):
    """Pass 1 of `compose`: number of output segments of every gamete."""
    dummy_l = np.empty(0, dtype=np.uint32)
    dummy_f = np.empty(0, dtype=np.int32)
    for q in prange(pog.shape[0]):
        h_a = 2 * pog[q] + start[q]
        h_b = 2 * pog[q] + 1 - start[q]
        counts[q] = _compose_one(p_off, p_left, p_founder, h_a, h_b, sw, t_off[q], t_off[q + 1],
                                 dummy_l, dummy_f, 0, False)


@njit(cache=True, parallel=True)
def compose_fill(p_off, p_left, p_founder, pog, start, t_off, sw, out_off, out_left, out_founder):
    """Pass 2 of `compose`: write the segments at the offsets computed from pass 1."""
    for q in prange(pog.shape[0]):
        h_a = 2 * pog[q] + start[q]
        h_b = 2 * pog[q] + 1 - start[q]
        _compose_one(p_off, p_left, p_founder, h_a, h_b, sw, t_off[q], t_off[q + 1],
                     out_left, out_founder, out_off[q], True)


# ---------------------------------------------------------------------------------------------
# Tracing back (MosaicStore: the mosaics of a few individuals of a deep pedigree)
#
# A haplotype being traced is a list of pieces tiling the genome, each held by an ancestral
# haplotype (``holder >= 0``, a global haplotype id ``2 * individual + strand``) or resolved to a
# founder haplotype ``f`` (``holder = -(f + 1)``). One step takes every piece held in one
# generation to the parents' strands the holder's gamete copied there, or, when the holder's
# mosaic is at hand, to the founders of that mosaic. Adjacent pieces with the same holder are
# merged as they are written, so once every piece is resolved the pieces are the haplotype's
# minimal mosaic: what composing forward gives.
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def trace_mark(holder, h0, h1, mark):
    """``mark[h - h0] = 1`` for every pending holder ``h`` in ``[h0, h1)``."""
    for i in range(holder.shape[0]):
        h = np.int64(holder[i])
        if h >= h0 and h < h1:
            mark[h - h0] = 1


@njit(cache=True)
def _trace_row(p0, p1, lo, holder, h0, h1, founders, amap, r_off, r_left, r_founder,
               tab, sw, out_lo, out_holder, w0, write, limit):
    n = 0
    last = np.int64(0)
    for i in range(p0, p1):
        a = np.int64(lo[i])
        b = np.int64(lo[i + 1]) if i + 1 < p1 else _BIG
        h = np.int64(holder[i])
        if h < 0 or h < h0 or h >= h1:
            # not held in this generation: copied as it is
            if n == 0 or h != last:
                if write and w0 + n < limit:
                    out_lo[w0 + n] = a
                    out_holder[w0 + n] = h
                n += 1
                last = h
            continue
        lh = h - h0
        if founders:
            v = -(h + 1)
            if n == 0 or v != last:
                if write and w0 + n < limit:
                    out_lo[w0 + n] = a
                    out_holder[w0 + n] = v
                n += 1
                last = v
            continue
        rr = amap[lh >> 1] if amap.shape[0] else np.int64(-1)
        if rr >= 0:
            # the holder's mosaic is at hand: its founders on [a, b)
            row = 2 * rr + (lh & 1)
            s = _upper_bound(r_left, r_off[row], r_off[row + 1], a) - 1
            v = -(np.int64(r_founder[s]) + 1)
            if n == 0 or v != last:
                if write and w0 + n < limit:
                    out_lo[w0 + n] = a
                    out_holder[w0 + n] = v
                n += 1
                last = v
            s += 1
            e = r_off[row + 1]
            while s < e and np.int64(r_left[s]) < b:
                v = -(np.int64(r_founder[s]) + 1)
                if v != last:
                    if write and w0 + n < limit:
                        out_lo[w0 + n] = r_left[s]
                        out_holder[w0 + n] = v
                    n += 1
                    last = v
                s += 1
            continue
        # the strands of the parent that the holder's gamete copied on [a, b)
        base = tab[lh, 0]
        k0, k1 = tab[lh, 2], tab[lh, 3]
        j = _upper_bound(sw, k0, k1, a)
        strand = (tab[lh, 1] + (j - k0)) & 1
        v = base + strand
        if n == 0 or v != last:
            if write and w0 + n < limit:
                out_lo[w0 + n] = a
                out_holder[w0 + n] = v
            n += 1
            last = v
        while j < k1 and np.int64(sw[j]) < b:
            strand ^= 1
            v = base + strand
            if v != last:
                if write and w0 + n < limit:
                    out_lo[w0 + n] = sw[j]
                    out_holder[w0 + n] = v
                n += 1
                last = v
            j += 1
    return n


@njit(cache=True, parallel=True)
def trace_count(p_off, lo, holder, h0, h1, founders, amap, r_off, r_left, r_founder, tab, sw,
                counts):
    """Pass 1 of a trace step: the number of pieces of every traced haplotype after it."""
    d_lo = np.empty(0, dtype=np.uint32)
    d_h = np.empty(0, dtype=np.int64)
    for k in prange(p_off.shape[0] - 1):
        counts[k] = _trace_row(p_off[k], p_off[k + 1], lo, holder, h0, h1, founders, amap,
                               r_off, r_left, r_founder, tab, sw, d_lo, d_h, 0, False, 0)


@njit(cache=True, parallel=True)
def trace_fill(p_off, lo, holder, h0, h1, founders, amap, r_off, r_left, r_founder, tab, sw,
               out_off, out_lo, out_holder):
    """Pass 2 of a trace step: write the pieces at the offsets from pass 1.

    Pieces held by haplotypes ``[h0, h1)`` (generation ``g``) move: with ``founders`` (``g`` is
    0) to founder ``h``; when ``amap[local individual] >= 0`` to the founders of that row of the
    mosaic ``(r_off, r_left, r_founder)``; else to the parent's strands: row ``tab[local
    haplotype]`` holds the parent's first haplotype id, the strand the gamete starts on and the
    range of its switches in ``sw`` (one row per holder, so a piece costs one random read
    before its switches).
    """
    for k in prange(p_off.shape[0] - 1):
        _trace_row(p_off[k], p_off[k + 1], lo, holder, h0, h1, founders, amap, r_off, r_left,
                   r_founder, tab, sw, out_lo, out_holder, out_off[k], True, out_lo.shape[0])


@njit(cache=True, parallel=True)
def trace_step(p_off, lo, holder, h0, h1, founders, amap, r_off, r_left, r_founder, tab, sw,
               blocks, cap_off, buf_lo, buf_holder, rstart, counts, overflow):
    """A trace step in one pass (`trace_fill` without the counting pass): rows
    ``blocks[b]:blocks[b+1]`` write their pieces, one row after another, into
    ``buf[cap_off[b]:cap_off[b+1]]``; ``rstart`` and ``counts`` give each row's place and
    count there. A block whose pieces do not fit sets ``overflow[b]`` (its rows are then
    redone by the caller)."""
    for b in prange(blocks.shape[0] - 1):
        w = cap_off[b]
        end = cap_off[b + 1]
        for k in range(blocks[b], blocks[b + 1]):
            c = _trace_row(p_off[k], p_off[k + 1], lo, holder, h0, h1, founders, amap, r_off,
                           r_left, r_founder, tab, sw, buf_lo, buf_holder, w, True, end)
            if w + c > end:
                overflow[b] = 1
                break
            rstart[k] = w
            counts[k] = c
            w += c


@njit(cache=True, parallel=True)
def trace_gather(rstart, counts, buf_lo, buf_holder, off, out_lo, out_holder):
    """Copy each row's pieces from the step's buffer to ``out[off[k]:off[k+1]]``."""
    for k in prange(counts.shape[0]):
        a = rstart[k]
        o = off[k]
        for i in range(counts[k]):
            out_lo[o + i] = buf_lo[a + i]
            out_holder[o + i] = buf_holder[a + i]


# ---------------------------------------------------------------------------------------------
# Mutated sites (flips) carried through meiosis
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def _flips_one(pf_off, pf_site, ticks, h_a, h_b, sw, k0, k1, m_site, m0, m1, out, w0, write):
    """Flips of one gamete; return their number (and write them if ``write``).

    The gamete inherits the flips of parent haplotype ``h_a`` at sites with tick in
    ``[0, sw[k0])``, of ``h_b`` on ``[sw[k0], sw[k0+1])``, and so on, and its own mutations
    ``m_site[m0:m1]`` flip their sites once more (a site flipped twice is not flipped). Sites
    come out strictly increasing.
    """
    ia = pf_off[h_a]
    ea = pf_off[h_a + 1]
    ib = pf_off[h_b]
    eb = pf_off[h_b + 1]
    cur = 0
    pos = np.int64(0)
    k = k0
    j = m0
    n = 0
    while True:
        if k < k1:
            nxt = np.int64(sw[k])
        else:
            nxt = _BIG
        if cur == 0:
            i = ia
            e = ea
        else:
            i = ib
            e = eb
        while i < e and np.int64(ticks[pf_site[i]]) < pos:
            i += 1
        while i < e and np.int64(ticks[pf_site[i]]) < nxt:
            x = np.int64(pf_site[i])
            while j < m1 and np.int64(m_site[j]) < x:
                if write:
                    out[w0 + n] = m_site[j]
                n += 1
                j += 1
            if j < m1 and np.int64(m_site[j]) == x:
                j += 1
            else:
                if write:
                    out[w0 + n] = pf_site[i]
                n += 1
            i += 1
        if cur == 0:
            ia = i
        else:
            ib = i
        if k >= k1:
            break
        pos = nxt
        cur ^= 1
        k += 1
    while j < m1:
        if write:
            out[w0 + n] = m_site[j]
        n += 1
        j += 1
    return n


@njit(cache=True, parallel=True)
def compose_flips_count(pf_off, pf_site, ticks, pog, start, t_off, sw, m_off, m_site, counts):
    """Pass 1 of composing flips: number of flipped sites of every gamete."""
    dummy = np.empty(0, dtype=np.uint32)
    for q in prange(pog.shape[0]):
        h_a = 2 * pog[q] + start[q]
        h_b = 2 * pog[q] + 1 - start[q]
        counts[q] = _flips_one(pf_off, pf_site, ticks, h_a, h_b, sw, t_off[q], t_off[q + 1],
                               m_site, m_off[q], m_off[q + 1], dummy, 0, False)


@njit(cache=True, parallel=True)
def compose_flips_fill(pf_off, pf_site, ticks, pog, start, t_off, sw, m_off, m_site, out_off,
                       out):
    """Pass 2 of composing flips: write them at the offsets computed from pass 1."""
    for q in prange(pog.shape[0]):
        h_a = 2 * pog[q] + start[q]
        h_b = 2 * pog[q] + 1 - start[q]
        _flips_one(pf_off, pf_site, ticks, h_a, h_b, sw, t_off[q], t_off[q + 1],
                   m_site, m_off[q], m_off[q + 1], out, out_off[q], True)


@njit(cache=True, parallel=True)
def apply_flips(f_off, f_site, hap_rows, out_rows, cols, out, out_col0):
    """Flip decoded alleles at mutated sites.

    ``out[out_rows[i], k, out_col0 + x] ^= 1`` for every column ``x`` whose site ``cols[x]`` is
    a flipped site of mosaic row ``hap_rows[i, k]``. ``cols`` (w,) int64 is sorted (repeats
    allowed); ``out`` is (N, 2, *) uint8.
    """
    w = cols.shape[0]
    if w == 0:
        return
    lo_site = cols[0]
    hi_site = cols[w - 1]
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            b = f_off[h + 1]
            a = _lower_bound(f_site, f_off[h], b, lo_site)
            for idx in range(a, b):
                x = np.int64(f_site[idx])
                if x > hi_site:
                    break
                jj = _lower_bound(cols, 0, w, x)
                while jj < w and cols[jj] == x:
                    out[r, k, out_col0 + jj] ^= 1
                    jj += 1


@njit(cache=True, parallel=True)
def apply_flips_dosage(off, left, founder, f_off, f_site, hap_rows, out_rows, cols, ticks, F,
                       f_col0, row_of, out, out_col0):
    """Correct decoded dosages at mutated sites.

    For every column ``x`` whose site ``cols[x]`` is a flipped site of mosaic row
    ``hap_rows[i, k]``, the haplotype's allele is ``1 - a`` instead of its founder allele ``a``
    (read from ``F`` as in `decode_dosage`), so ``out[out_rows[i], out_col0 + x] += 1 - 2 a``.
    ``cols`` (w,) int64 is sorted (repeats allowed) and ``ticks`` are its sites' ticks.
    """
    w = cols.shape[0]
    if w == 0:
        return
    lo_site = cols[0]
    hi_site = cols[w - 1]
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            b = f_off[h + 1]
            a = _lower_bound(f_site, f_off[h], b, lo_site)
            s0 = off[h]
            s1 = off[h + 1]
            for idx in range(a, b):
                x = np.int64(f_site[idx])
                if x > hi_site:
                    break
                jj = _lower_bound(cols, 0, w, x)
                while jj < w and cols[jj] == x:
                    s = _upper_bound(left, s0 + 1, s1, np.int64(ticks[jj])) - 1
                    allele = F[row_of[founder[s]], f_col0 + jj]
                    if allele:
                        out[r, out_col0 + jj] -= 1
                    else:
                        out[r, out_col0 + jj] += 1
                    jj += 1


# ---------------------------------------------------------------------------------------------
# Decoding mosaics at sites
#
# Copy loops index with uint64 so numba emits no negative-index wraparound check, which lets
# LLVM vectorize them (about 4x faster than int64 indices). Mixed uint64/int64 arithmetic
# would promote to float64 in numba, so loop bounds are converted once, outside the loops.
# ---------------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def decode_haplotypes(off, left, founder, hap_rows, out_rows, ticks, tindex, tshift, F,
                      f_col0, row_of, out, out_col0):
    """Decode alleles of mosaic haplotypes at a block of sites.

    Parameters
    ----------
    off, left, founder : mosaic arrays
    hap_rows : (n, 2) int64
        Mosaic rows of the two haplotypes of each decoded individual.
    out_rows : (n,) int64
        Row of ``out`` receiving individual ``i``.
    ticks : (w,) uint32, non-decreasing
        Ticks of the block's sites.
    tindex, tshift : bucket index of ``ticks`` (`build_tick_index`)
    F : (R, *) uint8
        Founder alleles: block site ``x`` of founder haplotype ``f`` is
        ``F[row_of[f], f_col0 + x]``.
    f_col0 : int
    row_of : (K,) int32
    out : (N, 2, *) uint8, written at columns ``out_col0 + x``
    out_col0 : int
    """
    w = ticks.shape[0]
    if w == 0:
        return
    t0 = np.int64(ticks[0])
    fc = np.uint64(f_col0)
    oc = np.uint64(out_col0)
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            s1 = off[h + 1]
            s = _upper_bound(left, off[h] + 1, s1, t0) - 1
            j = 0
            while True:
                if s + 1 < s1:
                    jb = _tick_lower_bound(ticks, tindex, tshift, np.int64(left[s + 1]))
                else:
                    jb = w
                fr = row_of[founder[s]]
                dst = out[r, k]
                src = F[fr]
                for x in range(np.uint64(j), np.uint64(jb)):
                    dst[oc + x] = src[fc + x]
                j = jb
                if j >= w:
                    break
                s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))


@njit(cache=True, parallel=True)
def decode_dosage(off, left, founder, hap_rows, out_rows, ticks, tindex, tshift, F, f_col0,
                  row_of, out, out_col0):
    """As `decode_haplotypes`, but writes the sum of the two haplotypes: ``out`` is (N, *) uint8."""
    w = ticks.shape[0]
    if w == 0:
        return
    t0 = np.int64(ticks[0])
    fc = np.uint64(f_col0)
    oc = np.uint64(out_col0)
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        dst = out[r]
        for k in range(2):
            h = hap_rows[i, k]
            s1 = off[h + 1]
            s = _upper_bound(left, off[h] + 1, s1, t0) - 1
            j = 0
            while True:
                if s + 1 < s1:
                    jb = _tick_lower_bound(ticks, tindex, tshift, np.int64(left[s + 1]))
                else:
                    jb = w
                src = F[row_of[founder[s]]]
                if k == 0:
                    for x in range(np.uint64(j), np.uint64(jb)):
                        dst[oc + x] = src[fc + x]
                else:
                    for x in range(np.uint64(j), np.uint64(jb)):
                        dst[oc + x] += src[fc + x]
                j = jb
                if j >= w:
                    break
                s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))


@njit(cache=True, parallel=True)
def pack_dosages_bed(x, out, out_row0):
    """Pack ``(n, w)`` uint8 dosages (0/1/2) into SNP-major PLINK .bed bytes
    ``out[out_row0 : out_row0 + w, :ceil(n/4)]`` (2->00, 1->10, 0->11, padding->00)."""
    n, w = x.shape
    nb = out.shape[1]
    if n == 0 or w == 0:
        return
    n_tiles = (nb + 7) >> 3
    for tile_idx in prange(n_tiles):
        q0 = tile_idx << 3
        tq = nb - q0
        if tq > 8:
            tq = 8
        tile = np.empty((tq, w), dtype=np.uint8)
        for dt in range(tq):
            q = q0 + dt
            base_i = q << 2
            acc = tile[dt]
            row0 = x[base_i]
            for j in range(np.uint64(0), np.uint64(w)):
                d = row0[j]
                acc[j] = np.uint8((d ^ np.uint8(3)) - (d >> np.uint8(1)))
            for r in range(1, 4):
                i = base_i + r
                if i >= n:
                    break
                row_r = x[i]
                sh = np.uint8(2 * r)
                for j in range(np.uint64(0), np.uint64(w)):
                    d = row_r[j]
                    acc[j] |= np.uint8(((d ^ np.uint8(3)) - (d >> np.uint8(1))) << sh)
        for j in range(w):
            dst = out[out_row0 + j]
            for dt in range(tq):
                dst[q0 + dt] = tile[dt, j]


@njit(cache=True, parallel=True)
def decode_mosaic_bed(off, left, founder, hap_rows, inv_rows, ticks, tindex, tshift, F, f_col0,
                      row_of, out, out_row0):
    """Fused mosaic decode directly to SNP-major 2-bit PLINK .bed bytes in
    ``out[out_row0 : out_row0 + w, :ceil(n/4)]`` without an intermediate ``(n, w)`` array."""
    w = ticks.shape[0]
    n = inv_rows.shape[0]
    nb = out.shape[1]
    if w == 0 or n == 0:
        return
    t0 = np.int64(ticks[0])
    fc = np.uint64(f_col0)
    n_tiles = (nb + 7) >> 3
    for tile_idx in prange(n_tiles):
        q0 = tile_idx << 3
        tq = nb - q0
        if tq > 8:
            tq = 8
        tile = np.empty((tq, w), dtype=np.uint8)
        dos = np.empty(w, dtype=np.uint8)
        for dt in range(tq):
            q = q0 + dt
            base_i = q << 2
            acc = tile[dt]
            for r in range(4):
                i = base_i + r
                if i >= n:
                    break
                p = inv_rows[i]
                for k in range(2):
                    h = hap_rows[p, k]
                    s1 = off[h + 1]
                    s = _upper_bound(left, off[h] + 1, s1, t0) - 1
                    j = 0
                    while True:
                        if s + 1 < s1:
                            jb = _tick_lower_bound(ticks, tindex, tshift, np.int64(left[s + 1]))
                        else:
                            jb = w
                        src = F[row_of[founder[s]]]
                        if k == 0:
                            for x in range(np.uint64(j), np.uint64(jb)):
                                dos[x] = src[fc + x]
                        else:
                            for x in range(np.uint64(j), np.uint64(jb)):
                                dos[x] += src[fc + x]
                        j = jb
                        if j >= w:
                            break
                        s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))
                if r == 0:
                    for x in range(np.uint64(0), np.uint64(w)):
                        d = dos[x]
                        acc[x] = np.uint8((d ^ np.uint8(3)) - (d >> np.uint8(1)))
                else:
                    sh = np.uint8(2 * r)
                    for x in range(np.uint64(0), np.uint64(w)):
                        d = dos[x]
                        acc[x] |= np.uint8(((d ^ np.uint8(3)) - (d >> np.uint8(1))) << sh)
        for x in range(w):
            dst = out[out_row0 + x]
            for dt in range(tq):
                dst[q0 + dt] = tile[dt, x]


@njit(cache=True, parallel=True)
def decode_origin(off, left, founder, hap_rows, out_rows, ticks, tindex, tshift, out):
    """Founder haplotype id copied at each site: ``out`` is (N, 2, w) int32."""
    w = ticks.shape[0]
    if w == 0:
        return
    t0 = np.int64(ticks[0])
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            s1 = off[h + 1]
            s = _upper_bound(left, off[h] + 1, s1, t0) - 1
            j = 0
            dst = out[r, k]
            while True:
                if s + 1 < s1:
                    jb = _tick_lower_bound(ticks, tindex, tshift, np.int64(left[s + 1]))
                else:
                    jb = w
                f = founder[s]
                for x in range(np.uint64(j), np.uint64(jb)):
                    dst[x] = f
                j = jb
                if j >= w:
                    break
                s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))


@njit(cache=True)
def mark_founders(off, left, founder, hap_rows, t_lo, t_hi, mark):
    """Set ``mark[f] = 1`` for every founder whose segment overlaps ticks ``[t_lo, t_hi]``."""
    for i in range(hap_rows.shape[0]):
        for k in range(2):
            h = hap_rows[i, k]
            s1 = off[h + 1]
            s = _upper_bound(left, off[h] + 1, s1, t_lo) - 1
            while s < s1 and np.int64(left[s]) <= t_hi:
                mark[founder[s]] = 1
                s += 1


# ---------------------------------------------------------------------------------------------
# Dense store
# ---------------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def dense_apply_linked(P, pidx, start, t_off, sw, ticks, out):
    """Apply linked transmission records by segment copies on dense arrays.

    Gamete ``q`` (offspring ``q // 2``, haplotype ``q % 2``) copies parent ``P[pidx[q]]`` strand
    ``start[q]`` up to the first site whose tick is ``>=`` its first switch, then the other
    strand, and so on. ``P`` is (P, 2, M), ``out`` is (n, 2, M), ``ticks`` (M,) non-decreasing.
    Works for any element dtype (alleles or founder ids).
    """
    m = ticks.shape[0]
    for q in prange(pidx.shape[0]):
        dst = out[q >> 1, q & 1]
        p = pidx[q]
        s = np.int64(start[q])
        prev = 0
        for e in range(t_off[q], t_off[q + 1]):
            j = _lower_bound(ticks, prev, m, np.int64(sw[e]))
            src = P[p, s]
            for x in range(np.uint64(prev), np.uint64(j)):
                dst[x] = src[x]
            prev = j
            s ^= 1
        src = P[p, s]
        for x in range(np.uint64(prev), np.uint64(m)):
            dst[x] = src[x]


@njit(cache=True, parallel=True)
def dense_apply_unlinked(P, pidx, strand_bits, out):
    """Apply unlinked records: gamete ``q`` copies, at site ``x``, strand bit ``x`` of its row."""
    m = out.shape[2]
    one = np.uint64(1)
    three = np.uint64(3)
    seven = np.uint64(7)
    for q in prange(pidx.shape[0]):
        dst = out[q >> 1, q & 1]
        p = pidx[q]
        bits = strand_bits[q]
        src0 = P[p, 0]
        src1 = P[p, 1]
        for x in range(np.uint64(0), np.uint64(m)):
            b = (np.uint64(bits[x >> three]) >> (seven - (x & seven))) & one
            dst[x] = src1[x] if b else src0[x]


# ---------------------------------------------------------------------------------------------
# Drawing transmission records in blocks of gametes
#
# `draw_transmission` draws the uniforms of a chunk of gametes in blocks (the same numbers in
# the same order as one big draw) before the chromosome-boundary bits, so crossovers are placed
# first and the boundary switches merged in afterwards. Both steps give exactly the switch lists
# of `assemble_switches`.
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def gamma_crossovers(rng, morgans, sex, nu, counts, cap):
    """Crossovers of a gamma-renewal chiasma model (crossover interference), as counts and
    uniforms in the layout of the Haldane draw.

    For gamete ``g`` and chromosome ``c`` of length ``L = morgans[sex[g], c]`` Morgans, the
    chiasmata of the bivalent are a stationary renewal process with gamma(``nu``, rate
    ``2 nu``) spacings (2 per Morgan): the first at ``U * Gamma(nu + 1, 2 nu)`` (the forward
    recurrence time of a stationary process: a uniform fraction of a length-biased spacing),
    the next ones a gamma spacing further, up to ``L``. Each chiasma involves the gamete's
    chromatid with probability 1/2 (no chromatid interference) and is then a crossover, at
    position ``pos`` with uniform ``pos / L``. Draws, per gamete then chromosome (none on a
    chromosome of length 0): a uniform and a gamma for the first chiasma, then per chiasma a
    uniform (the coin) and a gamma (the next spacing).

    Writes ``counts`` (G, C) and returns the uniforms, gamete-major then by chromosome, in
    increasing order within a chromosome. ``cap`` is the initial capacity (grown as needed).
    """
    n_g = counts.shape[0]
    n_c = counts.shape[1]
    scale = 1.0 / (2.0 * nu)
    u = np.empty(max(cap, 16), dtype=np.float64)
    k = 0
    for g in range(n_g):
        s = sex[g]
        for c in range(n_c):
            length = morgans[s, c]
            n = 0
            if length > 0.0:
                pos = rng.random() * rng.gamma(nu + 1.0, scale)
                while pos < length:
                    if rng.random() < 0.5:
                        if k == u.shape[0]:
                            bigger = np.empty(2 * k, dtype=np.float64)
                            bigger[:k] = u[:k]
                            u = bigger
                        u[k] = pos / length
                        k += 1
                        n += 1
                    pos += rng.gamma(nu, scale)
            counts[g, c] = n
    return u[:k]


# ---------------------------------------------------------------------------------------------
# Keyed crossovers (MosaicStore(crossover_draw="keyed"); design section 4.4.2)
#
# Each gamete's meiosis is drawn from its own counter-based generator: numpy's Philox4x64-10
# with key ``(k0, k1)`` (the generation's key) and counter ``(0, 0, child, parent)``, so a
# gamete's crossovers are a pure function of (seed, generation, child, parent) and can be
# drawn for any set of gametes, in any order, with the same result. `philox_raw` reproduces
# ``numpy.random.Philox(counter=(0, 0, child, parent), key=(k0, k1)).random_raw()`` bit for bit
# and `_philox_double` its ``Generator.random()``; the distributions (Poisson by inversion, gamma
# by Marsaglia and Tsang) are this module's own.
# ---------------------------------------------------------------------------------------------

_S11 = np.uint64(11)
_PHILOX_M0 = np.uint64(0xD2E7470EE14C6C93)
_PHILOX_M1 = np.uint64(0xCA5A826395121157)
_PHILOX_W0 = np.uint64(0x9E3779B97F4A7C15)
_PHILOX_W1 = np.uint64(0xBB67AE8584CAA73B)
_TWO_M53 = 1.0 / 9007199254740992.0


@intrinsic
def _umulhi64(typingctx, a, b):
    """High 64 bits of the 128-bit product of two uint64 (one machine multiply)."""
    sig = types.uint64(types.uint64, types.uint64)

    def codegen(context, builder, signature, args):
        i128 = ir.IntType(128)
        p = builder.mul(builder.zext(args[0], i128), builder.zext(args[1], i128))
        return builder.trunc(builder.lshr(p, ir.Constant(i128, 64)), ir.IntType(64))

    return sig, codegen


@njit(cache=True, inline="always")
def _philox_round(x0, x1, x2, x3, k0, k1):
    """One Philox4x64 round (multipliers 0xD2E7470EE14C6C93 and 0xCA5A826395121157)."""
    hi0 = _umulhi64(_PHILOX_M0, x0)
    lo0 = _PHILOX_M0 * x0
    hi1 = _umulhi64(_PHILOX_M1, x2)
    lo1 = _PHILOX_M1 * x2
    return hi1 ^ x1 ^ k0, lo1, hi0 ^ x3 ^ k1, lo0


@njit(cache=True, inline="always")
def _philox_block(st):
    """Advance the counter and refill the buffer: ``st`` is a (11,) uint64 state
    ``[ctr0..3, key0, key1, buf0..3, pos]`` (numpy's Philox4x64-10: the counter is incremented
    before each block; ten rounds, unrolled, with the key bumped between them)."""
    c0 = st[0] + np.uint64(1)
    st[0] = c0
    if c0 == np.uint64(0):
        st[1] += np.uint64(1)
        if st[1] == np.uint64(0):
            st[2] += np.uint64(1)
            if st[2] == np.uint64(0):
                st[3] += np.uint64(1)
    x0, x1, x2, x3 = st[0], st[1], st[2], st[3]
    k0, k1 = st[4], st[5]
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    k0 += _PHILOX_W0
    k1 += _PHILOX_W1
    x0, x1, x2, x3 = _philox_round(x0, x1, x2, x3, k0, k1)
    st[6] = x0
    st[7] = x1
    st[8] = x2
    st[9] = x3
    st[10] = np.uint64(0)


@njit(cache=True, inline="always")
def _philox_init(st, k0, k1, child, parent):
    st[0] = np.uint64(0)
    st[1] = np.uint64(0)
    st[2] = np.uint64(child)
    st[3] = np.uint64(parent)
    st[4] = k0
    st[5] = k1
    st[10] = np.uint64(4)          # empty buffer: the first draw advances the counter


@njit(cache=True, inline="always")
def _philox_next(st):
    if st[10] >= np.uint64(4):
        _philox_block(st)
    out = st[6 + np.int64(st[10])]
    st[10] += np.uint64(1)
    return out


@njit(cache=True, inline="always")
def _philox_double(st):
    """A uniform on [0, 1) as numpy's ``Generator.random()``."""
    return np.float64(_philox_next(st) >> _S11) * _TWO_M53


@njit(cache=True)
def philox_raw(k0, k1, child, parent, n):
    """The first ``n`` raw 64-bit outputs of the keyed generator (a reference for tests)."""
    st = np.zeros(11, dtype=np.uint64)
    _philox_init(st, np.uint64(k0), np.uint64(k1), child, parent)
    out = np.empty(n, dtype=np.uint64)
    for i in range(n):
        out[i] = _philox_next(st)
    return out


@njit(cache=True, inline="always")
def _keyed_normal(st, fs):
    """A standard normal (Marsaglia's polar method: one of each accepted pair returned, the
    other kept in ``fs`` for the next call)."""
    if fs[0] != 0.0:
        fs[0] = 0.0
        return fs[1]
    while True:
        x = 2.0 * _philox_double(st) - 1.0
        y = 2.0 * _philox_double(st) - 1.0
        r2 = x * x + y * y
        if 0.0 < r2 < 1.0:
            break
    f = np.sqrt(-2.0 * np.log(r2) / r2)
    fs[1] = y * f
    fs[0] = 1.0
    return x * f


@njit(cache=True, inline="always")
def _keyed_gamma(st, fs, shape, scale):
    """A gamma(``shape``, ``scale``) variate (Marsaglia and Tsang 2000; for shape < 1 a
    gamma(shape + 1) times ``U ** (1 / shape)``)."""
    boost = 1.0
    a = shape
    if a < 1.0:
        boost = (1.0 - _philox_double(st)) ** (1.0 / a)
        a += 1.0
    d = a - 1.0 / 3.0
    c = 1.0 / np.sqrt(9.0 * d)
    while True:
        x = _keyed_normal(st, fs)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        u = 1.0 - _philox_double(st)    # one uniform on (0, 1] for both tests
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2:
            return d * v * scale * boost
        if np.log(u) < 0.5 * x2 + d * (1.0 - v + np.log(v)):
            return d * v * scale * boost


#: Largest mean `_keyed_poisson` inverts with one uniform; a larger mean is split into pieces
#: of at most this size (``exp(-lam)`` underflows near 745).
_POISSON_PIECE = 500.0


@njit(cache=True)
def _keyed_poisson(st, lam):
    """A Poisson(``lam``) variate by inversion of one uniform (0 without a draw for lam <= 0).

    A mean above `_POISSON_PIECE` is the sum of independent Poisson pieces of at most that mean,
    one uniform each (a sum of Poissons is Poisson), so ``exp(-lam)`` never underflows. The
    inversion stops once the cumulative probability no longer grows in floating point, so a
    uniform next to 1 cannot run on to the underflow of the pmf."""
    if lam <= 0.0:
        return 0
    total = 0
    while lam > _POISSON_PIECE:
        total += _keyed_poisson_one(st, _POISSON_PIECE)
        lam -= _POISSON_PIECE
    return total + _keyed_poisson_one(st, lam)


@njit(cache=True, inline="always")
def _keyed_poisson_one(st, lam):
    u = _philox_double(st)
    k = 0
    p = np.exp(-lam)
    f = p
    while u >= f:
        k += 1
        p *= lam / k
        if p == 0.0:
            break
        g = f + p
        if g == f and k > lam:
            break
        f = g
    return k


@njit(cache=True)
def keyed_gamma_draws(k0, k1, child, parent, shape, scale, n):
    """``n`` gamma(``shape``, ``scale``) variates of `_keyed_gamma` from one keyed generator (a
    reference for tests)."""
    st = np.zeros(11, dtype=np.uint64)
    _philox_init(st, np.uint64(k0), np.uint64(k1), child, parent)
    fs = np.zeros(2, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = _keyed_gamma(st, fs, shape, scale)
    return out


@njit(cache=True)
def keyed_poisson_draws(k0, k1, child, parent, lam, n):
    """``n`` Poisson(``lam``) variates of `_keyed_poisson` from one keyed generator (a reference
    for tests)."""
    st = np.zeros(11, dtype=np.uint64)
    _philox_init(st, np.uint64(k0), np.uint64(k1), child, parent)
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = _keyed_poisson(st, lam)
    return out


@njit(cache=True)
def _keyed_gamete(k0, k1, child, parent, morgans, s, nu, counts_row, bnd_row, u, cap):
    """One gamete's meiosis from its own generator: returns ``start`` and its number of
    crossovers, writing ``counts_row`` (C,), ``bnd_row`` (C-1,) and the first ``cap``
    crossover uniforms into ``u``.

    Draws, in order: one uniform for ``start`` (``< 0.5`` gives 0); per chromosome, with
    ``nu <= 0`` (Haldane) a Poisson count with mean ``morgans[s, c]`` by inversion and that many
    uniform positions, else the gamma-renewal model of `gamma_crossovers` (a uniform and a
    gamma for the first chiasma, then per chiasma a uniform coin and a gamma spacing); then one
    raw word per 64 boundary bits (bit ``j`` of word ``j // 64``, low bits first).
    """
    st = np.empty(11, dtype=np.uint64)
    fs = np.zeros(2, dtype=np.float64)
    _philox_init(st, k0, k1, child, parent)
    start = 0 if _philox_double(st) < 0.5 else 1
    n_c = morgans.shape[1]
    k = 0
    for c in range(n_c):
        length = morgans[s, c]
        n = 0
        if nu > 0.0:
            if length > 0.0:
                scale = 1.0 / (2.0 * nu)
                pos = _philox_double(st) * _keyed_gamma(st, fs, nu + 1.0, scale)
                while pos < length:
                    if _philox_double(st) < 0.5:
                        if k < cap:
                            u[k] = pos / length
                        k += 1
                        n += 1
                    pos += _keyed_gamma(st, fs, nu, scale)
        else:
            n = _keyed_poisson(st, length)
            for _ in range(n):
                x = _philox_double(st)
                if k < cap:
                    u[k] = x
                k += 1
        counts_row[c] = n
    one = np.uint64(1)
    w = np.uint64(0)
    for j in range(bnd_row.shape[0]):
        if j % 64 == 0:
            w = _philox_next(st)
        bnd_row[j] = np.uint8(w & one)
        w = w >> one
    return start, k


@njit(cache=True, parallel=True)
def keyed_crossovers(k0, k1, child, parent, morgans, sex, nu, counts, start, bnd, ubuf, per):
    """The meioses of gametes ``g`` (child ``child[g]``, parent slot ``parent[g]``, parent sex
    ``sex[g]``), each from its own generator (`_keyed_gamete`): ``start`` (G,), ``counts``
    (G, C), boundary bits ``bnd`` (G, C-1), the number of crossovers ``per`` (G,) and the
    first ``ubuf.shape[1]`` crossover uniforms of each gamete in its row of ``ubuf``."""
    cap = ubuf.shape[1]
    for g in prange(counts.shape[0]):
        start[g], per[g] = _keyed_gamete(k0, k1, child[g], parent[g], morgans, sex[g], nu,
                                         counts[g], bnd[g], ubuf[g], cap)


@njit(cache=True, parallel=True)
def keyed_gather(ubuf, per, u_off, u):
    """Copy each gamete's uniforms from its row of ``ubuf`` to ``u[u_off[g]:]`` (those that
    fit; the rest are redrawn by the caller)."""
    cap = ubuf.shape[1]
    for g in prange(per.shape[0]):
        if per[g] <= cap:
            o = u_off[g]
            for i in range(per[g]):
                u[o + i] = ubuf[g, i]


@njit(cache=True)
def _crossover_tick(u, lo, width):
    """Tick of a crossover from its uniform, as in `assemble_switches`."""
    off = np.int64(u * width)
    if off >= width:
        off = width - 1
    return lo + off


@njit(cache=True, parallel=True)
def place_crossovers(counts, u, u_off, chrom_ticks, ub_off, lead, buf):
    """Write each gamete's crossover ticks, sorted within each chromosome, after ``lead`` free
    slots of its scratch space: gamete ``g`` uses ``buf[ub_off[g] + lead : ...]``.

    ``counts`` (G, C), ``u`` and ``u_off`` are as in `assemble_switches` (for this block of
    gametes only).
    """
    n_g = counts.shape[0]
    n_c = counts.shape[1]
    for g in prange(n_g):
        w0 = ub_off[g] + lead
        n = 0
        ui = u_off[g]
        for c in range(n_c):
            lo = np.int64(chrom_ticks[c])
            width = np.int64(chrom_ticks[c + 1]) - lo
            first = n
            for _ in range(counts[g, c]):
                x = _crossover_tick(u[ui], lo, width)
                ui += 1
                p = n
                while p > first and np.int64(buf[w0 + p - 1]) > x:
                    buf[w0 + p] = buf[w0 + p - 1]
                    p -= 1
                buf[w0 + p] = x
                n += 1


@njit(cache=True, parallel=True)
def merge_boundaries(counts, bnd, chrom_ticks, start, ub_off, lead, buf, n_out):
    """Merge the chromosome-boundary switches into the crossovers placed by `place_crossovers`.

    Coincident switches cancel in pairs and a switch at tick 0 flips ``start``, as in
    `assemble_switches`. Gamete ``g``'s switches end up at ``buf[ub_off[g]:ub_off[g]+n_out[g]]``
    (written in place: the ``lead >= C - 1`` free slots keep writes behind reads).
    """
    n_g = counts.shape[0]
    n_c = counts.shape[1]
    for g in prange(n_g):
        w0 = ub_off[g]
        r = w0 + lead
        m = 0
        s = start[g]
        for c in range(n_c):
            k = counts[g, c]
            if c > 0 and bnd[g, c - 1] != 0:
                k += 1
            for i in range(k):
                if i == 0 and c > 0 and bnd[g, c - 1] != 0:
                    x = np.int64(chrom_ticks[c])
                else:
                    x = np.int64(buf[r])
                    r += 1
                if x == 0:
                    s ^= 1
                elif m > 0 and np.int64(buf[w0 + m - 1]) == x:
                    m -= 1
                else:
                    buf[w0 + m] = x
                    m += 1
        start[g] = s
        n_out[g] = m


# ---------------------------------------------------------------------------------------------
# Site resolution (MosaicStore(resolution="site")): strands per site as bits, founder labels
#
# Strand bits follow `UnlinkedTransmission`: row ``q`` is ``np.packbits`` (big-endian) of the
# strand gamete ``q`` copies at each site. A label array holds, per haplotype row and site, the
# founder haplotype id copied there; ``ident`` marks the founders' own labels (row ``h`` copies
# founder haplotype ``h`` everywhere), which are never materialized.
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def _flip_bit(row, j):
    row[j >> 3] ^= np.uint8(1 << (7 - (j & 7)))


@njit(cache=True)
def _get_bit(row, j):
    return (row[j >> 3] >> (7 - (j & 7))) & 1


@njit(cache=True, parallel=True)
def site_parity_crossovers(counts, u, u_off, chrom_ticks, ticks, chrom_sites, bits):
    """Toggle, for every crossover, the parity bit of the first site at or after its tick.

    ``counts``, ``u``, ``u_off`` as in `place_crossovers`; ``bits`` (G, ceil(M/8)) uint8 parity
    rows of this block of gametes. A crossover after the last site touches nothing.
    """
    n_g = counts.shape[0]
    n_c = counts.shape[1]
    m = ticks.shape[0]
    for g in prange(n_g):
        row = bits[g]
        ui = u_off[g]
        for c in range(n_c):
            lo = np.int64(chrom_ticks[c])
            width = np.int64(chrom_ticks[c + 1]) - lo
            a = chrom_sites[c]
            b = chrom_sites[c + 1]
            for _ in range(counts[g, c]):
                x = _crossover_tick(u[ui], lo, width)
                ui += 1
                j = _lower_bound(ticks, a, b, x)
                if j < m:
                    _flip_bit(row, j)


@njit(cache=True, parallel=True)
def site_strands_finish(bnd, chrom_sites, start, m, bits):
    """Add the chromosome-boundary switches to the parity rows, then turn parity into strands.

    The boundary switch of chromosome ``c`` toggles its first site's parity (the first site at
    or after the boundary tick); the strand at site ``x`` is ``start`` xor the parities of sites
    ``0..x``. Rows are overwritten with the strand bits (padding bits stay 0).
    """
    n_g = bits.shape[0]
    n_c1 = bnd.shape[1]
    for g in prange(n_g):
        row = bits[g]
        for c in range(n_c1):
            if bnd[g, c] != 0:
                j = chrom_sites[c + 1]
                if j < m:
                    _flip_bit(row, j)
        s = np.uint8(start[g])
        for x in range(m):
            s ^= _get_bit(row, x)
            cur = _get_bit(row, x)
            if cur != s:
                _flip_bit(row, x)


@njit(cache=True, parallel=True)
def transmission_strand_bits(start, t_off, sw, ticks, bits):
    """Strand bits at the sites (``ticks``, non-decreasing) of linked transmission records."""
    m = ticks.shape[0]
    for q in prange(start.shape[0]):
        row = bits[q]
        s = start[q]
        e = t_off[q]
        e1 = t_off[q + 1]
        for x in range(m):
            t = np.int64(ticks[x])
            while e < e1 and np.int64(sw[e]) <= t:
                s ^= 1
                e += 1
            if s:
                _flip_bit(row, x)


@njit(cache=True, parallel=True)
def strand_switch_count(bits, m, counts):
    """Number of sites ``x >= 1`` whose strand differs from site ``x - 1``, per row."""
    for q in prange(bits.shape[0]):
        row = bits[q]
        n = 0
        prev = _get_bit(row, 0)
        for x in range(1, m):
            b = _get_bit(row, x)
            if b != prev:
                n += 1
            prev = b
        counts[q] = n


@njit(cache=True, parallel=True)
def strand_switch_fill(bits, m, bound, off, start, sw):
    """Site-resolution switches: a switch at ``bound[x]`` where the strand changes at site ``x``."""
    for q in prange(bits.shape[0]):
        row = bits[q]
        prev = _get_bit(row, 0)
        start[q] = prev
        w = off[q]
        for x in range(1, m):
            b = _get_bit(row, x)
            if b != prev:
                sw[w] = bound[x]
                w += 1
            prev = b


@njit(cache=True, parallel=True)
def compose_labels(P, ident, pidx, bits, out):
    """Founder labels of gametes: gamete ``q`` copies, at site ``x``, row ``2 * pidx[q] + b`` of
    ``P`` (``b`` its strand bit at ``x``), or that row's own id when ``ident``."""
    m = out.shape[1]
    for q in prange(pidx.shape[0]):
        row = bits[q]
        dst = out[q]
        h = 2 * pidx[q]
        if ident:
            for x in range(m):
                dst[x] = h + _get_bit(row, x)
        else:
            src0 = P[h]
            src1 = P[h + 1]
            for x in range(m):
                dst[x] = src1[x] if _get_bit(row, x) else src0[x]


@njit(cache=True, parallel=True)
def labels_segment_count(L, ident, rows, counts):
    """Segments of the minimal site-resolution mosaic of label rows ``rows``."""
    m = L.shape[1]
    for i in prange(rows.shape[0]):
        if ident:
            counts[i] = 1
            continue
        src = L[rows[i]]
        n = 1
        for x in range(1, m):
            if src[x] != src[x - 1]:
                n += 1
        counts[i] = n


@njit(cache=True, parallel=True)
def labels_segment_fill(L, ident, rows, bound, off, left, founder):
    """Fill the mosaic of `labels_segment_count`: a segment starts at ``bound[x]`` wherever the
    label changes at site ``x`` (the first one at tick 0)."""
    m = L.shape[1]
    for i in prange(rows.shape[0]):
        w = off[i]
        left[w] = 0
        if ident:
            founder[w] = rows[i]
            continue
        src = L[rows[i]]
        founder[w] = src[0]
        for x in range(1, m):
            if src[x] != src[x - 1]:
                w += 1
                left[w] = bound[x]
                founder[w] = src[x]


@njit(cache=True, parallel=True)
def decode_labels_haplotypes(L, ident, hap_rows, out_rows, cols, F, f_col0, row_of, out,
                             out_col0):
    """Alleles of label rows at block sites ``cols`` (indices into the label columns).

    Founder alleles as in `decode_haplotypes`: block site ``j`` of founder haplotype ``f`` is
    ``F[row_of[f], f_col0 + j]``. ``out`` is (N, 2, *) uint8, written at ``out_col0 + j``.
    """
    w = cols.shape[0]
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            dst = out[r, k]
            for j in range(w):
                f = h if ident else np.int64(L[h, cols[j]])
                dst[out_col0 + j] = F[row_of[f], f_col0 + j]


@njit(cache=True, parallel=True)
def decode_labels_dosage(L, ident, hap_rows, out_rows, cols, F, f_col0, row_of, out, out_col0):
    """As `decode_labels_haplotypes`, but writes the dosage: ``out`` is (N, *) uint8."""
    w = cols.shape[0]
    for i in prange(hap_rows.shape[0]):
        dst = out[out_rows[i]]
        h0 = hap_rows[i, 0]
        h1 = hap_rows[i, 1]
        for j in range(w):
            f0 = h0 if ident else np.int64(L[h0, cols[j]])
            f1 = h1 if ident else np.int64(L[h1, cols[j]])
            dst[out_col0 + j] = F[row_of[f0], f_col0 + j] + F[row_of[f1], f_col0 + j]


@njit(cache=True, parallel=True)
def decode_labels_origin(L, ident, hap_rows, out_rows, cols, out, out_col0):
    """Founder haplotype ids of label rows at block sites ``cols``: ``out`` is (N, 2, *) int32."""
    w = cols.shape[0]
    for i in prange(hap_rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            h = hap_rows[i, k]
            dst = out[r, k]
            for j in range(w):
                dst[out_col0 + j] = h if ident else L[h, cols[j]]


# ---------------------------------------------------------------------------------------------
# Tracked-site haplotypes (`MosaicStore.track_sites`)
#
# The haplotypes of a generation at a fixed sorted set of tracked sites, one bit per site:
# ``H[i, k]`` is a row of ``W = ceil(m / 64)`` uint64 words holding haplotype ``k`` of
# individual ``i``, tracked site ``j`` at bit ``j & 63`` of word ``j >> 6`` (padding bits 0).
# A child's row is its parent's two rows spliced at the gamete's switches, so carrying the rows
# from one generation to the next needs no mosaic walk and no founder reads.
# ---------------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def pack_haplotype_words(X, out):
    """Pack (n, 2, m) uint8 alleles (0/1) into (n, 2, W) uint64 word rows (``out`` zeroed)."""
    m = X.shape[2]
    one = np.uint64(1)
    for i in prange(X.shape[0]):
        for k in range(2):
            src = X[i, k]
            dst = out[i, k]
            for j in range(m):
                if src[j]:
                    dst[j >> 6] |= one << np.uint64(j & 63)


@njit(cache=True, parallel=True)
def splice_linked_words(P, pidx, start, t_off, sw, ticks, tindex, tshift, out):
    """Carry word rows through linked transmission records (as `dense_apply_linked`, on bits).

    Gamete ``q`` (offspring ``q // 2``, haplotype ``q % 2``) copies row ``P[pidx[q], start[q]]``
    up to the first tracked site whose tick is ``>=`` its first switch, then the other strand,
    and so on. ``ticks`` (m,) are the tracked sites' ticks, non-decreasing, with their bucket
    index ``tindex``, ``tshift`` (`build_tick_index`). Every word of ``out`` (n, 2, W) is
    written, word by word: a mask of the bits copied from strand 1, flipped at each switch.
    Padding bits are 0.
    """
    m = ticks.shape[0]
    n_w = out.shape[2]
    if m == 0:
        out[...] = 0
        return
    ones = ~np.uint64(0)
    zero = np.uint64(0)
    tail = ones >> np.uint64((64 - (m & 63)) & 63)    # valid bits of the last word
    for q in prange(pidx.shape[0]):
        i = q >> 1
        k = q & 1
        p = pidx[q]
        state = ones if start[q] else zero
        e = t_off[q]
        e1 = t_off[q + 1]
        nj = _BIG
        if e < e1:
            nj = np.int64(_tick_lower_bound(ticks, tindex, tshift, np.int64(sw[e])))
        for w in range(n_w):
            base = np.int64(w) << 6
            end = base + 64
            mask = state
            while nj < end:
                mask ^= ones << np.uint64(nj - base)
                state = ~state
                e += 1
                nj = _BIG
                if e < e1:
                    nj = np.int64(_tick_lower_bound(ticks, tindex, tshift, np.int64(sw[e])))
            out[i, k, w] = (P[p, 0, w] & ~mask) | (P[p, 1, w] & mask)
        out[i, k, n_w - 1] &= tail


@njit(cache=True, parallel=True)
def splice_site_words(P, pidx, strand_bits, sites, out):
    """Carry word rows through site-resolution records: gamete ``q`` copies, at tracked site
    ``j``, strand bit ``sites[j]`` of its row of ``strand_bits`` (big-endian, as
    `UnlinkedTransmission`). ``out`` (n, 2, W) is zeroed."""
    m = sites.shape[0]
    one = np.uint64(1)
    for q in prange(pidx.shape[0]):
        dst = out[q >> 1, q & 1]
        p = pidx[q]
        src0 = P[p, 0]
        src1 = P[p, 1]
        row = strand_bits[q]
        for j in range(m):
            w = j >> 6
            bit = one << np.uint64(j & 63)
            src = src1 if _get_bit(row, sites[j]) else src0
            dst[w] |= src[w] & bit


@njit(cache=True, parallel=True)
def unpack_dosage_words(H, rows, out_rows, pos, out):
    """Dosages from word rows: ``out[out_rows[i], x]`` = sum over both haplotypes of row
    ``rows[i]`` of ``H`` of tracked bit ``pos[x]``. ``out`` is (N, len(pos)) uint8."""
    w = pos.shape[0]
    one = np.uint64(1)
    for i in prange(rows.shape[0]):
        h0 = H[rows[i], 0]
        h1 = H[rows[i], 1]
        dst = out[out_rows[i]]
        for x in range(w):
            p = pos[x]
            sh = np.uint64(p & 63)
            dst[x] = np.uint8(((h0[p >> 6] >> sh) & one) + ((h1[p >> 6] >> sh) & one))


@njit(cache=True, parallel=True)
def unpack_haplotype_words(H, rows, out_rows, pos, out):
    """As `unpack_dosage_words`, but writes both alleles: ``out`` is (N, 2, len(pos)) uint8."""
    w = pos.shape[0]
    one = np.uint64(1)
    for i in prange(rows.shape[0]):
        r = out_rows[i]
        for k in range(2):
            src = H[rows[i], k]
            dst = out[r, k]
            for x in range(w):
                p = pos[x]
                dst[x] = np.uint8((src[p >> 6] >> np.uint64(p & 63)) & one)
