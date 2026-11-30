"""Numba kernels of the genome layer.

Every kernel takes and returns plain arrays and draws no random numbers: randomness is drawn
with numpy in the calling module and passed in. Positions are ticks on the genome's integer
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
from numba import njit, prange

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
        Number of switches kept per gamete after cancelling coincident pairs.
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
# Decoding mosaics at sites
# ---------------------------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def decode_haplotypes(off, left, founder, hap_rows, out_rows, ticks, F, row_of, out):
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
    F : (R, w) uint8
        Founder alleles at the block's sites; row ``row_of[f]`` holds founder haplotype ``f``.
    row_of : (K,) int32 or int64
    out : (N, 2, w) uint8, written
    """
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
            while True:
                if s + 1 < s1:
                    jb = _lower_bound(ticks, j + 1, w, np.int64(left[s + 1]))
                else:
                    jb = w
                fr = row_of[founder[s]]
                for x in range(j, jb):
                    out[r, k, x] = F[fr, x]
                j = jb
                if j >= w:
                    break
                s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))


@njit(cache=True, parallel=True)
def decode_dosage(off, left, founder, hap_rows, out_rows, ticks, F, row_of, out):
    """As `decode_haplotypes`, but writes the sum of the two haplotypes: ``out`` is (N, w) uint8."""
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
            while True:
                if s + 1 < s1:
                    jb = _lower_bound(ticks, j + 1, w, np.int64(left[s + 1]))
                else:
                    jb = w
                fr = row_of[founder[s]]
                if k == 0:
                    for x in range(j, jb):
                        out[r, x] = F[fr, x]
                else:
                    for x in range(j, jb):
                        out[r, x] += F[fr, x]
                j = jb
                if j >= w:
                    break
                s = _segment_at(left, s + 1, s1, np.int64(ticks[j]))


@njit(cache=True, parallel=True)
def decode_origin(off, left, founder, hap_rows, out_rows, ticks, out):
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
            while True:
                if s + 1 < s1:
                    jb = _lower_bound(ticks, j + 1, w, np.int64(left[s + 1]))
                else:
                    jb = w
                f = founder[s]
                for x in range(j, jb):
                    out[r, k, x] = f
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
        i = q >> 1
        k = q & 1
        p = pidx[q]
        s = np.int64(start[q])
        prev = 0
        for e in range(t_off[q], t_off[q + 1]):
            j = _lower_bound(ticks, prev, m, np.int64(sw[e]))
            for x in range(prev, j):
                out[i, k, x] = P[p, s, x]
            prev = j
            s ^= 1
        for x in range(prev, m):
            out[i, k, x] = P[p, s, x]


@njit(cache=True, parallel=True)
def dense_apply_unlinked(P, pidx, strand_bits, out):
    """Apply unlinked records: gamete ``q`` copies, at site ``x``, strand bit ``x`` of its row."""
    m = out.shape[2]
    for q in prange(pidx.shape[0]):
        i = q >> 1
        k = q & 1
        p = pidx[q]
        for x in range(m):
            b = (strand_bits[q, x >> 3] >> (7 - (x & 7))) & 1
            out[i, k, x] = P[p, b, x]
