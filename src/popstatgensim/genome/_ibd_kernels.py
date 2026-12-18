"""Numba kernels of genome/ibd.py. Plain arrays in and out; numpy references live in the tests."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def pair_sharing(off, left, founder, rows, total, out):
    """IBD state lengths for pairs of individuals.

    ``rows`` (k, 4) int64: mosaic rows ``a0, a1, b0, b1`` of the two individuals' haplotypes.
    ``out`` (k, 3) int64 receives, in ticks: the length in IBD1 state, in IBD2 state, and
    the sum over the four haplotype pairs ``(a_s, b_t)`` of the length on which they copy the
    same founder haplotype.
    """
    k = rows.shape[0]
    for q in prange(k):
        p = np.empty(4, dtype=np.int64)
        e = np.empty(4, dtype=np.int64)
        f = np.empty(4, dtype=np.int64)
        for h in range(4):
            r = rows[q, h]
            p[h] = off[r]
            e[h] = off[r + 1]
        x = 0
        s1 = 0
        s2 = 0
        sc = 0
        while x < total:
            nxt = total
            for h in range(4):
                f[h] = founder[p[h]]
                if p[h] + 1 < e[h]:
                    t = np.int64(left[p[h] + 1])
                    if t < nxt:
                        nxt = t
            m00 = f[0] == f[2]
            m01 = f[0] == f[3]
            m10 = f[1] == f[2]
            m11 = f[1] == f[3]
            c = np.int64(m00) + np.int64(m01) + np.int64(m10) + np.int64(m11)
            ln = nxt - x
            if (m00 and m11) or (m01 and m10):
                s2 += ln
            elif c > 0:
                s1 += ln
            sc += c * ln
            for h in range(4):
                if p[h] + 1 < e[h] and np.int64(left[p[h] + 1]) == nxt:
                    p[h] += 1
            x = nxt
        out[q, 0] = s1
        out[q, 1] = s2
        out[q, 2] = sc


@njit(cache=True)
def _heapsort_segs(hap, start, end, lo, hi):
    """In-place heapsort of ``(hap, start, end)[lo:hi]`` ordered by ``start``."""
    n = hi - lo
    for s in range(n // 2 - 1, -1, -1):
        root = s
        while True:
            ch = 2 * root + 1
            if ch >= n:
                break
            if ch + 1 < n and start[lo + ch] < start[lo + ch + 1]:
                ch += 1
            if start[lo + root] < start[lo + ch]:
                th, ts, te = hap[lo + root], start[lo + root], end[lo + root]
                hap[lo + root], start[lo + root], end[lo + root] = (
                    hap[lo + ch], start[lo + ch], end[lo + ch])
                hap[lo + ch], start[lo + ch], end[lo + ch] = th, ts, te
                root = ch
            else:
                break
    for e in range(n - 1, 0, -1):
        th, ts, te = hap[lo + e], start[lo + e], end[lo + e]
        hap[lo + e], start[lo + e], end[lo + e] = hap[lo], start[lo], end[lo]
        hap[lo], start[lo], end[lo] = th, ts, te
        root = 0
        while True:
            ch = 2 * root + 1
            if ch >= e:
                break
            if ch + 1 < e and start[lo + ch] < start[lo + ch + 1]:
                ch += 1
            if start[lo + root] < start[lo + ch]:
                th, ts, te = hap[lo + root], start[lo + root], end[lo + root]
                hap[lo + root], start[lo + root], end[lo + root] = (
                    hap[lo + ch], start[lo + ch], end[lo + ch])
                hap[lo + ch], start[lo + ch], end[lo + ch] = th, ts, te
                root = ch
            else:
                break


@njit(cache=True)
def group_by_founder_and_start(hap, start, end, founder, n_founders):
    """O(S + F) counting sort of segments by founder (skipping singleton founders with < 2
    segments), with each surviving founder group sorted by ``start``.

    Returns ``(s_hap, s_start, s_end, group_off)`` keeping the dtypes of ``hap`` and ``start``.
    """
    m = founder.shape[0]
    counts = np.zeros(n_founders, dtype=np.int64)
    for i in range(m):
        counts[founder[i]] += 1
    n_groups = np.int64(0)
    total_kept = np.int64(0)
    for f in range(n_founders):
        c = counts[f]
        if c >= 2:
            n_groups += 1
            total_kept += c
    group_off = np.empty(n_groups + 1, dtype=np.int64)
    cursor = np.full(n_founders, -1, dtype=np.int64)
    g = np.int64(0)
    acc = np.int64(0)
    for f in range(n_founders):
        c = counts[f]
        if c >= 2:
            group_off[g] = acc
            cursor[f] = acc
            acc += c
            g += 1
    group_off[n_groups] = acc
    s_hap = np.empty(total_kept, dtype=hap.dtype)
    s_start = np.empty(total_kept, dtype=start.dtype)
    s_end = np.empty(total_kept, dtype=end.dtype)
    for i in range(m):
        f = founder[i]
        p = cursor[f]
        if p >= 0:
            s_hap[p] = hap[i]
            s_start[p] = start[i]
            s_end[p] = end[i]
            cursor[f] = p + 1
    _sort_groups_by_start(s_hap, s_start, s_end, group_off)
    return s_hap, s_start, s_end, group_off


@njit(cache=True, parallel=True)
def _sort_groups_by_start(hap, start, end, group_off):
    for g in prange(group_off.shape[0] - 1):
        lo = group_off[g]
        hi = group_off[g + 1]
        deg = hi - lo
        if deg <= 1:
            continue
        if deg == 2:
            if start[lo] > start[lo + 1]:
                th, ts, te = hap[lo], start[lo], end[lo]
                hap[lo], start[lo], end[lo] = hap[lo + 1], start[lo + 1], end[lo + 1]
                hap[lo + 1], start[lo + 1], end[lo + 1] = th, ts, te
        elif deg <= 32:
            for p in range(lo + 1, hi):
                vh, vs, ve = hap[p], start[p], end[p]
                q = p - 1
                while q >= lo and start[q] > vs:
                    hap[q + 1] = hap[q]
                    start[q + 1] = start[q]
                    end[q + 1] = end[q]
                    q -= 1
                hap[q + 1] = vh
                start[q + 1] = vs
                end[q + 1] = ve
        else:
            _heapsort_segs(hap, start, end, lo, hi)


@njit(cache=True)
def _sweep(hap, start, end, g0, g1, active, emit_a, emit_b, emit_len, w0, write):
    """Overlapping pairs of segments ``g0..g1-1`` (sorted by start, one founder)."""
    na = 0
    w = w0
    for s in range(g0, g1):
        st = start[s]
        # drop finished segments, emit overlaps with the rest
        k = 0
        for t in range(na):
            r = active[t]
            if end[r] > st:
                active[k] = r
                k += 1
                if write:
                    emit_a[w] = hap[r]
                    emit_b[w] = hap[s]
                    er = end[r]
                    es = end[s]
                    emit_len[w] = (er if er < es else es) - st
                w += 1
        na = k
        active[na] = s
        na += 1
    return w - w0


@njit(cache=True, parallel=True)
def overlap_count(hap, start, end, group_off, counts):
    """Number of overlapping segment pairs in each founder group."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        dummy_h = np.empty(0, dtype=hap.dtype)
        dummy_s = np.empty(0, dtype=start.dtype)
        counts[g] = _sweep(hap, start, end, g0, g1, active, dummy_h, dummy_h, dummy_s, 0,
                           False)


@njit(cache=True, parallel=True)
def overlap_fill(hap, start, end, group_off, out_off, emit_a, emit_b, emit_len):
    """Write the overlapping segment pairs counted by `overlap_count`."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        _sweep(hap, start, end, g0, g1, active, emit_a, emit_b, emit_len, out_off[g], True)


@njit(cache=True)
def _sweep_pieces_diff_ind(hap, start, end, g0, g1, active, emit_a, emit_b, emit_s, emit_e,
                           w0, write):
    """Overlapping pairs of segments from distinct individuals (skipping same-individual
    overlaps before emitting and canonicalizing ``emit_a < emit_b``)."""
    na = 0
    w = w0
    for s in range(g0, g1):
        st = start[s]
        hs = hap[s]
        is_ = hs >> 1
        es = end[s]
        k = 0
        for t in range(na):
            r = active[t]
            er = end[r]
            if er > st:
                active[k] = r
                k += 1
                hr = hap[r]
                if (hr >> 1) != is_:
                    if write:
                        if hr < hs:
                            emit_a[w] = hr
                            emit_b[w] = hs
                        else:
                            emit_a[w] = hs
                            emit_b[w] = hr
                        emit_s[w] = st
                        emit_e[w] = er if er < es else es
                    w += 1
        na = k
        active[na] = s
        na += 1
    return w - w0


@njit(cache=True, parallel=True)
def overlap_count_diff_ind(hap, start, end, group_off, counts):
    """Number of distinct-individual overlapping segment pairs in each founder group."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        dummy_h = np.empty(0, dtype=hap.dtype)
        dummy_s = np.empty(0, dtype=start.dtype)
        counts[g] = _sweep_pieces_diff_ind(hap, start, end, g0, g1, active, dummy_h, dummy_h,
                                           dummy_s, dummy_s, 0, False)


@njit(cache=True, parallel=True)
def overlap_fill_pieces_diff_ind(hap, start, end, group_off, out_off, emit_a, emit_b, emit_s,
                                 emit_e):
    """Write distinct-individual overlapping segment pairs with canonicalized ``emit_a < emit_b``."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        _sweep_pieces_diff_ind(hap, start, end, g0, g1, active, emit_a, emit_b, emit_s, emit_e,
                               out_off[g], True)


@njit(cache=True, parallel=True)
def pair_ibd_totals(group_off, combo, start, end, out_s1, out_s2, out_sc):
    """Per-pair exact ``(ibd1_ticks, ibd2_ticks, sum_hap_ticks)`` from grouped overlap pieces."""
    for g in prange(group_off.shape[0] - 1):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        k = g1 - g0
        if k == 1:
            ln = np.int64(end[g0]) - np.int64(start[g0])
            out_s1[g] = ln
            out_s2[g] = 0
            out_sc[g] = ln
            continue
        pos = np.empty(2 * k, dtype=np.int64)
        delta = np.empty(2 * k, dtype=np.int8)
        which = np.empty(2 * k, dtype=np.int8)
        sc = np.int64(0)
        for q in range(k):
            s = np.int64(start[g0 + q])
            e = np.int64(end[g0 + q])
            c = combo[g0 + q]
            sc += e - s
            pos[2 * q] = s
            delta[2 * q] = np.int8(1)
            which[2 * q] = c
            pos[2 * q + 1] = e
            delta[2 * q + 1] = np.int8(-1)
            which[2 * q + 1] = c
        order = np.argsort(pos, kind="mergesort")
        cov0 = 0
        cov1 = 0
        cov2 = 0
        cov3 = 0
        s1 = np.int64(0)
        s2 = np.int64(0)
        prev_x = pos[order[0]]
        e = 0
        while e < 2 * k:
            x = pos[order[e]]
            if x > prev_x:
                ln = x - prev_x
                if (cov0 > 0 and cov3 > 0) or (cov1 > 0 and cov2 > 0):
                    s2 += ln
                elif cov0 + cov1 + cov2 + cov3 > 0:
                    s1 += ln
                prev_x = x
            while e < 2 * k and pos[order[e]] == x:
                idx = order[e]
                c = which[idx]
                d = delta[idx]
                if c == 0:
                    cov0 += d
                elif c == 1:
                    cov1 += d
                elif c == 2:
                    cov2 += d
                else:
                    cov3 += d
                e += 1
        out_s1[g] = s1
        out_s2[g] = s2
        out_sc[g] = sc


@njit(cache=True, parallel=True)
def king_moments_block(g, pi, pj, n_snp, hh, i0, hi, hj):
    """Accumulate KING moment counts over one ``(n, w)`` genotype block for pairs ``(pi, pj)``."""
    w = g.shape[1]
    for q in prange(pi.shape[0]):
        row_a = g[pi[q]]
        row_b = g[pj[q]]
        cn = np.int64(0)
        chh = np.int64(0)
        ci0 = np.int64(0)
        chi = np.int64(0)
        chj = np.int64(0)
        for j in range(w):
            a = np.int64(row_a[j])
            b = np.int64(row_b[j])
            if a >= 0 and b >= 0:
                cn += 1
                if a == 1:
                    chi += 1
                    if b == 1:
                        chj += 1
                        chh += 1
                elif b == 1:
                    chj += 1
                else:
                    d = a - b
                    if d == 2 or d == -2:
                        ci0 += 1
        n_snp[q] += cn
        hh[q] += chh
        i0[q] += ci0
        hi[q] += chi
        hj[q] += chj


@njit(cache=True)
def _sweep_pieces(hap, start, end, g0, g1, active, emit_a, emit_b, emit_s, emit_e, w0, write):
    """As `_sweep`, emitting each overlap's ``[start, end)`` instead of its length."""
    na = 0
    w = w0
    for s in range(g0, g1):
        st = start[s]
        k = 0
        for t in range(na):
            r = active[t]
            if end[r] > st:
                active[k] = r
                k += 1
                if write:
                    emit_a[w] = hap[r]
                    emit_b[w] = hap[s]
                    emit_s[w] = st
                    emit_e[w] = min(end[r], end[s])
                w += 1
        na = k
        active[na] = s
        na += 1
    return w - w0


@njit(cache=True, parallel=True)
def overlap_fill_pieces(hap, start, end, group_off, out_off, emit_a, emit_b, emit_s, emit_e):
    """Write the overlapping segment pairs counted by `overlap_count`, with their spans."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        _sweep_pieces(hap, start, end, g0, g1, active, emit_a, emit_b, emit_s, emit_e,
                      out_off[g], True)


@njit(cache=True)
def pair_states(group_off, combo, start, end, out_group, out_s, out_e, out_state):
    """IBD1/IBD2 runs of each group of haplotype segments (one pair on one chromosome).

    ``combo`` is ``2 * hap_i + hap_j`` of each segment; segments of one haplotype pair never
    overlap. The state is IBD2 where the haplotypes pair up one to one (combos 0 and 3, or 1
    and 2) and IBD1 where any other combo is covered. Runs of one state are maximal within the
    group. Returns the number of runs written.
    """
    w = 0
    for g in range(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        k = g1 - g0
        pos = np.empty(2 * k, dtype=np.int64)
        delta = np.empty(2 * k, dtype=np.int64)
        which = np.empty(2 * k, dtype=np.int64)
        for q in range(k):
            pos[2 * q] = start[g0 + q]
            delta[2 * q] = 1
            which[2 * q] = combo[g0 + q]
            pos[2 * q + 1] = end[g0 + q]
            delta[2 * q + 1] = -1
            which[2 * q + 1] = combo[g0 + q]
        order = np.argsort(pos, kind="mergesort")
        cov = np.zeros(4, dtype=np.int64)
        cur_state = 0
        run_start = 0
        e = 0
        while e < 2 * k:
            x = pos[order[e]]
            while e < 2 * k and pos[order[e]] == x:
                cov[which[order[e]]] += delta[order[e]]
                e += 1
            if (cov[0] > 0 and cov[3] > 0) or (cov[1] > 0 and cov[2] > 0):
                st = 2
            elif cov[0] + cov[1] + cov[2] + cov[3] > 0:
                st = 1
            else:
                st = 0
            if st != cur_state:
                if cur_state > 0:
                    out_group[w] = g
                    out_s[w] = run_start
                    out_e[w] = x
                    out_state[w] = cur_state
                    w += 1
                cur_state = st
                run_start = x
    return w


@njit(cache=True, inline="always")
def _lb(arr, lo, hi, val):
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _sweep_pair_site_ibd(off, left, founder, r0, r1, r2, r3, total, site_ticks, ch_cuts, chrom,
                         bp, include_ibd0, write, w0, pair_idx, out_p, out_ch, out_s, out_e,
                         out_st):
    """Sweep 4 mosaic haplotypes for one pair, emitting maximal site-level IBD runs cut at
    chromosome boundaries (exact match to decoding site origins and run-length encoding)."""
    p0, e0 = off[r0], off[r0 + 1]
    p1, e1 = off[r1], off[r1 + 1]
    p2, e2 = off[r2], off[r2 + 1]
    p3, e3 = off[r3], off[r3 + 1]
    m = site_ticks.shape[0]
    j = 0
    cb = 0
    has_run = False
    run_ch = np.int64(-1)
    run_s = np.int64(0)
    run_e = np.int64(0)
    run_st = np.int8(0)
    w = w0
    x = np.int64(0)
    while x < total and j < m:
        nxt = total
        if p0 + 1 < e0:
            t = np.int64(left[p0 + 1])
            if t < nxt:
                nxt = t
        if p1 + 1 < e1:
            t = np.int64(left[p1 + 1])
            if t < nxt:
                nxt = t
        if p2 + 1 < e2:
            t = np.int64(left[p2 + 1])
            if t < nxt:
                nxt = t
        if p3 + 1 < e3:
            t = np.int64(left[p3 + 1])
            if t < nxt:
                nxt = t
        if site_ticks[j] < nxt:
            f0 = founder[p0]
            f1 = founder[p1]
            f2 = founder[p2]
            f3 = founder[p3]
            m00 = f0 == f2
            m01 = f0 == f3
            m10 = f1 == f2
            m11 = f1 == f3
            if (m00 and m11) or (m01 and m10):
                st = np.int8(2)
            elif m00 or m01 or m10 or m11:
                st = np.int8(1)
            else:
                st = np.int8(0)
            j_end = _lb(site_ticks, j, m, nxt)
            while j < j_end:
                c_end = ch_cuts[cb + 1]
                seg_end = j_end if j_end < c_end else c_end
                ch_id = chrom[j]
                if has_run and run_ch == ch_id and run_st == st:
                    run_e = bp[seg_end - 1]
                else:
                    if has_run and (include_ibd0 or run_st > 0):
                        if write:
                            out_p[w] = pair_idx
                            out_ch[w] = run_ch
                            out_s[w] = run_s
                            out_e[w] = run_e
                            out_st[w] = run_st
                        w += 1
                    has_run = True
                    run_ch = ch_id
                    run_s = bp[j]
                    run_e = bp[seg_end - 1]
                    run_st = st
                j = seg_end
                if j == c_end:
                    cb += 1
        if p0 + 1 < e0 and np.int64(left[p0 + 1]) == nxt:
            p0 += 1
        if p1 + 1 < e1 and np.int64(left[p1 + 1]) == nxt:
            p1 += 1
        if p2 + 1 < e2 and np.int64(left[p2 + 1]) == nxt:
            p2 += 1
        if p3 + 1 < e3 and np.int64(left[p3 + 1]) == nxt:
            p3 += 1
        x = nxt
    if has_run and (include_ibd0 or run_st > 0):
        if write:
            out_p[w] = pair_idx
            out_ch[w] = run_ch
            out_s[w] = run_s
            out_e[w] = run_e
            out_st[w] = run_st
        w += 1
    return w - w0


@njit(cache=True, parallel=True)
def pair_site_ibd_count(off, left, founder, rows, total, site_ticks, ch_cuts, chrom, bp,
                        include_ibd0, counts):
    """Pass 1: count site-level IBD runs for each pair."""
    dummy_i = np.empty(0, dtype=np.int64)
    dummy_s = np.empty(0, dtype=np.int8)
    for q in prange(rows.shape[0]):
        counts[q] = _sweep_pair_site_ibd(
            off, left, founder, rows[q, 0], rows[q, 1], rows[q, 2], rows[q, 3], total,
            site_ticks, ch_cuts, chrom, bp, include_ibd0, False, 0, q,
            dummy_i, dummy_i, dummy_i, dummy_i, dummy_s,
        )


@njit(cache=True, parallel=True)
def pair_site_ibd_fill(off, left, founder, rows, total, site_ticks, ch_cuts, chrom, bp,
                       include_ibd0, out_off, out_p, out_ch, out_s, out_e, out_st):
    """Pass 2: fill site-level IBD runs counted by `pair_site_ibd_count`."""
    for q in prange(rows.shape[0]):
        _sweep_pair_site_ibd(
            off, left, founder, rows[q, 0], rows[q, 1], rows[q, 2], rows[q, 3], total,
            site_ticks, ch_cuts, chrom, bp, include_ibd0, True, out_off[q], q,
            out_p, out_ch, out_s, out_e, out_st,
        )


# -- Direct zero-COO kinship accumulation kernels --------------------------------------------

@njit(cache=True)
def kinship_sweep_upper_tri(hap, start, end, group_off, n, tri):
    """Single-pass founder sweep accumulating exact int64 overlap ticks into packed upper
    triangle ``tri`` of length ``n * (n + 1) // 2`` (diagonal doubled for self-ind overlaps)."""
    n_groups = group_off.shape[0] - 1
    if n_groups <= 0:
        return
    row_off = np.empty(n, dtype=np.int64)
    for r in range(n):
        row_off[r] = r * n - (r * (r - 1)) // 2 - r
    max_deg = np.int64(0)
    for g in range(n_groups):
        d = group_off[g + 1] - group_off[g]
        if d > max_deg:
            max_deg = d
    act_end = np.empty(max_deg, dtype=end.dtype)
    act_ind = np.empty(max_deg, dtype=np.int64)
    for g in range(n_groups):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        if g1 - g0 < 2:
            continue
        na = 0
        for s in range(g0, g1):
            st = start[s]
            es = end[s]
            is_ = np.int64(hap[s] >> 1)
            k = 0
            for t in range(na):
                er = act_end[t]
                if er > st:
                    ir = act_ind[t]
                    act_end[k] = er
                    act_ind[k] = ir
                    k += 1
                    ln = np.int64(er if er < es else es) - np.int64(st)
                    if ir < is_:
                        tri[row_off[ir] + is_] += ln
                    elif ir > is_:
                        tri[row_off[is_] + ir] += ln
                    else:
                        tri[row_off[ir] + ir] += ln + ln
            act_end[k] = es
            act_ind[k] = is_
            na = k + 1


@njit(cache=True)
def upper_tri_csr_indptr(tri, n):
    """Row pointers of the symmetric CSR matrix for packed upper-triangle ``tri`` (diagonal is
    always present because ``Phi[r, r] >= 0.5``)."""
    deg = np.ones(n, dtype=np.int64)
    idx = np.int64(0)
    for r in range(n):
        idx += 1  # diagonal already counted
        for s in range(r + 1, n):
            if tri[idx] > 0:
                deg[r] += 1
                deg[s] += 1
            idx += 1
    indptr = np.empty(n + 1, dtype=np.int64)
    acc = np.int64(0)
    for r in range(n):
        indptr[r] = acc
        acc += deg[r]
    indptr[n] = acc
    return indptr


@njit(cache=True)
def upper_tri_csr_fill(tri, n, total, indptr, indices, data):
    """Fill canonical sorted CSR ``indices`` and ``data`` from packed upper-triangle ``tri``."""
    denom = 4.0 * float(total)
    cursor = indptr[:-1].copy()
    idx = np.int64(0)
    for r in range(n):
        c = cursor[r]
        indices[c] = r
        data[c] = 0.5 + float(tri[idx]) / denom
        cursor[r] = c + 1
        idx += 1
        for s in range(r + 1, n):
            v = tri[idx]
            if v > 0:
                val = float(v) / denom
                cr = cursor[r]
                indices[cr] = s
                data[cr] = val
                cursor[r] = cr + 1
                cs = cursor[s]
                indices[cs] = r
                data[cs] = val
                cursor[s] = cs + 1
            idx += 1


@njit(cache=True)
def upper_tri_to_dense(tri, n, total, out):
    """Unpack packed upper-triangle int64 ticks ``tri`` into symmetric ``(n, n)`` kinship."""
    denom = 4.0 * float(total)
    idx = np.int64(0)
    for r in range(n):
        out[r, r] = 0.5 + float(tri[idx]) / denom
        idx += 1
        for s in range(r + 1, n):
            val = float(tri[idx]) / denom
            out[r, s] = val
            out[s, r] = val
            idx += 1


@njit(cache=True)
def kinship_sweep_dense_i64(hap, start, end, group_off, acc):
    """Single-pass founder sweep accumulating exact int64 overlap ticks into the upper triangle
    of ``acc`` ``(n, n)`` (diagonal doubled for self-individual overlaps)."""
    n_groups = group_off.shape[0] - 1
    if n_groups <= 0:
        return
    max_deg = np.int64(0)
    for g in range(n_groups):
        d = group_off[g + 1] - group_off[g]
        if d > max_deg:
            max_deg = d
    act_end = np.empty(max_deg, dtype=end.dtype)
    act_ind = np.empty(max_deg, dtype=np.int64)
    for g in range(n_groups):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        if g1 - g0 < 2:
            continue
        na = 0
        for s in range(g0, g1):
            st = start[s]
            es = end[s]
            is_ = np.int64(hap[s] >> 1)
            k = 0
            for t in range(na):
                er = act_end[t]
                if er > st:
                    ir = act_ind[t]
                    act_end[k] = er
                    act_ind[k] = ir
                    k += 1
                    ln = np.int64(er if er < es else es) - np.int64(st)
                    if ir < is_:
                        acc[ir, is_] += ln
                    elif ir > is_:
                        acc[is_, ir] += ln
                    else:
                        acc[ir, ir] += ln + ln
            act_end[k] = es
            act_ind[k] = is_
            na = k + 1


@njit(cache=True)
def finalize_dense_i64_to_f64(acc_i64, out_f64, total):
    """In-place conversion of upper-triangle int64 ticks ``acc_i64`` (aliasing ``out_f64``) to
    symmetric float64 kinship."""
    n = acc_i64.shape[0]
    denom = 4.0 * float(total)
    for r in range(n):
        d = acc_i64[r, r]
        out_f64[r, r] = 0.5 + float(d) / denom
        for s in range(r + 1, n):
            v = float(acc_i64[r, s]) / denom
            out_f64[r, s] = v
            out_f64[s, r] = v


@njit(cache=True)
def partition_groups_to_blocks(hap, start, end, group_off, n, block_size):
    """Partition founder-grouped, start-sorted segments into individual blocks of size
    ``block_size``, preserving ``(group, start)`` order within each block with zero re-sorting."""
    n_groups = group_off.shape[0] - 1
    n_blocks = (n + block_size - 1) // block_size
    seg_cnt = np.zeros(n_blocks, dtype=np.int64)
    grp_cnt = np.zeros(n_blocks, dtype=np.int64)
    last_grp = np.full(n_blocks, -1, dtype=np.int64)
    for g in range(n_groups):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        for p in range(g0, g1):
            b = np.int64(hap[p] >> 1) // block_size
            seg_cnt[b] += 1
            if last_grp[b] != g:
                last_grp[b] = g
                grp_cnt[b] += 1
    blk_seg_off = np.empty(n_blocks + 1, dtype=np.int64)
    blk_grp_off = np.empty(n_blocks + 1, dtype=np.int64)
    acc_s = np.int64(0)
    acc_g = np.int64(0)
    for b in range(n_blocks):
        blk_seg_off[b] = acc_s
        blk_grp_off[b] = acc_g
        acc_s += seg_cnt[b]
        acc_g += grp_cnt[b]
    blk_seg_off[n_blocks] = acc_s
    blk_grp_off[n_blocks] = acc_g

    b_ind = np.empty(acc_s, dtype=np.uint16)
    b_start = np.empty(acc_s, dtype=start.dtype)
    b_end = np.empty(acc_s, dtype=end.dtype)
    b_gid = np.empty(acc_g, dtype=np.int32)
    b_goff = np.empty(acc_g + 1, dtype=np.int64)

    seg_cur = blk_seg_off[:-1].copy()
    grp_cur = blk_grp_off[:-1].copy()
    last_grp[:] = -1
    for g in range(n_groups):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        for p in range(g0, g1):
            ind = np.int64(hap[p] >> 1)
            b = ind // block_size
            if last_grp[b] != g:
                last_grp[b] = g
                kg = grp_cur[b]
                b_gid[kg] = np.int32(g)
                b_goff[kg] = seg_cur[b]
                grp_cur[b] = kg + 1
            sp = seg_cur[b]
            b_ind[sp] = np.uint16(ind - b * block_size)
            b_start[sp] = start[p]
            b_end[sp] = end[p]
            seg_cur[b] = sp + 1
    b_goff[acc_g] = acc_s

    blk_max_deg = np.zeros(n_blocks, dtype=np.int64)
    for b in range(n_blocks):
        md = np.int64(0)
        for kg in range(blk_grp_off[b], blk_grp_off[b + 1]):
            d = b_goff[kg + 1] - b_goff[kg]
            if d > md:
                md = d
        blk_max_deg[b] = md
    return b_ind, b_start, b_end, b_gid, b_goff, blk_grp_off, blk_max_deg


@njit(cache=True, parallel=True)
def kinship_tiled_dense(b_ind, b_start, b_end, b_gid, b_goff, blk_grp_off, blk_max_deg,
                        tile_bi, tile_bj, n, block_size, total, out):
    """L2-cache-tiled exact int64 founder sweep directly into symmetric ``out`` (float64 or
    float32). Uses only a ``block_size x block_size`` int64 working tile per thread."""
    n_tiles = tile_bi.shape[0]
    denom = 4.0 * float(total)
    for tid in prange(n_tiles):
        bi = tile_bi[tid]
        bj = tile_bj[tid]
        i0 = bi * block_size
        i1 = i0 + block_size
        if i1 > n:
            i1 = n
        j0 = bj * block_size
        j1 = j0 + block_size
        if j1 > n:
            j1 = n
        bi_len = i1 - i0
        bj_len = j1 - j0
        tile = np.zeros((bi_len, bj_len), dtype=np.int64)

        ka0 = blk_grp_off[bi]
        ka1 = blk_grp_off[bi + 1]

        if bi == bj:
            md = blk_max_deg[bi]
            if md >= 2:
                act_end = np.empty(md, dtype=b_end.dtype)
                act_ind = np.empty(md, dtype=np.int64)
                for kg in range(ka0, ka1):
                    p0 = b_goff[kg]
                    p1 = b_goff[kg + 1]
                    if p1 - p0 < 2:
                        continue
                    na = 0
                    for s in range(p0, p1):
                        st = b_start[s]
                        es = b_end[s]
                        is_ = np.int64(b_ind[s])
                        k = 0
                        for t in range(na):
                            er = act_end[t]
                            if er > st:
                                ir = act_ind[t]
                                act_end[k] = er
                                act_ind[k] = ir
                                k += 1
                                ln = np.int64(er if er < es else es) - np.int64(st)
                                if ir < is_:
                                    tile[ir, is_] += ln
                                elif ir > is_:
                                    tile[is_, ir] += ln
                                else:
                                    tile[ir, ir] += ln + ln
                        act_end[k] = es
                        act_ind[k] = is_
                        na = k + 1
            for r in range(bi_len):
                out[i0 + r, i0 + r] = 0.5 + float(tile[r, r]) / denom
                for s in range(r + 1, bi_len):
                    v = float(tile[r, s]) / denom
                    out[i0 + r, i0 + s] = v
                    out[i0 + s, i0 + r] = v
        else:
            kb0 = blk_grp_off[bj]
            kb1 = blk_grp_off[bj + 1]
            mda = blk_max_deg[bi]
            mdb = blk_max_deg[bj]
            if mda > 0 and mdb > 0:
                aa_end = np.empty(mda, dtype=b_end.dtype)
                aa_ind = np.empty(mda, dtype=np.int64)
                ab_end = np.empty(mdb, dtype=b_end.dtype)
                ab_ind = np.empty(mdb, dtype=np.int64)
                ka = ka0
                kb = kb0
                while ka < ka1 and kb < kb1:
                    ga = b_gid[ka]
                    gb = b_gid[kb]
                    if ga < gb:
                        ka += 1
                    elif gb < ga:
                        kb += 1
                    else:
                        a0 = b_goff[ka]
                        a1 = b_goff[ka + 1]
                        b0 = b_goff[kb]
                        b1 = b_goff[kb + 1]
                        pa = a0
                        pb = b0
                        na = 0
                        nb = 0
                        while (pa < a1 and (pb < b1 or nb > 0)) or (pb < b1 and (pa < a1 or na > 0)):
                            if pa < a1 and (pb == b1 or b_start[pa] <= b_start[pb]):
                                st = b_start[pa]
                                es = b_end[pa]
                                ir = np.int64(b_ind[pa])
                                pa += 1
                                k = 0
                                for t in range(nb):
                                    er = ab_end[t]
                                    if er > st:
                                        is_ = ab_ind[t]
                                        ab_end[k] = er
                                        ab_ind[k] = is_
                                        k += 1
                                        ln = np.int64(er if er < es else es) - np.int64(st)
                                        tile[ir, is_] += ln
                                nb = k
                                if pb < b1 and es > b_start[pb]:
                                    aa_end[na] = es
                                    aa_ind[na] = ir
                                    na += 1
                            else:
                                st = b_start[pb]
                                es = b_end[pb]
                                is_ = np.int64(b_ind[pb])
                                pb += 1
                                k = 0
                                for t in range(na):
                                    er = aa_end[t]
                                    if er > st:
                                        ir = aa_ind[t]
                                        aa_end[k] = er
                                        aa_ind[k] = ir
                                        k += 1
                                        ln = np.int64(er if er < es else es) - np.int64(st)
                                        tile[ir, is_] += ln
                                na = k
                                if pa < a1 and es > b_start[pa]:
                                    ab_end[nb] = es
                                    ab_ind[nb] = is_
                                    nb += 1
                        ka += 1
                        kb += 1
            for r in range(bi_len):
                for s in range(bj_len):
                    v = float(tile[r, s]) / denom
                    out[i0 + r, j0 + s] = v
                    out[j0 + s, i0 + r] = v


@njit(cache=True)
def sweep_chunk_ind_pairs(hap, start, end, group_off, active, state, out_ir, out_is, out_ln):
    """Stateful founder sweep emitting up to ``out_ir.shape[0]`` canonical individual-pair
    overlaps ``(ir <= is_, ln)`` per call. Enables strictly bounded memory for huge sparse CSR."""
    n_groups = group_off.shape[0] - 1
    cap = out_ir.shape[0]
    g = state[0]
    s = state[1]
    t = state[2]
    k = state[3]
    na = state[4]
    w = np.int64(0)
    while g < n_groups:
        g0 = group_off[g]
        g1 = group_off[g + 1]
        if s < g0:
            s = g0
            na = np.int64(0)
            t = np.int64(0)
            k = np.int64(0)
        while s < g1:
            st = start[s]
            es = end[s]
            is_ = hap[s] >> 1
            while t < na:
                r = active[t]
                er = end[r]
                if er > st:
                    if w == cap:
                        state[0] = g
                        state[1] = s
                        state[2] = t
                        state[3] = k
                        state[4] = na
                        return w
                    active[k] = r
                    k += 1
                    ir = hap[r] >> 1
                    ln = (er if er < es else es) - st
                    if ir <= is_:
                        out_ir[w] = ir
                        out_is[w] = is_
                    else:
                        out_ir[w] = is_
                        out_is[w] = ir
                    out_ln[w] = ln
                    w += 1
                t += 1
            na = k
            active[na] = s
            na += 1
            s += 1
            t = np.int64(0)
            k = np.int64(0)
        g += 1
        s = np.int64(-1)
        na = np.int64(0)
        t = np.int64(0)
        k = np.int64(0)
    state[0] = n_groups
    state[1] = np.int64(-1)
    state[2] = np.int64(0)
    state[3] = np.int64(0)
    state[4] = np.int64(0)
    return w


# -- Chromosome / stripe-streamed segment & fused band-kinship kernels -----------------------

@njit(cache=True)
def slice_mosaic_chrom_count(off, left, cur, c_start, c_end, start_p, counts):
    """Pass 1: advance per-haplotype cursors ``cur`` across chromosome ``[c_start, c_end)``
    and record the starting segment index and count for every haplotype."""
    n_haps = cur.shape[0]
    tot = np.int64(0)
    for h in range(n_haps):
        p = cur[h]
        e = off[h + 1]
        while p + 1 < e and np.int64(left[p + 1]) <= c_start:
            p += 1
        start_p[h] = p
        q = p + 1
        while q < e and np.int64(left[q]) < c_end:
            q += 1
        cnt = q - p
        counts[h] = cnt
        tot += cnt
        cur[h] = q - 1
    return tot


@njit(cache=True)
def slice_mosaic_chrom_fill(off, left, founder, start_p, counts, c_start, c_end, total,
                            out_hap, out_start, out_end, out_founder):
    """Pass 2: extract segments clipped to chromosome ``[c_start, c_end)``."""
    n_haps = start_p.shape[0]
    w = np.int64(0)
    for h in range(n_haps):
        p = start_p[h]
        cnt = counts[h]
        e_lim = off[h + 1]
        for _ in range(cnt):
            s = np.int64(left[p])
            if s < c_start:
                s = c_start
            en = np.int64(left[p + 1]) if p + 1 < e_lim else total
            if en > c_end:
                en = c_end
            out_hap[w] = h
            out_start[w] = s
            out_end[w] = en
            out_founder[w] = founder[p]
            w += 1
            p += 1


@njit(cache=True, parallel=True)
def overlap_count_per_ind_chrom(hap, start, end, group_off, n_ind, n_chunks, collect_diag,
                                per_ind, diag_ticks):
    """Count distinct-individual overlaps per ``ea >> 1`` individual (and optionally accumulate
    same-individual overlap ticks into ``diag_ticks``) for one chromosome."""
    n_groups = group_off.shape[0] - 1
    if n_groups <= 0:
        return
    if n_chunks < 1:
        n_chunks = 1
    if n_chunks > n_groups:
        n_chunks = n_groups
    per_buf = np.zeros((n_chunks, n_ind), dtype=np.int64)
    diag_buf = np.zeros((n_chunks, n_ind if collect_diag else 1), dtype=np.int64)
    for ch in prange(n_chunks):
        g_lo = (ch * n_groups) // n_chunks
        g_hi = ((ch + 1) * n_groups) // n_chunks
        max_deg = np.int64(0)
        for g in range(g_lo, g_hi):
            d = group_off[g + 1] - group_off[g]
            if d > max_deg:
                max_deg = d
        if max_deg < 2:
            continue
        act_end = np.empty(max_deg, dtype=end.dtype)
        act_ind = np.empty(max_deg, dtype=np.int64)
        for g in range(g_lo, g_hi):
            g0 = group_off[g]
            g1 = group_off[g + 1]
            if g1 - g0 < 2:
                continue
            na = 0
            for s in range(g0, g1):
                st = start[s]
                es = end[s]
                is_ = np.int64(hap[s] >> 1)
                k = 0
                for t in range(na):
                    er = act_end[t]
                    if er > st:
                        ir = act_ind[t]
                        act_end[k] = er
                        act_ind[k] = ir
                        k += 1
                        if ir != is_:
                            ea_ind = ir if ir < is_ else is_
                            per_buf[ch, ea_ind] += 1
                        elif collect_diag:
                            ln = np.int64(er if er < es else es) - np.int64(st)
                            diag_buf[ch, is_] += ln
                act_end[k] = es
                act_ind[k] = is_
                na = k + 1
    for i in range(n_ind):
        s_p = np.int64(0)
        for ch in range(n_chunks):
            s_p += per_buf[ch, i]
        per_ind[i] = s_p
        if collect_diag:
            s_d = np.int64(0)
            for ch in range(n_chunks):
                s_d += diag_buf[ch, i]
            diag_ticks[i] += s_d


@njit(cache=True)
def _sweep_stripe_group(hap, start, end, g0, g1, h0, h1, aa_end, aa_hap, ab_end, ab_hap,
                        emit_a, emit_b, emit_s, emit_e, w0, write):
    """Sweep one founder group ``[g0, g1)`` emitting distinct-individual overlaps with
    ``h0 <= min(hr, hs) < h1`` (``h0, h1`` must be even individual boundaries)."""
    # Fast scan for first and last segment in stripe A = [h0, h1)
    first_a = -1
    last_a = -1
    for p in range(g0, g1):
        hp = hap[p]
        if hp >= h0 and hp < h1:
            if first_a < 0:
                first_a = p
            last_a = p
    if first_a < 0:
        return np.int64(0)
    min_a_start = start[first_a]
    na = 0
    nb = 0
    w = w0
    for s in range(g0, g1):
        hs = hap[s]
        if hs < h0:
            continue
        st = start[s]
        es = end[s]
        if hs < h1:
            is_ = hs >> 1
            # A x A
            k = 0
            for t in range(na):
                er = aa_end[t]
                if er > st:
                    hr = aa_hap[t]
                    aa_end[k] = er
                    aa_hap[k] = hr
                    k += 1
                    if (hr >> 1) != is_:
                        if write:
                            if hr < hs:
                                emit_a[w] = hr
                                emit_b[w] = hs
                            else:
                                emit_a[w] = hs
                                emit_b[w] = hr
                            emit_s[w] = st
                            emit_e[w] = er if er < es else es
                        w += 1
            aa_end[k] = es
            aa_hap[k] = hs
            na = k + 1
            # A x B (hs < h1 <= hr and h1 even => distinct individuals, hs < hr always)
            if nb > 0:
                k = 0
                for t in range(nb):
                    er = ab_end[t]
                    if er > st:
                        hr = ab_hap[t]
                        ab_end[k] = er
                        ab_hap[k] = hr
                        k += 1
                        if write:
                            emit_a[w] = hs
                            emit_b[w] = hr
                            emit_s[w] = st
                            emit_e[w] = er if er < es else es
                        w += 1
                nb = k
        else:
            # B x A (hr < h1 <= hs and h1 even => distinct individuals, hr < hs always)
            if na > 0:
                k = 0
                for t in range(na):
                    er = aa_end[t]
                    if er > st:
                        hr = aa_hap[t]
                        aa_end[k] = er
                        aa_hap[k] = hr
                        k += 1
                        if write:
                            emit_a[w] = hr
                            emit_b[w] = hs
                            emit_s[w] = st
                            emit_e[w] = er if er < es else es
                        w += 1
                na = k
            if s < last_a:
                if es > min_a_start:
                    ab_end[nb] = es
                    ab_hap[nb] = hs
                    nb += 1
            elif na == 0:
                break
    return w - w0


@njit(cache=True)
def overlap_fill_stripe_seq(hap, start, end, group_off, h0, h1, emit_a, emit_b, emit_s, emit_e):
    """Sequential fill of distinct-individual overlaps in stripe ``[h0, h1)`` (avoids a second
    count pass when running single-threaded)."""
    n_groups = group_off.shape[0] - 1
    if n_groups <= 0:
        return np.int64(0)
    max_deg = np.int64(0)
    for g in range(n_groups):
        d = group_off[g + 1] - group_off[g]
        if d > max_deg:
            max_deg = d
    aa_end = np.empty(max_deg, dtype=end.dtype)
    aa_hap = np.empty(max_deg, dtype=hap.dtype)
    ab_end = np.empty(max_deg, dtype=end.dtype)
    ab_hap = np.empty(max_deg, dtype=hap.dtype)
    w = np.int64(0)
    for g in range(n_groups):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        if g1 - g0 < 2:
            continue
        w += _sweep_stripe_group(hap, start, end, g0, g1, h0, h1, aa_end, aa_hap, ab_end, ab_hap,
                                 emit_a, emit_b, emit_s, emit_e, w, True)
    return w


@njit(cache=True, parallel=True)
def overlap_count_stripe_par(hap, start, end, group_off, h0, h1, counts):
    """Parallel per-group overlap count for stripe ``[h0, h1)``."""
    dummy_h = np.empty(0, dtype=hap.dtype)
    dummy_s = np.empty(0, dtype=start.dtype)
    for g in prange(group_off.shape[0] - 1):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        d = g1 - g0
        if d < 2:
            counts[g] = 0
            continue
        aa_end = np.empty(d, dtype=end.dtype)
        aa_hap = np.empty(d, dtype=hap.dtype)
        ab_end = np.empty(d, dtype=end.dtype)
        ab_hap = np.empty(d, dtype=hap.dtype)
        counts[g] = _sweep_stripe_group(hap, start, end, g0, g1, h0, h1, aa_end, aa_hap,
                                        ab_end, ab_hap, dummy_h, dummy_h, dummy_s, dummy_s,
                                        np.int64(0), False)


@njit(cache=True, parallel=True)
def overlap_fill_stripe_par(hap, start, end, group_off, h0, h1, out_off, emit_a, emit_b,
                            emit_s, emit_e):
    """Parallel fill of distinct-individual overlaps for stripe ``[h0, h1)``."""
    for g in prange(group_off.shape[0] - 1):
        g0 = group_off[g]
        g1 = group_off[g + 1]
        d = g1 - g0
        if d < 2:
            continue
        aa_end = np.empty(d, dtype=end.dtype)
        aa_hap = np.empty(d, dtype=hap.dtype)
        ab_end = np.empty(d, dtype=end.dtype)
        ab_hap = np.empty(d, dtype=hap.dtype)
        _sweep_stripe_group(hap, start, end, g0, g1, h0, h1, aa_end, aa_hap, ab_end, ab_hap,
                            emit_a, emit_b, emit_s, emit_e, out_off[g], True)


@njit(cache=True)
def bucket_overlaps_by_ea(ea, eb, es, ee, h0, h1):
    """O(M) counting-sort of stripe overlaps by ``ea in [h0, h1)``, returning compact
    ``(b_eb, b_es, b_ee, ea_off)`` so each ``ea`` bucket is small and L1-cache resident."""
    n_h = h1 - h0
    m = ea.shape[0]
    cnt = np.zeros(n_h, dtype=np.int64)
    for i in range(m):
        cnt[np.int64(ea[i]) - h0] += 1
    ea_off = np.empty(n_h + 1, dtype=np.int64)
    acc = np.int64(0)
    for h in range(n_h):
        ea_off[h] = acc
        acc += cnt[h]
    ea_off[n_h] = acc
    cur = ea_off[:-1].copy()
    b_eb = np.empty(m, dtype=eb.dtype)
    b_es = np.empty(m, dtype=es.dtype)
    b_ee = np.empty(m, dtype=ee.dtype)
    for i in range(m):
        h = np.int64(ea[i]) - h0
        p = cur[h]
        b_eb[p] = eb[i]
        b_es[p] = es[i]
        b_ee[p] = ee[i]
        cur[h] = p + 1
    return b_eb, b_es, b_ee, ea_off


@njit(cache=True, inline="always")
def _less_eb_es(b_eb, b_es, i, kb, ks):
    bi = b_eb[i]
    return bi < kb or (bi == kb and b_es[i] < ks)


@njit(cache=True, inline="always")
def _gt_eb_es(b_eb, b_es, i, kb, ks):
    bi = b_eb[i]
    return bi > kb or (bi == kb and b_es[i] > ks)


@njit(cache=True)
def _heapsort_eb_es(b_eb, b_es, b_ee, lo, hi):
    """In-place heapsort fallback for ``(b_eb, b_es, b_ee)[lo:hi]`` ordered by ``(eb, es)``."""
    n = hi - lo
    for s in range(n // 2 - 1, -1, -1):
        root = s
        while True:
            ch = 2 * root + 1
            if ch >= n:
                break
            if ch + 1 < n and _less_eb_es(b_eb, b_es, lo + ch, b_eb[lo + ch + 1], b_es[lo + ch + 1]):
                ch += 1
            if _less_eb_es(b_eb, b_es, lo + root, b_eb[lo + ch], b_es[lo + ch]):
                tb, ts, te = b_eb[lo + root], b_es[lo + root], b_ee[lo + root]
                b_eb[lo + root], b_es[lo + root], b_ee[lo + root] = (
                    b_eb[lo + ch], b_es[lo + ch], b_ee[lo + ch])
                b_eb[lo + ch], b_es[lo + ch], b_ee[lo + ch] = tb, ts, te
                root = ch
            else:
                break
    for e in range(n - 1, 0, -1):
        tb, ts, te = b_eb[lo + e], b_es[lo + e], b_ee[lo + e]
        b_eb[lo + e], b_es[lo + e], b_ee[lo + e] = b_eb[lo], b_es[lo], b_ee[lo]
        b_eb[lo], b_es[lo], b_ee[lo] = tb, ts, te
        root = 0
        while True:
            ch = 2 * root + 1
            if ch >= e:
                break
            if ch + 1 < e and _less_eb_es(b_eb, b_es, lo + ch, b_eb[lo + ch + 1], b_es[lo + ch + 1]):
                ch += 1
            if _less_eb_es(b_eb, b_es, lo + root, b_eb[lo + ch], b_es[lo + ch]):
                tb, ts, te = b_eb[lo + root], b_es[lo + root], b_ee[lo + root]
                b_eb[lo + root], b_es[lo + root], b_ee[lo + root] = (
                    b_eb[lo + ch], b_es[lo + ch], b_ee[lo + ch])
                b_eb[lo + ch], b_es[lo + ch], b_ee[lo + ch] = tb, ts, te
                root = ch
            else:
                break


@njit(cache=True)
def _sort_bucket_eb_es(b_eb, b_es, b_ee, lo, hi):
    """In-place iterative introsort of ``(b_eb, b_es, b_ee)[lo:hi]`` by ``(eb, es)``."""
    n = hi - lo
    if n <= 1:
        return
    # Compute 2 * floor(log2(n)) depth limit
    depth = 0
    t = n
    while t > 1:
        t >>= 1
        depth += 2
    stk_lo = np.empty(64, dtype=np.int64)
    stk_hi = np.empty(64, dtype=np.int64)
    stk_dp = np.empty(64, dtype=np.int64)
    top = 0
    stk_lo[0] = lo
    stk_hi[0] = hi
    stk_dp[0] = depth
    top = 1
    while top > 0:
        top -= 1
        a = stk_lo[top]
        b = stk_hi[top]
        d = stk_dp[top]
        while b - a > 24:
            if d == 0:
                _heapsort_eb_es(b_eb, b_es, b_ee, a, b)
                a = b
                break
            d -= 1
            # Median-of-three pivot
            mid = (a + b) >> 1
            last = b - 1
            if _less_eb_es(b_eb, b_es, mid, b_eb[a], b_es[a]):
                tb, ts, te = b_eb[a], b_es[a], b_ee[a]
                b_eb[a], b_es[a], b_ee[a] = b_eb[mid], b_es[mid], b_ee[mid]
                b_eb[mid], b_es[mid], b_ee[mid] = tb, ts, te
            if _less_eb_es(b_eb, b_es, last, b_eb[mid], b_es[mid]):
                tb, ts, te = b_eb[mid], b_es[mid], b_ee[mid]
                b_eb[mid], b_es[mid], b_ee[mid] = b_eb[last], b_es[last], b_ee[last]
                b_eb[last], b_es[last], b_ee[last] = tb, ts, te
                if _less_eb_es(b_eb, b_es, mid, b_eb[a], b_es[a]):
                    tb, ts, te = b_eb[a], b_es[a], b_ee[a]
                    b_eb[a], b_es[a], b_ee[a] = b_eb[mid], b_es[mid], b_ee[mid]
                    b_eb[mid], b_es[mid], b_ee[mid] = tb, ts, te
            pb = b_eb[mid]
            ps = b_es[mid]
            # Hoare partition
            i = a
            j = last
            while True:
                while _less_eb_es(b_eb, b_es, i, pb, ps):
                    i += 1
                while _gt_eb_es(b_eb, b_es, j, pb, ps):
                    j -= 1
                if i >= j:
                    break
                tb, ts, te = b_eb[i], b_es[i], b_ee[i]
                b_eb[i], b_es[i], b_ee[i] = b_eb[j], b_es[j], b_ee[j]
                b_eb[j], b_es[j], b_ee[j] = tb, ts, te
                i += 1
                j -= 1
            cut = j + 1
            # Push larger partition, loop on smaller (guarantees stack depth <= log2(n))
            if cut - a > b - cut:
                stk_lo[top] = a
                stk_hi[top] = cut
                stk_dp[top] = d
                top += 1
                a = cut
            else:
                stk_lo[top] = cut
                stk_hi[top] = b
                stk_dp[top] = d
                top += 1
                b = cut
        # Insertion sort for small tail [a, b)
        for p in range(a + 1, b):
            vb, vs, ve = b_eb[p], b_es[p], b_ee[p]
            q = p - 1
            while q >= a and _gt_eb_es(b_eb, b_es, q, vb, vs):
                b_eb[q + 1] = b_eb[q]
                b_es[q + 1] = b_es[q]
                b_ee[q + 1] = b_ee[q]
                q -= 1
            b_eb[q + 1] = vb
            b_es[q + 1] = vs
            b_ee[q + 1] = ve


@njit(cache=True, parallel=True)
def sort_ea_buckets(b_eb, b_es, b_ee, ea_off):
    """Sort every ``ea`` bucket in-place by ``(eb, es)`` in L1 cache (lock-free parallel)."""
    for h in prange(ea_off.shape[0] - 1):
        _sort_bucket_eb_es(b_eb, b_es, b_ee, ea_off[h], ea_off[h + 1])


@njit(cache=True, parallel=True)
def merge_ea_buckets_count(b_eb, b_es, b_ee, ea_off, c_start, cm_per_tick, min_cm, keep_cnt):
    """Count merged segments ``>= min_cm`` in each sorted ``ea`` bucket (L1-resident, parallel)."""
    for h in prange(ea_off.shape[0] - 1):
        lo = ea_off[h]
        hi = ea_off[h + 1]
        if lo == hi:
            keep_cnt[h] = 0
            continue
        cur_b = b_eb[lo]
        cur_s = np.int64(b_es[lo])
        cur_e = np.int64(b_ee[lo])
        cnt = np.int64(0)
        for p in range(lo + 1, hi):
            b = b_eb[p]
            s = np.int64(b_es[p])
            e = np.int64(b_ee[p])
            if b == cur_b and s == cur_e:
                cur_e = e
            else:
                if (float(cur_e - c_start) * cm_per_tick
                        - float(cur_s - c_start) * cm_per_tick) >= min_cm:
                    cnt += 1
                cur_b = b
                cur_s = s
                cur_e = e
        if (float(cur_e - c_start) * cm_per_tick
                - float(cur_s - c_start) * cm_per_tick) >= min_cm:
            cnt += 1
        keep_cnt[h] = cnt


@njit(cache=True, parallel=True)
def merge_ea_buckets_fill(b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick, min_cm,
                          keep_off, out_ea, out_eb, out_st, out_en):
    """Fill merged segments ``>= min_cm`` from each sorted ``ea`` bucket (L1-resident, parallel)."""
    for h in prange(ea_off.shape[0] - 1):
        lo = ea_off[h]
        hi = ea_off[h + 1]
        w = keep_off[h]
        if lo == hi or w == keep_off[h + 1]:
            continue
        ha = h0 + h
        cur_b = b_eb[lo]
        cur_s = np.int64(b_es[lo])
        cur_e = np.int64(b_ee[lo])
        for p in range(lo + 1, hi):
            b = b_eb[p]
            s = np.int64(b_es[p])
            e = np.int64(b_ee[p])
            if b == cur_b and s == cur_e:
                cur_e = e
            else:
                if (float(cur_e - c_start) * cm_per_tick
                        - float(cur_s - c_start) * cm_per_tick) >= min_cm:
                    out_ea[w] = ha
                    out_eb[w] = cur_b
                    out_st[w] = cur_s
                    out_en[w] = cur_e
                    w += 1
                cur_b = b
                cur_s = s
                cur_e = e
        if (float(cur_e - c_start) * cm_per_tick
                - float(cur_s - c_start) * cm_per_tick) >= min_cm:
            out_ea[w] = ha
            out_eb[w] = cur_b
            out_st[w] = cur_s
            out_en[w] = cur_e


@njit(cache=True)
def merge_ea_buckets_bands_full(b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick,
                                edges, seg_min_cm, want_segs, band_acc, keep_cnt):
    """Merge sorted ``ea`` buckets, accumulate exact int64 ticks in a local per-pair buffer
    flushed once per ``(ir, is_)`` into ``band_acc[b][ir, is_]``, and record ``keep_cnt[h]``."""
    n_h = ea_off.shape[0] - 1
    n_edges = edges.shape[0]
    n_bands = n_edges + 1
    loc = np.zeros(n_bands, dtype=np.int64)
    for h in range(n_h):
        lo = ea_off[h]
        hi = ea_off[h + 1]
        if lo == hi:
            keep_cnt[h] = 0
            continue
        ir = np.int64(h0 + h) >> 1
        cur_b = b_eb[lo]
        cur_is = np.int64(cur_b) >> 1
        cur_s = np.int64(b_es[lo])
        cur_e = np.int64(b_ee[lo])
        cnt = np.int64(0)
        for p in range(lo + 1, hi):
            b = b_eb[p]
            s = np.int64(b_es[p])
            e = np.int64(b_ee[p])
            if b == cur_b and s == cur_e:
                cur_e = e
            else:
                ln_cm = (float(cur_e - c_start) * cm_per_tick
                         - float(cur_s - c_start) * cm_per_tick)
                bi = 0
                while bi < n_edges and ln_cm >= edges[bi]:
                    bi += 1
                loc[bi] += cur_e - cur_s
                if want_segs and ln_cm >= seg_min_cm:
                    cnt += 1
                next_is = np.int64(b) >> 1
                if next_is != cur_is:
                    for bb in range(n_bands):
                        v = loc[bb]
                        if v != 0:
                            band_acc[bb][ir, cur_is] += v
                            loc[bb] = 0
                    cur_is = next_is
                cur_b = b
                cur_s = s
                cur_e = e
        ln_cm = (float(cur_e - c_start) * cm_per_tick
                 - float(cur_s - c_start) * cm_per_tick)
        bi = 0
        while bi < n_edges and ln_cm >= edges[bi]:
            bi += 1
        loc[bi] += cur_e - cur_s
        if want_segs and ln_cm >= seg_min_cm:
            cnt += 1
        for bb in range(n_bands):
            v = loc[bb]
            if v != 0:
                band_acc[bb][ir, cur_is] += v
                loc[bb] = 0
        keep_cnt[h] = cnt


@njit(cache=True)
def merge_ea_buckets_bands_tri(b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick,
                               edges, seg_min_cm, want_segs, row_off, band_tri, keep_cnt):
    """As `merge_ea_buckets_bands_full`, flushing once per ``(ir, is_)`` into strictly-upper-
    triangle int64 arrays ``band_tri[b]``."""
    n_h = ea_off.shape[0] - 1
    n_edges = edges.shape[0]
    n_bands = n_edges + 1
    loc = np.zeros(n_bands, dtype=np.int64)
    for h in range(n_h):
        lo = ea_off[h]
        hi = ea_off[h + 1]
        if lo == hi:
            keep_cnt[h] = 0
            continue
        ir = np.int64(h0 + h) >> 1
        roff = row_off[ir]
        cur_b = b_eb[lo]
        cur_is = np.int64(cur_b) >> 1
        cur_s = np.int64(b_es[lo])
        cur_e = np.int64(b_ee[lo])
        cnt = np.int64(0)
        for p in range(lo + 1, hi):
            b = b_eb[p]
            s = np.int64(b_es[p])
            e = np.int64(b_ee[p])
            if b == cur_b and s == cur_e:
                cur_e = e
            else:
                ln_cm = (float(cur_e - c_start) * cm_per_tick
                         - float(cur_s - c_start) * cm_per_tick)
                bi = 0
                while bi < n_edges and ln_cm >= edges[bi]:
                    bi += 1
                loc[bi] += cur_e - cur_s
                if want_segs and ln_cm >= seg_min_cm:
                    cnt += 1
                next_is = np.int64(b) >> 1
                if next_is != cur_is:
                    idx = roff + cur_is
                    for bb in range(n_bands):
                        v = loc[bb]
                        if v != 0:
                            band_tri[bb][idx] += v
                            loc[bb] = 0
                    cur_is = next_is
                cur_b = b
                cur_s = s
                cur_e = e
        ln_cm = (float(cur_e - c_start) * cm_per_tick
                 - float(cur_s - c_start) * cm_per_tick)
        bi = 0
        while bi < n_edges and ln_cm >= edges[bi]:
            bi += 1
        loc[bi] += cur_e - cur_s
        if want_segs and ln_cm >= seg_min_cm:
            cnt += 1
        idx = roff + cur_is
        for bb in range(n_bands):
            v = loc[bb]
            if v != 0:
                band_tri[bb][idx] += v
                loc[bb] = 0
        keep_cnt[h] = cnt


@njit(cache=True, parallel=True)
def _mirror_upper_to_lower_tiled(mat):
    """Cache-blocked (64x64) parallel mirror of strict upper triangle into lower triangle."""
    n = mat.shape[0]
    B = 64
    n_blk = (n + B - 1) // B
    for bi in prange(n_blk):
        i0 = bi * B
        i1 = i0 + B
        if i1 > n:
            i1 = n
        # Diagonal tile
        for r in range(i0, i1):
            for s in range(r + 1, i1):
                mat[s, r] = mat[r, s]
        # Off-diagonal tiles (bj > bi)
        for bj in range(bi + 1, n_blk):
            j0 = bj * B
            j1 = j0 + B
            if j1 > n:
                j1 = n
            for r in range(i0, i1):
                for s in range(j0, j1):
                    mat[s, r] = mat[r, s]


@njit(cache=True)
def sum_bands_full_to_k_all(band_acc, diag_ticks, total, k_all):
    """Compute exact symmetric ``K_all`` (``2 * Phi``) from upper-triangle int64 ``band_acc``
    and per-individual autozygosity ticks ``diag_ticks``."""
    n = diag_ticks.shape[0]
    n_bands = len(band_acc)
    denom = 2.0 * float(total)
    tot_f = float(total)
    row_sum = np.empty(n, dtype=np.int64)
    for r in range(n):
        k_all[r, r] = 1.0 + float(diag_ticks[r]) / tot_f
        rem = n - r - 1
        if rem <= 0:
            continue
        for s in range(r + 1, n):
            row_sum[s] = 0
        for b in range(n_bands):
            arr = band_acc[b]
            for s in range(r + 1, n):
                row_sum[s] += arr[r, s]
        for s in range(r + 1, n):
            k_all[r, s] = float(row_sum[s]) / denom
    _mirror_upper_to_lower_tiled(k_all)


@njit(cache=True)
def finalize_band_full_inplace(acc_i64, out_f64, total):
    """In-place conversion of upper-triangle int64 band ticks ``acc_i64`` (aliasing ``out_f64``)
    to symmetric zero-diagonal float64 relatedness matrix ``ticks / (2 * total)``."""
    n = acc_i64.shape[0]
    denom = 2.0 * float(total)
    for r in range(n):
        out_f64[r, r] = 0.0
        for s in range(r + 1, n):
            out_f64[r, s] = float(acc_i64[r, s]) / denom
    _mirror_upper_to_lower_tiled(out_f64)


@njit(cache=True)
def sum_bands_tri_to_k_all(band_tri, diag_ticks, n, total, k_all):
    """Compute exact symmetric ``K_all`` (``2 * Phi``) from strictly-upper-triangle int64
    ``band_tri`` and ``diag_ticks``."""
    n_bands = len(band_tri)
    denom = 2.0 * float(total)
    tot_f = float(total)
    row_sum = np.empty(n, dtype=np.int64)
    base = np.int64(0)
    for r in range(n):
        k_all[r, r] = 1.0 + float(diag_ticks[r]) / tot_f
        rem = n - r - 1
        if rem <= 0:
            continue
        for k_ in range(rem):
            row_sum[k_] = 0
        for b in range(n_bands):
            arr = band_tri[b]
            for k_ in range(rem):
                row_sum[k_] += arr[base + k_]
        for k_ in range(rem):
            k_all[r, r + 1 + k_] = float(row_sum[k_]) / denom
        base += rem
    _mirror_upper_to_lower_tiled(k_all)


@njit(cache=True)
def unpack_strict_tri_band(tri, n, total, out):
    """Unpack one strictly-upper-triangle int64 band ``tri`` into symmetric zero-diagonal
    ``(n, n)`` array ``out``."""
    denom = 2.0 * float(total)
    idx = np.int64(0)
    for r in range(n):
        out[r, r] = 0.0
        for s in range(r + 1, n):
            out[r, s] = float(tri[idx]) / denom
            idx += 1
    _mirror_upper_to_lower_tiled(out)
