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
