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
                    emit_len[w] = min(end[r], end[s]) - st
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
        dummy_i = np.empty(0, dtype=np.int64)
        counts[g] = _sweep(hap, start, end, g0, g1, active, dummy_i, dummy_i, dummy_i, 0,
                           False)


@njit(cache=True, parallel=True)
def overlap_fill(hap, start, end, group_off, out_off, emit_a, emit_b, emit_len):
    """Write the overlapping segment pairs counted by `overlap_count`."""
    for g in prange(group_off.shape[0] - 1):
        g0, g1 = group_off[g], group_off[g + 1]
        active = np.empty(g1 - g0, dtype=np.int64)
        _sweep(hap, start, end, g0, g1, active, emit_a, emit_b, emit_len, out_off[g], True)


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
