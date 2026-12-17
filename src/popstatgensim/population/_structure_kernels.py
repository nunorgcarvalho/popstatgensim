"""Numba kernels for `population.structure`: binary-search migration and family moves."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def _searchsorted_right_row(cum, row, x):
    """First column ``j`` in ``[0, D)`` with ``cum[row, j] > x`` (exact match to
    ``np.searchsorted(cum[row], x, side='right')``)."""
    lo = 0
    hi = cum.shape[1]
    while lo < hi:
        mid = (lo + hi) >> 1
        if cum[row, mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return np.int32(lo)


@njit(cache=True, parallel=True)
def migrate_searchsorted(cum, birth, u, out):
    """Draw each adult's mating deme from ``cum[birth[i]]`` using uniform ``u[i]``."""
    for i in prange(birth.shape[0]):
        out[i] = _searchsorted_right_row(cum, birth[i], u[i])


@njit(cache=True, parallel=True)
def move_families_by_union(cum, order, starts, deme, u, has_twins, twin_follow, co, out):
    """Birth demes of all children grouped by union (``order[starts[g]:starts[g+1]]``).

    Each union is processed independently in order of its children; twins born after their
    co-twin (within the same union) inherit their co-twin's birth deme directly.
    """
    n_unions = starts.shape[0] - 1
    for g in prange(n_unions):
        s0 = starts[g]
        s1 = starts[g + 1]
        c0 = order[s0]
        cur_d = deme[c0]
        out[c0] = cur_d
        for p in range(s0 + 1, s1):
            c = order[p]
            if has_twins and twin_follow[c]:
                cur_d = out[co[c]]
            else:
                cur_d = _searchsorted_right_row(cum, cur_d, u[c])
            out[c] = cur_d


@njit(cache=True, parallel=True)
def move_families_step(cum, src, u, cur, mv, out_new):
    """One rank step of `move_families` (fallback when a co-twin index crosses unions)."""
    for i in prange(cur.shape[0]):
        if mv[i]:
            out_new[i] = _searchsorted_right_row(cum, src[i], u[cur[i]])


@njit(cache=True, inline="always")
def _searchsorted_right_1d(arr, lo, hi, x):
    """First index ``j`` in ``[lo, hi)`` with ``arr[j] > x``."""
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, inline="always")
def _sample_sparse_one(row, x, stay_end, long_end, long_prob, long_cum,
                       indptr, indices, local_cum):
    """Draw destination deme for ``row`` from sparse local + stay + rank-1 long-range jump."""
    se = stay_end[row]
    if x < se:
        return np.int32(row)
    le = long_end[row]
    if x < le and long_prob > 0.0:
        u_long = (x - se) / long_prob
        pos = _searchsorted_right_1d(long_cum, 0, long_cum.shape[0], u_long)
        if pos >= long_cum.shape[0]:
            pos = long_cum.shape[0] - 1
        return np.int32(pos)
    start = indptr[row]
    end = indptr[row + 1]
    if start >= end:
        return np.int32(row)
    pos = _searchsorted_right_1d(local_cum, start, end, x)
    if pos >= end:
        pos = end - 1
    return indices[pos]


@njit(cache=True, parallel=True)
def migrate_sparse(birth, u, stay_end, long_end, long_prob, long_cum,
                   indptr, indices, local_cum, out):
    """Draw each adult's mating deme from a sparse dispersal representation."""
    for i in prange(birth.shape[0]):
        out[i] = _sample_sparse_one(birth[i], u[i], stay_end, long_end, long_prob,
                                    long_cum, indptr, indices, local_cum)


@njit(cache=True, parallel=True)
def move_families_by_union_sparse(order, starts, deme, u, has_twins, twin_follow, co,
                                  stay_end, long_end, long_prob, long_cum,
                                  indptr, indices, local_cum, out):
    """Birth demes of all children grouped by union using a sparse dispersal kernel."""
    n_unions = starts.shape[0] - 1
    for g in prange(n_unions):
        s0 = starts[g]
        s1 = starts[g + 1]
        c0 = order[s0]
        cur_d = deme[c0]
        out[c0] = cur_d
        for p in range(s0 + 1, s1):
            c = order[p]
            if has_twins and twin_follow[c]:
                cur_d = out[co[c]]
            else:
                cur_d = _sample_sparse_one(cur_d, u[c], stay_end, long_end, long_prob,
                                           long_cum, indptr, indices, local_cum)
            out[c] = cur_d


@njit(cache=True, parallel=True)
def move_families_step_sparse(src, u, cur, mv, stay_end, long_end, long_prob, long_cum,
                              indptr, indices, local_cum, out_new):
    """One rank step of `move_families` (sparse fallback when a co-twin crosses unions)."""
    for i in prange(cur.shape[0]):
        if mv[i]:
            out_new[i] = _sample_sparse_one(src[i], u[cur[i]], stay_end, long_end, long_prob,
                                            long_cum, indptr, indices, local_cum)


@njit(cache=True)
def build_sparse_local_cum(indptr, probs, long_end, local_scale, out_cum):
    """Fill CSR cumulative thresholds ``long_end[row] + cumsum(local_scale * probs[row])``."""
    D = indptr.shape[0] - 1
    for r in range(D):
        s = indptr[r]
        e = indptr[r + 1]
        if s < e:
            acc = long_end[r]
            for j in range(s, e - 1):
                acc += local_scale * probs[j]
                out_cum[j] = acc
            out_cum[e - 1] = np.inf
