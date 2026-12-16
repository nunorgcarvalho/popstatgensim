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
