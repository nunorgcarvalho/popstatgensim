"""Numba kernels of the founder generators (imported lazily by the generators that use them)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

__all__ = ["copy_block"]


@njit(cache=True, parallel=True)
def copy_block(panel, carry, ev_off, ev_col, ev_src, out):
    """Copy panel alleles along each haplotype for one block of sites.

    Parameters
    ----------
    panel : (P, w) uint8
        Panel alleles at the block's sites.
    carry : (K,) int32, updated in place
        Panel row each haplotype copies on entering the block; on return, on leaving it.
    ev_off : (K+1,) int64
        Haplotype ``r``'s switch events are ``ev_off[r]:ev_off[r+1]``, sorted by column.
    ev_col : (E,) int64
        Block column (site) at which an event takes effect: the haplotype copies ``ev_src``
        from that site on (the last event of a column wins).
    ev_src : (E,) int64
        New panel row.
    out : (K, w) uint8
        Filled with ``out[r, j] = panel[state of r at column j, j]``.
    """
    k, w = out.shape
    for r in prange(k):
        s = carry[r]
        e = ev_off[r]
        end = ev_off[r + 1]
        for j in range(w):
            while e < end and ev_col[e] == j:
                s = ev_src[e]
                e += 1
            out[r, j] = panel[s, j]
        carry[r] = s
