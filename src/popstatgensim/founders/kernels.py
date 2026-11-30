"""Numba kernels of the founder generators (imported lazily by the generators that use them)."""

from __future__ import annotations

from numba import njit, prange

__all__ = ["copy_block"]


@njit(cache=True)
def _dense_source(v, leaf, a, cumq, P):
    """Panel row chosen by the uniform ``v``: leaf ``leaf`` (or, for an admixed haplotype with
    ``a >= 0``, the leaf where ``v`` falls in ``cumq[a]``), then a uniform haplotype of it."""
    if a >= 0:
        n_leaves = cumq.shape[1]
        leaf = 0
        while leaf < n_leaves - 1 and v >= cumq[a, leaf]:
            leaf += 1
        lo = cumq[a, leaf - 1] if leaf > 0 else 0.0
        width = cumq[a, leaf] - lo
        v = (v - lo) / width if width > 0 else 0.0
    h = int(v * P)
    if h >= P:
        h = P - 1
    return leaf * P + h


@njit(cache=True, parallel=True)
def copy_block(panel, carry, ev_off, ev_col, ev_src, dcol, dprob, du, row_leaf, row_adm, cumq,
               P, out):
    """Copy panel alleles along each haplotype for one block of sites.

    Two kinds of switch: sparse events given as lists, and dense columns decided here from one
    uniform per haplotype and column.

    Parameters
    ----------
    panel : (n_leaves * P, w) uint8
        Panel alleles at the block's sites; rows ``leaf * P .. leaf * P + P - 1`` are a leaf's.
    carry : (K,) int32, updated in place
        Panel row each haplotype copies on entering the block; on return, on leaving it.
    ev_off : (K+1,) int64
        Haplotype ``r``'s sparse events are ``ev_off[r]:ev_off[r+1]``, sorted by column.
    ev_col, ev_src : (E,) int64
        Column at which an event takes effect and the panel row copied from it on.
    dcol : (D,) int64, increasing
        Dense columns: a switch happens at ``dcol[d]`` with probability ``dprob[d]``.
    dprob : (D,) float64
    du : (K, D) float64
        Uniforms on [0, 1). Haplotype ``r`` switches at ``dcol[d]`` when ``u = du[r, d] <
        dprob[d]``, and ``u / dprob[d]`` (uniform given the switch) picks the new row.
    row_leaf : (K,) int64
        Leaf of each haplotype (ignored for admixed ones).
    row_adm : (K,) int64
        Row of ``cumq`` for admixed haplotypes, -1 otherwise.
    cumq : (n_admixed_haps, n_leaves) float64
        Cumulative ancestry proportions of admixed haplotypes.
    P : int
        Panel size per leaf.
    out : (K, w) uint8
        Filled with ``out[r, j] = panel[state of r at column j, j]``.
    """
    k, w = out.shape
    nd = dcol.shape[0]
    for r in prange(k):
        s = carry[r]
        e = ev_off[r]
        end = ev_off[r + 1]
        d = 0
        for j in range(w):
            if d < nd and dcol[d] == j:
                u = du[r, d]
                if u < dprob[d]:
                    s = _dense_source(u / dprob[d], row_leaf[r], row_adm[r], cumq, P)
                d += 1
            while e < end and ev_col[e] == j:
                s = ev_src[e]
                e += 1
            out[r, j] = panel[s, j]
        carry[r] = s
