"""Reference computations for founder-generator tests: F_ST, r^2 by distance, kernel oracle."""

import numpy as np


def hudson_fst(pa, pb, na, nb):
    """Hudson's F_ST (Bhatia et al. 2013) as a ratio of averages over sites.

    ``pa``, ``pb``: sample allele frequencies; ``na``, ``nb``: sample sizes in haplotypes.
    """
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    num = (pa - pb) ** 2 - pa * (1 - pa) / (na - 1) - pb * (1 - pb) / (nb - 1)
    den = pa * (1 - pb) + pb * (1 - pa)
    return num.sum() / den.sum()


def r2_at_lag(h, lag):
    """Unbiased r^2 between sites ``j`` and ``j + lag`` of haplotypes ``h`` (K, M).

    Returns the per-pair values ``r^2 - (1 - r^2) / (K - 2)`` for pairs where both sites are
    polymorphic.
    """
    h = np.asarray(h, dtype=np.float64)
    k = h.shape[0]
    p = h.mean(axis=0)
    sd = h.std(axis=0)
    x, y = h[:, :-lag], h[:, lag:]
    cov = (x * y).mean(axis=0) - p[:-lag] * p[lag:]
    ok = (sd[:-lag] > 0) & (sd[lag:] > 0)
    r2 = cov[ok] ** 2 / (sd[:-lag][ok] ** 2 * sd[lag:][ok] ** 2)
    return r2 - (1 - r2) / (k - 2), np.flatnonzero(ok)


def copy_block_reference(panel, carry, ev_off, ev_col, ev_src):
    """Plain numpy version of ``founders.kernels.copy_block``: returns (out, new carry)."""
    k, w = carry.shape[0], panel.shape[1]
    out = np.empty((k, w), dtype=np.uint8)
    carry = carry.copy()
    for r in range(k):
        state = np.full(w, -1, dtype=np.int64)
        s = carry[r]
        cols, srcs = ev_col[ev_off[r]:ev_off[r + 1]], ev_src[ev_off[r]:ev_off[r + 1]]
        for j in range(w):
            hit = np.flatnonzero(cols == j)
            if hit.size:
                s = srcs[hit[-1]]
            state[j] = s
        out[r] = panel[state, np.arange(w)]
        carry[r] = s
    return out, carry
