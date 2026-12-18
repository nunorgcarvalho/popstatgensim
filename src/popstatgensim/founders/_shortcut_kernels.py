"""Compiled kernels of the shortcut founders (generator D, nested label panels;
`founders.shortcut`).

Every level's chunk process is counter-based: for a haplotype ``i`` of level ``l - 1`` on
chromosome ``c``, the chromosome is cut into blocks of ``W_l`` ticks, and block ``b`` holds a
Poisson(``lam_l * W_l / ticks_per_morgan``) number of breakpoints at uniform positions, each
with two uniforms that choose the level-``l`` panel haplotype copied from there on. The
haplotype copied at the chromosome's start comes from block ``-1``. All draws come from a
splitmix64 hash of ``(seed, l, i, c, b)``, so any piece of any mosaic can be drawn alone, in
any order, with the same result: a Poisson process of rate ``lam_l`` per Morgan whose chunks
copy independent panel haplotypes, exactly as in the prototype (``shortcut_proto.py``).

Level arrays (``J`` levels, ``K`` regions; row ``l`` is level ``l + 1``):

- ``lam`` (J,) chunk rate per Morgan; ``width`` (J,) int64 block width in ticks;
- ``alpha`` (J,) probability of copying the own region's panel (else a region drawn by share);
- ``pooled`` (J,) uint8: one panel for all regions (then region is ignored);
- ``cum`` (K,) cumulative region shares;
- ``P`` (J, K) int64 panel size per region (pooled: ``P[l, 0]``);
- ``off`` (J, K + 1) int64 first id of each region's panel (pooled: ``off[l] = [0, P]``).
"""

from __future__ import annotations

import numba as nb
import numpy as np

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
_INV53 = 1.0 / 9007199254740992.0
#: Largest number of breakpoints drawn in one block (mean 1; never reached in practice).
MAX_EVENTS = 64


@nb.njit(inline="always", cache=True)
def _mix(z):
    z = z + _GOLD
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@nb.njit(inline="always", cache=True)
def _key(seed, level, ident, chrom, block):
    z = _mix(np.uint64(seed))
    z = _mix(z ^ np.uint64(level))
    z = _mix(z ^ np.uint64(ident))
    z = _mix(z ^ np.uint64(chrom))
    return _mix(z ^ np.uint64(block + 1))


@nb.njit(inline="always", cache=True)
def _unif(state):
    """(uniform in [0, 1), next state)."""
    state = state + _GOLD
    return (np.float64(_mix(state) >> _S11)) * _INV53, state


@nb.njit(cache=True)
def _block_events(key, mu, width, pos, u1, u2):
    """Breakpoints of one block: their count, offsets in the block (sorted) and uniforms."""
    u, st = _unif(key)
    p = np.exp(-mu)
    cum = p
    k = 0
    while u > cum and k < MAX_EVENTS:
        k += 1
        p *= mu / k
        cum += p
    for e in range(k):
        v, st = _unif(st)
        x = np.int64(v * width)
        a, st = _unif(st)
        b, st = _unif(st)
        j = e
        while j > 0 and pos[j - 1] > x:          # insertion sort by position
            pos[j] = pos[j - 1]
            u1[j] = u1[j - 1]
            u2[j] = u2[j - 1]
            j -= 1
        pos[j] = x
        u1[j] = a
        u2[j] = b
    return k


@nb.njit(inline="always", cache=True)
def _draw_ptr(a, b, region, lvl, alpha, pooled, cum, P, off):
    if pooled[lvl]:
        return np.int64(b * P[lvl, 0])
    r2 = region
    if a >= alpha[lvl]:
        v = (a - alpha[lvl]) / (1.0 - alpha[lvl])
        K = cum.shape[0]
        r2 = 0
        while r2 < K - 1 and v >= cum[r2]:
            r2 += 1
    return off[lvl, r2] + np.int64(b * P[lvl, r2])


@nb.njit(cache=True)
def _ptr_at(seed, lvl, ident, region, chrom, c0, c1, x, lam, width, tpm, alpha, pooled, cum, P,
            off, pos, u1, u2):
    """The level-(lvl+1) panel haplotype that haplotype ``ident`` copies at tick ``x``."""
    W = width[lvl]
    mu = lam[lvl] * W / tpm
    b = (x - c0) // W
    while b >= 0:
        k = _block_events(_key(seed, lvl, ident, chrom, b), mu, W, pos, u1, u2)
        base = c0 + b * W
        best = -1
        for e in range(k):
            p = base + pos[e]
            if p <= x and p < c1:
                best = e
        if best >= 0:
            return _draw_ptr(u1[best], u2[best], region, lvl, alpha, pooled, cum, P, off)
        b -= 1
    a, st = _unif(_key(seed, lvl, ident, chrom, -1))
    bb, st = _unif(st)
    return _draw_ptr(a, bb, region, lvl, alpha, pooled, cum, P, off)


@nb.njit(cache=True, nogil=True)
def compose_level(seed, lvl, qh, qs, qe, qid, qreg, qchrom, bounds, lam, width, tpm, alpha,
                  pooled, cum, P, off, oh, os_, oe, oid):
    """Pieces of the level-(lvl+1) mosaic over the query intervals ``[qs, qe)`` of haplotypes
    ``qid`` (owner ``qh``, region ``qreg``, chromosome ``qchrom``), in query order; touching
    pieces of one owner with the same pointer are merged. Returns the count, or -1 when the
    output arrays are too small."""
    pos = np.empty(MAX_EVENTS, np.int64)
    u1 = np.empty(MAX_EVENTS)
    u2 = np.empty(MAX_EVENTS)
    cap = oh.shape[0]
    n = 0
    W = width[lvl]
    mu = lam[lvl] * W / tpm
    for t in range(qh.shape[0]):
        c = qchrom[t]
        c0, c1 = bounds[c], bounds[c + 1]
        s, e = qs[t], qe[t]
        ptr = _ptr_at(seed, lvl, qid[t], qreg[t], c, c0, c1, s, lam, width, tpm, alpha, pooled,
                      cum, P, off, pos, u1, u2)
        cur = s
        b0 = (s - c0) // W
        b1 = (e - 1 - c0) // W
        for b in range(b0, b1 + 1):
            k = _block_events(_key(seed, lvl, qid[t], c, b), mu, W, pos, u1, u2)
            base = c0 + b * W
            for ev in range(k):
                p = base + pos[ev]
                if p <= s or p >= e or p >= c1:
                    continue
                q = _draw_ptr(u1[ev], u2[ev], qreg[t], lvl, alpha, pooled, cum, P, off)
                if q != ptr:
                    if n > 0 and oh[n - 1] == qh[t] and oid[n - 1] == ptr and oe[n - 1] == cur:
                        oe[n - 1] = p
                    else:
                        if n >= cap:
                            return -1
                        oh[n] = qh[t]
                        os_[n] = cur
                        oe[n] = p
                        oid[n] = ptr
                        n += 1
                    ptr = q
                    cur = p
        if n > 0 and oh[n - 1] == qh[t] and oid[n - 1] == ptr and oe[n - 1] == cur:
            oe[n - 1] = e
        else:
            if n >= cap:
                return -1
            oh[n] = qh[t]
            os_[n] = cur
            oe[n] = e
            oid[n] = ptr
            n += 1
    return n


@nb.njit(cache=True, nogil=True)
def ptr_at_points(seed, lvl, ident, region, chrom, x, bounds, lam, width, tpm, alpha, pooled,
                  cum, P, off, out):
    """`_ptr_at` for many points."""
    pos = np.empty(MAX_EVENTS, np.int64)
    u1 = np.empty(MAX_EVENTS)
    u2 = np.empty(MAX_EVENTS)
    for t in range(ident.shape[0]):
        c = chrom[t]
        out[t] = _ptr_at(seed, lvl, ident[t], region[t], c, bounds[c], bounds[c + 1], x[t], lam,
                         width, tpm, alpha, pooled, cum, P, off, pos, u1, u2)


@nb.njit(cache=True)
def labels_at_sites(ph, ps, pe, plab, row_of_owner, site_ticks, site_col, out):
    """Fill ``out[row, col]`` with the label of each piece ``(owner ph, [ps, pe), plab)`` at the
    sites it covers; pieces of one owner are sorted by start and ``site_ticks`` is sorted."""
    m = site_ticks.shape[0]
    j = 0
    prev = -1
    for t in range(ph.shape[0]):
        if ph[t] != prev:
            prev = ph[t]
            # first site at or after this owner's first piece
            lo, hi = 0, m
            while lo < hi:
                mid = (lo + hi) // 2
                if site_ticks[mid] < ps[t]:
                    lo = mid + 1
                else:
                    hi = mid
            j = lo
        r = row_of_owner[ph[t]]
        while j < m and site_ticks[j] < pe[t]:
            if site_ticks[j] >= ps[t]:
                out[r, site_col[j]] = plab[t]
            j += 1


@nb.njit(cache=True)
def label_alleles(seed, labels, sites, thr, out):
    """Allele of label ``labels[r, k]`` at site ``sites[k]``: a uniform hashed from (seed, site,
    label) below the site's threshold ``thr[k]`` (the model frequency times 2^53)."""
    R, M = labels.shape
    for k in range(M):
        zs = _mix(np.uint64(seed) ^ _mix(np.uint64(sites[k])))
        t = thr[k]
        for r in range(R):
            z = _mix(zs ^ np.uint64(labels[r, k]))
            out[r, k] = 1 if (z >> _S11) < t else 0


@nb.njit(cache=True)
def merge_runs(owner, start, end, lab, keep):
    """Mark pieces that start a new run (owner or label changes, or a gap)."""
    n = owner.shape[0]
    for t in range(n):
        keep[t] = (t == 0 or owner[t] != owner[t - 1] or lab[t] != lab[t - 1]
                   or start[t] != end[t - 1])
