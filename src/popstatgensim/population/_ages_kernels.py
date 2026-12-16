"""Numba kernels of the redraw rounds of `ages._run_generation` (one pass each, in place).

A round is: fresh noise for the children outside the limits, the years ``bol + e``, the pinning
of the sexes' mean difference and of the mean gap, and the limits. The means stay numpy's (the
caller takes them over the gathered buffers these kernels fill), so the years are the same bits
as the vectorized numpy round.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def round_years(bol, e, fresh, bad, sd_n, fi, mi, yr, buf_f, buf_m):
    """``e[bad] = sd_n * fresh[bad]`` (when ``fresh`` is not empty), ``yr = bol + e``, and the
    years of the daughters (``fi``) and sons (``mi``) gathered into ``buf_f``, ``buf_m``."""
    if fresh.shape[0]:
        for i in range(e.shape[0]):
            if bad[i]:
                e[i] = sd_n * fresh[i]
    for i in range(e.shape[0]):
        yr[i] = bol[i] + e[i]
    for k in range(fi.shape[0]):
        buf_f[k] = yr[fi[k]]
    for k in range(mi.shape[0]):
        buf_m[k] = yr[mi[k]]


@njit(cache=True)
def shift_sexes(yr, sign, hg, pmid, gap):
    """``yr -= sign * hg`` (``sign`` +1 daughters, -1 sons; exact) and ``gap = yr - pmid``."""
    for i in range(yr.shape[0]):
        y = yr[i] - sign[i] * hg
        yr[i] = y
        gap[i] = y - pmid[i]


@njit(cache=True)
def shift_and_limits(yr, c, ym, yp, min_age, max_mother, bad, redrawn):
    """``yr += c``, then ``bad`` = outside the limits (``-inf``/``inf`` for none) and
    ``redrawn |= bad``; returns whether any child is outside."""
    out = False
    for i in range(yr.shape[0]):
        y = yr[i] + c
        yr[i] = y
        gm = y - ym[i]
        b = (gm < min_age) or ((y - yp[i]) < min_age) or (gm > max_mother)
        bad[i] = b
        redrawn[i] = redrawn[i] or b
        out = out or b
    return out


@njit(cache=True)
def pcg_csr(indptr, indices, data, dinv, rhs, x, rtol, maxiter):
    """Jacobi-preconditioned conjugate gradients solving ``N x = rhs`` in place on ``x`` for
    symmetric positive-definite CSR matrix ``(indptr, indices, data)`` to relative residual
    ``||r||_2 <= rtol * ||rhs||_2``. Returns 0 on convergence, else ``maxiter``."""
    n = rhs.shape[0]
    bnorm2 = 0.0
    for i in range(n):
        b = rhs[i]
        bnorm2 += b * b
    if bnorm2 == 0.0:
        for i in range(n):
            x[i] = 0.0
        return 0
    tol2 = (rtol * rtol) * bnorm2
    r = np.empty(n, dtype=rhs.dtype)
    z = np.empty(n, dtype=rhs.dtype)
    p = np.empty(n, dtype=rhs.dtype)
    Ap = np.empty(n, dtype=rhs.dtype)
    rnorm2 = 0.0
    rz = 0.0
    for i in range(n):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        ri = rhs[i] - s
        r[i] = ri
        rnorm2 += ri * ri
        zi = dinv[i] * ri
        z[i] = zi
        p[i] = zi
        rz += ri * zi
    if rnorm2 <= tol2:
        return 0
    for _ in range(maxiter):
        pAp = 0.0
        for i in range(n):
            s = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                s += data[k] * p[indices[k]]
            Ap[i] = s
            pAp += p[i] * s
        if pAp <= 0.0:
            break
        alpha = rz / pAp
        rnorm2 = 0.0
        rz_new = 0.0
        for i in range(n):
            x[i] += alpha * p[i]
            ri = r[i] - alpha * Ap[i]
            r[i] = ri
            rnorm2 += ri * ri
            zi = dinv[i] * ri
            z[i] = zi
            rz_new += ri * zi
        if rnorm2 <= tol2:
            return 0
        beta = rz_new / rz
        rz = rz_new
        for i in range(n):
            p[i] = z[i] + beta * p[i]
    return maxiter
