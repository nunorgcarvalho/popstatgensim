"""Numba kernels of the redraw rounds of `ages._run_generation` (one pass each, in place).

A round is: fresh noise for the children outside the limits, the years ``bol + e``, the pinning
of the sexes' mean difference and of the mean gap, and the limits. The means stay numpy's (the
caller takes them over the gathered buffers these kernels fill), so the years are the same bits
as the vectorized numpy round.
"""

from __future__ import annotations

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
