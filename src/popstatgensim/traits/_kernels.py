"""Numba kernels of the trait engine.

Plain arrays in and out, no randomness. Each has a numpy reference implementation in
``tests/traits/test_traits_kernels.py``.
"""

from __future__ import annotations

from numba import njit, prange


@njit(cache=True, parallel=True)
def gather_dot(x, rows, b, het, out):
    """``out[i, :] += T(x[rows[i], :]) @ b`` for every ``i`` with ``rows[i] >= 0``.

    Parameters
    ----------
    x : (r, w) uint8
        Decoded dosages (0/1/2) of a block of ``w`` sites for ``r`` individuals.
    rows : (n,) int64
        Row of ``x`` for each output individual; -1 leaves the output row unchanged.
    b : (w, k) float64
        Effects of ``k`` components at the block's sites (0 where a component is not causal).
    het : bool
        Genotype term: the dosage itself (False) or the heterozygote indicator ``x == 1`` (True).
    out : (n, k) float64
        Accumulated in place.
    """
    n = rows.shape[0]
    w = x.shape[1]
    k = b.shape[1]
    for i in prange(n):
        r = rows[i]
        if r < 0:
            continue
        for j in range(w):
            d = x[r, j]
            if het:
                t = 1.0 if d == 1 else 0.0
            else:
                t = float(d)
            if t != 0.0:
                for c in range(k):
                    out[i, c] += t * b[j, c]
