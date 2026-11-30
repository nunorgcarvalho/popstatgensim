"""Closed-form expected polygenic-score accuracy (Daetwyler et al. 2008)."""

from __future__ import annotations

import numpy as np

__all__ = ["expected_r2", "n_for_r2"]


def expected_r2(h2, n, m):
    """Expected PGS R^2 under the Daetwyler et al. (2008) approximation.

    ``R2 = h2^2 / (h2 + m / n)``

    Parameters
    ----------
    h2 : float or numpy.ndarray
        Heritability of the trait.
    n : float or numpy.ndarray
        GWAS sample size.
    m : float or numpy.ndarray
        Number of independent variants (effective number of loci).

    Returns
    -------
    float or numpy.ndarray
        Expected R^2; a float for scalar inputs, an array otherwise.
    """
    h2, n, m = (np.asarray(x, dtype=float) for x in (h2, n, m))
    out = h2 ** 2 / (h2 + m / n)
    return float(out) if out.ndim == 0 else out


def n_for_r2(r2, h2, m):
    """GWAS sample size implied by :func:`expected_r2` (its inverse in ``n``).

    ``n = r2 m / (h2 (h2 - r2))``

    The formula is not validated: ``r2 >= h2`` gives a non-positive or infinite ``n``
    (R^2 cannot reach ``h2`` at finite sample size).

    Parameters
    ----------
    r2 : float or numpy.ndarray
        Target expected R^2.
    h2 : float or numpy.ndarray
        Heritability of the trait.
    m : float or numpy.ndarray
        Number of independent variants.

    Returns
    -------
    float or numpy.ndarray
    """
    r2, h2, m = (np.asarray(x, dtype=float) for x in (r2, h2, m))
    with np.errstate(divide="ignore"):
        out = r2 * m / (h2 * (h2 - r2))
    return float(out) if out.ndim == 0 else out
