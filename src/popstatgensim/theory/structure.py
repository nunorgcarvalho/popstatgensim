"""Population-structure summaries from allele frequencies."""

from __future__ import annotations

import numpy as np

__all__ = ["fst"]


def fst(p1, p2, method: str = "hudson", n1: int | None = None, n2: int | None = None) -> float:
    """F_ST between two populations as a ratio of means over informative sites.

    Variants with a non-finite frequency in either population are dropped. With
    ``num`` and ``denom`` the per-variant numerator and denominator below, the result
    is ``mean(num) / mean(denom)`` over variants with ``denom > 0``.

    * ``"hudson"`` (default): ``num = (p1 - p2)^2 - p1 (1 - p1) / (2 n1 - 1) - p2 (1 - p2) / (2 n2 - 1)``,
      ``denom = p1 + p2 - 2 p1 p2`` (Hudson's estimator as recommended by Bhatia et al. 2013).
      The two subtracted terms correct for finite samples of ``2 n`` haplotypes from ``n``
      diploid individuals; they are left out when ``n1`` and ``n2`` are not given, which is
      right for population (not sample) frequencies, e.g. when every individual of a
      generation is used.
    * ``"wright"``: ``num = (p1 - p2)^2 / 4``, ``denom = pbar (1 - pbar)`` with
      ``pbar = (p1 + p2) / 2``: the variance of the two frequencies around their mean over the
      total heterozygosity term, Wright's definition for two equally weighted populations. No
      finite-sample correction. (The alpha omitted the factor 1/4, so its "wright" values were
      four times these.)

    Parameters
    ----------
    p1, p2 : array-like of float
        Allele frequencies, 1-D with equal length.
    method : {"wright", "hudson"}
        Estimator (case-insensitive).
    n1, n2 : int, optional
        Sample sizes in diploid individuals (``2 n`` haplotypes), each >= 1. Used only by
        ``"hudson"``; give both or neither. Leave them out when the frequencies are those of
        the whole population (no sampling).

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For bad shapes, frequencies outside [0, 1], no finite or no informative
        variants, a missing/too-small sample size, or an unknown method.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)

    if p1.ndim != 1 or p2.ndim != 1:
        raise ValueError("`p1` and `p2` must both be 1-dimensional arrays.")
    if p1.shape != p2.shape:
        raise ValueError("`p1` and `p2` must have the same length.")

    valid = np.isfinite(p1) & np.isfinite(p2)
    if not np.any(valid):
        raise ValueError("`p1` and `p2` must contain at least one finite allele frequency.")
    p1 = p1[valid]
    p2 = p2[valid]

    if np.any((p1 < 0) | (p1 > 1)) or np.any((p2 < 0) | (p2 > 1)):
        raise ValueError("Allele frequencies must lie between 0 and 1.")

    method = method.lower()
    if method == "wright":
        p_bar = (p1 + p2) / 2
        num = (p1 - p2) ** 2 / 4
        denom = p_bar * (1 - p_bar)
    elif method == "hudson":
        if (n1 is None) != (n2 is None):
            raise ValueError("Give both `n1` and `n2`, or neither.")
        num = (p1 - p2) ** 2
        if n1 is not None:
            if n1 < 1 or n2 < 1:
                raise ValueError("`n1` and `n2` must both be at least 1 for the Hudson estimator.")
            num = num - p1 * (1 - p1) / (2 * n1 - 1) - p2 * (1 - p2) / (2 * n2 - 1)
        denom = p1 + p2 - 2 * p1 * p2
    else:
        raise ValueError("`method` must be either 'wright' or 'hudson'.")

    informative = denom > 0
    if not np.any(informative):
        raise ValueError("No informative variants remain after filtering monomorphic sites.")
    return float(np.mean(num[informative]) / np.mean(denom[informative]))
