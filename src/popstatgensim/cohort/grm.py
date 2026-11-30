"""Genetic relationship matrices by streaming (design section 10).

``K = Z_w Z_wᵀ / D`` where ``Z_w[:, j] = (x_j - 2 p_j) [2 p_j (1 - p_j)]^(alpha/2)`` over the
polymorphic sites of the view and ``D = Σ_j [2 p_j (1 - p_j)]^(1 + alpha)``. For the default
``alpha = -1`` the columns are the standardized genotypes and ``D`` is the number of polymorphic
sites, so ``K = Z Zᵀ / m``; for any ``alpha`` the expected diagonal of an outbred individual in
Hardy-Weinberg equilibrium is 1. Frequencies are in-sample (`GenotypeView.freq`); monomorphic
sites carry no information and are left out of both ``Z_w`` and the count.

Memory: one ``(n, n)`` float64 accumulator (``loco=True``: one per chromosome, plus one, since the
output is one matrix per chromosome) and one ``(n, n)`` float32 block product, plus one site block.
"""

from __future__ import annotations

import numpy as np

from .genotypes import as_view
from .records import GRM

__all__ = ["grm", "grm_matrix"]

#: Rows symmetrized per step when filling the lower triangle (bounds the temporary).
_SYM_CHUNK = 2048


def _site_weights(freq: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-site column scale (applied to standardized columns), denominator terms, polymorphic."""
    v = 2.0 * freq * (1.0 - freq)
    poly = v > 0
    scale = np.zeros_like(v)
    denom = np.zeros_like(v)
    scale[poly] = v[poly] ** ((1.0 + alpha) / 2.0)
    denom[poly] = v[poly] ** (1.0 + alpha)
    return scale, denom, poly


def _syrk_into(acc: np.ndarray, z: np.ndarray, tmp: np.ndarray | None) -> np.ndarray | None:
    """``acc[upper] += (z zᵀ)[upper]``: float32 BLAS product, float64 accumulation.

    ``acc`` is Fortran-ordered float64; ``z`` is (n, w), C-contiguous. Returns the float32
    product buffer for reuse (its lower triangle is never written by ``ssyrk``, so stays 0).
    """
    from scipy.linalg import blas

    if z.dtype == np.float64:
        blas.dsyrk(1.0, z.T, beta=1.0, c=acc, trans=1, overwrite_c=1)
        return tmp
    if tmp is None:
        tmp = np.zeros(acc.shape, dtype=np.float32, order="F")
    tmp = blas.ssyrk(1.0, z.T, beta=0.0, c=tmp, trans=1, overwrite_c=1)
    acc += tmp
    return tmp


def _symmetrize_upper(K: np.ndarray) -> None:
    """Copy the upper triangle of square ``K`` onto its lower triangle, in row chunks."""
    n = K.shape[0]
    for a in range(0, n, _SYM_CHUNK):
        b = min(n, a + _SYM_CHUNK)
        if a:
            K[a:b, :a] = K[:a, a:b].T
        d = K[a:b, a:b]
        il = np.tril_indices(b - a, -1)
        d[il] = d.T[il]


def grm_matrix(view, *, alpha: float = -1.0, loco: bool = False, block_size: int | None = None,
               block_dtype=np.float32):
    """The numerics of `grm`, returning plain arrays.

    Returns
    -------
    loco=False: ``(K, n_sites)`` with ``K`` (n, n) float64.
    loco=True: ``(chroms, [K_c], [n_sites_c])``: for each chromosome ``c`` of the view, the
    matrix over the polymorphic sites of all other chromosomes.
    """
    view = as_view(view)
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("a GRM needs distinct individuals")
    n = view.n
    scale, denom, poly = _site_weights(view.freq, float(alpha))
    weighted = float(alpha) != -1.0
    block_dtype = np.dtype(block_dtype)
    if not loco:
        if not poly.any():
            raise ValueError("no polymorphic site in the view")
        K = np.zeros((n, n), dtype=np.float64, order="F")
        tmp = None
        for sl, z in view.blocks(block_size, dtype=block_dtype):
            if weighted:
                z *= scale[sl].astype(block_dtype)
            tmp = _syrk_into(K, z, tmp)
        del tmp
        K /= denom.sum()
        _symmetrize_upper(K)
        return K.T, int(poly.sum())

    chrom = view.store.map.chrom[view.sites]
    bounds = view.chrom_bounds
    chroms = [int(chrom[a]) for a in bounds[:-1]]
    if len(chroms) < 2:
        raise ValueError("loco=True needs sites on at least two chromosomes")
    parts = [np.zeros((n, n), dtype=np.float64, order="F") for _ in chroms]
    d_c = np.array([denom[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:])])
    m_c = np.array([int(poly[a:b].sum()) for a, b in zip(bounds[:-1], bounds[1:])])
    starts = bounds[:-1]
    tmp = None
    for sl, z in view.blocks(block_size, dtype=block_dtype, by_chromosome=True):
        k = int(np.searchsorted(starts, sl.start, side="right") - 1)
        if weighted:
            z *= scale[sl].astype(block_dtype)
        tmp = _syrk_into(parts[k], z, tmp)
    del tmp
    total = np.zeros((n, n), dtype=np.float64, order="F")
    for P in parts:
        total += P
    d_all, m_all = d_c.sum(), int(m_c.sum())
    out, n_sites = [], []
    for k, P in enumerate(parts):
        if m_all - m_c[k] == 0:
            raise ValueError(f"no polymorphic site outside chromosome {chroms[k]}")
        np.subtract(total, P, out=P)
        P /= d_all - d_c[k]
        _symmetrize_upper(P)
        out.append(P.T)
        n_sites.append(int(m_all - m_c[k]))
    return chroms, out, n_sites


def grm(view, *, alpha: float = -1.0, loco: bool = False, dtype=np.float64,
        block_size: int | None = None, label: str = "snp"):
    """Genetic relationship matrix of a genotype view (or a cohort), by streaming.

    Parameters
    ----------
    view : GenotypeView or cohort
    alpha : float
        Frequency weighting: site ``j`` gets weight ``[2 p_j (1 - p_j)]^(1 + alpha)`` relative
        to its share of ``K`` (``alpha = -1``: every standardized site counts equally; ``alpha
        = 0``: raw centred dosages, common sites dominate).
    loco : bool
        Also leave each chromosome out: returns one GRM per chromosome, built from the
        per-chromosome partial sums of one pass (``K_{-c} = (Σ_d S_d - S_c) / (D - D_c)``), not
        by recomputing.
    dtype : numpy dtype
        Dtype of the returned matrices (accumulation is always float64).
    block_size : int, optional
        Sites per block (default `default_block_size` at float32).
    label : str
        Component label of the record (``"snp"``).

    Returns
    -------
    GRM
        ``K`` (n, n), rows in view order; ``n_sites`` = number of *polymorphic* sites of the
        view used (monomorphic sites are left out of the count as well as of ``K``).
    dict[int, GRM] when ``loco=True``
        Keyed by the chromosome ``c`` left out (in view order), labelled ``"<label>_loco<c>"``
        (estimators name their parameters after the label).

    Notes
    -----
    Each site block (float32, standardized) is multiplied with BLAS ``ssyrk`` (upper triangle
    only) and added into a float64 accumulator, so rounding stays at float32 precision within
    one block of a few thousand sites and float64 across blocks.
    """
    view = as_view(view)
    if not loco:
        K, m = grm_matrix(view, alpha=alpha, block_size=block_size)
        return GRM(K.astype(dtype, copy=False), m, view.individuals, label)
    chroms, Ks, ms = grm_matrix(view, alpha=alpha, loco=True, block_size=block_size)
    return {c: GRM(K.astype(dtype, copy=False), m, view.individuals, f"{label}_loco{c}")
            for c, K, m in zip(chroms, Ks, ms)}
