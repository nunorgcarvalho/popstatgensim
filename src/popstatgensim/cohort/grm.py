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

import math

import numpy as np

from .genotypes import as_view
from .records import GRM

__all__ = ["dgrm", "grm", "grm_matrix", "rdr_grms"]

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


def rdr_grms(view, mother, father, *, block_size: int | None = None, dtype=np.float64,
             labels: tuple[str, str, str] = ("o", "p", "op")) -> list:
    """The three relationship matrices of relatedness disequilibrium regression (RDR).

    For offspring genotypes ``x_o`` (``view``) and parental genotype sums
    ``g = x_mother + x_father`` (rows of ``mother`` and ``father`` aligned with ``view``), with
    in-sample frequencies ``p_o`` (offspring) and ``p_par = mean(g) / 4``:

    ``Z_o = (x_o - 2 p_o) / sqrt(2 p_o (1 - p_o))``, ``Z_p = (g - 4 p_par) / sqrt(2 p_par
    (1 - p_par))`` (variance 2 under Hardy-Weinberg and random mating), and over the ``M`` sites
    polymorphic in both

    - ``R_oo = Z_o Z_oᵀ / M`` (label ``"o"``),
    - ``R_pp = Z_p Z_pᵀ / (2 M)`` (``"p"``),
    - ``R_op = (Z_o Z_pᵀ + Z_p Z_oᵀ) / (2 M)`` (``"op"``, indefinite),

    the alpha's ``get_RDR_SNP_GRMs`` (``alpha_inventory.md`` section 4) with in-sample binomial
    standardization. Each matrix has unit expected diagonal, so in ``y = g_o + g_par + e`` the
    variance components are ``Var(g_o)``, ``Var(g_par)`` and ``2 Cov(g_o, g_par)``.

    Parameters
    ----------
    view, mother, father : GenotypeView (or cohorts)
        Same sites, same number of rows.
    block_size : int, optional
    dtype : numpy dtype
        Of the returned matrices (accumulation is float64).
    labels : three str

    Returns
    -------
    list of three GRM
        Rows in ``view``'s order (``individuals`` are the offspring), ``n_sites = M``.
    """
    from .genotypes import default_block_size

    view, mother, father = as_view(view), as_view(mother), as_view(father)
    for v, name in ((mother, "mother"), (father, "father")):
        if v.n != view.n or not np.array_equal(v.sites, view.sites):
            raise ValueError(f"the {name} view must have the offspring view's sites and rows")
    n = view.n
    p_o = view.freq
    p_p = 0.5 * (np.asarray(mother.freq) + np.asarray(father.freq))
    use = (p_o > 0) & (p_o < 1) & (p_p > 0) & (p_p < 1)
    M = int(use.sum())
    if M == 0:
        raise ValueError("no site is polymorphic in both the offspring and their parents")
    s_o = np.zeros_like(p_o)
    s_p = np.zeros_like(p_p)
    s_o[use] = 1.0 / np.sqrt(2.0 * p_o[use] * (1.0 - p_o[use]))
    s_p[use] = 1.0 / np.sqrt(2.0 * p_p[use] * (1.0 - p_p[use]))
    Koo = np.zeros((n, n))
    Kpp = np.zeros((n, n))
    Kop = np.zeros((n, n))
    w = default_block_size(n, 8 * 3) if block_size is None else int(block_size)
    for a in range(0, view.m, w):
        b = min(view.m, a + w)
        cols = np.flatnonzero(use[a:b])
        if cols.size == 0:
            continue
        zo = view._decode(a, b)[:, cols].astype(np.float64)
        zo -= 2.0 * p_o[a:b][cols]
        zo *= s_o[a:b][cols]
        zp = (mother._decode(a, b)[:, cols].astype(np.float64)
              + father._decode(a, b)[:, cols])
        zp -= 4.0 * p_p[a:b][cols]
        zp *= s_p[a:b][cols]
        Koo += zo @ zo.T
        Kpp += zp @ zp.T
        Kop += zo @ zp.T
    Koo /= M
    Kpp /= 2.0 * M
    Kop = (Kop + Kop.T) / (2.0 * M)
    ind = view.individuals
    if np.unique(ind).shape[0] != n:
        raise ValueError("the offspring view repeats individuals; a GRM needs distinct rows")
    return [GRM(K.astype(dtype, copy=False), M, ind, lab)
            for K, lab in zip((Koo, Kpp, Kop), labels)]


def dgrm(view, *, method: str = "genome_wide", grm=None, block_size: int | None = None,
         dtype=np.float64, label: str = "dgrm"):
    """The assortative-mating disequilibrium relationship matrix (DGRM) of a genotype view.

    The alpha's ``Population.get_DGRM`` (``alpha_inventory.md`` section 4). Under assortative
    mating, causal variants become correlated across the genome (gametic-phase disequilibrium),
    which adds to ``Var(g)`` a term that no ordinary GRM captures; the DGRM is the relationship
    matrix of that term, used as a second variance component next to the GRM (DGREML). This is
    *not* a dominance relationship matrix.

    Both methods start from the GRM ``K = Z Zᵀ / M`` (`grm`: in-sample binomial
    standardization ``(x - 2p) / sqrt(2p(1-p))`` over the ``M`` polymorphic sites, which is the
    alpha's ``std_method="binomial"`` default; the observed-SD standardization is not offered,
    since AM inflates the per-site genotype variance it would divide by):

    - ``"genome_wide"``: ``H = K K - (n / M) K`` and ``D = H / (tr(H) / n)``, so the mean
      diagonal is 1.
    - ``"between_chroms"`` (the construction of the authors' ``makeDGRM.cpp``): with
      ``S_c = Z_c Z_cᵀ`` the cross-product of chromosome ``c``'s standardized genotypes and
      ``S = Σ_c S_c = M K``, ``B = (S S - Σ_c S_c S_c) / (n M²)`` keeps only products of sites
      on different chromosomes (so linkage disequilibrium within a chromosome does not enter),
      and ``D = (1 - Σ_c π_c²) / mean(diag B) · B`` with ``π_c = M_c / M`` the share of
      polymorphic sites on chromosome ``c``.

    The result is symmetrized, ``(D + Dᵀ) / 2``.

    Parameters
    ----------
    view : GenotypeView or cohort
    method : {"genome_wide", "between_chroms"}
    grm : GRM, optional
        The view's GRM if already computed (``"genome_wide"`` only; its rows must be the
        view's individuals).
    block_size : int, optional
    dtype : numpy dtype
        Of the returned matrix (computation is float64).
    label : str

    Returns
    -------
    GRM
        ``K`` (n, n) the DGRM, ``n_sites`` the polymorphic sites used, labelled ``label``.

    Raises
    ------
    ValueError
        For an unknown method, a normalization of (numerically) zero, or ``"between_chroms"``
        on a view with sites on fewer than two chromosomes (an unlinked map has one nominal
        chromosome).

    Notes
    -----
    Memory: three ``(n, n)`` float64 matrices for ``"genome_wide"``; ``"between_chroms"`` holds
    ``S``, ``Σ_c S_c S_c`` and one ``S_c`` at a time, then ``S S``.
    """
    view = as_view(view)
    method = str(method).strip().lower()
    n = view.n
    if method == "genome_wide":
        if grm is not None:
            if not np.array_equal(np.asarray(grm.individuals), view.individuals):
                raise ValueError("grm must have the view's individuals, in order")
            K, M = np.asarray(grm.K, dtype=np.float64), int(grm.n_sites)
        else:
            K, M = grm_matrix(view, block_size=block_size)
        H = K @ K
        H -= (n / M) * K
        C = float(np.trace(H)) / n
        if math.isclose(C, 0.0, abs_tol=1e-12):
            raise ValueError("DGRM normalization constant tr(H)/n is (numerically) zero")
        D = H / C
    elif method == "between_chroms":
        if grm is not None:
            raise ValueError("grm= is only used by method='genome_wide'")
        bounds = view.chrom_bounds
        if bounds.size < 3:
            raise ValueError("method='between_chroms' needs sites on at least two chromosomes")
        p = np.asarray(view.freq)
        S = np.zeros((n, n))
        W = np.zeros((n, n))
        m_c = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            pa = p[a:b]
            mk = int(np.sum((pa > 0) & (pa < 1)))
            if mk == 0:
                continue
            Kc, mk = grm_matrix(view.subset(sites=np.arange(a, b)), block_size=block_size)
            Sc = Kc * mk
            S += Sc
            W += Sc @ Sc
            m_c.append(mk)
        if len(m_c) < 2:
            raise ValueError("method='between_chroms' needs polymorphic sites on two chromosomes")
        M = int(sum(m_c))
        B = (S @ S - W) / (n * float(M) ** 2)
        del W, S
        b_bar = float(np.trace(B)) / n
        if math.isclose(b_bar, 0.0, abs_tol=1e-12):
            raise ValueError("between-chromosome DGRM normalization is (numerically) zero")
        pi = np.asarray(m_c, dtype=np.float64) / M
        D = ((1.0 - float(np.sum(pi * pi))) / b_bar) * B
    else:
        raise ValueError(f"method must be 'genome_wide' or 'between_chroms', got {method!r}")
    D = 0.5 * (D + D.T)
    return GRM(D.astype(dtype, copy=False), M, view.individuals, label)
