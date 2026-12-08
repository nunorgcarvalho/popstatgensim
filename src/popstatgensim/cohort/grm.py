"""Genetic relationship matrices by streaming (design section 10).

``K = Z_w Z_wᵀ / D`` where ``Z_w[:, j] = (x_j - 2 p_j) [2 p_j (1 - p_j)]^(alpha/2)`` over the
polymorphic sites of the view and ``D = Σ_j [2 p_j (1 - p_j)]^(1 + alpha)``. For the default
``alpha = -1`` the columns are the standardized genotypes and ``D`` is the number of polymorphic
sites, so ``K = Z Zᵀ / m``; for any ``alpha`` the expected diagonal of an outbred individual in
Hardy-Weinberg equilibrium is 1. Frequencies are in-sample (`GenotypeView.freq`); monomorphic
sites carry no information and are left out of both ``Z_w`` and the count.

Backends
--------
``backend="falconer"`` (the default) builds the matrices with :func:`falconer.grm.build`,
:func:`falconer.grm.rdr` and :func:`falconer.grm.dgrm` on the 2-bit packed genotypes
(`GenotypeView.packed_bed`): the same single-precision products and float32 packed-triangle
accumulators as GCTA/MPH, agreeing with the native matrices to single-precision rounding (about
1e-6). ``backend="native"`` is the numpy implementation below, the reference the Falconer backend
is tested against, and needs nothing optional; ``backend="auto"`` picks Falconer when it is
installed. ``n_threads`` is the thread count of Falconer's kernel and BLAS; ``None`` (the
default of every function here) is the environment's count (`core.threads`).

Memory. Native: one ``(n, n)`` float64 accumulator (``loco=True``: one per chromosome, plus one,
since the output is one matrix per chromosome) and one ``(n, n)`` float32 block product, plus one
site block; the records hold dense matrices. Falconer: one packed float32 triangle (``n² / 2``
entries, ``2 n²`` bytes) per matrix built, plus one site block of about 128 MB, and the records
keep those triangles as they are (packed `GRM` records, normalized in place): ``2 n²`` bytes per
matrix, against ``8 n²`` for a dense float64 matrix. The estimators hand the triangles to Falconer
without a copy; ``GRM.K`` expands one to a dense ``dtype`` array on demand. `grm_matrix`, which
returns plain arrays, expands them (one matrix at a time, freeing each triangle).
"""

from __future__ import annotations

import math

import numpy as np

from ..core.threads import resolve_threads
from .genotypes import as_view
from .gwas import _parent_rows, _resolve_backend
from .records import GRM

__all__ = ["dgrm", "grm", "grm_matrix", "rdr_grms", "rdr_grms_from_sums"]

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


def _falconer_geno(view):
    """``(packed, n)`` of the view, as Falconer's kernels take genotypes."""
    return view.packed_bed(), view.n


def _chrom_labels(view) -> np.ndarray:
    return np.asarray(view.store.map.chrom[view.sites])


def _dense(gset, k: int, dtype, tile_bytes: int = 1 << 26) -> np.ndarray:
    """GRM ``k`` of a Falconer ``GRMSet`` as a dense symmetric ``(n, n)`` array (C-ordered).

    Built from full columns in tiles straight into the output of ``dtype``, so the only
    transient besides the packed triangle is one ``(n, tile)`` float32 tile.
    """
    n = gset.n
    out = np.empty((n, n), dtype=dtype, order="F")
    w = max(32, min(n, tile_bytes // (4 * max(n, 1))))
    for a in range(0, n, w):
        b = min(n, a + w)
        out[:, a:b] = gset.columns(k, np.arange(a, b))
    return out.T


def _packed(gset, k: int) -> np.ndarray:
    """GRM ``k`` of a Falconer ``GRMSet`` as a normalized packed float32 triangle, by scaling
    the set's own triangle in place (no copy; the set is not to be used afterwards).

    Falconer holds ``S = Z Zᵀ`` with its normalizer ``wt``; scaling by ``float32(1 / wt)``
    is exactly what ``GRMSet.columns`` (hence `_dense`) applies, so the entries equal those
    of the dense matrix bit for bit.
    """
    g = gset.G[k]
    w = float(gset.wt[k])
    if w != 1.0:
        g *= np.float32(1.0 / w)
    return g


def _packed_record(gset, k: int, n_sites: int, individuals, label: str, dtype) -> GRM:
    return GRM.from_packed(_packed(gset, k), n_sites, individuals, label, dtype=dtype,
                           validate=False)        # Falconer checked the triangle is finite


def _grm_matrix_falconer(view, alpha, loco, block_size, dtype, n_threads, records=None):
    """`grm_matrix` by Falconer: dense arrays, or with ``records=(individuals, label)`` packed
    `GRM` records (one, or one per chromosome left out)."""
    from ..estimators._falconer import falconer

    fg = falconer("grm")
    geno = _falconer_geno(view)
    chrom = _chrom_labels(view) if loco else None
    res = fg.build(geno, alpha=float(alpha), loco=loco, chrom=chrom, block_snps=block_size,
                   n_threads=resolve_threads(n_threads))
    if not loco:
        if records is not None:
            return _packed_record(res, 0, int(res.n_snps[0]), records[0], records[1], dtype)
        return _dense(res, 0, dtype), int(res.n_snps[0])
    bounds = view.chrom_bounds
    chroms = [int(chrom[a]) for a in bounds[:-1]]
    out_c, out_K, out_m = [], [], []
    for c in chroms:
        gset = res.pop(str(c), None)
        if gset is None:              # a chromosome without polymorphic sites: nothing is left out
            continue
        out_c.append(c)
        m = int(gset.n_snps[0])
        if records is not None:
            out_K.append(_packed_record(gset, 0, m, records[0], f"{records[1]}_loco{c}", dtype))
        else:
            out_K.append(_dense(gset, 0, dtype))
        out_m.append(m)
        del gset
    if records is not None:
        return dict(zip(out_c, out_K))
    return out_c, out_K, out_m


def grm_matrix(view, *, alpha: float = -1.0, loco: bool = False, block_size: int | None = None,
               block_dtype=np.float32, backend: str = "falconer", n_threads: int | None = None,
               dtype=np.float64):
    """The numerics of `grm`, returning plain arrays.

    ``backend`` is ``"falconer"`` (default), ``"native"`` or ``"auto"`` (see the module
    docstring); ``block_dtype`` (precision of the site blocks) is a native-only option, and
    ``n_threads`` a Falconer-only one. ``dtype`` is that of the returned matrices.

    Returns
    -------
    loco=False: ``(K, n_sites)`` with ``K`` (n, n) of ``dtype`` (float64).
    loco=True: ``(chroms, [K_c], [n_sites_c])``: for each chromosome ``c`` of the view, the
    matrix over the polymorphic sites of all other chromosomes. With Falconer a chromosome
    without a polymorphic site is not listed (native lists it, with the matrix of all the sites).
    """
    backend = _resolve_backend(backend)
    view = as_view(view)
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("a GRM needs distinct individuals")
    if backend == "falconer":
        if loco and view.chrom_bounds.shape[0] < 3:
            raise ValueError("loco=True needs sites on at least two chromosomes")
        return _grm_matrix_falconer(view, alpha, loco, block_size, np.dtype(dtype), n_threads)
    out = _grm_matrix_native(view, alpha, loco, block_size, block_dtype)
    if not loco:
        return out[0].astype(dtype, copy=False), out[1]
    return out[0], [K.astype(dtype, copy=False) for K in out[1]], out[2]


def _grm_matrix_native(view, alpha, loco, block_size, block_dtype):
    """`grm_matrix` by numpy and BLAS on decoded blocks (float64 accumulators)."""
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
        block_size: int | None = None, label: str = "snp", backend: str = "falconer",
        n_threads: int | None = None):
    """Genetic relationship matrix of a genotype view (or a cohort), by streaming.

    Parameters
    ----------
    view : GenotypeView or cohort
    alpha : float
        Frequency weighting: site ``j`` gets weight ``[2 p_j (1 - p_j)]^(1 + alpha)`` relative
        to its share of ``K`` (``alpha = -1``: every standardized site counts equally; ``alpha
        = 0``: raw centered dosages, common sites dominate).
    loco : bool
        Also leave each chromosome out: returns one GRM per chromosome, built from the
        per-chromosome partial sums of one pass (``K_{-c} = (Σ_d S_d - S_c) / (D - D_c)``), not
        by recomputing.
    dtype : numpy dtype
        Dtype of the returned matrices (native accumulation is float64, Falconer's float32).
    block_size : int, optional
        Sites per block (default: `default_block_size` at float32 natively, about 128 MB of
        float32 with Falconer).
    label : str
        Component label of the record (``"snp"``).
    backend : {"falconer", "native", "auto"}
        :func:`falconer.grm.build` on the packed genotypes (default; needs Falconer, an optional
        dependency), the numpy reference, or Falconer when installed and numpy otherwise. See
        the module docstring for the memory of each.
    n_threads : int or None
        Threads of Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    GRM
        ``K`` (n, n), rows in view order; ``n_sites`` = number of *polymorphic* sites of the
        view used (monomorphic sites are left out of the count as well as of ``K``). With the
        Falconer backend a packed record (Falconer's single-precision triangle, ``2 n²`` bytes;
        ``K`` expands it to ``dtype`` on demand), natively a dense one.
    dict[int, GRM] when ``loco=True``
        Keyed by the chromosome ``c`` left out (in view order), labeled ``"<label>_loco<c>"``
        (estimators name their parameters after the label).

    Notes
    -----
    Natively, each site block (float32, standardized) is multiplied with BLAS ``ssyrk`` (upper
    triangle only) and added into a float64 accumulator, so rounding stays at float32 precision
    within one block of a few thousand sites and float64 across blocks. Falconer does the same
    products into a float32 packed triangle; the two agree to about 1e-6 (the matrices have unit
    expected diagonal).
    """
    view = as_view(view)
    if _resolve_backend(backend) == "falconer":
        if np.unique(view.individuals).shape[0] != view.n:
            raise ValueError("a GRM needs distinct individuals")
        if loco and view.chrom_bounds.shape[0] < 3:
            raise ValueError("loco=True needs sites on at least two chromosomes")
        return _grm_matrix_falconer(view, alpha, loco, block_size, np.dtype(dtype), n_threads,
                                    records=(view.individuals, label))
    kw = dict(alpha=alpha, block_size=block_size, backend=backend, n_threads=n_threads,
              dtype=dtype)
    if not loco:
        K, m = grm_matrix(view, **kw)
        return GRM(K, m, view.individuals, label)
    chroms, Ks, ms = grm_matrix(view, loco=True, **kw)
    return {c: GRM(K, m, view.individuals, f"{label}_loco{c}")
            for c, K, m in zip(chroms, Ks, ms)}


def rdr_grms(view, mother, father, *, block_size: int | None = None, dtype=np.float64,
             labels: tuple[str, str, str] = ("o", "p", "op"), backend: str = "falconer",
             n_threads: int | None = None) -> list:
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
        Of the returned matrices (native accumulation is float64).
    labels : three str
    backend : {"falconer", "native", "auto"}
        :func:`falconer.grm.rdr` (default; needs Falconer, an optional dependency; one pass
        over the packed genotypes of the offspring and each distinct parent, which are shared
        among siblings), the numpy reference, or Falconer when installed and numpy otherwise.
        They agree to about 1e-6.
    n_threads : int or None
        Threads of Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    list of three GRM
        Rows in ``view``'s order (``individuals`` are the offspring), ``n_sites = M``. Packed
        records with the Falconer backend (see `grm`), dense ones natively.
    """
    backend = _resolve_backend(backend)
    view, mother, father = as_view(view), as_view(mother), as_view(father)
    for v, name in ((mother, "mother"), (father, "father")):
        if v.n != view.n or not np.array_equal(v.sites, view.sites):
            raise ValueError(f"the {name} view must have the offspring view's sites and rows")
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("the offspring view repeats individuals; a GRM needs distinct rows")
    if backend == "falconer":
        return _rdr_falconer(view, mother, father, block_size, dtype, labels, n_threads)
    return _rdr_native(view, mother, father, block_size, dtype, labels)


def _rdr_falconer(view, mother, father, block_size, dtype, labels, n_threads):
    from ..estimators._falconer import falconer

    fg = falconer("grm")
    if mother.store is not view.store or father.store is not view.store:
        raise ValueError("backend='falconer' needs the offspring and the parental views on one "
                         "genome store; use backend='native'")
    both, mo, fa = _parent_rows(view, mother, father)    # each distinct individual packed once
    pad = np.full(both.n - view.n, -1, dtype=np.int64)    # parents not among the offspring
    res = fg.rdr((both.packed_bed(), both.n), np.concatenate([mo, pad]), np.concatenate([fa, pad]),
                 rows=np.arange(view.n), names=list(labels),
                 block_snps=block_size, n_threads=resolve_threads(n_threads))
    M = int(res.n_snps[0])
    return [_packed_record(res, k, M, view.individuals, lab, np.dtype(dtype))
            for k, lab in enumerate(labels)]


def _rdr_native(view, mother, father, block_size, dtype, labels):
    from .genotypes import default_block_size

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
    return [GRM(K.astype(dtype, copy=False), M, ind, lab)
            for K, lab in zip((Koo, Kpp, Kop), labels)]


def rdr_grms_from_sums(view, g_par, *, block_size: int | None = None, dtype=np.float64,
                       labels: tuple[str, str, str] = ("o", "p", "op"), backend: str = "falconer",
                       n_threads: int | None = None) -> list:
    """The three RDR relationship matrices from imputed parental genotype sums.

    The same matrices as `rdr_grms` (see there), with the parental sums ``g = x_mother +
    x_father`` given directly instead of as two genotype views: ``Z_p = (g - 4 p_par) /
    sqrt(2 p_par (1 - p_par))`` with ``p_par = mean(g) / 4`` over the rows given. Every row must
    be imputed (no NaN); leaving out the probands with too little information about their parents
    is the caller's job (`Cohort.rdr_grms` with ``imputed=``).

    Parameters
    ----------
    view : GenotypeView (or cohort)
        The offspring, at the sites of ``g_par``.
    g_par : (n, m) array
        Imputed ``x_mother + x_father`` per offspring row and site, on the 0..4 dosage scale of
        allele ``"A"`` (`ParentalImputation.g_par`).
    block_size, dtype, labels, backend, n_threads : as in `rdr_grms`
        ``backend="falconer"`` reads the sums through :func:`falconer.grm.rdr`'s
        ``parental_sum``.
    """
    backend = _resolve_backend(backend)
    view = as_view(view)
    g = np.asarray(g_par)
    if g.shape != (view.n, view.m):
        raise ValueError(f"g_par must have shape {(view.n, view.m)}, got {g.shape}")
    if not np.isfinite(g).all():
        raise ValueError("g_par must be finite for every row used; leave out the members the "
                         "imputation did not cover")
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("the offspring view repeats individuals; a GRM needs distinct rows")
    if backend == "falconer":
        from ..estimators._falconer import falconer

        res = falconer("grm").rdr((view.packed_bed(), view.n), parental_sum=g.astype(np.float32),
                                  names=list(labels), block_snps=block_size,
                                  n_threads=resolve_threads(n_threads))
        M = int(res.n_snps[0])
        return [_packed_record(res, k, M, view.individuals, lab, np.dtype(dtype))
                for k, lab in enumerate(labels)]
    return _rdr_native_sums(view, g.astype(np.float64), block_size, dtype, labels)


def _rdr_native_sums(view, g, block_size, dtype, labels):
    from .genotypes import default_block_size

    n = view.n
    p_o = view.freq
    p_p = g.mean(axis=0) / 4.0
    use = (p_o > 0) & (p_o < 1) & (p_p > 0) & (p_p < 1)
    M = int(use.sum())
    if M == 0:
        raise ValueError("no site is polymorphic in both the offspring and their imputed parents")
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
        zp = g[:, a:b][:, cols] - 4.0 * p_p[a:b][cols]
        zp *= s_p[a:b][cols]
        Koo += zo @ zo.T
        Kpp += zp @ zp.T
        Kop += zo @ zp.T
    Koo /= M
    Kpp /= 2.0 * M
    Kop = (Kop + Kop.T) / (2.0 * M)
    ind = view.individuals
    return [GRM(K.astype(dtype, copy=False), M, ind, lab)
            for K, lab in zip((Koo, Kpp, Kop), labels)]


def dgrm(view, *, method: str = "genome_wide", grm=None, block_size: int | None = None,
         dtype=np.float64, label: str = "dgrm", backend: str = "falconer",
         n_threads: int | None = None):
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
    backend : {"falconer", "native", "auto"}
        :func:`falconer.grm.dgrm` on the packed genotypes (default; needs Falconer, an optional
        dependency), the numpy reference, or Falconer when installed and numpy otherwise. They
        agree to about 1e-6 (``method`` is always passed explicitly: Falconer's own default is
        ``"between_chroms"``, this function's ``"genome_wide"``). ``"between_chroms"`` is where
        Falconer pays: native forms one ``n x n x n`` product per chromosome, Falconer's
        construction does not grow with the number of chromosomes (thousands of one-site
        chromosomes are fine), and the two agree where both are feasible. A given ``grm=`` is
        used by the native construction (that is what it is for), whatever the backend.
    n_threads : int or None
        Threads of Falconer's kernel and BLAS.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Returns
    -------
    GRM
        ``K`` (n, n) the DGRM, ``n_sites`` the polymorphic sites used, labeled ``label``.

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
    backend = _resolve_backend(backend)
    n = view.n
    if backend == "falconer" and not (method == "genome_wide" and grm is not None):
        if method not in ("genome_wide", "between_chroms"):
            raise ValueError(f"method must be 'genome_wide' or 'between_chroms', got {method!r}")
        if grm is not None:
            raise ValueError("grm= is only used by method='genome_wide'")
        return _dgrm_falconer(view, method, block_size, dtype, label, n_threads)
    if method == "genome_wide":
        if grm is not None:
            if not np.array_equal(np.asarray(grm.individuals), view.individuals):
                raise ValueError("grm must have the view's individuals, in order")
            K, M = np.asarray(grm.K, dtype=np.float64), int(grm.n_sites)
        else:
            K, M = grm_matrix(view, block_size=block_size, backend="native")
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
            Kc, mk = grm_matrix(view.subset(sites=np.arange(a, b)), block_size=block_size,
                                backend="native")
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


def _dgrm_falconer(view, method, block_size, dtype, label, n_threads):
    from ..estimators._falconer import falconer

    fg = falconer("grm")
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("a DGRM needs distinct individuals")
    if method == "between_chroms" and view.chrom_bounds.shape[0] < 3:
        raise ValueError("method='between_chroms' needs sites on at least two chromosomes")
    res = fg.dgrm(_falconer_geno(view), method=method, chrom=_chrom_labels(view),
                  block_snps=block_size, n_threads=resolve_threads(n_threads))
    return _packed_record(res, 0, int(res.n_snps[0]), view.individuals, label, np.dtype(dtype))
