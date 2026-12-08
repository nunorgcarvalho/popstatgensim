"""Numpy reference implementations of the Falconer-backed estimators, for tests.

The library computes GRMs, RDR matrices, the DGRM, GWAS statistics and LD Scores only through
Falconer's kernels. The functions here are the original numpy implementations (double precision,
decoding site blocks), kept as oracles: the tests compare Falconer's output against them at
single-precision (GRMs) or 1e-13 (GWAS) tolerances. They are written for clarity, not speed.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np

from popstatgensim.cohort.genotypes import GenotypeView, as_view, default_block_size
from popstatgensim.cohort.grm import _site_weights, _symmetrize_upper, _syrk_into
from popstatgensim.cohort.gwas import (_add_sigma2, _neff_wanted, _Reducer,
                                       _validate_gwas_inputs)
from popstatgensim.cohort.ld import _corr
from popstatgensim.cohort.records import GRM, LDScores
from popstatgensim.estimators.ldsc import _chromosomes, _map_arrays

# ------------------------------------------------------------------------------------------
# GRM
# ------------------------------------------------------------------------------------------


def grm_matrix_native(view, *, alpha: float = -1.0, loco: bool = False,
                      block_size: int | None = None, block_dtype=np.float32, dtype=np.float64):
    """Dense ``(K, n_sites)``, or with ``loco=True`` ``(chroms, [K_c], [n_sites_c])``."""
    view = as_view(view)
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("a GRM needs distinct individuals")
    out = _grm_matrix_native(view, alpha, loco, block_size, block_dtype)
    if not loco:
        return out[0].astype(dtype, copy=False), out[1]
    return out[0], [K.astype(dtype, copy=False) for K in out[1]], out[2]


def _grm_matrix_native(view, alpha, loco, block_size, block_dtype):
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


def grm_native(view, *, alpha: float = -1.0, loco: bool = False, dtype=np.float64,
               block_size: int | None = None, label: str = "snp"):
    """`grm_matrix_native` as dense `GRM` records (a dict keyed by chromosome for ``loco``)."""
    view = as_view(view)
    kw = dict(alpha=alpha, block_size=block_size, dtype=dtype)
    if not loco:
        K, m = grm_matrix_native(view, **kw)
        return GRM(K, m, view.individuals, label)
    chroms, Ks, ms = grm_matrix_native(view, loco=True, **kw)
    return {c: GRM(K, m, view.individuals, f"{label}_loco{c}")
            for c, K, m in zip(chroms, Ks, ms)}


# ------------------------------------------------------------------------------------------
# RDR matrices (one implementation for parental genotype views and for imputed sums)
# ------------------------------------------------------------------------------------------
def _rdr_dense(view, parent_block, p_p, block_size, dtype, labels, what):
    """``parent_block(a, b, cols)`` is the (n, len(cols)) parental sum ``g`` of sites a..b."""
    n = view.n
    p_o = view.freq
    use = (p_o > 0) & (p_o < 1) & (p_p > 0) & (p_p < 1)
    M = int(use.sum())
    if M == 0:
        raise ValueError(f"no site is polymorphic in both the offspring and {what}")
    s_o = np.zeros_like(p_o)
    s_p = np.zeros_like(p_p)
    s_o[use] = 1.0 / np.sqrt(2.0 * p_o[use] * (1.0 - p_o[use]))
    s_p[use] = 1.0 / np.sqrt(2.0 * p_p[use] * (1.0 - p_p[use]))
    Koo, Kpp, Kop = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    w = default_block_size(n, 8 * 3) if block_size is None else int(block_size)
    for a in range(0, view.m, w):
        b = min(view.m, a + w)
        cols = np.flatnonzero(use[a:b])
        if cols.size == 0:
            continue
        zo = view._decode(a, b)[:, cols].astype(np.float64)
        zo -= 2.0 * p_o[a:b][cols]
        zo *= s_o[a:b][cols]
        zp = parent_block(a, b, cols) - 4.0 * p_p[a:b][cols]
        zp *= s_p[a:b][cols]
        Koo += zo @ zo.T
        Kpp += zp @ zp.T
        Kop += zo @ zp.T
    Koo /= M
    Kpp /= 2.0 * M
    Kop = (Kop + Kop.T) / (2.0 * M)
    return [GRM(K.astype(dtype, copy=False), M, view.individuals, lab)
            for K, lab in zip((Koo, Kpp, Kop), labels)]


def rdr_grms_native(view, mother, father, *, block_size: int | None = None, dtype=np.float64,
                    labels=("o", "p", "op")) -> list:
    view, mother, father = as_view(view), as_view(mother), as_view(father)
    for v, name in ((mother, "mother"), (father, "father")):
        if v.n != view.n or not np.array_equal(v.sites, view.sites):
            raise ValueError(f"the {name} view must have the offspring view's sites and rows")
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("the offspring view repeats individuals; a GRM needs distinct rows")
    p_p = 0.5 * (np.asarray(mother.freq) + np.asarray(father.freq))

    def parent_block(a, b, cols):
        return (mother._decode(a, b)[:, cols].astype(np.float64) + father._decode(a, b)[:, cols])

    return _rdr_dense(view, parent_block, p_p, block_size, dtype, labels, "their parents")


def rdr_grms_from_sums_native(view, g_par, *, block_size: int | None = None, dtype=np.float64,
                              labels=("o", "p", "op")) -> list:
    view = as_view(view)
    g = np.asarray(g_par)
    if g.shape != (view.n, view.m):
        raise ValueError(f"g_par must have shape {(view.n, view.m)}, got {g.shape}")
    if not np.isfinite(g).all():
        raise ValueError("g_par must be finite for every row used; leave out the members the "
                         "imputation did not cover")
    if np.unique(view.individuals).shape[0] != view.n:
        raise ValueError("the offspring view repeats individuals; a GRM needs distinct rows")
    g = g.astype(np.float64)

    def parent_block(a, b, cols):
        return g[:, a:b][:, cols]

    return _rdr_dense(view, parent_block, g.mean(axis=0) / 4.0, block_size, dtype, labels,
                      "their imputed parents")


# ------------------------------------------------------------------------------------------
# DGRM
# ------------------------------------------------------------------------------------------
def dgrm_native(view, *, method: str = "genome_wide", grm=None, block_size: int | None = None,
                dtype=np.float64, label: str = "dgrm"):
    view = as_view(view)
    method = str(method).strip().lower()
    n = view.n
    if method == "genome_wide":
        if grm is not None:
            K, M = np.asarray(grm.K, dtype=np.float64), int(grm.n_sites)
        else:
            K, M = grm_matrix_native(view, block_size=block_size)
        H = K @ K
        H -= (n / M) * K
        C = float(np.trace(H)) / n
        if math.isclose(C, 0.0, abs_tol=1e-12):
            raise ValueError("DGRM normalization constant tr(H)/n is (numerically) zero")
        D = H / C
    elif method == "between_chroms":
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
            Kc, mk = grm_matrix_native(view.subset(sites=np.arange(a, b)), block_size=block_size)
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


# ------------------------------------------------------------------------------------------
# GWAS
# ------------------------------------------------------------------------------------------
def gwas_arrays_native(view, y, *, covariates=None, design: str = "population", family=None,
                       mother=None, father=None, block_size: int | None = None,
                       neff: bool | None = None) -> dict:
    """`gwas_arrays` by numpy on decoded blocks (the same dict, sigma2 and N_eff included)."""
    view, Y, C, groups, mother, father = _validate_gwas_inputs(
        view, y, covariates, design, family, mother, father)
    n = view.n
    trio = design == "trio"
    red = _Reducer(n, groups, C)
    out = _gwas_native(view, Y, red, trio, mother, father, block_size)
    _add_sigma2(out, Y, red, trio)
    if _neff_wanted(neff):
        from popstatgensim.estimators._neff import gwas_columns

        cols, summaries = gwas_columns(
            design, se=out["se"], freq=out["freq"], sigma2=out["sigma2"],
            var_y=Y[red.keep].var(axis=0, ddof=1), n_used=out["n_used"],
            family_sizes=red.size if design == "sib_difference" else None,
            se_parental=out.get("se_parental"), cov=out.get("cov"))
        out.update(cols, neff_summary=summaries)
    return out


def _gwas_native(view, Y, red: _Reducer, trio: bool, mother, father,
                 block_size: int | None) -> dict:
    """`gwas_arrays` by the numpy reference on decoded blocks."""
    n, m = view.n, view.m
    keep = red.keep
    n_terms = 2 if trio else 1
    df = red.n_used - red.rank - n_terms
    if df < 1:
        raise ValueError(f"no residual degrees of freedom ({red.n_used} individuals used)")
    Yr = red.reduce(Y[keep])
    yy = np.einsum("ij,ij->j", Yr, Yr)
    k = Y.shape[1]
    out = {name: np.full((m, k), np.nan) for name in ("beta", "se")}
    if trio:
        for name in ("beta_parental", "se_parental", "cov"):
            out[name] = np.full((m, k), np.nan)
    freq = np.empty(m)
    all_rows = red.n_used == n
    bs = default_block_size(n, 8 * (3 if trio else 1)) if block_size is None else block_size

    def reduced(v: GenotypeView, sl: slice):
        x = v._decode(sl.start, sl.stop)
        x = x if all_rows else x[keep]
        xf = x.astype(np.float64)
        return x, red.reduce(xf)

    tol = 1e-9
    for sl in view.block_slices(bs):
        x, xr = reduced(view, sl)
        freq[sl] = x.sum(axis=0, dtype=np.int64) / (2.0 * red.n_used)
        sxy = xr.T @ Yr                                 # (w, k)
        sxx = np.einsum("ij,ij->j", xr, xr)             # (w,)
        if not trio:
            ok = sxx > tol * red.n_used
            b = sxy[ok] / sxx[ok, None]
            s2 = (yy[None, :] - b * sxy[ok]) / df
            out["beta"][sl][ok] = b
            out["se"][sl][ok] = np.sqrt(s2 / sxx[ok, None])
            continue
        _, tm = reduced(mother, sl)
        _, tf = reduced(father, sl)
        tr = tm + tf
        sty = tr.T @ Yr
        stt = np.einsum("ij,ij->j", tr, tr)
        sxt = np.einsum("ij,ij->j", xr, tr)
        det = sxx * stt - sxt ** 2
        ok = (sxx > tol * red.n_used) & (stt > tol * red.n_used) & (det > tol * sxx * stt)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(ok, 1.0 / det, np.nan)[:, None]
            bd = (stt[:, None] * sxy - sxt[:, None] * sty) * inv
            bp = (sxx[:, None] * sty - sxt[:, None] * sxy) * inv
            s2 = (yy[None, :] - bd * sxy - bp * sty) / df
            out["beta"][sl] = bd
            out["beta_parental"][sl] = bp
            out["se"][sl] = np.sqrt(s2 * stt[:, None] * inv)
            out["se_parental"][sl] = np.sqrt(s2 * sxx[:, None] * inv)
            out["cov"][sl] = -s2 * sxt[:, None] * inv
    out["freq"] = freq
    out["n_used"] = red.n_used
    out["df"] = df
    return out


# ------------------------------------------------------------------------------------------
# LD Scores: a streaming view-based reference and a dosage-matrix reference
# ------------------------------------------------------------------------------------------
#: Minor allele frequency at or above which a site counts in ``m_common`` (LDSC's M_5_50).
COMMON_MAF = 0.05
_COMMON_MAF = COMMON_MAF


def ld_scores_arrays(view, *, window_cm: float = 1.0, annot=None,
                     block_size: int | None = None) -> dict:
    """The numerics of `ld_scores`, returning a dict of plain arrays (keys ``l2``, ``m_total``,
    ``m_common``, ``poly``)."""
    view = as_view(view)
    n, m = view.n, view.m
    if n < 3:
        raise ValueError("LD Scores need at least 3 reference individuals")
    window_cm = float(window_cm)
    if not window_cm >= 0:
        raise ValueError("window_cm must be non-negative")
    one = annot is None
    A = np.ones((m, 1)) if one else np.asarray(annot, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2 or A.shape[0] != m:
        raise ValueError(f"annot must have {m} rows")
    cm = view.map.pos_cm
    freq = view.freq
    poly = (freq > 0) & (freq < 1)
    l2 = np.zeros((m, A.shape[1]))
    bs = default_block_size(n, 8) if block_size is None else int(block_size)
    corr_bias = 1.0 / (n - 2)
    bounds = view.chrom_bounds

    def r2u(r):
        return r * r - (1.0 - r * r) * corr_bias

    for c0, c1 in zip(bounds[:-1], bounds[1:]):
        c0, c1 = int(c0), int(c1)
        buf_lo = c0                                   # first position held in the buffer
        buf = np.zeros((n, 0))
        buf_norm = np.zeros(0)
        for a in range(c0, c1, bs):
            b = min(c1, a + bs)
            z = view._block(a, b, True, np.float64)
            zn = np.einsum("ij,ij->j", z, z)
            # pairs inside the block (self pairs included: r = 1, unbiased r^2 = 1)
            r = _corr(z, zn, z, zn)
            np.fill_diagonal(r, 1.0)
            w = (np.abs(cm[a:b, None] - cm[None, a:b]) <= window_cm)
            w &= poly[a:b, None] & poly[None, a:b]
            u = np.where(w, r2u(r), 0.0)
            l2[a:b] += u @ A[a:b]
            # pairs with earlier sites still within the window of this block's first site
            lo = int(np.searchsorted(cm[c0:a], cm[a] - window_cm, side="left")) + c0
            if lo < a:
                keep = lo - buf_lo
                P, Pn = buf[:, keep:], buf_norm[keep:]
                r = _corr(P, Pn, z, zn)
                w = (np.abs(cm[lo:a, None] - cm[None, a:b]) <= window_cm)
                w &= poly[lo:a, None] & poly[None, a:b]
                u = np.where(w, r2u(r), 0.0)
                l2[a:b] += u.T @ A[lo:a]
                l2[lo:a] += u @ A[a:b]
                buf = np.concatenate([P, z], axis=1)
                buf_norm = np.concatenate([Pn, zn])
                buf_lo = lo
            else:
                buf, buf_norm, buf_lo = z, zn, a
    maf = np.minimum(freq, 1.0 - freq)
    m_total = A[poly].sum(axis=0)
    m_common = A[poly & (maf >= COMMON_MAF)].sum(axis=0)
    if one:
        return dict(l2=l2[:, 0], m_total=float(m_total[0]), m_common=float(m_common[0]),
                    poly=poly)
    return dict(l2=l2, m_total=m_total, m_common=m_common, poly=poly)


def ld_scores(view, *, window_cm: float = 1.0, annot=None, block_size: int | None = None):
    """LD Scores of every site of a reference view, in an exact centimorgan window.

    ``l2[j] = Σ_k r̃²_jk`` over sites ``k`` on the same chromosome with
    ``|cM_j - cM_k| <= window_cm`` (``k = j`` included), where
    ``r̃² = r² - (1 - r²) / (n - 2)`` is the bias-corrected squared correlation in the
    ``n`` reference individuals. With ``annot`` (an ``(m,)`` or ``(m, n_annot)`` array), the
    partitioned scores ``l2[j, a] = Σ_k r̃²_jk annot[k, a]``.

    Parameters
    ----------
    view : GenotypeView or cohort
        The reference panel (sites define the score's sites).
    window_cm : float
        Half-width of the window in cM (inclusive).
    annot : (m,) or (m, n_annot) array, optional
    block_size : int, optional
        Sites per block of the sliding window.

    Returns
    -------
    LDScores
        ``m_total`` (``m_common``) is the number (annotation sum) of the *polymorphic* sites of
        the reference view (with minor allele frequency >= 5%): monomorphic sites carry no
        heritability and are not counted, so LDSC's ``M`` (``M_5_50``) is the number of
        polymorphic (common) reference sites. ``n_ref = n``.

    Notes
    -----
    Memory: the standardized block plus the columns of the earlier sites still in the window
    (``n x (block + window width)`` float64), and the ``(block, block + window)`` correlations.
    """
    view = as_view(view)
    res = ld_scores_arrays(view, window_cm=window_cm, annot=annot, block_size=block_size)
    l2 = res["l2"] if np.ndim(annot) != 1 else res["l2"][:, 0]
    mt, mc = res["m_total"], res["m_common"]
    if np.ndim(annot) == 1:
        mt, mc = float(mt[0]), float(mc[0])
    return LDScores(site=view.sites, l2=l2, m_total=mt, m_common=mc,
                    window_cm=float(window_cm), n_ref=view.n)


def _native_chromosome(D: np.ndarray, coords: np.ndarray, window: float, A: np.ndarray):
    """LDSC's LD Scores of one chromosome in plain numpy: (l2 (m, k) NaN where dropped, M (k,),
    M_5_50 (k,), kept (m,))."""
    D = np.asarray(D, dtype=np.float64)
    n, m = D.shape
    freq = D.mean(axis=0) / 2
    maf = np.minimum(freq, 1 - freq)
    kept = (maf > 0) & ~np.all(D == 1, axis=0)
    X = D[:, kept] - D[:, kept].mean(axis=0)
    X /= np.sqrt(np.mean(X * X, axis=0))
    r = X.T @ X / n
    r2 = r * r
    r2 -= (1 - r2) / (n - 2)
    c = coords[kept]
    r2[np.abs(c[:, None] - c[None, :]) > window] = 0.0
    Ak = A[kept]
    l2 = np.full((m, A.shape[1]), np.nan)
    l2[kept] = r2 @ Ak
    return l2, Ak.sum(axis=0), Ak[maf[kept] > _COMMON_MAF].sum(axis=0), kept


def ld_scores_native(genotypes, *, map=None, sites=None, window_cm: float = 1.0, annot=None,
                     annot_names=None) -> LDScores:
    """`estimators.ld_scores` by numpy on a dosage matrix (or a view's dosages), O(m_chr^2)."""
    view = hasattr(genotypes, "dosages")
    if view:
        gmap = genotypes.map if map is None else map
        sites = getattr(genotypes, "sites", None) if sites is None else sites
        n = int(genotypes.n)
        D = np.asarray(genotypes.dosages())
        m = D.shape[1]
    else:
        gmap = map
        D = np.asarray(genotypes)
        if D.ndim != 2:
            raise ValueError(f"genotypes must be an (n, m) dosage matrix, got shape {D.shape}")
        n, m = D.shape
    chrom, pos = _map_arrays(gmap, m)
    sites = np.arange(m, dtype=np.int64) if sites is None else np.asarray(sites, dtype=np.int64)
    if sites.shape != (m,):
        raise ValueError(f"sites must have one entry per column ({m})")
    one_dim = annot is None
    A = np.ones((m, 1)) if annot is None else np.asarray(annot, dtype=np.float64)
    A = A[:, None] if A.ndim == 1 else A
    if A.shape[0] != m:
        raise ValueError(f"annot must have one row per site ({m})")
    k = A.shape[1]
    if n < 3:
        raise ValueError("LD Scores need at least 3 reference individuals")
    l2 = np.full((m, k), np.nan)
    M = np.zeros(k)
    M_common = np.zeros(k)
    for _, sl in _chromosomes(chrom, pos):
        lc, mc, mcc, _ = _native_chromosome(D[:, sl], pos[sl], float(window_cm), A[sl])
        l2[sl] = lc
        M += mc
        M_common += mcc
    ok = np.all(np.isfinite(l2), axis=1)
    if not ok.any():
        raise ValueError("no site got an LD Score (all monomorphic?)")
    if one_dim:
        return LDScores(site=sites[ok], l2=l2[ok, 0], m_total=float(M[0]),
                        m_common=float(M_common[0]), window_cm=window_cm, n_ref=n)
    return LDScores(site=sites[ok], l2=l2[ok], m_total=M, m_common=M_common, window_cm=window_cm,
                    n_ref=n, annot_names=None if annot_names is None else list(annot_names))


def cohort_ld_scores_native(cohort, *, window_cm: float = 1.0, annot=None, annot_names=None,
                            sites=None, block_size=None):
    """`Cohort.ld_scores` by the streaming numpy reference (`ld_scores_arrays`)."""
    view = cohort.view(sites)
    res = ld_scores_arrays(view, window_cm=window_cm, annot=annot, block_size=block_size)
    poly = res["poly"]
    if not poly.any():
        raise ValueError("no site got an LD Score (all monomorphic?)")
    one = annot is None or np.ndim(annot) == 1
    A = np.ones((view.m, 1)) if annot is None else np.asarray(annot, dtype=np.float64)
    A = A[:, None] if A.ndim == 1 else A
    # Falconer's arithmetic: frequency of the other allele, then min(f, 1 - f); a site at
    # exactly 5% then falls on the same side of "> 0.05" in both implementations
    two_n = 2 * view.n
    f = (two_n - np.rint(np.asarray(view.freq) * two_n)) / two_n
    maf = np.minimum(f, 1.0 - f)
    m_total = A[poly].sum(axis=0)
    m_common = A[poly & (maf > 0.05)].sum(axis=0)
    l2 = res["l2"]
    l2 = (l2[:, 0] if l2.ndim == 2 else l2) if one else l2
    names = None if annot_names is None else list(annot_names)
    if one:
        return LDScores(site=view.sites[poly], l2=l2[poly], m_total=float(m_total[0]),
                        m_common=float(m_common[0]), window_cm=window_cm, n_ref=view.n,
                        annot_names=names)
    return LDScores(site=view.sites[poly], l2=l2[poly], m_total=m_total, m_common=m_common,
                    window_cm=window_cm, n_ref=view.n, annot_names=names)


def cohort_rdr_grms_native(cohort, **options):
    """`Cohort.rdr_grms()` (true parents) by the numpy reference: ``(cohort_used, [GRM o, p, op])``."""
    kept, mo, fa = cohort.with_parents()
    store = cohort.pop.genome
    return kept, rdr_grms_native(kept.genotypes, GenotypeView(store, mo),
                                 GenotypeView(store, fa), **options)


@contextlib.contextmanager
def native_gwas():
    """Inside the block, `gwas`/`gwas_arrays`/`Cohort.gwas` compute their statistics with the
    numpy reference instead of Falconer (the records, sigma2 and N_eff are assembled as usual)."""
    import importlib

    gwas_module = importlib.import_module("popstatgensim.cohort.gwas")

    def numpy_stats(view, Y, C, design, groups, mother, father, n_threads):
        red = _Reducer(view.n, groups, C)
        return _gwas_native(view, Y, red, design == "trio", mother, father, None)

    original = gwas_module._gwas_falconer
    gwas_module._gwas_falconer = numpy_stats
    try:
        yield
    finally:
        gwas_module._gwas_falconer = original


def ld_scores_view_native(view, *, window_cm: float = 1.0, annot=None, block_size: int | None = None):
    """LD Scores of every site of a reference view, in an exact centimorgan window.

    ``l2[j] = Σ_k r̃²_jk`` over sites ``k`` on the same chromosome with
    ``|cM_j - cM_k| <= window_cm`` (``k = j`` included), where
    ``r̃² = r² - (1 - r²) / (n - 2)`` is the bias-corrected squared correlation in the
    ``n`` reference individuals. With ``annot`` (an ``(m,)`` or ``(m, n_annot)`` array), the
    partitioned scores ``l2[j, a] = Σ_k r̃²_jk annot[k, a]``.

    Parameters
    ----------
    view : GenotypeView or cohort
        The reference panel (sites define the score's sites).
    window_cm : float
        Half-width of the window in cM (inclusive).
    annot : (m,) or (m, n_annot) array, optional
    block_size : int, optional
        Sites per block of the sliding window.

    Returns
    -------
    LDScores
        ``m_total`` (``m_common``) is the number (annotation sum) of the *polymorphic* sites of
        the reference view (with minor allele frequency >= 5%): monomorphic sites carry no
        heritability and are not counted, so LDSC's ``M`` (``M_5_50``) is the number of
        polymorphic (common) reference sites. ``n_ref = n``.

    Notes
    -----
    Memory: the standardized block plus the columns of the earlier sites still in the window
    (``n x (block + window width)`` float64), and the ``(block, block + window)`` correlations.
    """
    view = as_view(view)
    res = ld_scores_arrays(view, window_cm=window_cm, annot=annot, block_size=block_size)
    l2 = res["l2"] if np.ndim(annot) != 1 else res["l2"][:, 0]
    mt, mc = res["m_total"], res["m_common"]
    if np.ndim(annot) == 1:
        mt, mc = float(mt[0]), float(mc[0])
    return LDScores(site=view.sites, l2=l2, m_total=mt, m_common=mc,
                    window_cm=float(window_cm), n_ref=view.n)
