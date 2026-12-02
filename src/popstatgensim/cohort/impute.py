"""Imputation of parental genotypes from offspring (and their siblings), with error metrics.

`impute_parental` returns, for every member of a cohort, an estimate of the **sum** of its two
parents' genotypes ``g_par = x_mother + x_father`` (dosages of allele ``"A"``, so values in
``[0, 4]``), the quantity within-family designs (RDR, trio GWAS, the ``glaive`` project's
conditional-Gaussian imputer) work with. Where the true parents still have genotypes it also
scores the imputation against them.

Built-in methods (the alpha's ``Population.impute_Gpar``):

- ``"sibs"``: ``2 x`` the mean genotype of the member's full sibship within the cohort
  (``sibs_linear``). A member without a sibling in the cohort gets ``2 x_o``, which is
  perfectly collinear with its own genotype; their number is reported and warned about.
- ``"freq"``: ``x_o + 2 p`` with ``p`` the cohort's allele frequency (``AF_pop``): the
  expectation of ``g_par`` given ``x_o`` under random mating and Hardy-Weinberg equilibrium
  (each parent passed one allele seen in the child and holds one more drawn at frequency p).
- ``"pcs"``: ``x_o + 2 p_i`` with an individual-specific frequency
  ``p_i = clip(p + sqrt(2p(1-p)) Z_hat / 2, 0, 1)``, ``Z_hat`` the rank-``k`` principal-component
  reconstruction of the standardized genotypes (``AF_PCs``).
- ``"falconer:<key>"``: Falconer's family imputer (``falconer.fam_impute``, an optional
  dependency), through the adapter in `cohort.famimpute`. ``<key>`` is a registry key as
  ``fam_impute.impute`` takes it (``"uaf_pop"``, ``"lin_eq2:weights=equal"``, ...; the case of
  the key is kept). The cohort's ancestors (``window`` generations above it) make the family
  graph; options for ``fam_impute.impute`` go in ``falconer_options``. Members the method
  does not impute (no known parent, or not covered) are NaN rows, so ``error["coverage"]`` is
  below 1 and cannot flatter the method. ``"falconer:uaf_pop"`` equals ``"freq"`` on the members
  that have a known parent. The Falconer result is ``ParentalImputation.detail``.
- a callable ``fn(cohort, sites) -> (n, m) array`` (or a dict with ``"g_par"`` and optional
  ``"diagnostics"``), so an external imputer (``glaive``) plugs in and gets the same scoring.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["ParentalImputation", "impute_parental", "matrix_error"]

_FALCONER = "falconer:"


@dataclass(eq=False)
class ParentalImputation:
    """Imputed parental genotype sums of a cohort's members.

    Attributes
    ----------
    g_par : (n, m) float64
        Imputed ``x_mother + x_father`` per member (rows in cohort order) and site, on the
        dosage scale of allele ``"A"`` (0..4).
    individuals : (n,) int64
        Global indices of the members (cohort order).
    sites : (m,) int64
        Global site indices.
    method : str
    diagnostics : dict
        Method details (plain JSON values).
    error : dict or None
        `matrix_error` of the imputation against the true sums, over the members whose two
        parents still have genotypes (``n_evaluated`` of them); None if none or not requested.
        NaN rows of the imputation are not scored; ``error["coverage"]`` is the scored fraction.
    n_evaluated : int
    detail : object or None
        The imputer's own result (a ``falconer.fam_impute.FamImputeResult`` for ``"falconer:..."``
        methods), not summarized by `to_dict`.
    """

    g_par: np.ndarray = field(repr=False)
    individuals: np.ndarray = field(repr=False)
    sites: np.ndarray = field(repr=False)
    method: str
    diagnostics: dict = field(default_factory=dict)
    error: dict | None = None
    n_evaluated: int = 0
    detail: object | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        """Summary as plain JSON (the matrix itself is left out)."""
        def clean(v):
            if isinstance(v, dict):
                return {str(k): clean(x) for k, x in v.items()}
            if isinstance(v, (float, np.floating)):
                return None if math.isnan(v) else float(v)
            if isinstance(v, np.integer):
                return int(v)
            return v

        return clean({"method": self.method, "n": int(self.g_par.shape[0]),
                      "m": int(self.g_par.shape[1]), "diagnostics": self.diagnostics,
                      "error": self.error, "n_evaluated": self.n_evaluated})

    def __str__(self) -> str:
        n, m = self.g_par.shape
        lines = [f"Parental imputation ({self.method}): {n} members x {m} sites"]
        if self.error is not None:
            e = self.error
            lines.append(f"  against true parents (n={self.n_evaluated}): rmse={e['rmse']:.4f} "
                         f"bias={e['bias']:+.4f} corr={e['corr']:.4f} "
                         f"mean_row_corr={e['mean_row_corr']:.4f} "
                         f"mean_col_corr={e['mean_col_corr']:.4f} "
                         f"coverage={e['coverage']:.3f}")
        for k, v in self.diagnostics.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    xc, yc = x - x.mean(), y - y.mean()
    xs, ys = float(xc @ xc), float(yc @ yc)
    if xs <= 1e-12 * max(1.0, x.size) or ys <= 1e-12 * max(1.0, y.size):
        return math.nan
    return float(xc @ yc / math.sqrt(xs * ys))


def _axis_corr(a: np.ndarray, b: np.ndarray, ok: np.ndarray | None = None) -> np.ndarray:
    """Pearson correlation of matching rows of two (r, c) arrays (NaN for a constant row).

    ``ok`` (boolean, same shape) restricts each row to its True entries; a row with fewer than
    two of them is NaN. With ``ok=None`` every entry is used.
    """
    if ok is None:
        ac = a - a.mean(axis=1, keepdims=True)
        bc = b - b.mean(axis=1, keepdims=True)
    else:
        cnt = ok.sum(axis=1, keepdims=True)
        safe = np.maximum(cnt, 1)
        a0, b0 = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
        ac = np.where(ok, a - a0.sum(axis=1, keepdims=True) / safe, 0.0)
        bc = np.where(ok, b - b0.sum(axis=1, keepdims=True) / safe, 0.0)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    out = np.full(a.shape[0], np.nan)
    good = den > 1e-12
    if ok is not None:
        good &= ok.sum(axis=1) >= 2
    out[good] = num[good] / den[good]
    return out


def matrix_error(true: np.ndarray, imputed: np.ndarray) -> dict:
    """Error summary of an imputed matrix against the truth (the alpha's ``summarize_matrix_error``).

    NaN-safe: an entry is scored only if both ``true`` and ``imputed`` are finite there (rows a
    method could not impute are NaN). The statistics are over the scored entries, and the
    coverage keys report how much was left out, so that imputing fewer rows cannot look better.
    With no NaN the statistics are identical to the plain all-entries ones.

    Parameters
    ----------
    true, imputed : (r, c) arrays of the same shape

    Returns
    -------
    dict
        ``mse``, ``rmse``, ``mae``, ``bias`` (mean of imputed - true), ``corr`` (over all
        scored entries), ``mean_row_corr`` / ``median_row_corr`` (per individual, across its
        scored sites), ``mean_col_corr`` / ``median_col_corr`` (per site, across its scored
        individuals), and the numbers of defined row and column correlations. Coverage:
        ``n_entries`` (r * c), ``n_scored``, ``coverage`` (``n_scored / n_entries``, NaN if
        empty), ``n_rows`` / ``n_rows_scored`` (rows with at least one scored entry) and
        ``row_coverage``. With nothing scored the statistics are NaN.
    """
    t = np.asarray(true, dtype=np.float64)
    m = np.asarray(imputed, dtype=np.float64)
    if t.ndim != 2 or t.shape != m.shape:
        raise ValueError(f"true {t.shape} and imputed {m.shape} must be 2-d of the same shape")
    ok = np.isfinite(t) & np.isfinite(m)
    n_scored = int(ok.sum())
    full = n_scored == ok.size
    mask = None if full else ok
    n_rows_scored = int(ok.any(axis=1).sum())
    cov = {"n_entries": int(ok.size), "n_scored": n_scored,
           "coverage": n_scored / ok.size if ok.size else math.nan,
           "n_rows": int(t.shape[0]), "n_rows_scored": n_rows_scored,
           "row_coverage": n_rows_scored / t.shape[0] if t.shape[0] else math.nan}

    def stat(fn, x):
        x = x[np.isfinite(x)]
        return float(fn(x)) if x.size else math.nan

    if n_scored == 0:
        nan = math.nan
        return {"mse": nan, "rmse": nan, "mae": nan, "bias": nan, "corr": nan,
                "mean_row_corr": nan, "median_row_corr": nan, "mean_col_corr": nan,
                "median_col_corr": nan, "n_defined_row_corr": 0, "n_defined_col_corr": 0, **cov}
    rc = _axis_corr(t, m, mask)
    cc = _axis_corr(t.T, m.T, None if mask is None else mask.T)
    d = (m - t) if full else (m - t)[ok]
    corr = _safe_corr(t.ravel(), m.ravel()) if full else _safe_corr(t[ok], m[ok])
    mse = float(np.mean(d * d))
    return {"mse": mse, "rmse": math.sqrt(mse), "mae": float(np.mean(np.abs(d))),
            "bias": float(np.mean(d)), "corr": corr,
            "mean_row_corr": stat(np.mean, rc), "median_row_corr": stat(np.median, rc),
            "mean_col_corr": stat(np.mean, cc), "median_col_corr": stat(np.median, cc),
            "n_defined_row_corr": int(np.isfinite(rc).sum()),
            "n_defined_col_corr": int(np.isfinite(cc).sum()), **cov}


def _sibs(cohort, view, x: np.ndarray) -> tuple[np.ndarray, dict]:
    fam = cohort.family("sibship")
    out = 2.0 * x.astype(np.float64)
    single = fam < 0
    has = np.flatnonzero(~single)
    if has.size:
        labels, inv, counts = np.unique(fam[has], return_inverse=True, return_counts=True)
        sums = np.zeros((labels.size, x.shape[1]))
        np.add.at(sums, inv.reshape(-1), x[has].astype(np.float64))
        size = counts[inv.reshape(-1)]
        out[has] = 2.0 * sums[inv.reshape(-1)] / size[:, None]
        single[has] = size == 1
        n_fam = int(labels.size)
        mean_size = float(counts.mean())
    else:
        n_fam, mean_size = 0, math.nan
    n_single = int(single.sum())
    if n_single:
        warnings.warn(f"impute_parental(method='sibs'): {n_single} of {cohort.n} members have no "
                      "full sibling in the cohort; their imputed g_par is 2 x their own genotype, "
                      "perfectly collinear with it", UserWarning, stacklevel=3)
    return out, {"n_singletons": n_single, "n_sibships": n_fam, "mean_sibship_size": mean_size}


def _pcs(cohort, view, x: np.ndarray, k: int, clip: bool) -> tuple[np.ndarray, dict]:
    from .pca import pca

    k = int(k)
    if not 1 <= k <= min(view.n, view.m):
        raise ValueError(f"n_pcs must be between 1 and {min(view.n, view.m)}")
    res = pca(view, k)
    U = res.vectors[:, res.values > 0]
    if U.shape[1] == 0:
        raise ValueError("the principal components have zero eigenvalue")
    proj = view.rmatvec(U)                     # (m, k') = Z^T U
    z_hat = U @ proj.T                         # rank-k reconstruction of Z, (n, m)
    p = np.asarray(view.freq)
    p_raw = p + 0.5 * np.sqrt(2.0 * p * (1.0 - p)) * z_hat
    clipped = float(np.mean((p_raw < 0.0) | (p_raw > 1.0)))
    p_i = np.clip(p_raw, 0.0, 1.0) if clip else p_raw
    # share of ||Z||^2 the reconstruction keeps: the explained share of the kept components
    r2 = float(res.values[res.values > 0].sum() / res.trace) if res.trace > 0 else math.nan
    return x + 2.0 * p_i, {"n_pcs": int(U.shape[1]), "pc_reconstruction_r2": r2,
                           "fraction_af_clipped": clipped}


def impute_parental(cohort, method: str | Callable = "sibs", *, sites=None, n_pcs: int = 4,
                    clip: bool = True, evaluate: bool = True, window: int | None = 3,
                    falconer_options: dict | None = None) -> ParentalImputation:
    """Impute the sum of each member's parental genotypes, and score it against the truth.

    Parameters
    ----------
    cohort : Cohort
    method : {"sibs", "freq", "pcs"}, ``"falconer:<key>"`` or callable
        See the module docstring. A callable is called as ``method(cohort, sites)`` with
        ``sites`` the global site indices and must return an ``(n, m)`` array (rows in cohort
        order) or a dict with ``"g_par"`` and optionally ``"diagnostics"``.
    sites : global site indices, optional
        Default all sites. The result is materialized as ``(n, m)`` float64.
    n_pcs : int
        Components for ``"pcs"``.
    clip : bool
        Clip the PC-adjusted frequencies to ``[0, 1]`` (``"pcs"``).
    evaluate : bool
        Score against the true parental sums of the members whose parents still have genotypes.
    window : int or None
        ``"falconer:..."`` only: generations of ancestors above the cohort kept in the family
        graph (default 3; None keeps all).
    falconer_options : dict, optional
        ``"falconer:..."`` only: extra keyword arguments of ``falconer.fam_impute.impute``
        (``targets``, ``mean``, ``ibd="true"`` for true IBD segments, ...).

    Returns
    -------
    ParentalImputation
        ``g_par`` on the dosage scale of allele ``"A"``, ``[0, 4]`` for the built-in methods
        (``"pcs"`` without clipping may leave it).
    """
    view = cohort.view(sites)
    sites_arr = np.asarray(view.sites)
    detail = None
    if isinstance(method, str) and method.strip().lower().startswith(_FALCONER):
        from .famimpute import fam_impute_input

        key = method.strip()[len(_FALCONER):].strip()
        if not key:
            raise ValueError("method 'falconer:' needs a key, e.g. 'falconer:uaf_pop'")
        name = _FALCONER + key
        g_par, diag, detail = fam_impute_input(cohort, sites, window=window).impute_parental(
            key, options=falconer_options)
    elif callable(method):
        name = getattr(method, "__name__", "callable")
        res = method(cohort, sites_arr)
        diag = {}
        if isinstance(res, dict):
            diag = dict(res.get("diagnostics", {}))
            res = res["g_par"]
        g_par = np.asarray(res, dtype=np.float64)
    else:
        name = str(method).strip().lower()
        x = view.dosages()
        if name == "sibs":
            g_par, diag = _sibs(cohort, view, x)
        elif name == "freq":
            g_par, diag = x + 2.0 * np.asarray(view.freq)[None, :], {}
        elif name == "pcs":
            g_par, diag = _pcs(cohort, view, x.astype(np.float64), n_pcs, clip)
        else:
            raise ValueError(f"method must be 'sibs', 'freq', 'pcs', 'falconer:<key>' or a "
                             f"callable, got {method!r}")
    if g_par.shape != (cohort.n, sites_arr.size):
        raise ValueError(f"the imputed matrix must have shape {(cohort.n, sites_arr.size)}, "
                         f"got {g_par.shape}")
    out = ParentalImputation(g_par=np.ascontiguousarray(g_par), individuals=cohort.idx,
                             sites=sites_arr, method=name, diagnostics=diag, detail=detail)
    if evaluate:
        kept, mo, fa = cohort.with_parents()
        if kept.n:
            from .genotypes import GenotypeView

            pos = cohort._lookup()[kept.idx]
            store = cohort.pop.genome
            true = (GenotypeView(store, mo, sites_arr).dosages().astype(np.float64)
                    + GenotypeView(store, fa, sites_arr).dosages())
            out.error = matrix_error(true, out.g_par[pos])
            out.n_evaluated = int(kept.n)
    return out
