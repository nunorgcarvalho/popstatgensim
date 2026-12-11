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

  **PC-aware by default** (decisions D-0111, D-0115). A key that runs PC-aware given a PC mean
  (``"falconer:best"``, Falconer's default cascade, whose relatives-based members then use
  PC-specific frequencies; ``uaf_pc``; ``<method>:mean=pc``) runs on Falconer's PC mean
  (``mean="pc"``, ``MeanModel.pc``) unless ``falconer_options`` name a mean (``mean``, ``freq``
  or ``pcs``). Its fit set follows the RDR fit's PCA rule (D-0105): the unrelated members that
  are neither probands nor their descendants when at least 100 are (``"held_out"``), else
  Falconer's default unrelated set with the probands in it (``"unrelated"``, the D-0115
  benchmark's PC mean); with fewer than 10 unrelated members ``best`` falls back to the
  population mean, with a warning (``"none"``). The opt-out is Falconer's:
  ``falconer_options={"mean": "pop"}`` or the key ``"falconer:best:mean=pop"`` (pooled
  frequencies). ``diagnostics`` record the form: ``mean`` (``"pc"`` or ``"pop"``),
  ``cascade_mean`` (the form a cascade ran), ``pc_mean`` (the fit set above, ``"given"`` when
  the options chose the mean, None for a key without a PC form), ``n_pc_fit`` and ``n_pcs``.
  Other keys (``uaf_pop``, ``observed``, ``glaive``, ``lin_*``, ...) name their own mean and are
  run as before. The built-in methods, ``"sibs"`` (the default) included, are not affected:
  they do not call Falconer (``"pcs"`` is psgs's own PC frequency method).
- ``"truth"``: the true ``x_mother + x_father`` of the members whose two parents have genotypes
  (`Cohort.with_parents`), NaN rows for the others: the truth plug-in of stage 5 (imputed
  parents) of the shared stages, so any analysis that takes an imputation can run on the true
  parents through the same code. It reports ``theta_perp = 1`` (`TRUTH_THETA_PERP`; the
  per-parent ``Omega~ = I - J/4``, `TRUTH_OMEGA`, with no posterior variance) and scores zero
  error.
- a callable ``fn(cohort, sites) -> (n, m) array`` (or a dict with ``"g_par"`` and optional
  ``"diagnostics"`` and ``"theta_perp"``), so an external imputer (``glaive``) plugs in and gets
  the same scoring.

RDR from imputed parents
------------------------
`Cohort.rdr_grms(imputed=...)` builds the three RDR matrices from an imputation's ``g_par`` instead
of true parental genotypes, and, like Falconer's own RDR path, **leaves out the probands whose
imputation knows almost nothing about their parents beyond their own genotype** (decision D-0065;
``falconer/fam_impute/methods/rdr.md``). The measure is ``theta_perp`` (``1 - tau2 / tau2_self``,
the share of the parental variance left after the proband's own genotype that the imputation
recovers): 0 for a lone proband imputed from frequencies, 1 for a trio. Probands below
``min_theta_perp`` (default `RDR_MIN_THETA_PERP`, 0.01, which keeps first cousins (D-0137); ``None`` keeps everyone) are left out, and
the count by method goes to the log and to ``diagnostics["rdr_filter"]``. Each imputation records
``theta_perp`` and ``source`` per member (`ParentalImputation.rdr_filter`):

- ``"falconer:<key>"``: the result's own ``theta_perp`` and ``source`` (the method that imputed
  each proband);
- ``"freq"`` and ``"pcs"``: ``theta_perp = 0`` for every member (``x_o`` plus a mean says
  nothing the genotype does not), so the rule leaves all of them out;
- ``"sibs"``: 0 for a member without a sibling (``2 x_o``), unknown (NaN) for the rest;
- ``"truth"``: 1 for every member it covers;
- a callable: unknown unless it returns ``"theta_perp"``.

A member with no ``theta_perp`` is kept, as in Falconer (D-0068).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["ParentalImputation", "RDR_MIN_THETA_PERP", "TRUTH_OMEGA", "TRUTH_THETA_PERP",
           "impute_parental", "matrix_error"]

_FALCONER = "falconer:"

#: Default ``min_theta_perp`` of the RDR information rule (D-0065, D-0068); the same number as
#: ``falconer.fam_impute.RDR_MIN_THETA_PERP`` (a test keeps the two equal).
RDR_MIN_THETA_PERP = 0.01

#: ``theta_perp`` of a member imputed by its true parents (the stage-5 truth plug-in): a trio,
#: whose imputation is exact (``neff_design.md`` section 1; decision D-0084).
TRUTH_THETA_PERP = 1.0

#: Per-parent ``Omega~ = (I - J/4) - pcov`` of the truth plug-in (``pcov = 0``), father and
#: mother; Falconer's ``fam_impute.neff.OMEGA["trio"]`` (a test keeps the two equal).
TRUTH_OMEGA = ((0.75, -0.25), (-0.25, 0.75))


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
    theta_perp : (n,) float64 or None
        Per member, the information the imputation has about its parents beyond the member's own
        genotype (``1 - tau2 / tau2_self``; 0 for ``x_o`` plus a mean, 1 for a trio); NaN where
        the method does not report it. None only for an imputation built by hand.
    source : (n,) str or None
        Per member, the method that imputed it (``""`` for a member left without an imputation).
    """

    g_par: np.ndarray = field(repr=False)
    individuals: np.ndarray = field(repr=False)
    sites: np.ndarray = field(repr=False)
    method: str
    diagnostics: dict = field(default_factory=dict)
    error: dict | None = None
    n_evaluated: int = 0
    detail: object | None = field(default=None, repr=False)
    theta_perp: np.ndarray | None = field(default=None, repr=False)
    source: np.ndarray | None = field(default=None, repr=False)

    def rdr_filter(self, min_theta_perp: float | None = RDR_MIN_THETA_PERP) -> dict:
        """The members RDR uses and those it leaves out for want of information about their
        parents (Falconer's ``rdr_information`` on each member's ``theta_perp`` and ``source``;
        decisions D-0065 and D-0068).

        Parameters
        ----------
        min_theta_perp : float or None
            Members with ``theta_perp`` below this are left out (default 0.01); None keeps every
            imputed member. A member with no ``theta_perp`` (NaN) is kept.

        Returns
        -------
        dict
            ``keep`` ((n,) bool over the members: imputed and informative), ``min_theta_perp``,
            ``n_imputed``, ``n_kept``, ``n_excluded``, ``excluded_by_source`` ({method: count}),
            ``n_unknown`` (kept for lack of a ``theta_perp``) and ``message`` (one line).
        """
        from ..estimators._falconer import falconer

        n = self.g_par.shape[0]
        src = self.source if self.source is not None else np.full(n, self.method)
        tp = self.theta_perp if self.theta_perp is not None else np.full(n, np.nan)
        covered = np.isfinite(self.g_par).any(axis=1) if self.g_par.shape[1] else \
            np.zeros(n, dtype=bool)
        src = np.where(covered, np.asarray(src).astype(str), "")
        if min_theta_perp is None:
            # the opt-out needs nothing from Falconer
            n_imp = int(covered.sum())
            return {"keep": covered, "min_theta_perp": None, "n_imputed": n_imp,
                    "n_kept": n_imp, "n_excluded": 0, "excluded_by_source": {},
                    "n_unknown": int((covered & np.isnan(tp)).sum()),
                    "message": f"RDR: all {n_imp} imputed probands used (no information "
                               "threshold)"}
        return falconer("fam_impute").rdr_information(tp, src, min_theta_perp)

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


def _sibs(cohort, view, x: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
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
    return (out, {"n_singletons": n_single, "n_sibships": n_fam, "mean_sibship_size": mean_size},
            single)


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
    method : {"sibs", "freq", "pcs", "truth"}, ``"falconer:<key>"`` or callable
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
        (``targets``, ``mean``, ``ibd="true"`` for true IBD segments, ...). ``mean="pop"`` opts
        out of the default PC mean of ``"falconer:best"`` (module docstring); ``mean_options``
        go to the PC mean (``n_pcs``, ``max_pcs``, ``unrelated``, ``exclude``, ...).

    Returns
    -------
    ParentalImputation
        ``g_par`` on the dosage scale of allele ``"A"``, ``[0, 4]`` for the built-in methods
        (``"pcs"`` without clipping may leave it).
    """
    view = cohort.view(sites)
    sites_arr = np.asarray(view.sites)
    detail = None
    theta = src = None
    if isinstance(method, str) and method.strip().lower().startswith(_FALCONER):
        from .famimpute import fam_impute_input

        key = method.strip()[len(_FALCONER):].strip()
        if not key:
            raise ValueError("method 'falconer:' needs a key, e.g. 'falconer:uaf_pop'")
        name = _FALCONER + key
        g_par, diag, detail = fam_impute_input(cohort, sites, window=window).impute_parental(
            key, options=falconer_options)
        theta = np.full(cohort.n, np.nan)
        src = np.full(cohort.n, "", dtype=object)
        if len(detail.individuals):
            rows = np.asarray(detail.individuals, dtype=np.int64)
            theta[rows] = np.asarray(detail.theta_perp, dtype=np.float64)[detail.target]
            src[rows] = np.asarray(detail.source).astype(str)
    elif callable(method):
        name = getattr(method, "__name__", "callable")
        res = method(cohort, sites_arr)
        diag = {}
        if isinstance(res, dict):
            diag = dict(res.get("diagnostics", {}))
            if res.get("theta_perp") is not None:
                theta = np.asarray(res["theta_perp"], dtype=np.float64).reshape(-1)
                if theta.shape != (cohort.n,):
                    raise ValueError(f"theta_perp must have one entry per member "
                                     f"({cohort.n}), got shape {theta.shape}")
            res = res["g_par"]
        g_par = np.asarray(res, dtype=np.float64)
    elif str(method).strip().lower() == "truth":
        name = "truth"
        g_par = _true_sums(cohort, sites_arr)
        diag = {"theta_perp": TRUTH_THETA_PERP, "omega": [list(r) for r in TRUTH_OMEGA]}
        theta = np.where(np.isfinite(g_par).any(axis=1), TRUTH_THETA_PERP, np.nan) \
            if g_par.shape[1] else np.full(cohort.n, np.nan)
    else:
        name = str(method).strip().lower()
        x = view.dosages()
        if name == "sibs":
            g_par, diag, single = _sibs(cohort, view, x)
            theta = np.where(single, 0.0, np.nan)      # 2 x_o says nothing beyond x_o
        elif name == "freq":
            g_par, diag = x + 2.0 * np.asarray(view.freq)[None, :], {}
            theta = np.zeros(cohort.n)
        elif name == "pcs":
            g_par, diag = _pcs(cohort, view, x.astype(np.float64), n_pcs, clip)
            theta = np.zeros(cohort.n)
        else:
            raise ValueError(f"method must be 'sibs', 'freq', 'pcs', 'truth', 'falconer:<key>' "
                             f"or a callable, got {method!r}")
    if g_par.shape != (cohort.n, sites_arr.size):
        raise ValueError(f"the imputed matrix must have shape {(cohort.n, sites_arr.size)}, "
                         f"got {g_par.shape}")
    g_par = np.ascontiguousarray(g_par)
    if theta is None:
        theta = np.full(cohort.n, np.nan)
    if src is None:
        covered = np.isfinite(g_par).any(axis=1) if g_par.shape[1] else np.zeros(cohort.n, bool)
        src = np.where(covered, name, "")
    out = ParentalImputation(g_par=g_par, individuals=cohort.idx, sites=sites_arr, method=name,
                             diagnostics=diag, detail=detail, theta_perp=theta,
                             source=np.asarray(src).astype(str))
    if evaluate:
        kept, mo, fa = cohort.with_parents()
        if kept.n:
            pos = cohort._lookup()[kept.idx]
            out.error = matrix_error(_parent_sums(cohort, mo, fa, sites_arr), out.g_par[pos])
            out.n_evaluated = int(kept.n)
    return out


def _parent_sums(cohort, mo: np.ndarray, fa: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """``x_mother + x_father`` (float64) of the given parents at ``sites``."""
    from .genotypes import GenotypeView

    store = cohort.pop.genome
    return (GenotypeView(store, mo, sites).dosages().astype(np.float64)
            + GenotypeView(store, fa, sites).dosages())


def _true_sums(cohort, sites: np.ndarray) -> np.ndarray:
    """The truth plug-in: true parental sums of the members whose parents have genotypes, NaN
    rows for the others."""
    out = np.full((cohort.n, sites.size), np.nan)
    kept, mo, fa = cohort.with_parents()
    if kept.n:
        out[cohort._lookup()[kept.idx]] = _parent_sums(cohort, mo, fa, sites)
    return out
