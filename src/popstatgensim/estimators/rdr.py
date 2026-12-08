"""The RDR fit through Falconer's in-memory API (``falconer.rdr.fit``), fed GRMs held in memory.

Relatedness disequilibrium regression (RDR; Young et al. 2018) fits
``Cov(y) = v_o R_oo + v_p R_pp + v_op R_op + v_e I`` on the three RDR matrices (`cohort.rdr_grms`,
labels ``o``, ``p``, ``op``). This wrapper is the one code path of that fit in popstatgensim:
`greml` and `he` with ``components="rdr"`` (on a cohort), and the ``estimator.greml`` /
``estimator.he`` quantities on an ``rdr`` record, all call it, and it calls
:func:`falconer.rdr.fit`, the fit a real-data analysis runs. It does no numerics of its own: it
converts records to Falconer's arrays, passes the PCs apart from the other covariates (so the
variance along them is returned to the non-direct total), keeps Falconer's named estimates and
attaches the truth.

Estimates (Falconer's names):

* every estimate of the underlying fit (``falconer.greml.fit`` for ``method="reml"``,
  ``falconer.he.fit`` for ``method="he"``), as `greml` and `he` report them: ``var[o]``,
  ``var[p]``, ``var[op]``, ``var_e``, ``h2[<label>]``, ``h2``, and for REML ``beta[<covariate>]``
  (the PC columns are ``pc1``, ``pc2``, ..., the direct PCs ``dpc1``, ...; other covariates
  ``x1``, ... unless ``covariate_names=`` is given);
* ``v_direct`` (the direct total: ``var[o]``, plus ``pc_direct`` with ``direct_pcs``),
  ``v_nondirect`` (``var[p] + var[op] + pc_var``) and their shares of the total, ``h2_direct``
  and ``h2_nondirect`` (no standard error);
* with PCs: ``pc_var`` (the variance along the PCs beyond what the fitted relationship
  matrices predict there, added to the non-direct total) and ``pc_var_raw`` (the sample variance
  of the fitted PC values);
* with ``direct_pcs`` (the probands' own PCs next to parental ``pcs``): ``pc_direct``,
  ``pc_parental``, ``pc_cross``, ``pc_total`` and, when the two sets are paired axis by axis,
  ``pc_seg_direct``, ``pc_seg_parental``, ``pc_seg_cross``.

See ``falconer/rdr.py`` for what each part is and for its standard error. Without PCs,
``v_direct = var[o]`` and ``v_nondirect = var[p] + var[op]``, with the standard error of the sum
from the fit's sampling covariance.

Effective sample sizes: given ``theta_perp`` (per individual; 1 with true parents), the result
reports the N_eff of each variance component under the null in trio-equivalent units
(``diagnostics["neff"]``, ``v_p`` leading, decision D-0084) and one log line in ``messages``,
computed by ``falconer.fam_impute.neff`` (`estimators._neff.rdr_neff`); once ``falconer.rdr.fit``
reports its own N_eff (task NEFF-4), that is passed through instead.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from ..core.threads import resolve_threads
from ._falconer import falconer
from ._inputs import falconer_grms, grm_inputs, is_grmset
from .result import EstimateResult

__all__ = ["rdr", "RDR_METHODS"]

#: ``rdr(method=...)`` and the estimator each one is (``greml``: REML, ``he``: Haseman-Elston).
RDR_METHODS = {"reml": "greml", "he": "he"}

#: The rows of ``falconer.rdr.RDRResult`` reported by group: always, with PCs, with direct PCs.
_ALWAYS = ("v_direct", "v_nondirect", "h2_direct", "h2_nondirect")
_WITH_PCS = ("pc_var", "pc_var_raw")
_WITH_DIRECT_PCS = ("pc_direct", "pc_parental", "pc_cross", "pc_total", "pc_seg_direct",
                    "pc_seg_parental", "pc_seg_cross")


def _columns(name: str, a: Any, n: int) -> np.ndarray | None:
    if a is None:
        return None
    a = np.asarray(a, dtype=np.float64)
    a = a[:, None] if a.ndim == 1 else a
    if a.ndim != 2 or a.shape[0] != n:
        raise ValueError(f"{name} must have one row per individual ({n}), got shape {a.shape}")
    return a if a.shape[1] else None


def _rows(res) -> list:
    """The rows of the result: the underlying fit's, then the RDR totals and parts (only the
    groups that apply, see the module docstring)."""
    fit_rows = list(res.fit.table())
    names = {r.name for r in fit_rows}
    keep = set(_ALWAYS)
    if res.n_pcs:
        keep |= set(_WITH_PCS)
    if res.n_direct_pcs:
        keep |= set(_WITH_DIRECT_PCS)
    extra = [r for r in res.table() if r.name in keep and r.name not in names
             and not (r.name.startswith("pc_seg_") and not np.isfinite(r.estimate))]
    return fit_rows + extra


def rdr(
    y: np.ndarray,
    grms: Any,
    *,
    method: str = "reml",
    pcs: np.ndarray | None = None,
    direct_pcs: np.ndarray | None = None,
    covariates: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    truth: Mapping[str, float] | None = None,
    theta_perp: np.ndarray | None = None,
    n_threads: int | None = None,
    **options: Any,
) -> EstimateResult:
    """RDR variance components, with the variance along the PCs returned to the non-direct
    total, by :func:`falconer.rdr.fit`.

    Parameters
    ----------
    y : (n,) array_like of float
        Phenotype, rows in the order of the GRMs; NaN marks a missing value (that individual is
        dropped, as Falconer does).
    grms : list of GRM or (n, n) ndarray, or a Falconer ``GRMSet``
        The RDR matrices ``R_oo``, ``R_pp``, ``R_op`` in that order (as `Cohort.rdr_grms`
        returns them); any multi-component set works with ``direct=`` and ``nondirect=``.
        Records name their component by ``label``.
    method : {"reml", "he"}
        The fit: REML (``falconer.greml.fit``, with `greml`'s default ``solver="direct"``) or
        Haseman-Elston (``falconer.he.fit``).
    pcs : (n, k) array_like, optional
        PC columns fitted as fixed effects whose variance is returned to the non-direct total
        (``pc_var``): the probands' PCs, or their parents' (``falconer.rdr.parental_pcs``).
    direct_pcs : (n, l) array_like, optional
        The probands' own PCs next to parental ``pcs`` (``pc_direct`` is added to the direct
        total); see ``falconer.rdr.fit``.
    covariates : (n, c) array_like, optional
        Other fixed effects, without an intercept (one is always added), counted in neither total.
    names : sequence of str, optional
        Component names overriding the GRM labels.
    truth : dict, optional
        True values under the result's names.
    theta_perp : (n,) array_like, optional
        Per individual (rows of the GRMs): the information its parental genotypes carry beyond
        its own genotype (``ParentalImputation.theta_perp``; 1 with true parents). Gives the
        N_eff of the components (module docstring); without it, and until ``falconer.rdr.fit``
        reports its own, there is none.
    n_threads : int or None
        Threads for Falconer's GRM kernels and BLAS, scoped to the call.
        ``None`` (the default) uses the environment's thread count (`core.threads`).
    **options
        Passed to :func:`falconer.rdr.fit` (``pc_effect``, ``min_segregation``, ``direct``,
        ``nondirect``, ``covariate_names``, ``log``) and through it to the underlying fit (REML:
        ``solver``, ``double``, ``init``, ``max_iter``, ``tol``, ...; HE: ``diagonal``, ``se``,
        ``groups``, ``n_blocks``, ``chunk_rows``).

    Returns
    -------
    EstimateResult
        ``method`` ``"greml"`` (REML) or ``"he"``; the estimates of the module docstring; ``raw``
        the ``falconer.rdr.RDRResult`` (its ``fit`` the underlying Falconer record).
        ``diagnostics`` are those `greml` or `he` report for the underlying fit, plus ``rdr_fit``:
        ``pc_effect``, ``n_pcs``, ``n_direct_pcs``, ``direct`` and ``nondirect`` (the components
        of each total) and, with ``direct_pcs``, ``pc_split_corr`` and ``within_family_share``;
        ``neff`` (`estimators._neff.rdr_neff`) with ``theta_perp``.
    """
    if method not in RDR_METHODS:
        raise ValueError(f"method must be 'reml' or 'he', got {method!r}")
    fr = falconer("rdr")
    mats, labels, individuals = grm_inputs(grms, names)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"rdr() fits one phenotype; y must be (n,), got shape {y.shape}")
    if not is_grmset(mats):
        for k, Km in enumerate(mats):
            if np.ndim(Km) == 2 and np.shape(Km) != (len(y), len(y)):
                raise ValueError(f"GRM {labels[k]!r} is {np.shape(Km)}, y has {len(y)} individuals")
    mats = falconer_grms(mats, labels, n_threads)
    if is_grmset(mats) and mats.n != len(y):
        raise ValueError(f"the GRMs are over {mats.n} individuals, y has {len(y)}")
    P = _columns("pcs", pcs, len(y))
    D = _columns("direct_pcs", direct_pcs, len(y))
    X = _columns("covariates", covariates, len(y))
    if method == "reml":
        from .greml import GREML_DEFAULTS

        options = {**GREML_DEFAULTS, **options}
    else:
        from .he import check_he_options

        check_he_options(options.get("se", "sandwich"), options.get("groups"))
    res = fr.fit(mats, y, P, X, direct_pcs=D, method=method, grm_names=labels,
                 n_threads=resolve_threads(n_threads), **options)
    if method == "reml":
        from .greml import _diagnostics

        diag = _diagnostics(res.fit, labels, individuals)
        diag["double"] = bool(options.get("double")) and res.fit.solver in ("direct", "eigen")
    else:
        from .he import he_diagnostics

        diag = he_diagnostics(res.fit, labels)
    diag["rdr_fit"] = dict(pc_effect=res.pc_effect, n_pcs=int(res.n_pcs),
                       n_direct_pcs=int(res.n_direct_pcs), direct=list(res.direct),
                       nondirect=list(res.nondirect))
    if res.n_direct_pcs:
        diag["rdr_fit"]["pc_split_corr"] = float(res.pc_split_corr)
    if "within_family_share" in res.diagnostics:
        diag["rdr_fit"]["within_family_share"] = list(res.diagnostics["within_family_share"])
    out = EstimateResult.from_falconer(res, RDR_METHODS[method], rows=_rows(res), truth=truth,
                                       diagnostics=diag)
    if res.n < len(y):
        out.diagnostics["n_dropped_missing"] = int(len(y) - res.n)
    from ._neff import rdr_neff

    tp = None
    if theta_perp is not None:
        tp = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
        if tp.shape != y.shape:
            raise ValueError(f"theta_perp must have one entry per individual ({len(y)})")
        tp = tp[~np.isnan(y)]                       # the individuals the fit used
    neff = rdr_neff(tp, len(labels), res)
    if neff is not None:
        out.diagnostics["neff"] = neff
        out.messages.append(neff["log"])
    return out
