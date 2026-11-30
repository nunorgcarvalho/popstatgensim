"""GREML through Falconer's in-memory API (``falconer.greml``), fed GRMs held in memory.

The wrapper converts records to Falconer's arrays, calls :func:`falconer.greml.fit` (or, for one
GRM and many phenotypes, :func:`falconer.greml.eigen` once and :func:`falconer.greml.h2_eigen`
per phenotype), renames Falconer's positional parameters after the GRM labels and attaches the
truth. It does no numerics of its own.

Parameter names (Falconer's ``table()`` name -> the name used here, for a GRM labelled
``<name>``; ``<i>`` is the GRM's 1-based position):

=====================  ===========================  ===========================================
Falconer               here (one trait)             here (traits ``t``, ``u``)
=====================  ===========================  ===========================================
``var_<i>``            ``var_<name>``               ``var_<name>_<t>``
``var_e``              ``var_e``                    ``var_e_<t>``
``cov_<i>.t.u``        -                            ``cov_<name>_<t>_<u>``
``cov_e.t.u``          -                            ``cov_e_<t>_<u>``
``h2_<i>``             ``h2_<name>``                ``h2_<name>_<t>``
``h2``                 ``h2`` (sum over GRMs)       ``h2_<t>``
``enrich_<i>``         ``enrich_<name>``            ``enrich_<name>_<t>``
``rg_<i>.t.u``         -                            ``rg_<name>_<t>_<u>``
``rg_e.t.u``           -                            ``rg_e_<t>_<u>`` (errors)
``rg_g.t.u``           -                            ``rg_g_<t>_<u>`` (total genetic)
``h2_liab_<i>``        ``h2_liab_<name>``           ``h2_liab_<name>_<t>``
``h2_liab``            ``h2_liab``                  ``h2_liab_<t>``
``beta_<covariate>``   ``beta_<covariate>``         ``beta_<covariate>_<t>``
=====================  ===========================  ===========================================

``h2_<name>`` is the share of the total variance (the sum of every component and the error).
GRM labels and trait names must not contain ``.``; the labels ``e``, ``g`` and ``liab`` are
reserved.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

from ..cohort.records import GRM
from ._falconer import falconer
from ._inputs import check_name, grm_inputs
from .result import EstimateResult

__all__ = ["greml", "GremlSession", "GREML_DEFAULTS"]

#: Options this wrapper sets differently from :func:`falconer.greml.fit` (see :func:`greml`).
GREML_DEFAULTS: dict[str, Any] = {"solver": "direct", "double": True}


# --------------------------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------------------------
def _rename(labels: Sequence[str]):
    """Falconer GREML parameter name -> the design's name (see the module docstring)."""

    def fn(name: str) -> str:
        base, *traits = name.split(".")
        sfx = "".join("_" + t for t in traits)
        if base.startswith("beta_"):
            return base + sfx
        for prefix in ("h2_liab_", "enrich_", "var_", "cov_", "h2_", "rg_"):
            if base.startswith(prefix):
                rest = base[len(prefix):]
                if rest.isdigit():
                    return prefix + labels[int(rest) - 1] + sfx
                return base + sfx
        return base + sfx

    return fn


def _diagnostics(res: Any, labels: Sequence[str], individuals: np.ndarray | None) -> dict[str, Any]:
    d = dict(n_used=int(res.n), converged=bool(res.converged), n_iter=int(res.n_iter),
             logL=float(res.logL), solver=str(res.solver), components=list(labels),
             traits=list(res.traits), covariates=list(res.covariates))
    if np.isfinite(res.lrt):
        d.update(lrt=float(res.lrt), pval=float(res.pval))
    if res.mc_rel is not None:
        d["mc_rel"] = np.asarray(res.mc_rel).tolist()
    if individuals is not None and res.individuals is not None and len(res.individuals) < len(individuals):
        d["n_dropped_missing"] = int(len(individuals) - len(res.individuals))
    return d


# --------------------------------------------------------------------------------------------
# greml
# --------------------------------------------------------------------------------------------
def greml(
    y: np.ndarray,
    grms: Any,
    *,
    covariates: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    n_threads: int = 1,
    traits: Sequence[str] | None = None,
    truth: Mapping[str, float] | None = None,
    components: Sequence[str] | str | None = None,
    **options: Any,
) -> EstimateResult:
    """REML variance components of one or several GRMs, by :func:`falconer.greml.fit`.

    Also ``greml(cohort, trait, components=("snp",), covariates=None, pcs=0, truth=None,
    ...)``: the relationship matrices are built from a `Cohort` (components ``"snp"``,
    ``"ibd"``, ``"pedigree"``, ``"rdr"``; see :mod:`popstatgensim.estimators._cohort`), the
    phenotype is the cohort's ``trait`` (or ``"trait.component"``), ``covariates`` may name
    attributes (``"deme"``, ``"sex"``, ...; see `Cohort.design`) and ``pcs`` adds principal
    components. ``truth=None`` fills the simulator's true values where they are unambiguous,
    ``truth=False`` leaves them out, a dict is used as given.

    Parameters
    ----------
    y : (n,) or (n, T) array_like of float
        Phenotypes, rows in the order of the GRMs; NaN marks a missing value (that individual is
        dropped, as Falconer does).
    grms : GRM, (n, n) ndarray, a list of them, or a Falconer ``GRMSet``
        The relationship matrices. Records name their component by ``label``; bare arrays are
        ``grm1``, ``grm2``, .... Indefinite matrices (the relatedness-disequilibrium cross term)
        are allowed: the solvers of ``fit`` only need the total covariance to be positive
        definite at the values they visit. A ``GRMSet`` can be passed to reuse its single-
        precision copy across calls.
    covariates : (n, c) array_like, optional
        Fixed effects, without an intercept column: an intercept is added (Falconer's
        ``add_intercept=True``; pass ``add_intercept=False`` to supply your own).
    names : sequence of str, optional
        Component names overriding the GRM labels.
    n_threads : int
        Threads for Falconer's GRM kernels and BLAS, scoped to the call.
    traits : sequence of str, optional
        Names of the columns of ``y`` (T > 1); default ``y1``, ``y2``, ....
    truth : dict of str to float, optional
        True values under this module's parameter names, for ``compare()``.
    **options
        Passed to :func:`falconer.greml.fit` (``solver``, ``double``, ``init``, ``max_iter``,
        ``tol``, ``n_probes``, ``seed``, ``prevalence``, ``rw``, ``covariate_names``,
        ``add_intercept``, ``share``, ``log``, ...). Every Falconer option is reachable.

    Returns
    -------
    EstimateResult
        ``method="greml"``, parameters named as in the module docstring, ``raw`` the
        ``falconer.greml.GremlResult``.

    Notes
    -----
    Defaults differ from Falconer's in two options (``GREML_DEFAULTS``):

    * ``solver="direct"`` (Falconer: ``"auto"``, which switches to ``"chol"`` with stochastic
      Hutchinson traces above n T = 12000). Simulation studies at a few thousand to a few tens
      of thousands of individuals care about small components and calibrated standard errors
      more than speed; exact traces remove the Monte-Carlo error that the stochastic solvers add
      to estimates and SEs, and keep the fit deterministic. Cost: memory 8 (n T)^2 bytes for the
      covariance matrix in double precision plus 2 n^2 bytes per GRM (Falconer stores GRMs in
      single precision), e.g. 3.2 GB + 0.8 GB per GRM at n = 20000, and O((n T)^3) per
      iteration. For larger problems pass ``solver="chol"`` (or ``"pcg"``) explicitly.
    * ``double=True`` (Falconer: single precision for the direct solver). The direct solver
      factorises and inverts H = sum_k var_k K_k + var_e I; in single precision the inverse
      loses digits when components nearly cancel, which is the normal case for the
      relatedness-disequilibrium design (an indefinite cross term with a negative variance),
      and the AI matrix behind the standard errors inherits it. Double precision doubles the
      memory of H and costs about twice the time; it does not change the single-precision
      storage of the GRMs themselves (entries rounded at ~6e-8 relative, far below sampling
      error).
    """
    from ._cohort import is_cohort

    if is_cohort(y):
        return _on_cohort(greml, y, grms, components, covariates=covariates, truth=truth,
                          n_threads=n_threads, **options)
    if components is not None:
        raise TypeError("components= is used with greml(cohort, trait, ...)")
    fg = falconer("greml")
    mats, labels, individuals = grm_inputs(grms, names)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim not in (1, 2):
        raise ValueError(f"y must be (n,) or (n, T), got shape {y.shape}")
    T = 1 if y.ndim == 1 else y.shape[1]
    if traits is None:
        traits = ["y"] if T == 1 else [f"y{t + 1}" for t in range(T)]
    traits = [check_name("trait name", t) for t in traits]
    if len(traits) != T:
        raise ValueError(f"traits names {len(traits)} columns, y has {T}")
    if len(set(traits)) != T:
        raise ValueError(f"trait names must be distinct, got {traits}")
    opts = {**GREML_DEFAULTS, **options}
    res = fg.fit(mats, y, covariates, n_threads=n_threads, traits=traits, grm_names=labels, **opts)
    diag = _diagnostics(res, labels, individuals)
    diag["double"] = bool(opts.get("double")) and res.solver in ("direct", "eigen")
    return EstimateResult.from_falconer(res, "greml", _rename(labels), truth=truth, diagnostics=diag)


def _on_cohort(fn, cohort, trait, components, *, covariates=None, truth=None, pcs: int = 0,
               **kwargs) -> EstimateResult:
    """``fn(y, grms, ...)`` on a cohort's phenotype and relationship matrices (``greml``,
    ``he``), with the truth attached; see :mod:`popstatgensim.estimators._cohort`."""
    from ._cohort import cohort_inputs, cohort_truth

    t0 = time.time()
    used, y, grms, X, comps, messages = cohort_inputs(
        cohort, trait, ("snp",) if components is None else components, covariates, pcs)
    t_build = time.time() - t0
    if truth is None:
        truth = cohort_truth(used, trait, comps, [g.label for g in grms])
    elif truth is False:
        truth = None
    res = fn(y, grms, covariates=X, truth=truth, **kwargs)
    res.messages[:0] = messages
    res.timing["relationship_matrices"] = t_build
    res.diagnostics.update(trait=trait, components=[g.label for g in grms], n_cohort=cohort.n,
                           n_used_cohort=used.n)
    return res


# --------------------------------------------------------------------------------------------
# one GRM, many phenotypes
# --------------------------------------------------------------------------------------------
class GremlSession:
    """One GRM, many phenotypes or replicates: decompose once, then O(n^2) per fit.

    Wraps :func:`falconer.greml.eigen` and :func:`falconer.greml.h2_eigen` (Falconer's shared
    one-GRM REML: profile search, Newton polish and likelihood-ratio test). The results use the
    names of :func:`greml` (``var_<name>``, ``var_e``, ``h2_<name>``, ``h2``) and agree with it
    for the same data; there are no fixed-effect estimates.

    Parameters
    ----------
    grm : GRM or (n, n) ndarray
        Must be positive semi-definite: the eigen path sets negative eigenvalues to zero, which
        for an indefinite matrix would silently fit a different matrix, so the constructor
        refuses one with ``ValueError`` (use :func:`greml`).
    name : str, optional
        Component name; default the GRM's label (``grm1`` for an array).
    n_threads : int
        BLAS threads for the decomposition and the fits.

    Attributes
    ----------
    label : str
    n : int
    individuals : ndarray or None
    timing : dict
        ``{"eigen": seconds}``.
    """

    def __init__(self, grm: GRM | np.ndarray, *, name: str | None = None, n_threads: int = 1) -> None:
        fg = falconer("greml")
        if not isinstance(grm, (GRM, np.ndarray)):
            raise TypeError("GremlSession takes one GRM record or one (n, n) array")
        mats, labels, individuals = grm_inputs(grm, None if name is None else [name])
        self.label = labels[0]
        self.individuals = individuals
        self.n_threads = int(n_threads)
        t0 = time.time()
        try:
            self._eig = fg.eigen(mats[0], n_threads=self.n_threads)
        except ValueError as e:
            raise ValueError(f"GremlSession cannot use GRM {self.label!r}: {e} The eigen path "
                             f"represents positive semi-definite GRMs only; fit indefinite "
                             f"components with greml().") from e
        self.n = len(self._eig[0])
        self.timing = {"eigen": time.time() - t0}

    def fit(self, y: np.ndarray, *, covariates: np.ndarray | None = None,
            truth: Mapping[str, float] | None = None):
        """REML fit of one phenotype, or of every column of a matrix of replicates.

        Parameters
        ----------
        y : (n,) or (n, R) array_like of float
            Complete data (no NaN), rows in the order of the GRM.
        covariates : (n, c) array_like, optional
            Without an intercept column (one is always added).
        truth : dict, optional
            True values, attached to every result.

        Returns
        -------
        EstimateResult, or a list of R of them for a matrix ``y``.
        """
        fg = falconer("greml")
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2:
            return [self.fit(y[:, r], covariates=covariates, truth=truth) for r in range(y.shape[1])]
        res = fg.h2_eigen(y, covariates, eig=self._eig, n_threads=self.n_threads)
        diag = _diagnostics(res, [self.label], self.individuals)
        diag["eigen_seconds"] = self.timing["eigen"]
        return EstimateResult.from_falconer(res, "greml", _rename([self.label]), truth=truth, diagnostics=diag)
