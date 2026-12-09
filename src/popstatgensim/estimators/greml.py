"""GREML through Falconer's in-memory API (``falconer.greml``), fed GRMs held in memory.

The wrapper converts records to Falconer's arrays, calls :func:`falconer.greml.fit` (or, for one
GRM and many phenotypes, :func:`falconer.greml.eigen` once and :func:`falconer.greml.h2_eigen`
per phenotype), passes the GRM labels and trait names to Falconer, keeps Falconer's named
estimates as they are and attaches the truth. It does no numerics of its own.

Parameter names are Falconer's (``falconer.results``): ``param[label](traits)``, with the GRM's
label in brackets and the traits in parentheses only when there are several. For a GRM
labeled ``<c>`` and traits ``t``, ``u``:

=================================  ==============  ====================================
quantity                           one trait       traits ``t``, ``u``
=================================  ==============  ====================================
variance of a component            ``var[<c>]``    ``var[<c>](t)``
error variance                     ``var_e``       ``var_e(t)``
covariance of a component          -               ``cov[<c>](t,u)``, ``cov_e(t,u)``
share of the total variance        ``h2[<c>]``     ``h2[<c>](t)``
sum of the shares over the GRMs    ``h2``          ``h2(t)``
genetic correlation                -               ``rg[<c>](t,u)``, ``rg_e(t,u)``,
                                                   ``rg_g(t,u)`` (total genetic)
liability scale (prevalence)       ``h2_liab[<c>]``, ``h2_liab``
enrichment (see below)             ``enrichment[<c>]``
fixed effect                       ``beta[<covariate>]`` (``beta[intercept]``, ``beta[x1]``, ...)
=================================  ==============  ====================================

Look estimates up by their parts with ``EstimateResult.get("h2", "snp")`` rather than by
building the name. Any string is a legal GRM label or trait name.

Enrichment (a component's share of the genetic variance over its share of the SNPs) is
reported only for several GRMs built from a partition of the SNPs and given to Falconer with
their SNP counts, as a ``GRMSet`` (``falconer.greml.GRMSet.from_arrays(grms, wt=counts)``, with
each GRM ``Z_k Z_k'`` unnormalized); otherwise ``diagnostics["enrichment"]`` says why it is
absent.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..cohort.impute import RDR_MIN_THETA_PERP
from ..cohort.records import GRM
from ..core.threads import resolve_threads
from ._falconer import falconer
from ._inputs import check_name, falconer_grms, grm_inputs
from .result import EstimateResult

if TYPE_CHECKING:
    from ..cohort import Cohort

__all__ = ["greml", "GremlSession", "GREML_DEFAULTS"]

#: Options this wrapper sets differently from :func:`falconer.greml.fit` (see :func:`greml`).
GREML_DEFAULTS: dict[str, Any] = {"solver": "direct"}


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


def _partition_set(fg, grms, mats, labels, snp_counts, n_threads):
    """A Falconer ``GRMSet`` of GRMs that partition the SNPs: each matrix ``K_k`` goes in
    unnormalized (``m_k K_k = Z_k Z_k'``) with ``wt = m_k``, so the model is ``var_k K_k`` and
    Falconer reports enrichment."""
    if not isinstance(mats, list):
        raise ValueError("snp_counts= needs GRM records or matrices, not a GRMSet")
    if len(mats) < 2:
        raise ValueError("snp_counts= needs at least two GRMs (one per class of the partition)")
    items = [grms] if isinstance(grms, (GRM, np.ndarray)) else list(grms)
    if isinstance(snp_counts, str):
        if snp_counts != "n_sites":
            raise ValueError("snp_counts is a sequence of counts or 'n_sites'")
        if not all(isinstance(g, GRM) for g in items):
            raise ValueError("snp_counts='n_sites' needs GRM records")
        counts = [float(g.n_sites) for g in items]
    else:
        counts = [float(c) for c in snp_counts]
    if len(counts) != len(mats) or not all(c > 0 for c in counts):
        raise ValueError("snp_counts needs one positive count per GRM")
    return fg.GRMSet.from_arrays([_scaled(K, c, g) for K, c, g in zip(mats, counts, items)],
                                 wt=counts, names=labels,
                                 n_threads=resolve_threads(n_threads))


def _scaled(K, c: float, item):
    """``c K`` as `_partition_set` hands it to Falconer: a dense matrix times ``c`` (in its own
    dtype, Falconer then reads it in single precision); a packed triangle the same, by chunks,
    straight into float32 (so a packed record costs no dense copy). The entries are equal."""
    if np.ndim(K) == 2:
        return np.asarray(K) * c
    dtype = item.dtype if isinstance(item, GRM) else np.float64
    out = np.empty(K.shape, dtype=np.float32)
    step = 1 << 24
    for a in range(0, K.size, step):
        out[a:a + step] = K[a:a + step].astype(dtype) * c
    return out


# --------------------------------------------------------------------------------------------
# greml
# --------------------------------------------------------------------------------------------
def greml(
    y: np.ndarray | Cohort,
    grms: Any,
    *,
    covariates: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    n_threads: int | None = None,
    traits: Sequence[str] | None = None,
    truth: Mapping[str, float] | None = None,
    components: Sequence[str] | str | None = None,
    snp_counts: Sequence[float] | str | None = None,
    imputed: Any = None,
    min_theta_perp: float | None = RDR_MIN_THETA_PERP,
    pc_set: str | None = None,
    pc_fit: Any = None,
    **options: Any,
) -> EstimateResult:
    """REML variance components of one or several GRMs, by :func:`falconer.greml.fit`.

    Also ``greml(cohort, trait, components=("snp",), covariates=None, pcs=0, truth=None,
    ...)``: the relationship matrices are built from a `Cohort` (components ``"snp"``,
    ``"ibd"``, ``"pedigree"``, ``"rdr"``, and ``"snp_partition"`` with ``partition=``, which reports
    enrichment; see :mod:`popstatgensim.estimators._cohort`;
    ``depth=`` sets the generations of ancestry the ``"pedigree"`` matrix traces), the
    phenotype is the cohort's ``trait`` (or ``"trait.component"``), ``covariates`` may name
    attributes (``"deme"``, ``"sex"``, ...; see `Cohort.design`) and ``pcs`` adds principal
    components. ``truth=None`` fills the simulator's true values where they are unambiguous,
    ``truth=False`` leaves them out, a dict is used as given. ``components="rdr"`` takes
    ``imputed=`` (a `ParentalImputation` of the cohort) to fit RDR on imputed parental sums,
    leaving out the members with ``theta_perp < min_theta_perp`` (default 0.02; None keeps
    everyone), the way a real-data analysis runs it; the count left out is in ``messages`` and
    ``diagnostics["rdr"]``. ``components="rdr"`` alone fits through ``falconer.rdr.fit``
    (`estimators.rdr`): the estimates of the plain fit plus ``v_direct``, ``v_nondirect`` and, with
    ``pcs``, the variance along the PCs returned to the totals; ``pc_set`` chooses the PCs (default
    ``"both"``: the parents' PCs as fixed effects and the probands' own next to them, their
    variance ``pc_direct`` going to the direct total; see :mod:`popstatgensim.estimators._cohort`).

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
        Component names overriding the GRM labels (any distinct non-empty strings).
    n_threads : int or None
        Threads for Falconer's GRM kernels and BLAS, scoped to the call.
        ``None`` (the default) uses the environment's thread count (`core.threads`).
    traits : sequence of str, optional
        Names of the columns of ``y``; default ``y`` (T = 1) or ``y1``, ``y2``, .... They
        appear in the parameter names only when T > 1.
    truth : dict of str to float, optional
        True values under this module's parameter names, for ``compare()``.
    imputed : ParentalImputation, optional
        With ``greml(cohort, trait, components="rdr", ...)``: fit RDR on these imputed parental
        genotype sums instead of the true parents (`Cohort.rdr_grms`).
    min_theta_perp : float or None
        With ``imputed``: the information threshold of the RDR rule (see above).
    pc_set : {"both", "parental", "proband"}, optional
        With ``greml(cohort, trait, components="rdr", pcs=k)``: the PCs of the RDR fit, default
        ``"both"`` (parental PCs as ``pcs``, the probands' as ``direct_pcs``); ``"parental"`` or
        ``"proband"`` fit one set as ``pcs``. Parental PCs come from the true parents, or from
        ``imputed``'s sums.
    pc_fit : {"held_out", "used"} or Cohort, optional
        With ``pc_set``: the PCA's fit set, default ``"held_out"`` (decision D-0105): members of
        the cohort that are neither used by the fit nor their descendants, the probands
        projected; ``"used"`` fits on the probands (in-sample scores, the behavior before
        D-0105); a `Cohort` is a reference fit set. See :mod:`popstatgensim.estimators._cohort`.
    snp_counts : sequence of float or ``"n_sites"``, optional
        Declare the GRMs a partition of the SNPs with these SNP counts (``"n_sites"``: the
        records' own counts); they go to Falconer unnormalized with the counts as weights, so
        ``enrichment[<label>]`` is reported. Each variance is still that of its unit-diagonal
        GRM.
    **options
        Passed to :func:`falconer.greml.fit` (``solver``, ``double``, ``init``, ``max_iter``,
        ``tol``, ``n_probes``, ``seed``, ``prevalence``, ``rw``, ``covariate_names``,
        ``add_intercept``, ``share``, ``log``, ...). Every Falconer option is reachable.

    Returns
    -------
    EstimateResult
        ``method="greml"``, parameters named as in the module docstring (Falconer's names),
        ``raw`` the ``falconer.greml.GremlResult``. ``diagnostics["double"]`` says whether the
        working matrix was in double precision.

    Notes
    -----
    One default differs from Falconer's (``GREML_DEFAULTS``): ``solver="direct"`` (Falconer:
    ``"auto"``, which switches to ``"chol"`` with stochastic Hutchinson traces above
    n T = 12000). Simulation studies at a few thousand to a few tens of thousands of
    individuals care about small components and calibrated standard errors more than speed;
    exact traces remove the Monte-Carlo error that the stochastic solvers add to estimates and
    SEs, and keep the fit deterministic. Cost: O((n T)^3) per iteration and memory 4 (n T)^2
    bytes for the covariance matrix plus 2 n^2 bytes per GRM, e.g. 1.6 GB + 0.8 GB per GRM at
    n = 20000. For larger problems pass ``solver="chol"`` (or ``"pcg"``) explicitly.

    **Precision.** The fit runs in Falconer's single precision: the GRMs are always stored as
    float32, and so is the working matrix (H = sum_k var_k K_k + var_e I and its inverse)
    unless ``double=True``, which the ``"direct"`` and ``"eigen"`` solvers offer. Single and
    double precision give estimates and standard errors that agree to about 1e-6 relative,
    far inside the sampling error, and that includes the relatedness-disequilibrium design
    with its indefinite cross term (measured in this package's tests). ``double=True`` doubles
    the memory of H (8 (n T)^2 bytes) and about doubles the time; it is worth that cost when H
    is ill-conditioned (h2 near 1, near-duplicate individuals such as identical twins, nearly
    collinear GRMs), when likelihood-ratio tests compare nested fits that differ little in
    log-likelihood (its rounding error grows with n), and when matching other software beyond
    six digits.
    """
    from ._cohort import is_cohort, on_cohort

    if is_cohort(y):
        return on_cohort(greml, y, grms, components, covariates=covariates, truth=truth,
                         n_threads=n_threads, pass_counts=True, imputed=imputed,
                         min_theta_perp=min_theta_perp, pc_set=pc_set, pc_fit=pc_fit,
                         **options)
    if (components is not None or imputed is not None or pc_set is not None
            or pc_fit is not None):
        raise TypeError("components=, imputed=, pc_set= and pc_fit= are used with "
                        "greml(cohort, trait, ...)")
    if min_theta_perp != RDR_MIN_THETA_PERP:
        raise TypeError("min_theta_perp= is used with greml(cohort, trait, components='rdr', "
                        "imputed=...)")
    fg = falconer("greml")
    mats, labels, individuals = grm_inputs(grms, names)
    if snp_counts is not None:
        mats = _partition_set(fg, grms, mats, labels, snp_counts, n_threads)
    else:
        mats = falconer_grms(mats, labels, n_threads)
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
    res = fg.fit(mats, y, covariates, n_threads=resolve_threads(n_threads), traits=traits,
                 grm_names=labels, **opts)
    diag = _diagnostics(res, labels, individuals)
    diag["double"] = bool(opts.get("double")) and res.solver in ("direct", "eigen")
    return EstimateResult.from_falconer(res, "greml", truth=truth, diagnostics=diag)


# --------------------------------------------------------------------------------------------
# one GRM, many phenotypes
# --------------------------------------------------------------------------------------------
class GremlSession:
    """One GRM, many phenotypes or replicates: decompose once, then O(n^2) per fit.

    Wraps :func:`falconer.greml.eigen` and :func:`falconer.greml.h2_eigen` (Falconer's shared
    one-GRM REML: profile search, Newton polish and likelihood-ratio test). The results use the
    names of :func:`greml` (``var[<name>]``, ``var_e``, ``h2[<name>]``, ``h2``) and agree with
    it for the same data, standard errors included: both come from the average-information
    matrix (Falconer's ``h2_eigen(..., se="ai")``; :meth:`fit` takes ``se="observed"`` for the
    observed information instead). ``fit()`` reports its standard errors at its last evaluated
    iterate, before the final sub-tolerance step, so the two differ by about 1e-4 relative.
    There are no fixed-effect estimates.

    Parameters
    ----------
    grm : GRM or (n, n) ndarray
        Must be positive semi-definite: the eigen path sets negative eigenvalues to zero, which
        for an indefinite matrix would silently fit a different matrix, so the constructor
        refuses one with ``ValueError`` (use :func:`greml`).
    name : str, optional
        Component name; default the GRM's label (``grm1`` for an array).
    n_threads : int or None
        BLAS threads for the decomposition and the fits.
        ``None`` (the default) uses the environment's thread count (`core.threads`).

    Attributes
    ----------
    label : str
    n : int
    individuals : ndarray or None
    timing : dict
        ``{"eigen": seconds}``.
    """

    def __init__(self, grm: GRM | np.ndarray, *, name: str | None = None,
                 n_threads: int | None = None) -> None:
        fg = falconer("greml")
        if not isinstance(grm, (GRM, np.ndarray)):
            raise TypeError("GremlSession takes one GRM record or one (n, n) array")
        mats, labels, individuals = grm_inputs(grm, None if name is None else [name])
        if np.ndim(mats[0]) == 1:                 # a packed record: the eigen path needs it dense
            mats = [grm.K]
        self.label = labels[0]
        self.individuals = individuals
        self.n_threads = resolve_threads(n_threads)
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
            truth: Mapping[str, float] | None = None, se: str = "ai"):
        """REML fit of one phenotype, or of every column of a matrix of replicates.

        Parameters
        ----------
        y : (n,) or (n, R) array_like of float
            Complete data (no NaN), rows in the order of the GRM.
        covariates : (n, c) array_like, optional
            Without an intercept column (one is always added).
        truth : dict, optional
            True values, attached to every result.
        se : {"ai", "observed"}
            Information matrix behind the standard errors: the average information, as
            :func:`greml` reports (default), or minus the Hessian.

        Returns
        -------
        EstimateResult, or a list of R of them for a matrix ``y``.
        """
        fg = falconer("greml")
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2:
            return [self.fit(y[:, r], covariates=covariates, truth=truth, se=se)
                    for r in range(y.shape[1])]
        res = fg.h2_eigen(y, covariates, eig=self._eig, se=se, grm_name=self.label,
                          n_threads=self.n_threads)
        diag = _diagnostics(res, [self.label], self.individuals)
        diag.update(eigen_seconds=self.timing["eigen"], se=se)
        return EstimateResult.from_falconer(res, "greml", truth=truth, diagnostics=diag)
