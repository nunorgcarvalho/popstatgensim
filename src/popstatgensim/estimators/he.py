"""Haseman-Elston regression through Falconer's in-memory API (``falconer.he``).

The wrapper converts records to Falconer's arrays, calls :func:`falconer.he.fit`, keeps its
named estimates and attaches the truth; it does no numerics of its own. The estimator was
ported to Falconer from this package, with the same moment equations and standard errors:

* model ``y = C b + sum_k g_k + e`` with ``Cov(g_k) = var_k K_k`` and ``Cov(e) = var_e I``; with
  ``P`` the projection off the covariates (an intercept is always included) and ``r = P y``,
  each moment equation ``r' A_a r = sum_k var_k tr(P A_a P K_k) + var_e tr(P A_a P)`` holds
  exactly in expectation; one equation per GRM and one for the total variance (``A = I``);
* ``diagonal=False`` (default, classic cross-product regression): the GRM equations use only
  pairs of distinct individuals; ``diagonal=True`` also uses the squares ``r_i^2``;
* ``se="sandwich"`` (default): ``Cov(theta) = M^-1 Cov(q) M^-T`` with the covariance of
  the quadratic forms of a Gaussian phenotype at the fitted ``V``; its traces are estimated with
  ``n_probes=200`` random probes (seed ``seed=0``, Falconer's default), or exact with
  ``n_probes=0`` (about 0.2% off the exact standard errors at 200 probes). Calibrated for polygenic
  traits (mean SE 1.04 times the SD of the estimates over 300 replicates); ``se="jackknife"``:
  delete-one-block jackknife over individuals (``groups=`` keeps families whole), which needs
  no distributional assumption but overstates the SE by about 28% in weakly related samples.

Falconer stores the GRMs in single precision, so estimates agree with a double-precision
computation to about six significant digits. ``h2`` standard errors follow from ``Cov(theta)``
by the delta method (sandwich) or are jackknifed; an ``h2`` standard error whose variance comes
out negative is NaN.

Parameter names (Falconer's): ``var[<grm>]`` per GRM, ``var_e``, ``h2[<grm>]`` (share of the sum
of all variance components) and ``h2`` (sum over the GRMs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from ..cohort.impute import RDR_MIN_THETA_PERP
from ..core.threads import resolve_threads
from ._falconer import falconer
from ._inputs import falconer_grms, grm_inputs
from .result import EstimateResult

if TYPE_CHECKING:
    from ..cohort import Cohort

__all__ = ["he"]


def check_he_options(se: str, groups) -> None:
    """The checks of `he`'s ``se`` and ``groups`` (shared with the RDR fit)."""
    if se not in ("sandwich", "jackknife"):
        raise ValueError(f"se must be 'sandwich' or 'jackknife', got {se!r}")
    if groups is not None and se != "jackknife":
        raise ValueError("groups= sets the jackknife blocks; use it with se='jackknife'")


def he_diagnostics(res: Any, labels: Sequence[str]) -> dict[str, Any]:
    """The diagnostics `he` reports for a ``falconer.he.HEResult`` (shared with the RDR fit)."""
    diag = dict(n_used=int(res.n), se=str(res.se_method), diagonal=bool(res.diagonal),
                components=list(labels), covariates=list(res.covariates),
                cov_theta=np.asarray(res.cov).tolist())
    if res.se_method == "jackknife":
        diag["n_blocks"] = int(res.n_blocks)
        diag["se_detail"] = f"jackknife ({int(res.n_blocks)} blocks)"
    else:
        probes = int(res.se_probes or 0)
        diag["se_probes"] = probes
        diag["se_detail"] = f"sandwich ({probes} probes)" if probes else "sandwich (exact)"
    return diag


def _record_resolution(res: EstimateResult, resolution: dict | None) -> EstimateResult:
    """Put the resolved engine of ``engine="auto"`` in the diagnostics and the messages."""
    if resolution is not None:
        res.diagnostics["engine"] = resolution["resolved"]
        res.diagnostics["engine_resolution"] = resolution
        if resolution["resolved"] == "randomized":    # the exact default leaves the log as it was
            res.messages.insert(0, f"he: engine='auto' resolved to 'randomized': "
                                   f"{resolution['reason']}")
    return res


def he(
    y: np.ndarray | Cohort,
    grms: Any,
    *,
    covariates: np.ndarray | None = None,
    names: Sequence[str] | None = None,
    diagonal: bool = False,
    se: str | None = None,
    n_blocks: int = 100,
    groups: np.ndarray | None = None,
    n_probes: int = 200,
    seed: int = 0,
    truth: Mapping[str, float] | None = None,
    chunk_rows: int | None = None,
    n_threads: int | None = None,
    components: Sequence[str] | str | None = None,
    pcs: int = 0,
    depth: int = 3,
    imputed: Any = None,
    min_theta_perp: float | None = RDR_MIN_THETA_PERP,
    pc_set: str | None = None,
    pc_fit: Any = None,
    engine: str = "auto",
    trace_probes: int | None = None,
    trace_seed: int = 0,
) -> EstimateResult:
    """Haseman-Elston regression of one phenotype on one or several GRMs, by
    :func:`falconer.he.fit`.

    Also ``he(cohort, trait, components=("snp",), covariates=None, pcs=0, truth=None,
    depth=3, ...)``, building the relationship matrices from a `Cohort` exactly as `greml` does
    (``depth``: generations of ancestry the ``"pedigree"`` matrix traces). With
    ``components="rdr"``, ``imputed=`` (a `ParentalImputation` of the cohort) fits RDR on imputed
    parental sums, leaving out the members with ``theta_perp < min_theta_perp`` (default 0.02;
    None keeps everyone); ``components="rdr"`` alone fits through ``falconer.rdr.fit``
    (``method="he"``), with ``pc_set`` choosing its PCs (default ``"both"``) and ``pc_fit`` the
    PCA's fit set (default ``"held_out"``, without the probands); see `greml`.
    That RDR fit also runs on ``engine="randomized"`` (`estimators.rdr`): the three matrices as
    genotype operators (`Cohort.rdr_operators`), never formed, and randomized HE with
    ``trace_probes`` probes; standard errors are then ``se="auto"`` (the default: the randomized
    sandwich with imputed parents, a jackknife over blocks of sites with true parents),
    ``"sandwich"``, ``"jackknife"`` or ``"none"``.

    Parameters
    ----------
    y : (n,) array_like of float
        Phenotype, rows in the order of the GRMs; individuals with NaN are dropped.
    grms : GRM, (n, n) ndarray, a list of them, or a Falconer ``GRMSet``
        Labels as in :func:`greml` (``grm1``, ... for arrays). Indefinite matrices are allowed.
    covariates : (n, c) array_like, optional
        Fixed effects without an intercept (one is always added).
    names : sequence of str, optional
        Component names overriding the labels.
    diagonal : bool
        Use the squares ``r_i^2`` in the GRM equations too (see the module docstring); default
        False, the classic cross-product regression over distinct pairs.
    se : {"sandwich", "jackknife"} or None
        Standard errors (see the module docstring): the Gaussian sandwich (the default with the
        exact engine; random-probe traces, see ``n_probes``) or a block jackknife over
        individuals. None: the engine's default (``"auto"`` for the randomized engine: sandwich
        with imputed parents, site jackknife with true parents; it also takes ``"auto"`` and
        ``"none"``; with it ``"sandwich"`` is the randomized sandwich).
    n_probes : int
        Random probes for the sandwich traces; default 200 (Falconer's); 0 computes them exactly.
        ``se="sandwich"`` only; the result's ``diagnostics["se"]`` names the method.
    seed : int
        Seed of the probes (default 0, so repeated fits agree).
    n_blocks : int
        Jackknife blocks (capped at the number of individuals or groups); ``se="jackknife"``.
    groups : (n,) array_like, optional
        Group labels (e.g. family) kept whole within one jackknife block; ``se="jackknife"``
        only (an error with the sandwich, which has no blocks).
    truth : dict, optional
        True values under the result's names.
    chunk_rows : int, optional
        Rows of the n x n matrices processed at a time; default about 32 MB per temporary.
    n_threads : int or None
        Threads for Falconer's GRM kernels and BLAS, scoped to the call.
        ``None`` (the default) uses the environment's thread count (`core.threads`).
    engine : {"auto", "exact", "randomized"}
        ``"auto"`` (default) resolves for ``he(cohort, trait, components="rdr")`` by
        `estimators.rdr.resolve_he_engine`: ``"randomized"`` with true or imputed parents and at
        least `estimators.rdr.AUTO_RANDOMIZED_MIN_N` (20,000) individuals, else ``"exact"``;
        any exact-engine option (``n_probes``, ``seed``, ``groups``, ``chunk_rows``) gives
        ``"exact"``; every other fit is exact. ``se`` then defaults to the resolved engine's
        (sandwich for exact, ``"auto"`` for randomized).
        The resolved engine and the reason are in ``diagnostics["engine"]`` and
        ``diagnostics["engine_resolution"]``, and in ``messages`` when it is ``"randomized"``. ``"exact"`` or ``"randomized"``
        force the engine (``"randomized"``: ``he(cohort, trait, components="rdr")`` only; see
        above and `estimators.rdr`); with it, ``se`` defaults to ``"auto"`` and
        ``n_probes``, ``seed`` and ``groups`` do not apply.
    trace_probes, trace_seed : int
        Probes of the randomized engine's traces and their seed (default 0). ``trace_probes``
        None: 50 with ``engine="randomized"``, `estimators.rdr.AUTO_TRACE_PROBES` (100) when
        ``"auto"`` picked it. Under ``"auto"`` resolving to exact, both are ignored.

    Returns
    -------
    EstimateResult
        ``method="he"``; parameters ``var[<name>]`` per GRM, ``var_e``, ``h2[<name>]`` and
        ``h2``, each with a standard error; ``raw`` the ``falconer.he.HEResult``.
        ``diagnostics``: ``n_used``, ``se`` (the method), ``diagonal``, ``components``,
        ``n_covariates`` (including the intercept), ``se_detail`` (e.g. ``"sandwich (200 probes)"``, ``"sandwich (exact)"``), ``se_probes``,
        ``condition`` (of the moment matrix),
        ``cov_theta`` (the sampling covariance of the variance components), and with the
        jackknife ``n_blocks``.
    """
    from ._cohort import DEFAULT_DEPTH, is_cohort

    if engine not in ("auto", "exact", "randomized"):
        raise ValueError(f"engine must be 'auto', 'exact' or 'randomized', got {engine!r}")
    resolution = None
    if engine == "auto":
        from .rdr import AUTO_TRACE_PROBES, resolve_he_engine

        comps_ = (components,) if isinstance(components, str) else tuple(components or ())
        given = [k for k, v in (("groups", groups is not None),
                                ("n_probes", n_probes != 200), ("seed", seed != 0),
                                ("chunk_rows", chunk_rows is not None)) if v]
        rdr_cohort = is_cohort(y) and comps_ == ("rdr",)
        engine, why = resolve_he_engine(y.n if is_cohort(y) else None, rdr_cohort=rdr_cohort,
                                        imputed=imputed is not None, exact_only_options=given)
        if rdr_cohort:
            resolution = {"requested": "auto", "resolved": engine, "reason": why}
        if engine == "randomized" and trace_probes is None:
            trace_probes = AUTO_TRACE_PROBES
        elif engine == "exact":
            trace_probes, trace_seed = None, 0           # ignored under auto
    if engine == "randomized":
        if not is_cohort(y):
            raise TypeError("engine='randomized' fits RDR from genotypes: use he(cohort, trait, "
                            "components='rdr', engine='randomized'), or estimators.rdr with "
                            "Cohort.rdr_operators")
        comps = (components,) if isinstance(components, str) else tuple(components or ())
        if comps != ("rdr",):
            raise ValueError("engine='randomized' is the RDR fit: components='rdr' alone")
        if groups is not None or n_probes != 200 or seed != 0 or chunk_rows is not None:
            raise ValueError("groups=, n_probes=, seed= and chunk_rows= belong to the exact "
                             "engine; the randomized engine's probes are trace_probes= and "
                             "trace_seed=")
        from ._cohort import on_cohort
        from .rdr import randomized_se

        randomized_se(se)                                       # validates se
        from .rdr import DEFAULT_TRACE_PROBES

        res = on_cohort(he, y, grms, components, covariates=covariates, truth=truth, pcs=pcs,
                        depth=depth, diagonal=diagonal, se=se or "auto", n_blocks=n_blocks,
                        n_threads=n_threads, imputed=imputed, min_theta_perp=min_theta_perp,
                        pc_set=pc_set, pc_fit=pc_fit, engine="randomized",
                        trace_probes=DEFAULT_TRACE_PROBES if trace_probes is None else trace_probes,
                        trace_seed=trace_seed)
        return _record_resolution(res, resolution)
    if trace_probes is not None or trace_seed != 0:
        raise ValueError("trace_probes= and trace_seed= are used with engine='randomized'")
    se = "sandwich" if se is None else se
    if is_cohort(y):
        from ._cohort import on_cohort

        res = on_cohort(he, y, grms, components, covariates=covariates, truth=truth, pcs=pcs,
                        depth=depth, diagonal=diagonal, se=se, n_blocks=n_blocks, groups=groups,
                        n_probes=n_probes, seed=seed,
                        chunk_rows=chunk_rows, n_threads=n_threads, imputed=imputed,
                        min_theta_perp=min_theta_perp, pc_set=pc_set, pc_fit=pc_fit)
        return _record_resolution(res, resolution)
    if (components is not None or pcs or depth != DEFAULT_DEPTH or imputed is not None
            or min_theta_perp != RDR_MIN_THETA_PERP or pc_set is not None
            or pc_fit is not None):
        raise TypeError("components=, pcs=, depth=, imputed=, min_theta_perp=, pc_set= and "
                        "pc_fit= are used with he(cohort, trait, ...)")
    check_he_options(se, groups)
    fh = falconer("he")
    mats, labels, _ = grm_inputs(grms, names)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"he() fits one phenotype; y must be (n,), got shape {y.shape}")
    if not hasattr(mats, "K"):
        for k, Km in enumerate(mats):
            if np.ndim(Km) == 2 and np.shape(Km) != (len(y), len(y)):
                raise ValueError(f"GRM {labels[k]!r} is {np.shape(Km)}, y has {len(y)} individuals")
    mats = falconer_grms(mats, labels, n_threads)
    if hasattr(mats, "G") and mats.n != len(y):
        raise ValueError(f"the GRMs are over {mats.n} individuals, y has {len(y)}")
    res = fh.fit(mats, y, covariates, grm_names=labels, diagonal=bool(diagonal), se=se,
                 groups=groups, n_blocks=n_blocks, chunk_rows=chunk_rows,
                 n_threads=resolve_threads(n_threads), n_probes=int(n_probes), seed=int(seed))
    diag = he_diagnostics(res, labels)
    messages = []
    if res.n < len(y):
        diag["n_dropped_missing"] = int(len(y) - res.n)
        messages.append(f"{len(y) - res.n} of {len(y)} individuals dropped for missing values")
    out = EstimateResult.from_falconer(res, "he", truth=truth, diagnostics=diag)
    out.messages[:0] = messages
    return out
