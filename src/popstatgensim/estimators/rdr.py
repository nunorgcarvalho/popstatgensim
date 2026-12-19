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

Engines (``method="he"``): `he` on a cohort defaults to ``engine="auto"``: randomized with true
or imputed parents from `AUTO_RANDOMIZED_MIN_N` (20,000) individuals (`AUTO_TRACE_PROBES` = 100 probes),
exact otherwise (`resolve_he_engine`; decisions D-0104 and D-0114: imputed parents too, now that the
randomized fit has a calibrated standard error). This
function's own ``engine=`` is None (operators: randomized, else exact), ``"exact"`` or
``"randomized"``. ``engine="exact"`` fits the three matrices formed in
memory; ``engine="randomized"`` fits them as genotype operators (``falconer.rdr.operators``,
`Cohort.rdr_operators`) by randomized Haseman-Elston, estimating only the traces
``tr(P R_a P R_k)`` of the moment equations from ``trace_probes`` random probes (seed
``trace_seed``); everything else (``y' R y``, the diagonals, the covariate and PC terms) is
exact. No n x n matrix is formed. Standard errors: ``se="auto"`` (the default) is the randomized sandwich
(``se="sandwich"``; the exact route's formula from random-probe traces, which also covers the
fit's own probe noise) with imputed parental sums and the delete-one-block jackknife over blocks
of sites with true parental genotypes; either can be asked for by name, and ``se="none"`` gives
none. The trace probes are not the sandwich's probes (`he`'s ``n_probes``). The Monte
Carlo noise of the estimates shrinks as ``1/sqrt(trace_probes)``. The sandwich is calibrated in
simulations with imputed parents (SE over the spread of the estimates 0.88 to 1.16, matching the
exact sandwich to within 0.04) and, conservatively, with true parents (up to 1.2); the site
jackknife is calibrated with true parents but understates the standard errors with imputed
parents (0.3 to 0.6 of the spread), so an explicit ``se="jackknife"`` there warns.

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

__all__ = ["rdr", "RDR_METHODS", "RDR_ENGINES", "is_rdr_operators"]

#: ``rdr(method=...)`` and the estimator each one is (``greml``: REML, ``he``: Haseman-Elston).
RDR_METHODS = {"reml": "greml", "he": "he"}

#: ``engine=`` of the HE fit (module docstring); `he` also takes ``"auto"``, its default
#: (decision D-0104, user choice U1).
RDR_ENGINES = ("exact", "randomized")

#: Default trace probes of an explicit ``engine="randomized"`` (Falconer's).
DEFAULT_TRACE_PROBES = 50

#: ``he(engine="auto")`` (the default) resolves to the randomized engine from this many
#: individuals (true parents only; decision D-0104, user choice U1). Below it the exact engine is
#: fast enough and gives the sandwich standard errors.
AUTO_RANDOMIZED_MIN_N = 20_000

#: Trace probes of the randomized engine when ``engine="auto"`` picked it (``trace_probes=`` unset).
AUTO_TRACE_PROBES = 100


def resolve_he_engine(n: int | None, *, rdr_cohort: bool, imputed: bool,
                      exact_only_options: Sequence[str] = ()) -> tuple[str, str]:
    """``(engine, reason)`` of ``engine="auto"`` for an HE fit.

    The randomized engine needs an RDR fit on a cohort with at least `AUTO_RANDOMIZED_MIN_N`
    individuals (``n``, the cohort's size, an upper bound of the members used) and no option of
    the exact engine (``exact_only_options``, e.g. ``groups``). True and imputed parents alike:
    the randomized sandwich standard error is calibrated for both (decision D-0114).
    """
    if not rdr_cohort:
        return "exact", "not an RDR fit on a cohort (only that has a randomized engine)"
    if exact_only_options:
        return "exact", f"{', '.join(exact_only_options)} given (options of the exact engine)"
    parents = "imputed" if imputed else "true"
    if n is not None and n >= AUTO_RANDOMIZED_MIN_N:
        return "randomized", (f"{parents} parents and n = {n} >= {AUTO_RANDOMIZED_MIN_N} "
                              f"(AUTO_RANDOMIZED_MIN_N)")
    return "exact", f"n = {n} < {AUTO_RANDOMIZED_MIN_N} (AUTO_RANDOMIZED_MIN_N)"


def is_rdr_operators(x: Any) -> bool:
    """Whether ``x`` is a ``falconer.rdr.RDROperators`` (the matrices as genotype operators)."""
    return hasattr(x, "symv") and hasattr(x, "ops") and hasattr(x, "terms")


def randomized_se(se: str | None) -> str | None:
    """Falconer's ``se`` for the randomized engine: ``"auto"`` (the default, also for None:
    the sandwich with imputed parental sums, the site jackknife with true parents),
    ``"sandwich"``, ``"jackknife"``, or None (``"none"``)."""
    se = "auto" if se is None else se
    if se == "none":
        return None
    if se not in ("auto", "sandwich", "jackknife"):
        raise ValueError("the randomized engine's standard errors are se='auto' (the default), "
                         f"'sandwich', 'jackknife' (over blocks of sites) or 'none'; got {se!r}")
    return se


def _randomized_diagnostics(res: Any, labels: Sequence[str]) -> dict[str, Any]:
    diag = dict(n_used=int(res.n), se=str(res.se_method), diagonal=bool(res.diagonal),
                components=list(labels), covariates=list(res.covariates),
                cov_theta=np.asarray(res.cov).tolist(), engine="randomized",
                trace_probes=int(res.n_probes), trace_seed=res.seed)
    if res.se_method == "jackknife":
        diag["n_blocks"] = int(res.n_blocks)
        diag["se_detail"] = f"jackknife over sites ({int(res.n_blocks)} blocks)"
    elif res.se_method == "sandwich":
        diag["se_probes"] = int(res.se_probes or 0)
        diag["se_detail"] = f"randomized sandwich ({diag['se_probes']} probes)"
    else:
        diag["se_detail"] = "none"
    return diag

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
    engine: str | None = None,
    trace_probes: int = DEFAULT_TRACE_PROBES,
    trace_seed: int = 0,
    **options: Any,
) -> EstimateResult:
    """RDR variance components, with the variance along the PCs returned to the non-direct
    total, by :func:`falconer.rdr.fit`.

    Parameters
    ----------
    y : (n,) array_like of float
        Phenotype, rows in the order of the GRMs; NaN marks a missing value (that individual is
        dropped, as Falconer does).
    grms : list of GRM or (n, n) ndarray, a Falconer ``GRMSet``, or ``RDROperators``
        The RDR matrices ``R_oo``, ``R_pp``, ``R_op`` in that order (as `Cohort.rdr_grms`
        returns them); any multi-component set works with ``direct=`` and ``nondirect=``.
        Records name their component by ``label``. Or the three as genotype operators
        (`Cohort.rdr_operators`, ``falconer.rdr.operators``; rows ``.individuals``), fitted by
        the randomized engine.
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
    engine : {"exact", "randomized"} or None
        ``method="he"`` only (module docstring). None (the default): ``"randomized"`` for
        operators, else ``"exact"``. The randomized engine needs operators.
    trace_probes, trace_seed : int
        Random probes of the randomized engine's traces (default 50) and their seed (default
        0); ``engine="randomized"`` only. Not the sandwich's ``n_probes``.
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
    stream = is_rdr_operators(grms)
    if engine is None:
        engine = "randomized" if stream else "exact"
    if engine not in RDR_ENGINES:
        raise ValueError(f"engine must be one of {RDR_ENGINES}, got {engine!r}")
    if engine == "randomized" and method != "he":
        raise ValueError("engine='randomized' is a Haseman-Elston fit; use method='he'")
    if engine == "randomized" and not stream:
        raise ValueError("engine='randomized' fits the RDR matrices as genotype operators: pass "
                         "Cohort.rdr_operators(...)[1] or falconer.rdr.operators(...) as grms")
    if stream and engine != "randomized":
        raise ValueError("RDR operators are fitted by engine='randomized'")
    if not stream and (trace_probes != DEFAULT_TRACE_PROBES or trace_seed != 0):
        raise ValueError("trace_probes= and trace_seed= are used with engine='randomized'")
    fr = falconer("rdr")
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"rdr() fits one phenotype; y must be (n,), got shape {y.shape}")
    if stream:
        return _rdr_randomized(fr, y, grms, names, pcs, direct_pcs, covariates, truth,
                               theta_perp, n_threads, int(trace_probes), trace_seed, options)
    mats, labels, individuals = grm_inputs(grms, names)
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
    return _finish(res, RDR_METHODS[method], labels, diag, y, truth, theta_perp)


def _rdr_randomized(fr, y, ops, names, pcs, direct_pcs, covariates, truth, theta_perp,
                    n_threads, trace_probes, trace_seed, options) -> EstimateResult:
    """The randomized HE fit of `rdr` on RDR operators (module docstring)."""
    labels = list(ops.names) if names is None else ([names] if isinstance(names, str)
                                                    else list(names))
    if len(labels) != 3:
        raise ValueError(f"names has {len(labels)} entries for the 3 RDR matrices")
    if ops.n != len(y):
        raise ValueError(f"the operators are over {ops.n} individuals, y has {len(y)}")
    for k in ("groups", "chunk_rows", "n_blocks", "n_probes", "seed"):
        if options.get(k) is not None:
            raise ValueError(f"{k}= is not an option of the randomized engine (n_blocks is set "
                             "when the operators are built; the probes are trace_probes= and "
                             "trace_seed=)")
        options.pop(k, None)
    se = randomized_se(options.pop("se", None))
    if trace_probes < 1:
        raise ValueError(f"trace_probes must be >= 1, got {trace_probes}")
    P = _columns("pcs", pcs, len(y))
    D = _columns("direct_pcs", direct_pcs, len(y))
    X = _columns("covariates", covariates, len(y))
    res = fr.fit(ops, y, P, X, direct_pcs=D, method="he", grm_names=labels,
                 n_threads=resolve_threads(n_threads), n_probes=trace_probes, seed=trace_seed,
                 se=se, **options)
    diag = _randomized_diagnostics(res.fit, labels)
    return _finish(res, "he", labels, diag, y, truth, theta_perp)


def _finish(res, method_name, labels, diag, y, truth, theta_perp) -> EstimateResult:
    """The result of an RDR fit: the totals' diagnostics, missing rows and N_eff."""
    diag["rdr_fit"] = dict(pc_effect=res.pc_effect, n_pcs=int(res.n_pcs),
                       n_direct_pcs=int(res.n_direct_pcs), direct=list(res.direct),
                       nondirect=list(res.nondirect))
    if res.n_direct_pcs:
        diag["rdr_fit"]["pc_split_corr"] = float(res.pc_split_corr)
    if "within_family_share" in res.diagnostics:
        diag["rdr_fit"]["within_family_share"] = list(res.diagnostics["within_family_share"])
    out = EstimateResult.from_falconer(res, method_name, rows=_rows(res), truth=truth,
                                       diagnostics=diag)
    if res.n < len(y):
        out.diagnostics["n_dropped_missing"] = int(len(y) - res.n)
    from ._neff import rdr_neff

    tp = None
    if theta_perp is not None:
        tp = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
        if tp.shape != y.shape:
            raise ValueError(f"theta_perp must have one entry per individual ({len(y)})")
        rows = getattr(res, "individuals", None)
        # the rows the fit used: a phenotype, every covariate and every PC (audit #29)
        tp = tp[np.asarray(rows, dtype=np.int64)] if rows is not None else tp[~np.isnan(y)]
    neff = rdr_neff(tp, len(labels), res)
    if neff is not None:
        out.diagnostics["neff"] = neff
        out.messages.append(neff["log"])
    return out
