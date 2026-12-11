"""Effective sample sizes (N_eff) of popstatgensim's GWAS and RDR outputs, from Falconer.

One implementation: every N_eff here comes from ``falconer.fam_impute.neff`` (decision D-0084;
Falconer's ``fam_impute/methods/neff.md``). This module only chooses the inputs (the standard
errors and residual variances of a fit, the ``theta_perp`` of the probands used, family sizes)
and arranges the outputs under the field names of the design note ``neff_design.md`` section 6.

Unit: **trio-equivalents**, the number of unrelated trios (one phenotyped child, both parents
genotyped) that would give the same sampling variance; Tan et al.'s unrelated-GWAS unit is the
secondary column ``neff_dir_tan``. Headline values are the phenotype-free design values at
sibling residual correlation ``r = 0`` (D-0084 choice 3); genome-wide summaries report the
median (which leads) and the harmonic mean over sites (choice 4).

GWAS columns (`gwas_columns`, one value per site and trait)
    ``neff_dir``       direct effect, realized: from the fit's standard error (trio and
                       sib-difference designs)
    ``neff_ntc``       average non-transmitted coefficient (the parental effect of the trio
                       design), realized
    ``neff_pop``       population effect (``direct + parental`` in a trio; the marginal effect in
                       a population GWAS), realized
    ``neff_dir_pred``  direct effect, a priori: pooled Model 1 at ``r = 0`` from the probands'
                       ``theta_perp`` (trio), or the sib-difference value (sib-difference design)
    ``neff_dir_tan``   ``neff_dir`` in Tan et al.'s unit

    "Realized" uses ``neff_from_se`` with the fit's own residual variance at the site, so the
    phenotype cancels and the number is the design's information about the effect.

RDR (`rdr_neff`): N_eff of each variance component under the null (D-0084 choice 5; ``v_p`` of
the three-component fit leads), from the ``theta_perp`` of the probands the fit used, until
``falconer.rdr.fit`` reports its own (task NEFF-4); then `rdr_neff` passes the fit's numbers
through (see `_fitted`).

The truth plug-in (true parental genotypes, stage 5 of the shared stages) has ``theta_perp = 1``
for every proband (``Omega~ = I - J/4``, no posterior variance): `TRUTH_THETA_PERP`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ..cohort.impute import TRUTH_THETA_PERP
from ..core.errors import OptionalDependencyError
from ._falconer import falconer

__all__ = ["GWAS_COLUMNS", "PRED_QC_TOL", "TRUTH_THETA_PERP", "available", "gwas_columns",
           "json_safe", "neff_module", "rdr_neff", "truth_theta_perp"]

#: Per-site N_eff columns of a GWAS, by design (section 6 field names).
GWAS_COLUMNS = {
    "population": ("neff_pop",),
    "sib_difference": ("neff_dir", "neff_dir_pred", "neff_dir_tan"),
    "trio": ("neff_dir", "neff_ntc", "neff_pop", "neff_dir_pred", "neff_dir_tan"),
}

#: The GWAS QC flag of ``neff_design.md`` section 6: the median realized direct-effect N_eff off
#: its a-priori value by more than this fraction.
PRED_QC_TOL = 0.10

#: The RDR components of ``falconer.fam_impute.neff.neff_rdr`` and the labels of the RDR matrices
#: they belong to (``c`` is the cross component ``var[op]``).
_RDR_LABELS = {"v_o": "o", "v_p": "p", "c": "op"}


def neff_module():
    """``falconer.fam_impute.neff`` (raises `OptionalDependencyError` without Falconer)."""
    return falconer("fam_impute.neff")


def available() -> bool:
    """Whether the installed Falconer has ``fam_impute.neff``."""
    try:
        neff_module()
    except OptionalDependencyError:
        return False
    return True


def truth_theta_perp(n: int) -> np.ndarray:
    """``theta_perp`` of ``n`` probands with their true parents (the truth plug-in): all 1."""
    return np.full(int(n), TRUTH_THETA_PERP)


def json_safe(x):
    """``x`` as plain JSON values: every non-finite number (NaN, infinity) becomes None, numpy
    scalars and arrays become Python numbers and lists, mappings and sequences are recursed.

    The N_eff blocks that reach a record go through this, because a record is written as
    canonical JSON, which has no NaN (for example the realized/predicted ratio of a population
    GWAS, which has no a-priori value)."""
    if isinstance(x, Mapping):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def _fmt(x) -> str:
    """A number as the log lines of ``falconer.fam_impute.neff.log_line`` print it."""
    if x is None or not np.isfinite(x):
        return "NA"
    return "{:,.0f}".format(x) if abs(x) >= 10 else "{:.3g}".format(x)


# -- GWAS ---------------------------------------------------------------------------------------

def gwas_columns(design: str, *, se, freq, sigma2, var_y, n_used: int, family_sizes=None,
                 se_parental=None, cov=None) -> tuple[dict, list]:
    """The N_eff columns of a GWAS (module docstring) and one summary per trait.

    Parameters
    ----------
    design : {"population", "sib_difference", "trio"}
    se : (m, k)
        Standard errors of the per-allele effect (the direct effect in a trio).
    freq : (m,)
        Frequency of the counted allele among the individuals used.
    sigma2 : (m, k)
        The fit's residual variance at each site.
    var_y : (k,)
        Phenotype variance among the individuals used (Tan et al.'s ``sigma_y^2``).
    n_used : int
        Individuals used (the phenotyped probands).
    family_sizes : (F,) int, optional
        ``"sib_difference"``: the sizes of the families used.
    se_parental, cov : (m, k), optional
        ``"trio"``: standard error of the parental effect and the sampling covariance of the
        direct and parental estimates.

    Returns
    -------
    (dict, list)
        ``{column: (m, k) float64}`` and, per trait, a summary dict: ``design``, ``estimator``,
        ``unit`` (``"trio"``), ``r`` (0), ``N``, ``Theta`` (trio), ``pred`` (the a-priori N_eff
        by target), ``median`` and ``harmonic_mean`` (per column, over sites), ``n_sites``,
        ``ratio`` (median realized over predicted direct N_eff; None for a population GWAS, which
        has no a-priori value), ``qc_flag`` (``ratio`` off 1 by more than `PRED_QC_TOL`) and
        ``log`` (one line). A summary holds plain JSON values: a number that is not finite is None
        (`json_safe`).
    """
    nf = neff_module()
    se = np.asarray(se, dtype=np.float64)
    f = np.asarray(freq, dtype=np.float64)[:, None]
    s2 = np.asarray(sigma2, dtype=np.float64)
    var_y = np.asarray(var_y, dtype=np.float64).reshape(1, -1)
    m, k = se.shape
    cols: dict[str, np.ndarray] = {}
    pred: dict[str, float] = {}
    theta = None
    if design == "population":
        cols["neff_pop"] = nf.neff_from_se(se, f, s2, "beta")
        estimator = "population"
    else:
        cols["neff_dir"] = nf.neff_from_se(se, f, s2, "delta")
        if design == "trio":
            se_par = np.asarray(se_parental, dtype=np.float64)
            se_pop = np.sqrt(se * se + se_par * se_par + 2.0 * np.asarray(cov, dtype=np.float64))
            cols["neff_ntc"] = nf.neff_from_se(se_par, f, s2, "alpha")
            cols["neff_pop"] = nf.neff_from_se(se_pop, f, s2, "beta")
            # the truth plug-in: every offspring has both true parents (theta_perp = 1)
            res = nf.neff_direct(truth_theta_perp(n_used))
            pred = {t: float(res[t]) for t in ("delta", "alpha", "beta")}
            theta = float(res["Theta"])
            estimator = "pooled_m1"
        else:
            pred = {"delta": float(nf.neff_sibdiff(np.asarray(family_sizes), r=0.0))}
            estimator = "sibdiff"
        cols["neff_dir_pred"] = np.full((m, k), pred["delta"])
        cols["neff_dir_tan"] = nf.to_tan(cols["neff_dir"], "delta", sigma2_y=var_y,
                                         sigma2_eps=s2)
    cols = {c: np.asarray(v, dtype=np.float64).reshape(m, k) for c, v in cols.items()}
    summaries = []
    for t in range(k):
        stats = {c: nf.summarize(v[:, t]) for c, v in cols.items()}
        med = {c: s["median"] for c, s in stats.items()}
        lead = "neff_pop" if design == "population" else "neff_dir"
        ratio = (med[lead] / pred["delta"]) if pred.get("delta") else math.nan
        flag = bool(np.isfinite(ratio) and abs(ratio - 1.0) > PRED_QC_TOL)
        if design == "population":
            line = "N_eff (trio units) population " + _fmt(med["neff_pop"])
        else:
            line = nf.log_line({"delta": med["neff_dir"], "alpha": med.get("neff_ntc", math.nan),
                                "beta": med.get("neff_pop", math.nan), "N": n_used},
                               pred=pred["delta"])
        line += "; median over {} sites, harmonic mean {} {}".format(
            stats[lead]["n_snps"], "direct" if lead == "neff_dir" else "population",
            _fmt(stats[lead]["harmonic_mean"]))
        if design != "population":
            line += "; realized/predicted {:.3f}".format(ratio) if np.isfinite(ratio) else ""
            if flag:
                line += " (QC: off by more than {:.0%})".format(PRED_QC_TOL)
        summaries.append(json_safe({
            "design": design, "estimator": estimator, "unit": "trio", "r": 0.0, "N": int(n_used),
            "Theta": theta, "pred": dict(pred), "median": med,
            "harmonic_mean": {c: s["harmonic_mean"] for c, s in stats.items()},
            "n_sites": int(stats[lead]["n_snps"]), "ratio": ratio, "qc_flag": flag, "log": line}))
    return cols, summaries


# -- RDR ----------------------------------------------------------------------------------------

def _fitted(fit) -> Mapping | None:
    """The N_eff ``falconer.rdr.fit`` reports itself (``fit.neff``, NEFF-4), when it does.

    Hook for NEFF-4 (``neff_design.md`` section 6: ``fit.neff`` for ``v_o``, ``v_p``, ``c``):
    until it lands Falconer's ``RDRResult`` has no ``neff`` and this returns None, so `rdr_neff`
    computes the a-priori value from ``theta_perp``. Once it lands, a mapping from component
    (``v_o``, ``v_p``, ``c``) to its N_eff, a number or a dict with ``"neff"``, is passed through
    unchanged; adjust this one function if NEFF-4 settles on another shape."""
    got = getattr(fit, "neff", None)
    return got if isinstance(got, Mapping) else None


def _rdr_line(out: dict) -> str:
    comps = [c for c in ("v_p", "v_o", "c") if c in out["neff"]]
    line = "N_eff (trio units, null) " + " ".join(f"{c} {_fmt(out['neff'][c])}" for c in comps)
    if out.get("N"):
        line += "; N {}".format(_fmt(out["N"]))
        if out.get("Theta") is not None:
            line += ", Theta {}".format(_fmt(out["Theta"]))
        if "v_p" in out["neff"]:
            line += ", per proband {:.3g}".format(out["neff"]["v_p"] / out["N"])
    return line + " ({})".format(out["source"])


def rdr_neff(theta_perp, n_components: int, fit: Any = None) -> dict | None:
    """N_eff of the RDR variance components (module docstring), or None when there is nothing to
    report (no ``theta_perp`` and no fitted value, or not a two- or three-component RDR fit).

    Parameters
    ----------
    theta_perp : (n,) float or None
        Per proband the fit used (after the information rule): the information its parental
        genotypes carry beyond its own genotype, 1 with true parents (`truth_theta_perp`).
    n_components : int
        RDR matrices fitted: 3 (``o``, ``p``, ``op``) or 2 (``o``, ``p``).
    fit : falconer.rdr.RDRResult, optional
        The fit; its own N_eff is used when it reports one (`_fitted`).

    Returns
    -------
    dict or None
        ``unit`` (``"trio"``), ``model`` (``"null"``), ``ncomp``, ``source``, ``available``;
        when available ``N``, ``Theta``, ``neff`` ({``v_o``, ``v_p``[, ``c``]}: N_eff),
        ``labels`` (the matrix label of each component), ``estimable``, ``n_negative`` (probands with
        theta_perp below zero, which falconer counts as 0 and warns about) and ``log`` (one line);
        when not, ``reason`` and ``log``. The closed form assumes unrelated probands (relative
        pairs among them add information it leaves out, ``neff_design.md`` section 4.3).
    """
    if n_components not in (2, 3):
        return None
    base = {"unit": "trio", "model": "null", "ncomp": int(n_components)}
    fitted = _fitted(fit)
    if fitted is not None:
        neff = {c: float(v["neff"] if isinstance(v, Mapping) else v)
                for c, v in fitted.items() if c in _RDR_LABELS}
        out = {**base, "source": "falconer.rdr.fit", "available": True,
               "N": fitted.get("N"), "Theta": fitted.get("Theta"), "neff": neff,
               "labels": {c: _RDR_LABELS[c] for c in neff}}
        out["log"] = _rdr_line(out)
        return out
    if theta_perp is None:
        return None
    base["source"] = "a priori from theta_perp"
    tp = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
    n_unknown = int(np.isnan(tp).sum())
    reason = None
    if n_unknown:
        reason = (f"{n_unknown} of {tp.size} probands have no theta_perp (the imputation method "
                  "does not report it)")
    else:
        try:
            res = neff_module().neff_rdr(tp, ncomp=int(n_components))
        except ValueError as e:                 # falconer refuses the input
            reason = str(e)
    if reason is not None:
        return {**base, "available": False, "reason": reason,
                "log": f"N_eff (trio units, null): not available, {reason}"}
    comps = ("v_o", "v_p", "c")[:int(n_components)]
    out = {**base, "available": True, "N": float(res["N"]), "Theta": float(res["Theta"]),
           "neff": {c: float(res[c]["neff"]) for c in comps},
           "labels": {c: _RDR_LABELS[c] for c in comps},
           "estimable": {c: bool(res[c]["estimable"]) for c in comps},
           "n_negative": int(res.get("n_negative", 0))}   # counted as 0 by falconer (with a warning)
    out["log"] = _rdr_line(out)
    return out
