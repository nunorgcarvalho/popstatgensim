"""The even/odd-chromosome polygenic-score estimator of assortative mating (Yengo et al. 2018).

Under assortative mating on a heritable trait, the trait-increasing alleles an individual
inherited from its mother correlate with those from its father, and that correlation spans the
whole genome. A polygenic score built from variants on odd chromosomes and one built from
variants on even chromosomes are independent under random mating (no linkage between them), so
their correlation measures that gametic-phase disequilibrium. The estimator regresses one
standardized chromosome-set score on the other (optionally adjusting for principal components
computed from the predictor side's variants only, so population structure is absorbed without
using the outcome side's sites); the slope is ``theta``, the correlation of the two scores.

Port of the alpha's ``estimation/am.py:run_EO_AM``; the chromosomes come from the genome map
(chromosome *number* = index + 1, so "odd" chromosomes are indices 0, 2, 4, ...). On an unlinked
map (``GenomeMap.unlinked_sites``, one nominal chromosome) every site assorts independently and
is its own chromosome, numbered by its global index + 1, as in the alpha.
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping

import numpy as np

from .result import EstimateResult, versions

__all__ = ["eo_am", "chromosome_parity"]


def chromosome_parity(store_map, sites: np.ndarray) -> np.ndarray:
    """(m,) bool: True where a site lies on an odd-numbered chromosome (number = index + 1).

    On an unlinked map each site is its own chromosome, numbered by its global index + 1.
    """
    sites = np.asarray(sites, dtype=np.int64)
    number = (sites + 1) if store_map.unlinked else (np.asarray(store_map.chrom)[sites] + 1)
    return (number % 2) == 1


def _score_inputs(genotypes, weights):
    """(view, positions in view, per-allele weights, global sites, messages)."""
    from ..cohort.genotypes import as_view

    view = as_view(genotypes)
    msgs = []
    if hasattr(weights, "site") and hasattr(weights, "weights"):
        site = np.asarray(weights.site, dtype=np.int64)
        w = np.asarray(weights.weights, dtype=np.float64)
    elif isinstance(weights, tuple) and len(weights) == 2:
        site = np.asarray(weights[0], dtype=np.int64)
        w = np.asarray(weights[1], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.size != view.m:
            raise ValueError(f"weights as an array must have one entry per site of the view ({view.m})")
        site = np.asarray(view.sites)
    if site.shape != w.shape:
        raise ValueError("weights: sites and weights must have the same length")
    if np.unique(site).size != site.size:
        raise ValueError("weights: a site is listed twice")
    if not np.isfinite(w).all():
        raise ValueError("weights contain non-finite values")
    pos = np.searchsorted(view.sites, site)
    found = (pos < view.m) & (np.asarray(view.sites)[np.minimum(pos, view.m - 1)] == site)
    if not found.all():
        msgs.append(f"{int((~found).sum())} score sites are not in the genotype view and were dropped")
    keep = found & (w != 0)
    return view, pos[keep], w[keep], site[keep], msgs


def _score(view, pos: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Dosages @ weights over view positions ``pos``, streaming in site blocks."""
    out = np.zeros(view.n)
    if pos.size == 0:
        return out
    sub = view.subset(sites=pos)
    order = np.argsort(pos)  # subset sorts sites
    ws = w[order]
    for sl, x in sub.blocks(standardize=False, dtype=np.float64):
        out += x @ ws[sl]
    return out


def _standardize(v: np.ndarray, what: str) -> np.ndarray:
    sd = float(v.std())
    if not sd > 0:
        raise ValueError(f"the {what} score is constant")
    return (v - v.mean()) / sd


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and classical standard errors of y ~ X (X includes the intercept)."""
    n, k = X.shape
    if n <= k:
        raise ValueError(f"{n} individuals cannot fit {k} coefficients")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = float(resid @ resid) / (n - k)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return coef, np.sqrt(np.maximum(np.diag(cov), 0.0))


def eo_am(genotypes, weights, *, adjust_pcs: int = 0, even_against_odd: bool = True,
          trait: str | None = None, truth: Mapping[str, float] | bool | None = None
          ) -> EstimateResult:
    """Even/odd-chromosome polygenic-score correlation, an estimator of assortative mating.

    Parameters
    ----------
    genotypes : Cohort or GenotypeView
        Target sample; the score's sites must be in it (others are dropped, with a message).
    weights : PolygenicScore, (sites, weights) tuple, or (m,) array
        Per-allele weights (effect per copy of allele ``"A"``): a `PolygenicScore` (e.g. from
        `traits.simulate_pgs_weights` or `estimators.prscs`), global sites with weights, or one
        weight per site of the view.
    adjust_pcs : int
        Principal components (of the predictor side's score sites) added as covariates.
    even_against_odd : bool
        Regress the even-chromosome score on the odd one (default) or the reverse.
    trait : str, optional
        With a cohort: also report the truth ``theta`` = correlation between the parts of the
        trait's true additive value (``A_total``) on odd and on even chromosomes, in the same
        individuals. A noisy score estimates an attenuated version of that (each score's
        correlation with its true part enters), so expect ``theta`` below the truth by the
        scores' accuracy.
    truth : dict, False or None
        A dict is used as given; False omits the truth; None fills it from ``trait``.

    Returns
    -------
    EstimateResult
        ``method="eo_am"``; ``params["theta"]`` the slope of the standardized outcome score on
        the standardized predictor score (with no PCs, their correlation) with its classical OLS
        standard error, and ``params["intercept"]``. Diagnostics: ``predictor_side``,
        ``outcome_side``, ``n``, ``n_sites_odd``, ``n_sites_even``, ``pc_coef`` and ``pc_se``.

    Notes
    -----
    Scores are ``dosages @ weights`` (uncentered; standardizing them removes the centering), each
    standardized in the sample (``ddof=0``), so ``theta`` does not depend on the weights' scale.
    """
    t0 = time.time()
    view, pos, w, site, msgs = _score_inputs(genotypes, weights)
    adjust_pcs = int(adjust_pcs)
    if adjust_pcs < 0:
        raise ValueError("adjust_pcs must be non-negative")
    odd = chromosome_parity(view.store.map, site)
    if not odd.any() or odd.all():
        raise ValueError("the score needs sites on both odd- and even-numbered chromosomes")
    s_odd = _standardize(_score(view, pos[odd], w[odd]), "odd-chromosome")
    s_even = _standardize(_score(view, pos[~odd], w[~odd]), "even-chromosome")
    if even_against_odd:
        y, x, pred_pos, pred, outc = s_even, s_odd, pos[odd], "odd", "even"
    else:
        y, x, pred_pos, pred, outc = s_odd, s_even, pos[~odd], "even", "odd"
    cols = [np.ones(view.n), x]
    if adjust_pcs:
        from ..cohort.pca import pca

        pcv = view.subset(sites=np.unique(pred_pos))
        cols.extend(pca(pcv, adjust_pcs).scores.T)
    coef, se = _ols(y, np.column_stack(cols))
    t_fit = time.time() - t0

    truth_d = None
    if isinstance(truth, Mapping):
        truth_d = dict(truth)
    elif truth is None and trait is not None:
        truth_d = {"theta": _true_theta(genotypes, trait)}
    diag = {"predictor_side": pred, "outcome_side": outc, "n": int(view.n),
            "n_sites_odd": int(odd.sum()), "n_sites_even": int((~odd).sum()),
            "n_pcs": adjust_pcs, "pc_coef": [float(c) for c in coef[2:]],
            "pc_se": [float(s) for s in se[2:]]}
    return EstimateResult(method="eo_am",
                          params={"theta": (coef[1], se[1]), "intercept": (coef[0], se[0])},
                          diagnostics=diag, timing={"fit": t_fit, "total": time.time() - t0},
                          messages=msgs, versions=versions(), truth=truth_d)


def _true_theta(cohort, trait: str) -> float:
    """Correlation of A_total's odd- and even-chromosome parts in the cohort's members."""
    from ..cohort.genotypes import GenotypeView

    pop = getattr(cohort, "pop", None)
    if pop is None:
        raise ValueError("trait= needs a cohort (to read the true effects)")
    t = pop.truth(cohort.idx, trait)
    sites, b = t.effects_A[trait]
    odd = chromosome_parity(pop.map, sites)
    parts = []
    for mask in (odd, ~odd):
        if not mask.any():
            return math.nan
        v = GenotypeView(pop.genome, cohort.idx, sites[mask])
        parts.append(_score(v, np.arange(int(mask.sum())), b[mask]))
    a, c = parts
    if a.std() == 0 or c.std() == 0:
        return math.nan
    return float(np.corrcoef(a, c)[0, 1])
