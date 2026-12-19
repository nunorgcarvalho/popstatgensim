"""Noisy polygenic-score weights with a target accuracy (a simulation, not an estimator).

`simulate_pgs_weights` draws what a GWAS of a given size, or a score of a given accuracy, would
give as weights, from the simulator's true effects: the alpha's ``simulate_PGS_weights``
(Daetwyler et al. 2008), returning a `estimators.PolygenicScore`.

Model. On the standardized scale (genotypes ``(x - 2 p0) / sqrt(2 p0 (1 - p0))`` at the
reference frequencies, phenotype in units of its standard deviation) the estimated effect of
site ``j`` is ``beta_j + e_j``, ``e_j ~ N(0, V_e)`` independent, with ``beta_j`` the true
standardized effect of the trait's ``g`` (0 at non-causal sites). With ``m`` independent
sites, a GWAS of ``n`` individuals has ``V_e = 1 / n``; a score whose expected squared
correlation with the phenotype is ``r2`` needs

    ``V_e = (h2 / m) (h2 / r2 - 1)``,   from   ``r2 = h2^2 / (h2 + m V_e)``

(`theory.pgs.expected_r2` with ``n = 1 / V_e``). The draw is made on that scale and returned
as per-allele weights on the trait's own scale,
``w_j = sqrt(V_Y) (beta_j / sqrt(V_Y) + e_j) / sqrt(2 p0_j (1 - p0_j))``, i.e. what a GWAS of
the phenotype would estimate per copy of allele ``"A"``.

``h2`` here is the *genic* heritability ``sum_j 2 p0_j (1 - p0_j) b_j^2 / Var(y)``: the formula
assumes independent sites, and that is the heritability the true weights carry under that
assumption. Under assortative mating or structure the realized accuracy differs from ``r2``
(that difference is often what a simulation is for). When the score's sites miss some causal
sites, the sum runs over the causal sites in the score (the score cannot capture the rest). A
trait with a link (``Threshold``...) is refused: its effects are on the liability scale.
"""

from __future__ import annotations

import math

import numpy as np

from ..theory.pgs import expected_r2, n_for_r2

__all__ = ["simulate_pgs_weights"]


def simulate_pgs_weights(truth, trait: str | None = None, *, r2: float | None = None,
                         n: float | None = None, sites=None, m: float | None = None,
                         h2: float | None = None, rng=None):
    """Noisy per-allele polygenic-score weights with a target accuracy or GWAS size.

    Parameters
    ----------
    truth : traits.Truth
        From ``pop.truth(...)`` or ``cohort.truth(...)``: supplies the true per-allele effects of
        ``g`` (``truth.effects_A``), the reference frequencies ``p0`` and ``Var(y)`` of
        the individuals it describes.
    trait : str, optional
        Default: the truth's only trait.
    r2 : float, optional
        Target expected squared correlation of the score with the phenotype, in ``(0, h2]``
        (``r2 = h2`` gives the true effects). Exactly one of ``r2`` and ``n``.
    n : float, optional
        GWAS sample size (``V_e = 1 / n``).
    sites : None, "causal" or global site indices
        Sites of the score: default every site polymorphic at ``p0`` (as the alpha's, which
        scored every variant); ``"causal"`` only ``g``'s causal sites.
    m : float, optional
        Number of independent sites in the formula (default the number of score sites).
    h2 : float, optional
        Heritability in the formula (default the genic heritability, see the module notes).
    rng : numpy.random.Generator or int, optional
        Source of the noise (an int seeds a new generator; None draws fresh entropy).

    Returns
    -------
    estimators.PolygenicScore
        ``method="simulated"``; ``info`` holds ``trait``, ``h2``, ``m``, ``v_e`` (standardized
        scale), ``r2_target`` or ``n_gwas``, ``expected_r2`` and ``n_equivalent``, ``var_y``.
    """
    from ..estimators.prscs import PolygenicScore

    traits = list(truth.traits)
    if trait is None:
        if len(traits) != 1:
            raise ValueError(f"the truth covers traits {traits}; name one with trait=")
        trait = traits[0]
    if trait not in truth.effects_A or truth.p0 is None:
        raise ValueError(f"the truth has no additive effects for {trait!r}")
    if (r2 is None) == (n is None):
        raise ValueError("give exactly one of r2 and n")
    p0 = np.asarray(truth.p0, dtype=np.float64)
    c_sites, c_b = truth.effects_A[trait]
    if sites is None:
        site = np.flatnonzero((p0 > 0) & (p0 < 1)).astype(np.int64)
    elif isinstance(sites, str):
        if sites != "causal":
            raise ValueError("sites must be None, 'causal' or an array of site indices")
        site = np.asarray(c_sites, dtype=np.int64)
    else:
        site = np.unique(np.asarray(sites, dtype=np.int64))
    if site.size == 0:
        raise ValueError("the score has no sites")
    het = 2.0 * p0[site] * (1.0 - p0[site])
    if np.any(het <= 0):
        raise ValueError("score sites must be polymorphic at the reference frequencies p0")
    b = np.zeros(site.size)
    pos = np.searchsorted(site, c_sites)
    inside = (pos < site.size) & (site[np.minimum(pos, site.size - 1)] == c_sites)
    b[pos[inside]] = c_b[inside]

    if f"{trait}.liability" in truth.labels:
        # the effects are on the liability scale and Var(y) on the observed one (audit #11)
        raise ValueError(f"trait {trait!r} has a link: its effects are on the liability scale, "
                         "so a PGS accuracy on the observed scale is not defined here")
    var_y = float(truth.var_y[trait])
    if not var_y > 0:
        raise ValueError("Var(y) must be positive")
    genic_all = float(truth.genic_var_A[trait])
    if not inside.all():
        # the score sees only the causal sites it contains: their share of the genic variance
        c_het = 2.0 * p0[c_sites] * (1.0 - p0[c_sites])
        tot = float(np.sum(c_het * c_b * c_b))
        genic_all *= float(np.sum((c_het * c_b * c_b)[inside])) / tot if tot > 0 else 0.0
    h2 = genic_all / var_y if h2 is None else float(h2)
    m = float(site.size) if m is None else float(m)
    if not (h2 > 0 and m > 0):
        raise ValueError("h2 and m must be positive")
    info = {"trait": trait, "h2": h2, "m": m, "var_y": var_y,
            "n_causal_in_score": int(inside.sum()), "n_causal": int(c_sites.size)}
    if r2 is not None:
        r2 = float(r2)
        if not 0 < r2 <= h2 * (1 + 1e-12):
            raise ValueError(f"r2 must lie in (0, h2 = {h2:.6g}]")
        v_e = max((h2 / m) * (h2 / r2 - 1.0), 0.0)
        info.update(r2_target=r2, n_equivalent=(float(n_for_r2(r2, h2, m)) if v_e > 0 else math.inf))
    else:
        n = float(n)
        if not n > 0:
            raise ValueError("n must be positive")
        v_e = 1.0 / n
        info.update(n_gwas=n, n_equivalent=n)
    info["v_e"] = v_e
    info["expected_r2"] = float(expected_r2(h2, 1.0 / v_e, m)) if v_e > 0 else h2

    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)
    e = rng.normal(0.0, math.sqrt(v_e), size=site.size) if v_e > 0 else np.zeros(site.size)
    sd = np.sqrt(het)
    w = (b * sd + math.sqrt(var_y) * e) / sd
    return PolygenicScore(site=site, weights=w, method="simulated", info=info)
