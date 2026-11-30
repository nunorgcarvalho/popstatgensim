"""estimators.eo_am: the even/odd-chromosome PGS estimator of assortative mating."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import estimators as est
from popstatgensim.cohort import pca
from popstatgensim.estimators import PolygenicScore, eo_am
from popstatgensim.estimators.eo_am import chromosome_parity


def _pop(r=0.0, n=600, sites=600, n_chrom=4, generations=2, seed=2, unlinked=False):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.6, n_causal=300), psg.Noise(var=0.4))
    genome = (psg.GenomeMap.unlinked_sites(sites) if unlinked
              else psg.GenomeMap.uniform(sites, n_chrom=n_chrom, morgans=float(n_chrom)))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=r)) if r else psg.Mating()
    return psg.Population(genome=genome, founders=psg.founders.Independent(n=n), traits=arch,
                          mating=mating, seed=seed).run(generations)


@pytest.fixture(scope="module")
def cohort():
    return _pop(r=0.5).cohort()


def _true_score(c):
    s, b = c.truth("y").effects_A["y"]
    return PolygenicScore(s, b, method="true")


def _parts(c, w):
    x = c.genotypes.dosages(w.site).astype(float)
    odd = chromosome_parity(c.pop.map, w.site)
    so, se = x[:, odd] @ w.weights[odd], x[:, ~odd] @ w.weights[~odd]
    return (so - so.mean()) / so.std(), (se - se.mean()) / se.std(), odd


def test_theta_is_the_score_correlation(cohort):
    w = _true_score(cohort)
    so, se, odd = _parts(cohort, w)
    res = eo_am(cohort, w)
    r = np.corrcoef(so, se)[0, 1]
    assert res.method == "eo_am"
    assert res.estimate("theta") == pytest.approx(r, abs=1e-10)
    assert res.estimate("intercept") == pytest.approx(0.0, abs=1e-10)
    n = cohort.n
    resid = se - r * so
    assert res.se("theta") == pytest.approx(np.sqrt(resid @ resid / (n - 2) / (so @ so)), rel=1e-8)
    d = res.diagnostics
    assert (d["predictor_side"], d["outcome_side"]) == ("odd", "even")
    assert d["n_sites_odd"] == int(odd.sum()) and d["n_sites_even"] == int((~odd).sum())
    rev = eo_am(cohort, w, even_against_odd=False)
    assert rev.estimate("theta") == pytest.approx(r, abs=1e-10)
    assert rev.diagnostics["predictor_side"] == "even"
    # cohort method, (sites, weights) tuple and a full-length array agree
    assert cohort.eo_am(w).estimate("theta") == pytest.approx(r, abs=1e-12)
    assert eo_am(cohort.genotypes, (w.site, w.weights)).estimate("theta") == pytest.approx(r, abs=1e-12)
    full = np.zeros(cohort.genotypes.m)
    full[w.site] = w.weights
    assert eo_am(cohort, full).estimate("theta") == pytest.approx(r, abs=1e-12)
    assert res.to_dict()["method"] == "eo_am"


def test_truth_is_the_correlation_of_true_parts(cohort):
    w = _true_score(cohort)
    res = eo_am(cohort, w, trait="y")
    # with the true weights the estimate *is* the truth
    assert res.truth["theta"] == pytest.approx(res.estimate("theta"), abs=1e-10)
    assert eo_am(cohort, w, trait="y", truth=False).truth is None
    assert eo_am(cohort, w, truth={"theta": 0.1}).truth == {"theta": 0.1}
    with pytest.raises(ValueError, match="cohort"):
        eo_am(cohort.genotypes, w, trait="y")


def test_pc_adjustment_uses_predictor_side_sites(cohort):
    w = _true_score(cohort)
    so, se, odd = _parts(cohort, w)
    pos = np.searchsorted(cohort.genotypes.sites, w.site[odd])
    pcs = pca(cohort.genotypes.subset(sites=pos), 2).scores
    X = np.column_stack([np.ones(cohort.n), so, pcs])
    coef = np.linalg.lstsq(X, se, rcond=None)[0]
    res = eo_am(cohort, w, adjust_pcs=2)
    assert res.estimate("theta") == pytest.approx(coef[1], abs=1e-8)
    np.testing.assert_allclose(res.diagnostics["pc_coef"], coef[2:], atol=1e-8)
    with pytest.raises(ValueError, match="adjust_pcs"):
        eo_am(cohort, w, adjust_pcs=-1)


def test_sites_and_chromosomes(cohort):
    w = _true_score(cohort)
    odd_only = w.subset(w.site[chromosome_parity(cohort.pop.map, w.site)])
    with pytest.raises(ValueError, match="odd- and even"):
        eo_am(cohort, odd_only)
    sub = cohort.view(np.arange(0, 600, 2))
    res = eo_am(sub, w)
    assert any("dropped" in m for m in res.messages)
    with pytest.raises(ValueError, match="twice"):
        eo_am(cohort, (np.r_[w.site[:2], w.site[:1]], np.ones(3)))
    # chromosome number = index + 1: index 0 is odd; unlinked maps alternate site by site
    assert chromosome_parity(cohort.pop.map, np.array([0])).tolist() == [True]
    unl = psg.GenomeMap.unlinked_sites(6)
    assert chromosome_parity(unl, np.arange(6)).tolist() == [True, False] * 3


def test_registered():
    assert "eo_am" in est.available()
    assert est.get("eo_am").requires == {"genotypes": "genotypes"}


@pytest.mark.slow
def test_theta_detects_assortative_mating():
    """No AM: theta within 5 SE of 0. AM at r = 0.6 for 3 generations: clearly positive."""
    rm = _pop(r=0.0, n=3000, sites=1000, unlinked=True, generations=2, seed=7).cohort()
    res = eo_am(rm, _true_score(rm))
    assert abs(res.estimate("theta")) < 5 * res.se("theta")
    am = _pop(r=0.6, n=3000, sites=1000, unlinked=True, generations=3, seed=7).cohort()
    res = eo_am(am, _true_score(am))
    assert res.estimate("theta") > 5 * res.se("theta")
