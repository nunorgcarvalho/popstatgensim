"""traits.pgs.simulate_pgs_weights: noisy PGS weights with a target accuracy."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import theory
from popstatgensim.estimators import PolygenicScore
from popstatgensim.traits import simulate_pgs_weights


def _pop(n=500, sites=800, seed=5, generations=0):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4, n_causal=200), psg.Noise(var=0.6))
    return psg.Population(genome=psg.GenomeMap.unlinked_sites(sites),
                          founders=psg.founders.Independent(n=n), traits=arch,
                          seed=seed).run(generations)


@pytest.fixture(scope="module")
def pop():
    return _pop(generations=1)


def test_exact_weights_at_r2_equal_h2(pop):
    t = pop.truth()
    h2 = t.genic_var_A["y"] / t.var_y["y"]
    w = simulate_pgs_weights(t, r2=h2, rng=0)
    assert isinstance(w, PolygenicScore) and w.method == "simulated"
    assert w.info["v_e"] == 0 and w.info["expected_r2"] == pytest.approx(h2)
    s, b = t.effects_A["y"]
    full = np.zeros(pop.map.n_sites)
    full[w.site] = w.weights
    np.testing.assert_allclose(full[s], b, rtol=1e-12)
    assert np.count_nonzero(full) == s.size
    # the score is g up to a constant (g = sum b (x - 2 p0))
    c = pop.cohort()
    score = w.score(c)
    a = c.phenotype("y", "additive")
    np.testing.assert_allclose(score - score.mean(), a - a.mean(), atol=1e-9)
    causal = simulate_pgs_weights(t, r2=h2, sites="causal", rng=0)
    np.testing.assert_array_equal(causal.site, s)


def test_noise_has_the_daetwyler_variance(pop):
    t = pop.truth()
    p0 = pop.p0
    h2 = t.genic_var_A["y"] / t.var_y["y"]
    w = simulate_pgs_weights(t, r2=0.1, rng=1)
    m = w.m
    v_e = (h2 / m) * (h2 / 0.1 - 1)
    assert w.info["v_e"] == pytest.approx(v_e) and w.info["m"] == m
    assert w.info["expected_r2"] == pytest.approx(0.1)
    assert w.info["n_equivalent"] == pytest.approx(theory.n_for_r2(0.1, h2, m))
    # standardized noise e = (w - b) sqrt(2 p0 (1 - p0)) / sqrt(V_Y) ~ N(0, v_e); m = 800 sites
    s, b = t.effects_A["y"]
    full_b = np.zeros(pop.map.n_sites)
    full_b[s] = b
    sd = np.sqrt(2 * p0[w.site] * (1 - p0[w.site]))
    e = (w.weights - full_b[w.site]) * sd / np.sqrt(t.var_y["y"])
    assert np.var(e) == pytest.approx(v_e, rel=5 * np.sqrt(2 / m))
    gw = simulate_pgs_weights(t, n=5000, rng=1)
    assert gw.info["v_e"] == pytest.approx(1 / 5000)
    assert gw.info["expected_r2"] == pytest.approx(theory.expected_r2(h2, 5000, gw.m))
    # reproducible from an int seed
    np.testing.assert_array_equal(simulate_pgs_weights(t, r2=0.1, rng=1).weights, w.weights)


def test_validation(pop):
    t = pop.truth()
    with pytest.raises(ValueError, match="exactly one"):
        simulate_pgs_weights(t, rng=0)
    with pytest.raises(ValueError, match="exactly one"):
        simulate_pgs_weights(t, r2=0.1, n=100, rng=0)
    with pytest.raises(ValueError, match="r2 must lie"):
        simulate_pgs_weights(t, r2=0.9, rng=0)
    with pytest.raises(ValueError, match="sites"):
        simulate_pgs_weights(t, r2=0.1, sites="all", rng=0)
    sub = simulate_pgs_weights(t, n=1000, sites=np.arange(10), rng=0)
    np.testing.assert_array_equal(sub.site, np.arange(10))
    assert sub.info["m"] == 10


@pytest.mark.slow
def test_realized_accuracy_matches_target_under_random_mating():
    """Average realized r2 over 10 score draws in a large random-mating sample."""
    pop = _pop(n=4000, sites=1000, seed=9, generations=1)
    t = pop.truth()
    c = pop.cohort()
    y = c.phenotype("y")
    r2 = []
    for k in range(10):
        w = simulate_pgs_weights(t, r2=0.15, rng=k)
        r2.append(np.corrcoef(w.score(c), y)[0, 1] ** 2)
    # SE of one r2 here is about 0.02 (sample) plus the draw of the noise; the mean of 10 has
    # SE below 0.01
    assert np.mean(r2) == pytest.approx(0.15, abs=0.05)


def test_site_subsets_use_the_genic_share_of_their_causal_sites(pop):
    """Audit batch 5, #11: a score missing causal sites reports the h2 of the causal sites it
    contains (it reported the whole trait's genic h2, overstating the expected accuracy)."""
    t = pop.truth()
    c_sites, c_b = t.effects_A["y"]
    p0 = np.asarray(t.p0)
    half = np.sort(c_sites)[: c_sites.size // 2]
    w = simulate_pgs_weights(t, r2=0.05, sites=half, rng=0)
    het = 2 * p0[c_sites] * (1 - p0[c_sites])
    inside = np.isin(c_sites, half)
    share = (het * c_b ** 2)[inside].sum() / (het * c_b ** 2).sum()
    assert w.info["h2"] == pytest.approx(t.genic_var_A["y"] * share / t.var_y["y"])
    # every causal site in the score: unchanged
    full = simulate_pgs_weights(t, r2=0.05, rng=0)
    assert full.info["h2"] == t.genic_var_A["y"] / t.var_y["y"]


def test_linked_traits_are_refused():
    arch = psg.Architecture()
    arch.trait("d", psg.Additive(var=0.4, n_causal=50), psg.Noise(var=0.6),
               link=psg.Threshold(prevalence=0.1))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(300),
                         founders=psg.founders.Independent(n=300), traits=arch, seed=2)
    with pytest.raises(ValueError, match="liability"):
        simulate_pgs_weights(pop.truth(), r2=0.01, rng=0)
