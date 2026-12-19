"""Tests of traits/effects.py through Architecture.realize: calibration, frequency dependence,
distributions, causal-site selection, explicit effects, correlated draws and stream independence."""

from dataclasses import dataclass

import numpy as np
import pytest
from helpers.hand_population import hand_population

from popstatgensim.core import Streams
from popstatgensim.genome import GenomeMap
from popstatgensim.traits import Additive, Architecture, Dominance, Noise, ParentalGenetic


@dataclass
class FreqOnly:
    """Founders stand-in with reference frequencies only (no haplotypes)."""

    freq: np.ndarray


def realize_on(p0, *components, seed=1, correlations=()):
    arch = Architecture().trait("t", *components, Noise(var=1))
    for a, b, r in correlations:
        arch.correlate(a, b, r)
    return arch.realize(GenomeMap.unlinked_sites(p0.size), FreqOnly(p0), Streams(seed))


def founder_dosages(pop, sites):
    h = pop.founders.haplotypes.take(sites)
    return h[0::2].astype(np.int64) + h[1::2]


# --- calibration ---------------------------------------------------------------------------------


def test_genic_calibration_is_exact():
    p0 = np.random.default_rng(0).uniform(0.05, 0.95, 400)
    real = realize_on(p0, Additive(var=0.4, n_causal=100), Dominance(var=0.05, n_causal=80, alpha=0.0),
                      ParentalGenetic(var=0.07, n_causal=60), ParentalGenetic(var=0.02, parent="father", n_causal=30))
    s, b = real.effects("t", "additive")
    assert s.size == 100 and np.all(np.diff(s) > 0)
    assert np.isclose(np.sum(2 * p0[s] * (1 - p0[s]) * b**2), 0.4, rtol=1e-12)
    s, d = real.effects("t", "dominance")
    h = 2 * p0[s] * (1 - p0[s])
    assert np.isclose(np.sum(h * (1 - h) * d**2), 0.05, rtol=1e-12)
    s, e = real.effects("t", "parental_genetic")
    assert np.isclose(np.sum(4 * p0[s] * (1 - p0[s]) * e**2), 0.07, rtol=1e-12)
    s, e = real.effects("t.parental_genetic_father")
    assert np.isclose(np.sum(2 * p0[s] * (1 - p0[s]) * e**2), 0.02, rtol=1e-12)


def test_realized_calibration_is_exact_in_the_founders():
    pop = hand_population(n0=300, n_sites=200)
    arch = Architecture().trait(
        "t", Additive(var=0.3, n_causal=50, calibrate="realized"),
        Dominance(var=0.1, n_causal=40, calibrate="realized"),
        ParentalGenetic(var=0.2, n_causal=30, calibrate="realized"),
        ParentalGenetic(var=0.2, n_causal=30, calibrate="realized", parent="mother"))
    real = arch.realize(pop.map, pop.founders, pop.streams)
    p0 = pop.p0
    s, b = real.effects("t.additive")
    x = founder_dosages(pop, s)
    assert np.isclose(np.var((x - 2 * p0[s]) @ b), 0.3, rtol=1e-10)
    s, d = real.effects("t.dominance")
    x = founder_dosages(pop, s)
    assert np.isclose(np.var(((x == 1) - 2 * p0[s] * (1 - p0[s])) @ d), 0.1, rtol=1e-10)
    # parental: offspring of random founders, i.e. twice (both parents) the founders' own variance
    s, e = real.effects("t.parental_genetic")
    x = founder_dosages(pop, s)
    assert np.isclose(2 * np.var((x - 2 * p0[s]) @ e), 0.2, rtol=1e-10)
    s, e = real.effects("t.parental_genetic_mother")
    x = founder_dosages(pop, s)
    assert np.isclose(np.var((x - 2 * p0[s]) @ e), 0.2, rtol=1e-10)
    with pytest.raises(ValueError, match="needs the founder haplotypes"):
        arch.realize(pop.map, FreqOnly(pop.p0), pop.streams)


def test_none_calibration_keeps_the_draw():
    p0 = np.random.default_rng(1).uniform(0.05, 0.95, 300)
    genic = realize_on(p0, Additive(var=0.5, n_causal=50), seed=4)
    none = realize_on(p0, Additive(var=0.5, n_causal=50, calibrate="none"), seed=4)
    (s1, b1), (s2, b2) = genic.effects("t.additive"), none.effects("t.additive")
    assert np.array_equal(s1, s2)
    ratio = b2 / b1
    assert np.allclose(ratio, ratio[0], rtol=1e-12)                 # the same draw, rescaled
    assert not np.isclose(np.sum(2 * p0[s2] * (1 - p0[s2]) * b2**2), 0.5, rtol=1e-3)


def test_none_calibration_is_right_in_expectation():
    p0 = np.random.default_rng(2).uniform(0.05, 0.95, 300)
    m, reps = 50, 400
    for alpha in (-1.0, 0.0):
        g = []
        for seed in range(reps):
            s, b = realize_on(p0, Additive(var=0.5, n_causal=m, calibrate="none", alpha=alpha),
                              seed=seed).effects("t.additive")
            g.append(np.sum(2 * p0[s] * (1 - p0[s]) * b**2))
        g = np.array(g)
        # chi^2_m / m around var for alpha=-1 (sd 0.2 var); spread more for alpha=0
        assert abs(g.mean() - 0.5) < 6 * g.std() / np.sqrt(reps)
        assert g.std() > 0.01


def test_zero_var_gives_zero_effects_on_drawn_sites():
    p0 = np.full(50, 0.3)
    s, b = realize_on(p0, Additive(var=0.0, n_causal=10)).effects("t.additive")
    assert s.size == 10 and np.all(b == 0)


# --- frequency dependence -------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [-1.0, -0.5, 0.0, 0.5])
def test_alpha_regression(alpha):
    p0 = np.random.default_rng(5).uniform(0.01, 0.99, 100_000)
    s, b = realize_on(p0, Additive(var=1.0, alpha=alpha), seed=7).effects("t.additive")
    x = np.log(2 * p0[s] * (1 - p0[s]))
    slope = np.polyfit(x, np.log(b**2), 1)[0]
    # log b^2 = const + alpha x + log beta^2, Var(log chi^2_1) = pi^2/2: slope se ~ 0.012
    assert abs(slope - alpha) < 0.07
    s, b = realize_on(p0, Additive(var=1.0, alpha=alpha, dist="equal"), seed=7).effects("t.additive")
    slope, _ = np.polyfit(np.log(2 * p0[s] * (1 - p0[s])), np.log(b**2), 1)
    assert np.isclose(slope, alpha, atol=1e-9)                      # exact without draw noise


# --- distributions --------------------------------------------------------------------------------


def _kurtosis(x):
    x = x - x.mean()
    return np.mean(x**4) / np.mean(x**2) ** 2


def test_distribution_shapes():
    p0 = np.full(100_000, 0.5)                                      # equal weights: b is the draw
    k = {}
    for name, dist in (("normal", "normal"), ("laplace", "laplace"),
                       ("mixture", ("mixture", [0.9, 0.1], [1.0, 10.0]))):
        _, b = realize_on(p0, Additive(var=1.0, dist=dist, calibrate="none"), seed=3).effects("t.additive")
        k[name] = _kurtosis(b)
    assert abs(k["normal"] - 3) < 0.15
    assert abs(k["laplace"] - 6) < 1.0
    assert k["mixture"] > 7                                          # 3 E[W^2] = 9.06
    _, b = realize_on(np.full(101, 0.5), Additive(var=1.0, dist="equal")).effects("t.additive")
    assert np.all(b > 0) and np.allclose(b, b[0])
    _, b = realize_on(np.full(101, 0.5), Additive(var=1.0, dist="equal_symmetric")).effects("t.additive")
    assert np.allclose(np.abs(b), abs(b[0])) and (b < 0).sum() == 50


# --- causal sites ---------------------------------------------------------------------------------


def test_candidate_sites_and_counts():
    p0 = np.linspace(0.0, 1.0, 101)                                 # includes monomorphic ends
    s, _ = realize_on(p0, Additive(var=1)).effects("t.additive")
    assert s.size == 99 and 0 not in s and 100 not in s             # polymorphic only
    s, _ = realize_on(p0, Additive(var=1, maf_min=0.2)).effects("t.additive")
    maf = np.minimum(p0, 1 - p0)
    assert np.array_equal(s, np.flatnonzero(maf > 0.2))
    s, _ = realize_on(p0, Additive(var=1, n_causal=0.5, maf_min=0.2)).effects("t.additive")
    assert s.size == round(0.5 * np.sum(maf > 0.2))
    mask = np.arange(101) % 2 == 0
    s, _ = realize_on(p0, Additive(var=1, sites=mask)).effects("t.additive")
    assert np.all(s % 2 == 0) and s.size == mask[1:-1].sum()
    s, _ = realize_on(p0, Additive(var=1, sites=np.array([50, 3, 0, 7]), n_causal=2)).effects("t.additive")
    assert s.size == 2 and set(s) <= {3, 7, 50}
    with pytest.raises(ValueError, match="exceeds the 99 candidate sites"):
        realize_on(p0, Additive(var=1, n_causal=200))
    with pytest.raises(ValueError, match="no candidate causal sites"):
        realize_on(p0, Additive(var=1, sites=np.array([0, 100])))


def test_explicit_effects():
    p0 = np.full(10, 0.25)
    e = np.zeros(10)
    e[[2, 5]] = [0.5, -1.0]
    s, b = realize_on(p0, Additive(effects=e)).effects("t.additive")
    assert s.tolist() == [2, 5] and b.tolist() == [0.5, -1.0]       # used as given
    s, b = realize_on(p0, Additive(effects=e, var=0.3)).effects("t.additive")
    assert np.allclose(b / np.array([0.5, -1.0]), b[0] / 0.5)       # same shape, rescaled
    assert np.isclose(np.sum(2 * 0.25 * 0.75 * b**2), 0.3)
    s, b = realize_on(p0, Additive(effects=np.array([1.0, 2.0]), sites=np.array([7, 1]))).effects("t.additive")
    assert s.tolist() == [1, 7] and b.tolist() == [2.0, 1.0]
    with pytest.raises(ValueError, match="one entry per site"):
        realize_on(p0, Additive(effects=np.ones(4)))


# --- correlated draws -----------------------------------------------------------------------------


def standardized(real, label, p0, alpha=-1.0):
    s, b = real.effects(label)
    return s, b / (2 * p0[s] * (1 - p0[s])) ** (alpha / 2)


@pytest.mark.parametrize("dist", ["normal", "laplace"])
def test_correlated_pair_shares_sites_and_correlates(dist):
    p0 = np.random.default_rng(8).uniform(0.05, 0.95, 20_000)
    real = realize_on(p0, Additive(var=0.4, n_causal=5000, dist=dist),
                      ParentalGenetic(var=0.1, alpha=-1.0, dist=dist),
                      correlations=[("t.additive", "t.parental_genetic", 0.6)])
    (s1, z1), (s2, z2) = standardized(real, "t.additive", p0), standardized(real, "t.parental_genetic", p0)
    assert s1 is s2 and s1.size == 5000                             # the same causal sites
    r = np.corrcoef(z1, z2)[0, 1]
    assert abs(r - 0.6) < 5 * (1 - 0.36) / np.sqrt(5000) + 0.01
    assert np.isclose(np.sum(4 * p0[s2] * (1 - p0[s2]) * real.effects("t.parental_genetic")[1] ** 2), 0.1)


def test_three_mutually_correlated_components():
    p0 = np.random.default_rng(9).uniform(0.05, 0.95, 10_000)
    target = np.array([[1, 0.5, -0.3], [0.5, 1, 0.2], [-0.3, 0.2, 1]])
    real = realize_on(p0, Additive(var=1), Additive(var=0.5, name="B"), Dominance(var=0.2),
                      correlations=[("t.additive", "t.B", 0.5), ("t.additive", "t.dominance", -0.3), ("t.B", "t.dominance", 0.2)])
    zs = [standardized(real, lab, p0)[1] for lab in ("t.additive", "t.B", "t.dominance")]
    assert len({id(real.effects(lab)[0]) for lab in ("t.additive", "t.B", "t.dominance")}) == 1
    assert np.abs(np.corrcoef(zs) - target).max() < 5 / np.sqrt(10_000) + 0.01


def test_perfect_correlation_is_allowed():
    p0 = np.random.default_rng(10).uniform(0.05, 0.95, 500)
    real = realize_on(p0, Additive(var=1), Additive(var=0.25, name="B"),
                      correlations=[("t.additive", "t.B", -1.0)])
    (_, a), (_, b) = real.effects("t.additive"), real.effects("t.B")
    assert np.allclose(b, -0.5 * a)


# --- stream independence ------------------------------------------------------------------------


def test_effects_of_one_trait_do_not_depend_on_another():
    p0 = np.random.default_rng(11).uniform(0.05, 0.95, 1000)
    map, founders = GenomeMap.unlinked_sites(1000), FreqOnly(p0)
    a1 = Architecture()
    a1.trait("edu", Additive(var=0.4, n_causal=200), Noise(var=0.6))
    a1.trait("income", Additive(var=0.2, n_causal=100), Dominance(var=0.1), Noise(var=0.7))
    a2 = Architecture()
    a2.trait("income", Additive(var=0.2, n_causal=100), Dominance(var=0.1), Noise(var=0.7))  # reordered
    a2.trait("edu", Additive(var=0.9, n_causal=300, alpha=0.0), Dominance(var=0.3), Noise(var=0.1))
    r1, r2 = a1.realize(map, founders, Streams(3)), a2.realize(map, founders, Streams(3))
    for lab in ("income.additive", "income.dominance"):
        assert all(np.array_equal(x, y) for x, y in zip(r1.effects(lab), r2.effects(lab)))
    assert not np.array_equal(r1.effects("edu.additive")[0], r2.effects("edu.additive")[0])
    # within a trait, var only rescales: same sites, proportional effects
    a3 = Architecture()
    a3.trait("edu", Additive(var=0.1, n_causal=200), Noise(var=0.6))
    r3 = a3.realize(map, founders, Streams(3))
    assert np.array_equal(r1.effects("edu.additive")[0], r3.effects("edu.additive")[0])
    assert np.allclose(r1.effects("edu.additive")[1], 2 * r3.effects("edu.additive")[1])


def test_realize_checks_inputs():
    p0 = np.full(20, 0.5)
    arch = Architecture().trait("t", Additive(var=1), Noise(var=1))
    with pytest.raises(ValueError, match="20 reference frequencies but the map has 30"):
        arch.realize(GenomeMap.unlinked_sites(30), FreqOnly(p0), Streams(1))
    with pytest.raises(TypeError, match="freq"):
        arch.realize(GenomeMap.unlinked_sites(20), object(), Streams(1))


# --- polymorphic_only ------------------------------------------------------------------------------


@dataclass
class FakeHaps:
    """Founder haplotypes stand-in: realized frequencies only; ``calls`` counts the sites asked."""

    freq: np.ndarray
    calls: int = 0

    def allele_freq(self, sites=None):
        idx = np.arange(self.freq.size) if sites is None else np.asarray(sites)
        self.calls += idx.size
        return self.freq[idx]


@dataclass
class FoundersWithHaps:
    freq: np.ndarray
    haplotypes: FakeHaps


def _fixed_founders(m=400, frac_fixed=0.3, seed=0):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.1, 0.9, m)
    real = p0.copy()
    fixed = rng.random(m) < frac_fixed
    real[fixed] = rng.integers(0, 2, fixed.sum())
    return p0, real, fixed


def _realize_haps(comp, p0, real, seed=1):
    f = FoundersWithHaps(p0, FakeHaps(real))
    arch = Architecture().trait("t", comp, Noise(var=1))
    return arch.realize(GenomeMap.unlinked_sites(p0.size), f, Streams(seed)), f


def test_polymorphic_only_default_skips_fixed_sites():
    p0, real, fixed = _fixed_founders()
    for comp in (Additive(var=0.4, n_causal=100), Additive(var=0.4, n_causal=0.2), Additive(var=0.4)):
        s, b = _realize_haps(comp, p0, real)[0].effects("t.additive")
        assert not fixed[s].any() and np.all(np.diff(s) > 0)
        assert np.isclose(np.sum(2 * p0[s] * (1 - p0[s]) * b**2), 0.4, rtol=1e-12)
    s, _ = _realize_haps(Additive(var=0.4, n_causal=100), p0, real)[0].effects("t.additive")
    assert s.size == 100
    s, _ = _realize_haps(Additive(var=0.4), p0, real)[0].effects("t.additive")
    assert s.size == (~fixed).sum()


def test_polymorphic_only_false_allows_fixed_sites():
    p0, real, fixed = _fixed_founders()
    s, _ = _realize_haps(Additive(var=0.4, n_causal=300, polymorphic_only=False), p0, real)[0].effects("t.additive")
    assert fixed[s].any() and s.size == 300


def test_polymorphic_only_unchanged_when_nothing_is_fixed():
    p0 = np.random.default_rng(0).uniform(0.1, 0.9, 300)
    a, _ = _realize_haps(Additive(var=1, n_causal=50), p0, p0)
    b, _ = _realize_haps(Additive(var=1, n_causal=50, polymorphic_only=False), p0, p0)
    assert np.array_equal(a.effects("t.additive")[0], b.effects("t.additive")[0])
    assert np.array_equal(a.effects("t.additive")[1], b.effects("t.additive")[1])


def test_polymorphic_only_counts_only_the_sites_drawn():
    p0, real, _ = _fixed_founders(m=2000)
    real_, f = _realize_haps(Additive(var=1, n_causal=50), p0, real)
    assert f.haplotypes.calls < 400


def test_polymorphic_only_too_few_sites_is_an_error():
    p0, real, fixed = _fixed_founders(m=100, frac_fixed=0.9)
    with pytest.raises(ValueError, match="polymorphic in the founders"):
        _realize_haps(Additive(var=1, n_causal=50), p0, real)
    s, _ = _realize_haps(Additive(var=1, n_causal=50, polymorphic_only=False), p0, real)[0].effects("t.additive")
    assert s.size == 50


def test_polymorphic_only_leaves_explicit_sites_and_effects_alone():
    p0, real, fixed = _fixed_founders()
    idx = np.flatnonzero(fixed)[:5]
    s, _ = _realize_haps(Additive(var=1, sites=idx), p0, real)[0].effects("t.additive")
    assert np.array_equal(s, idx)
    e = np.zeros(p0.size)
    e[idx] = 1.0
    s, _ = _realize_haps(Additive(var=1, effects=e), p0, real)[0].effects("t.additive")
    assert np.array_equal(s, idx)


def test_polymorphic_only_is_shared_in_a_correlated_set():
    p0, real, fixed = _fixed_founders()
    arch = Architecture().trait("t", Additive(var=.4, n_causal=100, polymorphic_only=False),
                                ParentalGenetic(var=.1), Noise(var=1))
    arch.correlate("t.additive", "t.parental_genetic", 0.5)
    sets = arch.correlated_sets()
    assert sets[0].polymorphic_only is False
    assert Architecture.from_dict(arch.to_dict()) == arch


def test_mixture_draws_have_unit_variance_for_unnormalized_weights():
    """Audit batch 5, #31: the standardizing variance uses the normalized weights."""
    from popstatgensim.traits.effects import standardized_draws

    z = standardized_draws(np.random.default_rng(0), 200_000, ("mixture", [1.0, 3.0], [1.0, 2.0]),
                           np.eye(1))
    assert z.var() == pytest.approx(1.0, rel=0.02)
