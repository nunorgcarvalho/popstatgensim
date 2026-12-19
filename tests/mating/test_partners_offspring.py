"""Partners (survival array) and Offspring (count models, allocation, presets)."""

import json

import numpy as np
import pytest

from popstatgensim.core import SpecError
from popstatgensim.mating import (
    EqualOffspring,
    Offspring,
    Partners,
    PmfOffspring,
    PoissonOffspring,
    offspring_pmf,
    pmf_dispersion,
    pmf_mean,
    predict_halfsib_fullsib_ratio,
    presets,
    survival_from_pmf,
    tilt_pmf,
)

# --- partners ----------------------------------------------------------------------------------


def test_survival_from_pmf():
    assert np.allclose(survival_from_pmf([0.0, 0.5, 0.5]), [1.0, 0.5])
    assert np.allclose(survival_from_pmf([0.0, 1.0]), [1.0])
    assert np.allclose(survival_from_pmf([0.0, 0.2, 0.3, 0.5]), [1.0, 0.8, 0.5])
    with pytest.raises(ValueError, match=r"pmf\[0\] must be 0"):
        survival_from_pmf([0.1, 0.4, 0.5])
    with pytest.raises(ValueError, match="sum to 1"):
        survival_from_pmf([0.0, 0.5, 0.2])


def test_partners_defaults_and_derived():
    p = Partners()
    assert p == Partners.monogamous() and p.q == (1.0,)
    assert p.kappa == 1.0 and p.mean_offspring_per_pair == 2.0
    for q2 in (0.25, 0.5, 1.0):
        p = Partners(q=(1.0, q2))
        assert p.mean_offspring_per_pair == pytest.approx(2 / (1 + q2))
        assert np.allclose(p.pmf, [0, 1 - q2, q2])
    assert Partners.from_pmf([0.0, 0.5, 0.5]).q == (1.0, 0.5)
    assert Partners(q=(1.0, 0.5, 0.25)).expected_k_km1() == pytest.approx(2 * (0.5 + 2 * 0.25))


def test_partners_validation_and_trailing_zeros():
    with pytest.raises(SpecError, match="q\\[0\\] must equal 1"):
        Partners(q=(0.9, 0.5))
    with pytest.raises(SpecError, match="non-increasing"):
        Partners(q=(1.0, 0.3, 0.6))
    with pytest.raises(SpecError):
        Partners(q=(1.0, 1.2))
    p = Partners(q=(1.0, 0.4, 0.0, 0.0))
    assert p.q == (1.0, 0.4) and p.n_rounds == 2
    assert Partners.from_dict(json.loads(json.dumps(p.to_dict()))) == p


def test_uk_partner_preset():
    p = Partners.preset("uk_1970")
    assert p.q == (1.0, 0.1630, 0.0323, 0.0095)
    assert p.kappa == pytest.approx(1.2048)
    with pytest.raises(ValueError, match="unknown Partners preset"):
        Partners.preset("nope")


# --- pmf helpers -------------------------------------------------------------------------------


@pytest.mark.parametrize("dist,kw", [("poisson", {}), ("deterministic", {}),
                                     ("negative_binomial", {"overdispersion": 2.0}),
                                     ("zero_inflated_poisson", {"f_zero": 0.3})])
def test_offspring_pmf_families_hit_the_mean(dist, kw):
    f = offspring_pmf(dist, 1.7, **kw)
    assert f.sum() == pytest.approx(1.0) and pmf_mean(f) == pytest.approx(1.7, abs=1e-10)


def test_dispersion_and_ratio_formula():
    assert pmf_dispersion(offspring_pmf("poisson", 2.0, n_max=40)) == pytest.approx(1.0, abs=1e-6)
    assert pmf_dispersion(offspring_pmf("deterministic", 2.0)) == pytest.approx(0.5)
    q2 = 0.4
    f = offspring_pmf("poisson", 2 / 1.4, n_max=40)
    assert predict_halfsib_fullsib_ratio([1, q2], f) == pytest.approx(4 * q2 / (1 + q2), rel=1e-5)


def test_tilt_preserves_poisson_family():
    from scipy import stats
    f = stats.poisson.pmf(np.arange(30), 2.0)
    f /= f.sum()
    g = tilt_pmf(f, 3.0)
    ref = stats.poisson.pmf(np.arange(30), 3.0)
    assert np.allclose(g, ref / ref.sum(), atol=1e-6)
    with pytest.raises(ValueError):
        tilt_pmf([0.5, 0.5], 1.5)


# --- allocation ----------------------------------------------------------------------------------


def test_equal_gives_two_each_under_monogamy():
    counts, info = Offspring.equal().allocate(1000, np.ones(500), np.random.default_rng(0))
    assert np.all(counts == 2) and info["n_repaired"] == 0


def test_equal_is_within_one_of_expected():
    counts, _ = Offspring.equal().allocate(1000, np.ones(700), np.random.default_rng(0))
    assert counts.sum() == 1000 and set(np.unique(counts)) <= {1, 2}
    w = np.linspace(1, 3, 400)
    counts, _ = Offspring.equal().allocate(1000, w, np.random.default_rng(1))
    expected = 1000 * w / w.sum()
    assert counts.sum() == 1000 and np.all(np.abs(counts - expected) < 1)


@pytest.mark.parametrize("model", [Offspring.equal(), Offspring.poisson(),
                                   Offspring.pmf(offspring_pmf("negative_binomial", 2.0)),
                                   Offspring.pmf(offspring_pmf("negative_binomial", 2.0),
                                                 retarget=False),
                                   Offspring.preset("uk_1970")])
@pytest.mark.parametrize("U", [1, 7, 300, 650])
def test_every_model_hits_the_exact_total(model, U):
    for seed in range(3):
        counts, info = model.allocate(600, np.ones(U), np.random.default_rng(seed))
        assert counts.dtype == np.int32 and counts.shape == (U,)
        assert counts.sum() == 600 and counts.min() >= 0


def test_pmf_retarget_keeps_shape_and_cuts_the_repair():
    f = offspring_pmf("poisson", 2.0, n_max=30)
    N, U = 20_000, 8_000  # N/U = 2.5, f has mean 2
    _, a = Offspring.pmf(f, retarget=True).allocate(N, np.ones(U), np.random.default_rng(0))
    _, b = Offspring.pmf(f, retarget=False).allocate(N, np.ones(U), np.random.default_rng(0))
    assert a["mean_target"] == pytest.approx(2.5) and b["mean_target"] == pytest.approx(2.0)
    assert a["n_repaired"] < 400 < b["n_repaired"]  # sd of the total is ~sqrt(2.5 U) = 141
    assert a["tv_distortion"] < 0.02 < b["tv_distortion"]


def test_pmf_counts_follow_f():
    f = Offspring.preset("uk_1970").f
    U = 60_000
    N = int(round(U * pmf_mean(f)))
    counts, info = Offspring.preset("uk_1970").allocate(N, np.ones(U), np.random.default_rng(3))
    freq = np.bincount(counts, minlength=f.size)[: f.size] / U
    assert np.allclose(freq, f, atol=0.01)
    assert info["tv_distortion"] < 0.01


@pytest.mark.parametrize("model", [Offspring.equal(), Offspring.poisson(),
                                   Offspring.pmf(offspring_pmf("poisson", 2.0, n_max=30))])
def test_weights_act_on_the_expected_count(model):
    """Fertility enters before the draw: counts scale with the weight in every model."""
    U = 20_000
    w = np.where(np.arange(U) % 2 == 0, 1.0, 2.0)
    counts, _ = model.allocate(2 * U, w, np.random.default_rng(5))
    lo, hi = counts[w == 1].mean(), counts[w == 2].mean()
    assert lo == pytest.approx(4 / 3, abs=0.05) and hi == pytest.approx(8 / 3, abs=0.05)


def test_allocate_rejects_bad_input():
    with pytest.raises(ValueError):
        Offspring.equal().allocate(10, np.zeros(0), np.random.default_rng(0))
    with pytest.raises(ValueError):
        Offspring.equal().allocate(10, -np.ones(3), np.random.default_rng(0))
    counts, _ = Offspring.equal().allocate(0, np.zeros(0), np.random.default_rng(0))
    assert counts.size == 0


# --- specs -------------------------------------------------------------------------------------


def test_offspring_specs_round_trip():
    for spec in (Offspring.equal(), Offspring.poisson(fertility=("edu", 0.3)),
                 Offspring.pmf([0.25, 0.5, 0.25], retarget=False), Offspring.preset("uk_1970"),
                 Offspring.preset("uk_1970", fertility=("edu.additive", -0.2))):
        d = json.loads(json.dumps(spec.to_dict()))
        assert Offspring.from_dict(d) == spec
    assert isinstance(Offspring.from_dict({"kind": "equal"}), EqualOffspring)
    assert isinstance(Offspring.poisson(), PoissonOffspring)
    assert isinstance(Offspring.pmf([0.5, 0.5]), PmfOffspring)


@pytest.mark.parametrize("bad", [dict(f=[0.5, 0.6]), dict(f=[-0.1, 1.1]), dict(f=[1.0]),
                                 dict(f=[1.0, 0.0])])
def test_pmf_validation(bad):
    with pytest.raises(SpecError):
        PmfOffspring(**bad)


def test_fertility_validation():
    with pytest.raises(SpecError):
        Offspring.equal(fertility=("a.b.c", 1.0))
    with pytest.raises(SpecError):
        Offspring.equal(fertility=("edu", float("nan")))


def test_uk_offspring_preset_matches_the_notebook():
    # the alpha notebook's printed table (fit_uk_mating.ipynb, "RECOMMENDED PARAMETERS") is the
    # revision-1 table; revision 2 splits children over 3+ pairs uniformly (audit batch 5 #20)
    f1 = np.asarray(presets.offspring_preset("uk_1970", 1))
    assert np.allclose(f1[:8], [0.2089, 0.2788, 0.2904, 0.1401, 0.0498, 0.0194, 0.0076, 0.0031],
                       atol=5e-5)
    assert pmf_dispersion(f1) == pytest.approx(1.0505, abs=1e-4)
    f = Offspring.preset("uk_1970").f
    assert np.max(np.abs(f - f1)) < 2e-4
    assert pmf_mean(f) == pytest.approx(2 / Partners.preset("uk_1970").kappa, abs=1e-10)
    assert pmf_dispersion(f) == pytest.approx(1.0503, abs=1e-4)


@pytest.mark.slow
def test_uk_offspring_preset_is_reproduced_by_its_derivation():
    f = presets.derive_uk_1970_offspring_pmf()
    assert np.allclose(f, presets.UK_1970_OFFSPRING_PMF, rtol=0, atol=1e-12)
    f1 = presets.derive_uk_1970_offspring_pmf(revision=1)
    assert np.allclose(f1, presets.UK_1970_OFFSPRING_PMF_REV1, rtol=0, atol=1e-12)
