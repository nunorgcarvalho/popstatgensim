"""The UK Biobank-like profiles' parts (mating, design) and the calibration framework
(cohort/calibration.py, the target sets and registered statistics)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import SamplingDesign, family_structure, sample_cohort
from popstatgensim import profiles
from popstatgensim.cohort.calibration import (calibrate_design, cohort_composition,
                                              cohort_stats, population_stats, target_table,
                                              target_values)
from popstatgensim.cohort.family_structure import UKB_FAMILY_COUNTS
from popstatgensim.cohort.sampling import _year_weights
from popstatgensim.mating import presets as P
from popstatgensim.mating.offspring import pmf_mean

from helpers.ukb import ukb_population, ukb_sampling_design

V2 = ukb_sampling_design(2)


@pytest.fixture(scope="module")
def pop2():
    return ukb_population(300, genome=psg.GenomeMap.human_like(200), seed=4, version=2,
                          generations=7)


# --- mating presets for the participants' parents ------------------------------------------

def test_parity_pmf_matches_ons_classes_and_mean():
    pct, cfs = P.ONS_FAMILY_SIZE[1935]
    f = P.parity_pmf(pct, cfs)
    assert f.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(f[:4], np.array(pct[:4]) / sum(pct), atol=1e-3)
    assert f[4:].sum() == pytest.approx(pct[4] / sum(pct), abs=1e-3)
    assert pmf_mean(f) == pytest.approx(cfs, abs=0.01)   # tail truncated at 15
    with pytest.raises(ValueError):
        P.parity_pmf((10, 10, 40, 30, 10), 1.5)


def test_ukb_parents_parity_is_an_average_of_the_cohorts():
    f = P.ukb_parents_parity()
    m = pmf_mean(f)
    cfs = [v[1] for v in P.ONS_FAMILY_SIZE.values()]
    assert min(cfs) <= m <= max(cfs)
    assert 0.06 < f[5:].sum() < 0.12     # the mothers' cohorts had large families


def test_allocate_parity_reproduces_the_uk_1970_table():
    f = P.allocate_parity(P.parity_pmf((18, 17, 37, 18, 10), 1.91, 12), P.UK_1970_Q)
    from popstatgensim.mating.offspring import tilt_pmf
    f = tilt_pmf(f, 2.0 / sum(P.UK_1970_Q))
    np.testing.assert_allclose(f[:8], P.UK_1970_OFFSPRING_PMF[:8], atol=2e-3)


def test_ukb_parents_q_and_pmf():
    assert P.ukb_parents_q(0.0) == (1.0, 0.0, 0.0, 0.0)
    q = P.ukb_parents_q(0.5)
    assert q[1] == pytest.approx(0.5 * P.UK_1970_Q[1])
    with pytest.raises(ValueError):
        P.ukb_parents_q(-0.1)
    f = P.derive_ukb_parents_offspring_pmf(q, n_women=50_000)
    assert pmf_mean(f) == pytest.approx(2.0 / sum(q))


# --- versions (the profiles of the UK Biobank-like cohort) ---------------------------------

def _family(v):
    return profiles.population(f"uk_1900_1970@{v}").family


def test_version_7_is_the_default_and_versions_1_2_stay_available():
    assert profiles.simulation("ukb_like").ref.version == 7
    assert profiles.population("uk_1900_1970").ref.version == 7
    assert profiles.ascertainment("ukb_like").ref.version == 5
    f1 = _family(1)
    assert f1.partners == "uk_1970" and f1.mpf_scale is None
    assert ukb_sampling_design(1) == SamplingDesign(
        name="window", birth_window=(1937, 1970), fraction=0.026, enrich=0.015,
        enrich_mates=0.32)
    assert profiles.simulation("ukb_like@1").cohort_yield == 0.040
    m = f1.mating()
    assert m.partners.q == (1.0, 0.1630, 0.0323, 0.0095) and m.twins is None
    with pytest.raises(profiles.ProfileError, match="mpf_scale"):
        profiles.population("uk_1900_1970@1", mpf_scale=0.5)
    with pytest.raises(profiles.ProfileError):
        profiles.simulation("ukb_like@9")


def test_version_2_mating():
    m = _family(2).mating()
    assert m.partners.q == P.ukb_parents_q(_family(2).mpf_scale)
    assert pmf_mean(m.offspring.f) == pytest.approx(2.0 / m.partners.kappa)
    m0 = profiles.population("uk_1900_1970@2", mpf_scale=0.0).family.mating()
    assert m0.partners.q == (1.0,)


# --- age-specific participation ------------------------------------------------------------

def test_year_weights_reach_the_target_distribution():
    rng = np.random.default_rng(1)
    yob = np.floor(rng.uniform(1937, 1971, 200_000))
    qs = profiles.targets("ukb_facts@1")["birth_year_deciles"].value
    w = _year_weights(yob, qs)
    assert w.mean() == pytest.approx(1.0)
    pick = yob[rng.random(yob.size) < 0.2 * w]
    dec = np.percentile(pick, np.arange(10, 100, 10))
    np.testing.assert_allclose(dec, qs[1:-1], atol=1.01)


def test_year_quantiles_design(pop2):
    d = V2
    assert d.year_quantiles[0] == 1937
    sc = sample_cohort(pop2, d, seed=2)
    flat = sample_cohort(pop2, d.replace(year_quantiles=None), seed=2)
    yb = np.floor(sc.cohort.attr("birth_year"))
    yf = np.floor(flat.cohort.attr("birth_year"))
    assert yb.min() >= 1937 and yb.max() <= 1970
    assert np.median(yb) < np.median(yf)          # older participants weighted up
    with pytest.raises(ValueError):
        SamplingDesign(year_quantiles=(1950, 1940))
    exact = sample_cohort(pop2, d.replace(n=50, fraction=0.0), seed=3)
    assert exact.cohort.n >= 50


# --- statistics and the fit loop -----------------------------------------------------------

def test_targets_match_the_counts():
    """The target sets hold UK Biobank's aggregate counts as rates (checked against the raw
    table of `family_structure`)."""
    s = 1e4 / UKB_FAMILY_COUNTS["n"]
    t = target_values("targets:ukb_family_counts@1")
    assert t["FS"] == pytest.approx(22_616 * s)
    assert t["deg2+3"] == pytest.approx((11_081 + 66_798) * s)
    assert t["two_parent_ratio"] == pytest.approx(1060 / 4120)
    for k, v in t.items():
        assert profiles.targets("ukb_family_counts@1")[k].statistic == "cohort_stats"
    facts = target_values(["targets:ukb_facts@1", profiles.targets("ukb_geo@1")])
    assert facts["full_sibs_reported"] == pytest.approx(2.234, abs=1e-3)
    assert facts["same_center_PO"] == 0.836
    assert facts["center_share_Leeds"] == pytest.approx(44_148 / 501_939)


def test_cohort_and_population_stats(pop2):
    sc = sample_cohort(pop2, V2, seed=1)
    fs = family_structure(sc.cohort)
    st = cohort_stats(fs)
    assert st["n"] == fs.n
    assert st["FS"] == pytest.approx(fs.pairs["FS"] * 1e4 / fs.n)
    assert st["deg2+3"] == pytest.approx(st["deg2"] + st["deg3"])
    ps = population_stats(pop2)
    assert ps["n_born_in_window"] > 0
    assert 1.0 < ps["full_sibs"] < 4.0
    assert 0.0 <= ps["parents_mpf"] < 0.2
    assert 20 < ps["mother_age"][0] < 35
    tab = target_table([st, st], "targets:ukb_family_counts@1", names=["FS", "PO"])
    assert "| FS |" in tab and "+-" in tab
    # through the target sets: the registered statistics on a sampled cohort
    T = profiles.targets("ukb_family_counts@1")
    got = T.evaluate(sc, options={"cohort_stats": {"classify": fs.classify}})
    assert got["FS"] == pytest.approx(st["FS"])
    F = profiles.targets("ukb_facts@1")
    facts = F.evaluate(sc)
    assert facts["full_sibs_reported"] == pytest.approx(ps["full_sibs"])
    assert facts["multiple_birth_share"] == 0.0           # version 2 has no twins
    comp = cohort_composition(sc)
    assert len(comp["birth_year_deciles"]) == 11 and 0 < comp["female_share"] < 1
    assert {r["target"] for r in F.compare(facts)} == set(facts)


def test_calibrate_design_moves_toward_targets(pop2):
    d = V2.replace(fraction=0.01)
    st0 = cohort_stats(family_structure(sample_cohort(pop2, d, seed=1).cohort,
                                        classify="pedigree"))
    # a target twice the starting rate: the fit must raise the fraction
    tgt = {"deg2+3": 2 * st0["deg2+3"]}
    res = calibrate_design(pop2, d, {"fraction": "deg2+3"}, targets=tgt, seeds=(1,), iters=3,
                           log=None)
    assert res.x["fraction"] > 0.01
    assert res.design.fraction == res.x["fraction"]
    assert len(res.history) == 4


def test_ukb_parents_presets_are_the_derivation():
    from popstatgensim.mating import Offspring, Partners
    assert Partners.preset("ukb_parents").q == P.ukb_parents_q(P.UKB_PARENTS_MPF_SCALE)
    np.testing.assert_allclose(P.derive_ukb_parents_offspring_pmf(P.UKB_PARENTS_Q),
                               Offspring.preset("ukb_parents").f, rtol=1e-12)
    m = _family(2).mating()
    assert m.partners.q == P.UKB_PARENTS_Q


def test_evaluate_averages_a_statistic_over_the_seeds_where_it_is_defined(monkeypatch):
    """Audit batch 5, #24: a statistic NaN in some seeds is averaged over the others (it was
    divided by the cohort sizes of every seed, biased toward 0)."""
    from popstatgensim.cohort import calibration as C

    vals = {1: float("nan"), 2: 0.5}

    class _SC:
        def __init__(self, seed):
            self.seed, self.result, self.cohort = seed, None, seed

    monkeypatch.setattr(C, "sample_cohort", lambda pop, d, seed: _SC(seed))
    monkeypatch.setattr(C, "require_per_person", lambda res, what: None)
    monkeypatch.setattr(C, "family_structure", lambda c, **kw: c)
    monkeypatch.setattr(C, "cohort_stats", lambda seed: {"n": 100, "x": vals[seed], "y": 1.0 * seed})
    out = C._evaluate(None, V2, {}, (1, 2), "pedigree", None)
    assert out["x"] == pytest.approx(0.5)
    assert out["y"] == pytest.approx(1.5)
    assert out["n"] == 100


def test_jacobian_steps_backward_at_the_upper_bound(monkeypatch):
    """Audit batch 5, #25: the finite-difference step stays inside the bounds (a forward step
    from the upper bound made an invalid design)."""
    from popstatgensim.cohort import calibration as C

    seen = []

    def fake(pop, design, x, seeds, classify, base_generation, extra_stats=None):
        design.replace(**x)                          # validates the knobs, as the real one does
        seen.append(dict(x))
        return {"deg2+3": 1.0 + x["fraction"], "n": 100}

    monkeypatch.setattr(C, "_evaluate", fake)
    d = V2.replace(fraction=1.0)
    C.calibrate_design(None, d, {"fraction": "deg2+3"}, targets={"deg2+3": 1.5}, seeds=(1,),
                       iters=1, log=None)
    assert all(0.0 < s["fraction"] <= 1.0 for s in seen)
