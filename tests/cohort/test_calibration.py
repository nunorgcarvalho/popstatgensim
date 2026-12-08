"""UK Biobank-like recipe, version 2, and the calibration framework (cohort/calibration.py)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import SamplingDesign, family_structure, sample_cohort
from popstatgensim.cohort.calibration import (UKB_FACTS, UKB_TARGETS, calibrate_design,
                                              cohort_stats, population_stats, target_table)
from popstatgensim.cohort.family_structure import UKB_FAMILY_COUNTS
from popstatgensim.cohort.sampling import _year_weights
from popstatgensim.cohort.ukb_like import (DEFAULT_VERSION, UKB_LIKE, UKB_LIKE_V2,
                                           ukb_like_birth_years, ukb_like_mating,
                                           ukb_like_population, ukb_like_recipe)
from popstatgensim.mating import presets as P
from popstatgensim.mating.offspring import pmf_mean


@pytest.fixture(scope="module")
def pop2():
    return ukb_like_population(300, genome=psg.GenomeMap.human_like(200), seed=4, version=2,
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


# --- versions ------------------------------------------------------------------------------

def test_version_2_is_the_default_and_version_1_stays_available():
    assert DEFAULT_VERSION == 2
    assert ukb_like_recipe() is UKB_LIKE_V2 and ukb_like_recipe(1) is UKB_LIKE
    assert UKB_LIKE["partners"] == "uk_1970" and UKB_LIKE["design"] == "ukb_like_families"
    assert UKB_LIKE_V2["design"] == "ukb_like_families_v2"
    assert SamplingDesign.ukb_like_families() == SamplingDesign(
        name="ukb_like_families", birth_window=(1937, 1970), fraction=0.026, enrich=0.015,
        enrich_mates=0.32)
    # the unversioned helpers give version 2; version 1's are unchanged
    assert ukb_like_mating().partners.q == ukb_like_mating(version=2).partners.q
    assert ukb_like_birth_years() == ukb_like_birth_years(version=2)
    m = ukb_like_mating(version=1)
    assert m.partners.q == (1.0, 0.1630, 0.0323, 0.0095)
    with pytest.raises(ValueError):
        ukb_like_mating(version=1, mpf_scale=0.5)
    with pytest.raises(ValueError):
        ukb_like_recipe(9)


def test_version_2_mating():
    m = ukb_like_mating(version=2)
    assert m.partners.q == P.ukb_parents_q(UKB_LIKE_V2["mpf_scale"])
    assert pmf_mean(m.offspring.f) == pytest.approx(2.0 / m.partners.kappa)
    m0 = ukb_like_mating(version=2, mpf_scale=0.0)
    assert m0.partners.q == (1.0,)


# --- age-specific participation ------------------------------------------------------------

def test_year_weights_reach_the_target_distribution():
    rng = np.random.default_rng(1)
    yob = np.floor(rng.uniform(1937, 1971, 200_000))
    qs = UKB_FACTS["birth_year_deciles"]
    w = _year_weights(yob, qs)
    assert w.mean() == pytest.approx(1.0)
    pick = yob[rng.random(yob.size) < 0.2 * w]
    dec = np.percentile(pick, np.arange(10, 100, 10))
    np.testing.assert_allclose(dec, qs[1:-1], atol=1.01)


def test_year_quantiles_design(pop2):
    d = SamplingDesign.preset("ukb_like_families_v2")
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
    s = 1e4 / UKB_FAMILY_COUNTS["n"]
    assert UKB_TARGETS["FS"] == pytest.approx(22_616 * s)
    assert UKB_TARGETS["deg2+3"] == pytest.approx((11_081 + 66_798) * s)
    assert UKB_TARGETS["two_parent_ratio"] == pytest.approx(1060 / 4120)
    assert UKB_FACTS["full_sibs_reported"] == pytest.approx(2.234, abs=1e-3)


def test_cohort_and_population_stats(pop2):
    sc = sample_cohort(pop2, SamplingDesign.preset("ukb_like_families_v2"), seed=1)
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
    tab = target_table([st, st], names=["FS", "PO"])
    assert "| FS |" in tab and "+-" in tab


def test_calibrate_design_moves_toward_targets(pop2):
    d = SamplingDesign.preset("ukb_like_families_v2", fraction=0.01, uniforms="per_person")
    with pytest.raises(ValueError, match="per_person"):
        calibrate_design(pop2, d.replace(uniforms="at_risk"), {"fraction": "deg2+3"},
                         targets={"deg2+3": 1.0}, seeds=(1,), iters=1, log=None)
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
    m = ukb_like_mating(version=2)
    assert m.partners.q == P.UKB_PARENTS_Q
