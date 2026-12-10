"""UK Biobank-like recipe, version 3: twins, the map with its dispersal kernel, recruitment by
distance to the assessment centers (`UKBLikeDesign`) and the geography statistics."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import Ascertainment, family_structure, sample_cohort
from popstatgensim.cohort.calibration import (UKB_GEO_TARGETS, calibrate_design, cohort_stats,
                                              geography_stats)
from popstatgensim.cohort.ukb_like import (UKB_CENTER_PARTICIPANTS, UKB_CENTERS, UKB_LIKE_V3,
                                           UKB_REACH_KM, UKBLikeDesign, ukb_like_centers,
                                           ukb_like_design, ukb_like_mating,
                                           ukb_like_population, ukb_like_recipe,
                                           ukb_like_structure)


@pytest.fixture(scope="module")
def pop3():
    return ukb_like_population(300, genome=psg.GenomeMap.human_like(100), seed=5, version=3,
                               generations=6)


def test_recipe_and_design():
    assert ukb_like_recipe(3) is UKB_LIKE_V3
    assert list(UKB_CENTERS) == list(UKB_CENTER_PARTICIPANTS) and len(UKB_CENTERS) == 22
    m = ukb_like_mating(version=3)
    assert m.twins is not None and m.twins.mz == UKB_LIKE_V3["twins"]["mz"]
    assert ukb_like_mating(version=2).twins is None
    from popstatgensim.mating.presets import ukb_parents_q
    assert m.partners.q == ukb_parents_q(UKB_LIKE_V3["mpf_scale"])
    S = ukb_like_structure(240_000)
    assert S.n == 240_000 and min(S.sizes) >= UKB_LIKE_V3["map"]["min_size"]
    assert S.dispersal.scale == UKB_LIKE_V3["dispersal"]["scale"] and S.dispersal.balance
    assert S.family_moves.balance
    # Great Britain on the National Grid, beyond the old rectangle (Cornwall, north of Dundee),
    # and London the largest cell
    assert S.coords[:, 0].min() < 200 and S.coords[:, 1].max() > 720
    big = S.coords[int(np.argmax(S.sizes))]
    assert 500 < big[0] < 560 and 160 < big[1] < 200
    d = ukb_like_design(3)
    assert isinstance(d, UKBLikeDesign) and d.reach_km == UKB_REACH_KM
    assert sum(d.center_shares.values()) == pytest.approx(1.0)
    assert UKBLikeDesign.from_dict(d.to_dict()) == d
    a = d.to_ascertainment()
    assert [s.name for s in a.stages] == ["eligible", "reach", "base", "relatives", "mates"]
    assert a.sample == ("base", "relatives", "mates") and "center" in a.places
    assert Ascertainment.from_dict(a.to_dict()).digest() == a.digest()
    assert not a.stage("base").shared
    sh = d.replace(family_sd=0.8).to_ascertainment().stage("base").shared
    assert sh[0].groupings == ("center", "nuclear_family") and sh[0].sd == 0.8
    with pytest.raises(ValueError):
        UKBLikeDesign(enrich_twins=1.5)
    with pytest.raises(ValueError):
        UKBLikeDesign(center_shares={"Atlantis": 1.0})


def test_population_has_twins_and_homes(pop3):
    ind = pop3.individuals
    co = np.asarray(ind.attrs["co_twin"])
    assert (co >= 0).any()
    assert "home_deme" in ind.attrs
    assert pop3.structure.n_demes == len(ukb_like_structure(pop3.structure.n).sizes)


def _feasible(pop, d, margin=0.5, cap=0.15):
    """A base rate the per-center match can meet on this small population: ``margin`` times the
    largest (each center's people reached over its target share), at most ``cap``."""
    ind = pop.individuals
    yb = np.floor(np.asarray(ind.attrs["birth_year"]))
    elig = np.flatnonzero((yb >= d.birth_window[0]) & (yb <= d.birth_window[1]))
    code, dist = ukb_like_centers(pop, elig, d)
    have = np.bincount(np.asarray(code)[dist <= d.reach_km].astype(int), minlength=22)
    t = np.array(list(d.center_shares.values()))
    return d.replace(fraction=float(min(cap, margin * np.min(have / (t * have.sum())))))


def test_cohort_is_within_reach_and_matches_center_shares(pop3):
    d = _feasible(pop3, ukb_like_design(3))
    sc = sample_cohort(pop3, d, seed=1)
    idx = sc.cohort.idx
    code, dist = ukb_like_centers(pop3, idx, d)
    assert (dist <= UKB_REACH_KM + 1e-9).all()
    yb = np.floor(np.asarray(pop3.individuals.attrs["birth_year"])[idx])
    assert ((yb >= 1937) & (yb <= 1970)).all()
    # the base draw follows the center shares (within twice the multinomial noise of its size)
    base = idx[~sc.enriched]
    cb, _ = ukb_like_centers(pop3, base, d)
    share = np.bincount(cb.astype(int), minlength=22) / base.size
    target = np.array(list(d.center_shares.values()))
    assert np.abs(share - target).sum() < 2 * np.sqrt(target * (1 - target) / base.size).sum()
    sex = np.asarray(pop3.individuals.sex)[base]
    assert 0.45 < np.mean(sex == 0) < 0.65


def test_geography_stats(pop3):
    d = _feasible(pop3, ukb_like_design(3))
    sc = sample_cohort(pop3, d, seed=2)
    fs = family_structure(sc.cohort, classify="pedigree")
    assert fs.pair_index is not None and "pair_index" not in fs.to_dict()
    g = geography_stats(sc.cohort, fs, d.places)
    assert sum(v for k, v in g.items() if k.startswith("center_share_")) == pytest.approx(1.0)
    assert g["relatives_0"] + g["relatives_1"] + g["relatives_2+"] == pytest.approx(1.0)
    assert g["related_per_pair"] > 0
    for c in ("FS", "random"):
        tot = sum(g[f"birth_dist_{c}_{b}"] for b in ("le20", "le50", "le100", "gt100"))
        assert tot == pytest.approx(1.0)
    # relatives share a center far more often than two participants at random
    assert g["same_center_FS"] > 2 * g["same_center_random"]
    for k, v in g.items():
        assert 0.0 <= v <= 1.0 or k == "related_per_pair"
    assert set(UKB_GEO_TARGETS) >= {k for k in g if not k.startswith("related_share_")}


def test_calibrate_a_v3_knob_on_a_geography_statistic(pop3):
    d = _feasible(pop3, ukb_like_design(3), cap=0.1)
    places = d.places
    extra = lambda sc, fs: geography_stats(sc.cohort, fs, places)  # noqa: E731
    st0 = cohort_stats(family_structure(sample_cohort(pop3, d, seed=1).cohort,
                                        classify="pedigree"))
    res = calibrate_design(pop3, d, {"fraction": "deg2+3"}, targets={"deg2+3": 0.5 * st0["deg2+3"]},
                           seeds=(1,), iters=2, extra_stats=extra, log=None)
    assert res.x["fraction"] < d.fraction
    assert isinstance(res.design, UKBLikeDesign)
    assert "same_center_random" in res.stats


def test_density_map_structure():
    from popstatgensim.cohort.ukb_like import UNIFORM_MAP, founder_deme_map

    S = ukb_like_structure(200_000, map={"density": "gb_1975_20km", "min_size": 20})
    assert S.n == 200_000 and min(S.sizes) >= 20
    w = np.asarray(S.sizes, float)
    np.testing.assert_allclose(founder_deme_map(S)[0], w / w.sum())
    U = ukb_like_structure(24_000, map=UNIFORM_MAP)
    assert U.coords[:, 0].min() == 210.0 and U.coords[:, 1].max() == 710.0
    assert U.n_demes == 600 and max(U.sizes) - min(U.sizes) <= 1
