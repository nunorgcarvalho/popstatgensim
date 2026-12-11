"""The UK Biobank-like profiles (profiles/families/ukb_like.py, data/*/ukb_like, uk_1900_1970):
the versions and their release, version 3's population (twins, the map with its kernels, the
later move) and recruitment by distance to the assessment centers, and the geography
statistics."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import profiles
from popstatgensim.cohort import Ascertainment, family_structure, sample_cohort
from popstatgensim.cohort.calibration import calibrate_design, cohort_stats, geography_stats
from popstatgensim.profiles.families.ukb_like import (UNIFORM_MAP, UKBCenters,
                                                      founder_deme_map)

from helpers.ukb import ukb_population

D3 = profiles.ascertainment("ukb_like@3").family


@pytest.fixture(scope="module")
def pop3():
    return ukb_population(300, genome=psg.GenomeMap.human_like(100), seed=5, version=3,
                          generations=6)


def test_versions_are_released_with_their_parts():
    for v in (1, 2, 3, 4, 5):
        sim = profiles.simulation(f"ukb_like@{v}")
        assert sim.status == "released" and not sim.problems()
        assert str(sim.population_profile.ref) == f"population:uk_1900_1970@{v}"
        assert str(sim.ascertainment_profile.ref) == f"ascertainment:ukb_like@{v}"
        assert sim.ascertainment_profile.fitted_on == sim.population_profile.ref
        assert sim.check().ok
    assert [profiles.simulation(f"ukb_like@{v}").cohort_yield for v in (1, 2, 3, 4, 5)] == \
        [0.040, 0.0365, 0.0272, 0.0272, 0.0272]
    assert profiles.simulation("ukb_like").ref.version == 5
    # a released version is frozen: an override makes a modified profile, recorded as such
    mod = profiles.population("uk_1900_1970@3", mpf_scale=0.25)
    assert mod.label.endswith("+mods") and mod.overrides == {"mpf_scale": 0.25}


def test_population_and_design_of_version_3():
    fam = profiles.population("uk_1900_1970@3").family
    m = fam.mating()
    assert m.twins is not None and m.twins.mz == 0.0063
    assert profiles.population("uk_1900_1970@2").family.mating().twins is None
    from popstatgensim.mating.presets import ukb_parents_q
    assert m.partners.q == ukb_parents_q(fam.mpf_scale)
    S = fam.structure(240_000)
    assert S.n == 240_000 and min(S.sizes) >= fam.min_size
    assert S.dispersal.scale == fam.dispersal["scale"] and S.dispersal.balance
    assert S.family_moves.balance
    assert S.later_move.prob == fam.later_move["prob"] and S.later_move.mean == 80.0
    # Great Britain on the National Grid, beyond the old rectangle (Cornwall, north of Dundee),
    # and London the largest cell
    assert S.coords[:, 0].min() < 200 and S.coords[:, 1].max() > 720
    big = S.coords[int(np.argmax(S.sizes))]
    assert 500 < big[0] < 560 and 160 < big[1] < 200
    d = D3
    assert len(d.centers) == 22 and list(d.centers) == list(d.center_participants)
    assert d.reach_km == 40.2 and d.at == "residence"
    assert sum(d.center_shares.values()) == pytest.approx(1.0)
    assert UKBCenters.from_dict(d.to_dict()) == d
    a = profiles.ascertainment("ukb_like@3").design()
    assert a == d.to_ascertainment()
    assert [s.name for s in a.stages] == ["eligible", "reach", "base", "relatives", "mates"]
    assert a.sample == ("base", "relatives", "mates") and a.places["center"].at == "residence"
    assert Ascertainment.from_dict(a.to_dict()).digest() == a.digest()
    assert not a.stage("base").shared
    sh = d.replace(family_sd=0.8).to_ascertainment().stage("base").shared
    assert sh[0].groupings == ("center", "nuclear_family") and sh[0].sd == 0.8
    with pytest.raises(ValueError):
        d.replace(enrich_twins=1.5)
    with pytest.raises(ValueError):
        d.replace(center_participants={"Atlantis": 1})
    # the later move is the population's: the design has no move knob
    assert "move" not in d.to_dict() and "move_scale" not in d.to_dict()


def test_population_has_twins_homes_and_residences(pop3):
    ind = pop3.individuals
    co = np.asarray(ind.attrs["co_twin"])
    assert (co >= 0).any()
    assert "home_deme" in ind.attrs
    fam = profiles.population("uk_1900_1970@3").family
    assert pop3.structure.n_demes == len(fam.structure(pop3.structure.n).sizes)
    ids = np.arange(ind.n)
    home, res = pop3.positions(ids, at="home"), pop3.positions(ids, at="residence")
    ok = np.isfinite(home).all(axis=1)
    moved = np.mean((home[ok] != res[ok]).any(axis=1))
    assert moved == pytest.approx(fam.later_move["prob"], abs=0.01)
    rec = profiles.build_record(pop3)
    assert rec["profile"] == "simulation:ukb_like@3+mods"   # fewer generations
    assert profiles.observe(pop3)["positions"]["at"] == ["birth", "home", "residence"]


def _feasible(pop, d, margin=0.5, cap=0.15):
    """A base rate the per-center match can meet on this small population: ``margin`` times the
    largest (each center's people reached over its target share), at most ``cap``."""
    ind = pop.individuals
    yb = np.floor(np.asarray(ind.attrs["birth_year"]))
    elig = np.flatnonzero((yb >= d.birth_window[0]) & (yb <= d.birth_window[1]))
    code, dist = d.centers_of(pop, elig)
    have = np.bincount(np.asarray(code)[dist <= d.reach_km].astype(int), minlength=22)
    t = np.array(list(d.center_shares.values()))
    return d.replace(fraction=float(min(cap, margin * np.min(have / (t * have.sum())))))


def test_cohort_is_within_reach_and_matches_center_shares(pop3):
    d = _feasible(pop3, D3)
    sc = sample_cohort(pop3, d, seed=1)
    idx = sc.cohort.idx
    code, dist = d.centers_of(pop3, idx)
    assert (dist <= d.reach_km + 1e-9).all()
    yb = np.floor(np.asarray(pop3.individuals.attrs["birth_year"])[idx])
    assert ((yb >= 1937) & (yb <= 1970)).all()
    # the base draw follows the center shares (within twice the multinomial noise of its size)
    base = idx[~sc.enriched]
    cb, _ = d.centers_of(pop3, base)
    share = np.bincount(cb.astype(int), minlength=22) / base.size
    target = np.array(list(d.center_shares.values()))
    assert np.abs(share - target).sum() < 2 * np.sqrt(target * (1 - target) / base.size).sum()
    sex = np.asarray(pop3.individuals.sex)[base]
    assert 0.45 < np.mean(sex == 0) < 0.65


def test_geography_stats(pop3):
    d = _feasible(pop3, D3)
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
    geo = {t.name for t in profiles.targets("ukb_geo@1")}
    assert geo >= {k for k in g if not k.startswith("related_share_")}
    # the registered statistic reads the design's places from the sampled cohort
    got = profiles.targets("ukb_geo@1").evaluate(
        sc, options={"geography_stats": {"classify": "pedigree"}})
    assert got["same_center_FS"] == pytest.approx(g["same_center_FS"])


def test_calibrate_a_v3_knob_on_a_geography_statistic(pop3):
    d = _feasible(pop3, D3, margin=0.4, cap=0.1)   # room for the Jacobian's larger step
    places = d.places
    extra = lambda sc, fs: geography_stats(sc.cohort, fs, places)  # noqa: E731
    st0 = cohort_stats(family_structure(sample_cohort(pop3, d, seed=1).cohort,
                                        classify="pedigree"))
    res = calibrate_design(pop3, d, {"fraction": "deg2+3"},
                           targets={"deg2+3": 0.3 * st0["deg2+3"]},
                           seeds=(1,), iters=2, extra_stats=extra, log=None)
    assert res.x["fraction"] < d.fraction
    assert isinstance(res.design, UKBCenters)
    assert "same_center_random" in res.stats


def test_density_map_and_the_null_map():
    fam = profiles.population("uk_1900_1970@3", min_size=20).family
    S = fam.structure(200_000)
    assert S.n == 200_000 and min(S.sizes) >= 20
    w = np.asarray(S.sizes, float)
    np.testing.assert_allclose(founder_deme_map(S)[0], w / w.sum())
    null = profiles.population("uk_1900_1970@3", density=None, grid=UNIFORM_MAP)
    # density is fixed (an override), grid free (a use parameter)
    assert null.overrides == {"density": None} and null.use == {"grid": UNIFORM_MAP}
    assert null.label.endswith("+mods")
    U = null.family.structure(24_000)
    assert U.coords[:, 0].min() == 210.0 and U.coords[:, 1].max() == 710.0
    assert U.n_demes == 600 and max(U.sizes) - min(U.sizes) <= 1
    assert null.digest != profiles.population("uk_1900_1970@3").digest
    with pytest.raises(profiles.ProfileError, match="not both"):
        profiles.population("uk_1900_1970@3", grid=UNIFORM_MAP)


def test_matched_null_of_version_3(pop3):
    """The matched null (D-0128) of ``ascertainment:ukb_like@3``: the birth window and the size
    of the cohort, nothing else (reach, centers and referral are recruitment)."""
    sc = sample_cohort(pop3, _feasible(pop3, D3), seed=3)
    for null in (profiles.matched_null(profiles.ascertainment("ukb_like@3"), sc),
                 profiles.matched_null(sc)):
        assert null.family.eligible == {"birth_year": [1937.0, 1970.0]}
        assert null.family.n == sc.cohort.n
    nc = null.sample(pop3, seed=4)
    assert nc.cohort.n == sc.cohort.n
    yb = np.floor(nc.cohort.attr("birth_year"))
    assert yb.min() >= 1937 and yb.max() <= 1970
    assert profiles.build_record(nc)["cohort"]["mode"] == "unfitted"


def test_version_4_is_version_3_with_realistic_founders():
    """D-0134, D-0135: realistic founders; the genealogy, recruitment and fit are version 3's."""
    sim4, sim3 = profiles.simulation("ukb_like@4"), profiles.simulation("ukb_like@3")
    assert sim4.status == "released"
    P4, P3 = sim4.population_profile, sim3.population_profile
    assert P4.family.founders == "realistic" and P3.family.founders == "independent"
    assert P4.family.replace(founders="independent") == P3.family
    assert P4.data["founders"].name == "ukb_array"
    assert sim4.ascertainment_profile.family == sim3.ascertainment_profile.family
    assert sim4.ascertainment_profile.fitted_on == P4.ref
    assert sim4.cohort_yield == sim3.cohort_yield
    rec = sim4.fit_record()
    assert rec.profile == sim4.ref and rec.doc["results"][0]["name"] == "v4_equals_v3"
    spec = P4.spec(200_000, seed=1, run=False).to_dict()
    assert spec["founders"]["kind"] == "copying"
    assert list(spec["founders"]["base"]["afs"]) == ["spectrum", "ukb_array"]
    st = profiles.statements(P4)["population"]["founders.independent_alleles"]
    assert st.verdict == "violated"


@pytest.mark.slow
def test_version_4_draws_version_3s_cohort():
    a = profiles.simulation("ukb_like@3").cohort(3000, seed=5,
                                                 genome=psg.GenomeMap.human_like(200))
    b = profiles.simulation("ukb_like@4").cohort(3000, seed=5,
                                                 genome=psg.GenomeMap.human_like(200))
    assert np.array_equal(a.cohort.idx, b.cohort.idx)
    for k in ("mother", "father", "sex"):
        assert np.array_equal(np.asarray(getattr(a.cohort.pop.individuals, k)),
                              np.asarray(getattr(b.cohort.pop.individuals, k)))


def test_version_5_is_version_4_with_crossover_interference():
    """D-0145: gamma-model crossover interference (nu = 4); the genealogy, recruitment and fit
    are version 4's."""
    sim5, sim4 = profiles.simulation("ukb_like@5"), profiles.simulation("ukb_like@4")
    assert sim5.status == "released" and profiles.simulation("ukb_like").ref.version == 5
    P5, P4 = sim5.population_profile, sim4.population_profile
    assert P5.family.interference_nu == 4.0 and P4.family.interference_nu is None
    assert P5.family.replace(interference_nu=None) == P4.family
    assert sim5.ascertainment_profile.family == sim4.ascertainment_profile.family
    assert sim5.ascertainment_profile.fitted_on == P5.ref
    assert sim5.cohort_yield == sim4.cohort_yield
    assert sim5.fit_record().profile == sim5.ref
    spec = P5.spec(200_000, seed=1, run=False).to_dict()
    assert spec["genome"]["interference_nu"] == 4.0
    assert "interference_nu" not in P4.spec(200_000, seed=1, run=False).to_dict()["genome"]
    st = profiles.statements(P5)["population"]["genome.no_interference"]
    assert st.verdict == "violated"
    assert profiles.statements(P4)["population"]["genome.no_interference"].verdict == "holds"
    # a genome slot that sets another nu is refused; the same nu is accepted
    with pytest.raises(ValueError, match="interference_nu"):
        P5.family.build(1000, {"genome": {"kind": "human_like", "n_sites": 100,
                                          "interference_nu": 2.0}}, {})


@pytest.mark.slow
def test_version_5_draws_version_4s_cohort():
    a = profiles.simulation("ukb_like@4").cohort(3000, seed=5,
                                                 genome=psg.GenomeMap.human_like(200))
    b = profiles.simulation("ukb_like@5").cohort(3000, seed=5,
                                                 genome=psg.GenomeMap.human_like(200))
    assert b.cohort.pop.map.interference_nu == 4.0 and a.cohort.pop.map.interference_nu is None
    assert np.array_equal(a.cohort.idx, b.cohort.idx)
    for k in ("mother", "father", "sex"):
        assert np.array_equal(np.asarray(getattr(a.cohort.pop.individuals, k)),
                              np.asarray(getattr(b.cohort.pop.individuals, k)))
