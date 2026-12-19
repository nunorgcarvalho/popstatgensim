"""Birth years drawn during the run (Population(birth_years=...)) and age-matched mating."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.mating import Assortment, Mating, MatingContext
from popstatgensim.core.errors import MissingDataError
from popstatgensim.core.rng import Streams
from popstatgensim.population import BirthYearModel, age_gap_stats
from popstatgensim.population.ages import _lineage

FORWARD = BirthYearModel(method="forward")


def _run(r=0.9, n=2000, generations=6, seed=5, on="age", traits=None, **kw):
    mating = Mating(assortment=None if r is None else Assortment(r=r, on=on))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(20),
                         founders=psg.founders.Independent(n=n), seed=seed, mating=mating,
                         traits=traits, birth_years=kw.pop("birth_years", FORWARD), **kw)
    return pop.run(generations)


def _slope(pop):
    """Gap of child minus parent on the parent's deviation from its generation's mean year."""
    ind = pop.individuals
    year = np.asarray(ind.attrs["birth_year"])
    gen = np.asarray(ind.generation)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    c = np.flatnonzero(mo >= 0)
    ch, par = np.r_[c, c], np.r_[mo[c], fa[c]]
    gmean = np.array([year[gen == g].mean() for g in range(gen.max() + 1)])
    return np.polyfit(year[par] - gmean[gen[par]], year[ch] - year[par], 1)[0]


def _sd_by_generation(pop):
    ind = pop.individuals
    year = np.asarray(ind.attrs["birth_year"])
    gen, sex = np.asarray(ind.generation), np.asarray(ind.sex)
    out = []
    for g in range(gen.max() + 1):
        dev = [year[(gen == g) & (sex == k)] - year[(gen == g) & (sex == k)].mean() for k in (0, 1)]
        out.append(np.concatenate(dev).std())
    return np.array(out)


@pytest.fixture(scope="module")
def matched():
    return _run()


def test_lineage_weight_with_mate_correlation():
    m = FORWARD
    i2, ve = m.sd_interval ** 2, m.sd_spacing ** 2
    s0, V0 = _lineage(m, m.sd_interval, m.sd_spacing)
    assert (s0, V0) == _lineage(m, m.sd_interval, m.sd_spacing, 0.0)
    for r in (0.3, 0.6, 0.9):
        s, V = _lineage(m, m.sd_interval, m.sd_spacing, r)
        k = 1 + r
        assert V == pytest.approx(2 * s * s * k * V + ve)            # stationary
        assert 2 * V * (1 - s * k) == pytest.approx(i2 + ve)         # gap spread holds
        assert 2 * s * s * k < 1
    slopes = [_lineage(m, m.sd_interval, m.sd_spacing, r)[0] * (1 + r) - 1 for r in (0, .5, .9, .99)]
    assert np.all(np.diff(slopes) > 0) and -0.02 < slopes[-1] < 0


def test_age_matching_flattens_the_gap_slope_with_a_stationary_spread(matched):
    m = FORWARD
    st = age_gap_stats(matched)
    # the average of the two mean gaps is pinned; their difference is the couples' mean age
    # difference, which has sampling error
    assert st["mother_mean"] + st["father_mean"] == pytest.approx(m.mean_mother + m.mean_father)
    assert st["mother_mean"] == pytest.approx(m.mean_mother, abs=0.15)
    assert st["father_mean"] == pytest.approx(m.mean_father, abs=0.15)
    assert st["sibling_sd"] == pytest.approx(m.sibling_gap_sd(), rel=0.005)
    assert st["parent_sd"] == pytest.approx(m.parent_gap("mother")[1], rel=0.05)
    assert -0.08 < _slope(matched) < 0
    sd = _sd_by_generation(matched)
    assert sd.max() / sd.min() < 1.06            # no growth over the generations
    diag = matched.log[-1]["birth_years"]
    assert diag["mate_correlation"] == pytest.approx(0.9, abs=0.02)
    assert diag["sd_stationary"] == pytest.approx(sd[-1], rel=0.06)
    year = np.asarray(matched.individuals.attrs["birth_year"])
    assert year[matched.individuals.generation_slice(-1)].mean() == pytest.approx(m.latest_mean)


def test_random_mating_with_years_drawn_during_the_run():
    pop = _run(r=None)
    assert -0.48 < _slope(pop) < -0.33
    sd = _sd_by_generation(pop)
    assert sd.max() / sd.min() < 1.08
    assert age_gap_stats(pop)["sibling_sd"] == pytest.approx(FORWARD.sibling_gap_sd(), rel=0.005)


def test_default_population_is_unchanged():
    a = psg.Population(genome=psg.GenomeMap.unlinked_sites(20),
                       founders=psg.founders.Independent(n=200), seed=2).run(2)
    b = psg.Population(genome=psg.GenomeMap.unlinked_sites(20),
                       founders=psg.founders.Independent(n=200), seed=2,
                       birth_years=FORWARD).run(2)
    assert "birth_year" not in a.individuals.attrs and a.birth_years is None
    assert "birth_years" not in a.log[-1] and "birth_years" not in a.spec()
    # random mating: drawing birth years does not touch any other stream
    np.testing.assert_array_equal(a.individuals.mother, b.individuals.mother)
    np.testing.assert_array_equal(a.individuals.father, b.individuals.father)
    assert b.spec()["birth_years"]["method"] == "forward"


def test_spec_round_trip_and_save_load(tmp_path):
    pop = _run(n=300, generations=2)
    again = psg.Population.from_spec(pop.spec())
    np.testing.assert_array_equal(again.individuals.attrs["birth_year"],
                                  pop.individuals.attrs["birth_year"])
    np.testing.assert_array_equal(again.individuals.father, pop.individuals.father)
    pop.save(tmp_path / "p")
    back = psg.Population.load(tmp_path / "p")
    assert back.birth_years == FORWARD
    pop.run(1)
    back.run(1)
    np.testing.assert_array_equal(back.individuals.attrs["birth_year"],
                                  pop.individuals.attrs["birth_year"])
    np.testing.assert_array_equal(back.individuals.father, pop.individuals.father)


def test_redraw_founders_keeps_the_years():
    pop = _run(n=300, generations=2)
    new = pop.redraw_founders(1)
    np.testing.assert_array_equal(new.individuals.attrs["birth_year"],
                                  pop.individuals.attrs["birth_year"])
    assert new.birth_years == FORWARD


def test_composite_index_with_a_trait():
    traits = psg.Architecture(traits=[psg.Trait(name="y", components=[
        psg.traits.Additive(var=0.5), psg.traits.Noise(var=0.5)])])
    pop = _run(r=0.8, n=600, generations=2, on={"y": 1.0, "age": 1.0}, traits=traits)
    assert pop.log[-1]["birth_years"]["mate_correlation"] > 0.2


def test_options_are_validated():
    with pytest.raises(ValueError, match="forward"):
        _run(n=50, generations=0, birth_years=BirthYearModel())
    with pytest.raises(ValueError, match="sd_spacing"):
        _run(n=50, generations=0, birth_years=BirthYearModel(method="forward", sd_spacing=1.0))
    with pytest.raises(ValueError, match="designed pedigree"):
        psg.Population.from_pedigree({"schema": "psgs.pedigree/1"}, psg.GenomeMap.unlinked_sites(5),
                                     psg.founders.Independent(n=2), birth_years=FORWARD)
    with pytest.raises(MissingDataError):            # no birth years, so no age to read
        _run(n=50, generations=1, birth_years=None)


def test_context_sources():
    ind = np.arange(4)
    ctx = MatingContext(individuals=ind, sex=[0, 1, 0, 1], mating_deme=np.zeros(4, int),
                        sizes=[4], generation=1, streams=Streams(1),
                        sources={"age": np.array([30.0, 31.0, 29.0, 35.0])})
    np.testing.assert_array_equal(ctx.values_of("age"), [30.0, 31.0, 29.0, 35.0])
    with pytest.raises(MissingDataError):
        ctx.values_of("edu")
    bad = MatingContext(individuals=ind, sex=[0, 1, 0, 1], mating_deme=np.zeros(4, int),
                        sizes=[4], generation=1, streams=Streams(1),
                        sources={"age": np.array([30.0, np.nan, 29.0, 35.0])})
    with pytest.raises(MissingDataError, match="finite"):
        bad.values_of("age")
    with pytest.raises(ValueError, match="without"):
        MatingContext(individuals=ind, sex=[0, 1, 0, 1], mating_deme=np.zeros(4, int),
                      sizes=[4], generation=1, streams=Streams(1), sources={"a.b": np.zeros(4)})


# -- couple-level birth-year term (BirthYearModel.couple_sd) --------------------------------------


def test_couple_sd_validation():
    with pytest.raises(ValueError, match="forward"):
        BirthYearModel(couple_sd=2.0)
    with pytest.raises(ValueError, match="couple_sd"):
        BirthYearModel(method="forward", couple_sd=-1.0)
    with pytest.raises(ValueError, match="couple_sd"):
        BirthYearModel(method="forward", couple_sd=6.0)
    m = BirthYearModel.realistic_couples()
    assert m.method == "forward" and m.couple_sd == 4.3


def test_couple_sd_zero_is_default():
    a = _run(n=600, generations=4)
    b = _run(n=600, generations=4, birth_years=BirthYearModel(method="forward", couple_sd=0.0))
    assert np.array_equal(a.individuals.attrs["birth_year"], b.individuals.attrs["birth_year"])


def test_couple_term_narrows_couples_keeps_siblings_and_gaps():
    off = _run(n=3000, generations=5, seed=3)
    on = _run(n=3000, generations=5, seed=3, birth_years=BirthYearModel.realistic_couples())

    def couple_sd(pop):
        u, y = pop.unions, np.asarray(pop.individuals.attrs["birth_year"])
        keep = np.asarray(u.n_offspring) > 0
        return (y[np.asarray(u.mother)[keep]] - y[np.asarray(u.father)[keep]]).std()
    so, sn = age_gap_stats(off), age_gap_stats(on)
    assert couple_sd(on) < 0.6 * couple_sd(off)
    assert sn["sibling_sd"] == pytest.approx(so["sibling_sd"], rel=0.02)
    assert sn["parent_sd"] == pytest.approx(so["parent_sd"], rel=0.1)
    assert sn["mother_mean"] == pytest.approx(28.0, abs=0.1)
    assert _slope(on) < _slope(off)                       # the price: slope away from 0
    sd = _sd_by_generation(on)
    assert sd.max() / sd.min() < 1.3                      # stationary


def test_couple_term_posthoc_forward():
    # random mating cannot meet the gap spread with a large term (the preset is for age-matched
    # mating), so a moderate one here
    pop = _run(r=None, n=1500, generations=4, birth_years=None)
    from popstatgensim.population import assign_birth_years
    by = assign_birth_years(pop, BirthYearModel(method="forward", couple_sd=2.0), store=False)
    st = age_gap_stats(pop, by.year)
    assert st["sibling_sd"] == pytest.approx(4.95, rel=0.02)
    assert st["parent_sd"] == pytest.approx(6.1, rel=0.02)


@pytest.mark.parametrize("model", [
    FORWARD,
    BirthYearModel.realistic_couples(),
    BirthYearModel(method="forward", noise="t", max_redraws=5),
    BirthYearModel(method="forward", min_parent_age=None),
    BirthYearModel(method="forward", max_mother_age=None, min_parent_age=20.0),
], ids=["default", "couples", "t-noise", "no-min-age", "no-max-age"])
def test_run_draw_matches_the_reference_bit_for_bit(model, monkeypatch):
    """The calibration loop of `_run_generation` (hoisted invariants, cached redraw noise)
    reproduces the straightforward version exactly: same years, same diagnostics."""
    import popstatgensim.population.ages as ages
    from helpers.ages_reference import run_generation_reference

    # seed 13: every case redraws at least once (the no-min-age case seldom does; seed 11 stopped
    # redrawing there when Mating revision 2 began standardizing the age index within each sex)
    fast = _run(n=800, generations=3, seed=13, birth_years=model)
    monkeypatch.setattr(ages, "_run_generation", run_generation_reference)
    ref = _run(n=800, generations=3, seed=13, birth_years=model)
    np.testing.assert_array_equal(np.asarray(fast.individuals.attrs["birth_year"]),
                                  np.asarray(ref.individuals.attrs["birth_year"]))
    assert [e["birth_years"] for e in fast.log[1:]] == [e["birth_years"] for e in ref.log[1:]]
    assert sum(e["birth_years"]["redraw_rounds"] for e in fast.log[1:]) > 0   # redraws exercised
