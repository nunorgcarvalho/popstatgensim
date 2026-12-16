"""Deep-time stage 2 (D-0169): one effective-size curve for both time scales. A named history
with ``handoff="curve"`` gives its size at any time before today; the run-in's per-generation
census (`histories.runin_census`, as the population's ``target_sizes``) follows it, and
`founders.Coalescent` keeps the curve's own size at the hand-off (no bridge)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

demes = pytest.importorskip("demes")
msprime = pytest.importorskip("msprime")

import popstatgensim as psg  # noqa: E402
from popstatgensim.founders import Coalescent  # noqa: E402
from popstatgensim.founders import histories as H  # noqa: E402
from popstatgensim.population.structure import Dispersal, Structure  # noqa: E402

KNOTS = [(0.0, 500_000.0), (20.0, 500_000.0), (60.0, 130_000.0), (204.6, H._N_EUR_GROWTH)]


def _curve_history(name="test_curve@1"):
    return H.History(name=name, deme="UK", graph=H.curve_graph(KNOTS), mutation_rate=2.36e-8,
                     status="test", fitted_runin=30.0, max_runin=200.0, description="test",
                     source="test", handoff="curve")


@pytest.fixture
def curve(monkeypatch):
    h = _curve_history()
    monkeypatch.setitem(H.HISTORIES, h.name, h)
    return h


def test_curve_sizes_are_log_linear_between_knots(curve):
    assert curve.size_at(0) == pytest.approx(500_000)
    assert curve.size_at(20) == pytest.approx(500_000)
    assert curve.size_at(60) == pytest.approx(130_000)
    assert curve.size_at(40) == pytest.approx(math.sqrt(500_000 * 130_000), rel=1e-9)
    assert curve.size_at(204.6) == pytest.approx(H._N_EUR_GROWTH)
    with pytest.raises(ValueError):
        H.curve_graph([(1.0, 5.0), (204.6, H._N_EUR_GROWTH)])
    with pytest.raises(ValueError):
        H.curve_graph([(0.0, 5.0), (100.0, 9.0)])


def test_runin_census_follows_the_curve_and_ends_at_the_cohort_size(curve):
    R, K, r = 30, 5, 0.82
    c = H.runin_census(curve.name, R, n_per_generation=735_296, handoff_ratio=r, tail=K,
                       tail_shape=None)
    assert sorted(c) == list(range(1, R + 1))
    for g in range(1, R - K + 1):
        assert c[g] == round(curve.size_at(R - g) / r)
    assert all(c[g] == 735_296 for g in range(R - K + 1, R + 1))
    assert H.handoff_founders(curve.name, R, handoff_ratio=r) == round(curve.size_at(R) / r)
    ts = H.runin_target_sizes(curve.name, R, n_per_generation=735_296, handoff_ratio=r, tail=K,
                              tail_shape=None)
    assert ts.target_size(1) == c[1] and ts.target_size(R + 7) == 735_296


def test_births_shaped_tail_ends_at_the_cohort_size(curve):
    """D-0174: the tail follows England and Wales births per generation, scaled so the latest
    generation is n / yield; above it, the curve."""
    R, K, n = 30, 6, 735_296
    c = H.runin_census(curve.name, R, n_per_generation=n, handoff_ratio=0.82, tail=K)
    assert c[R] == n
    for k in range(K):
        assert c[R - k] == round(n * H.ew_births_shape(k))
    assert c[R - K] == round(curve.size_at(K) / 0.82)
    assert H.ew_births_shape(0) == 1.0
    assert 0.7 < H.ew_births_shape(5) < 0.8 and 1.3 < H.ew_births_shape(3) < 1.45
    with pytest.raises(ValueError):
        H.ew_births_shape(8)
    sq = H.runin_census(curve.name, R, n_per_generation=n, handoff_ratio=0.82, tail=3,
                        tail_shape=lambda k: 2.0 ** -k)
    assert [sq[R - k] for k in range(3)] == [n, round(n / 2), round(n / 4)]


def test_coalescent_keeps_the_curve_at_the_hand_off(curve):
    R = 30.0
    co = Coalescent(samples={"UK": 1000}, model=curve.name, runin=R, genetic_map=None,
                    length_bp=1e6, recombination_rate=1e-8)
    dem = co.demography_model()
    pop = dem["UK"]
    assert pop.initial_size == pytest.approx(curve.size_at(R), rel=1e-9)
    # still declining backward in time just above the hand-off: no bridge
    assert pop.growth_rate > 0
    with pytest.raises(ValueError, match="handoff_size"):
        Coalescent(samples={"UK": 1000}, model=curve.name, runin=R, handoff_size=5e5,
                   genetic_map=None, length_bp=1e6, recombination_rate=1e-8)


def test_run_in_on_a_map_with_cells_left_without_births(curve):
    """Scaled far below the map's own size, many cells get no births in a generation; the
    population still runs, the kernel still sends adults there, and every total is exact."""
    S = Structure.map(10, 8, 4000.0, 10.0, Dispersal(stay=0.5, scale=8.0, long=0.1))
    f = lambda t: curve.size_at(t) / 25_000   # noqa: E731  (20 to 60 people per generation)
    R = 8
    ts = H.runin_target_sizes(f, R, n_per_generation=4000, handoff_ratio=0.82, tail=2)
    n0 = H.handoff_founders(f, R, handoff_ratio=0.82)
    assert n0 < S.n_demes
    pop = psg.Population(genome=psg.GenomeMap.human_like(50),
                         founders=psg.founders.Independent(n=n0), structure=S,
                         deme_map=np.full((1, S.n_demes), 1.0 / S.n_demes), seed=5,
                         target_sizes=ts)
    pop.run(R)
    sizes = [int(x) for x in pop.individuals.generation_sizes]
    assert sizes[1:] == [ts.target_size(g) for g in range(1, R + 1)]
    occupied = [np.unique(pop.individuals.deme[pop.individuals.generation_slice(g)]).size
                for g in range(1, R - 1)]
    assert max(occupied) < S.n_demes          # cells without births in the small generations
    spec = json.loads(json.dumps(pop.spec()))
    again = psg.Population.from_spec(spec)
    assert np.array_equal(again.individuals.mother, pop.individuals.mother)


def test_uk_fitted_2_is_the_stage_2_curve():
    from popstatgensim.founders import histories as H

    h = H.history("uk_fitted@2")
    assert h.handoff == "curve" and h.fitted_runin == 30.0
    for t, n in H.UK_FITTED_2_KNOTS:
        assert h.size_at(t) == pytest.approx(n, rel=1e-9)
    assert h.size_at(10.0) == pytest.approx(610085.19120746)
    assert H.handoff_founders("uk_fitted@2", 30, handoff_ratio=0.82) == 641656


def test_size_curve_profile_builds_the_census_table():
    """population:uk_1900_1970@6: founders are the curve's census at the hand-off, generation
    sizes follow runin_census with the births tail, and the coalescent history is the curve's."""
    from popstatgensim import profiles
    from popstatgensim.founders import histories as H

    sim = profiles.simulation("simulation:ukb_like@6")
    ny = sim.population_size(5000)
    ps, rec = sim.population_profile._prepare(ny, 1, False, {})
    d = ps.to_dict()
    assert d["founders"]["kind"] == "coalescent"
    assert d["founders"]["samples"] == {"UK": 641656}
    assert d["founders"]["model"] == "uk_fitted@2" and d["founders"]["runin"] == 30.0
    assert d["founders"]["handoff_size"] is None
    want = H.runin_census("uk_fitted@2", 30, n_per_generation=ny, handoff_ratio=0.82, tail=6,
                          tail_shape="ew_births")
    got = {int(g): n for g, n in d["target_sizes"]["sizes"].items()}
    assert got == want and got[30] == ny
    assert any("uk_fitted@2 sets the size at the hand-off" in n for n in rec.notes)


def test_size_curve_checks():
    from popstatgensim.profiles.families.ukb_like import UK1900To1970

    base = dict(partners="ukb_parents", offspring="ukb_parents",
                birth_years={"method": "forward", "couple_sd": 4.3}, generations=30,
                founders="coalescent")
    ok = {"history": "uk_fitted@2", "ne_over_n": 0.82, "tail": 6, "tail_shape": "ew_births"}
    UK1900To1970(**base, size_curve=ok)
    for bad in ({**ok, "history": "uk_fitted@1"}, {**ok, "tail": 31}, {**ok, "tail_shape": "x"},
                {**ok, "extra": 1}, {"history": "uk_fitted@2"}):
        with pytest.raises(ValueError):
            UK1900To1970(**base, size_curve=bad)
    with pytest.raises(ValueError):
        UK1900To1970(**{**base, "founders": "realistic"}, size_curve=ok)
