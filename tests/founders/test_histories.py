"""Stage 1c of the long time scale (D-0152): the package's named histories, the run-in time offset
of `founders.Coalescent`, the DTWF window rule, the measured hand-off ratio of a profile version
and the coalescent defaults a profile fills."""

from __future__ import annotations

import math

import numpy as np
import pytest

msprime = pytest.importorskip("msprime")
demes = pytest.importorskip("demes")
pytest.importorskip("tszip")

from popstatgensim import profiles  # noqa: E402
from popstatgensim.founders import Coalescent  # noqa: E402
from popstatgensim.founders import histories as H  # noqa: E402
from popstatgensim.profiles.measure import handoff_ratio, pedigree_ne  # noqa: E402


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("POPSTATGENSIM_TS_CACHE", str(tmp_path / "tscache"))


def _handoff_graph(n1=115_000.0, bridge=10.0, R=50.0, n_handoff=1.0e6):
    """Stage 1b's ``uk_graph`` (validation/deep_time/stage1b/histories.py): the same history
    written directly in hand-off time."""
    s = lambda t: t - R  # noqa: E731
    return {"time_units": "generations", "demes": [{"name": "UK", "epochs": [
        {"end_time": s(5920.0), "start_size": 7310.0},
        {"end_time": s(2040.0), "start_size": 14474.0},
        {"end_time": s(920.0), "start_size": 1861.0},
        {"end_time": s(204.6), "start_size": 1032.0, "end_size": 9279.212349452768},
        {"end_time": float(bridge), "start_size": 9279.212349452768, "end_size": float(n1)},
        {"end_time": 0.0, "start_size": float(n_handoff)}]}]}


def _rates(dem, deme, t_max=3000.0):
    t = np.arange(0.0, t_max, 1.0)
    return dem.debug().coalescence_rate_trajectory(t, lineages={deme: 2})[0]


# -- named histories and the time offset -------------------------------------------------------

def test_uk_fitted_shifted_by_its_run_in_is_the_stage_1b_history():
    a = Coalescent(samples={"UK": 10}, model="uk_fitted@1", runin=50, handoff_size=6e5)
    b = Coalescent(samples={"UK": 10}, demography=_handoff_graph(), handoff_size=6e5)
    np.testing.assert_allclose(_rates(a.demography_model(), "UK"),
                               _rates(b.demography_model(), "UK"), rtol=1e-12)
    assert a._mutation_rate() == 2.36e-8
    assert H.history("uk_fitted@1").deme == "UK"


def test_the_history_stays_fixed_in_time_before_today():
    # with any run-in, the size R + t generations before today is the same above the bridge
    for R in (10.0, 30.0, 50.0):
        dem = Coalescent(samples={"UK": 10}, model="uk_fitted@1", runin=R,
                         handoff_size=6e5).demography_model()
        dbg = dem.debug()
        for today in (100.0, 204.6, 500.0, 1000.0, 3000.0):
            size = dbg.population_size_trajectory(np.array([today - R]))[0, 0]
            ref = H.history("uk_fitted@1")
            g = demes.Builder.fromdict(ref.graph).resolve()
            ep = next(e for e in g["UK"].epochs if e.end_time <= today < e.start_time)
            assert size == pytest.approx(H._size_at(ep, today), rel=1e-9)
        # the hand-off size up to 60 generations before today
        assert dbg.population_size_trajectory(np.array([0.0, 59.0 - R]))[:, 0] == \
            pytest.approx([6e5, 6e5])


def test_shift_graph_cuts_epochs_and_drops_what_lies_below_the_hand_off():
    g = {"time_units": "generations", "demes": [
        {"name": "A", "epochs": [{"end_time": 100, "start_size": 1000},
                                 {"end_time": 0, "start_size": 1000, "end_size": 8000}]},
        {"name": "B", "ancestors": ["A"], "start_time": 80,
         "epochs": [{"end_time": 0, "start_size": 500}]},
        {"name": "C", "ancestors": ["A"], "start_time": 20,
         "epochs": [{"end_time": 0, "start_size": 50}]}],
        "migrations": [{"source": "A", "dest": "B", "rate": 1e-3, "start_time": 60, "end_time": 10}],
        "pulses": [{"sources": ["A"], "dest": "B", "proportions": [0.1], "time": 30},
                   {"sources": ["A"], "dest": "B", "proportions": [0.1], "time": 70}]}
    s = H.shift_graph(g, 40)
    assert [d.name for d in s.demes] == ["A", "B"]                   # C starts below the cut
    a = s["A"]
    assert a.epochs[-1].end_time == 0 and a.epochs[-1].start_time == 60
    # size at 40 on the exponential from 1000 (time 100) to 8000 (time 0)
    assert a.epochs[-1].end_size == pytest.approx(1000 * 8 ** (60 / 100))
    assert s["B"].start_time == 40
    assert len(s.migrations) == 1 and s.migrations[0].start_time == 20 \
        and s.migrations[0].end_time == 0
    assert [p.time for p in s.pulses] == [30]
    assert H.shift_graph(g, 0) == demes.Builder.fromdict(g).resolve()


def test_coalescent_runin_validation_and_recipe_compatibility():
    with pytest.raises(Exception, match="time before today"):
        Coalescent(samples={"UK": 10}, model="uk_fitted@1")
    with pytest.raises(Exception, match="cut into its fitted epoch"):
        Coalescent(samples={"UK": 10}, model="uk_fitted@1", runin=60)
    with pytest.raises(Exception, match="unknown history"):
        Coalescent(samples={"UK": 10}, model="uk_fitted@9", runin=50)
    with pytest.raises(Exception, match="runin"):
        Coalescent(samples={"pop": 10}, runin=-1.0)
    # a spec without a run-in keeps the recipe it had before stage 1c (no 'runin' key)
    s = Coalescent(samples={"pop": 10}, recent_model=("dtwf", 100.0))
    assert "runin" not in s._history_content()
    assert "runin" in s.replace(runin=0.0)._history_content()
    assert Coalescent.from_dict(s.to_dict()) == s


def test_stdpopsim_model_with_a_run_in():
    pytest.importorskip("stdpopsim")
    capped = Coalescent(samples={"EUR": 10}, model="OutOfAfrica_2T12", runin=50,
                        handoff_size=6e5).demography_model()
    dbg = capped.debug()
    # 2T12 capped (stage 1b): held at the hand-off size up to 204.6 generations before today
    eur = capped["EUR"].id
    assert dbg.population_size_trajectory(np.array([0.0, 154.0]))[:, eur] == \
        pytest.approx([6e5, 6e5])
    assert dbg.population_size_trajectory(np.array([155.0]))[0, eur] < 1e4


# -- the DTWF window ----------------------------------------------------------------------------

def test_dtwf_window_follows_the_last_steep_change():
    uk = Coalescent(samples={"UK": 10}, model="uk_fitted@1", runin=50, handoff_size=6e5)
    assert H.last_steep_change(uk.demography_model(), ["UK"]) == pytest.approx(154.6)
    assert uk.dtwf_window() == 200.0                                 # D-0152
    assert uk.replace(runin=10.0).dtwf_window() == 200.0             # 194.6 above the hand-off
    assert Coalescent(samples={"pop": 10}).dtwf_window() == H.DTWF_STEP  # nothing steep
    assert uk.replace(recent_model=("dtwf", 25.0)).dtwf_window() == 25.0
    assert uk.replace(recent_model=None).dtwf_window() is None
    assert Coalescent(samples={"pop": 10}).recent_model == ("dtwf", "auto")
    with pytest.raises(Exception, match="recent_model"):
        Coalescent(samples={"pop": 10}, recent_model=("dtwf", "soon"))
    # a slow change is not steep, a fast one is
    slow = msprime.Demography()
    slow.add_population(name="p", initial_size=1e4, growth_rate=0.005)
    slow.add_population_parameters_change(300, initial_size=2e3, growth_rate=0, population="p")
    assert H.last_steep_change(slow, ["p"]) == 0.0
    fast = msprime.Demography()
    fast.add_population(name="p", initial_size=1e5, growth_rate=0.02)
    fast.add_population_parameters_change(120, initial_size=1e4, growth_rate=0, population="p")
    assert H.last_steep_change(fast, ["p"]) == 120.0 and H.dtwf_window(fast, ["p"]) == 150.0


def test_named_history_simulates():
    spec = Coalescent(samples={"UK": 30}, model="uk_fitted@1", runin=50, handoff_size=3000.0,
                      chromosomes=("a",), genetic_map=None, length_bp=2e5,
                      recombination_rate=1e-8)
    mp, f = spec.make({"kind": "sites", "select": "sequence"}, np.random.default_rng(1))
    assert mp.n_sites > 0 and f.n == 30
    assert f.haplotypes.provenance["dtwf_window"] == 200.0


# -- the measured hand-off ratio and profile defaults ------------------------------------------

def test_pedigree_ne_of_random_mating_is_near_its_size():
    p = profiles.population("random_mating", generations=3)
    pop = p.build(3000, seed=2, genome={"kind": "human_like", "n_sites": 100})
    rows = pedigree_ne(pop.pedigree)
    assert [r["generation"] for r in rows] == [1, 2, 3]
    assert all(0.9 < r["Ne_over_N"] < 1.1 for r in rows)
    r = handoff_ratio(p, n_per_generation=2000, generations=2)
    assert r["value"] == pytest.approx(1.0, abs=0.1) and len(r["per_generation"]) == 2
    assert r["method"] == "one_generation_exact"


def test_ukb_like_records_its_handoff_ratio_without_changing_digests():
    sim = profiles.simulation("ukb_like@5")
    assert sim.handoff_ratio == 0.82
    assert sim.population_profile.handoff_ratio == 0.82
    assert sim.problems() == []                       # released digests unchanged
    assert profiles.population("uk_1900_1970@4").handoff_ratio is None


def test_ukb_like_coalescent_founders_take_the_defaults():
    G = {"genome": {"kind": "sites", "select": "array"}}
    sim = profiles.simulation("ukb_like@5").modify(
        population={"founders": "coalescent", "generations": 50})
    pp = sim.population_profile
    n = 100_000
    ps = pp.spec(n, seed=1, **G)
    f = ps.founders
    assert f.model == "uk_fitted@1" and f.samples == {"UK": n} and f.runin == 50.0
    assert f.handoff_size == pytest.approx(0.82 * n)
    assert f.dtwf_window() == 200.0
    notes = pp._prepare(n, 1, True, G)[1].notes
    assert any("provisional" in x for x in notes)
    assert any("handoff_ratio 0.82" in x for x in notes)
    # what the parameter gives wins; a change to the mating law withholds the measured ratio
    co = {"handoff_ratio": 0.5, "runin": 30}
    f2 = profiles.simulation("ukb_like@5").modify(
        population={"founders": "coalescent", "coalescent": co}).population_profile.spec(
        n, seed=1, **G).founders
    assert f2.handoff_size == pytest.approx(0.5 * n) and f2.runin == 30.0
    tw = profiles.simulation("ukb_like@5").modify(population={"founders": "coalescent",
                                                              "twins": None})
    assert tw.handoff_ratio is None
    assert tw.population_profile.spec(n, seed=1, **G).founders.handoff_size is None
    # profiles without a default history keep Coalescent's one deme and no run-in
    rm = profiles.population("random_mating", founders="coalescent", generations=2,
                             coalescent={"genetic_map": None, "length_bp": 1e5,
                                         "recombination_rate": 1e-8, "chromosomes": ["a"]})
    f3 = rm.spec(40, seed=1, genome={"kind": "sites", "select": "sequence"}).founders
    assert f3.model is None and f3.runin is None and f3.handoff_size is None
    assert math.isclose(f3.dtwf_window(), H.DTWF_STEP)
