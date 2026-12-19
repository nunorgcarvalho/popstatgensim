"""The mating-input fitting harness (`profiles.mating_fit`): parametrization, inputs, targets as
data, deviations and joint layouts, a small recovery fit, and the record's round trip."""

from __future__ import annotations

import math

import numpy as np
import pytest

from popstatgensim import quantities as Q
from popstatgensim.mating.yearly import YearlyMating, eta_from_rate
from popstatgensim.profiles import mating_fit as MF


def test_default_parametrization_is_the_prototype_curves():
    P = MF.Parametrization.default()
    m = P.build()
    assert isinstance(m, YearlyMating) and m.age_window == (16, 50)
    # separation peaks at pair age 4 at peak + long-run
    assert m.separation[4] == pytest.approx(0.035 + 0.012)
    assert m.separation[0] == pytest.approx(0.012)
    assert m.fertility_by_parity[:4] == pytest.approx((1.0, 1.2, 0.35, 0.25))
    assert m.fertility_by_pair_age[0] == pytest.approx(1.8)
    # never-mated rate peaks at the mode (24, entry 8)
    assert m.propensity_first[8] == pytest.approx(eta_from_rate(0.14 * math.exp(-math.log(8.5 / 8) ** 2 / (2 * 0.45 ** 2))))
    # the age kernel's male offset follows male_age_shift
    m2 = P.build({"male_age_shift": 3.5})
    assert m2.affinity.terms[0].male_offset == (3.5,) and m2.male_age_shift == 3.5
    v = P.values()
    assert v["separation.long_run"] == 0.012 and v["affinity.male_offset"] == "@male_age_shift"
    with pytest.raises(KeyError):
        P.with_values({"separation.nope": 1.0})
    with pytest.raises(ValueError):
        MF.Parametrization({"separation": {"shape": "nope"}})



def test_parity_curves():
    """The two-parameter curves over the number of earlier offspring: the drop curve (normalized
    to start at 1) and the rise-and-fall curve, as their formulas say."""
    P = MF.Parametrization.default()
    k = np.arange(12.0)
    d = P.with_values({}).parameters
    m = MF.Parametrization({**d, "fertility_by_parity": {"shape": "parity_drop", "floor": 0.3,
                                                          "sharpness": 2.5}}).build()
    h = 0.3 + 0.7 / (1 + np.exp(2.5 * (k - 1.5)))
    assert m.fertility_by_parity == pytest.approx(tuple(h / h[0]))
    assert m.fertility_by_parity[0] == 1.0 and len(m.fertility_by_parity) == 12
    # it falls to the floor (relative to the start) for large families
    assert m.fertility_by_parity[-1] == pytest.approx(0.3 / h[0], rel=1e-6)
    m = MF.Parametrization({**d, "fertility_by_parity": {"shape": "parity_rise_fall", "rise": 1.5,
                                                          "fall": 0.9}}).build()
    assert m.fertility_by_parity == pytest.approx(tuple((k + 1) ** 1.5 * np.exp(-0.9 * k)))
    assert m.fertility_by_parity[0] == 1.0
    # the inputs are named like any shape's coefficients
    P2 = MF.Parametrization({**d, "fertility_by_parity": {"shape": "parity_rise_fall"}})
    assert P2.get("fertility_by_parity.rise") == 2.0 and P2.has("fertility_by_parity.fall")
    assert not P2.has("fertility_by_parity.h1")
    with pytest.raises(ValueError):
        MF.Parametrization({**d, "fertility_by_parity": {"shape": "parity_drop", "floor": -0.1}}).build()

def test_inputs_transforms_and_defaults():
    i = MF.Input("p", "logit", (0.01, 0.6))
    assert i.value(i.x(0.2)) == pytest.approx(0.2)
    assert i.x_step(0.2) == pytest.approx(0.1 * max(1, abs(math.log(0.25))))
    lo, hi = i.x_bounds()
    assert i.value(lo) == pytest.approx(0.01) and i.value(hi) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        MF.Input("q", "logit", (0.0, 2.0))
    assert len(MF.default_inputs("target")) == 12 and len(MF.default_inputs("free")) == 13
    P = MF.Parametrization.default()
    assert all(P.has(i.name) for i in MF.default_inputs("free"))


def test_target_sets_are_data(tmp_path):
    T = MF.FitTargetSet([
        dict(id="c0", quantity="offspring_distribution(; sex=female)", component="0", value=0.14,
             tolerance=0.02, source="somewhere"),
        dict(id="cous", quantity="kin_counts(; classes=[cousins_any, degree_2])",
             component="cousins_any", value=8.0, tolerance=0.5, generations=[-2, -1])],
        name="t").with_trends(["c0"], tolerance=0.004)
    assert T.ids() == ["c0", "cous", "c0_trend"]
    for path in (tmp_path / "t.yaml", tmp_path / "t.json"):
        T.write(str(path))
        assert MF.FitTargetSet.read(str(path)).to_dict() == T.to_dict()
    assert MF.valid_generations("offspring_distribution()", 8) == (0, 7)
    assert MF.valid_generations("sibship()", 8) == (1, 8)
    assert MF.valid_generations("kin_counts(; classes=[cousins_any, degree_2])", 8) == (2, 6)
    assert T["c0"].resolved_generations(8) == (5, 6, 7)
    assert T["c0_trend"].resolved_generations(8) == (4, 5, 6, 7)
    assert T["cous"].resolved_generations(8) == (7, 8)
    for name in ("sweden_parents_1985", "netherlands_parents_1985", "sweden_grandparents",
                 "netherlands_grandparents"):
        S = MF.target_set(name)
        assert len(S) >= 10 and all(e.source for e in S)
    with pytest.raises(KeyError):
        MF.target_set("nope")


@pytest.fixture(scope="module")
def small_pop():
    S = MF.PopulationSetup(n=1500, generations=4)
    return S, MF.simulate(S, MF.Parametrization.default().build(), 3)


def test_measure_matches_direct_requests(small_pop):
    S, pop = small_pop
    T = MF.FitTargetSet([
        dict(id="c0", quantity="offspring_distribution(; sex=female)", component="0", tolerance=0.02),
        dict(id="fs", quantity="sibship()", component="fs_per", tolerance=0.1, generations=2),
        dict(id="c0_trend", quantity="offspring_distribution(; sex=female)", component="0",
             kind="trend", tolerance=0.01)])
    r = MF.measure(pop, T, S, seed=3)
    m = Q.measure(pop, "offspring_distribution(; sex=female)", on={"generation": [1, 2, 3]})
    by = {(g, c): v for (g, c), v in zip(m.index["labels"], m.value)}
    want = [by[(g, "0")] for g in (1, 2, 3)]
    assert r.value["c0"] == pytest.approx(np.mean(want))
    assert r.value["c0_trend"] == pytest.approx(np.polyfit([1, 2, 3], want, 1)[0])
    fs = Q.measure(pop, "sibship()", on={"generation": 2})
    assert r.value["fs"] == pytest.approx(dict(zip(fs.index["labels"], fs.value))["fs_per"])
    full = MF.measure(pop, T, S, seed=3, fast=False)
    assert full.value["c0"] == pytest.approx(r.value["c0"]) and full.se["c0"] > 0


def _problem(pops, **kw):
    P = MF.Parametrization.default()
    inputs = [MF.Input("separation.long_run", "logit", (0.0005, 0.1)),
              MF.Input("propensity_first.peak", "logit", (0.02, 0.6))]
    return MF.MatingFitProblem(P, inputs, pops, **kw)


def _T():
    return MF.FitTargetSet([dict(id="sep", quantity="parental_separation(; within=15)",
                                 component="share", value=0.3, tolerance=0.02)])


def test_deviations_become_overrides():
    S = MF.PopulationSetup(n=100, generations=4)
    dev = (MF.Deviation("separation.long_run", "linear", origin=1),
           MF.Deviation("propensity_first.peak", "offsets", generations=(2,)))
    prob = _problem([MF.FitPopulation("a", S, _T(), deviations=dev)], mode="deviation")
    L = prob.layout()
    assert L.names()[-2:] == ["deviation[a].separation.long_run.slope", "deviation[a].propensity_first.peak.g2"]
    x = L.x0()
    x[-2], x[-1] = 0.2, -0.3
    m = prob.model(L, x, 0)
    base = 0.012
    lr = MF.Input("separation.long_run", "logit")
    assert m.separation[0] == pytest.approx(base)
    assert m.for_generation(1).separation[0] == pytest.approx(base)      # origin: no change
    assert m.for_generation(3).separation[0] == pytest.approx(lr.value(lr.x(base) + 0.4))
    assert m.for_generation(0).separation[0] == pytest.approx(lr.value(lr.x(base) - 0.2))
    g2 = m.for_generation(2)
    assert g2.propensity_first != m.propensity_first
    assert m.for_generation(3).propensity_first == m.propensity_first
    # trend entries are dropped from a deviation fit
    T = _T().with_trends()
    prob2 = _problem([MF.FitPopulation("a", S, T)], mode="deviation")
    assert prob2.fitted_targets(0).ids() == ["sep"]


def test_joint_layout_offsets_and_penalty():
    S = MF.PopulationSetup(n=100, generations=2)
    prob = _problem([MF.FitPopulation("a", S, _T()), MF.FitPopulation("b", S, _T())],
                    offsets=("separation.long_run",),
                    settings=MF.FitSettings(penalty=4.0))
    L = prob.layout()
    assert L.names() == ["separation.long_run", "propensity_first.peak",
                         "offset[a].separation.long_run", "offset[b].separation.long_run"]
    x = L.x0()
    x[3] = 0.5
    lr = MF.Input("separation.long_run", "logit")
    assert prob.values(L, x, 0)["separation.long_run"] == pytest.approx(0.012)
    assert prob.values(L, x, 1)["separation.long_run"] == pytest.approx(lr.value(lr.x(0.012) + 0.5))
    assert L.populations_of(0, 2) == [0, 1] and L.populations_of(3, 2) == [1]
    ev = MF.fit.Evaluator(prob)
    r = ev.residuals_of(x, [{"sep": 0.32}, {"sep": 0.3}])
    assert r == pytest.approx([1.0, 0.0, 0.0, 2.0 * 0.5])
    one = _problem([MF.FitPopulation("a", S, _T())])
    assert one.offset_inputs() == [] and len(one.layout()) == 2


def test_recovery_small(tmp_path):
    """Targets from a population with known inputs; the fit, started away from them, moves the
    inputs back (a small version of validation/mating_fit.py recovery)."""
    P = MF.Parametrization.default()
    truth = {"separation.long_run": 0.02, "propensity_first.peak": 0.25}
    S = MF.PopulationSetup(n=2500, generations=3)
    T0 = MF.FitTargetSet([
        dict(id="sep", quantity="parental_separation(; within=15)", component="share", tolerance=0.02),
        dict(id="c0", quantity="offspring_distribution(; sex=female)", component="0", tolerance=0.02),
        dict(id="mab", quantity="parent_age(; sex=female, which=first)", component="mean", tolerance=0.4)])
    r = MF.measure(MF.simulate(S, P.build(truth), 77), T0, S, seed=77)
    T = MF.FitTargetSet([dict(e.to_dict(), value=r.value[e.id]) for e in T0])
    inputs = [MF.Input("separation.long_run", "logit", (0.0005, 0.1), start=0.006),
              MF.Input("propensity_first.peak", "logit", (0.02, 0.6), start=0.12)]
    prob = MF.MatingFitProblem(P, inputs, [MF.FitPopulation("truth", S, T)],
                               settings=MF.FitSettings(seeds=(5,), max_nfev=12, final_seeds=(6,),
                                                       final_n=2500))
    path = str(tmp_path / "rec.json")
    rec = MF.fit_mating(prob, checkpoint=path, log=None)
    got = {q["name"]: q["value"] for q in rec.doc["parameters"]}
    for k, v in truth.items():
        start = next(i.start for i in inputs if i.name == k)
        assert abs(math.log(got[k] / v)) < 0.5 * abs(math.log(start / v)), (k, got[k], v)
    assert rec.doc["cost"]["best"] < 0.5 * rec.doc["cost"]["initial"]
    # the record: loadable, rebuilds the model, resumes, gives a population spec
    back = MF.MatingFitRecord.read(path)
    assert back.status == "done" and back.doc["runs"][0]["node"]["cpu"]
    assert back.model().separation == rec.model().separation
    assert back.start_values()["separation.long_run"] == pytest.approx(got["separation.long_run"])
    assert {r_["parameter"] for r_ in back.doc["sensitivity"]} == set(got)
    row = back.table()[0]
    assert {"target", "fitted", "out_of_seed", "out_of_seed_z", "by_generation"} <= set(row)
    from popstatgensim.simulation.population import Population

    spec = back.population_spec(n=200, generations=1, skip="pedigree_only")
    pop = Population.from_spec(spec)
    assert int(np.asarray(pop.individuals.generation).max()) == 1
    again = MF.fit_mating(prob.replace(settings=MF.FitSettings(seeds=(5,), max_nfev=1, final=False)),
                          start=back, log=None)
    assert len(again.doc["runs"]) == 2


def test_age_location_kernel_and_twin_shapes():
    P = MF.Parametrization({"affinity": {"shape": "age_location_kernel", "width": 2.0,
                                         "male_offset": 3.0, "location_width": 0.0},
                            "twins": {"shape": "twin_rates", "mz": 0.0, "dz": 0.0}})
    f = P.fields()
    assert len(f["affinity"].terms) == 1 and f["twins"] is None
    f = P.fields({"affinity.location_width": 7.0, "twins.mz": 0.0063, "twins.dz": 0.0127})
    on = [t.on for t in f["affinity"].terms]
    assert ("age",) in on and ("x", "y") in on
    loc = next(t for t in f["affinity"].terms if t.on == ("x", "y"))
    assert np.allclose(loc.B, np.eye(2) / 49.0)
    assert f["twins"].mz == pytest.approx(0.0063) and f["twins"].dz == pytest.approx(0.0127)
    m = P.build({"affinity.location_width": 7.0, "twins.mz": 0.0063, "twins.dz": 0.0127})
    assert isinstance(m, YearlyMating)
    # the parametrization stays data (records rebuild the same model)
    assert MF.Parametrization.from_dict(P.to_dict()).fields() == P.fields()


def test_uk_target_set_has_sources():
    T = MF.target_set("uk_1900_1940")
    assert all(e.source for e in T)
    fam = [T[i].value for i in ("childless", "one_offspring", "two_offspring", "three_offspring",
                                "four_plus_offspring")]
    assert sum(fam) == pytest.approx(1.0, abs=1e-3)
    # tilted to mean 2 (4+ as the published cohorts' geometric tail)
    from popstatgensim.mating.offspring import tilt_pmf
    from popstatgensim.mating.presets import ukb_parents_parity

    t = tilt_pmf(ukb_parents_parity(), 2.0)
    assert fam[:4] == pytest.approx(list(t[:4]), abs=1e-4)
    assert {e.use for e in T} == {"fit", "check"}


def test_fitted_profile_loader(tmp_path, monkeypatch):
    import json

    from popstatgensim.profiles.mating_fit import fitted as FT

    with pytest.raises(KeyError):
        FT.fitted_profile("no_such_fit")
    P = MF.Parametrization.default()
    ov = {"3": {"propensity_first.level": [1.2, 0.0]}}
    doc = {"schema": FT.FITTED_SCHEMA, "name": "toy", "status": "provisional",
           "default_arm": "A", "parametrization": P.to_dict(),
           "arms": {"A": {"values": {}, "overrides": ov}}}
    monkeypatch.setattr(FT, "FITTED_DIR", str(tmp_path))
    (tmp_path / "toy.json").write_text(json.dumps(doc))
    assert FT.fitted_profile("toy")["status"] == "provisional"
    assert FT.overrides_from_json(ov) == {"3": {"propensity_first.level": (1.2, 0.0)}}
    assert FT.overrides_from_json({}) is None
    m0 = FT.fitted_model("toy", with_overrides=False)
    assert isinstance(m0, YearlyMating) and not m0.overrides
    (tmp_path / "bad.json").write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError):
        FT.fitted_profile("bad")


@pytest.mark.skipif(not __import__("os").path.exists(
    __import__("os").path.join(MF.FITTED_DIR, "uk_yearly_provisional.json")),
    reason="UK provisional fit not exported")
def test_shipped_uk_provisional_fit_loads():
    F = MF.fitted_profile("uk_yearly_provisional")
    assert F["status"] == "provisional" and set(F["arms"]) <= {"A", "B"}
    for arm in F["arms"]:
        assert isinstance(MF.fitted_model("uk_yearly_provisional", arm=arm), YearlyMating)


def _small_problem(workers):
    P = MF.Parametrization.default()
    S = MF.PopulationSetup(n=400, generations=2)
    T0 = MF.FitTargetSet([
        dict(id="sep", quantity="parental_separation(; within=15)", component="share", tolerance=0.02),
        dict(id="c0", quantity="offspring_distribution(; sex=female)", component="0", tolerance=0.02)])
    r = MF.measure(MF.simulate(S, P.build({"separation.long_run": 0.02}), 3), T0, S, seed=3)
    T = MF.FitTargetSet([dict(e.to_dict(), value=r.value[e.id]) for e in T0])
    inputs = [MF.Input("separation.long_run", "logit", (0.0005, 0.1), start=0.006),
              MF.Input("propensity_first.peak", "logit", (0.02, 0.6), start=0.12)]
    return MF.MatingFitProblem(P, inputs, [MF.FitPopulation("a", S, T)],
                               settings=MF.FitSettings(seeds=(5, 6), max_nfev=1, final=False,
                                                       workers=workers))


@pytest.mark.parametrize("workers", [1, 2])
def test_fit_leaves_the_parents_numba_threads_alone(workers):
    """The harness limits Numba to one thread in its pool workers only: after a fit the parent's
    environment and thread count are as before (a changed NUMBA_NUM_THREADS would make Numba
    refuse a later config reload with 'threads already launched')."""
    import os

    import numba

    before_env = os.environ.get("NUMBA_NUM_THREADS")
    before_threads = numba.get_num_threads()
    MF.fit_mating(_small_problem(workers), log=None)
    assert os.environ.get("NUMBA_NUM_THREADS") == before_env
    assert numba.get_num_threads() == before_threads
    numba.config.reload_config()  # raises if the environment now disagrees with the launched threads
