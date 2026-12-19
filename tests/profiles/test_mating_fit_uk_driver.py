"""Helpers of the UK fit driver (validation/mating_fit_uk/run.py): levers and readings."""

import importlib.util
import math
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def run():
    spec = importlib.util.spec_from_file_location(
        "mating_fit_uk_run", os.path.join(ROOT, "validation", "mating_fit_uk", "run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apply_lever_set_and_shift(run):
    base = {"fecundity_sd": 0.5, "propensity_first.peak": 0.5, "fertility_year_after_birth": 0.0}
    changes = {5: {"propensity_first.peak": 0.2}, 6: {"propensity_first.peak": 0.7}}
    out = run.apply_lever(base, changes, {"set": {"fertility_year_after_birth": 0.5},
                                          "shift": {"fecundity_sd": math.log(2.0),
                                                    "propensity_first.peak": -1.0}},
                          {4: 1.0, 5: 0.5})
    # set at both generations; shift weighted; the way's per-generation value is the start
    assert out[4]["fertility_year_after_birth"] == 0.5 and out[5]["fertility_year_after_birth"] == 0.5
    assert out[4]["fecundity_sd"] == pytest.approx(1.0)
    assert out[5]["fecundity_sd"] == pytest.approx(0.5 * math.sqrt(2.0))
    lg = lambda p: math.log(p / (1 - p))  # noqa: E731
    assert lg(out[4]["propensity_first.peak"]) == pytest.approx(lg(0.5) - 1.0)
    assert lg(out[5]["propensity_first.peak"]) == pytest.approx(lg(0.2) - 0.5)
    # untouched generations and the input dict are unchanged
    assert out[6] == {"propensity_first.peak": 0.7}
    assert changes[5] == {"propensity_first.peak": 0.2}
    # weight 0 leaves a generation alone
    assert run.apply_lever(base, {}, {"shift": {"fecundity_sd": 1.0}}, {3: 0.0}) == {}


def test_family_and_window_readings(run):
    from popstatgensim.profiles import mating_fit as MF

    S = MF.PopulationSetup(n=1500, generations=3)
    pop = MF.simulate(S, MF.Parametrization.default().build(), 3)
    fam = run.family_reading(pop)
    assert set(fam) == {"0", "1", "2"}
    f = fam["1"]
    shares = [f["childless"], f["share_1"], f["share_2"], f["share_3"], f["share_4"], f["share_5p"]]
    assert sum(shares) == pytest.approx(1.0)
    # every child of generation 2 has a mother among generation 1's women
    assert f["mean"] == pytest.approx(np.sum(np.asarray(pop.individuals.generation) == 2) / f["women"])
    assert f["age_first"] <= f["age_last"]
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    w = run.window_reading(pop, (by.min(), by.max()))
    assert w["deg2"] == pytest.approx(w["HS"] + w["AV"] + w["GP"])
    assert w["deg2_gap_0_9"] + w["deg2_gap_10_19"] + w["deg2_gap_20p"] == pytest.approx(1.0)
    # birth intervals by order: the uncapped mean is the mean of each mother's interval
    mo, _, ym, _ = run.ordered_births(pop)
    gen = np.asarray(pop.individuals.generation)
    want = []
    for m in np.unique(mo):
        y = ym[mo == m]
        if gen[m] == 1 and y.size > 1:
            want.append(y[1] - y[0])
    assert f["B12_mean"] == pytest.approx(np.mean(want))
    lo, hi = by.min(), by.max()
    iv = run.interval_reading(pop, period=(lo, hi), cap=1e9)
    assert iv["B12"]["n"] >= len(want) and iv["B12"]["share_capped_out"] == 0.0
    assert iv["B12"]["q25"] <= iv["B12"]["median"] <= iv["B12"]["q75"]


def test_ons_childless_target(run):
    t, cov = run.ons_childless_target([1920, 1920, 1946, 1900])
    assert cov == pytest.approx(0.75)
    assert t == pytest.approx((0.21 + 0.21 + 0.09) / 3)
    assert run.ons_childless_target([1800.0])[1] == 0.0
    assert run.ONS_CHILDLESS[1973] == pytest.approx(0.19) and len(run.ONS_CHILDLESS) == 54


def test_famcensus_census_pooling(run):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "validation", "mating_fit_uk"))
    import famcensus as FC

    c = FC.census_by_window()
    b1 = c["1900-1910"]                                  # Table B.1: one printed table
    assert b1["women"] == 129223 and b1["mean"] == pytest.approx(3.52)
    assert b1["childless"] == pytest.approx(13323 / 129223)
    assert b1["shares"][5] == pytest.approx((129223 - 13323 - 18252 - 23640 - 20193 - 15680) / 129223)
    assert sum(b1["shares"]) == pytest.approx(1.0)
    w = c["1910-1915"]                                   # B.2-B.6 pooled, weighted by women
    assert sum(w["shares"]) == pytest.approx(1.0) and 2.9 < w["mean"] < 3.1
    a = FC.census_by_age()["1900-09"]
    assert set(a) == {b for b, _, _ in FC.AGE_BANDS} and a["under20"]["women"] == 18599


def test_famcensus_reading_of_a_population(run):
    import sys
    sys.path.insert(0, os.path.join(ROOT, "validation", "mating_fit_uk"))
    import famcensus as FC
    from popstatgensim import quantities as Q
    from popstatgensim.profiles import mating_fit as MF

    S = MF.PopulationSetup(n=1500, generations=3)
    pop = MF.simulate(S, MF.Parametrization.default().build(), 3)
    if getattr(pop, "mate_history", None) is None:
        pytest.skip("the default fit model records no mate-pair history")
    h = pop.mate_history
    lo, hi = float(np.floor(h.formed.min())), float(np.ceil(h.formed.max()) + 1)
    r = FC.read_population(pop, windows=[(lo, hi)], age_groups=[])
    w = r["windows"][f"{lo}-{hi}"]["ever"]
    # every spell's woman is an ever-mated woman: the window holds them all, in all generations
    assert w["women"] == np.unique(h.female).size
    assert sum(w["shares"]) == pytest.approx(1.0)
    kids = Q.measure(pop, "offspring_distribution(; sex=female, mated=ever, se=none)",
                     pop.cohort(generations=[0, 1, 2, 3]))
    assert w["mean"] == pytest.approx(dict(zip(kids.index["labels"], kids.value))["mean"])
    assert w["women"] >= r["windows"][f"{lo}-{hi}"]["once_intact"]["women"]


def test_confirm_summary_means_and_seed_spread(run, tmp_path):
    """confirm_summary groups per-seed files by model and scale: mean and SD over seeds of the
    cost, population and cohort readings; missing readings stay None."""
    import json

    C = {"out": str(tmp_path), "uk": {"ascertainment": "ascertainment:ukb_like@5"}, "confirm": {"draws": 1}}
    for seed, x in ((1, 1.0), (2, 3.0)):
        rec = {"label": "m", "scale": 0.1, "seed": seed,
               "cost": {"run_s": 8 * x, "generations": 2, "sizes": [10, 10, 10], "peak_gb": x,
                        "timing_by_generation": [{}, {"mating": x}, {"mating": 2 * x}]},
               "cohort": {"PO": 100 * x}, "cohorts": [{"birth_year_deciles": [1950.0] * 11}],
               "population": {"birth_year": [[1900.0, 5.0], [1930.0, 6.0], [1960.0 + x, 6.0]],
                              "family": {"4": {"childless": 0.1 * x}}},
               "famcensus": {"generations": {}}}
        with open(run.confirm_file(C, "m", 0.1, seed), "w") as f:
            json.dump(rec, f)
    S = run.confirm_summary(C)["m@0.1"]
    assert S["seeds"] == [1, 2]
    assert S["cost"]["run_s"]["mean"] == pytest.approx(16.0)
    assert S["cost"]["s_per_generation"]["sd"] == pytest.approx(np.std([4.0, 12.0], ddof=1))
    assert S["cost"]["stage_s_by_generation"]["mating"] == pytest.approx([2.0, 4.0])
    assert S["cohort"]["PO"]["mean"] == pytest.approx(200.0)
    assert S["population"]["women of gen 4: childless"]["mean"] == pytest.approx(0.2)
    assert S["population"]["mean birth year, gen 2"]["mean"] == pytest.approx(1962.0)
    assert S["population"]["women of gen 5: childless"]["mean"] is None
