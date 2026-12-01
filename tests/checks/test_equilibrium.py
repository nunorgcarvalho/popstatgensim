"""The equilibrium window (design 4.5, gap G19): a scenario's ``equilibrium: {from: t}``, symbols
bound with ``on: {generation: eq}``, the window average per replicate, and the automatic no-trend
check (the drift of a least-squares line over the window, judged like any derived check)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core.plan import Scenario, is_equilibrium

sys.path.insert(0, str(Path(__file__).parent))
from test_engine import (assumption, Fake, claim, listed, num, per_gen, plan, scenario, sym, SYMBOLS, by)  # noqa: E402

EQ_SYMBOLS = SYMBOLS + [
    {"id": "V_Aeq", "tex": r"\VAeq", "bindings": {"psgs": "var(g)"}, "on": {"generation": "eq"}},
    {"id": "h2_eq", "tex": r"\hsqeq", "bindings": {"psgs": "var(g) / var(y)"}, "on": {"generation": "eq"}},
]


def eq_scenario(replicates=6, start=1, **kw):
    sc = scenario(replicates=replicates)           # 3 generations after the founders: t = 0..3
    sc["equilibrium"] = {"from": start, **kw}
    return sc


def world(va, noise=1e-4, se=0.01):
    """var(g) per generation ``va`` (+ replicate noise), var(y) = var(g) + 0.5."""
    va = np.asarray(va, dtype=float)

    @listed
    def fn(text, on, spec, rng):
        e = rng.normal(0, noise, va.size)
        if text == "var(g)":
            return per_gen(va + e, [se] * va.size)
        if text == "var(y)":
            return per_gen(va + e + 0.5, [se] * va.size)
        raise AssertionError(text)
    return fn


def run(p, fn):
    eng = E.Engine(p)
    fake = Fake(fn)
    return eng, eng.run(fake), fake


def trend(res):
    out = [r for r in res if ".equilibrium[" in r.provenance.get("check", "")]
    assert all("equilibrium_trend" in r.flags for r in out)
    return out


def own(res, sid):
    """The claim's own record (the no-trend checks share its subject)."""
    return by([r for r in res if "equilibrium_trend" not in r.flags], sid)


# -- the scenario field -----------------------------------------------------------------------------

def test_scenario_carries_and_checks_equilibrium():
    sc = Scenario("s", profiles={"toy": {}}, equilibrium={"from": 12, "tolerance": {"rel": 0.02}})
    assert sc.equilibrium == {"from": 12, "tolerance": {"rel": 0.02}}
    d = sc.to_dict()
    assert Scenario.from_dict("s", d).equilibrium == sc.equilibrium
    assert "equilibrium" not in Scenario("s", profiles={"toy": {}}).to_dict()
    for bad in ({}, {"from": 1.5}, {"from": True}, {"from": 1, "to": 3}, {"from": 1, "tolerance": {"z": 1}},
                {"from": 1, "tolerance": {"rel": 0}}, "t>=3"):
        with pytest.raises(ValueError, match="equilibrium"):
            Scenario("s", profiles={"toy": {}}, equilibrium=bad)
    with pytest.raises(ValueError, match="equilibrium"):
        Scenario("s", "pedigree", spec={}, equilibrium={"from": 1})
    assert is_equilibrium("eq") and not is_equilibrium("each") and not is_equilibrium(3)


# -- the window average -------------------------------------------------------------------------------

def test_a_symbol_at_equilibrium_is_averaged_over_the_window_in_each_replicate():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.01})],
             {"sc": eq_scenario(start=1)}, EQ_SYMBOLS)
    eng, res, fake = run(p, world([0.5, 0.54, 0.55, 0.56], noise=0.0))
    r = own(res, "c")
    assert r.verdict.value == "holds"
    assert r.lhs == pytest.approx(0.55)                          # mean of t = 1, 2, 3
    # one request, over the window's generations (absolute), not every generation
    assert ("var(g)", {"generation": [1, 2, 3]}) in fake.seen
    assert all(on.get("generation") != "each" for _, on in fake.seen)


def test_the_window_is_in_document_time_and_converted_with_the_origin():
    sc = eq_scenario(start=1)
    sc["generation_origin"] = {"generation": 1}               # t = 0 is generation 1; last t is 2
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.01})], {"sc": sc}, EQ_SYMBOLS)
    eng, res, fake = run(p, world([0.5, 0.9, 0.54, 0.56], noise=0.0))
    assert ("var(g)", {"generation": [2, 3]}) in fake.seen       # t >= 1 is generations 2 and 3
    assert own(res, "c").lhs == pytest.approx(0.55)


def test_the_spread_is_across_replicates_not_generations():
    # the window average differs between replicates by noise only; generations differ much more
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.05})],
             {"sc": eq_scenario(replicates=8)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.45, 0.55, 0.65], noise=0.002))
    r = own(res, "c")
    assert r.replicates == 8 and r.se is not None and r.se < 0.003     # sd of the replicate means / sqrt(8)


def test_a_binding_that_is_an_expression_is_averaged_after_the_arithmetic():
    p = plan([claim("c", 1, sym("h2_eq"), num(0.5), tolerance={"abs": 0.1})],
             {"sc": eq_scenario(replicates=4)}, EQ_SYMBOLS)
    va = np.array([0.4, 0.5, 1.0, 2.0])
    _, res, _ = run(p, world(va, noise=0.0))
    expected = np.mean(va[1:] / (va[1:] + 0.5))                    # mean of the ratios, not their ratio
    assert own(res, "c").lhs == pytest.approx(expected)
    assert expected != pytest.approx(va[1:].mean() / (va[1:].mean() + 0.5), abs=1e-3)


def test_a_scenario_without_equilibrium_is_an_error_for_a_symbol_at_equilibrium():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55))], {"sc": scenario()}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.5, 0.5, 0.5]))
    r = own(res, "c")
    assert r.verdict.value == "error" and "no `equilibrium" in r.messages[0]


def test_an_empty_window_is_an_error():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55))], {"sc": eq_scenario(start=7)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5] * 4))
    r = own(res, "c")
    assert r.verdict.value == "error" and "window t >= 7 is empty" in r.messages[0]


# -- the no-trend check ---------------------------------------------------------------------------------

def test_a_flat_window_gets_a_passing_no_trend_check_under_the_claims_subject():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.01})],
             {"sc": eq_scenario(replicates=6)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.55, 0.55, 0.55], noise=0.001))
    (t,) = trend(res)
    assert t.subject == {"type": "claim", "id": "c"} and t.check.value == "derived"
    assert t.verdict.value == "holds" and t.relation == "="
    assert abs(t.lhs) < 0.005 and t.rhs == 0
    assert t.provenance["check"] == "claim c.equilibrium[V_Aeq]"
    assert "no trend over the equilibrium window t = 1 to 3" in t.messages[0]
    assert t.tolerance == {"rel": 0.01, "of": "eq_scale"}
    assert t.band == pytest.approx(0.01 * 0.55, rel=0.05)         # 1% of the window mean


def test_a_trend_in_the_window_violates_it_while_the_averaged_claim_still_holds():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.02})],
             {"sc": eq_scenario(replicates=6)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.50, 0.55, 0.60], noise=0.001))
    assert own(res, "c").verdict.value == "holds"
    (t,) = trend(res)
    assert t.verdict.value == "violated"
    assert t.lhs == pytest.approx(0.10, abs=0.005)                # the fitted line rises 0.10 over t = 1..3
    assert E.exit_status(res) == 1


def test_the_drift_is_the_least_squares_change_over_the_window():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.5))], {"sc": eq_scenario(start=0, replicates=2)}, EQ_SYMBOLS)
    eng, res, _ = run(p, world([0.1, 0.4, 0.5, 0.9], noise=0.0))
    (t,) = trend(res)
    tt = np.arange(4.0)
    slope = np.polyfit(tt, [0.1, 0.4, 0.5, 0.9], 1)[0]
    assert t.lhs == pytest.approx(slope * 3)


def test_a_small_noisy_run_is_inconclusive_not_a_pass():
    # one replicate, large within-run standard errors: the slope's SE exceeds the band
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.1})],
             {"sc": eq_scenario(replicates=1)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.55, 0.55, 0.55], noise=0.0, se=0.05))
    (t,) = trend(res)
    assert t.verdict.value == "inconclusive" and "single_replicate" in t.flags
    assert t.se > 0.05 and t.messages


def test_the_standard_error_of_a_drift_uses_the_residuals_when_they_are_larger():
    # a window with scatter around its line, small stated per-generation standard errors: the
    # residual-based SE (three or more generations) keeps the verdict honest
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.5))], {"sc": eq_scenario(start=0, replicates=1)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.1, 0.9, 0.1, 0.9], noise=0.0, se=1e-6))
    (t,) = trend(res)
    assert t.se > 0.1 and t.verdict.value != "holds"


def test_the_tolerance_of_the_scenario_sets_the_band_and_one_check_per_quantity():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.02}),
              claim("d", 2, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.02}),
              claim("e", 3, sym("h2_eq"), num(0.5), tolerance={"abs": 0.5})],
             {"sc": eq_scenario(replicates=4, tolerance={"rel": 0.2})}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.55, 0.55, 0.55], noise=0.001))
    ts = trend(res)
    assert sorted(t.provenance["check"] for t in ts) == ["claim c.equilibrium[V_Aeq]",
                                                         "claim e.equilibrium[h2_eq]"]
    assert all(t.tolerance["rel"] == 0.2 for t in ts)


def test_a_claim_not_at_equilibrium_adds_no_check():
    p = plan([claim("c", 1, sym("V_A"), num(0.5), for_={"t": "generations"}, tolerance={"abs": 0.2})],
             {"sc": eq_scenario()}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.5, 0.5, 0.5]))
    assert trend(res) == [] and own(res, "c").verdict.value == "holds"


def test_the_window_is_one_request_in_the_requirements_and_shared_by_both_checks():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55))], {"sc": eq_scenario(replicates=2)}, EQ_SYMBOLS)
    studies = E.Engine(p).requirements()
    assert len(studies) == 2
    ms = studies[0].spec["measurements"]
    assert len(ms) == 1 and ms[0]["on"] == {"generation": [1, 2, 3]}


def test_an_absolute_tolerance_serves_a_quantity_whose_equilibrium_value_is_zero():
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.0), tolerance={"abs": 0.01})],
             {"sc": eq_scenario(replicates=6, tolerance={"abs": 0.01})}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.0, 0.0, 0.0, 0.0], noise=0.001, se=0.001))
    (t,) = trend(res)
    assert t.tolerance == {"abs": 0.01} and t.band == pytest.approx(0.01) and t.verdict.value == "holds"


def test_from_may_be_given_per_profile():
    sc = Scenario("s", profiles={"toy": {}, "full": {}}, equilibrium={"from": {"toy": 2, "full": 12}})
    assert sc.equilibrium_from("toy") == 2 and sc.equilibrium_from("full") == 12
    assert Scenario.from_dict("s", sc.to_dict()).equilibrium == sc.equilibrium
    for bad in ({"toy": 2}, {"toy": 2, "full": 1, "huge": 3}, {"toy": 2, "full": 1.5}, {}):
        with pytest.raises(ValueError, match="equilibrium"):
            Scenario("s", profiles={"toy": {}, "full": {}}, equilibrium={"from": bad})
    p = plan([claim("c", 1, sym("V_Aeq"), num(0.55), tolerance={"abs": 0.01})],
             {"sc": eq_scenario(start={"toy": 2})}, EQ_SYMBOLS)
    _, res, fake = run(p, world([0.5, 0.9, 0.55, 0.55], noise=0.0))
    assert ("var(g)", {"generation": [2, 3]}) in fake.seen and own(res, "c").lhs == pytest.approx(0.55)


# -- constants get no no-trend record ----------------------------------------------------------------

CONST_SYMBOLS = EQ_SYMBOLS + [
    {"id": "K_eq", "tex": r"K", "bindings": {"psgs": "sum(2*p*q*beta**2; over=sites)"},
     "on": {"generation": "eq"}},
    {"id": "n_now", "tex": r"N", "bindings": {"psgs": "sum(p_now*beta; over=sites)"},
     "on": {"generation": "eq"}},
]


def const_world(va, k=0.55, noise=1e-4):
    base = world(va, noise=noise)

    @listed
    def fn(text, on, spec, rng):
        if text.startswith("sum(2 * p * q"):
            return per_gen([k] * len(va), [0.0] * len(va))
        if text.startswith("sum(p_now"):
            return per_gen(np.asarray(va, dtype=float), [0.01] * len(va))
        return base(text, on, spec, rng)
    return fn


def test_a_quantity_made_of_founder_constants_gets_no_no_trend_record():
    p = plan([claim("c", 1, sym("V_Aeq"), sym("K_eq"), tolerance={"abs": 0.02})],
             {"sc": eq_scenario(replicates=6)}, CONST_SYMBOLS)
    _, res, _ = run(p, const_world([0.5, 0.55, 0.55, 0.55]))
    (t,) = trend(res)
    assert t.provenance["check"] == "claim c.equilibrium[V_Aeq]"      # K_eq (p, q, beta) has none


def test_a_cohort_quantity_still_gets_its_no_trend_record():
    p = plan([claim("c", 1, sym("V_Aeq"), sym("n_now"), tolerance={"abs": 0.02})],
             {"sc": eq_scenario(replicates=6)}, CONST_SYMBOLS)
    _, res, _ = run(p, const_world([0.5, 0.55, 0.55, 0.55]))
    assert sorted(t.provenance["check"] for t in trend(res)) == [
        "claim c.equilibrium[V_Aeq]", "claim c.equilibrium[n_now]"]


# -- the status of an assumption that declares equilibrium ---------------------------------------------

def eq_plan(**scen):
    a = assumption("AM-equilibrium", 0.5, checks={"equilibrium": True})
    c = claim("c", 1, sym("V_Aeq"), num(0.55), rests_on=["AM-equilibrium"], tolerance={"abs": 0.05})
    return plan([a, c], {"sc": eq_scenario(replicates=6, **scen)}, EQ_SYMBOLS)


def test_the_assumption_holds_when_every_no_trend_check_holds():
    _, res, _ = run(eq_plan(), world([0.5, 0.55, 0.55, 0.55], noise=0.001))
    assert own(res, "c").rests_on == {"AM-equilibrium": "holds"}


def test_the_assumption_is_violated_when_a_trend_is_violated():
    _, res, _ = run(eq_plan(), world([0.5, 0.50, 0.55, 0.60], noise=0.001))
    r = own(res, "c")
    assert r.rests_on == {"AM-equilibrium": "violated"} and r.verdict.value == "holds"


def test_the_assumption_is_inconclusive_when_the_run_cannot_say():
    p = plan([assumption("AM-equilibrium", 0.5, checks={"equilibrium": True}),
              claim("c", 1, sym("V_Aeq"), num(0.55), rests_on=["AM-equilibrium"], tolerance={"abs": 0.1})],
             {"sc": eq_scenario(replicates=1)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.55, 0.55, 0.55], noise=1e-4, se=0.05))
    assert own(res, "c").rests_on == {"AM-equilibrium": "inconclusive"}


def test_an_assumption_without_the_key_stays_not_evaluated():
    p = plan([assumption("AM-equilibrium", 0.5),
              claim("c", 1, sym("V_Aeq"), num(0.55), rests_on=["AM-equilibrium"], tolerance={"abs": 0.05})],
             {"sc": eq_scenario(replicates=6)}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.5, 0.55, 0.55, 0.55], noise=0.001))
    assert own(res, "c").rests_on == {"AM-equilibrium": "not_evaluated"}


def test_the_status_is_per_scenario():
    sc2 = eq_scenario(replicates=6, start=2)
    p = plan([assumption("AM-equilibrium", 0.5, checks={"equilibrium": True}),
              claim("c", 1, sym("V_Aeq"), num(0.55), scenarios=("sc", "sc2"), rests_on=["AM-equilibrium"],
                    tolerance={"abs": 0.1})],
             {"sc": eq_scenario(replicates=6, start=1), "sc2": sc2}, EQ_SYMBOLS)
    _, res, _ = run(p, world([0.3, 0.45, 0.55, 0.55], noise=0.001))
    by_sc = {r.scenario: r.rests_on for r in res if r.subject == {"type": "claim", "id": "c"}
             and "equilibrium_trend" not in r.flags}
    assert by_sc == {"sc": {"AM-equilibrium": "violated"}, "sc2": {"AM-equilibrium": "holds"}}
