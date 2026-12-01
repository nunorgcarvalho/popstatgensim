"""The check engine on hand-written plans, with a fake executor (no simulation): requirements,
leaves and symbol bindings, verdicts, per-relation scope, diagnosis, conditional claims, sweeps,
errors and exit status."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core.records import Measurement
from popstatgensim.quantities import format as qformat
from popstatgensim.study import digest

# -- plan building --------------------------------------------------------------------------------


def sheet(n=100, assort=None):
    pop = {"genome": {"kind": "unlinked_sites", "n_sites": 20},
           "founders": {"kind": "independent", "n": n},
           "traits": {"traits": [{"name": "y", "components": [
               {"kind": "additive", "var": 0.5}, {"kind": "noise", "var": 0.5}]}]},
           "seed": {"project": 1},
           "schedule": [{"generations": 3}]}
    if assort is not None:
        pop["schedule"] = [{"generations": 1}, {"generations": 3, "mating": {
            "assortment": {"on": "y", "r": assort}}}]
    return {"population": pop}


def scenario(n=100, replicates=4, assort=None):
    return {"kind": "simulation", "profiles": {"toy": sheet(n, assort)}, "replicates": replicates}


def assumption(label, pos, checks=None, expect=None, **kw):
    return {"position": pos, "section": None, "kind": "assumption", "label": label,
            "anchor": {"kind": "box", "value": label}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "assumption_kind": kw.get("kind", "assumption"),
            "statement": "", "start": pos, "ends": kw.get("ends", {"kind": "never"}),
            "conditional_ends": [], "checks": checks or {}, "justifies": [],
            "expect": expect or {}, "structural": kw.get("structural", {}), "excluded": False}


def claim(label, pos, lhs, rhs, *, relation="=", scenarios=("sc",), rests_on=(), methods=("simulation",),
          options=None, for_=None, in_force=None, tolerance=None, kind="quantitative"):
    d = {"position": pos, "section": None, "kind": "claim", "label": label,
         "anchor": {"kind": "label", "value": label}, "quote": None, "status": "active",
         "reason": None, "scope_as_of": None, "claim_kind": kind, "relation": relation,
         "lhs": lhs, "rhs": rhs, "for": for_ or {}, "scenarios": list(scenarios),
         "rests_on": list(rests_on), "methods": list(methods), "tolerance": tolerance or {},
         "options": options or {}}
    if in_force is not None:
        d["in_force"] = in_force
    return d


def sym(name, **kw):
    return {"type": "sym", "name": name, **kw}


def op(name, *args):
    return {"type": "op", "op": name, "args": list(args)}


def num(v):
    return {"type": "num", "value": v}


SYMBOLS = [
    {"id": "rho_g", "tex": r"\rhogt", "bindings": {"psgs": "corr(g[i], g[j]; pairs=mates)"},
     "on": {"generation": "t"}},
    {"id": "rho_y", "tex": r"\rho_y", "bindings": {"psgs": "corr(y[i], y[j]; pairs=mates)"},
     "on": {"generation": "t"}},
    {"id": "V_A", "tex": r"\VAt", "bindings": {"psgs": "var(g)"}, "on": {"generation": "t"}},
    {"id": "V_Y", "tex": r"\VYt", "bindings": {"psgs": "var(y)"}, "on": {"generation": "t"}},
    {"id": "V_A0", "tex": r"\VAo", "bindings": {"psgs": "var(g)"}, "on": {"generation": 0}},
    {"id": "n_f", "tex": "N", "bindings": {"spec": "population.founders.n"}},
    {"id": "nobind", "tex": "Q", "bindings": {"pathmgr": {"symbol": "Q"}}},
    {"id": "pi", "tex": r"\pi_{ij}", "bindings": {"psgs": "pi_hat"}},
    {"id": "VA_scalar", "tex": "V_A", "bindings": {"psgs": "var(g)"}},
]


def plan(items, scenarios=None, symbols=SYMBOLS, tolerance=None):
    return {"schema": "psgs.plan/1", "document": {}, "conventions": {},
            "tolerance": tolerance or {}, "relation_sets": {}, "symbols": copy.deepcopy(symbols),
            "scenarios": scenarios or {"sc": scenario()}, "items": items}


# -- a fake executor --------------------------------------------------------------------------------

class Fake:
    """Answers each requested quantity with ``fn(text, on, spec, rng)`` -> dict of Measurement
    fields (``value``, ``se``, ``se_method``, ``index``), or None for an error."""

    def __init__(self, fn):
        self.fn = fn
        self.errors = []
        self.seen = []

    def run(self, studies):
        out = []
        for spec in studies:
            sid = digest(spec)
            rng = np.random.default_rng(spec["population"]["seed"] % (2 ** 32))
            for m in spec["measurements"]:
                text = qformat(m["quantity"])
                self.seen.append((text, m["on"]))
                rec = self.fn(text, m["on"], spec, rng)
                if rec is None:
                    self.errors.append({"study": sid, "id": m["id"], "error": "cannot serve it"})
                    continue
                out.append(Measurement(id=m["id"], quantity=m["quantity"], on=m["on"],
                                       provenance={"study": sid}, **rec))
        return out


GENS = [0, 1, 2, 3]


def per_gen(values, se=None):
    rec = {"value": list(values), "index": {"name": "generation", "labels": GENS[:len(values)]},
           "se_method": "jackknife"}
    rec["se"] = list(se) if se is not None else [0.01] * len(values)
    return rec


def am_world(bias=0.0, noise=0.001):
    """rho_g = rho_y V_A / V_Y (+ bias) per generation, with replicate noise."""
    def fn(text, on, spec, rng):
        va = np.array([0.5, 0.52, 0.55, 0.57])
        vy = va + 0.5
        ry = np.array([0.0, 0.5, 0.5, 0.5])
        if text == "var(g)":
            return per_gen(va + rng.normal(0, 1e-4, 4)) if on.get("generation") == "each" else \
                {"value": 0.5, "se": 0.01, "se_method": "analytic"}
        if text == "var(y)":
            return per_gen(vy)
        if text == "corr(y[i], y[j]; pairs=mates)":
            return per_gen(ry)
        if text == "corr(g[i], g[j]; pairs=mates)":
            return per_gen(ry * va / vy + bias + rng.normal(0, noise, 4))
        raise AssertionError(text)
    return fn


RHOG_RHS = op("mul", sym("rho_y"), op("div", sym("V_A"), sym("V_Y")))


def run(p, fn, profile="toy"):
    eng = E.Engine(p, profile)
    fake = Fake(fn)
    return eng, eng.run(fake), fake


def by(results, sid, check=None, scenario=None):
    out = [r for r in results if r.subject["id"] == sid and (check is None or r.check.value == check)
           and (scenario is None or r.scenario == scenario)]
    assert out, f"no result for {sid}"
    return out[0] if len(out) == 1 else out


# -- paths and requirements -------------------------------------------------------------------------

def test_spec_paths():
    s = {"population": {"schedule": [{"generations": 1}, {"generations": 2, "mating": {"r": 0.1}}],
                        "traits": [{"name": "y", "v": 1}]}}
    assert E.get_path(s, "population.schedule[-1].mating.r") == 0.1
    assert E.get_path(s, "population.traits[name=y].v") == 1
    E.set_path(s, "population.schedule[0].generations", 5)
    assert s["population"]["schedule"][0]["generations"] == 5
    with pytest.raises(E.EngineError, match="no field"):
        E.set_path(s, "population.schedul[0].generations", 5)


def test_requirements_one_study_per_replicate_holding_every_request():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"})],
             {"sc": scenario(replicates=3)})
    eng = E.Engine(p)
    studies = eng.requirements()
    assert len(studies) == 3 and len({s.id for s in studies}) == 3
    assert len({s.spec["population"]["seed"] for s in studies}) == 3
    texts = {m["quantity"] if isinstance(m["quantity"], str) else qformat(m["quantity"])
             for m in studies[0].spec["measurements"]}
    assert texts == {"corr(g[i], g[j]; pairs=mates)", "corr(y[i], y[j]; pairs=mates)",
                     "var(g)", "var(y)"}
    assert all(m["on"] == {"generation": "each"} for m in studies[0].spec["measurements"])
    d = E.requirements_to_dict(studies, "toy")
    back, prof = E.requirements_from_dict(d)
    assert prof == "toy" and [s.id for s in back] == [s.id for s in studies]


def test_claim_replicates_option_raises_the_count():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    options={"replicates": 6})], {"sc": scenario(replicates=2)})
    assert len(E.Engine(p).requirements()) == 6


# -- claims: verdicts and diagnosis ----------------------------------------------------------------

def test_claim_over_generations_holds_and_is_confirmed():
    a = assumption("A", 0.5, checks={"structural": {"named": "mating.is_random", "args": {"phase": "all"}}})
    p = plan([a, claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                       rests_on=["A"], tolerance={"abs": 0.01})])
    _, res, _ = run(p, am_world())
    r = by(res, "c")
    assert r.verdict.value == "holds" and r.diagnosis.value == "confirmed"
    assert [row["label"] for row in r.table] == GENS
    assert r.figure["kind"] == "series" and r.rests_on == {"A": "holds"}
    assert r.in_force == ["A"]


def test_claim_with_a_wrong_rhs_is_a_discrepancy():
    a = assumption("A", 0.5, checks={"structural": {"named": "mating.is_random", "args": {"phase": "all"}}})
    p = plan([a, claim("c", 1, sym("rho_g"), sym("rho_y"), for_={"t": "generations"},
                       rests_on=["A"], tolerance={"abs": 0.01})])
    _, res, _ = run(p, am_world())
    r = by(res, "c")
    assert r.verdict.value == "violated" and r.diagnosis.value == "discrepancy"
    assert E.exit_status(res) == 1


def test_violated_rests_on_explains_and_expected_flag():
    pred = {"named": "mating.is_random", "args": {"phase": "all"}}
    for expect, flag in (({}, False), ({"sc": "violated"}, True)):
        a = assumption("A", 0.5, checks={"structural": pred}, expect=expect)
        p = plan([a, claim("c", 1, sym("rho_g"), sym("rho_y"), for_={"t": "generations"},
                           rests_on=["A"], tolerance={"abs": 0.01})],
                 {"sc": scenario(assort=0.5)})
        _, res, _ = run(p, am_world())
        r = by(res, "c")
        assert r.diagnosis.value == "explained" and ("expected" in r.flags) is flag
        assert "violation_study" in r.flags
        s = by(res, "A", "structural")
        assert s.verdict.value == "violated"
        assert ("expected_violation" if flag else "unexpected_violation") in s.flags
        assert E.exit_status(res) == (0 if flag else 1)


def test_holds_despite_a_violated_assumption():
    a = assumption("A", 0.5, checks={"structural": {"named": "mating.is_random", "args": {"phase": "all"}}},
                   expect={"sc": "violated"})
    p = plan([a, claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                       rests_on=["A"], tolerance={"abs": 0.01})], {"sc": scenario(assort=0.5)})
    _, res, _ = run(p, am_world())
    assert by(res, "c").diagnosis.value == "holds_despite"


def test_default_tolerance_is_the_plans():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    options={"generations": {"from": 1}})],
             tolerance={"exact": {"rel": 0.5}})
    _, res, _ = run(p, am_world(bias=0.05))
    r = by(res, "c")
    assert r.tolerance["rel"] == 0.5 and r.verdict.value == "holds"
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    options={"generations": {"from": 1}})])
    _, res, _ = run(p, am_world(bias=0.05))
    assert by(res, "c").verdict.value == "violated"


def test_generations_option_restricts_labels():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    options={"generations": [2, 3]}, tolerance={"abs": 0.01})])
    _, res, _ = run(p, am_world())
    assert [row["label"] for row in by(res, "c").table] == [2, 3]


def test_index_bindings_select_and_shift():
    # V_A^{(t+1)} against V_A^{(t)} + 0.02ish; and t=0 selection by a literal
    p = plan([claim("c", 1, sym("V_A", indices={"t": "t+1"}), sym("V_A"),
                    for_={"t": "generations"}, tolerance={"abs": 0.05}, options={"aggregate": "mean"}),
              claim("d", 2, sym("V_A", indices={"t": "0"}), num(0.5), tolerance={"abs": 0.01})])
    _, res, _ = run(p, am_world())
    assert by(res, "c").verdict.value == "holds"
    assert by(res, "d").verdict.value == "holds"
    assert by(res, "c").lhs == pytest.approx(np.mean([0.52, 0.55, 0.57]), abs=1e-3)


def test_aggregate_mean_and_scalar_interval_figure():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    options={"aggregate": "mean"}, tolerance={"abs": 0.01})])
    _, res, _ = run(p, am_world())
    r = by(res, "c")
    assert r.verdict.value == "holds" and isinstance(r.deviation, float)


def test_spec_bound_symbol_and_scalar_claim():
    p = plan([claim("c", 1, sym("n_f"), num(100), tolerance={"abs": 0.5}),
              claim("d", 2, sym("n_f"), num(99), tolerance={"abs": 0.5})])
    _, res, _ = run(p, am_world())
    assert by(res, "c").verdict.value == "holds"
    assert by(res, "d").verdict.value == "violated"


def test_inequality_claim():
    p = plan([claim("c", 1, sym("V_A"), sym("rho_y"), relation=">", for_={"t": "generations"}),
              claim("d", 2, sym("rho_y"), sym("V_A"), relation=">", for_={"t": "generations"})])
    _, res, _ = run(p, am_world())
    assert by(res, "c").verdict.value == "holds"
    assert by(res, "d").verdict.value == "violated"


# -- one replicate: propagated within-run errors ---------------------------------------------------

def test_one_replicate_propagates_within_run_errors():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    tolerance={"abs": 0.1})], {"sc": scenario(replicates=1)})
    _, res, _ = run(p, am_world())
    r = by(res, "c")
    assert r.verdict.value == "holds" and r.replicates == 1
    assert any("one replicate" in m for m in r.messages)
    p = plan([claim("c", 1, sym("rho_g"), op("add", RHOG_RHS, num(0.3)), for_={"t": "generations"},
                    tolerance={"abs": 0.1})], {"sc": scenario(replicates=1)})
    _, res, _ = run(p, am_world())
    assert by(res, "c").verdict.value == "violated"


def test_one_replicate_without_errors_is_inconclusive():
    def fn(text, on, spec, rng):
        return {"value": 0.5, "se": None, "se_method": "none"}

    p = plan([claim("c", 1, {"type": "call", "name": "M_e", "args": [], "options": {}}, num(0.5))],
             {"sc": scenario(replicates=1)})
    _, res, _ = run(p, fn)
    assert by(res, "c").verdict.value == "inconclusive"


# -- the plain text route, select= ---------------------------------------------------------------

def test_statistic_leaves_and_select():
    def fn(text, on, spec, rng):
        if text.startswith("hw_departure"):
            return {"value": [0.1, 0.002 + rng.normal(0, 1e-4), 0.5],
                    "index": {"name": "component", "labels": ["sum_beta2_a", "mean_a_kk", "max_abs_a_kk"]},
                    "se": None, "se_method": "none"}
        if text == "mean(Theta_hat; pairs=mates, members=parents)":
            assert on == {"generation": -1}
            return {"value": 0.001 + rng.normal(0, 1e-4), "se": 0.0, "se_method": "exact"}
        raise AssertionError(text)

    a = assumption("R", 1, kind="approximation", expect={"sc": "holds"}, checks={"derived": [
        {"lhs": {"expr": "mean(Theta_hat; pairs=mates, members=parents)"}, "rhs": {"expr": "0"},
         "on": {"generation": -1}},
        {"lhs": {"expr": "hw_departure(; trait=y, select=mean_a_kk)"}, "rhs": {"expr": "0"}}]})
    _, res, fake = run(plan([a]), fn)
    rs = by(res, "R", "derived")
    assert [r.verdict.value for r in rs] == ["holds", "holds"]
    assert rs[0].tolerance["abs"] == 0.01                   # the plan's zero band
    assert ("hw_departure(; trait=y)", {"generation": -1}) in fake.seen     # select= is the engine's, not sent


# -- per-relation scope (D-0034) -------------------------------------------------------------------

def relation_world(claim_wrong_for=("mates",), assumption_wrong_for=("mates",)):
    rels = ["mates", "parent_offspring", "full_siblings"]

    def fn(text, on, spec, rng):
        if text.startswith("corr(g[i], e[j]"):
            vals = [0.2 if r in assumption_wrong_for else rng.normal(0, 1e-4) for r in rels]
        elif text.startswith("cov(y[i], y[j]"):
            vals = [0.3 if r in claim_wrong_for else 0.25 + rng.normal(0, 1e-4) for r in rels]
        else:
            raise AssertionError(text)
        return {"value": vals, "index": {"name": "relation", "labels": rels},
                "se": [0.01] * 3, "se_method": "jackknife"}
    return fn


def relation_plan(except_pairs):
    a = assumption("GE", 1, checks={"derived": [
        {"lhs": {"expr": "corr(g[i], e[j]; pairs=nuclear_family)"}, "rhs": {"expr": "0"}}]},
        expect={"sc": "holds"})
    c = claim("c", 2, {"type": "stat", "stat": "cov", "args": [sym("y", role="i"), sym("y", role="j")],
                       "options": {"pairs": "nuclear_family"}}, num(0.25),
              rests_on=["GE"], tolerance={"abs": 0.01},
              in_force=[{"id": "GE", "status": "active", "except_pairs": except_pairs, "structural": {}}])
    return plan([a, c])


def test_relation_rows_without_a_partial_end_are_explained():
    _, res, _ = run(relation_plan([]), relation_world())
    a = by(res, "GE", "derived")
    assert a.verdict.value == "violated"
    c = by(res, "c")
    assert c.verdict.value == "violated" and c.diagnosis.value == "explained"
    rows = {r["label"]: r for r in c.table}
    assert rows["mates"]["diagnosis"] == "explained"
    assert rows["full_siblings"]["diagnosis"] == "holds_despite"


def test_partial_end_makes_the_assumption_not_apply_to_those_pairs():
    _, res, _ = run(relation_plan(["mates"]), relation_world())
    a = by(res, "GE", "derived")
    rows = {r["label"]: r for r in a.table}
    assert "not_in_force" in rows["mates"]["flags"] and a.verdict.value == "holds"
    c = by(res, "c")
    crow = {r["label"]: r for r in c.table}
    assert crow["mates"]["rests_on"] == {} and crow["mates"]["diagnosis"] == "discrepancy"
    assert crow["full_siblings"]["rests_on"] == {"GE": "holds"}
    assert c.diagnosis.value == "discrepancy"
    assert any("not in force for the pairs mates" in m for m in c.messages)


def test_partial_end_with_the_claim_holding_for_mates():
    _, res, _ = run(relation_plan(["mates"]), relation_world(claim_wrong_for=()))
    c = by(res, "c")
    assert c.verdict.value == "holds" and c.diagnosis.value == "confirmed"


def test_in_force_structural_verdict_is_position_dependent():
    pred = {"named": "mating.is_random", "args": {"phase": "all"}}
    a = assumption("A", 0.5, checks={"structural": pred})
    c = claim("c", 1, sym("rho_g"), sym("rho_y"), for_={"t": "generations"}, rests_on=["A"],
              tolerance={"abs": 0.01},
              in_force=[{"id": "A", "status": "active", "except_pairs": [],
                         "structural": {"sc": {"verdict": "violated", "because": []}}}])
    _, res, _ = run(plan([a, c]), am_world())          # random mating: the predicate holds
    assert by(res, "A", "structural").verdict.value == "holds"
    assert by(res, "c").diagnosis.value == "explained"


# -- conditional claims ----------------------------------------------------------------------------

def conditional_world(scale=1.0):
    def fn(text, on, spec, rng):
        if text.startswith("slope("):
            return {"value": [rng.normal(0, 1e-3), 0.5 * scale + rng.normal(0, 1e-3)],
                    "index": {"name": "coefficient", "labels": ["intercept", "pi_hat"]},
                    "se": [0.001, 0.001], "se_method": "jackknife"}
        if text.startswith("sd("):
            return {"value": 0.2, "se": 0.01, "se_method": "jackknife"}
        if text == "var(g)":
            return {"value": 0.5 + rng.normal(0, 1e-4), "se": 0.01, "se_method": "analytic"}
        raise AssertionError(text)
    return fn


def test_conditional_claim_flips():
    lhs = op("mul", sym("y", role="i"), sym("y", role="j"))
    rhs = op("mul", sym("VA_scalar"), sym("pi"))
    c = claim("c", 1, lhs, rhs, options={"mode": "conditional", "pairs": "close_family"},
              tolerance={"rel": 0.05})
    eng, res, fake = run(plan([c]), conditional_world())
    assert by(res, "c").verdict.value == "holds"
    assert any(t.startswith("slope(y[i] * y[j] ~ pi_hat; pairs=close_family)") for t, _ in fake.seen)
    _, res, _ = run(plan([c]), conditional_world(scale=1.5))
    assert by(res, "c").verdict.value == "violated"


# -- sweeps ----------------------------------------------------------------------------------------

def sweep_world(fn_of_n):
    def fn(text, on, spec, rng):
        n = spec["population"]["founders"]["n"]
        if text.startswith("mean(Theta_hat"):
            return {"value": fn_of_n(n) + rng.normal(0, 1e-4), "se": 0.0, "se_method": "exact"}
        if text == "count(y)":
            return {"value": float(n), "se": 0.0, "se_method": "exact"}
        raise AssertionError(text)
    return fn


def sweep_plan(driver=None):
    blk = {"parameter": {"population.founders.n": [25, 50, 100, 200, 400]}, "replicates": 3,
           "targets": ["R.derived"]}
    if driver:
        blk["driver"] = driver
    big = assumption("Big", 1, checks={"sensitivity": blk}, expect={"sc": "holds"})
    r = assumption("R", 2, kind="approximation", checks={"derived": [
        {"lhs": {"expr": "mean(Theta_hat; pairs=mates)"}, "rhs": {"expr": "0"}}]})
    return plan([big, r], {"sc": scenario(n=400, replicates=3)})


def test_sweep_trips_between_and_margin():
    eng, res, fake = run(sweep_plan("1/(2*count(y))"), sweep_world(lambda n: 0.8 / n))
    s = by(res, "Big", "sensitivity")
    assert s.verdict.value == "holds"
    curve = s.figure["data"]["targets"]["R.derived[0]"]
    assert curve["trips_between"] == [100, 50]
    assert 50 < curve["trips_at"] < 100 and curve["margin"] == pytest.approx(400 / curve["trips_at"])
    assert [row["driver"] for row in s.table] == pytest.approx([1 / 50, 1 / 100, 1 / 200, 1 / 400, 1 / 800])
    assert len(eng.requirements()) == 3 + 5 * 3
    assert any("margin" in m for m in s.messages)


def test_sweep_flips_when_the_target_fails_at_the_scenario():
    _, res, _ = run(sweep_plan(), sweep_world(lambda n: 8.0 / n))
    s = by(res, "Big", "sensitivity")
    assert s.verdict.value == "violated"
    assert "unexpected_violation" in s.flags


def test_sweep_nothing_trips():
    _, res, _ = run(sweep_plan(), sweep_world(lambda n: 0.0))
    s = by(res, "Big", "sensitivity")
    assert "nothing trips" in s.messages[0]


# -- errors and what cannot be judged ---------------------------------------------------------------

def test_errors_not_applicable_and_not_run():
    def fn(text, on, spec, rng):
        return None if text == "var(y)" else am_world()(text, on, spec, rng)

    p = plan([
        claim("served", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"}),
        claim("unbound", 2, sym("nobind"), num(0)),
        claim("unknown", 3, {"type": "call", "name": "no_such_fn", "args": [], "options": {}}, num(0)),
        claim("qual", 4, num(0), num(0), kind="qualitative"),
        claim("ped", 5, num(0), num(0), methods=["pedigree"], scenarios=["fig"]),
        claim("nosim", 6, num(0), num(0), scenarios=["fig"]),
    ], {"sc": scenario(), "fig": {"kind": "pedigree", "spec": {"schema": "psgs.pedigree/1",
                                                                 "individuals": []}}})
    _, res, _ = run(p, fn)
    r = by(res, "served")
    assert r.verdict.value == "error" and any("var(y)" in m and "cannot serve" in m for m in r.messages)
    assert by(res, "unbound").verdict.value == "not_applicable"
    assert "no psgs binding" in by(res, "unbound").reason
    assert by(res, "unknown").verdict.value == "error"
    assert by(res, "qual").verdict.value == "not_applicable"
    assert by(res, "ped").verdict.value == "not_run"
    assert by(res, "nosim").verdict.value == "not_applicable"
    assert E.exit_status(res) == 1


def test_exit_status_strict():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    tolerance={"abs": 0.005})])
    _, res, _ = run(p, am_world(noise=0.02))
    assert by(res, "c").verdict.value == "inconclusive"
    assert E.exit_status(res) == 0 and E.exit_status(res, strict=True) == 1


def test_results_are_json_records():
    from popstatgensim.checks.core.records import CheckResult, to_json
    import json

    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"})])
    _, res, _ = run(p, am_world())
    for r in res:
        back = CheckResult.from_dict(json.loads(to_json(r)))
        assert back.verdict == r.verdict and back.subject == r.subject


def test_judge_is_pure_on_stored_records():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    tolerance={"abs": 0.01})])
    eng = E.Engine(p)
    studies = eng.requirements()
    recs = Fake(am_world()).run([s.spec for s in studies])
    stored = [m.to_dict() for m in recs]
    a = E.Engine(p).judge(stored, studies)
    b = E.Engine(p).judge(stored, studies)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    assert by(a, "c").verdict.value == "holds"
