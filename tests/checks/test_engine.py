"""The check engine on hand-written plans, with a fake executor (no simulation): requirements,
leaves and symbol bindings, verdicts, per-relation scope, diagnosis, conditional claims, sweeps,
errors and exit status."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core.records import Measurement, MeasurementError
from popstatgensim.checks.executors import RunResult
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


def scenario(n=100, replicates=6, assort=None):
    return {"kind": "simulation", "scales": {"toy": sheet(n, assort)}, "replicates": replicates}


def assumption(label, pos, checks=None, expect=None, **kw):
    return {"position": pos, "section": None, "kind": "assumption", "label": label,
            "anchor": {"kind": "box", "value": label}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "assumption_kind": kw.get("kind", "assumption"),
            "statement": "", "start": pos, "ends": kw.get("ends", {"kind": "never"}),
            "conditional_ends": [], "checks": checks or {}, "justifies": [],
            "expect": expect or {}, "structural": kw.get("structural", {}), "excluded": False,
            "decided_by": kw.get("decided_by")}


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

    def __init__(self, fn, silent=()):
        self.fn = fn
        self.seen = []
        self.silent = silent                 # request texts for which nothing at all is returned

    def run(self, studies):
        out, errors = [], []
        for spec in studies:
            sid = digest(spec)
            rng = np.random.default_rng(spec["population"]["seed"]["value"] % (2 ** 32))
            for m in spec["measurements"]:
                text = qformat(m["quantity"])
                self.seen.append((text, m["on"]))
                if text in self.silent:
                    continue
                rec = self.fn(text, m["on"], spec, rng)
                if rec is None:
                    errors.append(MeasurementError(sid, m["id"], "cannot serve it"))
                    continue
                out.append(Measurement(id=m["id"], quantity=m["quantity"], on=m["on"],
                                       provenance={"study": sid}, **rec))
        return RunResult(out, errors)


GENS = [0, 1, 2, 3]


def per_gen(values, se=None):
    rec = {"value": list(values), "index": {"name": "generation", "labels": GENS[:len(values)]},
           "se_method": "jackknife"}
    rec["se"] = list(se) if se is not None else [0.01] * len(values)
    return rec


def listed(fn):
    """A world that serves a list of generations as it serves ``each``, keeping the listed ones."""
    def wrapped(text, on, spec, rng):
        gens = on.get("generation")
        if not isinstance(gens, list):
            return fn(text, on, spec, rng)
        rec = fn(text, {**on, "generation": "each"}, spec, rng)
        if rec.get("index", {}).get("name") != "generation":
            return rec
        keep = [k for k, g in enumerate(rec["index"]["labels"]) if g in gens]
        out = {**rec, "value": [rec["value"][k] for k in keep],
               "index": {"name": "generation", "labels": [rec["index"]["labels"][k] for k in keep]}}
        if isinstance(rec.get("se"), list):
            out["se"] = [rec["se"][k] for k in keep]
        return out
    return wrapped


def am_world(bias=0.0, noise=0.001):
    """rho_g = rho_y V_A / V_Y (+ bias) per generation, with replicate noise."""
    @listed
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


def run(p, fn, scale="toy"):
    eng = E.Engine(p, scale)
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
    assert len(studies) == 3 and len({s.digest for s in studies}) == 3
    assert len({s.spec["population"]["seed"]["value"] for s in studies}) == 3
    texts = {m["quantity"] if isinstance(m["quantity"], str) else qformat(m["quantity"])
             for m in studies[0].spec["measurements"]}
    assert texts == {"corr(g[i], g[j]; pairs=mates)", "corr(y[i], y[j]; pairs=mates)",
                     "var(g)", "var(y)"}
    assert all(m["on"] == {"generation": "each"} for m in studies[0].spec["measurements"])
    d = E.requirements_to_dict(studies, "toy")
    back, prof = E.requirements_from_dict(d)
    assert prof == "toy" and [s.digest for s in back] == [s.digest for s in studies]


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
    assert r.in_force == [{"id": "A", "status": "active", "except_pairs": [], "applies": True}]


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
    # design 4.5: with no expectation, the only claim bringing A in runs as a violation study (A
    # itself breaks it), so A's violation is part of the study; an entry that says A must hold in
    # the scenario makes it unexpected
    for expect, flag, rec_flag, code in (({}, False, "violation_study", 0),
                                         ({"sc": "holds"}, False, "unexpected_violation", 1),
                                         ({"sc": "violated"}, True, "expected_violation", 0)):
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
        assert rec_flag in s.flags
        assert E.exit_status(res) == code


def test_structural_measured_conflict_fails_the_exit_status():
    _, res, _ = run(status_plan(), status_world(0.3))
    assert any("structural_measured_conflict" in r.flags for r in res)
    assert E.exit_status(res) == 1
    # nothing else is wrong here: no error, discrepancy or unexpected violation
    rest = [r for r in res if "structural_measured_conflict" not in r.flags]
    assert E.exit_status(rest) == 0


def test_holds_despite_a_violated_assumption():
    a = assumption("A", 0.5, checks={"structural": {"named": "mating.is_random", "args": {"phase": "all"}}},
                   expect={"sc": "violated"})
    p = plan([a, claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                       rests_on=["A"], tolerance={"abs": 0.01})],
             {"sc": scenario(replicates=10, assort=0.5)})   # 10 replicates: q = 4.1 (design 4.3)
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


# -- one replicate: an exact statistic of one draw of the effects has no noise estimate -------------

def effects_world(value=0.0007, noise=0.0):
    """Statistics of the drawn effects (exact for the draw), and a pedigree-style exact count."""
    def fn(text, on, spec, rng):
        if text.startswith("mean(beta_std") or text.startswith("slope(beta"):
            if text.startswith("slope("):
                return {"value": [0.087, 0.92], "index": {"name": "coefficient",
                        "labels": ["intercept", "(2 * p * q) ** (-1)"]}, "se": [0.0, 0.0],
                        "se_method": "exact"}
            return {"value": value + rng.normal(0, noise), "se": 0.0, "se_method": "exact"}
        if text.startswith("sd("):
            return {"value": 0.02, "se": 0.0, "se_method": "exact"}
        if text == "M_e":
            return {"value": 500.0, "se": 0.0, "se_method": "exact"}
        if text.startswith("fraction("):
            return {"value": value, "se": 0.0, "se_method": "exact"}
        raise AssertionError(text)
    return fn


MEAN_BETA = {"expr": "mean(beta_std; over=sites, sites=causal)"}


def test_one_replicate_zero_se_of_an_effects_draw_is_inconclusive_not_violated():
    # the mean of one draw of the effects is exact for that draw (se 0), but the claim E[beta] = 0
    # is about the distribution the effects come from: one replicate has no estimate of that noise
    c = claim("m", 1, MEAN_BETA, num(0), tolerance={"abs": 0.0005})
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), effects_world())
    r = by(res, "m")
    assert r.verdict.value == "inconclusive" and r.se is None and r.replicates == 1
    assert any("one draw of the effects" in m for m in r.messages)
    # the same numbers in a quantity that is not a draw of the effects (an exact census) are exact
    c = claim("m", 1, {"expr": "fraction(y > 0)"}, num(0), tolerance={"abs": 0.0005})
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), effects_world())
    assert by(res, "m").verdict.value == "violated"


def test_one_replicate_effects_draw_is_inconclusive_when_it_would_have_held():
    c = claim("m", 1, MEAN_BETA, num(0), tolerance={"abs": 0.01})
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), effects_world())
    assert by(res, "m").verdict.value == "inconclusive"     # a holds needs the resolution to fail


def test_effects_draw_with_replicates_is_judged_by_their_spread():
    c = claim("m", 1, MEAN_BETA, num(0), tolerance={"abs": 0.0003})
    _, res, _ = run(plan([c], {"sc": scenario(replicates=6)}), effects_world(noise=1e-4))
    r = by(res, "m")
    assert r.verdict.value == "violated" and r.se > 0 and r.df == 5


def test_a_relation_between_two_statistics_of_the_same_draw_stays_exact():
    # both sides are computed from the effects: a property of the draw, not of its distribution
    c = claim("m", 1, MEAN_BETA, {"type": "call", "name": "M_e", "args": [], "options": {}},
              relation="<")
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), effects_world())
    assert by(res, "m").verdict.value == "holds"


def test_one_replicate_function_of_the_effects_draw_against_a_number_is_inconclusive():
    # Large-Me: M_e > min, exact for the one draw; kappa_theory reads no draw and stays exact
    me = {"type": "call", "name": "M_e", "args": [], "options": {}}
    c = claim("m", 1, me, num(100), relation=">")
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), effects_world())
    assert by(res, "m").verdict.value == "inconclusive"
    _, res, _ = run(plan([c], {"sc": scenario(replicates=6)}), effects_world())
    assert by(res, "m").verdict.value == "holds"            # replicates: judged as before (se 0)
    kt = {"type": "call", "name": "kappa_theory", "args": [], "options": {}}
    c = claim("k", 1, kt, num(1.0), relation=">")
    fn = lambda text, on, spec, rng: {"value": 3.0, "se": 0.0, "se_method": "exact"}
    _, res, _ = run(plan([c], {"sc": scenario(replicates=1)}), fn)
    assert by(res, "k").verdict.value == "holds"


def test_one_replicate_exact_regression_of_an_effects_draw_is_inconclusive():
    # R37: E[beta_k^2 | p_k] = var_A / M (2 p_k q_k)^-1, judged by the fit over the sites of one draw
    k = {"indices": {"k": "k"}}
    lhs = {"type": "stat", "stat": "mean", "args": [op("pow", sym("beta", **k), num(2))],
           "options": {}, "given": [sym("p", **k)]}
    rhs = op("mul", op("div", sym("var_A_spec"), sym("M")),
             op("pow", op("mul", num(2), sym("p", **k), sym("q", **k)), num(-1)))
    syms = [*SYMBOLS,
            {"id": "var_A_spec", "tex": ["v"], "indices": {}, "bindings": {
                "spec": "population.traits.traits[name=y].components[kind=additive].var"}},
            {"id": "M", "tex": ["M"], "indices": {}, "bindings": {"spec": "population.genome.n_sites"},
             "size_of": "site"},
            *[{"id": n, "tex": [n], "indices": {"k": "site"}, "bindings": {"psgs": n}} for n in "pq"],
            {"id": "beta", "tex": ["b"], "indices": {"k": "site"}, "bindings": {"psgs": "beta"}}]
    c = claim("r37", 1, lhs, rhs, for_={"k": "sites"})
    _, res, fake = run(plan([c], {"sc": scenario(replicates=1)}, symbols=syms), effects_world())
    r = by(res, "r37")
    assert r.verdict.value == "inconclusive" and r.diagnosis is None, (r.verdict, r.reason, r.messages)
    assert any("one draw of the effects" in m for m in r.messages)
    assert all(row["se"] is None for row in r.table)


# -- an error scale that cannot be measured costs the scale, not the verdict ----------------------------

def test_a_non_finite_error_scale_leaf_degrades_to_no_error_scale():
    # N_e is infinite when no sampled pair shares an allele: 1/(2 N_e) is then not an error scale
    def fn(text, on, spec, rng):
        if text == "N_e":
            return {"value": float("inf"), "se": float("nan"), "se_method": "analytic"}
        return {"value": 0.0003 + rng.normal(0, 1e-5), "se": 1e-5, "se_method": "analytic"}

    c = claim("c", 1, {"expr": "mean(f)"}, num(0), relation="≈", tolerance={"abs": 0.01},
              options={"error_scale": "1/(2*N_e)"})
    _, res, _ = run(plan([c]), fn)
    r = by(res, "c")
    assert r.verdict.value == "holds" and r.error_scale is None
    assert any("no error scale reported" in m and "not finite" in m for m in r.messages)
    # a finite N_e reports it, as before
    def fn2(text, on, spec, rng):
        return {"value": 500.0, "se": 1.0, "se_method": "analytic"} if text == "N_e" else fn(text, on, spec, rng)

    _, res, _ = run(plan([c]), fn2)
    assert by(res, "c").error_scale == pytest.approx(0.001)


def test_a_non_finite_leaf_of_a_side_is_still_an_error():
    def fn(text, on, spec, rng):
        return {"value": float("inf"), "se": float("nan"), "se_method": "analytic"}

    c = claim("c", 1, {"type": "call", "name": "N_e", "args": [], "options": {}}, num(100.0))
    _, res, _ = run(plan([c]), fn)
    assert by(res, "c").verdict.value == "error"


# -- the plain text route, select= ---------------------------------------------------------------

def test_statistic_leaves_and_select():
    def fn(text, on, spec, rng):
        if text.startswith("x_perp_var"):
            return {"value": [0.1, 0.002 + rng.normal(0, 1e-4)],
                    "index": {"name": "side", "labels": ["m", "p"]}, "se": None, "se_method": "none"}
        if text == "mean(Theta_hat; pairs=mates, members=parents)":
            assert on == {"generation": -1}
            return {"value": 0.001 + rng.normal(0, 1e-4), "se": 0.0, "se_method": "exact"}
        raise AssertionError(text)

    a = assumption("R", 1, kind="approximation", expect={"sc": "holds"}, checks={"derived": [
        {"lhs": {"expr": "mean(Theta_hat; pairs=mates, members=parents)"}, "rhs": {"expr": "0"},
         "tolerance": {"abs": 0.01}, "on": {"generation": -1}},
        {"lhs": {"expr": "x_perp_var(; select=p)"}, "rhs": {"expr": "0"}, "tolerance": {"abs": 0.01}}]})
    _, res, fake = run(plan([a]), fn)
    rs = by(res, "R", "derived")
    assert [r.verdict.value for r in rs] == ["holds", "holds"]
    assert rs[0].tolerance == {"abs": 0.01}
    assert ("x_perp_var", {"generation": -1}) in fake.seen     # select= is the engine's, not sent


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
    # the record lists the partially revoked assumption with its pairs, not drop it (item 6 of the
    # toy run's triage)
    assert c.in_force == [{"id": "GE", "status": "active", "except_pairs": ["mates"], "applies": True}]


def test_an_assumption_out_of_force_for_every_relation_of_a_claim_is_listed_as_not_applying():
    p = relation_plan(["mates", "full_siblings", "parent_offspring"])
    _, res, _ = run(p, relation_world())
    c = by(res, "c")
    entry = c.in_force[0]
    assert entry["id"] == "GE" and entry["applies"] is False
    assert set(entry["except_pairs"]) >= {"mates", "full_siblings", "parent_offspring"}
    from popstatgensim.checks.report import build_report

    html = build_report(p, [r.to_dict() for r in res])["index.html"]
    assert "<s>GE <em>except" in html and "not in force here" in html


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
    # 8 replicates: with 4 the Student quantile is 9.2 and the intercept's spread (about 0.005 over
    # the standardized scale) is too wide to settle either way (design 4.3)
    many = {"sc": scenario(replicates=8)}
    eng, res, fake = run(plan([c], many), conditional_world())
    assert by(res, "c").verdict.value == "holds"
    assert any(t.startswith("slope(y[i] * y[j] ~ pi_hat; pairs=close_family, pool=true)") for t, _ in fake.seen)
    _, res, _ = run(plan([c], many), conditional_world(scale=1.5))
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
        {"lhs": {"expr": "mean(Theta_hat; pairs=mates)"}, "rhs": {"expr": "0"},
         "tolerance": {"abs": 0.01}}]})
    return plan([big, r], {"sc": scenario(n=400, replicates=3)})


def test_sweep_trips_between_and_margin():
    eng, res, fake = run(sweep_plan("1/(2*count(y))"), sweep_world(lambda n: 0.8 / n))
    s = by(res, "Big", "sensitivity")
    assert s.verdict.value == "holds"
    assert s.sweep["parameter"] == {"population.founders.n": [25, 50, 100, 200, 400]}
    assert s.sweep["driver"] == "1/(2*count(y))" and s.sweep["own"] == 400
    (target,) = s.sweep["targets"]
    assert target["id"] == "R.derived[0]" and target["own_verdict"] == "holds"
    assert target["trips_between"] == [100, 50]
    assert 50 < target["trips_at"] < 100 and target["margin"] == pytest.approx(400 / target["trips_at"])
    # the driver, 1/(2 N), interpolated where the tolerance trips
    assert target["trips_at_driver"] == pytest.approx(1 / (2 * target["trips_at"]))
    assert [(c["value"], c["verdict"]) for c in target["curve"]][:2] == [(25, "violated"), (50, "violated")]
    assert [c["driver"] for c in target["curve"]] == pytest.approx([1 / 50, 1 / 100, 1 / 200, 1 / 400, 1 / 800])
    assert set(target["curve"][0]) == {"value", "driver", "deviation", "se", "verdict"}
    assert [row["driver"] for row in s.table] == pytest.approx([1 / 50, 1 / 100, 1 / 200, 1 / 400, 1 / 800])
    assert s.figure["kind"] == "sweep" and s.figure["data"]["axis"] == "driver"
    pts = s.figure["data"]["targets"][0]["points"]
    assert [p["x"] for p in pts] == pytest.approx([1 / 50, 1 / 100, 1 / 200, 1 / 400, 1 / 800])
    assert all(k in pts[0] for k in ("deviation", "se", "band", "verdict"))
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
    stored = [m.to_dict() for m in recs.records]
    a = E.Engine(p).judge(stored, studies)
    b = E.Engine(p).judge(stored, studies)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    assert by(a, "c").verdict.value == "holds"


# -- the tolerance of a check predicted to be zero (ruling 1) --------------------------------------

def zero_world(value=0.001):
    def fn(text, on, spec, rng):
        return {"value": value + rng.normal(0, 1e-4), "se": 0.0, "se_method": "exact"}
    return fn


def zero_claim(lhs_text, tolerance=None, options=None, **kw):
    return claim("z", 1, {"expr": lhs_text}, num(0), tolerance=tolerance, options=options or {}, **kw)


def test_zero_band_applies_directly_to_a_corr_or_fraction():
    for text in ("corr(y[i], y[j]; pairs=mates)", "fraction(y > 0)"):
        _, res, _ = run(plan([zero_claim(text)]), zero_world())
        r = by(res, "z")
        assert r.verdict.value == "holds" and r.tolerance == {"abs": 0.01} and r.band == 0.01


def test_zero_band_of_another_statistic_needs_a_scale():
    _, res, _ = run(plan([zero_claim("mean(y)")]), zero_world())
    r = by(res, "z")
    assert r.verdict.value == "error"
    assert "not dimensionless" in r.messages[0] and "tolerance: {of:" in r.messages[0]


def test_zero_band_times_the_scale_flips_with_the_scale():
    def fn(text, on, spec, rng):
        value = {"mean(y)": 0.001, "var(y)": 1.0}[text]
        return {"value": value + rng.normal(0, 1e-5), "se": 0.0, "se_method": "exact"}

    p = plan([zero_claim("mean(y)", tolerance={"of": "var(y)"})])
    _, res, _ = run(p, fn)
    r = by(res, "z")
    assert r.verdict.value == "holds" and r.tolerance == {"rel": 0.01, "of": "var(y)"}
    assert r.band == pytest.approx(0.01, rel=1e-3)                  # zero.abs * var(y) = 0.01 * 1
    p = plan([zero_claim("mean(y)", tolerance={"of": "var(y)"})], tolerance={"zero": {"abs": 0.0005}})
    _, res, _ = run(p, fn)
    assert by(res, "z").verdict.value == "violated"                 # the plan's own zero, 0.0005 band


def test_zero_band_of_a_registered_function_declared_dimensionless(monkeypatch):
    from types import SimpleNamespace

    from popstatgensim.quantities import FUNCTIONS

    fake = SimpleNamespace(**{**vars(FUNCTIONS["N_e"]), "dimensionless": True})
    monkeypatch.setitem(FUNCTIONS, "N_e", fake)
    call = {"type": "call", "name": "N_e", "args": [], "options": {}}
    _, res, _ = run(plan([claim("z", 1, call, num(0))]), zero_world())
    assert by(res, "z").tolerance == {"abs": 0.01} and by(res, "z").verdict.value == "holds"
    monkeypatch.setitem(FUNCTIONS, "N_e", SimpleNamespace(**{**vars(fake), "dimensionless": False}))
    _, res, _ = run(plan([claim("z", 1, call, num(0))]), zero_world())
    assert by(res, "z").verdict.value == "error"


def test_the_old_correlation_key_is_an_error():
    with pytest.raises(Exception, match="unknown key 'correlation'"):
        E.Engine(plan([], tolerance={"correlation": {"abs": 0.01}}))


# -- the result record's fields (ruling 2) ----------------------------------------------------------

def test_result_carries_band_error_scale_and_replicates_needed_at_top_level():
    def fn(text, on, spec, rng):
        if text == "var(g)":
            return {"value": 0.5 + rng.normal(0, 0.05), "se": 0.01, "se_method": "analytic"}
        return {"value": 100.0, "se": 0.0, "se_method": "exact"}

    p = plan([claim("c", 1, sym("V_A0"), num(0.5), relation="≈", tolerance={"abs": 0.03},
                    options={"error_scale": "1/(2*count(y))"})])
    _, res, _ = run(p, fn)
    r = by(res, "c")
    assert r.tolerance == {"abs": 0.03} and r.band == 0.03          # the rule; the half-width
    assert r.error_scale == pytest.approx(0.005) and "error_scale" not in r.table[0]
    assert r.verdict.value == "inconclusive"
    assert r.replicates_needed and r.replicates_needed == r.table[0]["replicates_needed"]
    assert r.sweep is None and r.because == []


def test_replicates_needed_is_the_max_over_the_rows():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"},
                    tolerance={"abs": 0.005})])
    _, res, _ = run(p, am_world(noise=0.02))
    r = by(res, "c")
    needs = [row["replicates_needed"] for row in r.table if row["replicates_needed"]]
    assert len(needs) > 1 and r.replicates_needed == max(needs)
    assert isinstance(r.band, list) and len(r.band) == len(r.table)


def test_structural_result_has_its_reasons_in_because():
    pred = {"named": "mating.is_random", "args": {"phase": "all"}}
    a = assumption("A", 0.5, checks={"structural": pred}, expect={"sc": "violated"})
    res = E.Engine(plan([a], {"sc": scenario(assort=0.5)})).judge([], [])      # no simulation needed
    r = by(res, "A", "structural")
    assert r.verdict.value == "violated" and r.because and r.table == []
    assert all("reason" in b for b in r.because)


# -- the executor's result and error lines (ruling 3) ----------------------------------------------

def test_an_error_line_is_an_error_and_nothing_at_all_is_not_run():
    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"})])
    _, res, _ = run_with(p, Fake(am_world(), silent=("var(y)",)))
    r = by(res, "c")
    assert r.verdict.value == "not_run"
    assert "var(y)" in r.messages[0] and "neither a measurement nor an error" in r.messages[0]
    _, res, _ = run(p, lambda text, on, spec, rng: None if text == "var(y)" else am_world()(text, on, spec, rng))
    r = by(res, "c")
    assert r.verdict.value == "error" and "var(y)" in r.messages[0] and "cannot serve it" in r.messages[0]


def run_with(p, fake):
    eng = E.Engine(p)
    return eng, eng.run(fake), fake


def test_judge_reads_records_and_error_lines_from_one_stream():
    import json

    p = plan([claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"}, tolerance={"abs": 0.01})])
    eng = E.Engine(p)
    studies = eng.requirements()
    out = Fake(am_world(), silent=("var(y)",)).run([s.spec for s in studies])
    lines = [json.loads(json.dumps(m.to_dict())) for m in out.records]
    assert by(eng.judge(lines, studies), "c").verdict.value == "not_run"
    rid = next(m["id"] for m in studies[0].spec["measurements"] if m["quantity"]["stat"] == "var"
               and m["quantity"]["args"] == ["y"])
    err = [{"schema": "psgs.measurement_error/1", "study": s.digest, "id": rid, "error": "no data"}
           for s in studies]
    r = by(E.Engine(p).judge(lines + err, studies), "c")
    assert r.verdict.value == "error" and "no data" in r.messages[0]
    r = by(E.Engine(p).judge(lines, studies, errors=[MeasurementError(**{k: e[k] for k in
                                                                   ("study", "id", "error")}) for e in err]), "c")
    assert r.verdict.value == "error"


def test_the_executor_result_is_not_mutated_between_runs():
    from popstatgensim.checks.executors import LocalExecutor

    assert not hasattr(LocalExecutor(), "errors")
    r = RunResult()
    assert r.records == [] and r.errors == []


# -- requirements: roles, digests and content ids (ruling 4) -----------------------------------------

def test_measurement_ids_come_from_the_request_not_from_the_check():
    c1 = claim("c1", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"})
    c2 = claim("c2", 2, sym("V_A"), num(0.5), for_={"t": "generations"}, tolerance={"abs": 0.1})
    both = E.Engine(plan([c1, c2])).requirements()
    one = E.Engine(plan([c2])).requirements()
    ids = lambda st: {m["quantity"]["stat"] + str(m["quantity"]["args"]): m["id"]
                      for m in st.spec["measurements"]}
    assert ids(one[0])["var['g']"] == ids(both[0])["var['g']"]       # the same whichever check asks
    all_ids = [m["id"] for m in both[0].spec["measurements"]]
    assert len(all_ids) == len(set(all_ids)) == 4 and all(len(i) == 16 for i in all_ids)
    assert all_ids == sorted(all_ids)
    # two checks asking for var(g) share one measurement
    d = claim("d", 3, sym("V_A"), num(0.6), for_={"t": "generations"}, tolerance={"abs": 0.1})
    assert len(E.Engine(plan([c2, d])).requirements()[0].spec["measurements"]) == 1


def test_one_study_serves_several_roles_and_is_run_once():
    from popstatgensim.study import digest

    c = claim("c", 1, sym("V_A"), num(0.5), for_={"t": "generations"}, tolerance={"abs": 0.1},
              scenarios=("a", "b"))
    p = plan([c], {"a": scenario(replicates=2), "b": scenario(replicates=2)})
    studies = E.Engine(p).requirements()
    assert len(studies) == 2                                         # identical specs: shared
    assert all(len(s.digest) == 64 and s.digest == digest(s.spec) for s in studies)
    assert sorted((r.scenario, r.replicate) for s in studies for r in s.roles) == [
        ("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    fake = Fake(lambda text, on, spec, rng: {"value": 0.5, "se": 0.01, "se_method": "analytic"})
    E.Engine(p).run(fake)
    assert len(fake.seen) == 2                                       # one measurement, run once each
    d = E.requirements_to_dict(studies, "toy", "p" * 64)
    assert d["schema"] == "psgs.requirements/1" and d["plan"] == "p" * 64
    assert set(d["studies"][0]) == {"digest", "spec", "roles"}
    assert d["studies"][0]["roles"][0] == {"scenario": "a", "replicate": 0, "sweep": None}
    back, _ = E.requirements_from_dict(d)
    assert [(s.digest, [(r.scenario, r.replicate) for r in s.roles]) for s in back] == [
        (s.digest, [(r.scenario, r.replicate) for r in s.roles]) for s in studies]


def test_provenance_study_of_a_local_run_is_the_digest_of_the_complete_spec(tmp_path):
    from popstatgensim.checks.executors import LocalExecutor
    from popstatgensim.study import digest

    spec = {"schema": "psgs.study/1", **sheet(n=30), "measurements": [
        {"id": "m", "quantity": "var(y)", "on": {"generation": -1}}]}
    out = LocalExecutor().run([spec])
    assert out.errors == [] and len(out.records) == 1
    from popstatgensim.study import complete

    assert out.records[0].provenance["study"] == digest(complete(spec))


# -- labels without units (ruling 5) -----------------------------------------------------------------

def with_units(values, units, labels=GENS):
    return {"value": list(values), "n_units": list(units), "se": [0.01] * len(values),
            "se_method": "jackknife", "index": {"name": "generation", "labels": list(labels)}}


def test_a_default_on_is_the_latest_generation():
    seen = []

    def fn(text, on, spec, rng):
        seen.append(on)
        return {"value": 0.0, "se": 0.0, "se_method": "exact"}

    run(plan([claim("c", 1, {"expr": "corr(y[i], y[j]; pairs=mates)"}, num(0))]), fn)
    assert seen and all(on == {"generation": -1} for on in seen)


def test_labels_without_units_are_dropped_with_one_message():
    def fn(text, on, spec, rng):
        if text == "var(g)":                     # null with n_units 0: no mate pairs at the last
            return with_units([0.5, 0.5, 0.5, None], [100, 100, 100, 0])   # generation
        return with_units([0.5, 0.5, 0.5, 0.5], [100] * 4)

    p = plan([claim("c", 1, sym("V_A"), sym("V_Y"), for_={"t": "generations"},
                    tolerance={"abs": 0.1}, relation="≈")])
    _, res, _ = run(p, fn)
    r = by(res, "c")
    assert r.verdict.value == "holds" and [row["label"] for row in r.table] == [0, 1, 2]
    notes = [m for m in r.messages if "no units" in m]
    assert len(notes) == 1 and "var(g)" in notes[0] and "3" in notes[0]


def test_a_check_all_of_whose_labels_have_no_units_is_an_error_naming_request_and_generation():
    def fn(text, on, spec, rng):
        return with_units([None] * 4, [0] * 4)

    p = plan([claim("c", 1, sym("V_A"), num(0.5), for_={"t": "generations"})])
    _, res, _ = run(p, fn)
    r = by(res, "c")
    assert r.verdict.value == "error"
    assert "var(g)" in r.messages[0] and "no units" in r.messages[0] and "generation" in r.messages[0]
    for g in GENS:
        assert str(g) in r.messages[0]

    def scalar(text, on, spec, rng):
        return {"value": None, "n_units": 0, "se": None, "se_method": "none"}

    _, res, _ = run(plan([claim("s", 1, {"expr": "var(g)"}, num(0.5))]), scalar)
    m = by(res, "s").messages[0]
    assert by(res, "s").verdict.value == "error" and "var(g)" in m and "latest generation" in m


def test_a_nan_value_with_units_is_not_silently_dropped():
    def fn(text, on, spec, rng):
        return with_units([0.5, float("nan"), 0.5, 0.5], [100] * 4)

    _, res, _ = run(plan([claim("c", 1, sym("V_A"), num(0.5), for_={"t": "generations"})]), fn)
    assert by(res, "c").verdict.value == "error" and "although they have units" in by(res, "c").messages[0]


# -- document time (ruling 6) -------------------------------------------------------------------------

def origin_plan(origin=None):
    sc = scenario(replicates=10, assort=0.5)     # phases: 1 random-mating generation, then 3 of AM
    if origin is not None:
        sc["generation_origin"] = origin
    c = claim("c", 1, sym("rho_g"), RHOG_RHS, for_={"t": "generations"}, tolerance={"abs": 0.01},
              options={"generations": {"from": 0}})
    d = claim("d", 2, sym("V_A0"), num(0.5), tolerance={"abs": 0.01})     # V_A0 is on generation 0
    return plan([c, d], {"sc": sc})


@pytest.mark.parametrize("origin,t0", [(None, 0), ({"generation": 2}, 2), ({"phase": 1}, 1),
                                       ({"phase": 0}, 0)])
def test_document_time_is_converted_to_generations(origin, t0):
    eng, res, fake = run(origin_plan(origin), am_world())
    assert eng.origin("sc") == t0
    r = by(res, "c")
    # the table shows document time; the absolute generation stays in the row; records keep absolute labels
    assert [row["label"] for row in r.table] == [g - t0 for g in GENS if g - t0 >= 0]
    assert [row["generation"] for row in r.table] == [g for g in GENS if g - t0 >= 0]
    assert r.figure["data"]["labels"] == [row["label"] for row in r.table]
    assert ("var(g)", {"generation": t0}) in fake.seen           # t = 0 is generation t0
    assert r.verdict.value == "holds"


def test_index_bindings_and_the_generations_option_are_in_document_time():
    sc = scenario(assort=0.5)
    sc["generation_origin"] = {"phase": 1}                      # t0 = 1: t = 0 is generation 1
    c = claim("c", 1, sym("V_A", indices={"t": "0"}), num(0.52), tolerance={"abs": 0.01})
    _, res, _ = run(plan([c], {"sc": sc}), am_world())
    assert by(res, "c").verdict.value == "holds" and by(res, "c").lhs == pytest.approx(0.52, abs=1e-3)
    c = claim("c", 1, sym("V_A"), num(0.0), for_={"t": "generations"}, options={"generations": [0, 1]},
              relation=">")
    _, res, _ = run(plan([c], {"sc": sc}), am_world())
    assert [row["generation"] for row in by(res, "c").table] == [1, 2]


def test_a_phase_origin_outside_the_schedule_is_an_error():
    sc = scenario()
    sc["generation_origin"] = {"phase": 4}
    c = claim("c", 1, sym("V_A0"), num(0.5))
    _, res, _ = run(plan([c], {"sc": sc}), am_world())
    assert by(res, "c").verdict.value == "error" and "phase 4" in by(res, "c").messages[0]


# -- assumption status and the structural/measured conflict (ruling 7) ---------------------------------

def status_world(corr, noise=1e-4):
    def fn(text, on, spec, rng):
        if text.startswith("corr(y[i]"):
            return {"value": corr + rng.normal(0, noise), "se": 0.01, "se_method": "analytic"}
        return {"value": 0.5, "se": 0.0, "se_method": "exact"}
    return fn


def status_plan(assort=None, expect=None, decided_by=None):
    a = assumption("A", 0.5, checks={
        "structural": {"named": "mating.is_random", "args": {"phase": "all"}},
        "derived": [{"lhs": {"expr": "corr(y[i], y[j]; pairs=mates)"}, "rhs": {"expr": "0"}}]},
        expect=expect or {"sc": "holds"}, decided_by=decided_by)
    c = claim("c", 1, {"expr": "var(g)"}, num(0.5), rests_on=["A"], tolerance={"abs": 0.1})
    return plan([a, c], {"sc": scenario(assort=assort)})


def test_structural_holds_and_measured_violated_is_a_flagged_conflict_and_violated():
    _, res, _ = run(status_plan(), status_world(0.3))
    assert by(res, "A", "structural").verdict.value == "holds"
    d = by(res, "A", "derived")
    assert d.verdict.value == "violated"
    assert "structural_measured_conflict" in d.flags
    assert "structural_measured_conflict" in by(res, "A", "structural").flags
    assert by(res, "c").rests_on == {"A": "violated"}            # the measurement wins


def test_no_conflict_when_they_agree():
    _, res, _ = run(status_plan(), status_world(0.0))
    for r in (by(res, "A", "structural"), by(res, "A", "derived")):
        assert "structural_measured_conflict" not in r.flags
    assert by(res, "c").rests_on == {"A": "holds"}


def test_structural_mode_keeps_a_structural_violation_whatever_is_measured():
    _, res, _ = run(status_plan(assort=0.5, expect={"sc": "violated"}), status_world(0.0, noise=0.2))
    assert by(res, "A", "structural").verdict.value == "violated"
    assert by(res, "A", "derived").verdict.value == "inconclusive"
    assert by(res, "c").rests_on == {"A": "violated"}


def test_measured_mode_with_an_inconclusive_measurement_is_inconclusive():
    p = status_plan(assort=0.5, expect={"sc": "violated"}, decided_by="measured")
    _, res, _ = run(p, status_world(0.0, noise=0.2))
    assert by(res, "c").rests_on == {"A": "inconclusive"}


def test_structural_violated_and_measured_violated_agree_and_is_not_a_conflict():
    _, res, _ = run(status_plan(assort=0.5, expect={"sc": "violated"}), status_world(0.3))
    assert by(res, "A", "derived").flags.count("structural_measured_conflict") == 0
    assert by(res, "c").rests_on == {"A": "violated"}


def test_measured_holds_does_not_clear_a_structural_violation_unless_decided_by_measured():
    _, res, _ = run(status_plan(assort=0.5, expect={"sc": "violated"}), status_world(0.0))
    assert by(res, "c").rests_on == {"A": "violated"}
    p = status_plan(assort=0.5, expect={"sc": "violated"}, decided_by="measured")
    _, res, _ = run(p, status_world(0.0))
    assert by(res, "c").rests_on == {"A": "holds"}


# -- a symbol bound to both psgs and spec (ruling 8) -------------------------------------------------

def test_a_symbol_bound_to_psgs_and_spec_uses_psgs_and_reports_the_spec_as_nominal():
    both = {"id": "rho_yn", "tex": r"\rho_y", "bindings": {
        "psgs": "corr(y[i], y[j]; pairs=mates)", "spec": "population.schedule[-1].mating.assortment.r"}}

    def fn(text, on, spec, rng):
        assert text == "corr(y[i], y[j]; pairs=mates)"
        return {"value": 0.4 + rng.normal(0, 1e-4), "se": 0.0, "se_method": "exact"}

    p = plan([claim("c", 1, sym("rho_yn"), num(0.4), tolerance={"abs": 0.01})],
             {"sc": scenario(assort=0.5)}, symbols=[*SYMBOLS, both])
    _, res, _ = run(p, fn)
    r = by(res, "c")
    assert r.verdict.value == "holds" and r.lhs == pytest.approx(0.4, abs=1e-3)   # psgs's 0.4, not the spec's 0.5
    assert r.table[0]["nominal"] == {"rho_yn": 0.5}


# -- todo symbols and expression bindings ------------------------------------------------------------

def test_a_claim_using_a_todo_symbol_is_not_run_and_names_it():
    todo = {"id": "H2", "tex": "h", "bindings": {}, "status": "todo", "reason": "psgs has no such quantity"}
    p = plan([claim("c", 1, sym("H2"), num(0.5), tolerance={"abs": 0.1})], symbols=[*SYMBOLS, todo])
    _, res, fake = run(p, status_world(0.0))
    r = by(res, "c")
    assert r.verdict.value == "not_run"
    assert "waiting for symbol H2: psgs has no such quantity" in r.messages[0]
    assert fake.seen == []                                   # nothing is requested for it


def test_an_active_symbol_without_a_binding_for_the_tool_stays_not_applicable():
    p = plan([claim("c", 1, sym("nobind"), num(0.5), tolerance={"abs": 0.1})])
    _, res, _ = run(p, status_world(0.0))
    assert by(res, "c").verdict.value == "not_applicable"


def test_an_arithmetic_psgs_binding_requests_each_statistic_and_divides_per_replicate():
    h2 = {"id": "h2", "tex": "h", "bindings": {"psgs": "var(g) / var(y)"}}
    def fn(text, on, spec, rng):
        v = {"var(g)": 0.3, "var(y)": 0.6}[text]
        return {"value": v * (1 + rng.normal(0, 1e-6)), "se": 0.0, "se_method": "exact"}

    p = plan([claim("c", 1, sym("h2"), num(0.5), tolerance={"abs": 0.01})], symbols=[*SYMBOLS, h2])
    eng, res, fake = run(p, fn)
    r = by(res, "c")
    assert r.verdict.value == "holds" and r.lhs == pytest.approx(0.5, abs=1e-4)
    reqs = {q[1]["stat"] + "(" + ",".join(q[1]["args"]) + ")" for q in eng.checks_in("sc")[0].requests()}
    assert reqs == {"var(g)", "var(y)"}


def test_an_expression_binding_uses_the_symbols_on_for_its_generation_dimension():
    h2 = {"id": "h2", "tex": "h", "bindings": {"psgs": "var(g) / var(y)"}, "on": {"generation": "t"}}
    p = plan([claim("c", 1, sym("h2", indices={"t": "t"}), num(0.5), for_={"t": "generations"},
                    tolerance={"abs": 0.01})], symbols=[*SYMBOLS, h2])
    eng = E.Engine(p)
    leaf = next(iter(eng.checks_in("sc")[0].leaves.values()))
    assert leaf.kind == "expr" and {x.on.get("generation") for x in leaf.parts.values()} == {"each"}
    assert all(x.dims == {"generation": "t"} for x in leaf.parts.values())


def test_stack_and_flatten_vectorized_match_sel_reference():
    """PSGS-E11: vectorized `_stack` and `_flatten` match per-label `x.sel()` exactly across
    reordered dims, broadcast dims, scalars, and NaN-filtered subsets."""
    from popstatgensim.checks.core import expr as ex

    rng = np.random.default_rng(7)
    sites_a = np.arange(100)
    sites_b = np.arange(20, 120)[::-1]
    rels = np.array(["mates", "sibs", "po"])
    lhs = [
        ex.Labeled(rng.normal(size=(3, 100)), ("rel", "site"), {"rel": rels, "site": sites_a}),
        ex.Labeled(rng.normal(size=(100, 3)), ("site", "rel"), {"site": sites_a[::-1], "rel": rels[::-1]}),
    ]
    rhs = [
        ex.Labeled(rng.normal(size=(100,)), ("site",), {"site": sites_b}),     # broadcasts over rel
        ex.Labeled(rng.normal(size=(100,)), ("site",), {"site": sites_b}),
    ]
    lhs[0].values[1, 35] = np.nan                                              # filtered out
    dims, labels, L, R, S = E._stack(lhs, rhs, None)
    assert S is None and dims == ["rel", "site"] and len(labels) == 3 * 80 - 1
    # Reference per-label x.sel() check
    def ref_flat(v, dims_, labs_):
        out = []
        for lab in labs_:
            x = v
            for d, l in zip(dims_, E._as_tuple(lab)):
                if d in x.dims:
                    x = x.sel(d, l)
            out.append(x.item())
        return np.asarray(out)

    for r in range(2):
        assert np.array_equal(L[r], ref_flat(lhs[r], dims, labels))
        assert np.array_equal(R[r], ref_flat(rhs[r], dims, labels))
        assert np.array_equal(E._flatten(lhs[r], dims, labels), L[r])
        assert np.array_equal(E._flatten(rhs[r], dims, labels), R[r])
    scalar = ex.Labeled(np.array(3.25), (), {})
    assert np.array_equal(E._flatten(scalar, dims, labels), np.full(len(labels), 3.25))
