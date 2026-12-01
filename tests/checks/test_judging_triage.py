"""Regression tests for the judging problems the first end-to-end toy run showed (fake executor, no
simulation): one site dimension per lowered claim, the relation in the record, checks that cannot
fail, degenerate values, where an assumption is judged, the scale of a tolerance in a lowered
claim, and the in-force list with its pairs."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core.records import CheckResult, Measurement
from popstatgensim.checks.executors import RunResult
from popstatgensim.quantities import format as qformat
from popstatgensim.study import digest

SYMBOLS = [
    {"id": "x_allele", "tex": "x^{(u)}_{ik}", "indices": {"u": "origin", "i": "individual", "k": "site"},
     "bindings": {"psgs": "x_{u}"}, "centered": True},
    {"id": "p", "tex": "p_k", "indices": {"k": "site"}, "bindings": {"psgs": "p"}},
    {"id": "q", "tex": "q_k", "indices": {"k": "site"}, "bindings": {"psgs": "q"}},
    {"id": "gamma", "tex": "g_{tk}", "indices": {"t": "generation", "k": "site"}, "bindings": {"psgs": "gamma"}},
    {"id": "beta", "tex": "b_k", "indices": {"k": "site"}, "bindings": {"psgs": "beta"}},
    {"id": "g", "tex": "g_i", "indices": {"i": "individual"}, "bindings": {"psgs": "g"}, "centered": True},
    {"id": "y", "tex": "y_i", "indices": {"i": "individual"}, "bindings": {"psgs": "y"}, "centered": True},
    {"id": "V_A", "tex": "V_A", "bindings": {"psgs": "var(g)"}},
    {"id": "V_A2", "tex": "V_A'", "bindings": {"psgs": "var(g)"}},
    {"id": "V_Y", "tex": "V_Y", "bindings": {"psgs": "var(y)"}},
    {"id": "rho_y", "tex": "r_y", "bindings": {"psgs": "corr(y[i], y[j]; pairs=mates)"}},
]

N_SITES = 8


def S(name, **idx):
    return ex.Sym(name, tuple(idx.items()))


def J(node):
    return ex.to_json(node)


def sheet(assort=None):
    pop = {"genome": {"kind": "unlinked_sites", "n_sites": N_SITES},
           "founders": {"kind": "independent", "n": 100},
           "traits": {"traits": [{"name": "y", "components": [
               {"kind": "additive", "var": 0.5}, {"kind": "noise", "var": 0.5}]}]},
           "seed": {"project": 1}, "schedule": [{"generations": 3}]}
    if assort is not None:
        pop["schedule"] = [{"generations": 1}, {"generations": 2, "mating": {
            "assortment": {"on": "y", "r": assort}}}]
    return {"population": pop}


def claim(label, pos, lhs, rhs, *, relation="=", for_=None, options=None, tolerance=None,
          scenarios=("sc",), rests_on=(), methods=("simulation",), in_force=None):
    d = {"position": pos, "section": None, "kind": "claim", "label": label,
         "anchor": {"kind": "label", "value": label}, "quote": None, "status": "active",
         "reason": None, "scope_as_of": None, "claim_kind": "quantitative", "relation": relation,
         "lhs": lhs if isinstance(lhs, dict) else J(lhs), "rhs": rhs if isinstance(rhs, dict) else J(rhs),
         "for": for_ or {}, "scenarios": list(scenarios), "rests_on": list(rests_on),
         "methods": list(methods), "tolerance": tolerance or {}, "options": options or {}}
    if in_force is not None:
        d["in_force"] = in_force
    return d


def assumption(label, pos, checks=None, expect=None, **kw):
    return {"position": pos, "section": None, "kind": "assumption", "label": label,
            "anchor": {"kind": "box", "value": label}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "assumption_kind": kw.get("kind", "assumption"),
            "statement": "", "start": pos, "ends": kw.get("ends", {"kind": "never"}),
            "conditional_ends": [], "partial_ends": kw.get("partial_ends", []), "checks": checks or {},
            "justifies": [], "expect": expect or {}, "structural": kw.get("structural", {}),
            "excluded": False, "decided_by": kw.get("decided_by")}


def plan(items, scenarios=None, replicates=4):
    return {"schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {},
            "relation_sets": {}, "symbols": copy.deepcopy(SYMBOLS),
            "scenarios": scenarios or {"sc": {"kind": "simulation", "profiles": {"toy": sheet()},
                                              "replicates": replicates}},
            "items": items}


class Fake:
    """Answers each request with ``fn(text, on, spec, rng)`` (a dict of Measurement fields)."""

    def __init__(self, fn):
        self.fn = fn
        self.seen = []

    def run(self, studies):
        out = []
        for spec in studies:
            sid = digest(spec)
            rng = np.random.default_rng(spec["population"]["seed"]["value"] % (2 ** 32))
            for m in spec["measurements"]:
                text = qformat(m["quantity"])
                self.seen.append((text, m["on"]))
                rec = self.fn(text, m["on"], spec, rng)
                out.append(Measurement(id=m["id"], quantity=m["quantity"], on=m["on"],
                                       provenance={"study": sid}, **rec))
        return RunResult(out, [])


def run(p, fn, profile="toy"):
    eng = E.Engine(p, profile)
    fake = Fake(fn)
    return eng, eng.run(fake), fake


def result(res, sid, check="derived", scenario=None):
    return next(r for r in res if r.subject["id"] == sid and r.check.value == check
                and (scenario is None or r.scenario == scenario))


def per_site(values, se=0.001, n_units=None):
    rec = {"value": list(values), "se": [se] * len(values), "se_method": "analytic",
           "index": {"name": "site", "labels": list(range(len(values)))}}
    if n_units is not None:
        rec["n_units"] = list(n_units)
    return rec


# -- one site dimension per lowered claim (items 2, 3 and 5) --------------------------------------

def site_world(slope=1.0):
    """Per site: gamma_k = slope * beta_k (plus a little noise); p, q, beta fixed per site."""
    beta = np.linspace(0.1, 0.8, N_SITES)

    def fn(text, on, spec, rng):
        if text == "each(gamma; over=sites)":
            return per_site(slope * beta + rng.normal(0, 1e-4, N_SITES))
        if text == "each(beta; over=sites)":
            return per_site(beta, se=0.0)
        raise AssertionError(text)
    return fn


def test_a_site_symbol_that_names_its_slot_and_one_that_does_not_share_one_dimension():
    """gamma_k against a bare beta (the text route) over `for: {k: sites}`: before, gamma's sites were
    the letter k and beta's the record's `site`, so the sides were compared over every (k, site)
    pair: the lhs varied only along k, the rhs only along site, and the slope came out exactly 0."""
    c = claim("gk", 1, S("gamma", k="k"), S("beta"), for_={"k": "sites"},
              options={"aggregate": "regression"})
    _, res, _ = run(plan([c]), site_world(1.0))
    rec = result(res, "gk")
    assert rec.figure["data"]["dims"] == ["k"]
    assert len(rec.figure["data"]["labels"]) == N_SITES
    assert rec.verdict.value == "holds", rec.messages
    # a wrong right side flips it (D-0022)
    _, res, _ = run(plan([c]), site_world(1.3))
    assert result(res, "gk").verdict.value == "violated"


def test_sides_indexed_by_letters_with_nothing_in_common_are_an_error():
    lhs = E.ex.Labeled(np.arange(3.0), ("k",), {"k": np.arange(3)})
    rhs = E.ex.Labeled(np.arange(3.0), ("site",), {"site": np.arange(3)})
    with pytest.raises(E._Verdict) as e:
        E._stack([lhs], [rhs], None)
    assert e.value.verdict == "error" and "no index in common" in e.value.reason


# -- the relation in the record (items 1 and 7) ----------------------------------------------------

def scalar_world(values):
    """Each request text -> a value (with a small spread across replicates)."""
    def fn(text, on, spec, rng):
        v = values[text]
        return {"value": v + rng.normal(0, 1e-3), "se": 0.001, "se_method": "analytic"}
    return fn


@pytest.mark.parametrize("relation,rhs,lhs,verdict", [
    (">", 1.0, 68.3, "holds"),        # Large-Me: M_e > 1, deviation 67.3
    ("<", 1.0, 0.28, "holds"),        # Moderate-AM: rho_g < 1, deviation -0.72
    ("!=", 0.0, 0.49, "holds"),       # Primary-AM: rho_y != 0, deviation 0.49
    (">", 1.0, 0.5, "violated"),      # and a wrong right side flips each (D-0022)
    ("<", 0.1, 0.28, "violated"),
    ("!=", 0.0, 0.0, "violated"),
])
def test_an_inequality_records_its_relation_and_min_and_no_band(relation, rhs, lhs, verdict):
    c = claim("ineq", 1, S("rho_y"), ex.Num(rhs), relation=relation)
    _, res, _ = run(plan([c]), scalar_world({"corr(y[i], y[j]; pairs=mates)": lhs}))
    rec = result(res, "ineq")
    assert rec.verdict.value == verdict
    assert rec.relation == relation and rec.min == 0.0
    assert rec.band is None and all(r.get("band") is None for r in rec.table)
    # < and > apply no tolerance; != keeps the band inside which the difference is negligible
    assert (rec.tolerance is None) == (relation != "!=")
    d = rec.to_dict()
    assert d["relation"] == relation and d["band"] is None
    assert CheckResult.from_dict(d).relation == relation


def test_an_equality_records_its_relation_and_its_band_and_no_min():
    c = claim("eq", 1, S("V_A"), ex.Num(0.5))
    _, res, _ = run(plan([c]), scalar_world({"var(g)": 0.5}))
    rec = result(res, "eq")
    assert rec.relation == "=" and rec.min is None and rec.band == pytest.approx(0.01)


def test_an_inequality_with_a_margin_records_it():
    c = claim("m", 1, S("V_A"), ex.Num(0.0), relation=">", options={"min": 0.2})
    _, res, _ = run(plan([c]), scalar_world({"var(g)": 0.5}))
    rec = result(res, "m")
    assert rec.verdict.value == "holds" and rec.min == 0.2
    _, res, _ = run(plan([c]), scalar_world({"var(g)": 0.15}))
    assert result(res, "m").verdict.value == "violated"


def test_the_report_prints_the_relation_of_every_result():
    from popstatgensim.checks.report import build_report

    c = claim("ineq", 1, S("rho_y"), ex.Num(0.0), relation="!=")
    p = plan([c])
    _, res, _ = run(p, scalar_world({"corr(y[i], y[j]; pairs=mates)": 0.49}))
    files = build_report(p, [r.to_dict() for r in res])
    assert "<dt>relation</dt><dd>left != right</dd>" in files["index.html"]


# -- checks that cannot fail (item 8) --------------------------------------------------------------

def equal_world(noise=0.0):
    """var(g) and var(y) are the same number in each replicate (plus `noise` on var(y))."""
    def fn(text, on, spec, rng):
        v = 0.5 + 0.01 * spec["population"]["seed"]["replicate"]
        if text == "var(y)":
            v += noise * rng.normal()
        return {"value": v, "se": 0.001, "se_method": "analytic"}
    return fn


def test_a_quantity_compared_with_itself_is_vacuous_and_confirms_nothing():
    """R48's form: two symbols bound to one request (the toy run's R48, I6, I15)."""
    c = claim("same", 1, S("V_A"), S("V_A2"))
    _, res, _ = run(plan([c]), equal_world())
    rec = result(res, "same")
    assert rec.verdict.value == "holds" and "vacuous" in rec.flags
    assert rec.diagnosis is None
    assert any("same requests" in m for m in rec.messages)


def test_the_self_method_is_not_exempt_from_the_same_requests_test():
    c = claim("same", 1, S("V_A"), S("V_A2"), methods=("self",))
    _, res, _ = run(plan([c]), equal_world())
    assert "vacuous" in result(res, "same").flags


def test_a_zero_deviation_with_no_spread_is_vacuous_except_for_the_self_method():
    """Constant-fitness's form: two different requests equal in every replicate in this scenario."""
    c = claim("zero", 1, S("V_A"), S("V_Y"))
    _, res, _ = run(plan([c]), equal_world())
    rec = result(res, "zero")
    assert "vacuous" in rec.flags and rec.diagnosis is None
    assert any("equal to rounding" in m for m in rec.messages)
    # the self method checks something true by construction: a zero deviation is its pass
    c_self = claim("zero", 1, S("V_A"), S("V_Y"), methods=("self",))
    _, res, _ = run(plan([c_self]), equal_world())
    assert "vacuous" not in result(res, "zero").flags
    # a check that could have failed, and did not, is not vacuous
    _, res, _ = run(plan([c]), equal_world(noise=1e-4))
    rec = result(res, "zero")
    assert "vacuous" not in rec.flags and rec.diagnosis.value == "confirmed"


def test_a_zero_deviation_under_not_equal_is_a_failure_not_a_vacuous_pass():
    c = claim("ne", 1, S("V_A"), S("V_Y"), relation="!=")
    _, res, _ = run(plan([c]), equal_world())
    rec = result(res, "ne")
    assert rec.verdict.value == "violated" and "vacuous" not in rec.flags


def test_a_vacuous_measured_check_does_not_make_its_assumption_hold():
    a = assumption("Eq-var", 1, checks={"derived": {"lhs": J(S("V_A")), "rhs": J(S("V_A2"))}},
                   decided_by="measured")
    c = claim("uses", 2, S("V_A"), ex.Num(0.5), rests_on=["Eq-var"], tolerance={"rel": 0.1})
    _, res, _ = run(plan([a, c]), equal_world())
    assert "vacuous" in result(res, "Eq-var").flags
    assert result(res, "uses").rests_on["Eq-var"] == "not_evaluated"


def test_the_report_lists_vacuous_results_apart():
    from popstatgensim.checks.report import build_report

    c = claim("same", 1, S("V_A"), S("V_A2"))
    p = plan([c])
    _, res, _ = run(p, equal_world())
    files = build_report(p, [r.to_dict() for r in res])
    assert "## Checks that cannot fail (vacuous) (1)" in files["report.md"]
    assert "`same`" in files["report.md"].split("(vacuous) (1)")[1]


def test_an_assumptions_derived_check_may_be_a_test_of_the_simulator_method_self():
    """Segregation's T_mismatch = 0 is exact by construction: as `method: self` it is judged to
    floating point and a zero deviation is its pass, not a vacuous one."""
    def entry(**kw):
        return {"lhs": J(S("V_A")), "rhs": J(S("V_Y")), **kw}
    a = assumption("Exact", 1, checks={"derived": [entry(), entry(method="self")]}, expect={"sc": "holds"})
    _, res, _ = run(plan([a]), equal_world())
    recs = [r for r in res if r.subject["id"] == "Exact" and r.check.value == "derived"]
    by = {r.method.value: r for r in recs}
    assert "vacuous" in by["simulation"].flags
    assert "vacuous" not in by["self"].flags and by["self"].verdict.value == "holds"
    assert by["self"].tolerance == {"rel": 1e-8, "abs": 1e-10}


# -- a degenerate value is an error naming the request (items 2, 3, 9) ------------------------------

def degenerate_world(values, n_units):
    """gamma per site with the given values (None: no value) and unit counts; beta = gamma."""
    def fn(text, on, spec, rng):
        if text == "each(gamma; over=sites)":
            return per_site(values, n_units=n_units)
        if text == "each(beta; over=sites)":
            return per_site([0.1 * (k + 1) for k in range(len(values))], se=0.0)
        raise AssertionError(text)
    return fn


def test_a_null_value_with_units_is_an_error_naming_the_request_not_a_dropped_label():
    """The quantities give a null slope (a regressor with no spread) or a null variance (no finite
    value) together with its unit count: the judge must not drop that label as one without units."""
    c = claim("gk", 1, S("gamma", k="k"), S("beta"), for_={"k": "sites"},
              options={"aggregate": "regression"})
    vals = [0.1 * (k + 1) for k in range(N_SITES)]
    vals[3] = None
    _, res, _ = run(plan([c]), degenerate_world(vals, [50] * N_SITES))
    rec = result(res, "gk")
    assert rec.verdict.value == "error"
    assert "each(gamma; over=sites)" in rec.messages[0]
    assert "no value at 1 of 8 site labels (3) although they have units" in rec.messages[0]
    # a label with no units is dropped and the rest judged, as before
    units = [50] * N_SITES
    units[3] = 0
    _, res, _ = run(plan([c]), degenerate_world(vals, units))
    rec = result(res, "gk")
    assert rec.verdict.value == "holds"
    assert any(m.startswith("not judged, no units: each(gamma; over=sites)") for m in rec.messages)


def test_a_scalar_null_with_units_is_an_error_that_says_so():
    c = claim("s", 1, S("V_A"), ex.Num(0.5))

    def fn(text, on, spec, rng):
        return {"value": None, "se": None, "se_method": "none", "n_units": 100}
    _, res, _ = run(plan([c]), fn)
    rec = result(res, "s")
    assert rec.verdict.value == "error"
    assert "var(g)" in rec.messages[0] and "although it has 100 units" in rec.messages[0]


def test_a_nan_with_units_read_back_from_a_file_is_the_same_error():
    """A record written to JSON keeps NaN as the string "nan": with units it is degenerate too."""
    c = claim("gk", 1, S("gamma", k="k"), S("beta"), for_={"k": "sites"},
              options={"aggregate": "regression"})
    vals = [0.1 * (k + 1) for k in range(N_SITES)]
    vals[5] = "nan"
    _, res, _ = run(plan([c]), degenerate_world(vals, [50] * N_SITES))
    rec = result(res, "gk")
    assert rec.verdict.value == "error" and "although they have units" in rec.messages[0]


# -- the scale of a tolerance in a lowered claim (item 4) --------------------------------------------

def centered_mean_claim(scale="sqrt(p*q)"):
    """R1/centered-allele-mean: E[x_allele] = 0 per origin and site, within 1% of sqrt(p q)."""
    return claim("r1", 1, ex.Stat("mean", (S("x_allele", u="u", i="i", k="k"),), (), ()), ex.Num(0),
                 for_={"u": "origins", "i": "individuals", "k": "sites"},
                 tolerance={"of": scale, "rel": 0.01}, options={"aggregate": "mean"})


def centered_world(offset=0.0):
    pq = np.linspace(0.05, 0.25, N_SITES)

    def fn(text, on, spec, rng):
        if text == "mean(x_u; by=site)":
            labels, values = [], []
            for o in "mp":
                for k in range(N_SITES):
                    labels.append([o, k])
                    values.append(offset * np.sqrt(pq[k]) + rng.normal(0, 1e-4))
            return {"value": values, "se": [1e-3] * len(values), "se_method": "analytic",
                    "index": {"name": ["origin", "site"], "labels": labels}}
        if text == "each(sqrt(p * q); over=sites)":
            return per_site(np.sqrt(pq), se=0.0)
        raise AssertionError(text)
    return fn


def test_a_site_parameter_in_the_scale_of_a_tolerance_is_lowered_with_the_sides():
    """Before, `p` and `q` in `of: sqrt(p*q)` were variables nothing measured, and the claim was
    `not_run` with "neither a measurement nor an error was returned for  (replicate 0)"."""
    c = centered_mean_claim()
    _, res, fake = run(plan([c]), centered_world())
    rec = result(res, "r1")
    assert ("each(sqrt(p * q); over=sites)", {"generation": -1}) in fake.seen
    assert rec.verdict.value == "holds", rec.messages
    # a mean off by 5% of the scale flips it (D-0022)
    _, res, _ = run(plan([c]), centered_world(offset=0.05))
    assert result(res, "r1").verdict.value == "violated"


def test_a_variable_in_the_scale_of_a_plain_check_is_an_error_at_once():
    c = claim("v", 1, S("V_A"), ex.Num(0.0), tolerance={"of": "y", "rel": 0.01})
    _, res, _ = run(plan([c]), scalar_world({"var(g)": 0.0}))
    rec = result(res, "v")
    assert rec.verdict.value == "error"
    assert "tolerance.of: y is a variable" in rec.messages[0]


# -- where an assumption is judged (item 10) ---------------------------------------------------------

RANDOM = {"named": "mating.is_random", "args": {"phase": "all"}}


def relevance_plan(with_breaker):
    """A (a measured check that fails) is in force at claim c; B, structurally violated by the
    assortative scenario, makes c a violation study there when it is in force too."""
    a = assumption("A", 1, checks={"derived": {"lhs": J(S("V_A")), "rhs": J(ex.Num(1.0))}})
    items = [a]
    if with_breaker:
        items.append(assumption("B", 2, checks={"structural": RANDOM}))
    items.append(claim("c", 3, S("V_A"), ex.Num(0.5), tolerance={"rel": 0.1}))
    sc = {"kind": "simulation", "profiles": {"toy": sheet(assort=0.5)}, "replicates": 4}
    return plan(items, scenarios={"sc": sc})


def test_a_violation_brought_in_only_by_violation_studies_is_part_of_the_study():
    _, res, _ = run(relevance_plan(with_breaker=False), scalar_world({"var(g)": 0.5}))
    rec = result(res, "A")
    assert rec.verdict.value == "violated" and "unexpected_violation" in rec.flags
    assert E.exit_status(res) == 1
    _, res, _ = run(relevance_plan(with_breaker=True), scalar_world({"var(g)": 0.5}))
    assert "violation_study" in result(res, "c").flags
    rec = result(res, "A")
    assert rec.verdict.value == "violated"
    assert "violation_study" in rec.flags and "unexpected_violation" not in rec.flags
    assert "violation_study" in result(res, "B", "structural").flags
    assert E.exit_status(res) == 0


def test_rests_on_alone_does_not_bring_an_assumption_into_a_scenario():
    """Primary-AM had a status in a random-mating scenario: an assumption is judged only for the
    claims at whose position it is in force."""
    later = assumption("Later", 5, checks={"structural": RANDOM})
    c = claim("early", 1, S("V_A"), ex.Num(0.5), tolerance={"rel": 0.1}, rests_on=["Later"])
    sc = {"kind": "simulation", "profiles": {"toy": sheet(assort=0.5)}, "replicates": 4}
    eng, res, _ = run(plan([later, c], scenarios={"sc": sc}), scalar_world({"var(g)": 0.5}))
    assert eng.relevant["Later"] == set()
    assert not [r for r in res if r.subject["id"] == "Later"]


def test_a_derived_check_that_names_its_scenarios_runs_only_there():
    """Kinship-screened's conditional check names screening_rm_uk; it was also run (and flagged) in
    am_from_rm, where claims in force brought the assumption in."""
    a = assumption("Screened", 1, checks={"derived": {"lhs": J(S("V_A")), "rhs": J(ex.Num(1.0)),
                                                      "scenarios": ["other"]}})
    c = claim("c", 3, S("V_A"), ex.Num(0.5), tolerance={"rel": 0.1})
    scen = {"sc": {"kind": "simulation", "profiles": {"toy": sheet()}, "replicates": 4},
            "other": {"kind": "simulation", "profiles": {"toy": sheet()}, "replicates": 4}}
    eng, res, _ = run(plan([a, c], scenarios=scen), scalar_world({"var(g)": 0.5}))
    assert eng.relevant["Screened"] == {"sc", "other"}
    assert [s for _, s in eng.assumption_runs] == ["other"]
    assert [r.scenario for r in res if r.subject["id"] == "Screened"] == ["other"]


def test_the_quantities_null_slope_is_an_error_naming_the_request_end_to_end():
    """With the real executor: a regressor with no spread (f_hat of an outbred generation) makes the
    quantities return null coefficients with their unit count, and the judge an error naming it."""
    def check(text):
        c = claim("s", 1, ex.parse(text), ex.Num(0.0), tolerance={"abs": 0.5},
                  options={"on": {"generation": 1}})
        sc = {"kind": "simulation", "profiles": {"toy": sheet()}, "replicates": 2}
        return result(E.Engine(plan([c], scenarios={"sc": sc}), "toy").run(), "s")

    rec = check("slope(y ~ f_hat; select=f_hat)")
    assert rec.verdict.value == "error"
    assert rec.messages[0].startswith('slope(y ~ f_hat) @ {"generation":1}: no value at 2 of 2 coefficient')
    assert check("slope(y ~ g; select=g)").verdict.value != "error"


# -- the report states each scenario's sizes (item 13) -------------------------------------------------

def test_the_report_states_each_scenarios_sizes_at_the_top():
    from popstatgensim.checks.report import build_report

    c = claim("eq", 1, S("V_A"), ex.Num(0.5))
    scen = {"sc": {"kind": "simulation", "profiles": {"toy": sheet()}, "replicates": 4},
            "drawn": {"kind": "simulation", "profiles": {"toy": sheet()},
                      "replicates": {"population": 2, "traits": 10}},
            "fig": {"kind": "pedigree", "spec": {"schema": "psgs.pedigree/1", "individuals": []}}}
    p = plan([c], scenarios=scen)
    _, res, _ = run(p, scalar_world({"var(g)": 0.5}))
    files = build_report(p, [r.to_dict() for r in res])
    md = files["report.md"]
    assert md.index("## Scenarios") < md.index("## Results")
    assert f"| sc | toy | 100 | {N_SITES} | 4 | 4 |" in md
    assert "| drawn | toy | 100 | 8 | 4 | 2 populations x 10 traits draws |" in md
    assert "| fig | pedigree | - | - | - | - |" in md
    assert "<h3>Scenarios</h3>" in files["index.html"]


# -- one run, one version of the code -------------------------------------------------------------------

def test_records_name_the_code_and_a_run_whose_source_changed_is_refused(tmp_path, monkeypatch):
    from popstatgensim.checks import codeversion as CV

    c = claim("eq", 1, S("V_A"), ex.Num(0.5))
    _, res, _ = run(plan([c]), scalar_world({"var(g)": 0.5}))
    code = CV.code_version()
    assert code.split("+src.")[1] and result(res, "eq").provenance["code"] == code
    # the digest follows the files
    (tmp_path / "a.py").write_text("x = 1\n")
    d1 = CV.source_digest(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    assert CV.source_digest(tmp_path) != d1
    # unchanged: no error; a record from another tree, or a tree changed by the end: refused
    CV.check_unchanged(code, [{"provenance": {"code": code}}])
    with pytest.raises(CV.CodeChanged, match="in records"):
        CV.check_unchanged(code, [{"provenance": {"code": "0.0+src.000000000000"}}])
    monkeypatch.setattr(CV, "source_digest", lambda root=None: "f" * 64)
    with pytest.raises(CV.CodeChanged, match="at the end"):
        CV.check_unchanged(code, [])


def test_the_local_executor_stamps_the_code_on_its_measurements():
    from popstatgensim.checks.codeversion import code_version
    from popstatgensim.checks.executors import LocalExecutor

    spec = {**sheet(), "measurements": [{"id": "v", "quantity": {"stat": "var", "args": ["g"]},
                                         "on": {"generation": -1}}]}
    out = LocalExecutor().run([spec])
    assert out.records and all(m.provenance["code"] == code_version() for m in out.records)
