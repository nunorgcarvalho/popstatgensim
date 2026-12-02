"""Claim lowering (integration design 5.8): from a claim's letters to quantity requests, per form,
and the engine's judging of identities, labeled conditional fits and ensembles (fake executor, no
simulation)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from popstatgensim.checks import engine as E
from popstatgensim.checks import lowering as LW
from popstatgensim.checks.core import expr as ex
from popstatgensim.checks.core.plan import Symbol
from popstatgensim.checks.core.records import Measurement
from popstatgensim.checks.executors import RunResult
from popstatgensim.quantities import format as qformat
from popstatgensim.study import digest

# -- symbols and trees ----------------------------------------------------------------------------

SYMBOLS = [
    {"id": "x", "tex": "x_{ik}", "indices": {"i": "individual", "k": "site"}, "bindings": {"psgs": "x"}},
    {"id": "x_allele", "tex": "x^{(u)}_{ik}", "indices": {"u": "origin", "i": "individual", "k": "site"},
     "bindings": {"psgs": "x_{u}"}, "centered": True},
    {"id": "x_perp", "tex": "x^\\perp_{tik}", "indices": {"t": "generation", "i": "individual", "k": "site"},
     "bindings": {"psgs": "x_perp"}},
    {"id": "p", "tex": "p_k", "indices": {"k": "site"}, "bindings": {"psgs": "p"}},
    {"id": "q", "tex": "q_k", "indices": {"k": "site"}, "bindings": {"psgs": "q"}},
    {"id": "beta", "tex": "b_k", "indices": {"k": "site"}, "bindings": {"psgs": "beta"}},
    {"id": "D", "tex": "D_{tk}", "indices": {"t": "generation", "k": "site"}, "bindings": {"psgs": "D_nongametic"}},
    {"id": "g", "tex": "g_i", "indices": {"i": "individual"}, "bindings": {"psgs": "g"}, "centered": True},
    {"id": "y", "tex": "y_i", "indices": {"i": "individual"}, "bindings": {"psgs": "y"}, "centered": True},
    {"id": "f_hat", "tex": "fh_i", "indices": {"i": "individual"}, "bindings": {"psgs": "f_hat"}},
    {"id": "pi", "tex": "pi_{ij}", "indices": {"i": "individual", "j": "individual"}, "bindings": {"psgs": "pi_hat"}},
    {"id": "Th", "tex": "Th_{ij}", "indices": {"i": "individual", "j": "individual"},
     "bindings": {"psgs": "Theta_hat"}},
    {"id": "n_cp", "tex": "nc_{ij}", "indices": {"i": "individual", "j": "individual"},
     "bindings": {"psgs": "n_cpaths"}},
    {"id": "cp_len", "tex": "cl_{ij}", "indices": {"i": "individual", "j": "individual"},
     "bindings": {"psgs": "cpath_length"}},
    {"id": "Th_uv", "tex": "Th^{(uv)}_{ij}", "indices": {"u": "origin", "v": "origin", "i": "individual",
                                                         "j": "individual"},
     "bindings": {"psgs": "Theta_hat_{u}{v}"}},
    {"id": "Theta_uv", "tex": "T^{(uv)}_{ijk}", "indices": {"u": "origin", "v": "origin", "i": "individual",
                                                             "j": "individual", "k": "site"},
     "bindings": {"psgs": "Theta_uv"}},
    {"id": "V_A", "tex": "V_A", "bindings": {"psgs": "var(g)"}},
    {"id": "kappa", "tex": "k_k", "bindings": {"psgs": "kappa"}},
    {"id": "kappa_th", "tex": "k_t", "bindings": {"psgs": "kappa_theory"}},
    {"id": "VA0", "tex": "V_0", "bindings": {"psgs": "sum(2*p*q*beta**2; over=sites)"}},
    {"id": "M", "tex": "M", "bindings": {"spec": "population.genome.n_sites"}, "size_of": "site"},
    {"id": "alpha", "tex": "a", "bindings": {"spec": "population.alpha"}},
    {"id": "todo", "tex": "Z", "status": "todo", "reason": "no variable yet", "bindings": {}},
    {"id": "nobind", "tex": "Q", "bindings": {"pathmgr": {"symbol": "Q"}}},
]
SYMS = {d["id"]: Symbol.from_dict(d) for d in SYMBOLS}
SETS = {"close_family": ("mates", "parent_offspring", "full_siblings"),
        "nuclear_family": ("mates", "parent_offspring", "full_siblings")}


def S(name, **idx):
    return ex.Sym(name, tuple(idx.items()))


def stat(name, *args, given=()):
    return ex.Stat(name, tuple(args), (), tuple(given))


def ssum(index, body, over="site", excluding=None):
    return ex.Sum(index, body, excluding=excluding, over=over)


def mul(*a):
    return ex.Op("mul", tuple(a))


def add(*a):
    return ex.Op("add", tuple(a))


def num(v):
    return ex.Num(v)


def low(lhs, rhs, for_, relation="=", spec=None, **options):
    values = spec or {}
    return LW.lower(lhs, rhs, relation=relation, for_=for_, options=options, symbols=SYMS,
                    relation_sets=SETS, spec_value=lambda path: values[path])


def texts(lw: LW.Lowered) -> list[str]:
    return [qformat(r.request) for r in lw.leaves.values()]


# -- population claims -----------------------------------------------------------------------------

def test_a_moment_over_individuals_with_a_site_label_and_a_site_expression():
    lw = low(stat("var", S("x", i="i", k="k")), mul(num(2), S("p", k="k"), S("q", k="k")),
             {"i": "individuals", "k": "sites"}, relation="≈")
    assert lw.form == "population"
    assert texts(lw) == ["var(x; by=site)", "each(2 * p * q; over=sites)"]
    assert all(r.dims["site"] == "k" for r in lw.leaves.values())
    assert ex.to_text(lw.lhs) == "__q1" and ex.to_text(lw.rhs) == "__q2"


def test_origin_letters_become_the_quantity_apis_and_literals_select():
    lw = low(stat("var", S("x_allele", u="w", i="i", k="k")), mul(S("p", k="k"), S("q", k="k")),
             {"w": "origins", "i": "individuals", "k": "sites"})
    first = list(lw.leaves.values())[0]
    assert qformat(first.request) == "var(x_u; by=site)"
    assert first.dims == {"site": "k", "origin": "w"}
    lw = low(stat("cov", S("x_allele", u="m", i="i", k="k"), S("x_allele", u="p", i="i", k="k")),
             num(0), {"i": "individuals", "k": "sites"})
    assert texts(lw)[0] == "cov(x_m, x_p; by=site)"


def test_a_pair_moment_gives_pairs_and_roles_in_the_relations_order():
    lw = low(stat("cov", S("g", i="o"), S("g", i="m")), S("V_A"), {"(m, o)": "mother_offspring"})
    assert texts(lw) == ["cov(g[j], g[i]; pairs=mother_offspring)"]


def test_a_relation_set_in_a_population_claim_is_one_result_per_relation():
    lw = low(stat("mean", mul(S("y", i="i"), S("y", i="j"))), stat("mean", mul(S("g", i="i"), S("g", i="j"))),
             {"(i, j)": "close_family"})
    req = list(lw.leaves.values())[0]
    assert "pool" not in req.request and req.dims == {"relation": "relation"}


def test_a_site_sum_of_site_parameters_and_a_separable_double_sum():
    body = mul(S("beta", k="k"), S("beta", k="l"), S("p", k="k"), S("p", k="l"), S("V_A"))
    lw = low(ssum("k", ssum("l", body)), num(1), {})
    assert texts(lw) == ["sum(beta * p; over=sites)", "sum(beta * p; over=sites)"]
    assert "V_A" in ex.to_text(lw.lhs)


def test_a_double_sum_that_does_not_separate_is_refused_with_the_advice_to_bind_it():
    body = mul(stat("mean", mul(S("beta", k="k"), S("beta", k="l"))), S("x", i="i", k="k"),
               S("x", i="j", k="l"))
    with pytest.raises(LW.Refusal, match="does not separate.*bind the whole term"):
        low(stat("mean", mul(S("g", i="i"), S("g", i="j")), given=[S("pi", i="i", j="j")]),
            ssum("k", ssum("l", body)), {"(i, j)": "close_family"})


def test_a_sum_over_distinct_sites_is_refused():
    with pytest.raises(LW.Refusal, match="excludes"):
        low(S("beta", k="k"), ssum("l", mul(S("beta", k="l"), S("p", k="l")), excluding="k"),
            {"k": "sites"})


def test_a_generation_offset_is_measured_at_every_generation_and_shifted():
    lw = low(stat("var", S("x_perp", t="t+1", i="i", k="k")), S("D", t="t", k="k"),
             {"t": "generations", "i": "individuals", "k": "sites"})
    a, b = lw.leaves.values()
    assert a.on == {"generation": "each"} and a.dims["generation"] == "t" and a.shift == {"t": 1}
    assert b.request["stat"] == "each" and b.dims == {"generation": "t", "site": "k"} and not b.shift


# -- identities --------------------------------------------------------------------------------

def test_an_identity_over_individuals_with_a_site_sum_and_accessors():
    lw = low(S("g", i="i"), ssum("k", mul(S("beta", k="k"), S("x", i="i", k="k"))), {"i": "individuals"})
    assert lw.form == "identity"
    assert {k: qformat(r.request) for k, r in lw.identity.items()} == {
        "diff": "max(abs(g - sum_sites(beta * x)))", "scale": "rms(sum_sites(beta * x))"}
    lw = low(S("g", i="i"), add(mul(num(0.5), S("g", i="m(i)")), mul(num(0.5), S("g", i="p(i)"))),
             {"i": "individuals"}, relation="≈")
    assert qformat(lw.identity["approx"].request) == "rms(g - (0.5 * g[mother] + 0.5 * g[father]))"


def test_an_identity_over_pairs_writes_out_the_origin_sums():
    rhs = mul(div(1, 4), ssum("u", ssum("v", S("Th_uv", u="u", v="v", i="i", j="j"), over="origin"),
                               over="origin"))
    lw = low(S("Th", i="i", j="j"), rhs, {"(i, j)": "close_family"})
    assert qformat(lw.identity["diff"].request) == (
        "max(abs(Theta_hat - 1 / 4 * (Theta_hat_mm + Theta_hat_mp + Theta_hat_pm + Theta_hat_pp)); "
        "pairs=close_family)")
    assert lw.identity["diff"].dims == {"relation": "relation"}


def div(a, b):
    return ex.Op("div", (num(a), num(b)))


def test_declared_relatives_of_a_pair_member_are_role_paths():
    rhs = add(num(0.25), mul(num(0.5), S("Th", i="m", j="p")), mul(num(0.125), S("f_hat", i="m")))
    lw = low(S("Th", i="i", j="j"), rhs, {"(i, j)": "full_siblings"}, individuals={"m": "m(i)", "p": "p(i)"})
    assert "Theta_hat[mother(i), father(i)]" in qformat(lw.identity["diff"].request)
    assert "f_hat[mother(i)]" in qformat(lw.identity["diff"].request)
    lw = low(S("f_hat", i="i"), S("Th", i="m(i)", j="p(i)"), {"i": "individuals"})
    assert qformat(lw.identity["diff"].request) == "max(abs(f_hat - Theta_hat[mother, father]))"


def test_one_letter_in_an_origin_slot_and_an_individual_slot():
    # \widehat\Theta^{(mm)}_{ij} = 1/2 (1 + \widehat f_m), individuals: {m: 'm(i)'}: the m of the
    # origin slots is the maternal origin, the m of the individual slot is the mother
    rhs = mul(div(1, 2), add(num(1), S("f_hat", i="m")))
    lw = low(S("Th_uv", u="m", v="m", i="i", j="j"), rhs, {"(i, j)": "full_siblings"}, individuals={"m": "m(i)"})
    assert qformat(lw.identity["diff"].request) == (
        "max(abs(Theta_hat_mm - 1 / 2 * (1 + f_hat[mother(i)])); pairs=full_siblings)")


def test_a_pair_variable_of_the_mates_reads_without_a_role_and_unbound_letters_are_refused():
    lw = low(S("pi", i="m", j="p"), mul(num(2), S("Th", i="m", j="p")), {"(m, p)": "mates"})
    assert qformat(lw.identity["diff"].request) == "max(abs(pi_hat - 2 * Theta_hat); pairs=mates)"
    with pytest.raises(LW.Refusal, match="not bound"):
        low(S("pi", i="m", j="p"), num(0), {"i": "individuals"})


def test_sides_that_differ_are_refused():
    with pytest.raises(LW.Refusal, match="wrap the unit-level side in a moment operator"):
        low(S("g", i="i"), S("V_A"), {"i": "individuals"})


# -- conditional claims -------------------------------------------------------------------------

def test_a_conditional_claim_over_a_relation_set_is_pooled():
    lw = low(stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")]),
             mul(S("V_A"), S("pi", i="i", j="j")), {"(i, j)": "close_family"})
    assert lw.form == "conditional" and lw.pooled
    assert qformat(lw.slope.request) == "slope(y[i] * y[j] ~ pi_hat; pairs=close_family, pool=true)"
    assert [qformat(r.request) for r in lw.sds] == ["sd(pi_hat; pairs=close_family, pool=true)"]
    assert ex.to_text(lw.scale) == "V_A"


def test_a_pedigree_constant_regressor_needs_a_relation_set():
    lhs = stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")])
    with pytest.raises(LW.Refusal, match="constant over.*full_siblings.*relation set"):
        low(lhs, mul(S("V_A"), S("pi", i="i", j="j")), {"(i, j)": "full_siblings"})
    with pytest.raises(LW.Refusal, match=r"pool: false"):
        low(lhs, mul(S("V_A"), S("pi", i="i", j="j")), {"(i, j)": "close_family"}, pool=False)


def test_a_separable_double_sum_in_a_regressor_becomes_a_product_of_site_reductions():
    body = mul(S("beta", k="k"), S("beta", k="k'"), S("x", i="i", k="k"), S("x", i="j", k="k'"))
    lw = low(stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("x", i="i", k="k")]),
             ssum("k", ssum("k'", body)),
             {"(i, j)": "close_family"})
    assert qformat(lw.slope.request) == ("slope(y[i] * y[j] ~ sum_sites(beta * x[i]) * "
                                        "sum_sites(beta * x[j]); pairs=close_family, pool=true)")


def test_sites_are_the_units_when_the_moment_involves_no_individual():
    lw = low(stat("mean", ex.Op("pow", (S("beta", k="k"), num(2))), given=[S("p", k="k")]),
             mul(S("V_A"), ex.Op("pow", (mul(num(2), S("p", k="k"), S("q", k="k")), num(-1)))),
             {"k": "sites"})
    assert qformat(lw.slope.request) == "slope(beta ** 2 ~ (2 * p * q) ** (-1); over=sites)"
    assert ex.to_text(lw.scale) == "V_A"


def test_a_spec_scalar_in_a_regressor_is_its_value_and_one_over_m_a_site_mean():
    U = ssum("k", mul(ex.Op("pow", (mul(num(2), S("p", k="k"), S("q", k="k")), S("alpha"))),
                      S("x", i="i", k="k"), S("x", i="j", k="k")))
    lw = low(stat("mean", mul(S("g", i="i"), S("g", i="j")), given=[S("pi", i="i", j="j")]), mul(S("V_A"), U),
             {"(i, j)": "close_family"}, spec={"population.alpha": -1.0})
    assert "sum_sites((2 * p * q) ** (-1) * x[i] * x[j])" in qformat(lw.slope.request)
    lw = low(S("g", i="i"), mul(ex.Op("div", (num(1), S("M"))), ssum("k", S("x", i="i", k="k"))),
             {"i": "individuals"})
    assert qformat(lw.identity["diff"].request) == "max(abs(g - mean_sites(x)))"


# -- ensembles ----------------------------------------------------------------------------------

def test_an_ensemble_of_a_population_quantity_is_an_ensemble_leaf():
    lw = low(stat("mean", S("V_A")), S("VA0"), {}, replicate_level="traits")
    assert lw.form == "population" and lw.level == "traits"
    (key, (st, tree)), = lw.ensemble.items()
    assert st == "mean" and ex.to_text(tree) == "V_A" and ex.to_text(lw.lhs) == key


def test_an_ensemble_covariance_of_unit_level_arguments_is_a_regression_within_each_draw():
    rhs = ex.Op("div", (stat("cov", S("x_allele", u="u", i="i", k="k"), S("x_allele", u="v", i="j", k="k")),
                        mul(S("p", k="k"), S("q", k="k"))))
    lw = low(S("Theta_uv", u="u", v="v", i="i", j="j", k="k"), rhs,
             {"u": "origins", "v": "origins", "(i, j)": "close_family", "k": "sites"},
             replicate_level="founders")
    assert lw.form == "conditional" and lw.level == "founders"
    assert qformat(lw.slope.request) == ("slope(x_u[i] * x_v[j] ~ p * q * Theta_uv; pairs=close_family, "
                                        "pool=true, by=site)")
    assert lw.slope.dims == {"site": "k", "origin_u": "u", "origin_v": "v"}


def test_a_symbol_waiting_on_a_quantity_and_one_with_no_binding():
    with pytest.raises(LW.Refusal) as e:
        low(stat("mean", S("todo")), num(1), {}, replicate_level="traits")
    assert e.value.verdict == "not_run"
    with pytest.raises(LW.Refusal) as e:
        low(S("nobind"), stat("var", S("g", i="i")), {"i": "individuals"})
    assert e.value.verdict == "not_applicable"


# -- the engine: requirements and judging -------------------------------------------------------

def sheet():
    return {"population": {"genome": {"kind": "unlinked_sites", "n_sites": 20},
                           "founders": {"kind": "independent", "n": 100},
                           "traits": {"traits": [{"name": "y", "components": [
                               {"kind": "additive", "var": 0.5}, {"kind": "noise", "var": 0.5}]}]},
                           "seed": {"project": 1}, "schedule": [{"generations": 3}]}}


def claim(label, pos, lhs, rhs, *, relation="=", for_=None, options=None, tolerance=None):
    return {"position": pos, "section": None, "kind": "claim", "label": label,
            "anchor": {"kind": "label", "value": label}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "claim_kind": "quantitative", "relation": relation,
            "lhs": ex.to_json(lhs), "rhs": ex.to_json(rhs), "for": for_ or {}, "scenarios": ["sc"],
            "rests_on": [], "methods": ["simulation"], "tolerance": tolerance or {},
            "options": options or {}}


def plan(items, replicates=3):
    return {"schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {},
            "relation_sets": {}, "symbols": copy.deepcopy([d for d in SYMBOLS]),
            "scenarios": {"sc": {"kind": "simulation", "profiles": {"toy": sheet()},
                                 "replicates": replicates}}, "items": items}


class Fake:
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
                self.seen.append((text, m["on"], dict(spec.get("draws") or {})))
                rec = self.fn(text, m["on"], spec, rng)
                out.append(Measurement(id=m["id"], quantity=m["quantity"], on=m["on"],
                                       provenance={"study": sid, **rec.pop("provenance", {})}, **rec))
        return RunResult(out, [])


def run(p, fn):
    eng = E.Engine(p, "toy")
    fake = Fake(fn)
    return eng, eng.run(fake), fake


def result(res, cid):
    return next(r for r in res if r.subject["id"] == cid)


def test_an_identity_holds_to_floating_point_and_the_worst_replicate_decides():
    c = claim("id", 1, S("g", i="i"), ssum("k", mul(S("beta", k="k"), S("x", i="i", k="k"))),
              for_={"i": "individuals"})

    def world(bad_replicate=None):
        def fn(text, on, spec, rng):
            r = spec["population"]["seed"]["replicate"]
            if text.startswith("max("):
                return {"value": 1e-3 if r == bad_replicate else 1e-15, "se_method": "none"}
            return {"value": 0.7, "se": 0.01, "se_method": "analytic"}
        return fn

    _, res, _ = run(plan([c]), world())
    assert result(res, "id").verdict.value == "holds"
    _, res, _ = run(plan([c]), world(bad_replicate=2))
    rec = result(res, "id")
    assert rec.verdict.value == "violated" and rec.deviation == pytest.approx(1e-3 / 0.7)


def r8_claim():
    lhs = stat("mean", S("x_allele", u="u", i="i", k="k"),
               given=[S("x_allele", u="m", i="u(i)", k="k"), S("x_allele", u="p", i="u(i)", k="k")])
    rhs = mul(num(0.5), add(S("x_allele", u="m", i="u(i)", k="k"), S("x_allele", u="p", i="u(i)", k="k")))
    return claim("r8", 1, lhs, rhs, for_={"u": "origins", "i": "individuals", "k": "sites"})


def r8_world(slopes, sds, units, flat_site=None):
    """Per site: its slope, the regressor's spread and the number of units (``flat_site`` has no
    spread: its slope is NaN, as a singular solve gives)."""
    def fn(text, on, spec, rng):
        labels, values, ns = [], [], []
        if text.startswith("slope("):
            for o in "mp":
                for s, b in enumerate(slopes):
                    b = float("nan") if s == flat_site else b + rng.normal(0, 1e-4)
                    # the quantity API labels a coefficient by its regressor at the origin
                    role = "mother" if o == "m" else "father"
                    labels += [[o, s, "intercept"], [o, s, f"x_m[{role}] + x_p[{role}]"]]
                    values += [rng.normal(0, 1e-4), b]
                    ns += [units[s]] * 2
            return {"value": values, "se": [1e-3] * len(values), "se_method": "analytic",
                    "n_units": ns, "index": {"name": ["origin", "site", "coefficient"], "labels": labels}}
        for o in "mp":
            for s, sd in enumerate(sds):
                labels.append([o, s])
                values.append(0.0 if s == flat_site else sd)
        return {"value": values, "se": [0.01] * len(values), "se_method": "analytic",
                "index": {"name": ["origin", "site"], "labels": labels}}
    return fn


def test_a_conditional_fit_per_site_is_combined_within_each_replicate_and_judged_once():
    c = r8_claim()
    eng, res, fake = run(plan([c], replicates=5), r8_world([0.5, 0.5, 0.5], [0.4] * 3, [100] * 3))
    rec = result(res, "r8")
    assert any(t == "slope(x_u ~ (x_m[u] + x_p[u]); by=site)" for t, _, _ in fake.seen)
    # the sites are combined: the labels left are the origins (two coefficients each)
    assert rec.verdict.value == "holds" and len(rec.table) == 4
    assert {r["label"] for r in rec.table} == {"m", "p"}
    # one site off by 30% of three equal ones moves the combined slope by 10%: violated
    _, res, _ = run(plan([c], replicates=5), r8_world([0.5, 0.65, 0.5], [0.4] * 3, [100] * 3))
    assert result(res, "r8").verdict.value == "violated"


def test_sites_are_weighted_by_their_units_times_the_regressors_variance():
    c = r8_claim()
    # the off site has a tiny spread and few units: its weight is 10 * 0.01**2 against 1000 * 0.4**2
    _, res, _ = run(plan([c], replicates=5), r8_world([0.5, 0.9, 0.5], [0.4, 0.01, 0.4], [1000, 10, 1000]))
    rec = result(res, "r8")
    assert rec.verdict.value == "holds", rec.messages
    # a site whose regressor has no spread carries no weight (its slope is NaN)
    _, res, _ = run(plan([c], replicates=5), r8_world([0.5, 0.5, 0.5], [0.4] * 3, [100] * 3, flat_site=1))
    assert result(res, "r8").verdict.value == "holds"


def test_a_regressor_with_no_spread_in_any_site_is_an_error_naming_the_request():
    c = r8_claim()
    world = r8_world([0.5], [0.0], [100], flat_site=0)
    _, res, _ = run(plan([c], replicates=3), world)
    rec = result(res, "r8")
    assert rec.verdict.value == "error"
    assert "slope(x_u ~ (x_m[u] + x_p[u]); by=site)" in rec.messages[0]
    assert "no spread within any site" in rec.messages[0]


def test_a_regressor_with_no_spread_is_an_error_naming_the_request_whatever_compile_thought():
    lhs = stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")])
    c = claim("ck", 1, lhs, mul(S("V_A"), S("pi", i="i", j="j")), for_={"(i, j)": "close_family"})

    def fn(text, on, spec, rng):
        if text.startswith("slope("):
            return {"value": [0.0, None], "se": [1e-3, None], "se_method": "jackknife",
                    "index": {"name": "coefficient", "labels": ["intercept", "pi_hat"]}}
        if text.startswith("sd("):
            return {"value": 0.0, "se": 0.0, "se_method": "jackknife"}
        return {"value": 0.5, "se": 0.01, "se_method": "analytic"}

    _, res, _ = run(plan([c], replicates=3), fn)
    rec = result(res, "ck")
    assert rec.verdict.value == "error"
    assert "slope(y[i] * y[j] ~ pi_hat; pairs=close_family, pool=true)" in rec.messages[0]
    assert "no spread in the fitted index set" in rec.messages[0]


def test_a_pooled_fit_reports_its_pairs_per_relation():
    lhs = stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")])
    c = claim("ck", 1, lhs, mul(S("V_A"), S("pi", i="i", j="j")), relation="≈",
              for_={"(i, j)": "close_family"})

    def fn(text, on, spec, rng):
        if text.startswith("slope("):
            return {"value": [rng.normal(0, 1e-4), 0.5 + rng.normal(0, 1e-4)], "se": [1e-3, 1e-3],
                    "se_method": "jackknife", "index": {"name": "coefficient", "labels": ["intercept", "pi_hat"]},
                    "provenance": {"pairs_by_relation": {"mates": 40, "parent_offspring": 80}}}
        if text.startswith("sd("):
            return {"value": 0.2, "se": 0.01, "se_method": "jackknife"}
        return {"value": 0.5 + rng.normal(0, 1e-5), "se": 0.01, "se_method": "analytic"}

    _, res, fake = run(plan([c], replicates=6), fn)
    rec = result(res, "ck")
    assert any(t == "slope(y[i] * y[j] ~ pi_hat; pairs=close_family, pool=true)" for t, _, _ in fake.seen)
    assert rec.verdict.value == "holds"
    assert rec.table[0]["pairs_by_relation"] == {"mates": 40, "parent_offspring": 80}


def ensemble_plan(lhs, rhs, level_counts, **options):
    p = plan([claim("en", 1, lhs, rhs, relation="≈", options={"replicate_level": "traits", **options})])
    p["scenarios"]["sc"]["replicates"] = level_counts
    return p


def test_ensemble_draws_are_planned_only_for_the_claims_that_need_them():
    p = ensemble_plan(stat("mean", S("V_A")), S("VA0"), {"population": 2, "traits": 4})
    p["items"].append(claim("plain", 2, stat("var", S("g", i="i")), S("V_A"), for_={"i": "individuals"}))
    eng = E.Engine(p, "toy")
    studies = eng.requirements()
    roles = sorted((r.replicate, tuple(sorted((r.draws or {}).items()))) for st in studies for r in st.roles)
    assert roles == [(r, d) for r in range(2) for d in ((), (("traits", 1),), (("traits", 2),),
                                                         (("traits", 3),))]
    for st in studies:
        texts_ = {qformat(m["quantity"]) for m in st.spec["measurements"]}
        drawn = st.roles[0].draws
        assert ("var(g)" in texts_) and (("var(g) " not in texts_))
        if drawn:
            assert st.spec["draws"]["traits"] == drawn["traits"]
            assert all(not t.startswith("each(") for t in texts_)
    assert E.Role.from_dict(E.Role(0, 1, None, {"traits": 2}).to_dict()) == E.Role(0, 1, None, {"traits": 2})


def test_an_ensemble_mean_averages_the_draws_and_populations_are_the_replicates():
    p = ensemble_plan(stat("mean", S("V_A")), num(0.5), {"population": 4, "traits": 5})

    def world(bias):
        def fn(text, on, spec, rng):
            d = (spec.get("draws") or {}).get("traits", 0)
            if text == "var(g)":            # the draws scatter around 0.5 (+ bias)
                return {"value": 0.5 + bias + 0.02 * (d - 2) + rng.normal(0, 1e-4), "se": 0.01,
                        "se_method": "analytic"}
            return {"value": 0.5, "se": 0.0, "se_method": "exact"}
        return fn

    _, res, _ = run(p, world(0.0))
    rec = result(res, "en")
    assert rec.verdict.value == "holds" and rec.replicates == 4
    assert "4 populations are the replicates" in rec.messages[0]
    _, res, _ = run(p, world(0.2))
    assert result(res, "en").verdict.value == "violated"


def test_an_ensemble_whose_draws_are_identical_is_an_error():
    # backstop (design 2.3): whatever the cause, a draw-level leaf with exactly zero spread across
    # the draws of a population says nothing about the claim
    p = ensemble_plan(stat("mean", S("V_A")), num(0.5), {"population": 3, "traits": 4})

    def world(spread):
        def fn(text, on, spec, rng):
            d = (spec.get("draws") or {}).get("traits", 0)
            if text == "var(g)":
                return {"value": 0.5 + spread * d, "se": 0.01, "se_method": "analytic"}
            return {"value": 0.5, "se": 0.0, "se_method": "exact"}
        return fn

    _, res, _ = run(p, world(0.0))
    rec = result(res, "en")
    assert rec.verdict.value == "error"
    assert "identical (zero spread" in " ".join(rec.messages)
    _, res, _ = run(p, world(1e-12))                    # any spread at all is not this error
    assert result(res, "en").verdict.value != "error"


def test_an_ensemble_variance_from_one_population_is_inconclusive():
    p = ensemble_plan(stat("var", S("V_A")), num(0.5), {"population": 1, "traits": 3})
    _, res, _ = run(p, lambda text, on, spec, rng: {"value": 0.5, "se": 0.01, "se_method": "analytic"})
    rec = result(res, "en")
    assert rec.verdict.value == "inconclusive" and "several populations" in rec.messages[0]


def test_an_ensemble_regression_is_averaged_over_the_draws_of_each_population():
    lhs = stat("mean", mul(S("g", i="i"), S("g", i="j")), given=[])
    p = ensemble_plan(lhs, mul(S("V_A"), S("pi", i="i", j="j")), {"population": 3, "traits": 4})
    p["items"][0]["for"] = {"(i, j)": "close_family"}

    def fn(text, on, spec, rng):
        d = (spec.get("draws") or {}).get("traits", 0)
        if text.startswith("slope("):          # each draw is off by +-0.1; their mean is right
            b = 0.5 * (1 + 0.1 * (1 if d % 2 else -1))
            return {"value": [0.0, b + rng.normal(0, 1e-4)], "se": [1e-3, 1e-3], "se_method": "jackknife",
                    "index": {"name": "coefficient", "labels": ["intercept", "pi_hat"]}}
        if text.startswith("sd("):
            return {"value": 0.2, "se": 0.01, "se_method": "jackknife"}
        return {"value": 0.5, "se": 0.01, "se_method": "analytic"}

    eng, res, fake = run(p, fn)
    rec = result(res, "en")
    assert rec.verdict.value == "holds", rec.messages
    assert {d.get("traits", 0) for t, _, d in fake.seen if t.startswith("slope(")} == {0, 1, 2, 3}


def test_a_quantity_against_its_expectation_is_judged_by_its_coefficient_of_variation():
    """``V_A ≈ E[V_A]`` at level traits: V_A changes with the effect draw, so it is read in every
    draw; its mean deviation from the ensemble mean is zero by construction. The judged number is
    the root mean square of the relative deviation over the draws (the coefficient of variation)."""
    p = ensemble_plan(S("V_A"), stat("mean", S("V_A")), {"population": 2, "traits": 40})

    def world(cv):
        def fn(text, on, spec, rng):
            assert text == "var(g)"
            d = (spec.get("draws") or {}).get("traits", 0)
            r = np.random.default_rng([spec["population"]["seed"]["value"] % (2 ** 32), d])
            return {"value": 0.5 * (1 + cv * r.standard_normal()), "se": 0.01, "se_method": "analytic"}
        return fn

    eng, res, fake = run(p, world(0.005))
    chk = next(c for c, _ in eng.claim_runs)
    assert chk.per_draw and all(t == "var(g)" for t, _, _ in fake.seen)
    assert {d.get("traits", 0) for _, _, d in fake.seen} == set(range(40))     # read in every draw
    rec = result(res, "en")
    assert rec.verdict.value == "holds", rec.messages
    assert rec.deviation == pytest.approx(0.005, rel=0.35) and rec.df == 2 * 39
    assert rec.se == pytest.approx(rec.deviation / np.sqrt(2 * 78))
    _, res, _ = run(p, world(0.2))
    rec = result(res, "en")
    assert rec.verdict.value == "violated" and rec.deviation == pytest.approx(0.2, rel=0.35)
    assert "coefficient of variation" in rec.messages[0]


def test_a_leaf_that_does_not_change_with_the_draw_is_read_once_per_population():
    """A genotype quantity beside an ensemble mean at level traits is not redrawn: the draw studies
    do not measure it, and the claim is judged on the ensemble mean as before."""
    p = ensemble_plan(stat("mean", S("V_A")), S("H"), {"population": 3, "traits": 4})
    p["symbols"].append({"id": "H", "tex": "H", "bindings": {"psgs": "mean_ld_score"}})
    eng = E.Engine(p, "toy")
    chk = next(c for c, _ in eng.claim_runs)
    assert chk.problem is None and chk.per_draw == ()
    for st in eng.requirements():
        texts_ = {qformat(m["quantity"]) for m in st.spec["measurements"]}
        if st.roles[0].draws:
            assert texts_ == {"var(g)"}
        else:
            assert texts_ == {"var(g)", "mean_ld_score"}


# -- review corrections (design 5.8, df87e9c) --------------------------------------------------------

ALPHA = "population.traits.traits[name=y].components[kind=additive].alpha"


def test_a_spec_scalar_comes_from_each_studys_own_spec_so_a_sweep_changes_the_request():
    """alpha inlined into a unit-level regressor: the sweep's studies ask for (2pq)^alpha at each
    value of the sweep, and each value is judged on its own requests."""
    U = ssum("k", mul(ex.Op("pow", (mul(num(2), S("p", k="k"), S("q", k="k")), S("alpha"))),
                      S("x", i="i", k="k"), S("x", i="j", k="k")))
    lhs = stat("mean", mul(S("g", i="i"), S("g", i="j")), given=[S("pi", i="i", j="j")])
    c = claim("cg", 2, lhs, mul(S("V_A"), U), relation="≈", for_={"(i, j)": "close_family"})
    blk = {"parameter": {ALPHA: [-1.0, 0.0]}, "replicates": 3, "targets": ["cg"]}
    a = {"position": 1, "section": None, "kind": "assumption", "label": "Alpha",
         "anchor": {"kind": "box", "value": "Alpha"}, "quote": None, "status": "active", "reason": None,
         "scope_as_of": None, "assumption_kind": "assumption", "statement": "", "start": 1,
         "ends": {"kind": "never"}, "conditional_ends": [], "checks": {"sensitivity": blk},
         "justifies": [], "expect": {"sc": "holds"}, "structural": {}, "excluded": False,
         "decided_by": None}
    p = plan([a, c])
    p["symbols"] = [dict(d, bindings={"spec": ALPHA}) if d["id"] == "alpha" else d for d in p["symbols"]]
    eng = E.Engine(p, "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.spec_paths == (ALPHA,)
    by_alpha = {}
    for st in eng.requirements():
        slope = [qformat(m["quantity"]) for m in st.spec["measurements"] if m["quantity"]["stat"] == "slope"]
        for role in st.roles:
            if role.sweep is not None:
                by_alpha.setdefault(role.sweep["value"], set()).update(slope)
    assert by_alpha[-1.0] == {"slope(g[i] * g[j] ~ sum_sites((2 * p * q) ** (-1) * x[i] * x[j]); "
                              "pairs=close_family, pool=true)"}
    assert by_alpha[0.0] == {"slope(g[i] * g[j] ~ sum_sites((2 * p * q) ** 0 * x[i] * x[j]); "
                             "pairs=close_family, pool=true)"}

    def fn(text, on, spec, rng):            # right only for the alpha of the study's own spec
        if text.startswith("slope("):
            a_ = get_alpha(spec)
            ok = ("** (-1)" in text) == (a_ == -1.0)
            return {"value": [0.0, 0.5 if ok else 0.9], "se": [1e-3, 1e-3], "se_method": "jackknife",
                    "index": {"name": "coefficient", "labels": ["intercept", text.split("~ ")[1].split(";")[0]]}}
        if text.startswith("sd("):
            return {"value": 0.2, "se": 0.01, "se_method": "jackknife"}
        return {"value": 0.5, "se": 0.01, "se_method": "analytic"}

    _, res, _ = run(p, fn)
    sens = next(r for r in res if r.check.value == "sensitivity")
    assert [pt["verdict"] for pt in sens.sweep["targets"][0]["curve"]] == ["holds", "holds"]


def get_alpha(spec):
    return E.get_path(spec, ALPHA)


def test_a_conditional_variance_of_a_centered_symbol_is_the_conditional_mean_of_its_square():
    lw = low(stat("var", S("x_allele", u="u", i="i", k="k"), given=[S("f_hat", i="u(i)")]),
             mul(num(0.5), S("p", k="k"), S("q", k="k"), add(num(1), ex.Op("neg", (S("f_hat", i="u(i)"),)))),
             {"u": "origins", "i": "individuals", "k": "sites"})
    assert lw.form == "conditional"
    assert qformat(lw.slope.request).startswith("slope(x_u ** 2 ~ ")
    with pytest.raises(LW.Refusal, match="needs a centered argument.*x\\[i"):
        low(stat("var", S("x", i="i", k="k"), given=[S("p", k="k")]), mul(S("p", k="k"), S("q", k="k")),
            {"i": "individuals", "k": "sites"})


def test_a_unit_level_side_against_a_number_is_an_identity_over_units():
    lw = low(S("Th", i="i", j="j"), num(0.1875), {"(i, j)": "maternal_half_siblings"})
    assert lw.form == "identity"
    assert qformat(lw.identity["diff"].request) == "max(abs(Theta_hat - 0.1875); pairs=maternal_half_siblings)"
    lw = low(S("g", i="i"), S("alpha"), {"i": "individuals"}, spec={"population.alpha": 0.0})
    assert lw.form == "identity" and lw.spec_paths == ("population.alpha",)
    with pytest.raises(LW.Refusal, match="other is a population quantity"):
        low(S("g", i="i"), S("V_A"), {"i": "individuals"})


def test_the_pedigree_constants_come_from_the_variable_registry():
    assert all(LW.pedigree_only(n) for n in ("pi_hat", "Theta_hat", "Theta_hat_mp", "d_deg", "n_cpaths"))
    assert not any(LW.pedigree_only(n) for n in ("A", "Theta_uv", "IBS", "y", "p"))
    lhs = stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("Th", i="i", j="j")])
    with pytest.raises(LW.Refusal, match="constant over"):
        low(lhs, mul(S("V_A"), S("Th", i="i", j="j")), {"(i, j)": "full_siblings"})


def test_an_entrys_own_regressor_is_honored():
    lhs = stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")])
    reg = ex.to_json(add(S("pi", i="i", j="j"), S("Th", i="i", j="j")))
    lw = low(lhs, mul(S("V_A"), S("pi", i="i", j="j")), {"(i, j)": "close_family"}, regressor=reg)
    assert qformat(lw.slope.request) == ("slope(y[i] * y[j] ~ (pi_hat + Theta_hat); pairs=close_family, "
                                        "pool=true)")
    assert ex.to_text(lw.scale) == "V_A"


def test_a_regressor_that_varies_only_across_sites_is_one_fit_over_units_and_sites():
    """E[x_ik^2 | p_k] = 2 p_k q_k: the regressor has no spread within a site, so the request is the
    pooled one (no site label), not a fit per site."""
    lw = low(stat("mean", ex.Op("pow", (S("x", i="i", k="k"), num(2))), given=[S("p", k="k")]),
             mul(num(2), S("p", k="k"), S("q", k="k")), {"i": "individuals", "k": "sites"})
    assert lw.pooled_sites and lw.site_combine is None
    assert qformat(lw.slope.request) == "slope(x ** 2 ~ p * q; over=units_and_sites)"
    assert "site" not in lw.slope.dims
    lw = low(stat("mean", S("x_allele", u="u", i="i", k="k"),
                  given=[S("x_allele", u="m", i="u(i)", k="k")]),
             S("x_allele", u="m", i="u(i)", k="k"), {"u": "origins", "i": "individuals", "k": "sites"})
    assert lw.site_combine == "k" and lw.slope.request["by"] == "site"


def test_the_generations_option_asks_only_for_the_generations_judged():
    c = claim("gx", 1, stat("var", S("x_perp", t="t+1", i="i", k="k")), mul(S("p", k="k"), S("q", k="k")),
              for_={"t": "generations", "i": "individuals", "k": "sites"},
              options={"generations": [0, 1]})
    eng = E.Engine(plan([c]), "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    ons = {qformat(q): on for _, q, on in chk.requests()}
    assert ons["var(x_perp; by=site)"] == {"generation": [1, 2]}         # t + 1 for t in 0, 1
    assert ons["each(p * q; over=sites)"] == {"generation": [0, 1]}
    c["options"] = {"generations": {"from": 2}}                        # the schedule has 4 generations
    eng = E.Engine(plan([c]), "toy")
    ons = {qformat(q): on for _, q, on in next(ck for ck, _ in eng.claim_runs).requests()}
    assert ons["var(x_perp; by=site)"] == {"generation": [3]}
    assert ons["each(p * q; over=sites)"] == {"generation": [2, 3]}


def test_the_text_route_leaves_site_slots_unnamed_inside_a_site_sum_and_beside_named_indices():
    # sum_over(k, beta**2; over=site): a bare site symbol inside the sum is at the sum's index
    lw = low(S("V_A"), ssum("k", ex.Op("pow", (S("beta"), num(2)))), {})
    assert texts(lw) == ["sum(beta ** 2; over=sites)"]
    # D[t=t+1] with `for: {t, k}`: the site slot it does not name is the claim's site letter
    lw = low(S("D", t="t+1"), mul(S("p", k="k"), S("q", k="k")), {"t": "generations", "k": "sites"})
    leaves = list(lw.leaves.values())
    assert qformat(leaves[0].request) == "each(D_nongametic; over=sites)"
    assert leaves[0].dims == {"generation": "t", "site": "k"} and leaves[0].shift == {"t": 1}


def test_replicates_may_be_given_per_profile():
    from popstatgensim.checks.core.plan import Scenario

    p = ensemble_plan(stat("mean", S("V_A")), num(0.5), {})
    sc = p["scenarios"]["sc"]
    sc["profiles"]["full"] = copy.deepcopy(sc["profiles"]["toy"])
    sc["replicates"] = {"toy": {"population": 2, "traits": 3}, "full": {"population": 4, "traits": 5}}
    assert len(E.Engine(p, "toy").requirements()) == 2 * 3
    assert len(E.Engine(p, "full").requirements()) == 4 * 5
    s = Scenario.from_dict("sc", sc)
    assert s.counts("toy") == {"population": 2, "traits": 3} and s.counts() == {"population": 2, "traits": 3}
    assert s.studies(("traits",), "full")[-1] == {"replicate": 3, "draws": {"traits": 4}}
    with pytest.raises(ValueError, match="must name every profile"):
        Scenario.from_dict("sc", {**sc, "replicates": {"toy": 2}})
    with pytest.raises(ValueError, match="of profile full"):
        Scenario.from_dict("sc", {**sc, "replicates": {"toy": 2, "full": {"population": 0}}})


def test_a_statistic_as_written_in_a_lowered_claim_reads_the_generation_letter_of_on():
    """R90's form: `var(g_perp)` written as text, `on: {generation: t+1}`, against a site sum per t."""
    c = claim("r90", 1, ex.Stat("var", (ex.Sym("g_perp"),), (), ()),
              ssum("k", mul(ex.Op("pow", (S("beta"), num(2))), S("D", t="t"))),
              for_={"t": "generations"}, options={"on": {"generation": "t+1"}})
    eng = E.Engine(plan([c]), "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.problem is None
    lf = chk.leaves["var(g_perp)"]
    assert lf.on == {"generation": "each"} and lf.dims == {"generation": "t"} and lf.shift == {"t": 1}


# -- review corrections (design 5.8, ef9036c) --------------------------------------------------------

def draw_world(kappa_cycle=(3.0, 4.0)):
    """var(g) steps by 0.05 per draw about 0.5; kappa alternates; no noise."""
    def fn(text, on, spec, rng):
        d = (spec.get("draws") or {}).get("traits", 0)
        if text == "var(g)":
            return {"value": 0.5 + 0.05 * (d - 2), "se": 0.01, "se_method": "analytic"}
        assert text == "kappa", text
        return {"value": kappa_cycle[d % len(kappa_cycle)], "se": 0.0, "se_method": "analytic"}
    return fn


def test_a_ratio_of_ensemble_moments_against_a_formula_in_a_redrawn_leaf_is_a_population_claim():
    """R40/cv's shape: a per-draw kappa is not a moment of the quantity on the other side, so it is
    replaced by its mean over the draws and the claim is judged per population, not as a quantity
    against its expectation (design 5.8)."""
    # Var over the 5 draws of var(g) is 0.00625; the mean of kappa over them is 3.4
    c = 0.00625 / 3.4
    p = ensemble_plan(stat("var", S("V_A")), mul(S("kappa"), num(c)), {"population": 2, "traits": 5},
                      )
    p["items"][0]["tolerance"] = {"rel": 0.05}
    eng, res, fake = run(p, draw_world())
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.problem is None and chk.per_draw == ()
    assert chk.leaves["kappa"].kind == "ensemble" and chk.leaves["kappa"].stat == "mean"
    assert {t for t, _, d in fake.seen if d} == {"var(g)", "kappa"}       # both read in every draw
    rec = result(res, "en")
    assert rec.verdict.value == "holds", rec.messages
    assert rec.deviation == pytest.approx(0.0, abs=1e-9)
    assert any("replaced by its mean over the draws" in m for m in rec.messages)
    assert not any("coefficient of variation" in m for m in rec.messages)
    _, res, _ = run(p, draw_world((3.0, 8.0)))                           # mean 5.0: off by 32%
    assert result(res, "en").verdict.value == "violated"


def test_a_quantity_against_its_own_moment_stays_the_expectation_form():
    """V_A against E[V_A], with kappa beside it read as a moment of the same draws: only the
    quantity compared with a moment of itself is judged by its coefficient of variation."""
    p = ensemble_plan(mul(S("V_A"), S("kappa")), mul(stat("mean", S("V_A")), S("kappa")),
                      {"population": 2, "traits": 5})
    eng = E.Engine(p, "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.problem is None and chk.per_draw == ("V_A",)
    assert chk.leaves["kappa"].kind == "ensemble" and chk.leaves["V_A"].kind != "ensemble"


def test_v_a_against_its_expectation_at_a_cv_of_0_109_is_judged_against_the_approx_band_of_0_05():
    """The 200-site toy's coefficient of variation (0.109) is outside the policy's `approx` band
    (0.05): violated with enough draws to say so, inconclusive with a few, never holds. (An earlier
    end-to-end run reported `holds` only because its claim carried an explicit `rel: 0.5`.)"""
    def world(text, on, spec, rng):
        d = (spec.get("draws") or {}).get("traits", 0)
        r = np.random.default_rng([spec["population"]["seed"]["value"] % (2 ** 32), d])
        return {"value": 0.5 * (1 + 0.109 * r.standard_normal()), "se": 0.01, "se_method": "analytic"}

    p = ensemble_plan(S("V_A"), stat("mean", S("V_A")), {"population": 2, "traits": 40})
    assert E.Engine(p, "toy").claim_runs[0][0].tolerance == {"rel": 0.05}
    rec = result(run(p, world)[1], "en")
    assert rec.verdict.value == "violated", rec.messages
    assert rec.band == pytest.approx(0.05) and rec.deviation == pytest.approx(0.109, rel=0.3)
    # the record shows what was judged: the coefficient of variation against 0 within the band, not
    # the means of V_A and E[V_A], which agree by construction (the toy run's R40 showed those two
    # equal numbers beside its `violated`)
    assert rec.lhs == rec.deviation and rec.rhs == 0.0
    assert rec.table[0]["mean_lhs"] == pytest.approx(rec.table[0]["mean_rhs"])
    assert any(m.startswith("judged: relative deviation") for m in rec.messages)
    p = ensemble_plan(S("V_A"), stat("mean", S("V_A")), {"population": 2, "traits": 4})
    assert result(run(p, world)[1], "en").verdict.value == "inconclusive"
    p["items"][0]["tolerance"] = {"rel": 0.5}
    assert result(run(p, world)[1], "en").verdict.value == "holds"


# -- a regressor that reads both people and sites (design 5.8) -------------------------------------------

def fhat_claim():
    """E[x_u^2 | f_hat[u]] = 1/2 p_k q_k (1 - f_hat[u]) per origin and site: the regressor mixes a
    site factor (p_k q_k) with a person's variable."""
    lhs = stat("var", S("x_allele", u="u", i="i", k="k"), given=[S("f_hat", i="u(i)")])
    rhs = mul(num(0.5), S("p", k="k"), S("q", k="k"), add(num(1), ex.Op("neg", (S("f_hat", i="u(i)"),))))
    return claim("fh", 1, lhs, rhs, for_={"u": "origins", "i": "individuals", "k": "sites"})


def fhat_world(within_sd, slope=0.5, ybar_factor=1.0, n_sites=4):
    """``within_sd`` is the regressor's spread inside every site (0: it has none); the site means of
    the regressor are spread across sites, and the response's means are ``ybar_factor`` times the
    claimed 0.5 * mean regressor."""
    ubar = [0.10, 0.15, 0.20, 0.24][:n_sites]

    def fn(text, on, spec, rng):
        labels, values = [], []
        if text.startswith("slope("):
            for o in "mp":
                role = "mother" if o == "m" else "father"
                for s in range(n_sites):
                    labels += [[o, s, "intercept"], [o, s, f"p * q * (1 - f_hat[{role}])"]]
                    values += [0.0, slope if within_sd else float("nan")]
            return {"value": values, "se": [1e-3] * len(values), "se_method": "analytic",
                    "n_units": [100] * len(values),
                    "index": {"name": ["origin", "site", "coefficient"], "labels": labels}}
        for o in "mp":
            for s in range(n_sites):
                labels.append([o, s])
                if text.startswith("sd("):
                    values.append(within_sd)
                elif text.startswith("mean(x_u"):
                    values.append(0.5 * ybar_factor * ubar[s] + rng.normal(0, 1e-5))
                else:
                    assert text.startswith("mean(p * q"), text
                    values.append(ubar[s])
        return {"value": values, "se": [0.0] * len(values), "se_method": "analytic",
                "index": {"name": ["origin", "site"], "labels": labels}}
    return fn


def test_a_regressor_that_reads_people_and_sites_also_requests_the_per_site_means():
    eng = E.Engine(plan([fhat_claim()]), "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.problem is None
    texts_ = {qformat(q) for _, q, _ in chk.requests()}
    assert {"slope(x_u ** 2 ~ p * q * (1 - f_hat[u]); by=site)", "sd(p * q * (1 - f_hat[u]); by=site)",
            "mean(x_u ** 2; by=site)", "mean(p * q * (1 - f_hat[u]); by=site)"} <= texts_
    # a regressor made of people alone has no site factor: no site means
    c = r8_claim()
    chk = next(ck for ck, _ in E.Engine(plan([c]), "toy").claim_runs)
    assert not chk.extra["site_mean_leaves"]


def test_the_within_site_fit_is_used_where_the_regressor_has_spread_within_sites_and_says_so():
    _, res, _ = run(plan([fhat_claim()], replicates=4), fhat_world(0.05))
    rec = result(res, "fh")
    assert rec.verdict.value == "holds", rec.messages
    assert any("has spread within the sites: within-site fits combined" in m for m in rec.messages)
    assert not any("across-site" in m for m in rec.messages)
    # the within-site slopes are off by 30% while the site means agree with the claim: within decides
    _, res, _ = run(plan([fhat_claim()], replicates=4), fhat_world(0.05, slope=0.65))
    assert result(res, "fh").verdict.value == "violated"


def test_the_across_site_fit_of_the_site_means_is_used_where_the_regressor_has_no_spread_within_sites():
    """With f_hat zero everywhere the regressor is p_k q_k alone: every per-site fit is singular, so
    the judge fits the per-site means across sites, and says it did."""
    _, res, _ = run(plan([fhat_claim()], replicates=4), fhat_world(0.0))
    rec = result(res, "fh")
    assert rec.verdict.value == "holds", rec.messages
    assert any("no spread within the sites: the across-site fit of the per-site means" in m
               for m in rec.messages)
    assert not any("within-site fits combined" in m for m in rec.messages)
    _, res, _ = run(plan([fhat_claim()], replicates=4), fhat_world(0.0, ybar_factor=0.7))
    assert result(res, "fh").verdict.value == "violated"
    _, res, _ = run(plan([fhat_claim()], replicates=4), fhat_world(0.0, n_sites=2))
    assert result(res, "fh").verdict.value == "error"


def test_the_theoretical_kappa_is_read_once_per_population_where_the_realized_one_is_redrawn():
    """kappa_theory reads no draw: beside an ensemble variance it is an ordinary population leaf
    (no per-draw read, no replacement by a mean), unlike the realized kappa."""
    p = ensemble_plan(stat("var", S("V_A")), mul(S("kappa_th"), num(0.01)), {"population": 2, "traits": 4})
    eng = E.Engine(p, "toy")
    chk = next(ck for ck, _ in eng.claim_runs)
    assert chk.problem is None and chk.per_draw == () and "draw_means" not in chk.extra
    assert chk.leaves["kappa_th"].kind == "measured"
    for st in eng.requirements():
        texts_ = {qformat(m["quantity"]) for m in st.spec["measurements"]}
        assert ("kappa_theory" in texts_) != bool(st.roles[0].draws)      # only on the population's own study


# -- the claim's index options and the plan's relation sets ---------------------------------------

def test_an_identity_honors_the_claims_where_members_and_base_generation():
    """The claim's ``where``, ``members`` and ``base_generation`` restrict the units of every request
    of its identity (the maximum of the difference and the scale), as ``pairs`` does."""
    lw = low(S("Th", i="i", j="j"), num(0.1875), {"(i, j)": "maternal_half_siblings"},
             where="max_mrcas_violated + unrelated_mates_violated == 0", members="anchored",
             base_generation=1)
    want = ("pairs=maternal_half_siblings, members=anchored, "
            "where=max_mrcas_violated + unrelated_mates_violated == 0, base_generation=1)")
    assert qformat(lw.identity["diff"].request) == f"max(abs(Theta_hat - 0.1875); {want}"
    assert qformat(lw.identity["scale"].request) == f"rms(0.1875; {want}"
    # a claim without them is unchanged
    lw = low(S("Th", i="i", j="j"), num(0.1875), {"(i, j)": "maternal_half_siblings"})
    assert qformat(lw.identity["diff"].request) == "max(abs(Theta_hat - 0.1875); pairs=maternal_half_siblings)"
    # a conditional claim over pairs reads them too
    lw = low(stat("mean", mul(S("y", i="i"), S("y", i="j")), given=[S("pi", i="i", j="j")]),
             mul(num(0.5), S("pi", i="i", j="j")), {"(i, j)": "close_family"}, base_generation=2)
    assert "base_generation=2" in qformat(lw.slope.request)


def test_a_relative_base_generation_reaches_every_request_as_written():
    """A claim's ``base_generation: latest-3`` (D-0050) is written onto its requests unquoted, as
    an absolute one is; the measurement resolves it against the population measured."""
    lw = low(S("Th", i="i", j="j"), num(0.1875), {"(i, j)": "maternal_half_siblings"},
             where="max_mrcas_violated + unrelated_mates_violated == 0", members="anchored",
             base_generation="latest-3")
    want = ("pairs=maternal_half_siblings, members=anchored, "
            "where=max_mrcas_violated + unrelated_mates_violated == 0, base_generation=latest-3)")
    assert qformat(lw.identity["diff"].request) == f"max(abs(Theta_hat - 0.1875); {want}"
    assert qformat(lw.identity["scale"].request) == f"rms(0.1875; {want}"


def test_the_identity_form_of_a_claim_is_restricted_by_where_when_measured():
    """End to end on a hand-built pedigree: the identity is exact on the pairs the claim keeps (the
    well-behaved ones) and not on the pairs it drops."""
    from popstatgensim import quantities as Q
    from popstatgensim.population.pedigree import Pedigree

    from quantities.test_unrelated_mates_violated import RELATED_COUPLE

    ped = Pedigree.from_spec(RELATED_COUPLE)
    sib = ped.index(["c1", "c2", "e1", "e2", "w1", "w2", "d1", "d2"])
    texts_ = {}
    for name, opts in (("all", {}), ("kept", {"where": "max_mrcas_violated + unrelated_mates_violated == 0"})):
        lw = low(S("Th", i="i", j="j"),
                 mul(num(0.25), S("n_cp", i="i", j="j"),
                     ex.Op("pow", (num(2), ex.Op("neg", (S("cp_len", i="i", j="j"),))))),
                 {"(i, j)": "full_siblings"}, **opts, members="both")
        texts_[name] = qformat(lw.identity["diff"].request)
    allv = Q.measure(ped, texts_["all"], sib)
    kept = Q.measure(ped, texts_["kept"], sib)
    assert allv.value > 1e-3                    # the inbred pairs break the path formula
    assert kept.value == pytest.approx(0, abs=1e-12) and kept.n_units == 2   # (w1, w2) and (d1, d2)


def test_a_plan_relation_set_in_an_expression_pairs_option_is_written_out():
    """``pairs=<plan set>`` inside a statistic of an expression claim reaches the quantity API as the
    set's relations (the plan's sets are not the registry's)."""
    tree = ex.parse("max(abs(Theta_hat - 0.5 * 2 ** (-d_deg)); pairs=degree_classes, "
                    "where=max_mrcas_violated == 0, members=anchored, base_generation=1)")
    p = plan([claim("deg", 1, tree, num(0), tolerance={"abs": 1e-9})])
    p["relation_sets"] = {"degree_classes": ["full_siblings", "avuncular"],
                          "more_classes": ["degree_classes", "first_cousins"]}
    eng, res, fake = run(p, lambda text, on, spec, rng: {"value": 0.0, "se_method": "none"})
    seen = {t for t, _, _ in fake.seen}
    assert any("pairs=full_siblings+avuncular," in t for t in seen), seen
    assert not any("degree_classes" in t for t in seen)
    assert result(res, "deg").verdict.value in ("holds", "violated")
    # a set of sets, and a set beside a relation
    tree = ex.parse("mean(Theta_hat; pairs=more_classes+mates)")
    p2 = plan([claim("deg2", 1, tree, num(0), tolerance={"abs": 0.01})])
    p2["relation_sets"] = p["relation_sets"]
    _, _, fake = run(p2, lambda text, on, spec, rng: {"value": 0.0, "se_method": "none"})
    assert {t for t, _, _ in fake.seen} == {
        "mean(Theta_hat; pairs=full_siblings+avuncular+first_cousins+mates)"}
