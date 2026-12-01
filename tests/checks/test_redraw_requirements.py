"""The engine's studies of a scenario with a traits-level claim (design 2.3): one `redraw`, one
retention, one population node per replicate, and no draw that changes nothing."""

from __future__ import annotations

import copy

from popstatgensim.checks import engine as E
from popstatgensim.checks.core import expr as ex
from popstatgensim.integration.local import plan_nodes, _refuse_inert_draws
from popstatgensim.integration.simmgr import tool
from popstatgensim.study import complete


SYMBOLS = [
    {"id": "g", "tex": "g_i", "indices": {"i": "individual"}, "bindings": {"psgs": "g"}, "centered": True},
    {"id": "V_A", "tex": "V_A", "bindings": {"psgs": "var(g)"}},
    {"id": "VA0", "tex": "V_0", "bindings": {"psgs": "sum(2*p*q*beta**2; over=sites)"}},
    {"id": "x0", "tex": "x_0", "bindings": {"psgs": "mean(x)"}, "on": {"generation": 0}},
    {"id": "p", "tex": "p_k", "indices": {"k": "site"}, "bindings": {"psgs": "p"}},
    {"id": "q", "tex": "q_k", "indices": {"k": "site"}, "bindings": {"psgs": "q"}},
    {"id": "beta", "tex": "b_k", "indices": {"k": "site"}, "bindings": {"psgs": "beta"}},
]


def sheet():
    return {"population": {
        "genome": {"kind": "unlinked_sites", "n_sites": 20}, "founders": {"kind": "independent", "n": 40},
        "traits": {"traits": [{"name": "y", "components": [{"kind": "additive", "var": 0.5},
                                                           {"kind": "noise", "var": 0.5}]}]},
        "seed": {"project": 1}, "schedule": [{"generations": 4}]}}


def claim(label, lhs, rhs, **kw):
    return {"position": 1, "section": None, "kind": "claim", "label": label,
            "anchor": {"kind": "label", "value": label}, "quote": None, "status": "active",
            "reason": None, "scope_as_of": None, "claim_kind": "quantitative", "relation": "≈",
            "lhs": ex.to_json(lhs), "rhs": ex.to_json(rhs), "for": kw.pop("for_", {}), "scenarios": ["sc"],
            "rests_on": [], "methods": ["simulation"], "tolerance": {}, **kw}


def test_every_study_of_a_scenario_has_the_same_redraw_and_retention_and_no_draw_is_inert():
    ensemble = claim("en", ex.Stat("mean", (ex.Sym("V_A", ()),), (), ()), ex.Sym("VA0", ()),
                     options={"replicate_level": "traits"})
    # reads the genotypes of the founders: the store has to keep every generation, in every study
    plain = claim("plain", ex.Sym("x0", ()), ex.Num(1), options={})
    p = {"schema": "psgs.plan/1", "document": {}, "conventions": {}, "tolerance": {}, "relation_sets": {},
         "symbols": copy.deepcopy(SYMBOLS), "items": [ensemble, plain],
         "scenarios": {"sc": {"kind": "simulation", "profiles": {"toy": sheet()},
                              "replicates": {"population": 2, "traits": 4}}}}
    studies = E.Engine(p, "toy").requirements()
    assert len(studies) == 2 * 4
    assert {tuple(s.spec["redraw"]) for s in studies} == {("traits",)}
    assert {repr(s.spec["population"]["keep_genotypes"]) for s in studies} == {"'all'"}
    pops = {}
    for s in studies:
        spec = complete(s.spec)
        nodes = plan_nodes(tool, spec)
        _refuse_inert_draws(tool, spec, nodes)                     # raises if a draw changes nothing
        pop = next(n for n in nodes if n.kind == "population")
        pops.setdefault(s.spec["population"]["seed"]["value"], set()).add(pop.id)
    assert len(pops) == 2 and all(len(ids) == 1 for ids in pops.values())   # draws share their population
