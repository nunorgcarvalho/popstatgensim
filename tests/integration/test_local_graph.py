"""The local executor runs simmgr's node graph and reuses finished nodes (design 4.1, 6.1).

Held here: its measurements equal those of a whole simulation of each study (`run_one`, the
reference) value for value, on the vertical slice and on a draws example; a scenario with many
traits draws simulates once and a founders draw redraws alleles instead of simulating; the node
identities are simmgr's; a founder draw is part of the population node's identity.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers.protocol_driver import Driver, plan_nodes

from popstatgensim import cli
from popstatgensim.checks.executors import LocalExecutor, run_one
from popstatgensim.integration.simmgr import tool
from popstatgensim.simulation import population as popmod
from popstatgensim.simulation.population import Population
from popstatgensim.study import complete, digest

pytestmark = pytest.mark.checks  # the verification engine's executors

HAND = Path(__file__).parents[1] / "checks" / "fixtures" / "slice_plan.json"


def trait(name, var=0.5, n_causal=20):
    return {"name": name, "components": [{"kind": "additive", "var": var, "n_causal": n_causal},
                                         {"kind": "noise", "var": 1 - var}]}


def study(schedule=None, **kw):
    s = {"population": {
        "genome": {"kind": "uniform", "n_sites": 100, "n_chrom": 2, "morgans": 1.0},
        "founders": {"kind": "independent", "n": 80},
        "traits": {"traits": [trait("y"), trait("z", 0.3)]},
        "seed": {"project": 1, "replicate": 0},
        "schedule": schedule or [{"generations": 2}]},
        "cohorts": {"all": {"generations": [-1]}, "s": {"from": "all", "n": 40}},
        "measurements": [{"id": "vz", "quantity": "var(z)", "on": {"generation": "each"}},
                         {"id": "vy", "quantity": "var(y)", "args": {"trait": "y"}, "on": {"cohort": "s"}}]}
    s.update(kw)
    return s


@pytest.fixture(scope="module")
def simmgr():
    root = os.environ.get("SIMMGR_SRC", "/n/groups/price/nuno/simmgr")
    if not (Path(root) / "simmgr" / "tool.py").is_file():
        pytest.skip("simmgr v2 sources not found (set SIMMGR_SRC)")
    for name in [m for m in sys.modules if m == "simmgr" or m.startswith("simmgr.")]:
        del sys.modules[name]
    sys.path.insert(0, root)
    try:
        return {n: importlib.import_module(f"simmgr.{n}") for n in ("canonical", "graph", "sheet", "tool")}
    finally:
        sys.path.remove(root)


def _key(rec):
    return (rec["provenance"]["study"], rec["id"])


def _plain(rec):
    return {k: v for k, v in rec.items() if k != "provenance"}


def assert_same_as_whole_simulations(studies):
    """LocalExecutor's records and errors equal run_one's (the whole simulation of each study)."""
    got = LocalExecutor().run(studies)
    want_r, want_e = [], []
    for s in studies:
        r, e = run_one(s)
        want_r += r
        want_e += e
    mine = {_key(r.to_dict()): r.to_dict() for r in got.records}
    ref = {_key(r): r for r in want_r}
    assert set(mine) == set(ref) and len(mine) == len(got.records)
    for k, r in ref.items():
        assert _plain(mine[k]) == _plain(r), k            # value, se, quantity, everything
        assert mine[k]["provenance"]["study"] == r["provenance"]["study"]
        assert mine[k]["provenance"]["tool"] == r["provenance"]["tool"]
    assert sorted((e.study, e.id, e.error) for e in got.errors) == \
        sorted((e["study"], e["id"], e["error"]) for e in want_e)
    return got


def plain_study(**kw):
    """A study with no trait driving mating, keeping every transmission (so founders redraw)."""
    s = study(schedule=[{"generations": 3}], **kw)
    s["population"]["keep_genotypes"] = "all"
    return s


def draws_study(**draws):
    s = plain_study()
    s["measurements"] += [{"id": "vzs", "quantity": "var(z)", "on": {"cohort": "s"}},
                          {"id": "bad", "quantity": "var(y)", "on": {"cohort": "s"}}]  # no trait: error
    s["draws"] = draws
    s["redraw"] = sorted(set(draws) & {"traits", "founders"})   # the same for every draw index of a scenario (design 2.3)
    return s


# -- values ----------------------------------------------------------------------------------------

def test_the_slice_equals_the_whole_simulations(tmp_path):
    assert cli.main(["check", "plan", str(HAND), "-o", str(tmp_path / "req.json")]) == 0
    req = json.loads((tmp_path / "req.json").read_text())
    assert_same_as_whole_simulations([s["spec"] for s in req["studies"]])


def test_a_draws_example_equals_the_whole_simulations():
    studies = [draws_study(founders=f, traits=t, cohort=c)
               for f in (0, 1) for t in (0, 2) for c in (0, 1)]
    got = assert_same_as_whole_simulations(studies)
    assert len(got.errors) == len(studies)               # the failing request fails alone
    assert len(got.records) == 3 * len(studies)


def test_a_study_that_cannot_run_lists_every_request():
    s = plain_study()
    s["cohorts"]["s"]["n"] = 10_000                      # more than the cohort has
    got = assert_same_as_whole_simulations([s])
    assert not got.records and len(got.errors) == 2 and "could not be run" in got.errors[0].error


def test_the_pool_equals_the_serial_run():
    studies = [draws_study(traits=t) for t in range(3)] + \
              [{**plain_study(), "population": {**plain_study()["population"], "seed": 9}}]
    a, b = LocalExecutor().run(studies), LocalExecutor(jobs=2).run(studies)
    key = lambda rs: sorted(json.dumps(r.to_dict(), sort_keys=True) for r in rs)   # noqa: E731
    assert key(a.records) == key(b.records)


# -- how many simulations ---------------------------------------------------------------------------

def test_ten_traits_draws_simulate_once(monkeypatch):
    calls = {"sim": 0, "redraw": 0}
    real_from_spec, real_redraw = Population.from_spec.__func__, Population.redraw_founders

    def from_spec(cls, *a, **k):
        calls["sim"] += 1
        return real_from_spec(cls, *a, **k)

    def redraw(self, key):
        calls["redraw"] += 1
        return real_redraw(self, key)

    monkeypatch.setattr(popmod.Population, "from_spec", classmethod(from_spec))
    monkeypatch.setattr(popmod.Population, "redraw_founders", redraw)
    ex = LocalExecutor()
    ex.run([draws_study(traits=t) for t in range(10)])
    assert calls == {"sim": 1, "redraw": 0}
    assert ex.stats["built"]["population"] == 1 and ex.stats["built"]["traits"] == 10
    calls.update(sim=0, redraw=0)
    ex = LocalExecutor()
    ex.run([draws_study(founders=f, traits=t) for f in range(3) for t in range(4)])
    assert calls == {"sim": 1, "redraw": 2}               # two founder redraws, one simulation
    assert ex.stats["redraws"] == 2


def test_a_founder_draw_simulates_again_when_transmissions_are_not_kept(monkeypatch):
    s = draws_study(founders=1)
    s["population"].update(storage="dense", keep_genotypes=None)    # the latest two generations only
    n = []
    real = Population.from_spec.__func__
    monkeypatch.setattr(popmod.Population, "from_spec",
                        classmethod(lambda cls, *a, **k: n.append(1) or real(cls, *a, **k)))
    LocalExecutor().run([s])
    assert len(n) == 1                                      # the node's spec carries the founder draw
    assert_same_as_whole_simulations([s])


def test_the_runner_holds_one_lineage_at_a_time():
    ex = LocalExecutor()
    ex.run([{**draws_study(traits=t), "population": {**plain_study()["population"], "seed": r}}
            for r in range(4) for t in range(5)])
    assert ex.stats["built"]["population"] == 4 and ex.stats["shared"] > 0
    assert ex.stats["peak_held"] <= 12                      # not one lineage per study (20 studies)


# -- identities: a founder draw is part of the population node -------------------------------------

def test_founder_draws_are_distinct_population_nodes_with_the_same_transmissions(tmp_path):
    ids, pops = {}, {}
    d = Driver(tool, tmp_path)
    for f in (0, 1, 2):
        c = tool.complete(draws_study(founders=f))
        got = d.run(c)
        ids[f] = got["pop"]
        pops[f] = d.load(d.artifact(got["pop"]))
    assert len(set(ids.values())) == 3
    nodes0 = [p for p in plan_nodes(tool, tool.complete(draws_study(founders=0))) if p.kind == "population"]
    assert len(nodes0) == 1 and "founder_draw" not in {k for k, v in nodes0[0].spec.items() if v}
    hap = lambda p: p.genome.haplotypes(slice(0, p.individuals.n))   # noqa: E731
    for f in (1, 2):
        assert pops[f].spec()["founder_draw"] != pops[0].spec().get("founder_draw")
        for g in range(1, pops[0].n_generations):
            assert pops[f].genome.transmission(g) == pops[0].genome.transmission(g)
        assert not np.array_equal(hap(pops[f]), hap(pops[0]))
    assert not np.array_equal(hap(pops[1]), hap(pops[2]))
    # the node is the population the whole simulation of the same draw builds
    whole = Population.from_spec(copy.deepcopy(pops[1].spec()))
    np.testing.assert_array_equal(hap(whole), hap(pops[1]))


def test_two_founder_draws_differ_in_the_spec_of_the_node_without_a_base():
    s = draws_study(founders=1)
    s["population"].update(storage="dense", keep_genotypes=None)
    pops = [p for p in plan_nodes(tool, tool.complete(s)) if p.kind == "population"]
    assert len(pops) == 1 and pops[0].spec["founder_draw"]
    s2 = draws_study(founders=2)
    s2["population"].update(storage="dense", keep_genotypes=None)
    other = [p for p in plan_nodes(tool, tool.complete(s2)) if p.kind == "population"]
    assert other[0].id != pops[0].id


def test_the_runner_and_simmgr_agree_on_the_node_ids(simmgr):  # noqa: F811
    from popstatgensim.integration.local import plan_nodes

    handle = simmgr["tool"].resolve_tool("popstatgensim.integration.simmgr:tool")
    for f in (0, 2):
        s = draws_study(founders=f, traits=2)
        plan = simmgr["graph"].plan_study(handle, copy.deepcopy(s))
        mine = {n.local: n.id for n in plan_nodes(tool, tool.complete(s))}
        assert dict(plan.by_local) == mine


# -- a draw index that has no effect is an error ------------------------------------------------------

def test_a_draw_that_changes_nothing_is_an_error_not_a_copy():
    s = draws_study(traits=2)
    s["population"]["traits"] = {"traits": [{"name": "y", "components": [{"kind": "noise", "var": 1.0}]},
                                            {"name": "z", "components": [{"kind": "noise", "var": 1.0}]}]}
    got = LocalExecutor().run([s])                                  # nothing in the traits is drawn
    assert not got.records and {e.id for e in got.errors} == {"vz", "vy", "vzs", "bad"}
    assert all("draws.traits = 2 has no effect" in e.error for e in got.errors)
    s2 = draws_study(cohort=1)
    s2["cohorts"] = {"all": {"generations": [-1]}, "s": {"from": "all"}}   # nothing sampled
    s2["measurements"] = s2["measurements"][:2]
    got = LocalExecutor().run([s2])
    assert len(got.errors) == 2 and "draws.cohort = 1 has no effect" in got.errors[0].error


def test_a_population_is_freed_once_no_remaining_study_uses_it(monkeypatch):
    """Toy-run triage (item 14): when the next lineage's population is built, the previous
    populations are not only out of the runner's cache but unreachable (nothing else, such as a
    grafted population or a quantity cache, keeps them)."""
    import gc
    import weakref

    from popstatgensim.integration import local as L

    refs, alive_at_build = [], []
    real = L.NodeRunner._ensure

    def ensure(self, n):
        fresh = n.id not in self._done
        if fresh and n.kind == "population":
            gc.collect()
            alive_at_build.append(sum(r() is not None for r in refs))
        real(self, n)
        if fresh and n.kind == "population" and n.id in self._cache:
            refs.append(weakref.ref(self._cache[n.id]))

    monkeypatch.setattr(L.NodeRunner, "_ensure", ensure)
    LocalExecutor().run([{**draws_study(traits=t), "population": {**plain_study()["population"], "seed": r}}
                         for r in range(3) for t in range(3)])
    assert len(refs) == 3 and alive_at_build == [0, 0, 0]


def test_plan_nodes_is_public():
    from popstatgensim.integration import local
    from popstatgensim.integration.simmgr import tool

    assert {"plan_nodes", "Node"} <= set(local.__all__)
    nodes = local.plan_nodes(tool, tool.complete(draws_study(founders=0)))
    assert nodes and all(isinstance(n, local.Node) for n in nodes)
    assert {n.kind for n in nodes} >= {"population", "measure"} and nodes[0].inputs == {}
    # parents first: every input of a node is an earlier node
    seen: set[str] = set()
    for n in nodes:
        assert set(n.inputs.values()) <= seen
        seen.add(n.id)


# -- a founder draw with a frequency-scaled trait, through artifacts and across machines ---------

def alpha_study(founders, traits):
    """The pilot's shape: random allele frequencies, effects scaled by ``alpha`` (the scale of the
    effects is a dot product over the causal sites), a founder draw and a traits draw."""
    s = plain_study()
    s["population"]["founders"] = {"kind": "independent", "n": 80, "afs": ["uniform", 0.05, 0.95]}
    s["population"]["genome"] = {"kind": "unlinked_sites", "n_sites": 100}
    s["population"]["traits"] = {"traits": [
        {"name": "y", "components": [{"kind": "additive", "var": 0.5, "alpha": -1.0, "calibrate": "none"},
                                     {"kind": "noise", "var": 0.5}]}]}
    s["measurements"] = [{"id": "vy", "quantity": "var(y)", "on": {"cohort": "s"}},
                         {"id": "vy_all", "quantity": "var(y)", "on": {"generation": "each"}}]
    s["draws"] = {"founders": founders, "traits": traits}
    s["redraw"] = ["founders", "traits"]
    return s


def test_a_founder_and_traits_draw_equals_the_whole_simulation_through_artifacts(tmp_path):
    """Every node runs from its saved parents (as under simmgr) and the values are those of the
    whole simulation; so are those of `LocalExecutor`."""
    studies = [alpha_study(f, t) for f in (1, 2) for t in (0, 1)]
    d = Driver(tool, tmp_path / "nodes")
    for s in studies:
        c = tool.complete(s)
        ids = d.run(c)
        whole, errors = run_one(c)
        assert not errors
        mine = {r["id"]: r for n in ("measure:s", "measure:*") for r in d.load(d.artifact(ids[n]))}
        for r in whole:
            assert mine[r["id"]]["value"] == r["value"] and mine[r["id"]]["se"] == r["se"], r["id"]
    assert_same_as_whole_simulations(studies)


def test_a_traits_artifact_drawn_on_another_kind_of_node_still_fits(tmp_path):
    """BLAS sums the dot product that scales the effects in an order that depends on the CPU, so
    the same draw on another kind of node differs in the last bits; a pilot's measure nodes failed
    on that. The check takes rounding and still refuses effects drawn on other founders."""
    from popstatgensim.integration.simmgr import TraitsData, graft

    c = tool.complete(alpha_study(1, 0))
    d = Driver(tool, tmp_path / "nodes")
    ids = d.run(c)
    pop, data = d.load(d.artifact(ids["pop"])), d.load(d.artifact(ids["traits"]))
    sites, b = data.effects["y.additive"]

    def with_effects(b2):
        return TraitsData(data.added, data.columns, {"y.additive": (sites, b2)}, data.draw)

    rounded = np.nextafter(b, np.inf) * (1 + 4e-16)               # the last bits, not another draw
    assert not np.array_equal(rounded, b)
    got = graft(pop, with_effects(rounded))
    np.testing.assert_array_equal(got.architecture.effects("y.additive")[1], rounded)   # the stored ones
    np.testing.assert_array_equal(got.values.get("y", None), data.columns["y"][None])
    with pytest.raises(RuntimeError, match="does not belong"):
        graft(pop, with_effects(b * 1.001))                       # another scale: another population
    with pytest.raises(RuntimeError, match="does not belong"):
        graft(pop, with_effects(b[::-1].copy()))                  # other effects at the same sites
    d2 = Driver(tool, tmp_path / "other")
    other = d2.run(tool.complete(alpha_study(2, 0)))
    with pytest.raises(RuntimeError, match="does not belong"):  # a traits node of another founder draw
        graft(pop, d2.load(d2.artifact(other["traits"])))
