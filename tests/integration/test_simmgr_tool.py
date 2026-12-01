"""popstatgensim as a simmgr tool: planning, the trait split, the seven node kinds, identities.

Every node runs through ``helpers.protocol_driver`` (a minimal driver of the protocol, no simmgr,
no Slurm). The cross-test against simmgr's own identity code runs when simmgr's v2 sources are
importable (the environment variable ``SIMMGR_SRC`` names the directory that holds the ``simmgr``
package; the default is ``/n/groups/price/nuno/simmgr``) and is skipped otherwise.
"""

from __future__ import annotations

import copy
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers.protocol_driver import Driver, node_digest, plan_nodes

from popstatgensim.checks.executors import run_one
from popstatgensim.core.errors import SpecError
from popstatgensim.integration.simmgr import KINDS, TraitsData, graft, tool
from popstatgensim.integration.split import keeps_all_genotypes, split_traits
from popstatgensim.simulation.population import Population
from popstatgensim.study import BEHAVIOR, canonical_json, complete, digest


def trait(name, var=0.5, extra=(), n_causal=20):
    return {"name": name, "components": [{"kind": "additive", "var": var, "n_causal": n_causal},
                                         *extra, {"kind": "noise", "var": 1 - var - sum(
                                             c.get("var", 0) for c in extra)}]}


def study(traits=None, schedule=None, **kw):
    s = {"population": {
        "genome": {"kind": "uniform", "n_sites": 100, "n_chrom": 2, "morgans": 1.0},
        "founders": {"kind": "independent", "n": 80},
        "traits": {"traits": traits or [trait("y"), trait("z", 0.3)]},
        "seed": {"project": 1, "replicate": 0},
        "schedule": schedule or [{"generations": 2},
                                 {"generations": 2, "mating": {"assortment": {"on": "y", "r": 0.4}}}]},
        "cohorts": {"all": {"generations": [-1]}, "s": {"from": "all", "n": 40}},
        "measurements": [{"id": "vz", "quantity": "var(z)", "on": {"generation": "each"}},
                         {"id": "vy", "quantity": "var(y)", "args": {"trait": "y"}, "on": {"cohort": "s"}}]}
    s.update(kw)
    return s


# -- the trait split --------------------------------------------------------------------------------

def test_a_trait_that_drives_mating_stays_and_the_others_move():
    sp = split_traits(complete(study())["population"])
    assert sp.stayed == ["y"] and sp.moved == ["z"] and sp.why == {"y": "it drives mating"}
    assert [t["name"] for t in sp.population["traits"]["traits"]] == ["y"]
    assert [a["trait"]["name"] for a in sp.added] == ["z"]
    assert sp.added[0]["after"] == 2 and sp.added[0]["draw_key"] is None


@pytest.mark.parametrize("on", ["y.A", {"y": 1.0, "z": 0.5}])
def test_a_component_or_a_weighted_index_in_the_assortment_drives_mating(on):
    s = study(schedule=[{"generations": 2, "mating": {"assortment": {"on": on, "r": 0.3}}}],
              traits=[trait("y", extra=[]), trait("z", 0.3), trait("w", 0.2)])
    s["population"]["traits"]["traits"][0]["components"][0]["name"] = "A"
    sp = split_traits(complete(s)["population"])
    assert set(sp.stayed) == (set("yz") if isinstance(on, dict) else {"y"})
    assert "w" in sp.moved


def test_what_a_driving_trait_reads_stays_and_what_reads_it_moves():
    reads_y = {"kind": "transmission", "source": "y", "coef": 0.2}
    s = study(traits=[trait("x"), trait("y", 0.4), trait("z", 0.3)])
    # y reads x through a causal component; z reads y through transmission
    s["population"]["traits"]["traits"][1]["components"].insert(
        1, {"kind": "causal", "source": "x", "coef": 0.3})
    s["population"]["traits"]["traits"][2]["components"].insert(1, reads_y)
    sp = split_traits(complete(s)["population"])
    assert set(sp.stayed) == {"x", "y"} and sp.moved == ["z"]
    assert sp.why["x"] == "y reads it"


def test_correlated_traits_and_dependencies_on_later_traits_stay():
    s = study(traits=[trait("a"), trait("b", 0.3), trait("y")])
    s["population"]["traits"]["correlations"] = [{"a": "a.A", "b": "b.A", "r": 0.3}]
    for t in s["population"]["traits"]["traits"][:2]:
        t["components"][0]["name"] = "A"
    sp = split_traits(complete(s)["population"])
    assert set(sp.stayed) == {"a", "b", "y"} and not sp.moved
    # a moves-candidate that reads a trait added after it stays
    s = study(traits=[trait("y"), trait("p", 0.3), trait("q", 0.3)])
    s["population"]["traits"]["traits"][1]["components"].insert(
        1, {"kind": "transmission", "source": "q", "coef": 0.2})
    sp = split_traits(complete(s)["population"])
    assert sp.stayed == ["y", "p", "q"] and not sp.moved
    assert sp.why["p"] == "it reads a trait that would be added after it"
    assert sp.why["q"] == "p reads it"                  # and what p reads must be there too


def test_a_dense_store_that_drops_genotypes_keeps_every_trait():
    s = study()
    s["population"]["storage"] = "dense"
    c = complete(s)["population"]
    assert not keeps_all_genotypes(c) and split_traits(c).moved == []
    s["population"]["keep_genotypes"] = "all"
    c = complete(s)["population"]
    assert keeps_all_genotypes(c) and split_traits(c).moved == ["z"]


def test_added_traits_after_the_last_phase_move_and_earlier_ones_stay():
    s = study()
    s["population"]["added_traits"] = [{"trait": trait("late"), "after": 2},
                                       {"trait": trait("mid"), "after": 1}]
    sp = split_traits(complete(s)["population"])
    assert [a["trait"]["name"] for a in sp.added] == ["z", "late"]
    assert [a["trait"]["name"] for a in sp.population["added_traits"]] == ["mid"]


# -- planning and sharing ---------------------------------------------------------------------------

def test_the_plan_has_one_node_per_job_with_direct_parents():
    c = complete(study(records={"g": {"kind": "grm", "on": {"cohort": "s"}}}))
    c["measurements"].append({"id": "h", "quantity": "estimator.he", "on": {"cohort": "s"},
                              "args": {"trait": "z", "grms": ["g"]}})
    nodes = {p.local: p for p in plan_nodes(tool, c)}
    assert {p.kind for p in nodes.values()} == {"population", "traits", "cohort", "records",
                                               "measure", "estimate"}
    assert set(nodes["measure:*"].inputs) == {"population", "traits"}
    assert set(nodes["estimate:h"].inputs) == {"population", "cohort", "traits", "record:g"}
    assert set(nodes["records:g"].inputs) == {"population", "cohort"}        # a GRM reads no trait
    assert nodes["cohort:s"].inputs["source"] == nodes["cohort:all"].id
    assert set(nodes["cohort:s"].inputs) == {"population", "source"}


def test_studies_that_differ_in_a_non_driving_trait_share_population_and_cohorts():
    a = complete(study())
    b = complete(study(traits=[trait("y"), trait("z", 0.3, n_causal=5)]))
    c = complete(study(schedule=[{"generations": 2}, {"generations": 2, "mating": {
        "assortment": {"on": "y", "r": 0.2}}}]))
    A, B, C = ({p.local: p.id for p in plan_nodes(tool, s)} for s in (a, b, c))
    assert digest(a) != digest(b)
    assert A["pop"] == B["pop"] and A["cohort:s"] == B["cohort:s"]
    assert A["traits"] != B["traits"] and A["measure:*"] != B["measure:*"]
    assert A["pop"] != C["pop"] and A["cohort:s"] != C["cohort:s"]


def test_a_study_without_movable_traits_has_no_traits_node():
    s = study(traits=[trait("y")], measurements=[{"id": "vy", "quantity": "var(y)",
                                                 "args": {"trait": "y"}, "on": {"cohort": "s"}}])
    nodes = {p.local: p for p in plan_nodes(tool, s)}
    assert "traits" not in nodes and set(nodes["measure:s"].inputs) == {"population", "cohort"}


def test_complete_is_idempotent_and_exports_are_a_validated_extension():
    c = tool.complete(study())
    assert tool.complete(c) == c == complete(study())
    e = tool.complete(study(exports=[{"cohort": "s", "traits": ["z"],
                                      "options": {"genotype_format": "bed"}}]))
    assert tool.complete(e) == e and e["exports"][0]["cohort"] == "s"
    assert digest(e) != digest(c)
    with pytest.raises(SpecError, match="exports"):
        tool.complete(study(exports=[{"cohort": "nope"}]))
    with pytest.raises(SpecError, match="not bundle options"):
        tool.complete(study(exports=[{"cohort": "s", "options": {"save_population": True}}]))


def test_kinds_declare_what_simmgr_needs():
    k = tool.kinds()
    assert set(k) == set(BEHAVIOR) == set(KINDS)
    assert all(v["behavior"] == BEHAVIOR[n] and v["schema"].startswith("psgs.") for n, v in k.items())
    assert k["population"]["packing"] == k["estimate"]["packing"] == "one_per_job"
    assert k["population"]["replicate_path"] == "population.seed.replicate"
    assert tool.features("population", complete(study())["population"])["n_founders"] == 80


# -- values: the split study equals the unsplit one --------------------------------------------------

@pytest.fixture(scope="module")
def run(tmp_path_factory):
    c = complete(study(records={"g": {"kind": "grm", "on": {"cohort": "s"}}}))
    c["measurements"].append({"id": "h", "quantity": "estimator.he", "on": {"cohort": "s"},
                              "args": {"trait": "z", "grms": ["g"]}})
    c = tool.complete(c)
    d = Driver(tool, tmp_path_factory.mktemp("psgs_nodes"))
    return c, d, d.run(c)


def test_values_of_a_split_trait_equal_those_of_the_unsplit_study(run):
    c, d, ids = run
    unsplit = Population.from_spec(c["population"])
    assert unsplit.architecture.spec.trait_names == ["y", "z"]      # declared at construction
    pop = d.load(d.artifact(ids["pop"]))
    assert pop.architecture.spec.trait_names == ["y"]                 # z is not in the population node
    got = graft(pop, d.load(d.artifact(ids["traits"])))
    assert got.architecture.spec.trait_names == ["y", "z"]
    assert pop.architecture.spec.trait_names == ["y"] and not pop.values.has("z")   # parent untouched
    for t, comps in (("y", [None, "A", "E"]), ("z", [None, "A", "E"])):
        for comp in comps:
            np.testing.assert_array_equal(got.values.get(t, comp), unsplit.values.get(t, comp))
    for lab in ("y.A", "z.A"):
        for a, b in zip(got.architecture.effects(lab), unsplit.architecture.effects(lab)):
            np.testing.assert_array_equal(a, b)


def test_measurement_records_equal_those_of_the_local_executor(run):
    c, d, ids = run
    local, errors = run_one(c)
    assert not errors
    mine = {}
    for local_name in ("measure:*", "measure:s", "estimate:h"):
        for r in d.load(d.artifact(ids[local_name])):
            assert "error" not in r, r
            mine[r["id"]] = r
    assert {r["id"] for r in local} == set(mine)
    for r in local:
        m = mine[r["id"]]
        assert m["value"] == r["value"] and m["se"] == r["se"] and m["quantity"] == r["quantity"]
        assert m["provenance"]["node"] == ids["estimate:h" if r["id"].startswith("h") else
                                              "measure:*" if r["id"] == "vz" else "measure:s"]
        assert m["provenance"]["tool"].startswith("popstatgensim ")


def test_a_failing_request_is_an_error_line_and_does_not_cost_the_others(tmp_path):
    s = study()
    s["measurements"].append({"id": "bad", "quantity": "var(y)", "on": {"cohort": "s"}})  # no trait
    d = Driver(tool, tmp_path)
    ids = d.run(complete(s))
    rows = d.load(d.artifact(ids["measure:s"]))
    assert [r["id"] for r in rows] == ["vy", "bad"]
    assert rows[1]["schema"] == "psgs.measurement_error/1" and "trait" in rows[1]["error"]


# -- every kind runs and reloads ---------------------------------------------------------------------

def test_every_kind_runs_and_reloads(tmp_path):
    from popstatgensim.cohort.records import GRM, SumStats

    s = study(records={"g": {"kind": "grm", "on": {"cohort": "s"}},
                       "ss": {"kind": "sumstats", "on": {"cohort": "s"}, "args": {"trait": "z"}}},
              exports=[{"cohort": "s", "traits": ["z"], "options": {"genotype_format": "bed"}}])
    c = tool.complete(s)
    c["measurements"] = [{"id": "h", "quantity": "estimator.he", "on": {"cohort": "s"},
                          "args": {"trait": "z", "grms": ["g"]}},
                         *c["measurements"]]
    d = Driver(tool, tmp_path)
    ids = d.run(c)
    seen = {}
    for local, nid in ids.items():
        art = d.artifact(nid)
        assert (art.path).is_dir()
        seen[d.kind_of[nid]] = d.load(art)
    assert set(seen) == set(KINDS)
    assert isinstance(seen["population"], Population)
    assert isinstance(seen["traits"], TraitsData) and set(seen["traits"].columns) == {"z"}
    assert seen["cohort"].dtype == np.int64
    assert isinstance(d.load(d.artifact(ids["records:g"])), GRM)
    assert isinstance(d.load(d.artifact(ids["records:ss"])), SumStats)
    assert d.load(d.artifact(ids["cohort:s"])).size == 40
    assert seen["export"]["files"] if "files" in seen["export"] else seen["export"]
    # the sumstats of the moved trait read the traits node; the GRM does not
    plan = {p.local: p for p in plan_nodes(tool, c)}
    assert "traits" in plan["records:ss"].inputs and "traits" not in plan["records:g"].inputs
    # an estimator that was given the record did not build it again
    assert d.summary[ids["estimate:h"]]["records_built_here"] == 0
    # no artifact stores an absolute path to itself
    for nid in ids.values():
        for f in (d.artifact(nid).path).rglob("*.json"):
            assert str(tmp_path) not in f.read_text()
    # rerunning builds nothing
    before = len(d.ran)
    d.run(c)
    assert len(d.ran) == before


# -- identities: the digest cross-test against simmgr ------------------------------------------------

def test_psgs_digest_is_the_hash_of_the_canonical_text_and_ids_follow_the_design():
    import hashlib

    c = complete(study())
    assert digest(c) == hashlib.sha256(canonical_json(c).encode("ascii")).hexdigest()
    p = plan_nodes(tool, c)
    pop = p[0]
    info = tool.kinds()["population"]
    assert pop.id == node_digest("population", info["schema"], info["behavior"], pop.spec, {})[:16]


@pytest.fixture(scope="module")
def simmgr():
    root = os.environ.get("SIMMGR_SRC", "/n/groups/price/nuno/simmgr")
    if not (Path(root) / "simmgr" / "tool.py").is_file():
        pytest.skip("simmgr v2 sources not found (set SIMMGR_SRC)")
    for name in [m for m in sys.modules if m == "simmgr" or m.startswith("simmgr.")]:
        del sys.modules[name]
    sys.path.insert(0, root)
    try:
        mods = {n: importlib.import_module(f"simmgr.{n}")
                for n in ("canonical", "graph", "sheet", "tool")}
    finally:
        sys.path.remove(root)
    return mods


def test_psgs_and_simmgr_agree_on_the_digest_and_the_node_ids(simmgr):
    handle = simmgr["tool"].resolve_tool("popstatgensim.integration.simmgr:tool")
    s = study(records={"g": {"kind": "grm", "on": {"cohort": "s"}}},
              exports=[{"cohort": "s", "options": {"genotype_format": "bed"}}])
    plan = simmgr["graph"].plan_study(handle, copy.deepcopy(s))
    c = tool.complete(s)
    assert plan.complete == c
    assert plan.spec_digest == digest(c) == simmgr["canonical"].canonical_digest(c)
    assert canonical_json(c) == simmgr["canonical"].canonical_json(c)
    mine = {p.local: p.id for p in plan_nodes(tool, c)}
    assert dict(plan.by_local) == mine
    assert {n.kind for n in plan.nodes} == {"population", "traits", "cohort", "records", "measure",
                                            "export"}


def test_simmgr_expands_our_sheet_to_one_study_per_digest(simmgr):
    from popstatgensim.checks.executors import SimmgrExecutor

    studies = []
    for rep in range(3):
        c = complete(study(**{"population": {**study()["population"],
                                             "seed": {"project": 1, "replicate": rep}}}))
        studies.append({"digest": digest(c), "spec": c,
                        "roles": [{"scenario": "a", "replicate": rep, "sweep": None}]})
    req = {"schema": "psgs.requirements/1", "plan": "ab" * 32, "profile": "toy", "studies": studies}
    sheet = SimmgrExecutor.sheet(req)
    exp = simmgr["sheet"].expand_sheet(sheet)
    assert [s.collection_path for s in exp.studies] == [s["digest"] for s in studies]
    assert [s.spec_digest for s in exp.studies] == [s["digest"] for s in studies]
    assert [s.plan.complete for s in exp.studies] == [s["spec"] for s in studies]
    # the three replicates differ in the seed only: their cohorts' nodes differ, but a study
    # repeated would share every node
    assert len({n.id for n in exp.nodes if n.kind == "population"}) == 3
