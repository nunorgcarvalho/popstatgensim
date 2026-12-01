"""`study.complete`: every default written, every seed resolved, idempotent; the invariants that
simmgr's node identity relies on."""

from __future__ import annotations

import copy
import json

import pytest
from helpers.populations import same_population
from helpers.study_sheets import demes, minimal, structured, traited

import popstatgensim as psg
from popstatgensim.core.errors import SpecError
from popstatgensim.simulation.population import Population
from popstatgensim.study import (BEHAVIOR, StudySpec, canonical_json, complete, derive_seed,
                                 digest, effective_phases)

SHEETS = {"minimal": minimal, "traited": traited, "structured": structured, "demes": demes}


def through_json(x):
    return json.loads(json.dumps(x))


# -- completeness ---------------------------------------------------------------------------------

def test_complete_writes_every_field_and_the_tool_block():
    c = complete(minimal())
    assert c["schema"] == "psgs.study/1" and c["population"]["schema"] == "psgs.population/1"
    assert c["tool"] == {"name": "popstatgensim", "behavior": BEHAVIOR}
    p = c["population"]
    assert set(p) == {"schema", "genome", "founders", "traits", "mating", "structure", "deme_map",
                      "seed", "schedule", "added_traits", "storage", "storage_options",
                      "keep_genotypes", "founder_draw", "pedigree"}
    assert p["genome"] == {"kind": "unlinked_sites", "n_sites": 120}
    assert p["founders"] == {"kind": "independent", "n": 80, "afs": ["uniform", 0.05, 0.95]}
    assert p["mating"]["partners"] == {"q": [1.0]} and p["mating"]["repair_window"] == 32
    assert p["schedule"] == [{"generations": 2, "mating": None, "structure": None,
                              "deme_map": None}]
    assert c["cohorts"] == {} and c["measurements"] == []
    assert isinstance(p["seed"]["value"], int) and p["storage"] == "dense"


def test_complete_writes_the_defaults_of_every_nested_spec():
    c = complete(traited())
    add = c["population"]["traits"]["traits"][0]["components"][0]
    assert add["alpha"] == -1.0 and add["calibrate"] == "genic" and add["pin"] is False
    assert c["population"]["genome"] == {"kind": "uniform", "n_sites": 150, "n_chrom": 2,
                                         "morgans": 2.0, "bp_per_cm": 1e6}
    assert c["population"]["storage"] == "mosaic"           # a linked map
    assert c["cohorts"]["latest"] == {"from": None, "generations": [-1], "unrelated": None,
                                      "ascertain": None, "with_parents": False, "n": None,
                                      "seed_key": 0}
    assert c["cohorts"]["sample"]["from"] == "latest" and c["cohorts"]["sample"]["seed_key"] == 2
    assert c["measurements"][0] == {"id": "va", "quantity": "var(g)",
                                    "on": {"generation": "each"}, "args": {}}


def test_a_sheet_may_be_a_studyspec_and_is_not_modified():
    sheet = traited()
    before = copy.deepcopy(sheet)
    c = complete(sheet)
    assert sheet == before
    assert complete(StudySpec.from_dict(c)) == c


@pytest.mark.parametrize("name", SHEETS)
def test_complete_is_idempotent(name):
    c = complete(SHEETS[name]())
    assert complete(c) == c
    assert complete(through_json(c)) == c
    assert complete(complete(c)) == c


def test_complete_output_is_plain_json_that_round_trips():
    for make in SHEETS.values():
        c = complete(make())
        assert through_json(c) == c
        assert canonical_json(c) == canonical_json(through_json(c))


def test_spelling_a_default_does_not_change_the_complete_spec_or_its_seed():
    implicit = minimal()
    explicit = minimal()
    explicit["population"]["mating"] = {"partners": {"q": [1.0]}, "forbid_cycles": True}
    explicit["population"]["storage"] = "dense"
    explicit["population"]["founders"]["afs"] = ["uniform", 0.05, 0.95]
    explicit["population"]["seed"] = {"project": 0, "replicate": 0}
    assert complete(implicit) == complete(explicit)
    assert complete(implicit)["population"]["seed"] == complete(explicit)["population"]["seed"]


def test_a_changed_field_changes_the_complete_spec():
    base = complete(minimal())
    other = minimal()
    other["population"]["founders"]["n"] = 90
    c = complete(other)
    assert c != base and c["population"]["seed"] != base["population"]["seed"]


# -- seeds ----------------------------------------------------------------------------------------

def test_an_integer_seed_is_kept():
    s = minimal()
    s["population"]["seed"] = 12345
    assert complete(s)["population"]["seed"] == {"project": None, "replicate": None, "value": 12345}


def test_seed_pair_is_resolved_from_project_replicate_and_the_population():
    def seed(project, replicate, **change):
        s = minimal()
        s["population"]["seed"] = {"project": project, "replicate": replicate}
        s["population"].update(change)
        return complete(s)["population"]["seed"]["value"]

    a = seed(1, 0)
    assert a == seed(1, 0)                                  # deterministic
    assert len({a, seed(1, 1), seed(2, 0), seed(0, 1)}) == 4   # project and replicate both count
    assert a != seed(1, 0, schedule=[{"generations": 3}])      # so does the population
    assert 0 <= a < 2**53


def test_a_missing_seed_is_project_zero_replicate_zero_not_entropy():
    s = minimal()
    s["population"]["seed"] = {"project": 0, "replicate": 0}
    assert complete(minimal())["population"]["seed"] == complete(s)["population"]["seed"]
    assert complete(minimal()) == complete(minimal())


def test_seed_derivation_is_pinned():
    # H(project, replicate, digest) is part of the contract: a change re-identifies every study.
    assert digest({"a": 1}) == "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
    assert derive_seed(1, 0, "ab" * 32) == derive_seed(1, 0, "ab" * 32)
    assert derive_seed(1, 0, "ab" * 32) != derive_seed(1, 0, "ac" * 32)
    assert derive_seed(1, 2, "00" * 32) == 661759128052608   # sha256 of the canonical JSON, first 53 bits


def test_seed_pair_resolution_ignores_how_the_population_is_spelled():
    # the digest is of the completed population, so key order and defaults do not matter
    a, b = minimal(), minimal()
    b["population"] = dict(reversed(list(b["population"].items())))
    b["population"]["genome"] = {"n_sites": 120, "kind": "unlinked_sites"}
    assert complete(a)["population"]["seed"] == complete(b)["population"]["seed"]


@pytest.mark.parametrize("seed, message", [
    (-1, "int >= 0"), (True, "expected an int"), ("7", "expected an int"),
    ({"project": 1, "rep": 0}, "unknown key 'rep'"), ({"project": -1}, "project"),
    ({"replicate": 1.5}, "replicate"), ({"project": True}, "project")])
def test_bad_seeds_are_refused_with_a_location(seed, message):
    s = minimal()
    s["population"]["seed"] = seed
    with pytest.raises(SpecError, match=message):
        complete(s)


def test_the_completed_seed_keeps_its_shape_and_is_recomputed_from_project_and_replicate():
    s = minimal()
    s["population"]["seed"] = {"project": 2, "replicate": 3}
    c = complete(s)
    seed = c["population"]["seed"]
    assert set(seed) == {"project", "replicate", "value"} and seed["project"] == 2
    assert complete(c) == c                                       # idempotent
    stale = copy.deepcopy(c)
    stale["population"]["seed"]["value"] = 7                      # a stale value is recomputed
    assert complete(stale)["population"]["seed"] == seed
    again = copy.deepcopy(c)
    again["population"]["seed"]["replicate"] = 4                  # a replicate set on a completion
    assert complete(again)["population"]["seed"]["value"] != seed["value"]


def test_a_replicate_on_a_plain_integer_seed_is_an_error():
    s = minimal()
    s["population"]["seed"] = 9
    c = complete(s)
    assert c["population"]["seed"] == {"project": None, "replicate": None, "value": 9}
    assert complete(c) == c
    c["population"]["seed"]["replicate"] = 1
    with pytest.raises(SpecError, match="plain integer"):
        complete(c)


def test_draws_default_to_zero_and_are_validated():
    assert complete(minimal())["draws"] == {"founders": 0, "traits": 0, "cohort": 0}
    s = minimal()
    s["draws"] = {"traits": 2}
    with pytest.raises(SpecError, match=r"draws.traits = 2: .*add `redraw: \[traits\]`"):
        complete(s)
    s["redraw"] = ["traits"]
    c = complete(s)
    assert c["draws"] == {"founders": 0, "traits": 2, "cohort": 0} and complete(c) == c
    s["draws"] = {"cohort": -1}
    with pytest.raises(SpecError, match="cohort"):
        complete(s)
    s["draws"] = {"cohorts": 1}
    with pytest.raises(SpecError, match="unknown key"):
        complete(s)


# -- validation and refusals ----------------------------------------------------------------------

def test_errors_carry_the_location():
    s = minimal()
    s["population"]["founders"]["nn"] = 3
    with pytest.raises(SpecError, match=r"population\.founders.*unknown key 'nn'"):
        complete(s)
    s = minimal()
    s["population"]["schedule"][0]["generations"] = -1
    with pytest.raises(SpecError, match=r"schedule.*generations must be >= 0"):
        complete(s)
    s = minimal()
    del s["population"]["genome"]
    with pytest.raises(SpecError, match="missing required field 'genome'"):
        complete(s)
    with pytest.raises(SpecError, match="missing required field 'population'"):
        complete({})
    s = minimal()
    s["population"]["schedule"][0]["mating"] = {"assortment": {"on": "y", "r": 3}}
    with pytest.raises(SpecError, match="r"):
        complete(s)


def test_a_component_named_like_a_registered_name_is_refused_and_defaults_are_the_lowercase_kind():
    done = complete(traited())
    comps = done["population"]["traits"]["traits"][0]["components"]
    assert [c["name"] for c in comps] == ["additive", "noise"]
    for clash, what in (("A", "variable"), ("Theta", "variable"), ("mean", "statistic"), ("log", "expression function")):
        s = traited()
        s["population"]["traits"]["traits"][0]["components"][0]["name"] = clash
        with pytest.raises(SpecError, match=rf"component name '{clash}' is a registered {what}"):
            complete(s)
    s = traited()
    s["population"]["traits"]["traits"][0]["components"][1]["name"] = "E"       # not registered
    assert complete(s)["population"]["traits"]["traits"][0]["components"][1]["name"] == "E"


def test_unknown_schema_and_foreign_tool_block_are_refused():
    s = minimal()
    s["schema"] = "psgs.study/2"
    with pytest.raises(SpecError, match="cannot read"):
        complete(s)
    s = minimal()
    s["population"]["schema"] = "psgs.population/9"
    with pytest.raises(SpecError, match="cannot read"):
        complete(s)
    c = complete(minimal())
    c["tool"] = {"name": "popstatgensim", "behavior": {**BEHAVIOR, "population": BEHAVIOR["population"] + 1}}
    with pytest.raises(SpecError, match="complete it again"):
        complete(c)


def test_cross_field_checks():
    s = traited()
    s["cohorts"]["sample"]["from"] = "nowhere"
    with pytest.raises(SpecError, match="not a cohort"):
        complete(s)
    s = traited()
    s["cohorts"]["latest"]["from"] = "sample"
    with pytest.raises(SpecError, match="cycle"):
        complete(s)
    s = traited()
    s["measurements"][1]["id"] = "va"
    with pytest.raises(SpecError, match="used twice"):
        complete(s)
    s = traited()
    s["measurements"][1]["on"] = {"cohort": "nowhere"}
    with pytest.raises(SpecError, match="not a cohort"):
        complete(s)
    s = traited()
    s["measurements"][0]["on"] = {"generation": "each", "cohort": "latest"}
    with pytest.raises(SpecError, match="exactly one key"):
        complete(s)
    s = traited()
    s["measurements"][0]["on"] = {"generation": "most"}
    with pytest.raises(SpecError, match="on.generation"):
        complete(s)
    s = traited()
    s["cohorts"]["latest"]["generations"] = [-1, 2, 2]
    with pytest.raises(SpecError, match="twice"):
        complete(s)
    s = traited()
    s["cohorts"]["latest"]["source"] = None
    with pytest.raises(SpecError, match="the key is 'from'"):
        complete(s)


def test_added_trait_rules():
    s = structured()
    s["population"]["added_traits"][0]["after"] = 5
    with pytest.raises(SpecError, match="after is 5 but the schedule has 2"):
        complete(s)
    s = structured()
    s["population"]["added_traits"][0]["trait"]["name"] = "y"
    with pytest.raises(SpecError, match="repeats the trait name"):
        complete(s)
    s = structured()
    del s["population"]["added_traits"][0]["after"]
    assert complete(s)["population"]["added_traits"][0]["after"] == 2   # after the last phase


# -- the contract with Population -----------------------------------------------------------------

@pytest.mark.parametrize("name", SHEETS)
def test_from_spec_then_spec_returns_the_complete_population_spec(name):
    c = complete(SHEETS[name]())
    pop = Population.from_spec(c["population"])
    assert pop.spec() == c["population"]
    assert Population.from_spec(through_json(pop.spec())).spec() == c["population"]


@pytest.mark.parametrize("name", SHEETS)
def test_the_same_complete_spec_gives_identical_arrays(name):
    c = complete(SHEETS[name]())
    a = Population.from_spec(c["population"])
    b = Population.from_spec(through_json(c)["population"])
    same_population(a, b)
    assert a.seed == b.seed == c["population"]["seed"]["value"]


def test_a_different_replicate_gives_different_arrays():
    import numpy as np

    def run(rep):
        s = traited()
        s["population"]["seed"] = {"project": 3, "replicate": rep}
        return Population.from_spec(complete(s)["population"])

    a, b, a2 = run(0), run(1), run(0)
    same_population(a, a2)
    assert not np.array_equal(a.values.get("y"), b.values.get("y"))


def test_a_population_built_by_hand_has_the_spec_of_the_schedule():
    arch = psg.Architecture().trait("y", psg.Additive(var=0.5), psg.Noise(var=0.5))
    hand = psg.Population(genome=psg.GenomeMap.unlinked_sites(100),
                          founders=psg.founders.Independent(n=60), traits=arch, seed=5)
    hand.run(2)
    hand.run(1, mating=psg.Mating(assortment=psg.Assortment(on="y", r=0.3)))
    sheet = {"population": {
        "genome": {"kind": "unlinked_sites", "n_sites": 100},
        "founders": {"kind": "independent", "n": 60},
        "traits": arch.to_dict(), "seed": 5,
        "schedule": [{"generations": 2},
                     {"generations": 1, "mating": {"assortment": {"on": "y", "r": 0.3}}}]}}
    c = complete(sheet)
    assert hand.spec() == c["population"]
    same_population(hand, Population.from_spec(c["population"]))


def test_effects_of_an_added_trait_are_those_of_adding_it_interactively():
    s = structured()
    c = complete(s)
    pop = Population.from_spec(c["population"])
    assert pop.added_traits[0]["after"] == 1 and len(pop.schedule) == 2
    assert pop.log[1]["added_traits"]["z"]["evaluated"] == [0, 1]    # added between the phases
    assert pop.values.has("z")


def test_quantities_complete_to_their_canonical_form():
    a, b = minimal(), minimal()
    a["measurements"] = [{"id": "v", "quantity": "var( g )", "on": {"generation": "each"}}]
    b["measurements"] = [{"id": "v", "quantity": "var(g)", "on": {"generation": "each"}}]
    ca = complete(a)
    assert ca["measurements"][0]["quantity"] == "var(g)"
    assert ca == complete(b) and complete(ca) == ca
    assert canonical_json(ca) == canonical_json(complete(b))


def test_complete_does_not_need_the_simulator():
    import subprocess
    import sys

    code = ("import sys; from popstatgensim.study import complete; "
            "c = complete({'population': {'genome': {'kind': 'unlinked_sites', 'n_sites': 5}, "
            "'founders': {'kind': 'independent', 'n': 10}}}); "
            "print('popstatgensim.simulation' in sys.modules, 'popstatgensim.cohort' in sys.modules)")
    import os

    here = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env=dict(os.environ, PYTHONPATH=os.path.join(here, "src")))
    assert out.stdout.split() == ["False", "False"]


# -- the schedule as seen by readers --------------------------------------------------------------

def test_effective_phases_carry_the_model_in_force():
    c = complete(structured())
    ph = effective_phases(c["population"])
    assert [p["generations"] for p in ph] == [1, 2] and [p["first_generation"] for p in ph] == [1, 2]
    assert ph[0]["mating"] == c["population"]["mating"]          # no override yet
    assert ph[1]["mating"]["partners"] == {"q": [1.0, 0.2]}
    assert ph[0]["structure"] == ph[1]["structure"] == c["population"]["structure"]
    # an override stays in force for later phases
    d = complete(traited())["population"]
    d["schedule"].append({"generations": 1, "mating": None, "structure": None, "deme_map": None})
    e = effective_phases(d)
    assert e[0]["mating"]["assortment"] is None and e[1]["mating"]["assortment"]["r"] == 0.4
    assert e[2]["mating"] == e[1]["mating"]
