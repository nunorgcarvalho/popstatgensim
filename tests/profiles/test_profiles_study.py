"""Profiles in the study spec (`profiles.study`), the profiles CLI and the catalog page."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from popstatgensim.cli import main
from popstatgensim.core.errors import SpecError
from popstatgensim.integration.simmgr import tool
from popstatgensim.profiles.catalog import CATALOG_PATH, catalog_markdown
from popstatgensim.study import complete, digest, run_study
from popstatgensim.study.spec import CohortSpec

ROOT = Path(__file__).resolve().parents[2]


def sheet(**kw):
    s = {"population": {"profile": {"ref": "random_mating", "n_per_generation": 200},
                        "seed": {"project": 1, "replicate": 0}},
         "cohorts": {"u": {"ascertain": {"profile": "uniform", "n": 50}},
                     "w": {"ascertain": {"profile": "ascertainment:window",
                                         "birth_window": [1960, 1990], "fraction": 0.2}}}}
    s.update(kw)
    return s


def test_completion_pins_references_writes_provenance_and_is_idempotent():
    c = complete(sheet())
    prof = c["population"]["profile"]
    assert prof["ref"] == "population:random_mating@1" and prof["n_per_generation"] == 200
    assert prof["provenance"]["label"] == "population:random_mating@1"
    assert prof["provenance"]["status"] == "released"
    # the population fields are the profile's
    assert c["population"]["founders"]["n"] == 200
    assert c["population"]["schedule"] == [{"generations": 5, "mating": None, "structure": None,
                                            "deme_map": None}]
    u = c["cohorts"]["u"]["ascertain"]
    assert u["profile"] == "ascertainment:uniform@1" and u["n"] == 50
    assert u["design"]["stages"][0]["draw"]["n"] == 50
    assert u["provenance"]["mode"] == "unfitted" and u["provenance"]["use"] == {"n": 50}
    assert u["provenance"]["compatibility"]["ok"]
    assert complete(c) == c
    assert complete(copy.deepcopy(c), completed=True) == c


def test_a_profile_study_runs_and_matches_its_written_out_equivalent():
    c = complete(sheet())
    r = run_study(c)
    assert r.cohorts["u"].n == 50 and 0 < r.cohorts["w"].n < 200 * 3
    # the same study written out by hand (no profile keys) has the same seed and the same nodes
    pop = {k: v for k, v in c["population"].items() if k != "profile"}
    pop["seed"] = {"project": 1, "replicate": 0}
    hand = {"population": pop,
            "cohorts": {n: {**v, "ascertain": v["ascertain"]["design"]}
                        for n, v in c["cohorts"].items()}}
    h = complete(hand)
    assert h["population"]["seed"] == c["population"]["seed"]
    ids = lambda s: sorted((q["local_name"], digest(q["spec"])) for q in tool.plan(s))  # noqa: E731
    assert ids(h) == ids(c)
    r2 = run_study(h)
    assert (r2.cohorts["u"].idx == r.cohorts["u"].idx).all()


def test_slots_are_ordinary_fields_and_other_fields_are_refused():
    s = sheet()
    s["population"]["genome"] = {"kind": "uniform", "n_sites": 300, "n_chrom": 1, "morgans": 1.0}
    c = complete(s)
    assert c["population"]["genome"]["n_sites"] == 300
    assert c["population"]["profile"]["provenance"]["slots"]["genome"] == "given"
    s["population"]["mating"] = {}
    with pytest.raises(SpecError, match="written by the profile"):
        complete(s)


def test_params_are_use_parameters_or_overrides():
    s = sheet()
    s["population"]["profile"] = {"ref": "demes", "n_per_generation": 200,
                                  "params": {"fst": 0.1}}
    c = complete(s)
    prov = c["population"]["profile"]["provenance"]
    assert prov["use"] == {"fst": 0.1} and prov["label"] == "population:demes@1"
    s["population"]["profile"]["params"] = {"generations": 3}
    prov = complete(s)["population"]["profile"]["provenance"]
    assert prov["overrides"] == {"generations": 3} and prov["label"].endswith("+mods")


def test_an_edited_request_in_a_complete_spec_is_refused():
    c = complete(sheet())
    c["population"]["profile"]["n_per_generation"] = 400
    with pytest.raises(SpecError, match="edited after the spec was completed"):
        complete(c)
    c = complete(sheet())
    c["cohorts"]["u"]["ascertain"]["n"] = 10
    with pytest.raises(SpecError, match="edited after"):
        complete(c)


def test_an_incompatible_ascertainment_is_refused_at_completion():
    s = sheet(cohorts={"ukb": {"ascertain": {"profile": "ascertainment:ukb_like@3"}}})
    with pytest.raises(SpecError, match="positions"):
        complete(s)


def test_an_unexpanded_profile_cannot_be_parsed_without_completion():
    with pytest.raises(Exception, match="complete the study first"):
        CohortSpec.from_dict({"ascertain": {"profile": "uniform", "n": 5}})


def test_the_simulation_key_writes_the_population_and_the_cohort():
    c = complete({"simulation": {"ref": "ukb_like", "n_cohort": 2000},
                  "population": {"seed": 3}})
    sim = c["simulation"]
    assert sim["ref"] == "simulation:ukb_like@7" and sim["cohort"] == "ukb_like"
    assert sim["provenance"]["n_per_generation"] == c["population"]["profile"]["n_per_generation"]
    assert c["population"]["profile"]["ref"] == "population:uk_1900_1970@7"
    a = c["cohorts"]["ukb_like"]["ascertain"]
    # the ascertainment fit is version 5's: on the default's population (@7) it is transported
    assert a["profile"] == "ascertainment:ukb_like@5" and a["provenance"]["mode"] == "transport"
    f5 = complete({"simulation": {"ref": "ukb_like@5", "n_cohort": 2000}, "population": {"seed": 3}})
    assert f5["cohorts"]["ukb_like"]["ascertain"]["provenance"]["mode"] == "fitted"
    assert c["population"]["seed"]["value"] == 3
    assert complete(c) == c
    m = complete({"simulation": {"ref": "ukb_like@3", "n_cohort": 2000,
                                 "population": {"family_moves": None}}})
    assert m["simulation"]["provenance"]["label"] == "simulation:ukb_like@3+mods"
    assert m["cohorts"]["ukb_like"]["ascertain"]["provenance"]["mode"] == "transport"
    with pytest.raises(SpecError, match="remove population.profile"):
        complete({"simulation": {"ref": "ukb_like", "n_cohort": 2000},
                  "population": {"profile": {"ref": "random_mating", "n_per_generation": 10}}})


def test_a_study_without_profiles_is_unchanged():
    s = {"population": {"genome": {"kind": "unlinked_sites", "n_sites": 50},
                        "founders": {"kind": "independent", "n": 40}, "seed": 1}}
    c = complete(s)
    assert "profile" not in c["population"] and "simulation" not in c


# -- CLI and catalog --------------------------------------------------------------------------------

def test_cli_list_show_check(capsys):
    assert main(["profiles", "list"]) == 0
    assert "`simulation:ukb_like`" in capsys.readouterr().out
    assert main(["profiles", "show", "simulation:ukb_like@3"]) == 0
    assert "population:uk_1900_1970@3" in capsys.readouterr().out
    assert main(["profiles", "show", "ukb_like"]) == 2         # two kinds have the name
    assert "names no kind" in capsys.readouterr().err
    assert main(["profiles", "show", "random_mating", "--json"]) == 0
    assert '"family": "random_mating"' in capsys.readouterr().out
    assert main(["profiles", "check", "uk_1900_1970@3", "ukb_like@3"]) == 0
    assert main(["profiles", "check", "random_mating", "ukb_like@3"]) == 1
    assert "hard" in capsys.readouterr().out


def test_cli_check_reads_a_saved_population(tmp_path, capsys):
    from popstatgensim import profiles

    pop = profiles.population("random_mating").build(100, seed=1)
    pop.save(tmp_path / "pop")
    assert main(["profiles", "check", str(tmp_path / "pop"), "uniform"]) == 0
    assert main(["profiles", "check", str(tmp_path / "pop"), "ascertainment:ukb_like@3"]) == 1


def test_the_catalog_page_is_current():
    page = (ROOT / CATALOG_PATH).read_text(encoding="utf-8")
    assert page == catalog_markdown(), (
        f"{CATALOG_PATH} is stale: python -m popstatgensim profiles catalog -o {CATALOG_PATH}")
