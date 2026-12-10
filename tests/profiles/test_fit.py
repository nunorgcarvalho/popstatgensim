"""Fit records, the fit driver and the tables generated from records (profiles P5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from popstatgensim import profiles
from popstatgensim.profiles import FitRecord, ProfileError, Registry
from popstatgensim.profiles.fit import FIT_SCHEMA, fit, record_problems
from popstatgensim.profiles.fit_tables import render, update

pytestmark = pytest.mark.filterwarnings("ignore")

DOC = Path(__file__).resolve().parents[2] / "docs" / "architecture" / "ukb_like_cohort.md"
GENOME = {"kind": "uniform", "n_sites": 100, "n_chrom": 2, "morgans": 2.0}


def _minimal(**changes) -> dict:
    doc = {"schema": FIT_SCHEMA, "profile": "simulation:toy@1", "how": "entered",
           "knobs": [{"name": "fraction", "owner": "ascertainment", "level": "inner",
                      "target": "FS", "value": 0.02, "previous": 0.03},
                     {"name": "fst", "owner": "population", "level": "outer", "value": 0.05},
                     {"name": "family_sd", "owner": "ascertainment", "level": "fixed",
                      "param": False, "value": 0.0}],
           "targets": [{"name": "FS", "set": None, "value": 400.0}],
           "method": {"outer": [{"name": "fst", "params": ["fst"], "points": [
               {"label": "a", "fst": 0.01, "fs": 0.9},
               {"label": "b", "fst": 0.05, "fs": 1.01, "chosen": True}]}]},
           "results": [{"name": "fitted", "rows": [
               {"quantity": "FS", "label": "FS pairs", "target": 400.0, "achieved": 420.0,
                "sd": 5.0},
               {"quantity": "PO", "label": "PO pairs", "target": 100.0, "achieved": 90.0},
               {"quantity": "share", "target": 50, "achieved": 55, "unit": "%"},
               {"quantity": "centers", "text": "within 7%"}]}]}
    doc.update(changes)
    return doc


def _toy_root(tmp_path, record: dict | None = None) -> Path:
    root = tmp_path / "root"
    (root / "simulation" / "toy").mkdir(parents=True)
    fit_line = "fit: fits/toy/1.json\n" if record is not None else ""
    (root / "simulation" / "toy" / "1.yaml").write_text(
        "profile: {kind: simulation, name: toy, version: 1, status: draft}\n"
        "population: population:demes@1\nascertainment: ascertainment:window@1\n"
        "cohort_yield: 0.2\n" + fit_line)
    if record is not None:
        FitRecord(record).write(str(root / "fits" / "toy" / "1.json"))
    return root


# -- the package's records -------------------------------------------------------------------------

@pytest.mark.parametrize("v", [1, 2, 3])
def test_ukb_like_records_are_linked_and_match_the_profiles(v):
    sim = profiles.simulation(f"ukb_like@{v}")
    rec = sim.fit_record()
    assert rec is not None and rec.profile == sim.ref
    assert record_problems(sim, rec) == []
    assert rec.doc["how"] == "entered"
    # every fitted value of the record is the value the profile holds
    for owner, vals in rec.fitted().items():
        prof = sim.population_profile if owner == "population" else sim.ascertainment_profile
        params = prof.params()
        for k, val in vals.items():
            assert params[k] == pytest.approx(val), (owner, k)
    assert rec.knob("cohort_yield")["value"] == pytest.approx(sim.cohort_yield)
    assert {r["name"] for r in rec.results} >= {"new_4x20k" if v < 3 else "new_3x20k"}


def test_records_do_not_change_released_digests():
    for v in (1, 2, 3):
        sim = profiles.simulation(f"ukb_like@{v}")
        assert sim.digest == sim.recorded_digest
    assert profiles.registry().validate(raise_on_problem=False) == []


def test_ukb_like_cohort_doc_tables_are_generated_from_the_records():
    assert not update(str(DOC), check=True), (
        "docs/architecture/ukb_like_cohort.md is out of date: run "
        "python -m popstatgensim.profiles.fit_tables docs/architecture/ukb_like_cohort.md")


# -- the record -----------------------------------------------------------------------------------

def test_record_round_trip_and_accessors(tmp_path):
    rec = FitRecord(_minimal())
    path = rec.write(str(tmp_path / "r.json"))
    back = FitRecord.read(path)
    assert back.to_dict() == rec.to_dict()
    assert back.fitted() == {"ascertainment": {"fraction": 0.02}, "population": {"fst": 0.05}}
    assert back.result("fitted")["rows"][0]["quantity"] == "FS"
    assert back.grid("fst")["points"][1]["chosen"]
    with pytest.raises(KeyError):
        back.result("nope")


@pytest.mark.parametrize("change, msg", [
    ({"schema": "psgs.profile_fit/0"}, "schema"),
    ({"profile": "ascertainment:ukb_like@3"}, "simulation reference"),
    ({"profile": "simulation:toy"}, "simulation reference"),
    ({"how": "guessed"}, "how"),
    ({"extra": 1}, "unknown keys"),
    ({"knobs": [{"name": "x", "owner": "cohort", "level": "inner", "value": 1}]}, "owner"),
    ({"knobs": [{"name": "x", "owner": "population", "level": "deep", "value": 1}]}, "level"),
    ({"results": [{"name": "a", "rows": [{"quantity": "q"}, {"quantity": "q"}]}]}, "distinct"),
    ({"notes": [list(range(1001))]}, "aggregates"),
    ({"notes": [object()]}, "aggregate"),
])
def test_record_validation(change, msg):
    with pytest.raises(ProfileError, match=msg):
        FitRecord(_minimal(**change))


def test_registry_flags_a_record_of_another_profile_and_a_missing_file(tmp_path):
    root = _toy_root(tmp_path, _minimal(profile="simulation:other@1"))
    probs = Registry([str(root)]).validate(raise_on_problem=False)
    assert any("fit record is for simulation:other@1" in p for p in probs)
    (root / "fits" / "toy" / "1.json").unlink()
    probs = Registry([str(root)]).validate(raise_on_problem=False)
    assert any("cannot read fit record" in p for p in probs)


def test_registry_flags_digests_that_moved(tmp_path):
    rec = _minimal(digests={"population": {"ref": "population:demes@1", "digest": "0" * 64}})
    probs = Registry([str(_toy_root(tmp_path, rec))]).validate(raise_on_problem=False)
    assert any("vouches for population digest" in p for p in probs)


# -- generated tables -----------------------------------------------------------------------------

def test_render_results_knobs_and_grid(tmp_path):
    reg = Registry([str(_toy_root(tmp_path, _minimal()))])
    src = "simulation:toy@1/fitted"
    t = render({"type": "results", "columns": [
        ["target", f"{src}:target"], ["sim", src], ["ratio", f"{src}:ratio"]],
        "rows": ["FS", {"label": "FS / PO", "format": "{FS} / {PO}", "field": "achieved"},
                 "share", "centers", "missing"]}, reg)
    lines = t.splitlines()
    assert lines[0] == "| quantity | target | sim | ratio |"
    assert lines[2] == "| FS pairs | 400.0 | 420.0 +- 5.0 | 1.05 |"
    assert lines[3] == "| FS / PO | 400.0 / 100.0 | 420.0 / 90.0 | 420.0 / 90.0 |"
    assert lines[4] == "| share | 50% | 55% | 1.10 |"
    assert lines[5] == "| centers |  | within 7% | within 7% |"
    assert lines[6] == "| missing |  |  |  |"
    k = render({"type": "knobs", "ref": "simulation:toy@1", "names": ["fraction", "family_sd"],
                "columns": [["knob", "`{name}`"], ["value", "{value}[ ({previous})]"]]}, reg)
    assert k.splitlines()[2:] == ["| `fraction` | 0.02 (0.03) |", "| `family_sd` | 0.0 |"]
    g = render({"type": "grid", "ref": "simulation:toy@1", "grid": "fst", "bold_chosen": True,
                "columns": [["point", "{label}"], ["FS", "{fs:.2f}"]]}, reg)
    assert g.splitlines()[2:] == ["| a | 0.90 |", "| **b** | **1.01** |"]


def test_update_rewrites_marked_blocks_only(tmp_path):
    reg = Registry([str(_toy_root(tmp_path, _minimal()))])
    spec = {"type": "results", "columns": [["sim", "simulation:toy@1/fitted:achieved"]],
            "rows": ["PO"]}
    doc = tmp_path / "d.md"
    doc.write_text("text\n<!-- fit-table " + json.dumps(spec) + " -->\nold\n<!-- /fit-table -->\n"
                   "| hand | table |\n")
    assert update(str(doc), reg, check=True)
    assert update(str(doc), reg)
    assert "| PO pairs | 90.0 |" in doc.read_text() and "old" not in doc.read_text()
    assert doc.read_text().endswith("| hand | table |\n")
    assert not update(str(doc), reg, check=True)


# -- the fit driver -------------------------------------------------------------------------------

def test_fit_driver_writes_a_record_and_saves_the_refit(tmp_path):
    root = _toy_root(tmp_path)
    reg = Registry([str(root)])
    out = tmp_path / "rec.json"
    with profiles.use_registry(reg):
        rec = fit("simulation:toy@1", knobs={"fraction": "FS"}, targets=[{"FS": 300.0}],
                  n_per_generation=1000, slots={"genome": GENOME}, outer={"fst": [0.01, 0.05]},
                  outer_targets=["FS"], iters=2, seeds=(1, 2), nverify=2, log=None,
                  out=str(out))
        assert FitRecord.read(str(out)).to_dict() == rec.to_dict()
        assert rec.doc["how"] == "fit_driver"
        kn = {k["name"]: k for k in rec.knobs}
        assert kn["fraction"]["owner"] == "ascertainment" and kn["fraction"]["level"] == "inner"
        assert kn["fst"]["owner"] == "population" and kn["fst"]["level"] == "outer"
        assert kn["cohort_yield"]["level"] == "measured"
        pts = rec.grid()["points"]
        assert len(pts) == 2 and sum(p["chosen"] for p in pts) == 1
        fs = rec.rows("fitted")["FS"]
        assert fs["target"] == 300.0 and fs["achieved"] > 0
        assert rec.doc["code"]["behavior"] == {"demes": 1, "window": 1}
        ypath, rpath = rec.save_profile(str(root), "toy_refit", 1)
    reg2 = Registry([str(root)])
    assert reg2.validate(raise_on_problem=False) == []
    sim = reg2.simulation("toy_refit@1")
    assert sim.status == "draft" and sim.fit_record().profile == sim.ref
    assert sim.fit_record().doc["start"] == "simulation:toy@1"
    assert sim.ascertainment_profile.params()["fraction"] == pytest.approx(
        kn["fraction"]["value"])
    assert sim.cohort_yield == pytest.approx(kn["cohort_yield"]["value"])


def test_fit_driver_needs_its_targets():
    with pytest.raises(ProfileError, match="no target values for FS"):
        fit("simulation:ukb_like@1", knobs={"fraction": "FS"}, targets=[{"PO": 1.0}],
            n_per_generation=100, log=None)


# -- post-build knobs (version 3's later move) ----------------------------------------------------

#: A small version 3: a coarse uniform map, six generations, a smaller sampled fraction and more
#: parent-offspring referral so that the toy cohorts hold some relatives.
_TOY_MOVE = """profile: {kind: simulation, name: toymove, version: 1, status: draft}
population: population:uk_1900_1970@3
ascertainment: ascertainment:ukb_like@3
cohort_yield: 0.002
overrides:
  population: {density: null, grid: {nx: 4, ny: 6, cell: 100.0, origin: [200.0, 120.0]},
               generations: 6}
  ascertainment: {fraction: 0.003, enrich_parent_offspring: 0.3}
"""


def _toy_move_root(tmp_path) -> Path:
    root = tmp_path / "moveroot"
    (root / "simulation" / "toymove").mkdir(parents=True)
    (root / "simulation" / "toymove" / "1.yaml").write_text(_TOY_MOVE)
    return root


def test_modify_built_changes_the_later_move_of_a_built_population():
    P = profiles.population("uk_1900_1970@3").modify(
        density=None, grid={"nx": 2, "ny": 2, "cell": 100.0, "origin": [200.0, 120.0]},
        generations=2)
    pop = P.build(400, 3, genome=GENOME)
    assert pop.structure.later_move.prob == pytest.approx(0.04946)
    P2 = P.modify_built(pop, later_move={"prob": 0.5, "mean": 30.0})
    assert pop.structure.later_move.prob == 0.5 and pop.structure.later_move.mean == 30.0
    rec = profiles.build_record(pop)
    assert rec["digest"] == P2.digest and rec["overrides"]["later_move"]["prob"] == 0.5
    assert any("post-build" in n for n in rec["notes"])
    with pytest.raises(ProfileError, match="cannot change on a built population"):
        P2.modify_built(pop, generations=3)
    with pytest.raises(ProfileError, match="not by this profile"):
        P.modify_built(pop, later_move={"prob": 0.1, "mean": 30.0})
    P2.modify_built(pop, later_move=None)
    assert pop.structure.later_move is None


def test_fit_driver_fits_a_post_build_knob_on_one_built_population(tmp_path):
    root = _toy_move_root(tmp_path)
    with profiles.use_registry(Registry([str(root)])):
        rec = fit("simulation:toymove@1", knobs={}, n_per_generation=20000, slots={"genome": GENOME},
                  secant={"later_move.prob": "same_center_related"},
                  outer={"later_move.mean": [40.0, 120.0]}, outer_targets=["same_center_related"],
                  targets=[{"same_center_related": 0.6}], secant_seeds=(1, 2), nverify=2,
                  bounds={"later_move.prob": (0.0, 0.5)}, king_correction=False, log=None)
        assert rec.doc["scale"]["populations_built"] == 1          # the points share it
        kn = {k["name"]: k for k in rec.knobs}
        prob, mean = kn["later_move.prob"], kn["later_move.mean"]
        assert prob["owner"] == "population" and prob["level"] == "secant"
        assert prob["start"] == pytest.approx(0.04946) and 0.0 <= prob["value"] <= 0.5
        assert prob["value"] != prob["start"]
        assert mean["level"] == "outer" and mean["value"] in (40.0, 120.0)
        assert len(rec.grid()["points"]) == 2
        assert rec.doc["digests"]["population"]["ref"] == "population:uk_1900_1970@3+mods"
        assert rec.doc["method"]["secant"][0]["owner"] == "population"
        assert rec.fitted()["population"] == {"later_move.prob": prob["value"],
                                              "later_move.mean": mean["value"]}
        rec.save_profile(str(root), "toymove_refit", 1)
    sim = Registry([str(root)]).simulation("toymove_refit@1")
    ov = sim.part_overrides["population"]
    assert ov["later_move"] == {"prob": prob["value"], "mean": mean["value"]}
    assert ov["generations"] == 6 and ov["density"] is None        # the start's own changes kept
    assert sim.part_overrides["ascertainment"]["fraction"] == 0.003


def test_fit_driver_refuses_misplaced_knobs():
    with pytest.raises(ProfileError, match="needs a new population per value"):
        fit("simulation:ukb_like@3", knobs={}, secant={"mpf_scale": "deg2"},
            targets=[{"deg2": 1.0}], n_per_generation=100, log=None)
    with pytest.raises(ProfileError, match="is a population parameter"):
        fit("simulation:ukb_like@3", knobs={"later_move.prob": "deg2"},
            targets=[{"deg2": 1.0}], n_per_generation=100, log=None)
    with pytest.raises(ProfileError, match="not a parameter"):
        fit("simulation:ukb_like@3", knobs={"nonsense": "deg2"},
            targets=[{"deg2": 1.0}], n_per_generation=100, log=None)


# -- the command line and fit sheets --------------------------------------------------------------

def test_fit_sheet_is_checked():
    from popstatgensim.profiles.fit import read_fit_sheet

    with pytest.raises(ProfileError, match="unknown keys"):
        read_fit_sheet({"simulation": {"ref": "simulation:ukb_like@1"}, "fitt": {}})
    with pytest.raises(ProfileError, match="slots"):
        read_fit_sheet({"simulation": {"ref": "simulation:ukb_like@1", "n_cohort": 100},
                        "population": {"generations": 3}})
    kw = read_fit_sheet({"simulation": {"ref": "simulation:ukb_like@1", "n_cohort": 1000},
                         "fit": {"knobs": {"fraction": "FS"}, "seeds": [1, 2]}})
    assert kw["n_per_generation"] == profiles.simulation("ukb_like@1").population_size(1000)
    assert kw["seeds"] == (1, 2) and kw["save"] is None


def test_cli_fit_writes_a_record_and_a_draft_that_a_study_sheet_completes(tmp_path):
    import yaml

    from popstatgensim.cli import main

    root = _toy_root(tmp_path)
    sheet = tmp_path / "fit.yaml"
    sheet.write_text(yaml.safe_dump({
        "simulation": {"ref": "simulation:toy@1"},
        "population": {"genome": GENOME},
        "fit": {"n_per_generation": 1000, "knobs": {"fraction": "FS"},
                "targets": [{"FS": 300.0}], "iters": 2, "seeds": [1, 2], "nverify": 2}}))
    out = tmp_path / "rec.json"
    assert main(["profiles", "fit", str(sheet), "--outer", "fst=[0.01, 0.05]",
                 "--outer-target", "FS", "-o", str(out), "--save", str(root), "toy_refit@1",
                 "--profiles-root", str(root), "--quiet"]) == 0
    rec = FitRecord.read(str(out))
    assert rec.knob("fst")["level"] == "outer" and rec.knob("fraction")["level"] == "inner"
    assert (root / "simulation" / "toy_refit" / "1.yaml").is_file()
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "population": {"genome": GENOME, "seed": {"project": 1, "replicate": 0}},
        "simulation": {"ref": "simulation:toy_refit@1", "n_cohort": 50}}))
    done = tmp_path / "complete.json"
    assert main(["complete", str(study), "-o", str(done)]) == 2          # not in the package
    assert main(["complete", str(study), "-o", str(done), "--profiles-root", str(root)]) == 0
    spec = json.loads(done.read_text())
    assert spec["simulation"]["ref"] == "simulation:toy_refit@1"
    assert spec["cohorts"]["toy_refit"]["ascertain"]["fraction"] == pytest.approx(
        rec.knob("fraction")["value"])
