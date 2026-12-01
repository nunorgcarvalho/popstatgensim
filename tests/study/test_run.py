"""`run_study`, cohort building and the command line."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers.populations import same_population
from helpers.study_sheets import minimal, traited

from popstatgensim import cli
from popstatgensim.core.errors import PopStatGenError, SpecError
from popstatgensim.simulation.population import Population
from popstatgensim.study import StudyResult, complete, run_study

SRC = str(Path(__file__).resolve().parents[2] / "src")


@pytest.fixture
def fake_quantities(monkeypatch):
    """A stand-in for popstatgensim.quantities that records how it is called."""
    mod = importlib.util.module_from_spec(importlib.machinery.ModuleSpec("popstatgensim.quantities",
                                                                         None))
    mod.calls = []

    def evaluate(pop, cohort, requests):
        mod.calls.append((cohort.n, [r["id"] for r in requests], requests))
        return [{"id": r["id"], "n": cohort.n} for r in requests]

    mod.evaluate = evaluate
    monkeypatch.setitem(sys.modules, "popstatgensim.quantities", mod)
    return mod


# -- cohorts --------------------------------------------------------------------------------------

def test_cohorts_follow_the_spec():
    r = run_study(traited(), measure=False)
    pop = r.population
    assert list(r.cohorts) == ["latest", "parents", "sample"]
    assert r.cohorts["latest"].generations == [pop.generation] and r.cohorts["latest"].n == 120
    assert r.cohorts["parents"].generations == [pop.generation - 1]
    s = r.cohorts["sample"]
    assert s.n == 50 and set(s.idx) <= set(r.cohorts["latest"].idx)


def test_sampling_is_reproducible_and_keyed_by_seed_key():
    def sample(key):
        s = traited()
        s["cohorts"]["sample"]["seed_key"] = key
        return run_study(s, measure=False).cohorts["sample"].idx

    np.testing.assert_array_equal(sample(2), sample(2))
    assert not np.array_equal(sample(2), sample(3))


def test_the_same_complete_spec_gives_the_same_study():
    c = complete(traited())
    a = run_study(c, measure=False)
    b = run_study(json.loads(json.dumps(c)), measure=False)
    same_population(a.population, b.population)
    for k in a.cohorts:
        np.testing.assert_array_equal(a.cohorts[k].idx, b.cohorts[k].idx)
    assert a.spec == b.spec == c


def test_cohort_steps_ascertain_unrelated_with_parents_and_chains():
    s = traited()
    s["cohorts"] = {
        "all": {},
        "gen2": {"generations": [2]},
        "asc": {"from": "gen2", "ascertain": 0.5, "seed_key": 4},
        "asc2": {"from": "gen2", "ascertain": 0.5, "seed_key": 5},
        "kids": {"from": "gen2", "with_parents": True},
        "unrel": {"from": "gen2", "unrelated": {"max_kinship": 0.1}, "n": 10},
        "two": {"generations": [-1, 0]},
    }
    s["measurements"] = []
    r = run_study(s, measure=False)
    c = r.cohorts
    assert c["all"].n == r.population.individuals.n
    assert c["gen2"].n == 120 and 30 < c["asc"].n < 90
    assert not np.array_equal(c["asc"].idx, c["asc2"].idx)
    assert c["kids"].n == 120 and c["unrel"].n == 10
    assert c["two"].generations == [0, r.population.generation]
    kin = c["unrel"].pedigree_kinship().toarray()
    assert (kin[~np.eye(10, dtype=bool)] <= 0.1 + 1e-12).all()


def test_cohort_errors_name_the_cohort():
    s = traited()
    s["cohorts"]["latest"]["generations"] = [99]
    with pytest.raises(SpecError, match=r"cohorts\['latest'\]\.generations.*out of range"):
        run_study(s, measure=False)
    s = traited()
    s["cohorts"]["latest"]["generations"] = [-1, 5]   # 6 generations: -1 is 5
    with pytest.raises(SpecError, match="twice"):
        run_study(s, measure=False)
    s = traited()
    s["cohorts"]["sample"]["n"] = 1000
    with pytest.raises(SpecError, match=r"cohorts\['sample'\]\.n: cannot sample 1000 of 120"):
        run_study(s, measure=False)


# -- measurements ---------------------------------------------------------------------------------

def test_measurements_are_evaluated_on_their_cohorts(fake_quantities):
    r = run_study(traited())
    assert r.measurements == [{"id": "va", "n": r.population.individuals.n},
                              {"id": "h2", "n": 50}]
    (n_census, ids, reqs), (n_sample, ids2, _) = fake_quantities.calls
    assert ids == ["va"] and ids2 == ["h2"] and n_sample == 50
    assert reqs[0] == {"id": "va", "quantity": "var(g)", "on": {"generation": "each"}, "args": {}}


def test_measurements_without_the_quantity_api_say_so(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "popstatgensim.quantities" else real(name, *a))
    with pytest.raises(PopStatGenError, match="quantity API"):
        run_study(traited())
    assert run_study(traited(), measure=False).measurements == []


# -- writing and the command line ----------------------------------------------------------------

def test_write_saves_spec_cohorts_records_and_population(tmp_path, fake_quantities):
    r = run_study(traited())
    out = r.write(tmp_path / "run")
    assert json.loads((out / "spec.json").read_text()) == r.spec
    z = np.load(out / "cohorts.npz")
    assert sorted(z.files) == ["latest", "parents", "sample"]
    np.testing.assert_array_equal(z["sample"], r.cohorts["sample"].idx)
    lines = (out / "measurements.jsonl").read_text().splitlines()
    assert [json.loads(x)["id"] for x in lines] == ["va", "h2"]
    loaded = Population.load(out / "population")
    same_population(loaded, r.population)
    assert loaded.spec() == r.spec["population"]
    with pytest.raises(FileExistsError):
        r.write(out)
    r.write(out, overwrite=True)


def test_cli_complete_to_stdout_and_file(tmp_path, capsys):
    sheet = tmp_path / "s.json"
    sheet.write_text(json.dumps(traited()))
    assert cli.main(["complete", str(sheet)]) == 0
    assert json.loads(capsys.readouterr().out) == complete(traited())
    out = tmp_path / "c.json"
    assert cli.main(["complete", str(sheet), "-o", str(out), "--canonical"]) == 0
    text = out.read_text()
    assert json.loads(text) == complete(traited()) and "\n" not in text.strip()
    # idempotent through the command line
    assert cli.main(["complete", str(out), "-o", str(tmp_path / "c2.json")]) == 0
    assert json.loads((tmp_path / "c2.json").read_text()) == json.loads(text)


def test_cli_reads_yaml_and_stdin(tmp_path, capsys, monkeypatch):
    yaml = pytest.importorskip("yaml")
    sheet = tmp_path / "s.yaml"
    sheet.write_text(yaml.safe_dump(traited()))
    assert cli.main(["complete", str(sheet)]) == 0
    assert json.loads(capsys.readouterr().out) == complete(traited())
    monkeypatch.setattr(sys, "stdin", io.StringIO(yaml.safe_dump(minimal())))
    assert cli.main(["complete", "-"]) == 0
    assert json.loads(capsys.readouterr().out) == complete(minimal())
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(minimal())))
    assert cli.main(["complete", "-"]) == 0
    assert json.loads(capsys.readouterr().out) == complete(minimal())


def test_cli_errors_exit_with_status_2(tmp_path, capsys):
    bad = minimal()
    bad["population"]["founders"]["nn"] = 1
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(bad))
    assert cli.main(["complete", str(f)]) == 2
    assert "error: population.founders" in capsys.readouterr().err
    assert cli.main(["complete", str(tmp_path / "missing.json")]) == 2
    f.write_text("{not json")
    assert cli.main(["complete", str(f)]) == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_cli_run_writes_a_study_directory(tmp_path, capsys):
    s = traited()
    s["measurements"] = []
    sheet = tmp_path / "s.json"
    sheet.write_text(json.dumps(s))
    out = tmp_path / "out"
    assert cli.main(["run", str(sheet), "--out", str(out)]) == 0
    assert "6 generations" in capsys.readouterr().err
    assert json.loads((out / "spec.json").read_text()) == complete(s)
    assert (out / "population" / "manifest.json").exists()
    assert cli.main(["run", str(sheet), "--out", str(out)]) == 2          # not empty
    assert cli.main(["run", str(sheet), "--out", str(out), "--overwrite", "--no-population"]) == 0


def test_python_dash_m_runs_the_command_line(tmp_path):
    sheet = tmp_path / "s.json"
    sheet.write_text(json.dumps(minimal()))
    out = subprocess.run([sys.executable, "-m", "popstatgensim", "complete", str(sheet)],
                         capture_output=True, text=True, check=True,
                         env=dict(os.environ, PYTHONPATH=SRC))
    assert json.loads(out.stdout) == complete(minimal())
    bad = subprocess.run([sys.executable, "-m", "popstatgensim", "frobnicate"],
                         capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=SRC))
    assert bad.returncode == 2


def test_study_result_type():
    r = run_study(minimal())
    assert isinstance(r, StudyResult) and r.cohorts == {} and r.measurements == []
