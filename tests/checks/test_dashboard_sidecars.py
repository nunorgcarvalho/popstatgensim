"""The sidecar files for the simmgr dashboard (dashboard design, sections 8.3 and 8.4): the labels
`check plan --labels` writes from a requirements file's roles, and the verification panel
`check panel` writes from a plan and its records. Everything here is synthetic or comes from the
small slice fixture; the formats are checked against this repository's schema copies, and psgs must
not import anything from simmgr."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from helpers.json_schema import validate
from popstatgensim import cli
from popstatgensim.checks.sidecars import (ATTENTION_ROWS, LABELS_SCHEMA, PANEL_SCHEMA, build_panel,
                                           label_rows, labels_text, study_labels)

HAND = Path(__file__).parent / "fixtures" / "slice_plan.json"
SCHEMAS = Path(__file__).parents[2] / "docs" / "schemas"
PANEL_SCHEMA_DOC = json.loads((SCHEMAS / "simmgr.panel.1.schema.json").read_text())
LABELS_SCHEMA_DOC = json.loads((SCHEMAS / "simmgr.labels.1.schema.json").read_text())


def study(digest, *roles):
    return {"digest": digest, "spec": {"draws": {}}, "roles": list(roles)}


def role(scenario, replicate=0, sweep=None, draws=None):
    d = {"scenario": scenario, "replicate": replicate, "sweep": sweep}
    if draws:
        d["draws"] = draws
    return d


def requirements(*studies, profile="full"):
    return {"schema": "psgs.requirements/1", "plan": "p" * 64, "profile": profile, "studies": list(studies)}


def rec(sid, kind="claim", check="derived", method="simulation", verdict="holds", scenario="rm", **kw):
    return {"schema": "psgs.check_result/1", "subject": {"type": kind, "id": sid}, "check": check,
            "method": method, "verdict": verdict, "scenario": scenario, **kw}


# -- labels ---------------------------------------------------------------------------------------

def test_a_study_gets_its_scenario_replicate_and_sweep_from_its_role():
    req = requirements(
        study("a" * 64, role("rm", 3)),
        study("b" * 64, role("rm", 0, {"check": "Large-Ne.sensitivity", "value": 25})),
        study("c" * 64, role("rm", 0, draws={"traits": 7})),
        study("d" * 64, role("rm", 0, draws={"founders": 2})))
    rows = label_rows(req)
    assert [r["match"] for r in rows] == [{"spec_digest": x * 64} for x in "abcd"]
    assert rows[0]["labels"] == {"scenario": "rm", "replicate": 3, "sweep": None, "draw": "base", "profile": "full"}
    assert rows[1]["labels"] == {"scenario": "rm", "replicate": 0, "sweep": "Large-Ne.sensitivity",
                                 "sweep_value": 25, "draw": "base", "profile": "full"}
    assert rows[2]["labels"]["draw"] == "traits" and rows[3]["labels"]["draw"] == "founders"


def test_a_study_serving_several_roles_gets_a_list_where_they_differ():
    s = study("e" * 64, role("rm", 0), role("am_from_rm", 0),
              role("rm", 1, {"check": "Large-Ne.sensitivity", "value": [1, 2]}))
    lab = study_labels(s, "toy")
    assert lab["scenario"] == ["rm", "am_from_rm"]            # distinct, in order of appearance
    assert lab["replicate"] == [0, 1]
    assert lab["sweep"] == "Large-Ne.sensitivity"             # the role without a sweep adds no value
    assert lab["sweep_value"] == "[1, 2]"                     # a structured value is text, not a list of values
    assert lab["profile"] == "toy"


def test_every_row_validates_and_matches_by_exactly_one_key():
    req = requirements(study("a" * 64, role("rm")), study("b" * 64, role("rm", 1), role("am_from_rm", 1)))
    for r in label_rows(req):
        assert r["schema"] == LABELS_SCHEMA
        assert validate(r, LABELS_SCHEMA_DOC) == []
        assert list(r["match"]) == ["spec_digest"]
    assert validate({"schema": LABELS_SCHEMA, "match": {"bogus": "x"}, "labels": {}}, LABELS_SCHEMA_DOC)


def test_the_labels_text_is_json_lines():
    text = labels_text(label_rows(requirements(study("a" * 64, role("rm")), study("b" * 64, role("rm", 1)))))
    lines = text.splitlines()
    assert text.endswith("\n") and len(lines) == 2
    assert [json.loads(x)["match"]["spec_digest"][0] for x in lines] == ["a", "b"]


def test_check_plan_writes_the_labels_beside_the_requirements(tmp_path):
    req, labels = tmp_path / "req.json", tmp_path / "labels.jsonl"
    assert cli.main(["check", "plan", str(HAND), "-o", str(req), "--labels", str(labels)]) == 0
    studies = json.loads(req.read_text())["studies"]
    rows = [json.loads(x) for x in labels.read_text().splitlines()]
    assert len(rows) == len(studies) > 10
    assert [r["match"]["spec_digest"] for r in rows] == [s["digest"] for s in studies]
    assert all(r["labels"]["scenario"] for r in rows)          # every study has a scenario label
    assert all(validate(r, LABELS_SCHEMA_DOC) == [] for r in rows)
    sweeps = [r["labels"] for r in rows if r["labels"]["sweep"]]
    assert sweeps and {x["sweep"] for x in sweeps} == {"Large-Ne.sensitivity"}
    assert sorted({x["sweep_value"] for x in sweeps}) == [25, 50, 100, 200, 400, 800]
    # the command that starts from a requirements file gives the same rows
    again = tmp_path / "again.jsonl"
    assert cli.main(["check", "labels", str(req), "-o", str(again)]) == 0
    assert again.read_bytes() == labels.read_bytes()


def test_check_labels_refuses_something_that_is_not_requirements(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "psgs.plan/1"}))
    assert cli.main(["check", "labels", str(bad)]) == 2
    assert "requirements schema" in capsys.readouterr().err


# -- the panel ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def plan():
    return json.loads(HAND.read_text())


@pytest.fixture(scope="module")
def toy_results(tmp_path_factory):
    out = tmp_path_factory.mktemp("panel_slice")
    assert cli.main(["check", "run", str(HAND), "--profile", "toy", "--out", str(out)]) == 0
    return out / "results.jsonl"


def records_of(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def test_a_plan_not_yet_run_has_a_valid_panel_with_every_claim_not_run(plan):
    panel = build_panel(plan, [], updated_at="2026-12-01T00:00:00Z")
    assert panel["schema"] == PANEL_SCHEMA and validate(panel, PANEL_SCHEMA_DOC) == []
    tiles = {t["label"]: t for t in panel["tiles"]}
    assert tiles["claims confirmed"]["value"] == 0 and tiles["results"]["value"] == 0
    assert tiles["claims not run"]["value"] >= 1
    assert tiles["profile"]["value"] == "no results yet"
    assert panel["links"] == []                               # no report given, no links
    assert [t["title"] for t in panel["tables"]] == ["Results by scenario", "Items by state"]


def test_a_toy_run_gives_a_valid_panel_with_the_counts_of_its_records(plan, toy_results):
    records = records_of(toy_results)
    panel = build_panel(plan, records, report_href="/some/where/report", reader_href="https://reader.example/",
                        updated_at="2026-12-01T00:00:00Z")
    assert validate(panel, PANEL_SCHEMA_DOC) == []
    by_scenario = next(t for t in panel["tables"] if t["title"] == "Results by scenario")
    assert by_scenario["columns"][0] == "scenario" and by_scenario["columns"][-1] == "total"
    total = sum(r[-1] for r in by_scenario["rows"])
    assert total == len(records) == {t["label"]: t for t in panel["tiles"]}["results"]["value"]
    for row in by_scenario["rows"]:                            # the verdict columns add up to the row total
        assert sum(row[1:-1]) == row[-1]
    assert {t["label"]: t for t in panel["tiles"]}["profile"]["value"] == "toy"
    assert panel["links"] == [
        {"label": "Verification report", "href": "/some/where/report/index.html"},
        {"label": "Reader bundle (reader.json)", "href": "/some/where/report/reader.json"},
        {"label": "Web reader", "href": "https://reader.example/"}]


def test_the_panel_is_the_same_for_the_same_inputs_in_any_order(plan, toy_results):
    records = records_of(toy_results)
    a = build_panel(plan, records, updated_at="t")
    b = build_panel(plan, list(reversed(records)), updated_at="t")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_the_attention_table_lists_what_needs_a_look_and_links_to_the_report(plan):
    records = [
        rec("eq:rhog-t", verdict="violated", diagnosis="discrepancy", scenario="rm"),
        rec("Random-mating", kind="assumption", method="simulation", verdict="error", scenario="rm",
            messages=["a measurement could not be made"]),
        rec("eq:rhog-t", verdict="inconclusive", scenario="am_from_rm", replicates=1, replicates_needed=12),
        rec("eq:rhog-t", verdict="inconclusive", scenario="rm", replicates=1, replicates_needed=40),
        rec("eq:rhog-t", verdict="holds", scenario="rm", method="pedigree"),
    ]
    panel = build_panel(plan, records, report_href="https://host/rep/", updated_at="t")
    assert validate(panel, PANEL_SCHEMA_DOC) == []
    tiles = {t["label"]: t for t in panel["tiles"]}
    assert tiles["discrepancies"] == {"label": "discrepancies", "value": 1, "status": "attention"}
    att = next(t for t in panel["tables"] if t["title"].startswith("Needs attention"))
    assert att["title"] == "Needs attention (2)"
    texts = [r[0]["text"] for r in att["rows"]]
    assert sorted(texts) == ["assumption Random-mating", "claim eq:rhog-t"]
    hrefs = {r[0]["text"]: r[0]["href"] for r in att["rows"]}
    assert hrefs["claim eq:rhog-t"] == "https://host/rep/index.html#item-eq-rhog-t"
    why = {r[0]["text"]: r[-1] for r in att["rows"]}
    assert why["claim eq:rhog-t"].startswith("discrepancy") and "could not be made" in why["assumption Random-mating"]
    need = next(t for t in panel["tables"] if t["title"].startswith("Inconclusive"))
    assert [r[-1] for r in need["rows"]] == [40, 12]           # the most replicates first
    assert need["rows"][0][0]["href"].endswith("index.html#item-eq-rhog-t")
    scen = next(t for t in panel["tables"] if t["title"] == "Results by scenario")
    cell = next(r[0] for r in scen["rows"] if (r[0]["text"] if isinstance(r[0], dict) else r[0]) == "rm")
    assert cell == {"text": "rm", "status": "attention"}       # a scenario with a violation or an error is marked


def test_an_expected_violation_does_not_mark_its_scenario_and_a_long_message_is_cut(plan):
    records = [rec("eq:rhog-t", verdict="violated", scenario="am_from_rm", flags=["expected_violation"]),
               rec("eq:rhog-t", verdict="violated", diagnosis="discrepancy", scenario="rm",
                   messages=["word " * 100])]
    panel = build_panel(plan, records, updated_at="t")
    scen = next(t for t in panel["tables"] if t["title"] == "Results by scenario")
    cells = {(r[0]["text"] if isinstance(r[0], dict) else r[0]): r[0] for r in scen["rows"]}
    assert cells["am_from_rm"] == "am_from_rm" and cells["rm"] == {"text": "rm", "status": "attention"}
    att = next(t for t in panel["tables"] if t["title"].startswith("Needs attention"))
    assert len(att["rows"]) == 1 and len(att["rows"][0][-1]) <= 20 + 160 and att["rows"][0][-1].endswith("...")


def test_a_long_attention_list_is_cut_and_says_so(plan):
    records = [rec("eq:rhog-t", verdict="violated", diagnosis="discrepancy", scenario=f"s{i}")
               for i in range(ATTENTION_ROWS + 7)]
    panel = build_panel(plan, records, updated_at="t")
    att = next(t for t in panel["tables"] if t["title"].startswith("Needs attention"))
    assert len(att["rows"]) == ATTENTION_ROWS
    assert f"{ATTENTION_ROWS + 7}" in att["title"] and f"first {ATTENTION_ROWS}" in att["title"]
    assert validate(panel, PANEL_SCHEMA_DOC) == []


def test_check_panel_writes_the_file_and_defaults_updated_at_to_now(plan, toy_results, tmp_path, capsys):
    out = tmp_path / "panel.json"
    assert cli.main(["check", "panel", str(HAND), str(toy_results), "-o", str(out), "--report-href", "R"]) == 0
    panel = json.loads(out.read_text())
    assert validate(panel, PANEL_SCHEMA_DOC) == []
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", panel["updated_at"])
    assert panel["source"].startswith("popstatgensim check panel, plan ") and "toy" in panel["source"]
    assert "panel: " in capsys.readouterr().err
    # no results at all: a plan not yet run
    out2 = tmp_path / "panel2.json"
    assert cli.main(["check", "panel", str(HAND), "-o", str(out2), "--updated-at", "x"]) == 0
    assert json.loads(out2.read_text())["updated_at"] == "x"


def test_check_panel_refuses_a_file_that_is_not_a_plan(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "psgs.requirements/1"}))
    assert cli.main(["check", "panel", str(bad)]) == 2
    assert "not a compiled plan" in capsys.readouterr().err


def test_the_schemas_reject_what_the_dashboard_would_not_draw():
    ok = {"schema": PANEL_SCHEMA, "title": "T", "tiles": [{"label": "a", "value": 1, "status": "done"}],
          "tables": [{"title": "t", "columns": ["a"], "rows": [[1, "x", {"text": "y", "href": "h"}]]}], "links": []}
    assert validate(ok, PANEL_SCHEMA_DOC) == []
    for bad in ({**ok, "schema": "simmgr.panel/2"},
                {**ok, "tiles": [{"label": "a", "value": 1, "status": "great"}]},
                {**ok, "tables": [{"title": "t", "columns": ["a"], "rows": [[{"href": "h"}]]}]},
                {k: v for k, v in ok.items() if k != "title"}):
        assert validate(bad, PANEL_SCHEMA_DOC)


# -- no dependency on simmgr -------------------------------------------------------------------------

def test_psgs_imports_nothing_from_simmgrs_dashboard():
    src = Path(__file__).parents[2] / "src" / "popstatgensim" / "checks" / "sidecars.py"
    text = src.read_text()
    assert not re.search(r"^\s*(import|from)\s+simmgr", text, re.M)
    cli_text = (Path(__file__).parents[2] / "src" / "popstatgensim" / "cli.py").read_text()
    assert not re.search(r"^\s*(import|from)\s+simmgr", cli_text, re.M)


# -- readable names -------------------------------------------------------------------------------

def titled(plan):
    """The slice plan with a title on two scenarios and on the Large-Ne sweep (ids unchanged)."""
    p = json.loads(json.dumps(plan))
    p["scenarios"]["rm"]["title"] = "Random mating"
    p["scenarios"]["am_from_rm"]["title"] = "Assortative mating from random mating"
    for it in p["items"]:
        if it.get("label") == "Large-Ne":
            it["checks"]["sensitivity"]["title"] = "Founder count"
    return p


def test_labels_carry_the_titles_beside_the_ids(plan, tmp_path):
    p = titled(plan)
    req = requirements(study("a" * 64, role("rm", 0, {"check": "Large-Ne.sensitivity", "value": 25})),
                       study("b" * 64, role("rm", 1), role("am_from_rm", 1)),
                       study("c" * 64, role("relatives_rm")))
    rows = label_rows(req, p)
    a, b, c = (r["labels"] for r in rows)
    assert a["scenario"] == "rm" and a["scenario_title"] == "Random mating" and a["sweep_title"] == "Founder count"
    assert b["scenario_title"] == ["Random mating", "Assortative mating from random mating"]
    assert "sweep_title" not in b and "scenario_title" not in c      # no title in the plan: no label
    assert all(validate(r, LABELS_SCHEMA_DOC) == [] for r in rows)
    assert label_rows(req) == label_rows(req, plan)                   # a plan without titles changes nothing
    # the command line: from a plan, and from requirements plus the plan
    (tmp_path / "plan.json").write_text(json.dumps(p))
    req_file, a_out, b_out = tmp_path / "req.json", tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    assert cli.main(["check", "plan", str(tmp_path / "plan.json"), "-o", str(req_file), "--labels", str(a_out)]) == 0
    assert cli.main(["check", "labels", str(req_file), "--plan", str(tmp_path / "plan.json"), "-o", str(b_out)]) == 0
    assert a_out.read_bytes() == b_out.read_bytes()
    labs = [json.loads(x)["labels"] for x in a_out.read_text().splitlines()]
    assert {x["scenario_title"] for x in labs if x["scenario"] == "rm"} == {"Random mating"}
    assert {x["sweep_title"] for x in labs if x["sweep"]} == {"Founder count"}


def test_the_panel_names_scenarios_by_title_and_id(plan):
    panel = build_panel(titled(plan), [rec("R1", verdict="violated", scenario="rm")], updated_at="t")
    assert validate(panel, PANEL_SCHEMA_DOC) == []
    names = [(r[0]["text"] if isinstance(r[0], dict) else r[0]) for r in panel["tables"][0]["rows"]]
    assert "Random mating (rm)" in names and "Assortative mating from random mating (am_from_rm)" in names
    plain = build_panel(plan, [rec("R1", verdict="violated", scenario="rm")], updated_at="t")
    assert "rm" in [(r[0]["text"] if isinstance(r[0], dict) else r[0]) for r in plain["tables"][0]["rows"]]
