"""The reader bundle (reader design sections 7 and 8): ``reader.json`` from ``check report``.

The two state tables of section 8.3 row by row (claims, assumptions), staleness by item digest, the
toy display, the figures and tables the bundle carries, the schema, and determinism. Everything
here is synthetic or comes from the small slice fixture."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest

from helpers.json_schema import validate
from popstatgensim import cli
from popstatgensim.checks.core.digest import item_digest, plan_digest
from popstatgensim.checks.report import build_report, write_report
from popstatgensim.checks.report.bundle import (BUNDLE_SCHEMA, TABLE_ROWS, build_bundle, currency, rollup,
                                                trim_record)
from popstatgensim.checks.report.figures import MAX_POINTS, figure_svg
from popstatgensim.checks.report.model import Model

FIXTURES = Path(__file__).parent / "fixtures"
SCHEMA = json.loads((Path(__file__).parents[2] / "docs" / "schemas" / "psgs.reader_bundle.1.schema.json").read_text())


# -- fixtures -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def slice_run(tmp_path_factory):
    """The slice compiled and run at the toy profile, and its report with the bundle."""
    pytest.importorskip("yaml")
    from popstatgensim.checks.translation import compile_directory

    out = tmp_path_factory.mktemp("bundle_slice")
    plan = compile_directory(FIXTURES / "slice" / "translation", None, "test")
    (out / "plan.json").write_text(json.dumps(plan))
    cli.main(["check", "run", str(out / "plan.json"), "--profile", "toy", "--out", str(out / "run")])
    results = out / "run" / "results.jsonl"
    code = cli.main(["check", "report", str(out / "plan.json"), str(results), "-o", str(out / "report")])
    assert code == 0
    return out, plan, results


def records_of(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def bundle_of(plan, records):
    return json.loads(build_report(plan, records)["reader.json"])


def rec(sid, kind="claim", check="derived", method="simulation", verdict="holds", scenario="rm", **kw):
    return {"schema": "psgs.check_result/1", "subject": {"type": kind, "id": sid}, "check": check,
            "method": method, "verdict": verdict, "scenario": scenario, **kw}


def exp(scenario="rm", method="simulation", check="derived", key=None):
    return {"scenario": scenario, "method": method, "check": check, "key": key}


def item(kind="claim", status="active", **kw):
    return {"kind": kind, "label": "X", "status": status, **kw}


def roll(it, recs, expected=(), evidential=True, digest="d", plan_dig="p"):
    return rollup(it, list(recs), list(expected), evidential, digest, plan_dig)


# -- claims: the first rule that applies (8.3) --------------------------------------------------

CLAIM_ROWS = [
    # name, item, records, expected, state
    ("skipped", item(status="skip"), [rec("X")], [exp()], "skipped"),
    ("todo is not checkable", item(status="todo"), [], [], "not_checkable"),
    ("every record not applicable", item(), [rec("X", verdict="not_applicable", scenario=None, reason="r")], [],
     "not_checkable"),
    ("a discrepancy diagnosis", item(), [rec("X", verdict="violated", diagnosis="discrepancy")], [exp()],
     "discrepancy"),
    ("violated with no diagnosis and no flag", item(), [rec("X", verdict="violated")], [exp()], "discrepancy"),
    ("violated, expected violation", item(), [rec("X", verdict="violated", flags=["expected_violation"])], [exp()],
     "not_run"),
    ("violated, violation study", item(), [rec("X", verdict="violated", flags=["violation_study"])], [exp()],
     "not_run"),
    ("an error", item(), [rec("X", verdict="error")], [exp()], "error"),
    ("no records", item(), [], [exp()], "not_run"),
    ("only not_run records", item(), [rec("X", verdict="not_run")], [exp()], "not_run"),
    ("only a vacuous record", item(), [rec("X", flags=["vacuous"])], [exp()], "not_run"),
    ("inconclusive", item(), [rec("X", verdict="inconclusive")], [exp()], "inconclusive"),
    ("inconclusive beside a vacuous hold", item(), [rec("X", verdict="inconclusive"), rec("X", flags=["vacuous"],
                                                                                          scenario="rm2")],
     [exp(), exp("rm2")], "inconclusive"),
    ("partly: one confirms, one inconclusive", item(),
     [rec("X"), rec("X", verdict="inconclusive", scenario="rm2")], [exp(), exp("rm2")], "partly"),
    ("partly: one confirms, one expected check missing", item(), [rec("X")], [exp(), exp("rm2")], "partly"),
    ("partly: one confirms, one not run", item(), [rec("X"), rec("X", verdict="not_run", scenario="rm2")],
     [exp(), exp("rm2")], "partly"),
    ("partly: a vacuous record is not consistent", item(), [rec("X"), rec("X", flags=["vacuous"], scenario="rm2")],
     [exp(), exp("rm2")], "partly"),
    ("confirmed", item(), [rec("X"), rec("X", scenario="rm2")], [exp(), exp("rm2")], "confirmed"),
    ("confirmed by construction", item(), [rec("X", verdict="by_construction")], [exp()], "confirmed"),
    ("confirmed, one violated and explained", item(),
     [rec("X"), rec("X", verdict="violated", diagnosis="explained", scenario="rm2")], [exp(), exp("rm2")],
     "confirmed"),
    ("confirmed, one not applicable", item(),
     [rec("X"), rec("X", verdict="not_applicable", scenario="rm2", reason="r")], [exp(), exp("rm2")], "confirmed"),
    ("confirmed with nothing expected", item(), [rec("X")], [], "confirmed"),
    ("expected check matched by key", item(),
     [rec("X", provenance={"check": "a"}), rec("X", provenance={"check": "b"}, verdict="inconclusive")],
     [exp(key="a"), exp(key="b")], "partly"),
]


@pytest.mark.parametrize("name,it,recs,expected,state", CLAIM_ROWS, ids=[r[0] for r in CLAIM_ROWS])
def test_claim_states(name, it, recs, expected, state):
    assert roll(it, recs, expected)["state"] == state


ASSUMPTION_ROWS = [
    ("skipped", item("assumption", "skip"), [], [], "skipped"),
    ("todo", item("assumption", "todo"), [], [], "not_checkable"),
    ("an unexpected violation", item("assumption"),
     [rec("X", "assumption", verdict="violated", flags=["unexpected_violation"])], [exp()], "attention"),
    ("a conflict between design and measurement", item("assumption"),
     [rec("X", "assumption", "structural", "spec", flags=["structural_measured_conflict"])], [exp()], "attention"),
    ("an error", item("assumption"), [rec("X", "assumption", verdict="error")], [exp()], "attention"),
    ("an expected violation is not attention", item("assumption"),
     [rec("X", "assumption", verdict="violated", flags=["expected_violation"])], [exp()], "as_expected"),
    ("inconclusive", item("assumption"), [rec("X", "assumption", verdict="inconclusive")], [exp()], "inconclusive"),
    ("attention before inconclusive", item("assumption"),
     [rec("X", "assumption", verdict="inconclusive"),
      rec("X", "assumption", verdict="violated", flags=["unexpected_violation"], scenario="b")], [exp()],
     "attention"),
    ("measured checks, none ran", item("assumption"),
     [rec("X", "assumption", "structural", "spec")], [exp(), exp(method="spec", check="structural")], "not_run"),
    ("measured checks expected, no records", item("assumption"), [], [exp()], "not_run"),
    ("no record at all, nothing expected", item("assumption"), [], [], "not_run"),
    ("structural only, nothing measured expected", item("assumption"),
     [rec("X", "assumption", "structural", "spec")], [exp(method="spec", check="structural")], "as_expected"),
    ("measured and ran", item("assumption"), [rec("X", "assumption")], [exp()], "as_expected"),
]


@pytest.mark.parametrize("name,it,recs,expected,state", ASSUMPTION_ROWS, ids=[r[0] for r in ASSUMPTION_ROWS])
def test_assumption_states(name, it, recs, expected, state):
    assert roll(it, recs, expected)["state"] == state


def test_a_definition_is_a_definition():
    r = roll(item("definition"), [], [])
    assert r["state"] == "definition" and r["preview_state"] is None


def test_by_scenario_and_counts():
    claim = roll(item(), [rec("X"), rec("X", verdict="violated", diagnosis="discrepancy", scenario="b")],
                 [exp(), exp("b"), exp("c")])
    assert claim["by_scenario"] == {"b": "violated", "c": "not_run", "rm": "holds"}
    assert claim["counts"] == {"violated": 1, "holds": 1} and claim["evidence"] == ["simulation"]
    assert claim["checks"] == {"expected": 3, "consistent": 1}
    ass = roll(item("assumption"), [rec("X", "assumption", "structural", "spec", scenario="a"),
                                    rec("X", "assumption", verdict="violated", scenario="a"),
                                    rec("X", "assumption", scenario="b")], [exp("c")])
    assert ass["by_scenario"] == {"a": "violated", "b": "holds", "c": "unchecked"}


def test_design_only_keeps_the_design_verdicts_of_unjudged_scenarios_apart():
    it = {**item("assumption"), "structural": {"a": {"verdict": "holds"}, "u1": {"verdict": "holds"},
                                              "u2": {"verdict": "violated"}, "u3": {"verdict": "not_evaluated"},
                                              "u4": {"verdict": "assumed"}}}
    r = roll(it, [rec("X", "assumption", "structural", "spec", scenario="a")], [exp("a", "spec", "structural")])
    assert r["by_scenario"] == {"a": "holds"}
    # every design verdict is either in by_scenario or in design_only, never both, never dropped
    assert r["design_only"] == {"u1": "holds", "u2": "violated"}
    assert not set(r["design_only"]) & set(r["by_scenario"])
    assert roll(item(), [rec("X")], [exp()])["design_only"] == {}


# -- toy runs: nothing simulated counts as evidence (7.7) --------------------------------------

def test_a_toy_simulation_does_not_count_but_previews():
    toy = rec("X", profile="toy")
    r = roll(item(), [toy], [exp()], evidential=False)
    assert r["state"] == "not_run" and r["preview_state"] == "confirmed" and r["counts"] == {}
    full = roll(item(), [rec("X", profile="full")], [exp()], evidential=True)
    assert full["state"] == "confirmed" and full["preview_state"] is None


def test_symbolic_exact_self_and_structural_results_count_in_a_toy_run():
    for r in (rec("X", method="symbolic", scenario="pm"), rec("X", method="pedigree", scenario="ped"),
              rec("X", method="self", profile="toy"), rec("X", verdict="by_construction", profile="toy")):
        out = roll(item(), [r], [exp(r["scenario"], r["method"])], evidential=False)
        assert out["state"] == "confirmed", r
    a = roll(item("assumption"), [rec("X", "assumption", "structural", "spec", profile="toy")],
             [exp(method="spec", check="structural")], evidential=False)
    assert a["state"] == "as_expected"


def test_a_toy_discrepancy_is_only_a_preview():
    r = roll(item(), [rec("X", verdict="violated", diagnosis="discrepancy", profile="toy")], [exp()], evidential=False)
    assert r["state"] == "not_run" and r["preview_state"] == "discrepancy"


# -- staleness by item digest (8.3) -------------------------------------------------------------

def test_currency_of_a_record():
    assert currency(rec("X", provenance={"item_digest": "d"}), "d", "p") == "current"
    assert currency(rec("X", provenance={"item_digest": "old"}), "d", "p") == "stale"
    assert currency(rec("X", provenance={}), "d", "p") == "unknown"
    assert currency(rec("X", provenance={"plan_digest": "p"}), "d", "p") == "current"
    assert currency(rec("X", provenance={"plan_digest": "q"}), "d", "p") == "unknown"
    assert currency(rec("X"), "d", "p") == "unknown"


def test_a_stale_record_is_left_out_and_flagged():
    stale = rec("X", provenance={"item_digest": "old"})
    r = roll(item(), [stale], [exp()])
    assert r["stale"] is True and r["state"] == "not_run" and r["counts"] == {} and r["by_scenario"] == {"rm": "not_run"}
    # one current, one stale: the current one decides, the item is still marked
    now = rec("X", scenario="rm2", provenance={"item_digest": "d"})
    r = roll(item(), [stale, now], [exp("rm2")])
    assert r["stale"] is True and r["state"] == "confirmed"


def test_records_without_a_digest_count_and_make_the_item_unknown():
    r = roll(item(), [rec("X")], [exp()])
    assert r["stale"] == "unknown" and r["state"] == "confirmed"
    assert roll(item(), [rec("X", provenance={"item_digest": "d"})], [exp()])["stale"] is False
    assert roll(item(), [], [exp()])["stale"] is False
    assert roll(item(), [rec("X", provenance={"plan_digest": "p"})], [exp()])["stale"] is False


def test_item_digest_ignores_offsets_and_sees_content():
    base = {"kind": "claim", "label": "c", "position": 10, "scope_as_of": 5, "anchor": {"kind": "label", "value": "c", "pos": 10},
            "start": 3, "ends": {"kind": "revoked_at", "anchor": {"kind": "quote", "value": "q", "pos": 99}, "position": 99},
            "partial_ends": [{"anchor": {"kind": "quote", "value": "q2", "pos": 7}, "position": 7, "pairs": ["mates"]}],
            "lhs": {"type": "sym", "name": "a"}, "rhs": {"type": "num", "value": 1}, "quote": "text"}
    moved = copy.deepcopy(base)
    moved.update(position=1010, scope_as_of=1005, start=1003)
    moved["anchor"]["pos"] = 1010
    moved["ends"]["anchor"]["pos"] = 1099
    moved["ends"]["position"] = 1099
    moved["partial_ends"][0].update(position=1007)
    moved["partial_ends"][0]["anchor"]["pos"] = 1007
    assert item_digest(moved) == item_digest(base)
    for change in (lambda d: d.update(quote="other text"), lambda d: d["rhs"].update(value=2),
                   lambda d: d["partial_ends"][0].update(pairs=["siblings"]),
                   lambda d: d["anchor"].update(value="d")):
        edited = copy.deepcopy(base)
        change(edited)
        assert item_digest(edited) != item_digest(base)


# -- the slice end to end -----------------------------------------------------------------------

def test_the_judge_writes_item_and_plan_digests_into_every_record(slice_run):
    out, plan, results = slice_run
    recs = records_of(results)
    assert recs
    digests = {(it["kind"], it["label"]): item_digest(it) for it in plan["items"]}
    for r in recs:
        prov = r["provenance"]
        assert prov["item_digest"] == digests[(r["subject"]["type"], r["subject"]["id"])]
        assert prov["plan_digest"] == plan_digest(plan)


def test_the_report_writes_the_bundle_beside_the_others(slice_run):
    out, plan, results = slice_run
    assert {p.name for p in (out / "report").iterdir()} == {"index.html", "report.md", "results.json", "reader.json"}
    b = json.loads((out / "report" / "reader.json").read_text())
    assert b["schema"] == BUNDLE_SCHEMA == "psgs.reader_bundle/1"


def test_a_stored_toy_run_gives_a_valid_bundle_and_identical_bytes_when_built_twice(slice_run, tmp_path):
    out, plan, results = slice_run
    recs = records_of(results)
    shuffled = copy.deepcopy(recs) + copy.deepcopy(recs[:2])
    random.Random(2).shuffle(shuffled)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    b.write_text("\n".join(json.dumps(r) for r in shuffled) + "\n")
    write_report(plan, [a], tmp_path / "r1")
    write_report(plan, [b], tmp_path / "r2")
    write_report(plan, [a], tmp_path / "r3")
    one = (tmp_path / "r1" / "reader.json").read_bytes()
    assert one == (tmp_path / "r2" / "reader.json").read_bytes() == (tmp_path / "r3" / "reader.json").read_bytes()
    assert (out / "report" / "reader.json").read_bytes() == one
    bundle = json.loads(one)
    assert validate(bundle, SCHEMA) == []
    assert bundle["run"]["profiles"] == ["toy"] and bundle["run"]["evidential"] is False
    assert bundle["run"]["plan_digest"] == plan_digest(plan) and bundle["run"]["expected_from"] == "engine"
    assert bundle["document"]["digest"] == plan["document"]["digest"]
    assert [i["label"] for i in bundle["items"]] == [it["label"] for it in plan["items"]]
    assert [i["order"] for i in bundle["items"]] == list(range(len(plan["items"])))
    claim = next(i for i in bundle["items"] if i["label"] == "eq:rhog-t")
    assert claim["anchor"]["kind"] in ("label", "quote") and "pos" not in claim["anchor"]
    assert claim["measured_as"] and set(claim["measured_as"]) == {"lhs", "rhs"}
    assert claim["rollup"]["stale"] is False and claim["records"]
    assert all("in_force" not in r and "figure" not in r for i in bundle["items"] for r in i["records"])
    assert any(r.get("svg", "").startswith("<svg") for r in claim["records"])
    # a toy simulation shows only as a preview
    assert claim["rollup"]["state"] == "not_run" and claim["rollup"]["preview_state"] in ("confirmed", "partly", "inconclusive", "discrepancy")
    nd = next(i for i in bundle["items"] if i["label"] == "Random-mating")
    assert nd["scope"]["start"]["kind"] == "box" and nd["scope"]["ends"]["kind"]
    assert nd["structural"] and nd["rollup"]["state"] in ("as_expected", "not_run")


def test_the_schema_rejects_what_it_should(slice_run):
    out, plan, results = slice_run
    good = json.loads((out / "report" / "reader.json").read_text())
    assert validate(good, SCHEMA) == []
    for mutate in (lambda b: b.pop("run"), lambda b: b.update(schema="psgs.reader_bundle/2"),
                   lambda b: b["items"][0].update(digest="short"),
                   lambda b: b["items"][-1]["rollup"].update(state="maybe"),
                   lambda b: b["items"][-1]["rollup"].update(stale="yes"),
                   lambda b: b["items"][-1]["records"].append({"schema": "psgs.check_result/1", "subject": {"type": "claim", "id": "x"},
                                                              "check": "derived", "method": "self", "verdict": "holds",
                                                              "figure": {}}),
                   lambda b: b["items"][0].update(anchor={"kind": "page", "value": "x", "near": None})):
        bad = copy.deepcopy(good)
        mutate(bad)
        assert validate(bad, SCHEMA), mutate


# -- a bundle from a plan alone, and mixed states ----------------------------------------------

def mixed_plan(slice_plan):
    """The slice's plan with a definition, a todo claim and assumption, a skipped claim, and claims
    on an exact and a symbolic scenario added."""
    plan = copy.deepcopy(slice_plan)
    claim = next(i for i in plan["items"] if i["kind"] == "claim")
    last = max(i["position"] for i in plan["items"])
    plan["scenarios"]["ped"] = {"kind": "pedigree", "spec": {"schema": "psgs.pedigree/1", "individuals": []},
                                "description": "an exact scenario"}
    plan["scenarios"]["pm"] = {"kind": "path_model", "spec": {"schema": "pathmgr.path_model/1"},
                               "description": "a path model"}
    extra = [
        {**copy.deepcopy(claim), "label": "c-todo", "status": "todo", "reason": "not yet", "position": last + 1,
         "anchor": {"kind": "label", "value": "c-todo", "pos": last + 1}},
        {**copy.deepcopy(claim), "label": "c-skip", "status": "skip", "reason": "prose", "position": last + 2,
         "anchor": {"kind": "label", "value": "c-skip", "pos": last + 2}},
        {**copy.deepcopy(claim), "label": "c-exact", "methods": ["pedigree", "symbolic"],
         "scenarios": ["ped", "pm"], "position": last + 3, "anchor": {"kind": "label", "value": "c-exact", "pos": last + 3}},
        {"kind": "definition", "label": "def-1", "status": "active", "position": last + 4, "section": "1", "quote": "x := y",
         "anchor": {"kind": "label", "value": "def-1", "pos": last + 4}, "reason": None, "scope_as_of": None, "in_force": []},
    ]
    plan["items"].extend(extra)
    return plan


def test_scope_anchors_may_be_section_ends(slice_run):
    out, plan, results = slice_run
    mixed = copy.deepcopy(plan)
    a = next(i for i in mixed["items"] if i["kind"] == "assumption")
    a["ends"] = {"kind": "until", "anchor": {"kind": "section_end", "value": "sec:am", "pos": 900}, "position": 900}
    a["partial_ends"] = [{"kind": "revoked_at", "anchor": {"kind": "quote", "value": "q", "pos": 800}, "pairs": ["mates"],
                          "when": {"breaks": "revokes"}, "position": 800}]
    bundle = bundle_of(mixed, [])
    got = next(i for i in bundle["items"] if i["label"] == a["label"])["scope"]
    assert got["ends"] == {"kind": "until", "at": {"kind": "section_end", "value": "sec:am", "near": None}, "by": None}
    assert got["partial_ends"][0]["at"]["value"] == "q" and "pos" not in json.dumps(got)
    assert validate(bundle, SCHEMA) == []


def test_a_bundle_from_a_plan_alone_has_every_active_item_not_run(slice_run):
    out, plan, results = slice_run
    mixed = mixed_plan(plan)
    bundle = bundle_of(mixed, [])
    assert validate(bundle, SCHEMA) == []
    assert bundle["run"]["records"] == 0 and bundle["run"]["profiles"] == [] and bundle["run"]["evidential"] is True
    by_label = {i["label"]: i for i in bundle["items"]}
    for i in bundle["items"]:
        r = i["rollup"]
        if i["kind"] == "definition":
            assert r["state"] == "definition"
        elif i["status"] == "active":
            assert r["state"] == "not_run" and r["preview_state"] is None and r["stale"] is False, i["label"]
            assert i["records"] == []
    assert by_label["c-todo"]["rollup"]["state"] == "not_checkable"
    assert by_label["c-skip"]["rollup"]["state"] == "skipped"
    # what a complete run would hold, from the plan: simulation and self from the engine, exact and symbolic by rule
    assert {(e["scenario"], e["method"]) for e in by_label["c-exact"]["expected"]} == {("ped", "pedigree"), ("pm", "symbolic")}
    assert by_label["eq:rhog-t"]["expected"]
    assert any(e["check"] == "structural" for i in bundle["items"] if i["kind"] == "assumption" for e in i["expected"])
    assert by_label["c-exact"]["rollup"]["by_scenario"] == {"ped": "not_run", "pm": "not_run"}


def test_an_empty_record_set_on_the_slice_plan(slice_run):
    out, plan, results = slice_run
    bundle = bundle_of(plan, [])
    assert {i["rollup"]["state"] for i in bundle["items"]} == {"not_run"}
    assert bundle["summary"]["states"] == {"not_run": len(plan["items"])}


def test_a_full_run_confirms_and_a_changed_statement_makes_records_stale(slice_run):
    out, plan, results = slice_run
    recs = records_of(results)
    for r in recs:                      # a full-profile run: every simulation result is evidence
        r["profile"] = "full" if r.get("profile") else r.get("profile")
    bundle = bundle_of(plan, recs)
    assert bundle["run"]["profiles"] == ["full"] and bundle["run"]["evidential"] is True
    claim = next(i for i in bundle["items"] if i["label"] == "eq:rhog-t")
    assert claim["rollup"]["preview_state"] is None and claim["rollup"]["state"] != "not_run"
    # edit the statement: the plan's item changes, the stored records now judged the old item
    edited = copy.deepcopy(plan)
    next(i for i in edited["items"] if i["label"] == "eq:rhog-t")["rhs"] = {"type": "num", "value": 7}
    stale = bundle_of(edited, recs)
    c2 = next(i for i in stale["items"] if i["label"] == "eq:rhog-t")
    assert c2["digest"] != claim["digest"] and c2["rollup"]["stale"] is True
    assert c2["rollup"]["state"] == "not_run" and c2["rollup"]["counts"] == {}
    others = [i for i in stale["items"] if i["label"] != "eq:rhog-t"]
    assert all(i["rollup"]["stale"] is False for i in others)


def test_a_hand_made_plan_the_engine_cannot_read_still_gets_a_bundle(slice_run):
    out, plan, results = slice_run
    hand = copy.deepcopy(plan)
    for sc in hand["scenarios"].values():
        sc["profiles"] = {}                 # the engine cannot complete a scenario with no profile
    bundle = bundle_of(hand, [])
    assert bundle["run"]["expected_from"] == "plan"
    assert validate(bundle, SCHEMA) == []


def test_symbolic_and_exact_records_get_no_figure_and_unknown_fields_pass_through(slice_run):
    out, plan, results = slice_run
    recs = [rec("eq:rhog-t", method="symbolic", scenario="pm", future_field={"a": 1}, lhs="inf", band="nan",
                provenance={"tool": "pathMgr 0.1"})]
    bundle = bundle_of(mixed_plan(plan), recs)
    r = next(i for i in bundle["items"] if i["label"] == "eq:rhog-t")["records"][0]
    assert r["future_field"] == {"a": 1} and "svg" not in r
    assert validate(bundle, SCHEMA) == []


# -- figures and tables kept small --------------------------------------------------------------

def test_a_large_scatter_is_thinned_and_says_so():
    n = 2400
    data = {"dims": ["k"], "labels": list(range(n)), "lhs": [i / n for i in range(n)], "rhs": [i / n + 0.01 for i in range(n)]}
    record = rec("X", figure={"kind": "scatter", "data": data},
                 table=[{"coefficient": "slope", "value": 0.97}] + [{"label": i} for i in range(300)])
    out = trim_record(record)
    assert out["svg"].count("<circle") == MAX_POINTS and out["svg_points"] == {"shown": MAX_POINTS, "total": n}
    assert "slope 0.97" in out["svg"] and "figure" not in out
    assert len(out["table"]) == TABLE_ROWS and out["rows_total"] == 301
    small = trim_record(rec("X", figure={"kind": "scatter", "data": {"labels": [0, 1, 2], "lhs": [1, 2, 3], "rhs": [1, 2, 3.1]}},
                            table=[{"a": 1}]))
    assert small["svg"].count("<circle") == 3 and small["svg_points"] is None
    assert "rows_total" not in small and small["table"] == [{"a": 1}]


def test_forest_and_series_are_thinned_in_step():
    n = 1000
    data = {"labels": list(range(n)), "deviation": [0.01] * n, "se": [0.001] * n, "band": [0.05] * n,
            "confidence_z": 3, "verdict": ["holds"] * n}
    svg = figure_svg({"kind": "forest", "data": data}, max_points=100)
    assert svg.count("<circle") == 100
    assert trim_record(rec("X", figure={"kind": "forest", "data": data}))["svg_points"] == {"shown": MAX_POINTS, "total": n}


def test_a_scatter_without_numbers_draws_nothing():
    assert figure_svg({"kind": "scatter", "data": {"labels": [0], "lhs": ["nan"], "rhs": [None]}}) == ""


def test_non_finite_numbers_become_strings(slice_run):
    out, plan, results = slice_run
    r = rec("eq:rhog-t", deviation=float("nan"), se=float("inf"))
    text = build_report(plan, [r])["reader.json"]
    assert "NaN" not in text and "Infinity" not in text
    got = json.loads(text)["items"][-1]["records"][0]
    assert got["deviation"] == "nan" and got["se"] == "inf"


def test_the_report_page_draws_scatter_figures_too(slice_run):
    out, plan, results = slice_run
    data = {"labels": [0, 1, 2], "lhs": [1.0, 2.0, 3.0], "rhs": [1.1, 1.9, 3.0]}
    r = rec("eq:rhog-t", figure={"kind": "scatter", "data": data}, table=[{"coefficient": "slope", "value": 0.98}])
    html = build_report(plan, [r])["index.html"]
    assert 'class="ident"' in html and "slope 0.98" in html


def test_the_cli_writes_reader_json(slice_run, tmp_path):
    out, plan, results = slice_run
    code = cli.main(["check", "report", str(out / "plan.json"), str(results), "-o", str(tmp_path / "o")])
    assert code == 0
    assert json.loads((tmp_path / "o" / "reader.json").read_text())["schema"] == BUNDLE_SCHEMA


def test_a_scatter_has_axis_titles_and_five_ticks_per_axis():
    svg = figure_svg({"kind": "scatter", "data": {"labels": [0, 1, 2], "lhs": [1, 2, 3], "rhs": [1, 2, 3.1]}})
    assert ">predicted</text>" in svg and ">measured</text>" in svg
    assert svg.count('class="tk"') >= 12          # 2 titles, 5 ticks per axis (and the slope note)


def test_scenario_titles_are_the_translations_own_or_derived():
    from popstatgensim.checks.report.bundle import scenario_title

    assert scenario_title("rm", {"title": "Random mating"}) == "Random mating"
    assert scenario_title("am_from_rm", {}) == "Am from rm"
    assert scenario_title("fig-step-sib", {"title": "  "}) == "Fig step sib"


def test_the_bundle_carries_a_title_per_scenario(slice_run):
    _, plan, results = slice_run
    b = bundle_of(plan, records_of(results))
    assert all(isinstance(s["title"], str) and s["title"] for s in b["scenarios"].values())
    assert validate(b, SCHEMA) == []


def test_a_sweep_title_does_not_change_the_item_digest():
    item = {"kind": "assumption", "label": "Large-Ne", "position": 5,
            "checks": {"sensitivity": {"parameter": {"population.founders.n": [25, 50]}, "driver": "1/(2*N_e)"}}}
    titled = json.loads(json.dumps(item))
    titled["checks"]["sensitivity"]["title"] = "Founder count"
    assert item_digest(titled) == item_digest(item)
    titled["checks"]["sensitivity"]["driver"] = "1/N_e"                       # a real change still shows
    assert item_digest(titled) != item_digest(item)
    several = {**item, "checks": {"sensitivity": [dict(item["checks"]["sensitivity"], title="A"),
                                                  dict(item["checks"]["sensitivity"], title="B")]}}
    assert item_digest(several) == item_digest({**item, "checks": {"sensitivity": [item["checks"]["sensitivity"]] * 2}})
