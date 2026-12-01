"""The vertical slice (design section 10): the structural check ``Random-mating``, the claim
``eq:rhog-t`` and the sweep ``Large-Ne`` justifying ``Random-mates-unrelated``, through the local
executor to judged records, by the command line. Every test runs twice: from the hand-written plan
(fixtures/slice_plan.json) and from the plan that ``check compile`` writes for the same slice as a
translation (fixtures/slice/: slice.tex and its translation). Re-judging the stored records with a
wrong right side flips the verdicts (D-0022)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from popstatgensim import cli
from popstatgensim.checks import engine as E

FIXTURES = Path(__file__).parent / "fixtures"
HAND = FIXTURES / "slice_plan.json"


@pytest.fixture(scope="module", params=["hand_written", "compiled"])
def FIXTURE(request, tmp_path_factory):
    """The path of the slice's plan: written by hand, or compiled from the translation."""
    if request.param == "hand_written":
        return HAND
    pytest.importorskip("yaml")
    from popstatgensim.checks.translation import compile_directory

    path = tmp_path_factory.mktemp("compiled") / "plan.json"
    plan = compile_directory(FIXTURES / "slice" / "translation", None, "test")
    path.write_text(json.dumps(plan))
    return path


@pytest.fixture(scope="module")
def slice_run(FIXTURE, tmp_path_factory):
    out = tmp_path_factory.mktemp("slice")
    code = cli.main(["check", "run", str(FIXTURE), "--profile", "toy", "--out", str(out / "run")])
    results = [json.loads(x) for x in (out / "run" / "results.jsonl").read_text().splitlines()]
    return out, code, results


def find(results, sid, check, scenario):
    hits = [r for r in results if r["subject"]["id"] == sid and r["check"] == check
            and r["scenario"] == scenario]
    assert len(hits) == 1, (sid, check, scenario, hits)
    return hits[0]


def test_the_slice_runs_and_writes_its_files(slice_run):
    out, code, results = slice_run
    run = out / "run"
    for name in ("requirements.json", "measurements.jsonl", "results.jsonl"):
        assert (run / name).exists()
    assert not (run / "errors.jsonl").exists()               # error lines go beside the records
    lines = [json.loads(x) for x in (run / "measurements.jsonl").read_text().splitlines()]
    assert lines and all(x["schema"] == "psgs.measurement/1" for x in lines)    # none unserved
    assert code == 0
    assert all(r["schema"] == "psgs.check_result/1" for r in results)


def test_structural_random_mating(slice_run):
    r = find(slice_run[2], "Random-mating", "structural", "rm")
    assert r["verdict"] == "holds" and r["method"] == "spec"
    assert find(slice_run[2], "Primary-AM", "structural", "am_from_rm")["verdict"] == "holds"


def test_claim_rhog(slice_run):
    # The verdict (and the counts pinned in test_report.py) are seed-specific regression values of
    # the machinery at toy size with project seeds 9 and 10 in the fixtures, not statements about
    # the claim: another seed can make a 3-replicate toy run violated by chance.
    r = find(slice_run[2], "eq:rhog-t", "derived", "am_from_rm")
    assert r["verdict"] in ("holds", "inconclusive")
    # the table shows document time (t = 0 is the first assortatively mated generation, generation
    # 2 here: generation_origin {phase: 1}); the absolute generation stays in the row
    assert [row["label"] for row in r["table"]] == [0, 1, 2]
    assert [row["generation"] for row in r["table"]] == [2, 3, 4]
    assert r["figure"]["data"]["labels"] == [0, 1, 2]
    assert len(r["band"]) == 3 and r["tolerance"] == {"rel": 0.02}
    assert all(row["nominal"] == {"rho_y": 0.5} for row in r["table"])   # bound to psgs and spec
    assert r["rests_on"] == {"Primary-AM": "holds"}
    # the toy profile runs 8 replicates (design 4.3: with 3 the Student quantile is 19 and nothing
    # short of an enormous deviation is conclusive); the interval is d +- q s with q on 7 df at
    # the Bonferroni-adjusted confidence (3 labels), the adjustment first and the quantile after
    assert r["replicates"] == 8 and r["figure"]["kind"] == "series"
    assert r["df"] == 7 and abs(r["quantile"] - 5.507) < 1e-3
    assert abs(r["confidence_z"] - 3.3200752) < 1e-6       # z = 3 widened for the 3 labels (Bonferroni)
    assert all(row["df"] == 7 and row["se_within"] is not None for row in r["table"])
    assert "single_replicate" not in r["flags"]
    if r["verdict"] == "inconclusive":
        assert any("replicates would resolve it" in m for m in r["messages"])


def test_sweep_large_ne(slice_run):
    r = find(slice_run[2], "Large-Ne", "sensitivity", "rm")
    assert r["verdict"] == "holds"
    assert r["sweep"]["own"] == 400
    (curve,) = r["sweep"]["targets"]
    assert curve["id"] == "Random-mates-unrelated.derived[0]" and curve["own_verdict"] == "holds"
    assert curve["trips_between"] is not None and curve["trips_between"][0] > curve["trips_between"][1]
    assert curve["margin"] > 1
    by_value = {p["value"]: p["driver"] for p in curve["curve"]}
    a, b = curve["trips_between"]                       # the driver at the crossing lies between
    lo, hi = sorted((by_value[a], by_value[b]))
    assert lo * (1 - 1e-9) <= curve["trips_at_driver"] <= hi * (1 + 1e-9)       # floating-point slack
    drivers = [p["driver"] for p in sorted(curve["curve"], key=lambda p: p["value"])]
    assert all(d is not None and d > 0 for d in drivers)          # 1/(2 N_e), measured
    assert drivers == sorted(drivers, reverse=True)
    assert find(slice_run[2], "Random-mates-unrelated", "derived", "rm")["verdict"] == "holds"


def rejudge(slice_run, plan, tmp_path):
    out = slice_run[0] / "run"
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    res = tmp_path / "results.jsonl"
    code = cli.main(["check", "judge", str(p), "--requirements", str(out / "requirements.json"),
                     "--measurements", str(out / "measurements.jsonl"), "-o", str(res)])
    return code, [json.loads(x) for x in res.read_text().splitlines()]


def test_check_judge_reproduces_check_run(slice_run, FIXTURE, tmp_path):
    code, results = rejudge(slice_run, json.loads(FIXTURE.read_text()), tmp_path)
    assert code == slice_run[1]
    strip = lambda rs: [{k: v for k, v in r.items() if k != "provenance"} for r in rs]
    assert strip(results) == strip(slice_run[2])


def test_wrong_right_sides_flip_the_slice(slice_run, FIXTURE, tmp_path):
    plan = json.loads(FIXTURE.read_text())
    items = {it["label"]: it for it in plan["items"]}
    items["eq:rhog-t"]["rhs"] = {"type": "sym", "name": "rho_y"}         # drops V_A / V_Y
    items["Random-mates-unrelated"]["checks"]["derived"][0]["rhs"] = {"expr": "0.2"}
    code, results = rejudge(slice_run, plan, tmp_path)
    r = find(results, "eq:rhog-t", "derived", "am_from_rm")
    assert r["verdict"] == "violated" and r["diagnosis"] == "discrepancy"
    assert find(results, "Random-mates-unrelated", "derived", "rm")["verdict"] == "violated"
    assert find(results, "Large-Ne", "sensitivity", "rm")["verdict"] == "violated"
    assert code == 1


def test_check_plan_lists_the_studies(FIXTURE, tmp_path):
    out = tmp_path / "req.json"
    assert cli.main(["check", "plan", str(FIXTURE), "-o", str(out)]) == 0
    req = json.loads(out.read_text())
    studies, profile = E.requirements_from_dict(req)
    assert profile == "toy" and req["plan"] == E.Engine(json.loads(FIXTURE.read_text())).plan_digest
    assert all(len(s.digest) == 64 for s in studies)           # the full sha256 of the complete spec
    roles = [r for s in studies for r in s.roles]
    main = [r for r in roles if r.sweep is None]
    assert sorted({r.scenario for r in main}) == ["am_from_rm", "rm"]
    sweep = [(s, r) for s in studies for r in s.roles if r.sweep is not None]
    assert len(sweep) == 6 * 8              # 6 values times the sweep's 8 replicates
    assert {r.sweep["check"] for _, r in sweep} == {"Large-Ne.sensitivity"}
    assert sorted({s.spec["population"]["founders"]["n"] for s, _ in sweep}) == [25, 50, 100, 200, 400, 800]
    assert sorted({r.sweep["value"] for _, r in sweep}) == [25, 50, 100, 200, 400, 800]


def test_the_engine_reads_the_compiled_plans_policy_and_conventions(FIXTURE):
    from popstatgensim.checks.core.plan import DEFAULT_CONVENTIONS, DEFAULT_TOLERANCE

    plan = json.loads(FIXTURE.read_text())
    eng = E.Engine(plan)
    assert eng.policy["zero"] == DEFAULT_TOLERANCE["zero"] and eng.policy["z"] == 3.0
    assert eng.conventions["breaks"] == plan["conventions"].get("breaks", DEFAULT_CONVENTIONS["breaks"])
    assert eng.origin("am_from_rm") == 2 and eng.origin("rm") == 0       # generation_origin {phase: 1}


# -- read_sheet and the YAML 1.2 booleans ------------------------------------------------------------

def test_read_sheet_reads_on_and_off_as_keys_and_strings_not_booleans(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "sheet.yaml"
    path.write_text("population:\n  schedule:\n    - generations: 2\n"
                    "      mating: {assortment: {on: y, r: 0.4}}\n  flags: {on: yes, off: no, ok: true}\n")
    sheet = cli.read_sheet(str(path))
    assert sheet["population"]["schedule"][0]["mating"]["assortment"] == {"on": "y", "r": 0.4}
    assert sheet["population"]["flags"] == {"on": "yes", "off": "no", "ok": True}
    (tmp_path / "s.json").write_text('{"a": 1}')
    assert cli.read_sheet(str(tmp_path / "s.json")) == {"a": 1}


# -- error lines beside the records (ruling 3) -----------------------------------------------------

def test_check_judge_takes_error_lines_from_the_measurements_file(slice_run, FIXTURE, tmp_path):
    out = slice_run[0] / "run"
    lines = [json.loads(x) for x in (out / "measurements.jsonl").read_text().splitlines()]
    claim_study = {s["digest"] for s in json.loads((out / "requirements.json").read_text())["studies"]
                   if any(r["scenario"] == "am_from_rm" and r["sweep"] is None for r in s["roles"])}
    victim = next(x for x in lines if x["provenance"]["study"] in claim_study
                  and x["quantity"]["stat"] == "var")

    def judge(extra):
        kept = [x for x in lines if not (x["provenance"]["study"] == victim["provenance"]["study"]
                                         and x["id"] == victim["id"])]
        f = tmp_path / "m.jsonl"
        f.write_text("\n".join(json.dumps(x) for x in [*kept, *extra]) + "\n")
        res = tmp_path / "r.jsonl"
        cli.main(["check", "judge", str(FIXTURE), "--requirements", str(out / "requirements.json"),
                  "--measurements", str(f), "-o", str(res)])
        return find([json.loads(x) for x in res.read_text().splitlines()], "eq:rhog-t", "derived",
                    "am_from_rm")

    r = judge([])
    assert r["verdict"] == "not_run" and "neither a measurement nor an error" in r["messages"][0]
    err = {"schema": "psgs.measurement_error/1", "study": victim["provenance"]["study"],
           "id": victim["id"], "error": "the population kept no values"}
    r = judge([err])
    assert r["verdict"] == "error" and "the population kept no values" in r["messages"][0]


# -- how a claim lowers is public: Engine.lowered and `check plan --show-requests` -------------------

def test_engine_lowered_lists_the_requests_of_a_claim():
    eng = E.Engine(json.loads(HAND.read_text()), "toy")
    (entry,) = eng.lowered("eq:rhog-t")
    assert entry["scenario"] == "am_from_rm" and entry["problem"] is None
    texts = [r["text"] for r in entry["requests"]]
    assert "corr(g[i], g[j]; pairs=mates)" in texts
    r = entry["requests"][0]
    assert set(r) == {"id", "text", "request", "on"} and r["request"]["stat"]
    assert [x["claim"] for x in eng.lowered()] == ["eq:rhog-t"]
    with pytest.raises(E.EngineError, match="no simulation claim"):
        eng.lowered("eq:nope")
    # the ids are those the requirements measure
    ids = {m["id"] for st in eng.requirements() for m in st.spec["measurements"]}
    assert {x["id"] for x in entry["requests"]} <= ids


def test_check_plan_show_requests(capsys):
    assert cli.main(["check", "plan", str(HAND), "--profile", "toy", "--show-requests"]) == 0
    out = capsys.readouterr().out
    assert "eq:rhog-t [am_from_rm" in out and "corr(g[i], g[j]; pairs=mates)" in out
    assert cli.main(["check", "plan", str(HAND), "--show-requests", "eq:rhog-t"]) == 0
    assert capsys.readouterr().out.startswith("eq:rhog-t")
    assert cli.main(["check", "plan", str(HAND), "--show-requests", "eq:nope"]) == 2
