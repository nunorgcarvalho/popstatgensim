"""`SimmgrExecutor`: requirements to a simmgr sheet, simmgr's exported rows back to records.

The end-to-end test here runs the vertical slice's studies through the protocol driver (the nodes
of `integration.simmgr`, no simmgr and no Slurm), writes the records as ``simmgr export-results``
rows, and judges them with ``check judge``: the verdicts must be those of ``check run`` with the
local executor. The run through simmgr itself is the end-to-end test of task S7.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from helpers.protocol_driver import Driver

from popstatgensim import cli
from popstatgensim.checks import engine as E
from popstatgensim.checks.core.records import Measurement
from popstatgensim.checks.executors import (LocalExecutor, SimmgrExecutor, SimmgrExecutorError,
                                            result_row, unwrap_result_row)
from popstatgensim.integration.simmgr import tool
from popstatgensim.study import complete, digest

HAND = Path(__file__).parents[1] / "checks" / "fixtures" / "slice_plan.json"


def _strip(rs):
    return [{k: v for k, v in r.items() if k != "provenance"} for r in rs]


@pytest.fixture(scope="module")
def slice_files(tmp_path_factory):
    out = tmp_path_factory.mktemp("slice_simmgr")
    assert cli.main(["check", "plan", str(HAND), "-o", str(out / "requirements.json")]) == 0
    return out, json.loads((out / "requirements.json").read_text())


def _rows_from_driver(req, root):
    """What simmgr would export for the requirements: one row per record of every measure and
    estimate node of every study."""
    d = Driver(tool, root)
    rows = []
    for s in req["studies"]:
        c = tool.complete(s["spec"])
        assert digest(c) == s["digest"]
        ids = d.run(c)
        for local, nid in ids.items():
            if d.kind_of[nid] in ("measure", "estimate"):
                for rec in d.load(d.artifact(nid)):
                    rows.append(result_row(rec, study=s["digest"], node=nid,
                                           node_kind=d.kind_of[nid]))
    return rows


def test_the_sheet_has_one_set_per_study_digest_and_keeps_the_roles(slice_files):
    _, req = slice_files
    sheet = SimmgrExecutor.sheet(req)
    assert sheet["schema"] == "simmgr.sheet/1" and sheet["tool"].endswith("simmgr:tool")
    assert [s["name"] for s in sheet["sets"]] == [s["digest"] for s in req["studies"]]
    assert sheet["base"] == req["studies"][0]["spec"]
    for st, s in zip(sheet["sets"], req["studies"]):
        assert st["override"] == {k: s["spec"][k] for k in ("population", "draws", "redraw", "cohorts", "records",
                                                            "measurements")}
        assert all(r["scenario"] in st["description"] for r in s["roles"])
    assert any("sweep" in st["description"] for st in sheet["sets"])
    assert sheet["name"].startswith("psgs-check-")


def test_a_sheet_that_cannot_be_written_says_why(slice_files, tmp_path):
    _, req = slice_files
    with pytest.raises(SimmgrExecutorError, match="no studies"):
        SimmgrExecutor.sheet({"studies": []})
    bad = json.loads(json.dumps(req))
    bad["studies"][0]["digest"] = "0" * 64
    with pytest.raises(SimmgrExecutorError, match="another digest"):
        SimmgrExecutor.sheet(bad)
    p = SimmgrExecutor.write_sheet(req, tmp_path / "sheet.json")
    assert json.loads(p.read_text())["sets"][0]["name"] == req["studies"][0]["digest"]


def test_result_rows_have_simmgrs_fields_and_unwrap_to_the_record(slice_files):
    _, req = slice_files
    s = req["studies"][0]
    rec = {"schema": "psgs.measurement/1", "id": "x", "quantity": {"stat": "var", "args": ["y"]},
           "value": 1.0, "provenance": {"node": "ab" * 8}}
    row = result_row(rec, study=s["digest"])
    assert set(row) == {"schema", "sheet_id", "study_id", "collection_path", "axes", "replicates",
                        "node_id", "node_kind", "node_status", "local_names", "study_nodes",
                        "parents", "artifact", "record"}        # the fields of docs/results.md
    assert row["schema"] == "simmgr.result/1" and row["collection_path"] == s["digest"]
    assert row["record"] == rec and row["node_id"] == "ab" * 8
    out = unwrap_result_row(row)
    assert out["provenance"] == {"node": "ab" * 8, "study": s["digest"]}
    err = {"schema": "psgs.measurement_error/1", "id": "x", "error": "boom", "node": "ab" * 8}
    assert unwrap_result_row(result_row(err, study=s["digest"])) == {
        "schema": "psgs.measurement_error/1", "id": "x", "error": "boom", "study": s["digest"]}
    assert unwrap_result_row(rec) == rec                         # not a row: unchanged


def test_read_gives_records_and_errors_with_their_study(slice_files):
    _, req = slice_files
    s = req["studies"][0]
    rec = Measurement(id="x", quantity={"stat": "var", "args": ["y"]}, value=1.0).to_dict()
    err = {"schema": "psgs.measurement_error/1", "id": "z", "error": "boom"}
    res = SimmgrExecutor.read([result_row(rec, study=s["digest"]), result_row(err, study=s["digest"])])
    assert res.records[0].provenance["study"] == s["digest"]
    assert (res.errors[0].study, res.errors[0].id, res.errors[0].error) == (s["digest"], "z", "boom")
    with pytest.raises(SimmgrExecutorError, match="names no study"):
        SimmgrExecutor.read([rec])
    with pytest.raises(SimmgrExecutorError, match="two-phase"):
        SimmgrExecutor().run([s["spec"]])


@pytest.mark.slow
def test_the_slice_judged_from_node_artifacts_matches_the_local_run(slice_files, tmp_path):
    out, req = slice_files
    code = cli.main(["check", "run", str(HAND), "--out", str(out / "local")])
    rows = _rows_from_driver(req, tmp_path / "nodes")
    results_file = tmp_path / "results.jsonl"          # as `simmgr export-results` writes it
    results_file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # the executor reads it back as records, and they are the local executor's
    got = SimmgrExecutor(results_file).run([s["spec"] for s in req["studies"]])
    local = LocalExecutor().run([s["spec"] for s in req["studies"]])
    key = lambda m: (m.provenance["study"], m.id)
    assert sorted(map(key, got.records)) == sorted(map(key, local.records))
    mine = {key(m): m for m in got.records}
    for m in local.records:
        o = mine[key(m)]
        assert (o.value, o.se, o.quantity) == (m.value, m.se, m.quantity)
    assert len(got.errors) == len(local.errors)
    # and `check judge` takes the rows as they are
    res = tmp_path / "judged.jsonl"
    code2 = cli.main(["check", "judge", str(HAND), "--requirements", str(out / "requirements.json"),
                      "--measurements", str(results_file), "-o", str(res)])
    judged = [json.loads(x) for x in res.read_text().splitlines()]
    local_results = [json.loads(x) for x in (out / "local" / "results.jsonl").read_text().splitlines()]
    assert code2 == code and _strip(judged) == _strip(local_results)
