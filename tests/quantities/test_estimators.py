"""Estimators and records in the quantity registry: shared records, rows with truth, the study."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from helpers.populations import falconer_available

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.checks.core.records import Measurement
from popstatgensim.core.errors import SpecError
from popstatgensim.quantities.estimators import RecordStore, attach_records
from popstatgensim.quantities.context import QuantityContext
from popstatgensim.study import StudySpec, complete, run_study

needs_falconer = pytest.mark.skipif(not falconer_available(), reason="falconer not installed")

GREML_SNP = {"kind": "grm", "on": {"cohort": "sample"}, "args": {"component": "snp"}}


def sheet(records=None, measurements=None):
    return {
        "population": {
            "genome": {"kind": "uniform", "n_sites": 600, "n_chrom": 3, "morgans": 3.0},
            "founders": {"kind": "independent", "n": 300},
            "traits": {"traits": [{"name": "y", "components": [
                {"kind": "additive", "var": 0.5, "n_causal": 200}, {"kind": "noise", "var": 0.5}]}]},
            "seed": 5,
            "schedule": [{"generations": 2}],
        },
        "cohorts": {"latest": {"generations": [-1]}, "sample": {"from": "latest", "n": 250}},
        "records": {"grm_snp": copy.deepcopy(GREML_SNP)} if records is None else records,
        "measurements": [
            {"id": "greml", "quantity": "estimator.greml", "on": {"cohort": "sample"},
             "args": {"trait": "y", "grms": ["grm_snp"]}},
            {"id": "he", "quantity": "estimator.he", "on": {"cohort": "sample"},
             "args": {"trait": "y", "grms": ["grm_snp"]}},
        ] if measurements is None else measurements,
    }


@pytest.fixture(scope="module")
def study():
    return run_study(sheet())


# -- registry ----------------------------------------------------------------------------------

def test_estimators_are_heavy_registered_quantities():
    names = {"estimator.greml", "estimator.he", "estimator.ldsc_h2", "estimator.ldsc_rg",
             "estimator.prscs"}
    assert names <= set(Q.FUNCTIONS)
    for n in names:
        f = Q.FUNCTIONS[n]
        assert f.cost == "heavy" and f.rows and f.records
    assert Q.FUNCTIONS["estimator.greml"].records == ("grms",)
    assert Q.needs("estimator.he") == {"values", "genotypes"}
    assert Q.canonical("estimator.greml( )") == "estimator.greml"


# -- shared records and rows with truth -------------------------------------------------------------

@needs_falconer
def test_greml_and_he_share_one_grm_record(study):
    assert study.records.n_built["grm"] == 1
    rows = study.measurements
    assert {r.provenance["estimator"] for r in rows} == {"greml", "he"}
    greml_rec = {r.provenance["records"]["grms"][0]["digest"] for r in rows}
    assert len(greml_rec) == 1
    assert all(r.provenance["records"]["grms"][0]["name"] == "grm_snp" for r in rows)


@needs_falconer
def test_rows_carry_truth_beside_the_estimate(study):
    by_id = {r.id: r for r in study.measurements}
    for est in ("greml", "he"):
        r = by_id[f"{est}:h2[snp]"]
        assert isinstance(r, Measurement) and r.quantity["stat"] == f"estimator.{est}"
        assert r.on == {"cohort": "sample"} and r.n_units == 250
        assert r.provenance["param"] == "h2" and r.provenance["label"] == "snp"
        truth = r.provenance["truth"]
        sample = study.cohorts["sample"]
        T = sample.truth("y")
        assert truth == pytest.approx(T.var_A["y"] / T.var_y["y"])
        assert r.provenance["z"] == pytest.approx((r.value - truth) / r.se)
        assert abs(r.value - truth) < 0.3                  # a sane fit on 250 individuals
    assert by_id["greml:var_e"].provenance["truth"] is None   # never filled
    assert by_id["greml:var[snp]"].provenance["truth"] == pytest.approx(T.var_A["y"])


@needs_falconer
def test_rows_are_jsonl_serializable(study):
    lines = [json.dumps(r.to_dict()) for r in study.measurements]
    back = [Measurement.from_dict(json.loads(x)) for x in lines]
    assert [b.id for b in back] == [r.id for r in study.measurements]
    assert back[0].provenance["truth"] == study.measurements[0].provenance["truth"]


@needs_falconer
def test_two_names_one_spec_share_a_record_and_distinct_args_do_not():
    recs = {"a": GREML_SNP, "b": dict(GREML_SNP), "c": {**GREML_SNP, "args": {"alpha": 0.0}}}
    ms = [{"id": f"he_{k}", "quantity": "estimator.he", "on": {"cohort": "sample"},
           "args": {"trait": "y", "grms": [k]}} for k in recs]
    r = run_study(sheet(recs, ms))
    assert r.records.n_built["grm"] == 2
    ids = [m.provenance["records"]["grms"][0]["digest"] for m in r.measurements if m.provenance["param"] == "h2"
           and m.provenance["label"] == "snp"]
    assert ids[0] == ids[1] != ids[2]


@needs_falconer
def test_inline_records_work_without_a_study():
    pop = run_study(sheet(), measure=False).population
    c = pop.cohort(generations=[-1])
    inline = {"kind": "grm", "args": {"component": "snp"}}
    rows = Q.evaluate(pop, c, [{"id": "g", "quantity": "estimator.greml",
                                "args": {"trait": "y", "grms": [inline]}}])
    assert any(r.id == "g:h2[snp]" for r in rows)
    assert rows[0].provenance["records"]["grms"][0]["name"] is None


@needs_falconer
def test_a_store_serves_the_same_object_and_saves_records(tmp_path):
    r = run_study(sheet())
    paths = r.records.save(tmp_path / "rec")
    assert len(paths) == 1 and paths[0].endswith(".npz")
    out = r.write(tmp_path / "run", population=False)
    assert (out / "records").is_dir() and (out / "measurements.jsonl").exists()
    n = sum(1 for _ in open(out / "measurements.jsonl"))
    assert n == len(r.measurements)


# -- sumstats, LD Scores, LDSC ------------------------------------------------------------------

@needs_falconer
def test_ldsc_on_shared_sumstats_and_ld_records():
    s = sheet(
        {"ss": {"kind": "sumstats", "on": {"cohort": "sample"}, "args": {"trait": "y"}},
         "ld": {"kind": "ld_scores", "on": {"cohort": "sample"}, "args": {"window_cm": 1.0}}},
        [{"id": "ldsc", "quantity": "estimator.ldsc_h2", "on": {"cohort": "sample"},
          "args": {"sumstats": "ss", "ld": "ld", "intercept": 1.0}}])
    r = run_study(s)
    by_id = {m.id: m for m in r.measurements}
    assert "ldsc:h2" in by_id and r.records.n_built["sumstats"] == 1 and r.records.n_built["ld_scores"] == 1
    m = by_id["ldsc:h2"]
    assert m.provenance["truth"] is not None and set(m.provenance["records"]) == {"sumstats", "ld"}


@needs_falconer
def test_prscs_rows_are_its_shrinkage_parameters():
    s = sheet(
        {"ss": {"kind": "sumstats", "on": {"cohort": "sample"}, "args": {"trait": "y"}},
         "blocks": {"kind": "ld_blocks", "on": {"cohort": "sample"}, "args": {"block_cm": 1.0}}},
        [{"id": "prs", "quantity": "estimator.prscs", "on": {"cohort": "sample"},
          "args": {"sumstats": "ss", "ld_blocks": "blocks", "n_iter": 60, "n_burnin": 30}}])
    r = run_study(s)
    assert {m.provenance["param"] for m in r.measurements} >= {"phi"}
    assert r.records.n_built["ld_blocks"] == 1


# -- errors ----------------------------------------------------------------------------------

def test_spec_validation_of_records_and_estimators():
    bad = sheet()
    bad["records"]["grm_snp"]["on"]["cohort"] = "nowhere"
    with pytest.raises(SpecError, match="not a cohort"):
        complete(bad)
    bad = sheet({"x": {"kind": "gcta", "on": {"cohort": "sample"}}})
    with pytest.raises(SpecError, match="kind"):
        complete(bad)
    bad = sheet({"x": {"kind": "sumstats", "on": {"cohort": "sample"}}})
    with pytest.raises(SpecError, match="args.trait"):
        complete(bad)
    bad = sheet()
    bad["measurements"][0]["args"]["grms"] = ["missing"]
    with pytest.raises(SpecError, match="names the record 'missing'"):
        complete(bad)
    bad = sheet()
    bad["measurements"][0]["on"] = {"generation": "each"}
    with pytest.raises(SpecError, match="on a cohort"):
        complete(bad)


def test_complete_keeps_records_and_is_idempotent():
    c = complete(sheet())
    assert c["records"]["grm_snp"] == {"kind": "grm", "on": {"cohort": "sample"},
                                       "args": {"component": "snp"}}
    assert complete(c) == c
    assert StudySpec.from_dict(c).records["grm_snp"].kind == "grm"


@needs_falconer
def test_wrong_kind_and_foreign_individuals_are_refused():
    pop = run_study(sheet(), measure=False).population
    c = pop.cohort(generations=[-1])
    store = RecordStore(pop, {"all": c}, {"ss": {"kind": "sumstats", "on": {"cohort": "all"},
                                                  "args": {"trait": "y"}}})
    ctx = QuantityContext(pop, c)
    attach_records(ctx, store)
    with pytest.raises(ValueError, match="takes grm records"):
        Q.evaluate(pop, c, [{"quantity": "estimator.he", "args": {"trait": "y", "grms": ["ss"]}}],
                   context=ctx)
    with pytest.raises(KeyError, match="no record named"):
        Q.evaluate(pop, c, [{"quantity": "estimator.he", "args": {"trait": "y", "grms": ["nope"]}}],
                   context=ctx)
    half = pop.cohort(idx=c.idx[:100])
    other = QuantityContext(pop, half)
    attach_records(other, RecordStore(pop, {"all": c}, {"g": {"kind": "grm", "on": {"cohort": "all"}}}))
    with pytest.raises(ValueError, match="outside the cohort"):
        Q.evaluate(pop, half, [{"quantity": "estimator.he", "args": {"trait": "y", "grms": ["g"]}}],
                   context=other)
    with pytest.raises(ValueError, match="on a cohort"):
        Q.evaluate(pop, c, [{"id": "x", "quantity": "estimator.he", "on": {"generation": "each"},
                             "args": {"trait": "y", "grms": [{"kind": "grm"}]}}])


@needs_falconer
def test_component_selects_one_estimate_row():
    pop = run_study(sheet(), measure=False).population
    c = pop.cohort(generations=[-1])
    inline = {"kind": "grm", "args": {"component": "snp"}}
    req = {"id": "all", "quantity": "estimator.greml", "args": {"trait": "y", "grms": [inline]}}
    rows = Q.evaluate(pop, c, [req])
    assert [r.quantity["component"] for r in rows] == [r.id.split(":", 1)[1] for r in rows]
    (one,) = Q.evaluate(pop, c, [{**req, "id": "h", "args": {**req["args"], "component": "h2[snp]"}}])
    assert one.id == "h" and one.quantity["component"] == "h2[snp]"
    assert one.value == pytest.approx(next(r for r in rows if r.id.endswith(":h2[snp]")).value)
    with pytest.raises(ValueError, match="no component"):
        Q.evaluate(pop, c, [{**req, "args": {**req["args"], "component": "nope"}}])


# -- partitioned GRM record ------------------------------------------------------------------------

def test_grm_partition_is_a_study_sheet_record_kind():
    from popstatgensim.study import GrmPartitionRecord, RecordSpec

    rec = {"kind": "grm_partition", "on": {"cohort": "sample"},
           "args": {"partition": "maf2", "prefix": "m"}}
    spec = StudySpec.from_dict(sheet(records={"parts": rec}, measurements=[
        {"id": "g", "quantity": "estimator.greml", "on": {"cohort": "sample"},
         "args": {"trait": "y", "grms": ["parts"]}}]))
    assert isinstance(spec.records["parts"], GrmPartitionRecord)
    assert isinstance(spec.records["parts"], RecordSpec)
    c = complete(spec)
    assert c["records"]["parts"] == rec and complete(c) == c
    with pytest.raises(ValueError, match="needs args.partition"):
        StudySpec.from_dict(sheet(records={"parts": {"kind": "grm_partition",
                                                     "on": {"cohort": "sample"}}}))
    with pytest.raises(ValueError, match="takes"):
        StudySpec.from_dict(sheet(records={"parts": {**rec, "args": {"partition": "maf2",
                                                                      "bogus": 1}}}))


@needs_falconer
def test_a_sheet_with_a_partition_record_runs_end_to_end():
    rec = {"kind": "grm_partition", "on": {"cohort": "sample"}, "args": {"partition": "maf2"}}
    probe = run_study(sheet(records={"parts": rec}, measurements=[
        {"id": "g", "quantity": "estimator.greml", "on": {"cohort": "sample"},
         "args": {"trait": "y", "grms": ["parts"]}}]))
    names = [m.id for m in probe.measurements if "enrichment[" in m.id]
    assert len(names) == 2
    comp = names[0].split(":", 1)[1]
    res = run_study(sheet(records={"parts": rec}, measurements=[
        {"id": "e", "quantity": f"estimator.greml(; component={comp})", "on": {"cohort": "sample"},
         "args": {"trait": "y", "grms": ["parts"]}}]))
    (row,) = [m for m in res.measurements if m.id == "e"]
    assert row.quantity["component"] == comp and row.provenance["truth"] is not None
    assert res.records.n_built["grm_partition"] == 1

@needs_falconer
def test_grm_partition_record_gives_enrichment_rows():
    pop = run_study(sheet(), measure=False).population
    c = pop.cohort(generations=[-1])
    store = RecordStore(pop, {"all": c}, {"parts": {"kind": "grm_partition", "on": {"cohort": "all"},
                                                    "args": {"partition": "maf2"}}})
    ctx = QuantityContext(pop, c)
    attach_records(ctx, store)
    rows = Q.evaluate(pop, c, [{"id": "g", "quantity": "estimator.greml",
                                "args": {"trait": "y", "grms": ["parts"]}}], context=ctx)
    enr = [r for r in rows if r.id.startswith("g:enrichment[")]
    assert len(enr) == 2 and all(r.provenance["truth"] is not None for r in enr)
    assert store.n_built["grm_partition"] == 1
    name = enr[0].id.split(":", 1)[1]                        # enrichment[<class>]
    (one,) = Q.evaluate(pop, c, [{"id": "e", "quantity": "estimator.greml", "args": {
        "trait": "y", "grms": ["parts"], "component": name}}], context=ctx)
    assert one.id == "e" and one.quantity["component"] == name
    assert one.value == pytest.approx(enr[0].value) and one.provenance["truth"] is not None
    assert Q.parse(f"estimator.greml(; component={name})")["component"] == name
    with pytest.raises(ValueError, match="needs args.partition"):
        RecordStore(None, specs={"p": {"kind": "grm_partition", "args": {}}})
