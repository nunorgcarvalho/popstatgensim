"""Exports write the ascertainment record of a cohort drawn by a design next to the cohort: JSON
and card, counts only; per-person columns only on request, where a per-person file exists."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from helpers.populations import small_population

from popstatgensim.cohort import Ascertainment
from popstatgensim.export import export_cohort
from popstatgensim.io import export_bundle
from popstatgensim.study import run_study

from helpers.study_sheets import traited

DESIGN = {"name": "d", "stages": [{"name": "s", "link": "logit", "base": {"rate": 0.5}}]}


@pytest.fixture(scope="module")
def pop():
    return small_population(n=60, demes=1, structure=None, sites=40, n_chrom=2, generations=2)


def _tsv(path):
    with open(path, newline="") as fh:
        r = list(csv.reader(fh, delimiter="\t"))
    return {k: [row[i] for row in r[1:]] for i, k in enumerate(r[0])}


def _layout():
    from popstatgensim.export import preset
    return preset("ukb_like", n_pcs=2)


def test_the_drawn_cohort_carries_its_record(pop):
    c = pop.cohort(generations=[2]).ascertain(DESIGN)
    rec = c.ascertainment
    assert rec.counts()["s"]["passed"] == c.n and rec.digest == Ascertainment.from_dict(DESIGN).digest()
    assert pop.cohort(generations=[2]).ascertainment is None


def test_export_cohort_writes_record_and_card_to_the_truth_sidecar(pop, tmp_path):
    c = pop.cohort(generations=[2]).ascertain(DESIGN)
    r = export_cohort(c, tmp_path / "rel", _layout(), seed=1)
    j = json.loads((r.truth_root / "ascertainment.json").read_text())
    assert j["digest"] == c.ascertainment.digest and j["n_members"] == c.n
    assert (r.truth_root / "ascertainment.md").read_text().startswith("# Ascertainment card")
    names = {p.name for p in r.truth_files}
    assert {"ascertainment.json", "ascertainment.md"} <= names
    listed = {f["path"] for f in r.manifest["files"]}
    assert {"ascertainment.json", "ascertainment.md"} <= listed
    assert not list(r.root.rglob("ascertainment*"))         # the release-like tree has no truth
    # counts only: no per-person column unless asked
    assert "ascertained_by" not in _tsv(r.truth_root / "samples.tsv")
    # byte-identical for the same inputs
    r2 = export_cohort(c, tmp_path / "rel2", _layout(), seed=1)
    assert (r.truth_root / "ascertainment.json").read_bytes() == \
        (r2.truth_root / "ascertainment.json").read_bytes()


def test_export_cohort_person_adds_stage_per_sample(pop, tmp_path):
    c = pop.cohort(generations=[2]).ascertain(DESIGN)
    r = export_cohort(c, tmp_path / "rel", _layout(), seed=1, person=True)
    col = _tsv(r.truth_root / "samples.tsv")["ascertained_by"]
    assert len(col) == c.n and set(col) == {"s"}
    # a cohort that is no longer the draw gets no per-person column
    r2 = export_cohort(c.subset(np.arange(5)), tmp_path / "rel2", _layout(), seed=1, person=True)
    assert not (r2.truth_root / "ascertainment.json").exists()
    assert "ascertained_by" not in _tsv(r2.truth_root / "samples.tsv")


def test_a_cohort_without_a_record_writes_nothing(pop, tmp_path):
    r = export_cohort(pop.cohort(generations=[2]), tmp_path / "rel", _layout(), seed=1,
                      person=True)
    assert not list(r.truth_root.glob("ascertainment*"))
    assert "ascertained_by" not in _tsv(r.truth_root / "samples.tsv")


def test_bundle_writes_record_and_card_and_person_table(pop, tmp_path):
    c = pop.cohort(generations=[2]).ascertain(DESIGN)
    m = export_bundle(c, tmp_path / "b", genotype_format="bed")
    assert {"ascertainment.json", "ascertainment.md"} <= set(m["files"])
    assert "ascertainment.tsv" not in m["files"] and m["ascertainment"] == c.ascertainment.digest
    assert json.loads((tmp_path / "b/ascertainment.json").read_text())["n_members"] == c.n
    m2 = export_bundle(c, tmp_path / "b2", genotype_format="bed", person=True)
    t = _tsv(tmp_path / "b2/ascertainment.tsv")
    assert list(t) == ["FID", "IID", "ascertained_by"] and len(t["IID"]) == c.n
    # without a record the bundle is as before
    m3 = export_bundle(pop.cohort(generations=[2]), tmp_path / "b3", genotype_format="bed")
    assert "ascertainment" not in m3 and not any("ascertainment" in f for f in m3["files"])


def test_study_write_and_export_options_carry_the_record(tmp_path):
    s = traited()
    s["measurements"] = []
    s["cohorts"]["a"] = {"from": "latest", "ascertain": DESIGN, "seed_key": 4}
    s["exports"] = [{"cohort": "a", "options": {"genotype_format": "bed", "person": True}}]
    r = run_study(s, measure=False)
    out = r.write(tmp_path / "run")
    j = json.loads((out / "ascertainment/a.json").read_text())
    assert j["n_members"] == r.cohorts["a"].n
    assert (out / "ascertainment/a.md").exists()
    assert not (out / "ascertainment/latest.json").exists()
    assert (out / "exports/export_0/ascertainment.tsv").exists()
    text = (out / "ascertainment/a.json").read_text() + (out / "ascertainment/a.md").read_text()
    assert "IID" not in text
