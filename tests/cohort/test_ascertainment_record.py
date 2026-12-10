"""The ascertainment record and card (cohort/ascertainment_record.py)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import (Ascertainment, AscertainmentRecord, SampledCohort, ascertain,
                                  sample_cohort)
from popstatgensim.cohort.ascertainment import Term
from popstatgensim.cohort.records import load
from popstatgensim import profiles

from helpers.ukb import ukb_population

V2 = profiles.ascertainment("ukb_like@2").design()


@pytest.fixture(scope="module")
def pop():
    return ukb_population(150, genome=psg.GenomeMap.human_like(50), seed=12, version=2,
                          generations=6)


@pytest.fixture(scope="module")
def sc(pop):
    return sample_cohort(pop, V2, seed=3)


def test_record_counts_match_the_result(sc):
    res = sc.result
    rec = sc.ascertainment_record()
    assert rec.digest == res.design.digest() == res.digest
    assert rec.info["uniforms"] == "per_person"
    assert rec.info["seed"] == res.seed
    assert rec.info["n_members"] == sc.cohort.n
    assert rec.counts() == res.counts()
    assert [s["name"] for s in rec.info["stages"]] == [s.name for s in res.design.stages]
    e = rec.info["enrichment"]
    assert sum(e["by_stage"].values()) == sc.cohort.n
    assert e["enriched"] == int(sc.enriched.sum())
    assert rec.design == res.design


def test_solved_intercepts_and_expected_counts(pop):
    d = Ascertainment.from_yaml("""
ascertainment:
  name: t
  stages:
    - {name: eligible, at_risk: {birth_year: [1937, 1970]}}
    - name: take_part
      at_risk: {stage: eligible}
      base: {rate: 0.1}
      terms: [{on: sex, levels: {female: 0.3}}]
    - name: lograte
      at_risk: {stage: eligible}
      link: log
      base: {rate: 0.2}
  sample: [take_part]
""")
    res = ascertain(pop, d, seed=2)
    rec = res.to_record()
    tp = {s["name"]: s for s in rec.info["stages"]}
    n = tp["take_part"]["at_risk"]
    assert tp["take_part"]["expected_passed"] == pytest.approx(0.1 * n)
    assert tp["take_part"]["terms"] == ["levels"]
    assert tp["eligible"]["rule"] == "filter" and tp["eligible"]["intercept"] is None
    # the log-link intercept is the log of the scale giving the rate
    assert np.exp(tp["lograte"]["intercept"]) == pytest.approx(0.2)
    assert isinstance(tp["take_part"]["intercept"], float)


def test_exact_n_has_no_expected_count(pop):
    sc = sample_cohort(pop, "sparse_window", seed=1)
    d = sc.result.design
    res = ascertain(pop, d.from_dict({**d.to_dict(), "stages": [
        d.to_dict()["stages"][0],
        {"name": "base", "at_risk": {"stage": "eligible"}, "draw": {"n": 20}}]}), seed=1)
    s = {s["name"]: s for s in res.to_record().info["stages"]}["base"]
    assert s["rule"] == "exact_n" and s["expected_passed"] is None and s["passed"] == 20


def test_save_load_round_trip(tmp_path, pop, sc):
    f = tmp_path / "rec.npz"
    sc.save(f)
    back = SampledCohort.load(f, pop)
    np.testing.assert_array_equal(back.cohort.idx, sc.cohort.idx)
    np.testing.assert_array_equal(back.enriched, sc.enriched)
    assert back.n_eligible == sc.n_eligible
    assert back.design == sc.result.design
    assert back.ascertainment_record().info == sc.ascertainment_record().info
    assert isinstance(load(f), AscertainmentRecord)
    assert back.card() == sc.card()
    assert "person__universe" not in np.load(f).files


def test_person_arrays_only_on_request(tmp_path, pop, sc):
    f = tmp_path / "p.npz"
    res = ascertain(pop, V2, seed=3, keep_propensity=True)
    res.to_record(pop, person=True).save(f)
    rec = AscertainmentRecord.load(f)
    assert rec.person["universe"].size == res.universe.size
    last, inc = rec.person["last_stage"], rec.person["included_by"]
    assert (inc >= 0).sum() == res.members.size
    assert (last >= 0).sum() == int(res.passed["eligible"].sum())
    assert np.isnan(rec.person["propensity__base"][~res.at_risk["base"]]).all()


def test_card_is_counts_only(sc, pop):
    text = sc.card()
    assert text.startswith("# Ascertainment card: ukb_like")
    for word in ("eligible", "base", "relatives", "mates", "per_person", sc.result.digest[:16]):
        assert word in text
    assert "Composition" in text and "birth_year" in text
    assert "Members with at least one member relative" in text
    # nothing in the card is a member index: no line lists more than a few numbers
    assert all(len(re.findall(r"\d+", ln)) < 60 for ln in text.splitlines())
    rec = sc.ascertainment_record()
    json.dumps(rec.to_dict())        # plain JSON
    assert "members" not in rec.to_dict()


def test_new_term_kinds_appear_without_changes(pop):
    class Shift(Term, kind="test_record_shift"):
        value: float = 0.0

        def eta(self, ctx):
            return np.full(ctx.idx.size, self.value)

    d = Ascertainment.from_dict({"name": "x", "stages": [
        {"name": "a", "base": {"rate": 0.05},
         "terms": [{"kind": "test_record_shift", "value": 0.5},
                   {"on": "sex", "levels": {"female": 0.1}}]}]})
    rec = ascertain(pop, d, seed=4).to_record(pop)
    assert rec.info["stages"][0]["terms"] == ["test_record_shift", "levels"]
    assert "test_record_shift" in rec.card()
    assert AscertainmentRecord.from_result(ascertain(pop, d, seed=4)).design == d
