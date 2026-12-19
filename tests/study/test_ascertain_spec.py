"""The study spec's ``ascertain`` takes a probability or a design (dict, YAML, preset name), the
design is part of the study's digest, and a run's cohort carries its ascertainment record."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from helpers.study_sheets import traited

from popstatgensim.core.errors import SpecError
from popstatgensim.study import complete, digest, run_study
from popstatgensim.study.spec import CohortSpec

DESIGN = {"name": "d", "stages": [{"name": "s", "link": "logit", "base": {"rate": 0.4}}]}
YAML = """
name: d
stages:
  - name: s
    link: logit
    base: {rate: 0.4}
"""

# digests of complete(traited()) without and with a bare ascertainment probability; repinned when the
# polymorphic_only component field was added (every genetic component spec now carries it), and again
# for the annotation fields (annotation, class_variance, class_alpha), and again when the tool
# block's BEHAVIOR moved records and estimate to 2, and again when the completed spec began
# to record the crossover mode (storage_options.crossover_draw, D-0158), and again when Mating
# gained its revision field (audit batch 5 #4, #19)
PINNED_NONE = "a98223008ac542329ff883324c4d7991f3ee1694088a5bc25131f75ca22f7b2e"
PINNED_PROB = "ce3f3b1e0d4254d785cd581b708569133ceaddd6647446c838781e41ab34b0f3"


def sheet(ascertain=None, **cohort):
    s = traited()
    if ascertain is not None:
        s["cohorts"]["a"] = {"from": "latest", "ascertain": ascertain, "seed_key": 4, **cohort}
    s["measurements"] = []
    return s


def test_specs_without_a_design_keep_their_digest():
    assert digest(complete(traited())) == PINNED_NONE
    s = traited()
    s["cohorts"]["a"] = {"from": "latest", "ascertain": 0.5, "seed_key": 4}
    assert digest(complete(s)) == PINNED_PROB


def test_a_probability_still_works_as_one_stage():
    r = run_study(sheet(0.5), measure=False)
    a = r.cohorts["a"]
    assert 30 < a.n < 90
    assert list(a.ascertainment.counts()) == ["ascertain"]
    assert a.ascertainment.info["n_members"] == a.n
    with pytest.raises(SpecError, match="probability"):
        CohortSpec(ascertain=1.5)


def test_dict_yaml_and_wrapped_forms_are_one_design_with_one_digest():
    ds = {digest(complete(sheet(a))) for a in (DESIGN, YAML, {"ascertainment": DESIGN})}
    assert len(ds) == 1
    c = complete(sheet(DESIGN))["cohorts"]["a"]["ascertain"]
    assert c["stages"][0]["name"] == "s" and "base" in c["stages"][0]   # the canonical dict


def test_a_changed_design_changes_the_digest():
    other = copy.deepcopy(DESIGN)
    other["stages"][0]["base"]["rate"] = 0.41
    assert digest(complete(sheet(DESIGN))) != digest(complete(sheet(other)))
    assert digest(complete(sheet(DESIGN))) != digest(complete(sheet(0.4)))
    assert digest(complete(sheet(DESIGN))) == digest(complete(sheet(DESIGN)))


def test_a_preset_name_is_expanded_into_the_spec():
    c = complete(sheet("dense"))["cohorts"]["a"]["ascertain"]
    assert isinstance(c, dict) and c["name"] == "dense" and c["stages"]
    assert digest(complete(sheet("dense"))) == digest(complete(sheet("dense")))
    assert digest(complete(sheet("dense"))) != digest(complete(sheet("sparse_window")))
    with pytest.raises(SpecError, match="not a preset design"):
        complete(sheet("nonesuch"))


def test_a_bad_design_names_the_cohort_field():
    bad = copy.deepcopy(DESIGN)
    bad["stages"][0]["link"] = "nope"
    with pytest.raises(SpecError):
        complete(sheet(bad))


def test_the_run_carries_the_record_and_is_reproducible():
    c = complete(sheet(DESIGN))
    a = run_study(c, measure=False).cohorts["a"]
    b = run_study(json.loads(json.dumps(c)), measure=False).cohorts["a"]
    np.testing.assert_array_equal(a.idx, b.idx)
    rec = a.ascertainment
    assert rec.digest == b.ascertainment.digest
    assert rec.counts()["s"]["at_risk"] == 120 and rec.counts()["s"]["passed"] == a.n
    assert rec.info["design"] == c["cohorts"]["a"]["ascertain"]
    assert "then" not in rec.info
    other = sheet(DESIGN)
    other["cohorts"]["a"]["seed_key"] = 5
    assert not np.array_equal(run_study(other, measure=False).cohorts["a"].idx, a.idx)


def test_later_steps_are_noted_in_the_record_and_other_cohorts_have_none():
    r = run_study(sheet(DESIGN, n=20), measure=False)
    a = r.cohorts["a"]
    assert a.n == 20 and a.ascertainment.info["then"] == ["n"]
    assert r.cohorts["latest"].ascertainment is None
    assert r.cohorts["latest"].subset(np.arange(3)).ascertainment is None


def test_a_design_with_a_relatives_stage_runs_in_a_study():
    d = {"name": "fam", "stages": [
        {"name": "base", "link": "logit", "base": {"rate": 0.2}},
        {"name": "kin", "link": "noisy_or",
         "at_risk": {"not_in": ["base"], "relative_of": "base", "relations": ["full_siblings"]},
         "terms": [{"kind": "relatives_in", "relation": "full_siblings", "prob": 0.5}]}],
        "sample": ["base", "kin"]}
    a = run_study(sheet(d), measure=False).cohorts["a"]
    cnt = a.ascertainment.counts()
    assert cnt["kin"]["passed"] > 0 and a.n == cnt["base"]["passed"] + cnt["kin"]["passed"]


def test_a_preset_runs_on_a_population_with_birth_years():
    s = sheet("dense")
    s["population"]["birth_years"] = {"method": "forward"}
    a = run_study(s, measure=False).cohorts["a"]
    assert list(a.ascertainment.counts()) == ["eligible", "base"]
    assert a.ascertainment.info["design"]["name"] == "dense"
    # without birth years the preset says what is missing
    with pytest.raises(Exception, match="birth years"):
        run_study(sheet("dense"), measure=False)
