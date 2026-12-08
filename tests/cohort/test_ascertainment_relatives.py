"""Stages on relatives already included (cohort/ascertainment.py): half siblings and degree-d
relations, rounds of referral, whole-unit draws, and their place in the record and card."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import Ascertainment, ascertain
from popstatgensim.cohort.ascertainment import _relation_hits
from popstatgensim.cohort.ascertainment_record import AscertainmentRecord
from popstatgensim.cohort.ukb_like import ukb_like_population
from popstatgensim.core.errors import SpecError
from popstatgensim.population.relations import enumerate_relation


@pytest.fixture(scope="module")
def pop():
    return ukb_like_population(60, genome=psg.GenomeMap.human_like(50), seed=41, version=2,
                               generations=5)


def _members(pop, frac, seed=3):
    rng = np.random.default_rng(seed)
    return rng.random(pop.individuals.n) < frac


def _brute(pop, members, relation):
    pairs = enumerate_relation(pop.pedigree, relation)
    h = np.zeros(pop.individuals.n, dtype=np.int64)
    for a, b in pairs:
        h[a] += members[b]
        h[b] += members[a]
    return h


# --- the new relations --------------------------------------------------------------------------

@pytest.mark.parametrize("rel", ["half_siblings", "maternal_half_siblings",
                                 "paternal_half_siblings"])
def test_half_siblings_match_the_pairs(pop, rel):
    m = _members(pop, 0.4)
    got = _relation_hits(pop, m, rel)
    np.testing.assert_array_equal(got, _brute(pop, m, rel))
    if rel == "half_siblings":
        assert got.sum() > 0   # the fixture has half siblings


@pytest.mark.parametrize("rel", ["avuncular", "grandparent_grandchild", "first_cousins"])
def test_pair_relations_match_the_pairs(pop, rel):
    m = _members(pop, 0.4)
    np.testing.assert_array_equal(_relation_hits(pop, m, rel), _brute(pop, m, rel))


@pytest.mark.parametrize("d", [1, 2, 3])
def test_degree_matches_kinship(pop, d):
    """Kinship through common ancestors within d + 1 generations of the younger of a pair: per
    generation y of the younger member, kinship with base generation y - d - 1."""
    m = _members(pop, 0.3)
    ped = pop.pedigree
    ids = np.arange(pop.individuals.n)
    gen = np.asarray(ped.generation)
    thr = 2.0 ** -(d + 1) * (1 - 1e-9)
    want = np.zeros(ids.size, dtype=np.int64)
    for y in np.unique(gen):
        phi = ped.kinship_matrix(ids, base_generation=int(y) - d - 1).tocoo()
        top = np.maximum(gen[phi.row], gen[phi.col])
        ok = (phi.row != phi.col) & (phi.data >= thr) & (top == y)
        want += np.bincount(phi.row[ok], weights=m[phi.col[ok]],
                            minlength=ids.size).astype(np.int64)
    got = _relation_hits(pop, m, f"degree_{d}")
    np.testing.assert_array_equal(got, want)
    # degrees nest
    if d > 1:
        assert np.all(got >= _relation_hits(pop, m, f"degree_{d - 1}"))


@pytest.mark.parametrize("d", [1, 2, 3])
def test_degree_is_full_kinship_when_the_window_reaches_the_founders(d):
    """With at most d + 1 generations above the founders, the bound cuts nothing off."""
    pop = ukb_like_population(60, genome=psg.GenomeMap.human_like(50), seed=43, version=2,
                              generations=2)
    m = _members(pop, 0.3)
    phi = pop.pedigree.kinship_matrix(np.arange(pop.individuals.n)).toarray()
    np.fill_diagonal(phi, 0.0)
    want = ((phi >= 2.0 ** -(d + 1) * (1 - 1e-9)) @ m.astype(float)).astype(np.int64)
    np.testing.assert_array_equal(_relation_hits(pop, m, f"degree_{d}"), want)


@pytest.mark.parametrize("rel", ["degree_2", "full_siblings", "avuncular"])
def test_hits_for_some_rows_only(pop, rel):
    m = _members(pop, 0.3)
    U = np.arange(0, pop.individuals.n, 2)
    rows = U[::3]
    every = _relation_hits(pop, m, rel, U)
    some = _relation_hits(pop, m, rel, U, rows=rows)
    np.testing.assert_array_equal(some[rows], every[rows])


def test_degree_one_contains_the_nuclear_relations(pop):
    """Degree is by kinship, so inbred pairs (a few in a mating population) can also reach it."""
    m = _members(pop, 0.3)
    nuc = sum(_relation_hits(pop, m, r) for r in ("parents", "children", "full_siblings"))
    got = _relation_hits(pop, m, "degree_1")
    assert np.all(got >= nuc) and (got != nuc).mean() < 0.01


def test_relation_in_a_stage_and_refusals(pop):
    d = Ascertainment.from_dict({"stages": [
        {"name": "a", "base": {"rate": 0.05}},
        {"name": "b", "link": "noisy_or", "at_risk": {"relative_of": "a",
                                                      "relations": ["half_siblings", "degree_2"]},
         "terms": [{"on": "relatives_in", "relation": ["half_siblings", "degree_2"],
                    "prob": 0.3}]}], "sample": ["a", "b"]})
    r = ascertain(pop, d, seed=5)
    assert r.passed["b"].sum() > 0
    with pytest.raises(SpecError, match="unknown relation"):
        Ascertainment.from_dict({"stages": [
            {"name": "a"}, {"name": "b", "at_risk": {"relative_of": "a",
                                                     "relations": "degree_9"}}]})


# --- rounds --------------------------------------------------------------------------------------

def _cascade(rounds, prob=1.0, rate=0.02, **extra):
    return Ascertainment.from_dict({"name": "snowball", "stages": [
        {"name": "take_part", "base": {"rate": rate}},
        {"name": "referred", "link": "noisy_or", "rounds": rounds,
         "at_risk": {"relative_of": ["take_part", "referred"],
                     "relations": ["parents", "children"]},
         "terms": [{"on": "relatives_in", "relation": ["parents", "children"],
                    "prob": prob, "of": ["take_part", "referred"]}], **extra}],
        "sample": ["take_part", "referred"]})


def _neighbors(pop, mem):
    """People with a parent-child link to a member (parents count for people with both parents)."""
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    both = (mo >= 0) & (fa >= 0)
    out = np.zeros(ind.n, dtype=bool)
    kids = np.flatnonzero(mem)
    for par in (mo[kids], fa[kids]):
        out[par[par >= 0]] = True                  # a member's parents have a member child
    out |= both & (mem[np.maximum(mo, 0)] | mem[np.maximum(fa, 0)])  # children of members
    return out


def test_certain_referral_walks_the_pedigree_one_step_per_round(pop):
    for k in (1, 2, 3):
        res = ascertain(pop, _cascade(k), seed=9)
        mem = res.passed["take_part"].copy()
        for _ in range(k):
            mem = mem | _neighbors(pop, mem)
        want = np.flatnonzero(mem)
        np.testing.assert_array_equal(res.members, want)
        rnd = res.round_of["referred"]
        assert rnd.max() <= k and (rnd[res.passed["take_part"]] == 0).all()


def test_adding_a_round_leaves_earlier_rounds_unchanged(pop):
    r2 = ascertain(pop, _cascade(2, prob=0.5), seed=9)
    r3 = ascertain(pop, _cascade(3, prob=0.5), seed=9)
    np.testing.assert_array_equal(r3.round_of["referred"] * (r3.round_of["referred"] <= 2),
                                  r2.round_of["referred"])
    assert r3.passed["referred"].sum() >= r2.passed["referred"].sum()
    # round one is the stage without rounds, run once (its own numbers are the stage's)
    plain = Ascertainment.from_dict({"stages": [
        {"name": "take_part", "base": {"rate": 0.02}},
        {"name": "referred", "link": "noisy_or",
         "at_risk": {"relative_of": ["take_part"], "relations": ["parents", "children"]},
         "terms": [{"on": "relatives_in", "relation": ["parents", "children"], "prob": 0.5}]}],
        "sample": ["take_part", "referred"]})
    p = ascertain(pop, plain, seed=9)
    r1 = ascertain(pop, _cascade(1, prob=0.5), seed=9)
    np.testing.assert_array_equal(p.passed["referred"], r1.passed["referred"])


def test_rounds_do_not_depend_on_order(pop):
    d = _cascade(3, prob=0.4)
    U = np.arange(pop.individuals.n)
    a = ascertain(pop, d, seed=2, universe=U)
    b = ascertain(pop, d, seed=2, universe=U[::-1].copy())
    np.testing.assert_array_equal(np.sort(a.members), np.sort(b.members))


def test_rounds_logit_with_log_odds_and_shared_family_effect(pop):
    d = Ascertainment.from_dict({"stages": [
        {"name": "take_part", "base": {"rate": 0.03}},
        {"name": "referred", "rounds": 2, "base": {"value": -4.0},
         "at_risk": {"relative_of": ["take_part", "referred"],
                     "relations": ["parents", "children", "full_siblings"]},
         "terms": [{"on": "relatives_in", "relation": ["parents", "children", "full_siblings"],
                    "log_odds": 2.0, "of": ["take_part", "referred"]}],
         "shared": [{"by": "nuclear_family", "sd": 1.0}]}],
        "sample": ["take_part", "referred"]})
    res = ascertain(pop, d, seed=4, keep_propensity=True)
    assert res.round_of["referred"].max() <= 2
    assert res.propensity["referred"].size == res.at_risk["referred"].sum()


@pytest.mark.parametrize("bad, match", [
    ({"name": "r", "rounds": 2, "base": {"rate": 0.1}}, "referral stage"),
    ({"name": "r", "rounds": 0, "at_risk": {"relative_of": "a", "relations": "mates"}},
     ">= 1"),
    ({"name": "r", "rounds": 2, "at_risk": {"relative_of": "a", "relations": "mates"},
      "draw": {"n": 3}}, "rounds"),
])
def test_rounds_refusals(bad, match):
    with pytest.raises(SpecError, match=match):
        Ascertainment.from_dict({"stages": [{"name": "a", "base": {"rate": 0.1}}, bad]})


# --- whole-unit draws ----------------------------------------------------------------------------

def _units_design(units, rate=0.1, n=None, **stage):
    draw = {"units": units} if n is None else {"units": units, "n": n}
    return Ascertainment.from_dict({"stages": [
        {"name": "family_study", "base": {"rate": rate}, "draw": draw, **stage}]})


def _sibship_key(pop):
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    ok = (mo >= 0) & (fa >= 0)
    key = np.where(ok, mo * ind.n + fa, -1 - np.arange(ind.n))
    return key


def test_whole_sibships_come_in_together(pop):
    res = ascertain(pop, _units_design("sibship", 0.1), seed=6)
    inc = res.passed["family_study"]
    key = _sibship_key(pop)
    assert inc.sum() > 0
    for k in np.unique(key[inc]):
        grp = key == k
        assert inc[grp].all()          # everyone at risk in the sibship (all are) is in
    # the unit rate is solved on the units
    sol = res.solved["family_study"]
    assert sol["units"] == len(np.unique(key))
    assert sol["mean_unit_propensity"] == pytest.approx(0.1, abs=1e-9)
    assert sol["units_passed"] == len(np.unique(key[inc]))


def test_units_at_risk_only_and_order_free(pop):
    d = Ascertainment.from_dict({"stages": [
        {"name": "adult", "at_risk": {"generation": [-1, -2]}},
        {"name": "family_study", "at_risk": {"stage": "adult"}, "base": {"rate": 0.2},
         "draw": {"units": "sibship"}}]})
    res = ascertain(pop, d, seed=6)
    assert not (res.passed["family_study"] & ~res.at_risk["family_study"]).any()
    U = np.arange(pop.individuals.n)
    other = ascertain(pop, d, seed=6, universe=U[::-1].copy())
    np.testing.assert_array_equal(np.sort(res.members), np.sort(other.members))


def test_units_exact_n_and_couples(pop):
    res = ascertain(pop, _units_design("sibship", n=7), seed=1)
    key = _sibship_key(pop)
    assert len(np.unique(key[res.passed["family_study"]])) == 7
    assert res.rule["family_study"] == "units_exact_n"
    res = ascertain(pop, _units_design("couple", 0.15), seed=1)
    inc = res.passed["family_study"]
    um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
    n = np.bincount(np.concatenate([um, uf]), minlength=pop.individuals.n)
    mono = (n[um] == 1) & (n[uf] == 1)     # partners with one union each
    um, uf = um[mono], uf[mono]
    assert (inc[um] == inc[uf]).all() and inc[um].any()   # a chosen couple is in together


def test_units_adding_a_stage_changes_nothing(pop):
    one = ascertain(pop, _units_design("nuclear_family", 0.05), seed=8)
    d2 = Ascertainment.from_dict({"stages": [
        {"name": "extra", "base": {"rate": 0.3}},
        *_units_design("nuclear_family", 0.05).to_dict()["stages"]],
        "sample": ["family_study"]})
    two = ascertain(pop, d2, seed=8)
    np.testing.assert_array_equal(one.members, two.members)


def test_units_with_a_family_effect_and_terms(pop):
    d = _units_design("nuclear_family", 0.1, shared=[{"by": "nuclear_family", "sd": 1.0}],
                      terms=[{"on": "sex", "levels": {"female": 0.5}}])
    res = ascertain(pop, d, seed=3, keep_propensity=True)
    assert res.passed["family_study"].sum() > 0
    assert res.propensity["family_study"].size == res.at_risk["family_study"].sum()


@pytest.mark.parametrize("stage, match", [
    ({"link": "noisy_or", "base": {"value": 0.1}}, "noisy_or"),
    ({"draw": {"units": "kinship"}}, "kinship"),
    ({"draw": {"units": "household"}}, "household"),
    ({"draw": {"units": "sibship", "quota": {"0": 1}, "by": "sex"}}, "units takes no quota"),
    ({"terms": [{"on": "birth_year", "match": {"quantiles": [1940, 1950]}}]}, "match"),
    ({"base": {"by": "sex", "table": {"female": 0.1}}}, "table"),
])
def test_units_refusals(stage, match):
    body = {"name": "s", "base": {"rate": 0.1}, "draw": {"units": "sibship"}, **stage}
    with pytest.raises(SpecError, match=match):
        Ascertainment.from_dict({"stages": [body]})


# --- the record, the card, the language ----------------------------------------------------------

YAML = """
ascertainment:
  name: snowball_family_study
  stages:
    - name: family_study
      base: {rate: 0.04}
      draw: {units: nuclear_family}
    - name: referred
      link: noisy_or
      rounds: 3
      at_risk: {relative_of: [family_study, referred], relations: [half_siblings, degree_2]}
      terms:
        - {on: relatives_in, relation: half_siblings, prob: 0.3, of: [family_study, referred]}
        - {on: relatives_in, relation: degree_2, prob: 0.05, of: [family_study, referred]}
  sample: [family_study, referred]
"""


def test_yaml_record_card_and_files(pop, tmp_path):
    d = Ascertainment.from_yaml(YAML)
    assert Ascertainment.from_dict(d.to_dict()) == d
    assert d.stage("referred").rounds == 3 and d.stage("family_study").draw.units == "nuclear_family"
    res = ascertain(pop, d, seed=12)
    rec = res.to_record(pop, person=True)
    st = {s["name"]: s for s in rec.info["stages"]}
    assert st["family_study"]["rule"] == "units" and st["family_study"]["units"] == "nuclear_family"
    assert st["family_study"]["units_drawn"] > 0
    assert [r["round"] for r in st["referred"]["rounds"]] == [1, 2, 3]
    assert sum(r["passed"] for r in st["referred"]["rounds"]) == st["referred"]["passed"]
    assert "round__referred" in rec.person
    card = rec.card()
    assert "Rounds of referred" in card and "Whole-unit draws" in card
    assert "half_siblings" in str(rec.info["design"])
    path = tmp_path / "rec.npz"
    rec.save(path)
    back = AscertainmentRecord.load(path)
    assert back.counts() == rec.counts() and back.card() == card
