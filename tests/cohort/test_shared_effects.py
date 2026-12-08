"""Shared effects in the ascertainment language (cohort/ascertainment.py, ``shared:``): values per
group keyed by (seed, stream, effect name, group id), groupings by couple, sibship, nuclear
family, community or attribute, the kinship-proportional liability, spreads that depend on a
group-level variable, and the design's group-level tables."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import Ascertainment, ascertain
from popstatgensim.cohort.ascertainment import Shared, Spread, Stage, shared_effects
from popstatgensim.cohort.ukb_like import ukb_like_population
from popstatgensim.core.errors import SpecError

N_REGIONS = 4


@pytest.fixture(scope="module")
def pop():
    p = ukb_like_population(100, genome=psg.GenomeMap.human_like(50), seed=31, version=2,
                            generations=5)
    # an integer-coded grouping with a few levels, for group-level tables
    p.individuals.add_attr("region", np.arange(p.individuals.n) % N_REGIONS)
    return p


def _design(shared, *, groups=None, rate=0.1, extra=()):
    return Ascertainment.from_dict({
        "name": "t", "groups": groups or {},
        "stages": [{"name": "take_part", "base": {"rate": rate}, "shared": shared}, *extra]})


def _partners(pop):
    """Partners of couples in which each partner has exactly one union."""
    um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
    n = np.bincount(np.concatenate([um, uf]), minlength=pop.individuals.n)
    ok = (n[um] == 1) & (n[uf] == 1)
    return um[ok], uf[ok]


# --- the language ------------------------------------------------------------------------------

def test_yaml_round_trip_and_digest():
    text = """
ascertainment:
  name: v3_like
  groups:
    community: {cohesion: {0: 0.2, 1: 1.5}, reach_share: {0: 0.5, 1: 0.1}}
  stages:
    - name: reach
      base: {by: community, table: reach_share}
    - name: take_part
      at_risk: {stage: reach}
      base: {rate: 0.05}
      terms:
        - {on: community.cohesion, slope: 0.1}
      shared:
        - {by: couple, sd: 1.8}
        - {by: nuclear_family, sd: {base: 0.5, on: community.cohesion, slope: 0.8}}
        - {by: kinship, variance: 0.1}
"""
    d = Ascertainment.from_yaml(text)
    st = d.stage("take_part")
    assert [e.by for e in st.shared] == ["couple", "nuclear_family", "kinship"]
    assert isinstance(st.shared[1].sd, Spread) and st.shared[1].sd.on == "community.cohesion"
    assert d.groups["community"]["cohesion"] == {"0": 0.2, "1": 1.5}
    again = Ascertainment.from_dict(d.to_dict())
    assert again == d and again.digest() == d.digest()
    other = Ascertainment.from_dict({**d.to_dict(), "groups": {"community": {
        "cohesion": {"0": 0.2, "1": 1.6}, "reach_share": {"0": 0.5, "1": 0.1}}}})
    assert other.digest() != d.digest()   # the tables are part of the provenance


@pytest.mark.parametrize("bad, match", [
    ({"link": "noisy_or", "base": {"value": 0.1}, "shared": [{"by": "couple", "sd": 1.0}]},
     "logit, probit or log"),
    ({"link": "identity", "shared": [{"by": "couple", "sd": 1.0}]}, "logit, probit or log"),
    ({"shared": [{"by": "couple", "sd": 1.0, "variance": 1.0}]}, "sd or variance"),
    ({"shared": [{"by": "couple"}]}, "sd or variance"),
    ({"shared": [{"by": "couple", "sd": -1.0}]}, ">= 0"),
    ({"shared": [{"by": "household", "sd": 1.0}]}, "not supported yet"),
    ({"shared": [{"by": "couple", "sd": 1.0, "base_generation": 2}]}, "options of by: kinship"),
    ({"shared": [{"by": "couple", "sd": 1.0}, {"by": "couple", "sd": 0.5}]}, "distinct name"),
    ({"terms": [{"kind": "shared", "by": "couple", "sd": 1.0}]}, "under shared:"),
])
def test_stage_refuses(bad, match):
    with pytest.raises(SpecError, match=match):
        Stage.from_dict({"name": "s", "base": {"rate": 0.1}, **bad})


def test_design_refuses_unknown_group_variables_and_mismatched_names():
    with pytest.raises(SpecError, match="not in groups"):
        _design([{"by": "couple", "sd": {"on": "community.cohesion", "slope": 1.0}}])
    with pytest.raises(SpecError, match="not in groups"):
        Ascertainment.from_dict({"stages": [{"name": "s", "base": {"rate": 0.1}, "terms": [
            {"on": "region.cohesion", "slope": 0.1}]}]})
    with pytest.raises(SpecError, match="not a variable of groups"):
        Ascertainment.from_dict({"stages": [{"name": "s", "base": {"by": "deme",
                                                                   "table": "share"}}]})
    with pytest.raises(SpecError, match="level per person"):
        _design([{"by": "couple", "sd": 1.0}], groups={"couple": {"x": {"0": 1.0}}})
    with pytest.raises(SpecError, match="differ in grouping"):
        _design([{"by": "couple", "sd": 1.0, "name": "family"}], extra=[
            {"name": "later", "base": {"rate": 0.1},
             "shared": [{"by": "sibship", "sd": 1.0, "name": "family"}]}])


# --- the groupings -----------------------------------------------------------------------------

def test_groupings_share_values_within_groups(pop):
    ind = pop.individuals
    d = _design([{"by": b, "sd": 1.0} for b in ("couple", "sibship", "nuclear_family",
                                                 "community", "region")])
    e = shared_effects(pop, d, seed=4)
    for k, v in e.items():   # every person's standardized effect has spread 1
        if k not in ("take_part.community", "take_part.region"):   # few groups
            assert abs(v.mean()) < 0.05 and abs(v.std() - 1) < 0.05, k
    assert np.ptp(e["take_part.community"]) == 0
    # partners of a single union share the couple's value
    m, f = _partners(pop)
    np.testing.assert_array_equal(e["take_part.couple"][m], e["take_part.couple"][f])
    # full siblings share the sibship value; a person and their mother do not
    kids = np.flatnonzero(np.asarray(ind.union) >= 0)
    u = np.asarray(ind.union)[kids]
    order = np.argsort(u, kind="stable")
    a, b = kids[order][:-1], kids[order][1:]
    sib = u[order][:-1] == u[order][1:]
    np.testing.assert_array_equal(e["take_part.sibship"][a[sib]], e["take_part.sibship"][b[sib]])
    assert np.mean(e["take_part.sibship"][kids] == e["take_part.sibship"][ind.mother[kids]]) < 0.01
    # a region's members share its value; regions differ
    reg = np.asarray(ind.attrs["region"])
    vals = [np.unique(e["take_part.region"][reg == r]) for r in range(N_REGIONS)]
    assert all(v.size == 1 for v in vals) and np.unique(np.concatenate(vals)).size == N_REGIONS


def test_nuclear_family_links_parents_and_children(pop):
    """A child shares its family of origin with each parent. A parent is in that family, in
    each other family they started and in the one they were born into, if known: k families in
    all, so the child's correlation with the parent is 1/sqrt(k) for a child with no union."""
    ind = pop.individuals
    d = _design([{"by": "nuclear_family", "sd": 1.0}])
    z = np.stack([shared_effects(pop, d, seed=s)["take_part.nuclear_family"]
                  for s in range(1, 41)])
    um, uf = np.asarray(pop.unions.mother), np.asarray(pop.unions.father)
    pairs = np.unique(np.column_stack([um, uf]), axis=0)   # one family per couple
    n_fam = np.bincount(pairs.ravel(), minlength=ind.n)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    k = n_fam + ((mo >= 0) & (fa >= 0))
    kids = np.flatnonzero((mo >= 0) & (n_fam == 0))
    assert kids.size > 500
    r = (z[:, kids] * z[:, mo[kids]]).mean(axis=0)
    expect = 1 / np.sqrt(k[mo[kids]])
    assert abs(r.mean() - expect.mean()) < 0.02
    for kk in np.unique(k[mo[kids]]):
        sel = k[mo[kids]] == kk
        if sel.sum() > 200:
            assert abs(r[sel].mean() - 1 / np.sqrt(kk)) < 0.04, kk


def test_kinship_liability_covariance_is_twice_kinship(pop):
    ind = pop.individuals
    d = _design([{"by": "kinship", "variance": 1.0}])
    last = np.flatnonzero(np.asarray(ind.generation) >= ind.n_generations - 2)
    rng = np.random.default_rng(0)
    i = rng.choice(last, 3000)
    j = rng.choice(last, 3000)
    keep = i != j
    i, j = i[keep], j[keep]
    # add every full-sibling pair among them, so that related pairs are many
    mo = np.asarray(ind.mother)
    u = np.asarray(ind.union)[last]
    order = np.argsort(u, kind="stable")
    s = u[order][:-1] == u[order][1:]
    i = np.concatenate([i, last[order][:-1][s], last[order][1:][s], mo[last]])
    j = np.concatenate([j, last[order][1:][s], last[order][:-1][s], last])
    two_phi = 2 * pop.pedigree.kinship(i, j)
    a = np.stack([shared_effects(pop, d, seed=s)["take_part.kinship"] for s in range(1, 31)])
    prod = (a[:, i] * a[:, j]).mean(axis=0)
    slope, icept = np.polyfit(two_phi, prod, 1)
    assert abs(slope - 1) < 0.08 and abs(icept) < 0.03
    for lo, hi in ((0.45, 0.55), (-0.01, 0.01)):   # siblings and parents; unrelated pairs
        sel = (two_phi > lo) & (two_phi < hi)
        assert sel.sum() > 200
        assert abs(prod[sel].mean() - two_phi[sel].mean()) < 0.05
    var = (a ** 2).mean(axis=0)   # 1 + F on the diagonal
    F = pop.pedigree.inbreeding(last)
    assert abs(var[last].mean() - (1 + F).mean()) < 0.03


def test_kinship_base_generation_cuts_the_pedigree(pop):
    ind = pop.individuals
    g = ind.n_generations - 2
    d = _design([{"by": "kinship", "variance": 1.0, "base_generation": g}])
    a = shared_effects(pop, d, seed=2)["take_part.kinship"]
    full = shared_effects(pop, _design([{"by": "kinship", "variance": 1.0}]), seed=2)
    at = np.flatnonzero(np.asarray(ind.generation) <= g)
    # at or before the base everyone is a founder: their own deviation, not their parents'
    assert not np.allclose(a[at], full["take_part.kinship"][at])
    d2 = _design([{"by": "kinship", "variance": 1.0, "base_generation": g,
                   "inbreeding": False}])
    b = shared_effects(pop, d2, seed=2)["take_part.kinship"]
    assert np.allclose(a[at], b[at])


# --- random numbers ----------------------------------------------------------------------------

def test_values_are_keyed_by_group_and_name_only(pop):
    base = _design([{"by": "couple", "sd": 1.0}, {"by": "kinship", "variance": 0.2}])
    more = _design([{"by": "sibship", "sd": 0.3}, {"by": "couple", "sd": 1.0},
                    {"by": "kinship", "variance": 0.2}], extra=[
        {"name": "later", "base": {"rate": 0.2}, "shared": [{"by": "community", "sd": 1.0}]}])
    a, b = shared_effects(pop, base, seed=9), shared_effects(pop, more, seed=9)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    # independent of the universe: a cohort's people keep their values
    sub = np.sort(np.random.default_rng(1).choice(pop.individuals.n, 500, replace=False))
    c = shared_effects(pop, base, seed=9, universe=sub)
    for k in a:
        np.testing.assert_array_equal(c[k], a[k][sub])
    # a different seed or name gives other values
    assert not np.allclose(shared_effects(pop, base, seed=10)["take_part.couple"],
                           a["take_part.couple"])
    named = _design([{"by": "couple", "sd": 1.0, "name": "family"}])
    assert not np.allclose(shared_effects(pop, named, seed=9)["family"], a["take_part.couple"])


def test_a_name_shares_values_across_stages(pop):
    d = _design([{"by": "couple", "sd": 1.0, "name": "family"}], extra=[
        {"name": "later", "at_risk": {"not_in": "take_part"}, "base": {"rate": 0.1},
         "shared": [{"by": "couple", "sd": 2.0, "name": "family"}]}])
    r = ascertain(pop, d, seed=3, keep_propensity=True)
    assert set(shared_effects(pop, d, seed=3)) == {"family"}
    # the later stage's members are those with high family values, as in the first stage
    z = shared_effects(pop, d, seed=3)["family"]
    later = r.universe[r.passed["later"]]
    assert z[later].mean() > 0.5


def test_adding_a_shared_effect_leaves_other_stages_unchanged(pop):
    plain = Ascertainment.from_dict({"stages": [
        {"name": "a", "base": {"rate": 0.1}},
        {"name": "b", "base": {"rate": 0.1}, "shared": [{"by": "couple", "sd": 1.0}]}]})
    more = Ascertainment.from_dict({"stages": [
        {"name": "a", "base": {"rate": 0.1}},
        {"name": "b", "base": {"rate": 0.1}, "shared": [{"by": "couple", "sd": 1.0}]},
        {"name": "c", "base": {"rate": 0.1}, "shared": [{"by": "sibship", "sd": 1.0}]}],
        "sample": ["a", "b"]})
    r1, r2 = ascertain(pop, plain, seed=5), ascertain(pop, more, seed=5)
    for s in ("a", "b"):
        np.testing.assert_array_equal(r1.passed[s], r2.passed[s])


def test_raising_the_spread_moves_people_monotonically_in_a_group_ranking(pop):
    """With one effect and a solved rate, scaling the spread keeps the group values: people with
    higher values are more likely in, and the realized rate stays the solved one."""
    for sd in (0.5, 2.0):
        r = ascertain(pop, _design([{"by": "couple", "sd": sd}], rate=0.1), seed=6,
                      keep_propensity=True)
        p = r.propensity["take_part"]
        assert abs(p.mean() - 0.1) < 1e-9
        z = shared_effects(pop, _design([{"by": "couple", "sd": sd}]), seed=6)["take_part.couple"]
        assert np.corrcoef(p, z)[0, 1] > 0.5


# --- what it does to the sample ----------------------------------------------------------------

def test_couples_join_together(pop):
    m, f = _partners(pop)
    both = {}
    for sd in (0.0, 2.5):
        d = _design([{"by": "couple", "sd": sd}], rate=0.2)
        x = []
        for s in range(1, 6):
            r = ascertain(pop, d, seed=s)
            inn = np.zeros(pop.individuals.n, dtype=bool)
            inn[r.members] = True
            x.append((inn[m] & inn[f]).mean() / (inn[m].mean() * inn[f].mean()))
        both[sd] = np.mean(x)
    assert abs(both[0.0] - 1) < 0.15     # independent: P(both) = P(one)^2
    assert both[2.5] > 2.0               # a couple effect: far more couples in together


def test_spread_by_group_variable(pop):
    """The spread of a couple effect depends on the region's cohesion: couples join together
    in cohesive regions and independently elsewhere."""
    ind = pop.individuals
    reg = np.asarray(ind.attrs["region"])
    groups = {"region": {"cohesion": {"0": 0.0, "1": 0.0, "2": 3.0, "3": 3.0}}}
    d = _design([{"by": "couple", "sd": {"on": "region.cohesion", "slope": 1.0}}],
                groups=groups, rate=0.2)
    e = shared_effects(pop, d, seed=1)["take_part.couple"]
    assert abs(e.std() - 1) < 0.05   # standardized values do not depend on the spread
    r = ascertain(pop, d, seed=1, keep_propensity=True)
    p = r.propensity["take_part"]
    calm = reg < 2
    assert np.ptp(p[calm]) < 1e-12      # spread 0: one propensity for everyone there
    assert p[~calm].std() > 0.1
    # levels instead of a slope, and a refusal when the spread is negative
    d2 = _design([{"by": "couple", "sd": {"on": "region", "levels": {"2": 3.0, "3": 3.0}}}])
    p2 = ascertain(pop, d2, seed=1, keep_propensity=True).propensity["take_part"]
    assert np.ptp(p2[calm]) < 1e-12 and p2[~calm].std() > 0.1
    bad = _design([{"by": "couple", "sd": {"on": "region.cohesion", "slope": -1.0, "base": 0.5}}],
                  groups=groups)
    with pytest.raises(ValueError, match="negative or undefined"):
        ascertain(pop, bad, seed=1)


def test_group_tables_feed_terms_and_base_rates(pop):
    reg = np.asarray(pop.individuals.attrs["region"])
    groups = {"region": {"share": {"0": 0.5, "1": 0.1, "2": 0.0, "3": 0.2},
                         "x": {"0": 1.0, "1": 0.0, "2": 0.0, "3": 0.0}}}
    d = Ascertainment.from_dict({"groups": groups, "stages": [
        {"name": "reach", "base": {"by": "region", "table": "share"}},
        {"name": "take_part", "at_risk": {"stage": "reach"}, "base": {"value": -1.0},
         "terms": [{"on": "region.x", "slope": 2.0}]}]})
    r = ascertain(pop, d, seed=2, keep_propensity=True)
    rates = [r.passed["reach"][reg == k].mean() for k in range(N_REGIONS)]
    assert abs(rates[0] - 0.5) < 0.03 and rates[2] == 0.0 and abs(rates[3] - 0.2) < 0.03
    p = r.propensity["take_part"]
    at = reg[r.at_risk["take_part"]]
    np.testing.assert_allclose(p[at == 0], 1 / (1 + np.exp(-1.0)))
    np.testing.assert_allclose(p[at != 0], 1 / (1 + np.exp(1.0)))


def test_a_level_missing_from_a_group_table_is_refused(pop):
    d = Ascertainment.from_dict({"groups": {"region": {"x": {"0": 1.0}}}, "stages": [
        {"name": "s", "base": {"rate": 0.1}, "terms": [{"on": "region.x", "slope": 1.0}]}]})
    with pytest.raises(ValueError, match="undefined"):
        ascertain(pop, d, seed=1)


def test_cohort_ascertain_with_shared_effects(pop):
    d = _design([{"by": "couple", "sd": 1.0}])
    c = pop.cohort(idx=np.arange(pop.individuals.n // 2))
    out = c.ascertain(d, seed=3)
    assert 0 < out.n < c.n
    assert isinstance(Shared.from_dict({"by": "couple", "sd": 1.0}), Shared)


def test_record_and_card_list_shared_effects(pop):
    d = _design([{"by": "couple", "sd": 1.0}, {"by": "kinship", "variance": 0.1}])
    r = ascertain(pop, d, seed=1)
    card = r.card()
    assert "shared:couple" in card and "shared:kinship" in card


def test_record_reports_intercepts_of_a_named_group_table(pop):
    groups = {"region": {"share": {"0": 0.5, "1": 0.1, "2": 0.0, "3": 0.2}}}
    d = Ascertainment.from_dict({"groups": groups, "stages": [
        {"name": "reach", "base": {"by": "region", "table": "share"}}]})
    r = ascertain(pop, d, seed=2)
    assert set(r.solved["reach"]["intercept"]) == {"0", "1", "2", "3"}
