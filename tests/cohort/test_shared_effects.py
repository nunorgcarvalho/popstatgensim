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
from popstatgensim.core.errors import SpecError

from helpers.ukb import ukb_population, ukb_simulation

N_REGIONS = 4


@pytest.fixture(scope="module")
def pop():
    p = ukb_population(100, genome=psg.GenomeMap.human_like(50), seed=31, version=2,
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


def test_design_refuses_unknown_group_variables_and_mismatched_names(pop):
    # a variable the design does not define is read from the population when the design runs;
    # one that neither defines is refused then
    unknown = [
        _design([{"by": "couple", "sd": {"on": "community.cohesion", "slope": 1.0}}]),
        Ascertainment.from_dict({"stages": [{"name": "s", "base": {"rate": 0.1}, "terms": [
            {"on": "region.cohesion", "slope": 0.1}]}]}),
        Ascertainment.from_dict({"stages": [{"name": "s", "base": {"by": "deme",
                                                                   "table": "share"}}]})]
    for d in unknown:
        with pytest.raises(ValueError, match="neither the design's groups"):
            ascertain(pop, d, seed=1)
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


# --- two groupings at once ---------------------------------------------------------------------

N_DEMES = 4
CROSS = "community×nuclear_family"   # the pair is sorted


@pytest.fixture(scope="module")
def demes_pop():
    """A UK Biobank-like population in four communities (islands; a quarter of adults mate
    outside their birth community, so some parents and children live apart)."""
    from popstatgensim.population import Structure

    sim = ukb_simulation(2)
    fam = sim.population_profile.family
    n = sim.population_size(100)
    s = Structure.islands(N_DEMES, n=n // N_DEMES, m=0.3)
    pop = psg.Population(genome=psg.GenomeMap.human_like(50),
                         founders=psg.founders.Independent(n=n), mating=fam.mating(),
                         birth_years=fam.birth_year_model(), structure=s,
                         deme_map=np.full((1, N_DEMES), 1 / N_DEMES), seed=31)
    return pop.run(5)


def _child_mother(pop):
    mo = np.asarray(pop.individuals.mother)
    kids = np.flatnonzero(mo >= 0)
    dm = np.asarray(pop.individuals.deme)
    return kids, mo[kids], dm[kids] == dm[mo[kids]]


def test_crossed_effect_in_the_language():
    d = Ascertainment.from_yaml("""
ascertainment:
  groups: {community: {cohesion: {0: 0.2, 1: 1.5}}}
  stages:
    - name: take_part
      base: {rate: 0.05}
      shared:
        - {by: [nuclear_family, community], sd: {base: 0.3, on: community.cohesion, slope: 0.8}}
        - {by: [couple, region], variance: 0.5}
        - {by: [sibship], sd: 1.0}
""")
    a, b, c = d.stage("take_part").shared
    assert a.by == ("community", "nuclear_family") and a.label == CROSS
    assert a.key("take_part") == f"take_part.{CROSS}"
    assert b.groupings == ("couple", "region")   # already sorted
    assert c.by == "sibship"   # a one-element list is the grouping itself
    again = Ascertainment.from_dict(d.to_dict())
    assert again == d and again.digest() == d.digest()
    assert d.to_dict()["stages"][0]["shared"][0]["by"] == ["community", "nuclear_family"]
    single = Ascertainment.from_dict({"stages": [{"name": "s", "base": {"rate": 0.1},
                                                  "shared": [{"by": "sibship", "sd": 1.0}]}]})
    listed = Ascertainment.from_dict({"stages": [{"name": "s", "base": {"rate": 0.1},
                                                  "shared": [{"by": ["sibship"], "sd": 1.0}]}]})
    assert listed.digest() == single.digest()
    def one(by):
        return Ascertainment.from_dict({**d.to_dict(), "stages": [{
            **d.to_dict()["stages"][0], "shared": [{"by": by, "sd": 1.0}]}]})
    assert one(["community", "nuclear_family"]) == one(["nuclear_family", "community"])
    assert (one(["community", "nuclear_family"]).digest()
            == one(["nuclear_family", "community"]).digest())


@pytest.mark.parametrize("by, match", [
    (["kinship", "community"], "cannot be crossed"),
    (["community", "community"], "must differ"),
    (["community", "deme"], "must differ"),
    (["couple", "sibship", "community"], "one grouping or a pair"),
    (["household", "community"], "not supported yet"),
    ([], "needs by="),
])
def test_crossed_effect_refusals(by, match):
    with pytest.raises(SpecError, match=match):
        Stage.from_dict({"name": "s", "base": {"rate": 0.1},
                         "shared": [{"by": by, "sd": 1.0}]})


def test_crossed_effect_refuses_kinship_options_and_mismatched_names():
    with pytest.raises(SpecError, match="options of by: kinship"):
        Stage.from_dict({"name": "s", "base": {"rate": 0.1}, "shared": [
            {"by": ["couple", "community"], "sd": 1.0, "base_generation": 2}]})
    with pytest.raises(SpecError, match="differ in grouping"):
        _design([{"by": ["nuclear_family", "community"], "sd": 1.0, "name": "family"}], extra=[
            {"name": "later", "base": {"rate": 0.1},
             "shared": [{"by": "nuclear_family", "sd": 1.0, "name": "family"}]}])
    # one name in two stages with the same pair shares its values
    _design([{"by": ["nuclear_family", "community"], "sd": 1.0, "name": "family"}], extra=[
        {"name": "later", "base": {"rate": 0.1},
         "shared": [{"by": ["nuclear_family", "community"], "sd": 2.0, "name": "family"}]}])


def test_relatives_share_values_only_within_a_community(demes_pop):
    """Parent and child in different communities are uncorrelated; in the same community they
    are correlated as under nuclear_family alone (one community per person, so each crossed
    group stands for one family)."""
    kids, mothers, same = _child_mother(demes_pop)
    assert same.sum() > 2000 and (~same).sum() > 2000
    zc, zn = [], []
    for s in range(1, 41):
        e = shared_effects(demes_pop, _design([{"by": ["nuclear_family", "community"], "sd": 1.0},
                                               {"by": "nuclear_family", "sd": 1.0}]), seed=s)
        zc.append(e[f"take_part.{CROSS}"])
        zn.append(e["take_part.nuclear_family"])
    zc, zn = np.stack(zc), np.stack(zn)
    assert abs(zc.mean()) < 0.02 and abs(zc.std() - 1) < 0.02   # every person's spread is 1
    rc = (zc[:, kids] * zc[:, mothers]).mean(axis=0)
    rn = (zn[:, kids] * zn[:, mothers]).mean(axis=0)
    assert abs(rc[~same].mean()) < 0.02
    assert rn[same].mean() > 0.4
    assert abs(rc[same].mean() - rn[same].mean()) < 0.03
    # full siblings are born in one community, so they share the crossed value of their family
    # of origin exactly when neither has a family of their own
    um, uf = np.asarray(demes_pop.unions.mother), np.asarray(demes_pop.unions.father)
    n_fam = np.bincount(np.concatenate([um, uf]), minlength=demes_pop.individuals.n)
    u = np.asarray(demes_pop.individuals.union)
    lone = np.flatnonzero((u >= 0) & (n_fam == 0))
    order = np.argsort(u[lone], kind="stable")
    a, b = lone[order][:-1], lone[order][1:]
    sib = u[a] == u[b]
    assert sib.sum() > 100
    np.testing.assert_array_equal(zc[:, a[sib]], zc[:, b[sib]])


def test_crossed_values_are_keyed_by_the_pair_of_ids(demes_pop):
    """A child with no family of their own has one crossed group, (parents, community): their
    value is the keyed normal of that pair of ids. Adding effects or stages, or changing the
    universe, leaves it unchanged."""
    from popstatgensim.cohort.ascertainment import _LEVEL, _PAIR, _keyed_normal, _root

    ind = demes_pop.individuals
    one = _design([{"by": ["nuclear_family", "community"], "sd": 1.0}])
    more = _design([{"by": "couple", "sd": 1.0},
                    {"by": ["nuclear_family", "community"], "sd": 0.4},
                    {"by": ["couple", "community"], "sd": 1.0}], extra=[
        {"name": "later", "base": {"rate": 0.2},
         "shared": [{"by": ["sibship", "community"], "sd": 1.0}]}])
    a = shared_effects(demes_pop, one, seed=7)[f"take_part.{CROSS}"]
    b = shared_effects(demes_pop, more, seed=7)[f"take_part.{CROSS}"]
    np.testing.assert_array_equal(a, b)
    sub = np.sort(np.random.default_rng(2).choice(ind.n, 700, replace=False))
    c = shared_effects(demes_pop, one, seed=7, universe=sub)[f"take_part.{CROSS}"]
    np.testing.assert_array_equal(c, a[sub])
    um, uf = np.asarray(demes_pop.unions.mother), np.asarray(demes_pop.unions.father)
    n_fam = np.bincount(np.concatenate([um, uf]), minlength=ind.n)
    mo, fa, dm = np.asarray(ind.mother), np.asarray(ind.father), np.asarray(ind.deme)
    kids = np.flatnonzero((mo >= 0) & (fa >= 0) & (n_fam == 0))[:500]
    root = _root(7, "ascertainment", f"take_part.{CROSS}")
    pair, level = np.full(kids.size, _PAIR), np.full(kids.size, _LEVEL)
    zero = np.zeros(kids.size, dtype=np.int64)
    expect = _keyed_normal(root, level, dm[kids], zero, pair, mo[kids], fa[kids])
    np.testing.assert_array_equal(a[kids], expect)
    # the order of the two groupings does not matter: same values under an explicit name
    swapped = _design([{"by": ["community", "nuclear_family"], "sd": 1.0, "name": CROSS}])
    named = _design([{"by": ["nuclear_family", "community"], "sd": 1.0, "name": CROSS}])
    np.testing.assert_array_equal(shared_effects(demes_pop, swapped, seed=7)[CROSS],
                                  shared_effects(demes_pop, named, seed=7)[CROSS])


def test_crossed_effect_order_of_the_pair_is_irrelevant(demes_pop):
    """Both spellings: same default name, values, digest, record and card."""
    ab = _design([{"by": ["nuclear_family", "community"], "sd": 1.0}], rate=0.2)
    ba = _design([{"by": ["community", "nuclear_family"], "sd": 1.0}], rate=0.2)
    assert ab == ba and ab.digest() == ba.digest()
    za, zb = shared_effects(demes_pop, ab, seed=7), shared_effects(demes_pop, ba, seed=7)
    assert list(za) == list(zb) == [f"take_part.{CROSS}"]
    np.testing.assert_array_equal(za[f"take_part.{CROSS}"], zb[f"take_part.{CROSS}"])
    ra, rb = ascertain(demes_pop, ab, seed=7), ascertain(demes_pop, ba, seed=7)
    np.testing.assert_array_equal(ra.included_by, rb.included_by)
    assert ra.card() == rb.card() and f"shared:{CROSS}" in ra.card()
    assert ra.to_record(demes_pop).info == rb.to_record(demes_pop).info


def test_crossed_effect_with_several_families(demes_pop):
    """A parent with a family of origin and one of their own, in one community, has two crossed
    groups: the sum over sqrt(2) rule gives them spread 1 as for nuclear_family alone."""
    ind = demes_pop.individuals
    d = _design([{"by": ["nuclear_family", "community"], "sd": 1.0}])
    z = np.stack([shared_effects(demes_pop, d, seed=s)[f"take_part.{CROSS}"]
                  for s in range(1, 16)])
    um, uf = np.asarray(demes_pop.unions.mother), np.asarray(demes_pop.unions.father)
    pairs = np.unique(np.column_stack([um, uf]), axis=0)
    n_fam = np.bincount(pairs.ravel(), minlength=ind.n)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    k = n_fam + ((mo >= 0) & (fa >= 0))
    for kk in (1, 2, 3):
        sel = k == kk
        assert sel.sum() > 200
        assert abs(z[:, sel].std() - 1) < 0.03, kk


def test_crossed_spread_reads_the_named_grouping(demes_pop):
    """A spread on community.cohesion: no family effect in communities 0 and 1, a strong one in
    2 and 3."""
    dm = np.asarray(demes_pop.individuals.deme)
    groups = {"community": {"cohesion": {"0": 0.0, "1": 0.0, "2": 2.0, "3": 2.0}}}
    d = _design([{"by": ["nuclear_family", "community"],
                  "sd": {"on": "community.cohesion", "slope": 1.0}}], groups=groups, rate=0.2)
    r = ascertain(demes_pop, d, seed=1, keep_propensity=True)
    p = r.propensity["take_part"]
    calm = dm < 2
    assert np.ptp(p[calm]) < 1e-12 and p[~calm].std() > 0.1
    assert abs(p.mean() - 0.2) < 1e-9


def test_same_community_share_of_sampled_relatives_rises_with_sd(demes_pop):
    """The share of sampled parent and child pairs who live in one community: the population's
    share without the effect, higher with it (families take part together only when near)."""
    kids, mothers, same = _child_mother(demes_pop)
    share = {}
    for sd in (0.0, 1.5, 3.0):
        d = _design([{"by": ["nuclear_family", "community"], "sd": sd}], rate=0.2)
        x = []
        for s in range(1, 6):
            inn = np.zeros(demes_pop.individuals.n, dtype=bool)
            inn[ascertain(demes_pop, d, seed=s).members] = True
            x.append(same[inn[kids] & inn[mothers]].mean())
        share[sd] = np.mean(x)
    assert abs(share[0.0] - same.mean()) < 0.03
    assert share[0.0] < share[1.5] < share[3.0]
    assert share[3.0] - share[0.0] > 0.08
    # the family effect alone raises how often both are in, not where they live
    d = _design([{"by": "nuclear_family", "sd": 3.0}], rate=0.2)
    x = []
    for s in range(1, 6):
        inn = np.zeros(demes_pop.individuals.n, dtype=bool)
        inn[ascertain(demes_pop, d, seed=s).members] = True
        x.append(same[inn[kids] & inn[mothers]].mean())
    assert abs(np.mean(x) - same.mean()) < 0.03


def test_record_and_card_list_crossed_effects(demes_pop):
    d = _design([{"by": ["nuclear_family", "community"], "sd": 1.0}])
    r = ascertain(demes_pop, d, seed=1)
    assert f"shared:{CROSS}" in r.card()
    rec = r.to_record(demes_pop)
    assert rec.info["stages"][0]["terms"] == [f"shared:{CROSS}"]
    assert rec.info["digest"] == d.digest()


def test_kinship_liability_gives_identical_twins_one_value():
    """Audit batch 5, #12: a second identical twin takes its co-twin's kinship liability
    (independent Mendelian deviations gave MZ pairs a correlation of 1/2), and the twins'
    children are related like full sibs' children through it."""
    from popstatgensim.cohort.ascertainment import _kinship_liability

    pop = psg.Population(genome=psg.GenomeMap.uniform(50), founders=psg.founders.Independent(n=300),
                         mating=psg.Mating(twins=psg.mating.Twins(mz=0.4, dz=0.0)),
                         traits=None, seed=6).run(3)
    ped = pop.pedigree
    assert ped.mz_alias is not None
    second = np.flatnonzero(ped.mz_alias != np.arange(ped.n))
    a = _kinship_liability(pop, 11, None, True)
    np.testing.assert_array_equal(a[second], a[ped.mz_alias[second]])
