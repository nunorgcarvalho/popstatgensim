"""The ascertainment stage language (cohort/ascertainment.py): per-person random numbers, solved
rates, match, exact n, referral in two passes; and, through the deprecated compatibility path,
the presets reproduce the members drawn before the stage language."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from helpers.legacy_sampling import legacy_sample
from popstatgensim.cohort import (Ascertainment, SamplingDesign, Stage, ascertain,
                                  sample_cohort)
from popstatgensim.cohort.ascertainment import (AtRisk, Base, Draw, Levels, Match,
                                                RelativesIn, Slope, Term, Values,
                                                require_per_person)
from popstatgensim.cohort._legacy_sampling import legacy_cohort_ascertain, legacy_sample_cohort
from popstatgensim.cohort.sampling import DESIGNS
from popstatgensim import profiles
from popstatgensim.core.errors import SpecError

from helpers.ukb import ukb_population, ukb_sampling_design

#: The UK Biobank-like designs of versions 1 and 2, as `SamplingDesign`s.
V1 = ukb_sampling_design(1)
V2 = ukb_sampling_design(2)

DECILES = (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971)


@pytest.fixture(scope="module", params=[1, 2])
def pop(request):
    v = request.param
    return ukb_population(150, genome=psg.GenomeMap.human_like(50), seed=10 + v,
                          version=v, generations=6)


@pytest.fixture(scope="module")
def pop1():
    return ukb_population(150, genome=psg.GenomeMap.human_like(50), seed=21, generations=6,
                          version=2)


def _variants():
    v2 = V2
    return [SamplingDesign.preset(n) for n in DESIGNS] + [V1, V2,
        v2.replace(n=40, fraction=0.0),
        v2.replace(year_quantiles=None, n=40),
        v2.replace(enrich_siblings=0.3, enrich_parent_offspring=0.0, enrich_mates=0.0),
        v2.replace(enrich_siblings=0.0, enrich_parent_offspring=0.0, enrich_mates=0.5),
        SamplingDesign(fraction=0.05, enrich=0.2),
        SamplingDesign(birth_window=(1950, 1960), fraction=0.3, enrich_mates=0.4),
    ]


# --- the presets, and the members drawn before the stage language ---------------------------

@pytest.mark.parametrize("seed", [None, 1, 7])
def test_legacy_numbers_reproduce_the_old_members(pop, seed):
    """The engine is the old code: given the old order of random numbers (a deprecated, private
    path), every preset and variant draws exactly the old members."""
    for d in _variants():
        with pytest.warns(DeprecationWarning, match="removed"):
            sc = legacy_sample_cohort(pop, d, seed=seed)
        members, enriched, n_eligible = legacy_sample(pop, d, seed=seed)
        np.testing.assert_array_equal(sc.cohort.idx, members, err_msg=repr(d))
        np.testing.assert_array_equal(sc.enriched, enriched, err_msg=repr(d))
        assert sc.n_eligible == n_eligible
        assert sc.result.uniforms == "at_risk"


def test_presets_draw_what_they_did_in_distribution(pop):
    """Per-person numbers change the members under a seed, not the design: the base draw's size
    is binomial(eligible, fraction) and the referral stages add relatives of the right kinds."""
    d = V2
    sizes, old = [], []
    for seed in range(1, 9):
        sc = sample_cohort(pop, d, seed=seed)
        assert sc.result.uniforms == "per_person"
        sizes.append((~sc.enriched).sum())
        old.append((~legacy_sample(pop, d, seed=seed)[1]).sum())
        n_e = sc.n_eligible
    sd = np.sqrt(n_e * d.fraction * (1 - d.fraction))
    assert abs(np.mean(sizes) - n_e * d.fraction) < 4 * sd / np.sqrt(len(sizes))
    assert abs(np.mean(sizes) - np.mean(old)) < 4 * sd * np.sqrt(2 / len(sizes))
    a = sample_cohort(pop, "dense", seed=3)
    b = sample_cohort(pop, "dense", seed=3)
    np.testing.assert_array_equal(a.cohort.idx, b.cohort.idx)          # reproducible
    assert not np.array_equal(a.cohort.idx, sample_cohort(pop, "dense", seed=4).cohort.idx)


def test_preset_names_and_dicts_go_through_the_engine(pop1):
    a = sample_cohort(pop1, V1, seed=2)
    b = sample_cohort(pop1, V1.to_ascertainment(), seed=2)
    c = sample_cohort(pop1, V1.to_dict(), seed=2)
    d = sample_cohort(pop1, V1.to_ascertainment().to_dict(), seed=2)
    e = sample_cohort(pop1, "ascertainment:ukb_like@1", seed=2)     # the profile: same design
    for x in (b, c, d, e):
        np.testing.assert_array_equal(a.cohort.idx, x.cohort.idx)
    assert a.result.counts()["eligible"]["passed"] == a.n_eligible
    assert a.result.uniforms == "per_person"
    assert a.result.rule == {"eligible": "filter", "base": "independent",
                             "relatives": "independent", "mates": "independent"}
    p = sample_cohort(pop1, "sparse_window", seed=2)                  # a preset by name
    for x in (Ascertainment.preset("sparse_window"), DESIGNS["sparse_window"]):
        np.testing.assert_array_equal(p.cohort.idx, sample_cohort(pop1, x, seed=2).cohort.idx)


def test_cohort_ascertain(pop1):
    rng = np.random.default_rng(0)
    c = pop1.cohort(idx=rng.permutation(pop1.individuals.n)[:500])   # not in index order
    p = rng.uniform(size=c.n)
    for prob in (0.3, p, lambda co: p):
        for seed in (None, 4):
            with pytest.warns(DeprecationWarning):
                got = legacy_cohort_ascertain(c, prob, seed=seed)       # the old members
            r = (np.random.default_rng(seed) if seed is not None
                 else pop1.streams.get("cohort:ascertain", c.n))
            want = c.idx[r.random(c.n) < np.broadcast_to(p if not np.isscalar(prob) else prob,
                                                         (c.n,))]
            np.testing.assert_array_equal(got.idx, want)
    # per-person: a member keeps its draw in any cohort it belongs to, and order is kept
    sub = c.subset(np.arange(0, c.n, 2))
    assert set(sub.ascertain(0.3).idx) == set(c.ascertain(0.3).idx) & set(sub.idx)
    kept = c.ascertain(0.5, seed=9).idx
    np.testing.assert_array_equal(kept, c.idx[np.isin(c.idx, kept)])
    np.testing.assert_array_equal(c.ascertain(0.5, seed=9).idx,
                                  c.ascertain(0.5, rng=np.random.default_rng(9)).idx)
    n = np.mean([c.ascertain(0.3, seed=s).n for s in range(20)])
    assert abs(n - 0.3 * c.n) < 4 * np.sqrt(c.n * 0.21 / 20)


def test_cohort_ascertain_takes_a_design(pop1):
    c = pop1.cohort(idx=np.arange(0, pop1.individuals.n, 3))
    d = Ascertainment(stages=(Stage(name="s", link="identity", base=Base(value=0.4)),))
    sub = c.ascertain(d, seed=3)
    assert set(sub.idx) <= set(c.idx) and 0 < sub.n < c.n
    with pytest.raises(ValueError, match="seed"):
        c.ascertain(d, rng=np.random.default_rng(1))


def test_legacy_cap_is_refused_and_per_person_solves_the_rate(pop1):
    d = SamplingDesign(birth_window=(1937, 1970), fraction=0.9, year_quantiles=DECILES)
    with pytest.raises(ValueError, match="capped"), pytest.warns(DeprecationWarning):
        legacy_sample_cohort(pop1, d, seed=1)
    # with a match alone, capping means the target is out of reach
    with pytest.raises(ValueError, match="cannot both be met"):
        sample_cohort(pop1, d, seed=1)
    # with other terms the rate is solved under the cap
    st = Stage(name="s", at_risk=AtRisk(birth_year=(None, None)), link="log",
               base=Base(rate=0.6), terms=(Slope(on="birth_year", slope=-0.2, center=1960.0),))
    res = ascertain(pop1, Ascertainment(stages=(st,)), seed=1, keep_propensity=True)
    assert res.propensity["s"].mean() == pytest.approx(0.6, abs=1e-9)
    assert res.propensity["s"].max() == 1.0


# --- the specification ------------------------------------------------------------------------

YAML = """
ascertainment:
  name: example
  stages:
    - name: eligible
      at_risk: {birth_year: [1937, 1970]}
    - name: take_part
      at_risk: {stage: eligible}
      base: {rate: 0.05}
      terms:
        - {on: birth_year, match: {quantiles: [1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971]}}
        - {on: sex, levels: {female: 0.24}}
    - name: referred
      at_risk: {stage: eligible, relative_of: take_part, relations: [full_siblings, parent_offspring, mates]}
      link: noisy_or
      draw: independent
      terms:
        - {on: relatives_in, relation: full_siblings, prob: 0.05}
        - {on: relatives_in, relation: parent_offspring, prob: 0.02}
        - {on: relatives_in, relation: mates, prob: 0.3, of: [take_part, referred]}
  sample: [take_part, referred]
"""


def test_yaml_and_round_trip(pop1):
    d = Ascertainment.from_yaml(YAML)
    assert [s.name for s in d.stages] == ["eligible", "take_part", "referred"]
    assert isinstance(d.stage("take_part").terms[0], Match)
    assert isinstance(d.stage("take_part").terms[1], Levels)
    assert d.stage("referred").self_referral
    assert Ascertainment.from_dict(d.to_dict()) == d
    assert d.digest() == Ascertainment.from_dict(d.to_dict()).digest()
    assert d.digest() != d.replace(name="other").digest()
    res = ascertain(pop1, d, seed=5)
    assert res.uniforms == "per_person" and res.members.size > 0
    assert set(np.unique(res.included_by)) <= {0, 1}
    assert Term.from_dict({"on": "trait", "name": "y", "slope": 0.3}) == Slope(
        on="trait", name="y", slope=0.3)


@pytest.mark.parametrize("bad, msg", [
    ({"stages": [{"name": "a", "at_risk": {"stage": "b"}}]}, "not an earlier stage"),
    ({"stages": [{"name": "a"}, {"name": "a"}]}, "unique"),
    ({"stages": [{"name": "a"}], "uniforms": "at_risk"}, "unknown key"),
    ({"stages": [{"name": "a", "link": "noisy_or", "terms": [{"on": "sex", "slope": 1}]}]},
     "only relatives_in"),
    ({"stages": [{"name": "a"}, {"name": "b", "at_risk": {"relative_of": "a",
                                                          "relations": "cousins_x"}}]},
     "unknown relation"),
    ({"stages": [{"name": "a", "base": {"rate": 0.1, "value": 0.0}}]}, "exactly one"),
    ({"stages": [{"name": "a"}], "sample": ["z"]}, "not a stage"),
    ({"stages": [{"name": "a", "link": "identity",
                  "terms": [{"on": "birth_year", "match": {"quantiles": [1, 2]}}]}]}, "match"),
])
def test_validation(bad, msg):
    with pytest.raises(SpecError, match=msg):
        Ascertainment.from_dict(bad)


# --- per-person random numbers ----------------------------------------------------------------

def _logit(rate=0.1, name="draw", at_risk=None, terms=()):
    return Stage(name=name, at_risk=at_risk or AtRisk(birth_year=(None, None)),
                 base=Base(rate=rate), terms=terms)


def test_numbers_are_keyed_by_person_and_stage_name(pop1):
    d = Ascertainment(stages=(_logit(),))
    other = Stage(name="other", link="identity", base=Base(value=0.5))
    a = ascertain(pop1, d, seed=3)
    b = ascertain(pop1, d.replace(stages=(other, *d.stages), sample="draw"), seed=3)
    np.testing.assert_array_equal(a.members, b.members)        # an added stage changes nothing
    # the same person keeps its number on another universe (not keyed by array position)
    e = Ascertainment(stages=(Stage(name="draw", link="identity", base=Base(value=0.3)),))
    full = ascertain(pop1, e, seed=3).members
    sub_u = np.random.default_rng(1).permutation(pop1.individuals.n)[:3000]
    sub = ascertain(pop1, e, seed=3, universe=sub_u).members
    assert set(sub) == set(full) & set(sub_u)
    renamed = ascertain(pop1, Ascertainment(stages=(_logit(name="renamed"),)), seed=3)
    assert not np.array_equal(renamed.members, a.members)


def test_a_larger_rate_only_adds_people(pop1):
    terms = (Slope(on="birth_year", slope=-0.05, center=1955.0),)
    prev = None
    for r in (0.02, 0.05, 0.1, 0.3):
        m = set(ascertain(pop1, Ascertainment(stages=(_logit(r, terms=terms),)), seed=8).members)
        assert prev is None or prev <= m
        prev = m


def test_rate_is_solved_on_the_at_risk_set(pop1):
    d = Ascertainment(stages=(_logit(0.07, terms=(Slope(on="birth_year", slope=-0.05,
                                                        center=1955.0),)),))
    res = ascertain(pop1, d, seed=1, keep_propensity=True)
    p = res.propensity["draw"]
    assert p.mean() == pytest.approx(0.07, abs=1e-9)
    years = np.asarray(pop1.individuals.attrs["birth_year"])[res.universe[res.at_risk["draw"]]]
    assert np.corrcoef(p, years)[0, 1] < 0                      # older people more likely
    # a rate per level
    t = Stage(name="draw", at_risk=AtRisk(birth_year=(None, None)), link="probit",
              base=Base(by="sex", table={"female": 0.2, "male": 0.05}))
    res = ascertain(pop1, Ascertainment(stages=(t,)), seed=1, keep_propensity=True)
    sex = np.asarray(pop1.individuals.sex)[res.universe[res.at_risk["draw"]]]
    p = res.propensity["draw"]
    assert p[sex == 0].mean() == pytest.approx(0.2, abs=1e-9)
    assert p[sex == 1].mean() == pytest.approx(0.05, abs=1e-9)


def test_match_is_raked_under_logit_with_other_terms(pop1):
    stage = Stage(name="draw", at_risk=AtRisk(birth_year=(1937, 1970)), base=Base(rate=0.1),
                  terms=(Match(on="birth_year", quantiles=DECILES),
                         Levels(on="sex", levels={"female": 0.5})))
    res = ascertain(pop1, Ascertainment(stages=(stage,)), seed=1, keep_propensity=True)
    p = res.propensity["draw"]
    assert p.mean() == pytest.approx(0.1, abs=1e-9)
    years = np.floor(np.asarray(pop1.individuals.attrs["birth_year"])[
        res.universe[res.at_risk["draw"]]])
    k, target = stage.terms[0].bins(type("C", (), {"variable": lambda self, *a: years})())
    have = np.bincount(k[k >= 0], minlength=target.size) > 0
    t = np.where(have, target, 0) / np.where(have, target, 0).sum()
    s = np.bincount(k[k >= 0], weights=p[k >= 0], minlength=target.size) / p.sum()
    np.testing.assert_allclose(s, t, atol=1e-8)


def test_exact_n_ranks_by_the_propensity(pop1):
    def run(n):
        st = Stage(name="draw", at_risk=AtRisk(birth_year=(None, None)), base=Base(rate=0.1),
                   terms=(Slope(on="birth_year", slope=-0.05, center=1955.0),), draw=Draw(n=n))
        return ascertain(pop1, Ascertainment(stages=(st,)), seed=2, keep_propensity=True)

    a, b = run(100), run(300)
    assert a.members.size == 100 and b.members.size == 300
    assert set(a.members) <= set(b.members)                     # nested in n
    assert a.rule["draw"] == "exact_n"
    assert a.propensity["draw"].mean() == pytest.approx(0.1, abs=1e-9)   # the propensity, not n/k
    q = Stage(name="draw", at_risk=AtRisk(birth_year=(None, None)), base=Base(rate=0.1),
              draw=Draw(by="sex", quota={"female": 30, "male": 20}))
    res = ascertain(pop1, Ascertainment(stages=(q,)), seed=2)
    sex = np.asarray(pop1.individuals.sex)[res.members]
    assert (sex == 0).sum() == 30 and (sex == 1).sum() == 20 and res.rule["draw"] == "quota"


# --- referral -----------------------------------------------------------------------------------

def _referral(log_odds=1.5, mates_prob=0.4):
    risk = AtRisk(birth_year=(1937, 1970))
    take = Stage(name="take_part", at_risk=risk, base=Base(rate=0.05),
                 terms=(RelativesIn(relation=("full_siblings", "mates"), log_odds=log_odds,
                                    of="take_part"),))
    return take, Stage(name="mates", link="noisy_or",
                       at_risk=AtRisk(birth_year=(1937, 1970), relative_of="take_part",
                                      relations="mates"),
                       terms=(RelativesIn(relation="mates", prob=mates_prob),))


def test_referral_within_a_stage_only_adds_and_is_order_free(pop1):
    take, mates = _referral()
    first = ascertain(pop1, Ascertainment(stages=(take.replace(terms=()),)), seed=4).members
    full = ascertain(pop1, Ascertainment(stages=(take,)), seed=4).members
    assert set(first) < set(full)                                # the second pass only adds
    perm = np.random.default_rng(0).permutation(pop1.individuals.n)
    shuffled = ascertain(pop1, Ascertainment(stages=(take,)), seed=4, universe=perm).members
    assert set(shuffled) == set(full)                            # no visiting order
    none = ascertain(pop1, Ascertainment(stages=(_referral(log_odds=0.0)[0],)), seed=4).members
    np.testing.assert_array_equal(none, first)
    with pytest.raises(SpecError, match="independently"):
        take.replace(draw=Draw(n=10))


def test_referral_from_an_earlier_stage(pop1):
    take, mates = _referral()
    res = ascertain(pop1, Ascertainment(stages=(take, mates), sample=("take_part", "mates")),
                    seed=4)
    added = res.members[res.included_by == 1]
    assert added.size > 0
    assert not set(added) & set(res.universe[res.passed["take_part"]])
    um, uf = np.asarray(pop1.unions.mother), np.asarray(pop1.unions.father)
    took = np.zeros(pop1.individuals.n, bool)
    took[res.universe[res.passed["take_part"]]] = True
    has_mate_in = np.zeros(pop1.individuals.n, bool)
    has_mate_in[um[took[uf]]] = True
    has_mate_in[uf[took[um]]] = True
    assert has_mate_in[added].all()


# --- filters and refusals ---------------------------------------------------------------------

def test_filters(pop1):
    ind = pop1.individuals
    gens = np.asarray(ind.generation)
    st = Stage(name="f", at_risk=AtRisk(generation=(-1,), sex="female"))
    res = ascertain(pop1, Ascertainment(stages=(st,)))
    assert res.rule["f"] == "filter"
    assert (gens[res.members] == gens.max()).all()
    assert (np.asarray(ind.sex)[res.members] == 0).all()
    st = Stage(name="f", at_risk=AtRisk(attribute={"birth_year": (1950, None)}))
    yr = np.asarray(ind.attrs["birth_year"])[ascertain(pop1, Ascertainment(stages=(st,))).members]
    assert (yr >= 1950).all()
    c = pop1.cohort(idx=np.flatnonzero(gens == gens.max())[:300])
    un = c.ascertain(Ascertainment(stages=(Stage(name="u", at_risk=AtRisk(unrelated={})),)))
    np.testing.assert_array_equal(un.idx, c.unrelated().idx)
    wp = c.ascertain(Ascertainment(stages=(Stage(name="w", at_risk=AtRisk(with_parents=True)),)))
    np.testing.assert_array_equal(wp.idx, c.with_parents()[0].idx)


def test_values_term_and_refusal_of_legacy_numbers(pop1):
    v = np.zeros(pop1.individuals.n)
    v[:100] = 1.0
    d = Ascertainment(stages=(Stage(name="v", link="identity", terms=(Values(values=v),)),))
    np.testing.assert_array_equal(ascertain(pop1, d, seed=1).members, np.arange(100))
    require_per_person(ascertain(pop1, d, seed=1), "a stress design")
    with pytest.warns(DeprecationWarning):
        old = legacy_sample_cohort(pop1, "dense", seed=1)
    with pytest.raises(ValueError, match="reshuffles"):
        require_per_person(old.result, "a stress design")


def test_a_stage_with_nobody_at_risk_draws_nobody(pop1):
    d = SamplingDesign(birth_window=(1500, 1501), fraction=0.1, year_quantiles=DECILES,
                       enrich=0.5, enrich_mates=0.5)
    sc = sample_cohort(pop1, d, seed=1)
    assert sc.cohort.n == 0 and sc.n_eligible == 0
    with pytest.raises(ValueError, match="cannot recruit"):
        sample_cohort(pop1, d.replace(n=5), seed=1)
    with pytest.raises(ValueError, match="inside"):     # people at risk, none in the target
        sample_cohort(pop1, d.replace(birth_window=(1900, 1920)), seed=1)


def test_indexed_uniforms_bit_identical_to_full_draw():
    """PSGS-E8: `_indexed_uniforms` is bit-identical to `rng.random(N)[idx]` (including post-call
    bit-generator state) across PCG64/PCG64DXSM/Philox/MT19937, empty/boundary/duplicate/sparse
    indices, and buffered uint32 state."""
    from popstatgensim.cohort.ascertainment import _indexed_uniforms

    N = 10_000
    cases = [
        np.array([], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([N - 1], dtype=np.int64),
        np.array([7500, 7501, 8000, 7500, 9123], dtype=np.int64),
        np.array([0, 5000, N - 1], dtype=np.int64),
        np.arange(9000, N, dtype=np.int64),
    ]
    for bg_cls in (np.random.PCG64, np.random.PCG64DXSM, np.random.Philox, np.random.MT19937):
        for idx in cases:
            r1 = np.random.Generator(bg_cls(42))
            r2 = np.random.Generator(bg_cls(42))
            ref = r1.random(N)[idx]
            got = _indexed_uniforms(r2, N, idx)
            assert np.array_equal(got, ref)
            assert np.array_equal(r2.random(8), r1.random(8))
    # Buffered has_uint32=1 on PCG64 preserves exact post-call integers too
    r1 = np.random.Generator(np.random.PCG64(99))
    r2 = np.random.Generator(np.random.PCG64(99))
    _ = r1.integers(0, 100, dtype=np.int32)
    _ = r2.integers(0, 100, dtype=np.int32)
    idx = np.array([3000, 4500, 6000], dtype=np.int64)
    assert np.array_equal(_indexed_uniforms(r2, N, idx), r1.random(N)[idx])
    assert r2.integers(0, 100, dtype=np.int32) == r1.integers(0, 100, dtype=np.int32)


@pytest.mark.parametrize("link", ["probit", "logit"])
@pytest.mark.parametrize("rate", [0.2, 0.05, 0.01])
def test_match_raking_converges_at_low_rates(pop1, link, rate):
    """Audit batch 5, #1: under the probit link the unit raking step diverged at rates below
    about 6% (rate 0.01 gave a mean propensity of 0.5 and no women); the damped step reaches
    the rate and the match target."""
    st = Stage(name="draw", at_risk=AtRisk(birth_year=(None, None)), link=link,
               base=Base(rate=rate), terms=(Match(on="sex", table={"female": 0.6, "male": 0.4}),))
    res = ascertain(pop1, Ascertainment(stages=(st,)), seed=1, keep_propensity=True)
    p = res.propensity["draw"]
    sex = np.asarray(pop1.individuals.sex)[res.universe[res.at_risk["draw"]]]
    assert p.mean() == pytest.approx(rate, rel=1e-6)
    assert p[sex == 0].sum() / p.sum() == pytest.approx(0.6, abs=1e-6)
