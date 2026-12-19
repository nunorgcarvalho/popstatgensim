"""The mating model: properties of the alpha's algorithm (ported tests) and the beta's additions."""

import json

import numpy as np
import pytest
from helpers.mating import context, founders, run_generations

from popstatgensim.core import SpecError, Streams
from popstatgensim.core.errors import MissingDataError
from popstatgensim.mating import (
    Assortment,
    Mating,
    MatingContext,
    Offspring,
    Partners,
    count_cycles,
    kinship_threshold,
    mate_chain_correlation,
    offspring_pmf,
    predict_halfsib_fullsib_ratio,
    realized_mate_correlation,
    sib_pair_counts,
)
from popstatgensim.population import Pedigree, Structure


def mate(N=2000, r=0.5, q=(1.0,), seed=0, offspring=None, **kw):
    """One generation of N founders with standardized trait y; returns (result, y)."""
    ind, _, values = founders(N, seed)
    m = Mating(assortment=Assortment(on="y", r=r), partners=Partners(q=q),
               offspring=offspring or Offspring.equal(), **kw)
    res = m.pair(context(ind, values, seed=seed + 1))
    return res, np.asarray(values.get("y"))


def n_mates(res, N):
    return np.bincount(np.concatenate([res.union_mother, res.union_father]), minlength=N)


# --- monogamy ----------------------------------------------------------------------------------


def test_monogamy_gives_one_mate_each_and_two_offspring_per_pair():
    res, _ = mate(q=(1.0,))
    assert res.n_unions == 1000 and np.all(n_mates(res, 2000) == 1)
    assert count_cycles(res.union_mother, res.union_father) == 0
    assert np.all(res.union_n_offspring == 2) and res.n_offspring == 2000
    full, half = sib_pair_counts(res.mother, res.father)
    assert half == 0 and full == 1000


# --- partner numbers ---------------------------------------------------------------------------


@pytest.mark.parametrize("q2", [0.2, 0.4, 0.6, 1.0])
def test_pair_count_matches_kappa(q2):
    res, _ = mate(q=(1.0, q2))
    kappa = 1 + q2
    assert res.n_unions == pytest.approx(kappa * 2000 / 2, rel=0.02)
    nm = n_mates(res, 2000)
    assert nm.mean() == pytest.approx(kappa, rel=0.02) and nm.max() <= 2


def test_three_rounds_and_never_more_mates_than_rounds():
    for q in ((1.0,), (1.0, 0.2), (1.0, 0.6), (1.0, 0.5, 0.25)):
        res, _ = mate(q=q, seed=3)
        assert n_mates(res, 2000).max() <= len(q)
    res, _ = mate(q=(1.0, 0.5, 0.25), r=0.4)
    assert res.n_unions == pytest.approx(1.75 * 1000, rel=0.03)
    assert set(np.unique(res.union_round)) == {0, 1, 2}


def test_pmf_input_matches_equivalent_survival():
    res, _ = mate(q=Partners.from_pmf([0.0, 0.5, 0.5]).q, r=0.3)
    assert res.n_unions == pytest.approx(1.5 * 1000, rel=0.03)


# --- constraints -------------------------------------------------------------------------------


@pytest.mark.parametrize("q2", [0.3, 0.6, 1.0])
def test_mate_graph_is_a_forest(q2):
    res, _ = mate(q=(1.0, q2))
    assert count_cycles(res.union_mother, res.union_father) == 0


def test_cycles_appear_when_the_constraint_is_off():
    res, _ = mate(q=(1.0, 1.0), forbid_cycles=False)
    c = count_cycles(res.union_mother, res.union_father)
    assert 0 < c < 20 * np.log(2000)  # union of matchings: ~log N cycles


def test_no_repeat_pairs_and_female_male_order():
    ind, _, _ = founders(2000, 0)
    res, _ = mate(q=(1.0, 1.0))
    pairs = set(zip(res.union_mother.tolist(), res.union_father.tolist()))
    assert len(pairs) == res.n_unions
    assert np.all(ind.sex[res.union_mother] == 0) and np.all(ind.sex[res.union_father] == 1)


def test_dropped_pairs_are_recorded_and_rare():
    res, _ = mate(q=(1.0, 1.0), seed=21)
    rounds = res.diagnostics["rounds"]
    assert len(rounds) == 2
    dropped = sum(r["dropped"] for r in rounds)
    assert rounds[1]["rejections"] > 0
    assert dropped < 0.01 * res.n_unions
    assert res.n_unions == 2 * 1000 - dropped


# --- assortment ----------------------------------------------------------------------------------


@pytest.mark.parametrize("r", [0.0, 0.3, 0.6, -0.4])
def test_realized_r_tracks_target_in_every_round(r):
    res, y = mate(N=20_000, r=r, q=(1.0, 0.6))
    for k in (0, 1):
        sel = res.union_round == k
        realized = realized_mate_correlation(res.union_mother[sel], res.union_father[sel], y)
        assert abs(realized - r) < 0.08
    per_round = [d["r_realized"] for d in res.diagnostics["demes"][0]["rounds"]]
    assert np.all(np.abs(np.array(per_round) - r) < 0.08)


def test_mate_chain_correlation_is_near_r_squared():
    """Two mates of one individual come from different rounds: Corr emerges as ~r^2 (D-0006)."""
    res, y = mate(N=20_000, r=0.6, q=(1.0, 1.0))
    out = mate_chain_correlation(res.union_mother, res.union_father, res.union_round, y)
    assert out["n_triples"] > 100
    assert out["corr"] == pytest.approx(out["rho_y_squared"], abs=0.06)
    mono, _ = mate(r=0.5)
    out = mate_chain_correlation(mono.union_mother, mono.union_father, mono.union_round, y)
    assert out["n_triples"] == 0 and np.isnan(out["corr"])


def test_chain_correlation_matches_both_targets():
    res, y = mate(N=20_000, r=0.7, q=(1.0, 0.6), seed=13)
    out = mate_chain_correlation(res.union_mother, res.union_father, res.union_round, y)
    assert out["corr"] == pytest.approx(out["rho_y_product"], rel=0.10)
    assert out["corr"] == pytest.approx(out["rho_y_squared"], rel=0.10)
    assert np.all(np.abs(out["round_rho_y"] - 0.7) < 0.08)


@pytest.mark.slow
def test_later_rounds_realize_r_in_small_and_large_pools():
    """Round 2's realized r over round 1's, averaged over 40 replicates (SE about 0.011 at
    q2 = 0.3 and 0.007 at q2 = 1): within 4 SE of 1 for a small and a full second pool. The
    pool-size attenuation of D-0014 (0.958 at q2 = 0.3, measured in the alpha) is not seen here
    (measured 1.003 +- 0.011 under both `Mating` revisions); the earlier version of this test,
    on 15 replicates, asserted it with a margin far inside the noise."""
    def mean_ratio(q2):
        ratios = []
        for s in range(40):
            res, y = mate(N=4000, r=0.5, q=(1.0, q2), seed=500 + s)
            out = mate_chain_correlation(res.union_mother, res.union_father, res.union_round, y)
            ratios.append(out["round_rho_y"][1] / out["round_rho_y"][0])
        return float(np.mean(ratios))
    assert mean_ratio(0.3) == pytest.approx(1.0, abs=0.045)
    assert mean_ratio(1.0) == pytest.approx(1.0, abs=0.03)


def test_multi_trait_index():
    ind, _, values = founders(20_000, 2, traits=("y", "z"))
    m = Mating(assortment=Assortment(on={"y": 1.0, "z": 1.0}, r=0.5))
    res = m.pair(context(ind, values))
    idx = np.asarray(values.get("y")) + np.asarray(values.get("z"))
    assert realized_mate_correlation(res.union_mother, res.union_father, idx) == pytest.approx(0.5, abs=0.05)
    # each trait alone correlates at about r / 2 (two independent standardized traits)
    assert realized_mate_correlation(res.union_mother, res.union_father,
                                     values.get("y")) == pytest.approx(0.25, abs=0.06)


def test_weights_tilt_the_index():
    ind, _, values = founders(20_000, 2, traits=("y", "z"))
    res = Mating(assortment=Assortment(on={"y": 1.0, "z": 0.0}, r=0.5)).pair(context(ind, values))
    y, z = values.get("y"), values.get("z")
    assert realized_mate_correlation(res.union_mother, res.union_father, y) == pytest.approx(0.5, abs=0.05)
    assert abs(realized_mate_correlation(res.union_mother, res.union_father, z)) < 0.06


def test_cross_trait_assortment():
    ind, _, values = founders(20_000, 4, traits=("y", "z"))
    m = Mating(assortment=Assortment(female_on="y", male_on="z.additive", r=0.5))
    values.set_generation("z", "additive", 0, values.get("z"))
    res = m.pair(context(ind, values))
    y, z = values.get("y"), values.get("z")
    assert realized_mate_correlation(res.union_mother, res.union_father, y, z) == pytest.approx(0.5, abs=0.05)
    assert abs(realized_mate_correlation(res.union_mother, res.union_father, y, y)) < 0.06


def _two_shifted_islands(shift, seed=7, n=10_000):
    """Two islands without migration; deme 1's trait mean is ``shift`` above deme 0's."""
    ind, _, values = founders(2 * n, seed, deme=np.repeat([0, 1], n))
    y = np.asarray(values.get("y")).copy()
    y[n:] += shift
    values.set_generation("y", None, 0, y)
    return ind, values, Structure.islands(2, n, 0.0)


@pytest.mark.parametrize("scope", ["population", "deme"])
def test_standardization_scope_and_the_realized_correlation(scope):
    """The formulas in Assortment's docstring, with demes differing in mean."""
    r, shift = 0.5, 2.0
    ind, values, s = _two_shifted_islands(shift)
    res = Mating(assortment=Assortment(on="y", r=r, standardize=scope)).pair(
        context(ind, values, structure=s))
    y = np.asarray(values.get("y"))
    a = (y - y.mean()) / y.std()
    s_b2 = (shift / 2) ** 2 / (1 + (shift / 2) ** 2)  # between-deme share of Var(y)
    s_w2 = 1 - s_b2
    within = [realized_mate_correlation(res.union_mother[res.union_deme == k],
                                        res.union_father[res.union_deme == k], y) for k in (0, 1)]
    total = realized_mate_correlation(res.union_mother, res.union_father, a)
    if scope == "deme":
        rho_w = r
    else:
        rho_w = r * np.sqrt(s_w2) / np.sqrt(r ** 2 * s_w2 + 1 - r ** 2)
    assert np.allclose(within, rho_w, atol=0.05)
    assert total == pytest.approx(s_b2 + rho_w * s_w2, abs=0.04)


# --- offspring -----------------------------------------------------------------------------------


@pytest.mark.parametrize("q2", [None, 0.3, 0.6])
@pytest.mark.parametrize("off", ["equal", "poisson", "pmf"])
def test_offspring_total_is_exact(q2, off):
    q = (1.0,) if q2 is None else (1.0, q2)
    kappa = sum(q)
    model = {"equal": Offspring.equal(), "poisson": Offspring.poisson(),
             "pmf": Offspring.pmf(offspring_pmf("negative_binomial", 2 / kappa))}[off]
    res, _ = mate(N=600, q=q, offspring=model)
    assert res.n_offspring == 600 and res.union_n_offspring.sum() == 600
    assert np.array_equal(np.bincount(res.union, minlength=res.n_unions), res.union_n_offspring)
    assert res.diagnostics["demes"][0]["offspring"]["mode"] == off


@pytest.mark.parametrize("q2", [0.3, 0.6, 1.0])
def test_halfsib_fullsib_ratio_tracks_the_design_formula(q2):
    # sd of the ratio over seeds at N = 20000 is 0.002-0.03 (measured); rel 0.1 is > 6 sd
    res, _ = mate(N=20_000, q=(1.0, q2), offspring=Offspring.poisson(), seed=4)
    full, half = sib_pair_counts(res.mother, res.father)
    f = offspring_pmf("poisson", 2 / (1 + q2), n_max=40)
    assert half / full == pytest.approx(predict_halfsib_fullsib_ratio((1.0, q2), f), rel=0.10)


def test_uk_presets_give_the_fitted_pair_count_and_childlessness():
    res, _ = mate(N=30_000, q=Partners.preset("uk_1970").q, offspring=Offspring.preset("uk_1970"))
    assert res.n_unions == pytest.approx(1.2048 * 15_000, rel=0.02)
    childless = np.mean(res.union_n_offspring == 0)
    assert childless == pytest.approx(0.209, abs=0.02)  # the notebook measured 0.210


@pytest.mark.parametrize("model,q", [
    (Offspring.equal(fertility=("y", 0.8)), (1.0,)),
    (Offspring.poisson(fertility=("y", 0.8)), (1.0,)),
    (Offspring.preset("uk_1970", fertility=("y", 0.8)), Partners.preset("uk_1970").q),
])
def test_fertility_acts_on_the_expected_count(model, q):
    """E[n_u] = N w_u / sum(w), w_u = exp(coef * mean standardized parental value)."""
    N = 60_000
    ind, _, values = founders(N, 9)
    res = Mating(partners=Partners(q=q), offspring=model).pair(context(ind, values))
    y = np.asarray(values.get("y"))  # already exactly standardized
    zbar = 0.5 * (y[res.union_mother] + y[res.union_father])
    w = np.exp(0.8 * zbar)
    expected = N * w / w.sum()
    n = res.union_n_offspring
    if model.kind == "equal":
        assert np.all(np.abs(n - expected) < 1)
    for sel in (zbar > 0.7, zbar < -0.7, np.abs(zbar) < 0.2):
        # >= ~4800 pairs per bin; the low bin has mean ~0.7 and per-pair sd ~0.9, so
        # se ~0.013 and 0.1 * mean is > 5 sd (the other bins have more margin)
        assert n[sel].mean() == pytest.approx(expected[sel].mean(), rel=0.1)


# --- sex and streams -----------------------------------------------------------------------------


def test_sex_is_exactly_half_per_deme():
    ind, _, values = founders(1000, 0, deme=np.arange(1000) % 3)
    s = Structure(sizes=(301, 300, 400), migration=np.eye(3))
    res = Mating().pair(context(ind, values, structure=s))
    for k, n in enumerate(s.sizes):
        males = int(res.sex[res.deme == k].sum())
        assert males in (n // 2, n // 2 + n % 2)


def test_reproducible_and_demes_draw_independently():
    ind, _, values = founders(2000, 0, deme=np.repeat([0, 1], 1000))
    s = Structure.islands(2, 1000, 0.0)
    m = Mating(assortment=Assortment(on="y", r=0.5, standardize="deme"), partners=Partners(q=(1, .5)))
    a = m.pair(context(ind, values, structure=s))
    b = m.pair(context(ind, values, structure=s))
    assert np.array_equal(a.mother, b.mother) and np.array_equal(a.sex, b.sex)
    # change deme 1's values only: deme 0's unions and offspring are unchanged
    y = np.asarray(values.get("y")).copy()
    y[1000:] = np.random.default_rng(99).normal(size=1000)
    values.set_generation("y", None, 0, y)
    c = m.pair(context(ind, values, structure=s))
    for res in (a, c):
        assert np.all(res.union_deme[:10] == 0)
    sel_a, sel_c = a.union_deme == 0, c.union_deme == 0
    assert np.array_equal(a.union_mother[sel_a], c.union_mother[sel_c])
    assert np.array_equal(a.union_n_offspring[sel_a], c.union_n_offspring[sel_c])
    assert np.array_equal(a.sex[a.deme == 0], c.sex[c.deme == 0])
    assert not np.array_equal(a.union_mother[~sel_a], c.union_mother[~sel_c])


# --- structure -----------------------------------------------------------------------------------


def test_mating_within_demes_and_exact_deme_sizes():
    D = 4
    ind, _, values = founders(2000, 1, deme=np.arange(2000) % D)
    s = Structure.islands(D, n=[400, 500, 600, 500], m=0.2)
    ctx = context(ind, values, structure=s)
    res = Mating(partners=Partners(q=(1.0, 0.3))).pair(ctx)
    md = dict(zip(ctx.individuals.tolist(), ctx.mating_deme.tolist()))
    assert all(md[a] == md[b] == d for a, b, d in zip(res.union_mother.tolist(),
                                                       res.union_father.tolist(),
                                                       res.union_deme.tolist()))
    assert np.array_equal(np.bincount(res.deme, minlength=D), s.sizes)
    # a child's deme is the deme its parents mated in
    assert np.array_equal(res.deme, res.union_deme[res.union])
    assert np.all(np.diff(res.deme) >= 0)  # offspring ordered by deme
    assert res.diagnostics["pooled"] is None


def test_from_tables_applies_migration():
    ind, _, values = founders(10_000, 1, deme=np.arange(10_000) % 2)
    s = Structure.islands(2, 5000, 0.25)
    ctx = MatingContext.from_tables(ind, Streams(5), values=values, structure=s)
    assert ctx.generation == 1 and np.array_equal(ctx.sizes, [5000, 5000])
    moved = np.mean(ctx.mating_deme != ctx.birth_deme)
    assert moved == pytest.approx(0.25, abs=0.03)
    with pytest.raises(ValueError, match="only 1 demes"):
        MatingContext.from_tables(ind, Streams(5), structure=Structure.panmictic(10))


def _ctx_with_demes(sex, mating_deme, sizes, seed=0):
    ind, _, values = founders(len(sex), seed)
    return MatingContext(individuals=np.arange(len(sex)), sex=sex, mating_deme=mating_deme,
                         sizes=sizes, generation=1, streams=Streams(seed), values=values, table=ind)


def test_demes_lacking_a_sex_are_pooled():
    # deme 0 viable; demes 1 (only females) and 2 (only males) are pooled together
    sex = np.array([0, 1] * 20 + [0] * 5 + [1] * 5)
    deme = np.array([0] * 40 + [1] * 5 + [2] * 5)
    res = Mating(partners=Partners(q=(1.0, 0.5))).pair(_ctx_with_demes(sex, deme, [40, 6, 4]))
    assert np.array_equal(np.bincount(res.deme, minlength=3), [40, 6, 4])
    pooled = res.diagnostics["pooled"]
    assert pooled["scope"] == "deficient" and pooled["demes"] == [1, 2]
    pool_unions = res.union_deme == -1
    assert pool_unions.sum() >= 5
    assert np.all(np.isin(res.union_mother[pool_unions], np.arange(40, 45)))
    assert np.all(np.isin(res.union[res.deme > 0], np.flatnonzero(pool_unions)))


def test_pool_widens_to_the_generation_when_still_one_sex():
    sex = np.array([0, 1] * 20 + [0] * 3)
    deme = np.array([0] * 40 + [1] * 3)
    ctx = _ctx_with_demes(sex, deme, [40, 10])
    res = Mating(partners=Partners(q=(1.0, 0.5))).pair(ctx)
    assert res.diagnostics["pooled"]["scope"] == "generation"
    assert np.array_equal(np.bincount(res.deme, minlength=2), [40, 10])
    # constraints hold across the deme and the pooled group
    pairs = set(zip(res.union_mother.tolist(), res.union_father.tolist()))
    assert len(pairs) == res.n_unions
    assert count_cycles(res.union_mother, res.union_father) == 0


def test_no_male_anywhere_is_an_error():
    sex = np.zeros(10, int)
    with pytest.raises(ValueError, match="no female or no male"):
        Mating().pair(_ctx_with_demes(sex, np.zeros(10, int), [10]))


@pytest.mark.parametrize("revision", [1, 2])
@pytest.mark.parametrize("deme_size", [6, 20])
def test_partner_rounds_are_unbiased_in_small_demes(deme_size, revision):
    """Stochastic rounding keeps every round at q_k of the pairs in expectation, deme by deme
    (revision 1); under revision 2 round k proposes q_k / q_{k-1} of round k-1's kept unions
    in expectation, which is q_k of the pairs while no earlier round drops."""
    D = 2000
    ind, _, values = founders(D * deme_size, 3, deme=np.repeat(np.arange(D), deme_size))
    s = Structure(sizes=(deme_size,) * D)
    q = Partners.preset("uk_1970").q
    res = Mating(partners=Partners(q=q), offspring=Offspring.preset("uk_1970"),
                 revision=revision).pair(context(ind, values, structure=s))
    proposed, kept = np.zeros(len(q)), np.zeros(len(q))
    for d in res.diagnostics["demes"]:
        for r in d["rounds"]:
            proposed[r["round"]] += r["n_proposed"]
            kept[r["round"]] += r["n_pairs"]
    ratio = proposed / proposed[0]
    # round 1 offers 2000 * deme_size / 2 pairs; the rarest round expects ~0.0095 of them
    assert ratio[1] == pytest.approx(q[1], rel=0.15)
    assert ratio[2] == pytest.approx(q[2], rel=0.35)
    if revision == 1:
        assert ratio[3] > 0
    else:
        assert proposed[2] == pytest.approx(q[2] / q[1] * kept[1], rel=0.35)
    assert np.array_equal(np.bincount(res.deme, minlength=D), s.sizes)


def test_nested_rounds_need_two_continuing_unions_in_a_deme():
    """Revision 2's limit in small demes: a round-k union joins two people at their (k+1)-th
    mate, so where a deme has a single union left after round k - 1 the next round can only
    re-propose that couple, and nobody there reaches k + 2 mates. Demes of 6 adults (3 pairs)
    have at most one round-1 union under uk_1970 and so no round-2 union."""
    D, deme_size = 3000, 6
    ind, _, values = founders(D * deme_size, 3, deme=np.repeat(np.arange(D), deme_size))
    s = Structure(sizes=(deme_size,) * D)
    res = Mating(partners=Partners.preset("uk_1970")).pair(context(ind, values, structure=s))
    by_round = {k: 0 for k in range(4)}
    for d in res.diagnostics["demes"]:
        for r in d["rounds"]:
            by_round[r["round"]] += r["n_pairs"]
    assert by_round[1] > 0 and by_round[2] == 0


# --- relative avoidance --------------------------------------------------------------------------


def _kin_of_unions(ind, unions, results):
    ped = Pedigree.from_individuals(ind, unions)
    out = []
    for res in results:
        out.append(ped.kinship(res.union_mother, res.union_father))
    return np.concatenate(out)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_avoid_relatives_is_enforced(degree):
    """Small population, several generations: without avoidance close relatives do mate."""
    gens, N = 4, 40
    q = (1.0, 0.5)
    _, _, _, free = run_generations(Mating(partners=Partners(q=q)), N, gens, seed=2)
    ind, unions, _, res = run_generations(Mating(partners=Partners(q=q), avoid_relatives=degree),
                                          N, gens, seed=2)
    ind0, unions0, _, _ = run_generations(Mating(partners=Partners(q=q)), N, gens, seed=2)
    thr = kinship_threshold(degree)
    kin_free = _kin_of_unions(ind0, unions0, free[1:])
    assert (kin_free >= thr).any()  # the test is not vacuous
    # avoided: no union at or above the threshold, relative to the base the model uses
    ped = Pedigree.from_individuals(ind, unions)
    depth = int(np.ceil((degree + 1) / 2))
    for g, r in enumerate(res[1:], start=1):
        base = g - depth if g - depth >= 0 else None
        kin = ped.kinship(r.union_mother, r.union_father, base_generation=base)
        assert np.all(kin < thr * (1 - 1e-9))
    unions.validate(ind)


def test_avoid_relatives_needs_a_pedigree():
    ind, _, values = founders(10, 0)
    ctx = MatingContext(individuals=np.arange(10), sex=ind.sex, mating_deme=np.zeros(10),
                        sizes=[10], generation=1, streams=Streams(0), values=values)
    with pytest.raises(MissingDataError):
        Mating(avoid_relatives=1).pair(ctx)


def test_kinship_threshold():
    assert kinship_threshold(1) == 0.25 and kinship_threshold(3) == 1 / 16


# --- result tables and specs ---------------------------------------------------------------------


def test_results_append_to_consistent_tables():
    ind, unions, values, results = run_generations(
        Mating(assortment=Assortment(on="y", r=0.3), partners=Partners.preset("uk_1970"),
               offspring=Offspring.preset("uk_1970")), 500, 3, seed=4)
    unions.validate(ind)
    assert ind.n_generations == 4 and np.all(ind.generation_sizes == 500)
    assert np.array_equal(unions.round[-results[-1].n_unions:], results[-1].union_round)
    ped = Pedigree.from_individuals(ind, unions)
    assert ped.n == ind.n
    with pytest.raises(ValueError, match="makes generation"):
        results[0].append_to(ind, unions)


def test_context_validation():
    st = Streams(0)
    with pytest.raises(ValueError):
        MatingContext(individuals=[0, 1], sex=[0, 2], mating_deme=[0, 0], sizes=[2], generation=1, streams=st)
    with pytest.raises(ValueError):
        MatingContext(individuals=[0, 1], sex=[0, 1], mating_deme=[0, 1], sizes=[2], generation=1, streams=st)
    ctx = MatingContext(individuals=[0, 1], sex=[0, 1], mating_deme=[0, 0], sizes=[2],
                        generation=1, streams=st)
    with pytest.raises(MissingDataError):
        Mating(assortment=Assortment(on="y", r=0.2)).pair(ctx)


def test_missing_values_are_an_error():
    ind, _, values = founders(10, 0)
    y = np.asarray(values.get("y")).copy()
    y[3] = np.nan
    values.set_generation("y", None, 0, y)
    with pytest.raises(MissingDataError, match="no finite value"):
        Mating(assortment=Assortment(on="y", r=0.2)).pair(context(ind, values))


def test_assortment_validation():
    with pytest.raises(SpecError, match="index for both sexes"):
        Assortment(r=0.3)
    with pytest.raises(SpecError, match="index for both sexes"):
        Assortment(r=0.3, female_on="y")
    with pytest.raises(SpecError):
        Assortment(on="y", r=1.5)
    with pytest.raises(SpecError):
        Assortment(on={"y": 0.0}, r=0.2)
    with pytest.raises(SpecError):
        Assortment(on="a.b.c", r=0.2)
    assert Assortment().r == 0 and Assortment(on="y", female_on="z", r=0.1).male_source == {"y": 1.0}


def test_mating_spec_round_trip():
    m = Mating(assortment=Assortment(on={"edu": 1.0, "height": 0.5}, r=0.4, standardize="deme"),
               partners=Partners.preset("uk_1970"),
               offspring=Offspring.preset("uk_1970", fertility=("edu", 0.2)),
               avoid_relatives=2, repair_window=16)
    d = json.loads(json.dumps(m.to_dict()))
    assert Mating.from_dict(d) == m
    cross = Mating(assortment=Assortment(female_on="edu", male_on="income.additive", r=0.3))
    assert Mating.from_dict(json.loads(json.dumps(cross.to_dict()))) == cross
    assert Mating() == Mating(partners=Partners.monogamous(), offspring=Offspring.equal())
    with pytest.raises(SpecError):
        Mating(avoid_relatives=0)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_shared_ancestor_screen_never_hides_kinship(depth):
    """Pairs the screen rules out have kinship exactly 0 relative to the base it assumes."""
    from popstatgensim.mating.model import _ancestors_at_depth, _share_any
    ind, unions, _, _ = run_generations(Mating(partners=Partners(q=(1.0, 0.6))), 60, 4, seed=8)
    ped = Pedigree.from_individuals(ind, unions)
    last = np.arange(ind.generation_slice(-1).start, ind.n)
    rng = np.random.default_rng(0)
    pa, pb = rng.integers(0, last.size, 5000), rng.integers(0, last.size, 5000)
    keep = pa != pb
    pa, pb = pa[keep], pb[keep]
    anc = _ancestors_at_depth(ped, last, depth)
    share = _share_any(anc[pa], anc[pb], block=64)
    kin = ped.kinship(last[pa], last[pb], base_generation=4 - depth)
    assert np.all(kin[~share] == 0) and share.any() and (kin[share] > 0).all()


def test_deme_with_only_related_adults_is_pooled():
    """Avoidance can leave a viable deme without an admissible pair; its quota is pooled."""
    # generation 0: two founder couples; generation 1: two full sibships of 4 (2 F, 2 M each)
    ind, unions, values = founders(4, 0)
    s0 = np.asarray(ind.sex)
    mothers, fathers = np.flatnonzero(s0 == 0), np.flatnonzero(s0 == 1)
    unions.append(mother=mothers, father=fathers, generation=1, n_offspring=[4, 4])
    ind.append(sex=[0, 0, 1, 1] * 2, mother=np.repeat(mothers, 4), father=np.repeat(fathers, 4),
               union=np.repeat([0, 1], 4), deme=0)
    values.set_generation("y", None, 1, np.arange(8.0))
    # deme 0 holds the first sibship only; deme 1 holds the second
    ctx = MatingContext(individuals=np.arange(4, 12), sex=ind.sex[4:], mating_deme=[0] * 4 + [1] * 4,
                        sizes=[4, 4], generation=2, streams=Streams(0), values=values, table=ind,
                        unions=unions)
    res = Mating(avoid_relatives=1).pair(ctx)
    pooled = res.diagnostics["pooled"]
    # pooled together the two sibships can mate across: no need to widen to the generation
    assert pooled["no_admissible_pair"] == [0, 1] and pooled["scope"] == "deficient"
    assert np.all(res.union_deme == -1)
    assert np.array_equal(np.bincount(res.deme, minlength=2), [4, 4])
    ped = Pedigree.from_individuals(ind, unions)
    assert np.all(ped.kinship(res.union_mother, res.union_father) < 0.25)


def test_from_tables_birth_deme_override():
    ind, _, values = founders(400, 2, deme=0)
    s = Structure.islands(2, 200, 0.0)
    birth = (np.arange(400) % 2).astype(np.int32)
    ctx = MatingContext.from_tables(ind, Streams(5), values=values, structure=s, birth_deme=birth)
    np.testing.assert_array_equal(ctx.birth_deme, birth)
    np.testing.assert_array_equal(ctx.mating_deme, birth)       # no migration
    res = Mating().pair(ctx)
    assert np.bincount(res.deme).tolist() == [200, 200]
    with pytest.raises(ValueError, match="one entry per adult"):
        MatingContext.from_tables(ind, Streams(5), structure=s, birth_deme=birth[:10])
    with pytest.raises(ValueError, match=">= 0"):
        MatingContext.from_tables(ind, Streams(5), structure=s, birth_deme=birth - 1)
    with pytest.raises(ValueError, match="only 2 demes"):
        MatingContext.from_tables(ind, Streams(5), structure=s, birth_deme=birth + 1)


def test_generation_numbering_founders_are_generation_zero():
    """The document's t = 0 is the founders (D-0057, V16): founders carry generation 0 and the first
    mating round, assortative from the start, produces generation 1."""
    n = 200
    m = Mating(assortment=Assortment(on="y", r=0.5), partners=Partners(q=(1.0,)),
               offspring=Offspring.equal())
    ind, _, _, _ = run_generations(m, n, 2)
    assert ind.generation[:n].tolist() == [0] * n
    assert ind.generation_sizes.tolist()[:2] == [n, n]
    assert ind.n_generations == 3 and ind.generation[-1] == 2


def test_avoid_relatives_sees_double_first_cousins_and_children_of_identical_twins():
    """Audit batch 5, #14: degree 2 is reached through grandparents (double first cousins,
    kinship 1/8, share no parent), and the screen follows genetic parents, so the children of
    two identical twins (genetic half sibs) are relatives too."""
    from popstatgensim.mating.model import _ancestors_at_depth

    ind, unions, values = founders(4, 0)
    s0 = np.asarray(ind.sex)
    mothers, fathers = np.flatnonzero(s0 == 0), np.flatnonzero(s0 == 1)
    unions.append(mother=mothers, father=fathers, generation=1, n_offspring=[2, 2])
    ind.append(sex=[0, 1, 0, 1], mother=np.repeat(mothers, 2), father=np.repeat(fathers, 2),
               union=[0, 0, 1, 1], deme=0)                       # 4 F, 5 M | 6 F, 7 M
    unions.append(mother=[4, 6], father=[7, 5], generation=2, n_offspring=[2, 2])
    ind.append(sex=[0, 1, 0, 1], mother=[4, 4, 6, 6], father=[7, 7, 5, 5], union=[2, 2, 3, 3],
               deme=0)                                           # 8 F, 9 M | 10 F, 11 M
    values.set_generation("y", None, 1, np.arange(4.0))
    values.set_generation("y", None, 2, np.arange(4.0))
    ctx = MatingContext(individuals=np.arange(8, 12), sex=ind.sex[8:], mating_deme=[0] * 4,
                        sizes=[4], generation=3, streams=Streams(0), values=values, table=ind,
                        unions=unions)
    ped = Pedigree.from_individuals(ind, unions)
    assert ped.kinship(8, 11) == pytest.approx(1 / 8)            # double first cousins
    rel = Mating(avoid_relatives=2)._relatives_fn(ctx)(np.arange(4))
    assert rel(np.array([0, 2]), np.array([3, 1])).all()
    # identical twins 2 and 3; 5 is a child of (4, 2) and 6 of (7, 3): genetic half sibs
    tw = Pedigree([-1, -1, 0, 0, -1, 4, 7, -1], [-1, -1, 1, 1, -1, 2, 3, -1],
                   [0, 0, 1, 1, 1, 2, 2, 1],
                   [0, 1, 1, 1, 0, 0, 1, 0], co_twin=[-1, -1, 3, 2, -1, -1, -1, -1],
                   twin_mz=[-1, -1, 1, 1, -1, -1, -1, -1])
    anc = _ancestors_at_depth(tw, np.array([5, 6]), 1)
    assert set(anc[0]) & set(anc[1]) == {2}
