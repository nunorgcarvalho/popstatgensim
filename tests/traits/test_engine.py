"""Tests of traits/engine.py: every component's formula against a direct numpy computation on a
small hand-built population, and the evaluation rules (founders, groups, pin, links, frozen
parameters, streams)."""

import math

import numpy as np
import pytest
from helpers.hand_population import hand_population

from popstatgensim.core import MissingDataError, Streams
from popstatgensim.genome import make_store
from popstatgensim.traits import (
    Additive,
    Architecture,
    Causal,
    Covariate,
    Dominance,
    Field,
    Group,
    Interaction,
    Noise,
    ParentalGenetic,
    Threshold,
    TraitContext,
    TraitValues,
    Transmission,
)

N0, M = 200, 300


@pytest.fixture(scope="module")
def pop2():
    """Founders and two generations, three demes."""
    return hand_population(n0=N0, n_sites=M, generations=2, demes=3, seed=5)


def fresh_values(pop):
    pop.values = TraitValues(pop.table)
    return pop


def run(pop, arch, generations=None, coords=None, streams=None):
    fresh_values(pop)
    real = arch.realize(pop.map, pop.founders, streams or pop.streams, coords=coords)
    for g in range(pop.table.n_generations) if generations is None else generations:
        pop.evaluate(real, g)
    return real


def gen(pop, g):
    rows = pop.table.generation_slice(g)
    return np.arange(rows.start, rows.stop)


def get(pop, label, g):
    t, _, c = label.partition(".")
    return pop.values.get(t, c or None, individuals=gen(pop, g))


# --- genetic --------------------------------------------------------------------------------------


GENETIC = Architecture().trait(
    "t",
    Additive(var=0.4, n_causal=50),
    Dominance(var=0.1, n_causal=40),
    ParentalGenetic(var=0.2, n_causal=30),
    ParentalGenetic(var=0.05, n_causal=20, parent="mother"),
    ParentalGenetic(var=0.05, n_causal=20, parent="father"),
)


def direct_genetic(pop, real, g):
    ind = gen(pop, g)
    p0 = pop.p0
    x = pop.store.genotypes(ind).astype(float)
    out = {}
    s, b = real.effects("t.additive")
    out["t.additive"] = (x[:, s] - 2 * p0[s]) @ b
    s, d = real.effects("t.dominance")
    out["t.dominance"] = ((x[:, s] == 1) - 2 * p0[s] * (1 - p0[s])) @ d
    mo, fa = pop.table.mother[ind], pop.table.father[ind]
    if g == 0:
        for lab in ("t.parental_genetic", "t.parental_genetic_mother", "t.parental_genetic_father"):
            out[lab] = np.zeros(ind.size)
        return out
    xm, xf = pop.store.genotypes(mo).astype(float), pop.store.genotypes(fa).astype(float)
    s, e = real.effects("t.parental_genetic")
    out["t.parental_genetic"] = (xm[:, s] + xf[:, s] - 4 * p0[s]) @ e
    s, e = real.effects("t.parental_genetic_mother")
    out["t.parental_genetic_mother"] = (xm[:, s] - 2 * p0[s]) @ e
    s, e = real.effects("t.parental_genetic_father")
    out["t.parental_genetic_father"] = (xf[:, s] - 2 * p0[s]) @ e
    return out


def test_genetic_components_match_direct_computation(pop2):
    real = run(pop2, GENETIC)
    for g in range(3):
        want = direct_genetic(pop2, real, g)
        total = np.zeros(N0)
        for lab, v in want.items():
            np.testing.assert_allclose(get(pop2, lab, g), v, rtol=1e-11, atol=1e-11)
            total += v
        np.testing.assert_allclose(get(pop2, "t", g), total, rtol=1e-11, atol=1e-11)
    # founders: parental components are 0 and that is recorded
    assert real.diagnostics[0]["no_parents"] == {"t.parental_genetic": N0, "t.parental_genetic_mother": N0, "t.parental_genetic_father": N0}
    assert real.diagnostics[1]["no_parents"] == {}


def test_blocked_decode_and_dense_store_agree(pop2):
    real = run(pop2, GENETIC)
    ref = {lab: get(pop2, lab, 2) for lab in ("t.additive", "t.dominance", "t.parental_genetic", "t.parental_genetic_mother")}
    fresh_values(pop2)
    for g in range(3):  # 64-site blocks for every decode
        real.evaluate(pop2.context(g, block_bytes=1), pop2.values)
    for lab, v in ref.items():
        np.testing.assert_allclose(get(pop2, lab, 2), v, rtol=1e-12, atol=1e-12)
    dense = make_store(pop2.map, pop2.founders.haplotypes, kind="dense", keep_last=None)
    for g in (1, 2):
        rows = gen(pop2, g)
        dense.add_generation(pop2.table.mother[rows], pop2.table.father[rows], None,
                             transmission=pop2.store.transmission(g))
    vals = TraitValues(pop2.table)
    for g in range(3):
        real.evaluate(TraitContext(dense, pop2.table, vals, pop2.streams, pop2.p0, g), vals)
    for lab, v in ref.items():
        t, _, c = lab.partition(".")
        np.testing.assert_allclose(vals.get(t, c, individuals=gen(pop2, 2)), v, rtol=1e-12, atol=1e-12)


def test_union_of_causal_sites(pop2):
    real = GENETIC.realize(pop2.map, pop2.founders, pop2.streams)
    union = np.unique(np.concatenate([real.effects(lab)[0] for lab in real.genetic_labels]))
    assert np.array_equal(real.sites(), union)
    assert real.genetic_labels == ["t.additive", "t.dominance", "t.parental_genetic", "t.parental_genetic_mother", "t.parental_genetic_father"]
    with pytest.raises(KeyError, match="not a genetic component"):
        real.effects("t", "noise")


# --- relational -----------------------------------------------------------------------------------


def test_transmission(pop2):
    arch = Architecture()
    arch.trait("p", Additive(var=1.0, n_causal=40), Noise(var=1.0))
    arch.trait("t",
               Transmission(source="p", coef=0.5),
               Transmission(source="p.additive", coef=0.2, reduce="sum", name="VT_sum"),
               Transmission(source="p", coef=0.3, relation="mother"),
               Transmission(source="p.noise", coef=-0.4, relation="father"),
               Transmission(source="t", coef=0.25, name="VT_self"))
    real = run(pop2, arch)
    for g in range(3):
        if g == 0:
            for c in ("transmission", "VT_sum", "transmission_mother", "transmission_father", "VT_self"):
                assert np.all(get(pop2, f"t.{c}", 0) == 0)
            continue
        ind = gen(pop2, g)
        mo, fa = pop2.table.mother[ind], pop2.table.father[ind]
        py, pa, pe = (pop2.values.get("p", c) for c in (None, "additive", "noise"))
        ty = pop2.values.get("t")
        np.testing.assert_allclose(get(pop2, "t.transmission", g), 0.5 * (py[mo] + py[fa]) / 2)
        np.testing.assert_allclose(get(pop2, "t.VT_sum", g), 0.2 * (pa[mo] + pa[fa]))
        np.testing.assert_allclose(get(pop2, "t.transmission_mother", g), 0.3 * py[mo])
        np.testing.assert_allclose(get(pop2, "t.transmission_father", g), -0.4 * pe[fa])
        np.testing.assert_allclose(get(pop2, "t.VT_self", g), 0.25 * (ty[mo] + ty[fa]) / 2)
    assert real.diagnostics[0]["no_parents"]["t.transmission"] == N0
    # parents never evaluated: their values are undefined, so 0, recorded
    fresh_values(pop2)
    pop2.evaluate(real, 2)
    assert np.all(get(pop2, "t.transmission", 2) == 0)
    assert real.diagnostics[2]["missing_parent_values"]["t.transmission"] == N0


def test_causal_covariate_interaction():
    pop = hand_population(n0=N0, n_sites=M, generations=2, seed=6)
    for g in range(3):
        pop.table.add_attr("z", np.random.default_rng(g).normal(3.0, 2.0, N0), generation=g)
    arch = Architecture()
    arch.trait("a", Additive(var=1.0, n_causal=30), Noise(var=1.0))
    arch.trait("b",
               Causal(source="a", coef=0.5),
               Causal(source="a.additive", coef=-0.2, name="from_A"),
               Covariate(attr="sex", coef=0.3),
               Covariate(attr="z", coef=0.1, standardize=True),
               Noise(var=0.5),
               Interaction(a="a.additive", b="b.noise", coef=0.4))
    real = run(pop, arch)
    frozen = real.frozen
    zs0 = pop.table.attrs["z"][gen(pop, 0)]
    assert frozen["b.covariate_z"]["standardization"] == [[zs0.mean(), zs0.std()]]
    ea0, ee0 = get(pop, "a.additive", 0), get(pop, "b.noise", 0)
    assert frozen["b.a_additive_x_b_noise"]["standardization"] == [[ea0.mean(), ea0.std()], [ee0.mean(), ee0.std()]]
    (mu_z, sd_z), = frozen["b.covariate_z"]["standardization"]
    (mu_a, sd_a), (mu_e, sd_e) = frozen["b.a_additive_x_b_noise"]["standardization"]
    for g in range(3):
        ind = gen(pop, g)
        np.testing.assert_allclose(get(pop, "b.causal_a", g), 0.5 * get(pop, "a", g))
        np.testing.assert_allclose(get(pop, "b.from_A", g), -0.2 * get(pop, "a.additive", g))
        np.testing.assert_allclose(get(pop, "b.covariate_sex", g), 0.3 * pop.table.sex[ind])
        z = pop.table.attrs["z"][ind]
        np.testing.assert_allclose(get(pop, "b.covariate_z", g), 0.1 * (z - mu_z) / sd_z)
        np.testing.assert_allclose(get(pop, "b.a_additive_x_b_noise", g),
                                   0.4 * (get(pop, "a.additive", g) - mu_a) / sd_a * (get(pop, "b.noise", g) - mu_e) / sd_e)
    assert "b.covariate_z.standardization" in real.diagnostics[0]["frozen"]
    assert real.diagnostics[1]["frozen"] == {}


def test_interaction_defers_until_both_inputs_vary(pop2):
    arch = Architecture().trait("t", ParentalGenetic(var=1.0, n_causal=20), Noise(var=1.0),
                                Interaction(a="t.parental_genetic", b="t.noise", coef=1.0))
    real = run(pop2, arch)
    assert np.all(get(pop2, "t.t_parental_genetic_x_t_noise", 0) == 0)               # parental_genetic is 0 in founders
    assert "t.t_parental_genetic_x_t_noise" in real.diagnostics[0]["deferred"]
    assert "t.t_parental_genetic_x_t_noise.standardization" in real.diagnostics[1]["frozen"]
    assert np.std(get(pop2, "t.t_parental_genetic_x_t_noise", 2)) > 0


def test_missing_attribute_errors(pop2):
    arch = Architecture().trait("t", Covariate(attr="nope", coef=1.0))
    with pytest.raises(MissingDataError, match="no attribute 'nope'"):
        run(pop2, arch)


# --- environmental --------------------------------------------------------------------------------


def test_noise_is_its_stream(pop2):
    run(pop2, Architecture().trait("t", Noise(var=0.7)))
    for g in range(3):
        want = math.sqrt(0.7) * pop2.streams.get("noise:t.noise", g).standard_normal(N0)
        np.testing.assert_array_equal(get(pop2, "t.noise", g), want)


def test_family_groups_are_fresh_each_generation(pop2):
    arch = Architecture().trait("t", Group(by="sibship", var=0.5), Group(by="mother", var=0.3),
                                Group(by="father", var=0.2))
    real = run(pop2, arch)
    assert np.all(get(pop2, "t.group_sibship", 0) == 0)                  # founders have no family
    assert real.diagnostics[0]["no_parents"] == {f"t.group_{b}": N0 for b in ("sibship", "mother", "father")}
    for g in (1, 2):
        ind = gen(pop2, g)
        mo, fa = pop2.table.mother[ind], pop2.table.father[ind]
        key = mo * pop2.table.n + fa
        labels = np.unique(key, return_inverse=True)[1]
        z = pop2.streams.get("group:t.group_sibship", g).standard_normal(labels.max() + 1)
        np.testing.assert_array_equal(get(pop2, "t.group_sibship", g), math.sqrt(0.5) * z[labels])
        labels = np.unique(mo, return_inverse=True)[1]
        z = pop2.streams.get("group:t.group_mother", g).standard_normal(labels.max() + 1)
        np.testing.assert_array_equal(get(pop2, "t.group_mother", g), math.sqrt(0.3) * z[labels])
    # fresh draws: the first family's value differs between generations
    assert get(pop2, "t.group_sibship", 1)[0] != get(pop2, "t.group_sibship", 2)[0]


def test_persistent_groups_keep_their_draw():
    pop = hand_population(n0=N0, n_sites=M, generations=2, demes=3, seed=7)
    hh = {g: (np.arange(N0) // 4 + 3000).astype(float) for g in range(3)}  # labels across 2 blocks
    hh[2][:10] = np.nan                                               # unlabeled
    hh[2][10:12] = -1
    for g in range(3):
        pop.table.add_attr("hh", hh[g], generation=g)
    arch = Architecture().trait("t", Group(by="deme", var=0.4), Group(by="hh", var=0.1))
    real = run(pop, arch)
    deme_z = pop.streams.get("group_label:t.group_deme", 0).standard_normal(1024)
    for g in range(3):
        d = pop.table.deme[gen(pop, g)]
        np.testing.assert_array_equal(get(pop, "t.group_deme", g), math.sqrt(0.4) * deme_z[d])
    lab = hh[1].astype(np.int64)
    want = np.array([pop.streams.get("group_label:t.group_hh", k // 1024).standard_normal(1024)[k % 1024]
                     for k in lab])
    np.testing.assert_array_equal(get(pop, "t.group_hh", 1), math.sqrt(0.1) * want)
    v2 = get(pop, "t.group_hh", 2)
    assert np.all(v2[:12] == 0) and np.array_equal(v2[12:], math.sqrt(0.1) * want[12:])
    assert real.diagnostics[2]["unlabeled"] == {"t.group_hh": 12}
    assert real.diagnostics[0]["new_labels"] == {"t.group_deme": 3, "t.group_hh": N0 // 4}
    assert real.diagnostics[1]["new_labels"] == {}
    # draws do not depend on evaluation order: generation 2 first, in a new realization
    real2 = arch.realize(pop.map, pop.founders, pop.streams)
    vals = TraitValues(pop.table)
    real2.evaluate(TraitContext(pop.store, pop.table, vals, pop.streams, pop.p0, 2), vals)
    np.testing.assert_array_equal(vals.get("t", "group_deme", gen(pop, 2)), get(pop, "t.group_deme", 2))
    np.testing.assert_array_equal(vals.get("t", "group_hh", gen(pop, 2)), v2)


def test_group_labels_must_be_integers(pop2):
    pop2.table.add_attr("frac", np.full(N0, 0.5), generation=0)
    with pytest.raises(ValueError, match="must be integers"):
        run(pop2, Architecture().trait("t", Group(by="frac", var=1.0)), generations=[0])


def test_group_correlated_with_a_component():
    pop = hand_population(n0=2000, n_sites=M, generations=1, seed=8)
    for g in range(2):
        pop.table.add_attr("hh", (np.arange(2000) // 4).astype(float), generation=g)
    arch = Architecture().trait("t", Additive(var=1.0, n_causal=100),
                                Group(by="hh", var=0.5, corr_with="t.additive", r=0.6), Noise(var=1.0))
    real = run(pop, arch)
    load = real.frozen["t.group_hh"]["loading"]
    lab = (np.arange(2000) // 4)
    for g in range(2):
        a = get(pop, "t.additive", g)
        m = (np.bincount(lab, weights=a) / 4)[lab]                     # group means of A
        if g == 0:
            assert np.isclose(load["mu0"], a.mean()) and np.isclose(load["v_m"], np.var(m))
            assert np.isclose(load["lam"], 0.6 * math.sqrt(0.5 / np.var(m)))
            assert np.isclose(load["tau"], math.sqrt(0.5 * (1 - 0.36)))
        z = np.array([pop.streams.get("group_label:t.group_hh", k // 1024).standard_normal(1024)[k % 1024]
                      for k in lab])
        u = get(pop, "t.group_hh", g)
        np.testing.assert_allclose(u, load["lam"] * (m - load["mu0"]) + load["tau"] * z, rtol=1e-12)
        # 500 groups: correlation of the group effect with the group mean is near r
        assert abs(np.corrcoef(u, m)[0, 1] - 0.6) < 0.12
    assert real.diagnostics[1]["frozen"] == {}


def test_field_is_a_fixed_function_of_position(pop2):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    arch = Architecture().trait("t", Field(var=0.3, scale=2.0, n_features=128))
    real = run(pop2, arch, coords=coords)
    f = Field(var=0.3, scale=2.0, n_features=128)
    feat = f.draw_features(pop2.streams.get("field:t.field"), 2)
    per_deme = math.sqrt(2 * 0.3 / 128) * (np.cos(coords @ feat["omega"].T + feat["phi"]) @ feat["w"])
    for g in range(3):
        d = pop2.table.deme[gen(pop2, g)]
        np.testing.assert_allclose(get(pop2, "t.field", g), per_deme[d], rtol=1e-12)
    with pytest.raises(ValueError, match="needs the deme coordinates"):
        arch.realize(pop2.map, pop2.founders, pop2.streams)


def test_field_on_individual_coordinates(pop2):
    rng = np.random.default_rng(1)
    for g in range(3):
        pop2.table.add_attr("cx", rng.uniform(0, 10, N0), generation=g)
        pop2.table.add_attr("cy", rng.uniform(0, 10, N0), generation=g)
    f = Field(var=0.2, scale=1.0, on=("cx", "cy"))
    run(pop2, Architecture().trait("t", f))
    feat = f.draw_features(pop2.streams.get("field:t.field_cx_cy"), 2)
    ind = gen(pop2, 1)
    c = np.column_stack([pop2.table.attrs["cx"][ind], pop2.table.attrs["cy"][ind]])
    np.testing.assert_allclose(get(pop2, "t.field_cx_cy", 1), f.function(feat, c), rtol=1e-12)


def test_field_covariance_over_draws():
    f = Field(var=0.5, scale=2.0, n_features=256)
    c = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 6.0]])                  # distances 2 and 6
    vals = np.array([f.function(f.draw_features(np.random.default_rng(s), 2), c) for s in range(3000)])
    var = vals.var(axis=0)
    assert np.all(np.abs(var - 0.5) < 0.1)
    r = np.corrcoef(vals.T)
    assert abs(r[0, 1] - math.exp(-0.5)) < 0.07                        # exp(-d^2 / (2 scale^2))
    assert abs(r[0, 2] - math.exp(-4.5)) < 0.07


# --- pin, link ------------------------------------------------------------------------------------


def test_pin(pop2):
    arch = Architecture().trait("t", Additive(var=0.4, n_causal=30, pin=True),
                                ParentalGenetic(var=0.1, n_causal=30, pin=True),
                                Group(by="deme", var=0.2, pin=True), Noise(var=0.5, pin=True))
    real = run(pop2, arch)
    for g in range(3):
        for lab, var in (("t.additive", 0.4), ("t.noise", 0.5), ("t.group_deme", 0.2)):
            v = get(pop2, lab, g)
            assert np.isclose(np.var(v), var, rtol=1e-12) and abs(v.mean()) < 1e-12
            assert real.diagnostics[g]["pinned"][lab] > 0
    assert np.all(get(pop2, "t.parental_genetic", 0) == 0) and real.diagnostics[0]["pinned"]["t.parental_genetic"] is None
    assert np.isclose(np.var(get(pop2, "t.parental_genetic", 1)), 0.1)
    assert real.pinned == ["t.additive", "t.parental_genetic", "t.group_deme", "t.noise"]


def test_threshold_link(pop2):
    arch = Architecture().trait("t", Additive(var=1.0, n_causal=50), Noise(var=1.0),
                                link=Threshold(prevalence=0.2))
    real = run(pop2, arch)
    t = real.frozen["t.liability"]["threshold"]
    lia0 = get(pop2, "t.liability", 0)
    assert t == np.quantile(lia0, 0.8)
    for g in range(3):
        lia = get(pop2, "t.liability", g)
        np.testing.assert_allclose(lia, get(pop2, "t.additive", g) + get(pop2, "t.noise", g))
        np.testing.assert_array_equal(get(pop2, "t", g), (lia > t).astype(float))
    assert abs(get(pop2, "t", 0).mean() - 0.2) <= 1 / N0
    assert real.diagnostics[0]["frozen"] == {"t.liability.threshold": t}


# --- streams ----------------------------------------------------------------------------------------


def test_changing_one_trait_leaves_others_unchanged(pop2):
    other = (Additive(var=0.3, n_causal=40), Group(by="sibship", var=0.2), Group(by="deme", var=0.1),
             Noise(var=0.5))
    a1 = Architecture().trait("edu", Additive(var=0.4, n_causal=60), Noise(var=0.6)).trait("inc", *other)
    a2 = Architecture().trait("edu", Additive(var=0.8, n_causal=10, alpha=0.0), Dominance(var=0.2),
                              Noise(var=0.1)).trait("inc", *other)
    run(pop2, a1)
    first = {c: get(pop2, f"inc.{c}", 2) for c in ("additive", "group_sibship", "group_deme", "noise")}
    run(pop2, a2)
    for c, v in first.items():
        np.testing.assert_array_equal(get(pop2, f"inc.{c}", 2), v)


def test_values_depend_only_on_the_seed(pop2):
    arch = Architecture().trait("t", Additive(var=0.4, n_causal=30), Group(by="sibship", var=0.2), Noise(var=0.5))
    run(pop2, arch, streams=Streams(99))
    first = get(pop2, "t", 2)
    run(pop2, arch, streams=Streams(99))
    np.testing.assert_array_equal(get(pop2, "t", 2), first)


# --- context ------------------------------------------------------------------------------------------


def test_trait_context(pop2):
    ctx = pop2.context(-1)
    assert ctx.generation == 2 and ctx.n == N0 and ctx.has_parents.all()
    sites = np.array([3, 10, 200])
    x = ctx.genotypes(sites)
    assert x is ctx.genotypes(sites.copy())                            # cached
    np.testing.assert_array_equal(x, pop2.store.genotypes(ctx.individuals, sites))
    xm = pop2.store.genotypes(ctx.mother, sites)
    xf = pop2.store.genotypes(ctx.father, sites)
    np.testing.assert_array_equal(ctx.parental_genotypes(sites, "mother"), xm)
    np.testing.assert_array_equal(ctx.parental_genotypes(sites, "both"), xm + xf)
    founders = pop2.context(0)
    assert not founders.has_parents.any() and founders.parents.size == 0
    assert np.all(founders.parental_genotypes(sites, "both") == 0)
    with pytest.raises(IndexError):
        pop2.context(5)
    with pytest.raises(ValueError, match="p0 must have shape"):
        TraitContext(pop2.store, pop2.table, pop2.values, pop2.streams, pop2.p0[:5], 0)
    other = hand_population(n0=N0, n_sites=M, generations=2, seed=123)
    with pytest.raises(ValueError, match="disagree on the parents"):
        TraitContext(other.store, pop2.table, pop2.values, pop2.streams, pop2.p0, 1)


def test_transmission_from_a_later_trait(pop2):
    arch = Architecture()
    arch.trait("edu", Transmission(source="income", coef=0.5, name="from_parents_income"), Noise(var=1.0))
    arch.trait("income", Causal(source="edu", coef=1.0), Noise(var=1.0))
    real = run(pop2, arch)
    assert np.all(get(pop2, "edu.from_parents_income", 0) == 0)
    ind = gen(pop2, 2)
    inc = pop2.values.get("income")
    want = 0.5 * (inc[pop2.table.mother[ind]] + inc[pop2.table.father[ind]]) / 2
    np.testing.assert_allclose(get(pop2, "edu.from_parents_income", 2), want)
    assert real.diagnostics[2]["missing_parent_values"] == {}


def test_evaluate_a_subset_of_traits(pop2):
    arch = (Architecture().trait("a", Additive(var=0.5, n_causal=40), Noise(var=0.5))
            .trait("b", Additive(var=0.3, n_causal=30), Causal(source="a", coef=0.5), Noise(var=0.2)))
    real = run(pop2, arch)
    full = {t: pop2.values.get(t).copy() for t in ("a", "b")}
    diag = {g: dict(real.diagnostics[g]) for g in range(3)}
    pop2.values.set_generation("b", None, pop2.table.generation_slice(1), np.nan)
    real.evaluate(pop2.context(1), pop2.values, traits="b")
    for t in ("a", "b"):
        np.testing.assert_array_equal(pop2.values.get(t), full[t])
    assert real.diagnostics[1]["generation"] == 1 and set(real.diagnostics[1]) == set(diag[1])
    with pytest.raises(KeyError, match="no trait"):
        real.evaluate(pop2.context(1), pop2.values, traits=["c"])


def test_add_trait_to_a_realized_architecture(pop2):
    from popstatgensim.traits import Trait

    base = Architecture().trait("a", Additive(var=0.5, n_causal=40), Group(by="deme", var=0.2),
                                Noise(var=0.5))
    both = (Architecture().trait("a", Additive(var=0.5, n_causal=40), Group(by="deme", var=0.2),
                                 Noise(var=0.5))
            .trait("b", Additive(var=0.3, n_causal=30), ParentalGenetic(var=0.1, n_causal=30),
                   Noise(var=0.2)))
    both.correlate("b.additive", "b.parental_genetic", r=0.3)
    ref = run(pop2, both)
    ref_b = pop2.values.get("b").copy()
    real = run(pop2, base)
    frozen, draws = real.frozen, real._label_draws
    real.add_trait(both["b"], [("b.additive", "b.parental_genetic", 0.3)], map=pop2.map, founders=pop2.founders,
                   streams=pop2.streams)
    assert real.frozen is frozen and real._label_draws is draws
    assert real.spec.trait_names == ["a", "b"] and real.genetic_labels == ["a.additive", "b.additive", "b.parental_genetic"]
    for g in range(3):
        real.evaluate(pop2.context(g), pop2.values, traits=["b"])
    np.testing.assert_array_equal(pop2.values.get("b"), ref_b)
    with pytest.raises(ValueError, match="already exists"):
        real.add_trait(Trait(name="a", components=(Noise(var=1.0),)), map=pop2.map,
                       founders=pop2.founders, streams=pop2.streams)
    with pytest.raises(ValueError, match="existing trait"):
        real.add_trait(Trait(name="c", components=(Additive(var=0.1, n_causal=5),)),
                       [("c.additive", "a.additive", 0.5)], map=pop2.map, founders=pop2.founders,
                       streams=pop2.streams)
    with pytest.raises(TypeError):
        real.add_trait("c", map=pop2.map, founders=pop2.founders, streams=pop2.streams)


def test_context_coords_override_the_realized_ones(pop2):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    arch = Architecture().trait("t", Field(var=0.3, scale=2.0))
    real = run(pop2, arch, coords=coords)
    before = get(pop2, "t.field", 1).copy()
    moved = coords.copy()
    moved[2] = [9.0, 9.0]
    ctx = TraitContext(pop2.store, pop2.table, pop2.values, pop2.streams, pop2.p0, 1, coords=moved)
    real.evaluate(ctx, pop2.values)
    after = get(pop2, "t.field", 1)
    d = pop2.table.deme[gen(pop2, 1)]
    np.testing.assert_array_equal(after[d < 2], before[d < 2])
    assert np.all(after[d == 2] != before[d == 2])
    with pytest.raises(ValueError, match="coords"):
        TraitContext(pop2.store, pop2.table, pop2.values, pop2.streams, pop2.p0, 1, coords=[1.0, 2.0])
