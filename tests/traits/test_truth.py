"""Tests of traits/truth.py: the decomposition identities, h2 through causal paths, genic
variances, genetic correlations, relative correlations and the JSON form."""

import json

import numpy as np
import pytest
from helpers.hand_population import hand_population

from popstatgensim.core import MissingDataError
from popstatgensim.traits import (
    Additive,
    Architecture,
    Causal,
    Dominance,
    Group,
    Noise,
    ParentalGenetic,
    Threshold,
    TraitValues,
    Transmission,
)

N0 = 400


def architecture():
    arch = Architecture()
    arch.trait("edu", Additive(var=0.4, n_causal=80), ParentalGenetic(var=0.05),
               Transmission(source="edu", coef=0.15), Group(by="sibship", var=0.1),
               Dominance(var=0.05, n_causal=40), Noise(var=0.3, pin=True))
    arch.trait("dis", Additive(var=0.5, n_causal=40), Noise(var=0.5), link=Threshold(prevalence=0.3))
    arch.trait("income", Additive(var=0.2, n_causal=60), Causal(source="edu", coef=0.3),
               Causal(source="dis", coef=1.0), Causal(source="dis.liability", coef=0.2, name="from_lia"),
               Noise(var=0.6))
    arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
    return arch


@pytest.fixture(scope="module")
def evaluated():
    pop = hand_population(n0=N0, n_sites=400, generations=2, seed=11, store_kind="mosaic")
    real = architecture().realize(pop.map, pop.founders, pop.streams)
    for g in range(3):
        pop.evaluate(real, g)
    return pop, real


def last(pop):
    rows = pop.table.generation_slice(-1)
    return np.arange(rows.start, rows.stop)


def val(pop, label, ind):
    t, _, c = label.partition(".")
    return pop.values.get(t, c or None, individuals=ind)


def test_moments_and_shares(evaluated):
    pop, real = evaluated
    t = real.truth(pop.values)                                       # default: latest generation
    ind = last(pop)
    assert t.n == N0 and t.generations == [2] and t.traits == ["edu", "dis", "income"]
    derived = (".g", ".g_add", ".e")
    cols = np.column_stack([val(pop, lab, ind) if not lab.endswith(derived) else
                            np.zeros(N0) for lab in t.labels])
    for i, lab in enumerate(t.labels):
        if not lab.endswith(derived):
            assert np.isclose(t.var[lab], np.var(cols[:, i]))
            assert np.isclose(t.mean[lab], cols[:, i].mean())
    # g is the genetic value of the own genotype (D-0038): additive plus dominance; e := latent - g
    # is the rest, parental (indirect) genetic components included
    e_edu = sum(val(pop, f"edu.{c}", ind) for c in ("parental_genetic", "transmission", "group_sibship", "noise"))
    g_edu = val(pop, "edu.additive", ind) + val(pop, "edu.dominance", ind)
    assert np.isclose(t.var["edu.e"], np.var(e_edu))
    assert np.isclose(t.var["edu.g"], np.var(g_edu))
    assert np.isclose(t.var["edu.g_add"], np.var(val(pop, "edu.additive", ind)))
    assert np.allclose(val(pop, "edu", ind), g_edu + e_edu)
    e_dis = val(pop, "dis.liability", ind) - val(pop, "dis.additive", ind)
    assert np.isclose(t.var["dis.e"], np.var(e_dis))
    i, j = t.labels.index("edu.additive"), t.labels.index("edu.transmission")
    assert np.isclose(t.cov[i, j], np.cov(cols[:, i], cols[:, j], ddof=0)[0, 1])
    assert np.isclose(t.covariance("edu.additive", "edu.transmission"), t.cov[i, j])
    for tr in t.traits:
        comps = [lab for lab in t.share if lab.startswith(tr + ".")]
        pairs = [k for k in t.cov_share if k[0].startswith(tr + ".")]
        assert np.isclose(sum(t.share[c] for c in comps) + sum(t.cov_share[k] for k in pairs), 1.0)
    assert np.isclose(t.var_latent["edu"], t.var_y["edu"])
    assert np.isclose(t.var_latent["dis"], t.var["dis.liability"])
    assert np.isclose(t.var_y["dis"], val(pop, "dis", ind).var())
    assert t.cov_share["edu.additive", "edu.transmission"] == t.cov_share["edu.transmission", "edu.additive"]
    assert ("edu.transmission", "edu.additive") in t.cov_share and t.cov_share.get(("x", "y")) is None
    assert t.pinned == ["edu.noise"]
    assert np.all(np.abs(np.diag(t.corr) - 1) < 1e-12)


def test_h2_follows_causal_paths(evaluated):
    pop, real = evaluated
    t = real.truth(pop.values)
    ind = last(pop)
    a_edu = val(pop, "edu.additive", ind)
    a_inc = val(pop, "income.additive", ind)
    a_dis = val(pop, "dis.additive", ind)
    # income: own A + 0.3 x edu's additive value + 0.2 x dis's (via the liability; the 0/1 y adds none)
    g_total = a_inc + 0.3 * a_edu + 0.2 * a_dis
    assert np.isclose(t.var_A["income"], np.var(g_total))
    assert np.isclose(t.covariance("income.g_add", "income.g_add"), np.var(g_total))
    d_edu = val(pop, "edu.dominance", ind)
    # g also holds dominance, here that of edu passed through the causal path
    assert np.isclose(t.covariance("income.g", "income.g"), np.var(g_total + 0.3 * d_edu))
    assert np.isclose(t.h2["income"], np.var(g_total) / t.var_latent["income"])
    assert np.isclose(t.h2_direct["income"], np.var(a_inc) / t.var_latent["income"])
    assert np.isclose(t.var_A_direct["edu"], np.var(a_edu)) and np.isclose(t.var_A["edu"], np.var(a_edu))
    d = val(pop, "edu.dominance", ind)
    assert np.isclose(t.var_D["edu"], np.var(d))
    assert np.isclose(t.H2["edu"], np.var(a_edu + d) / t.var_latent["edu"])       # Var(g) / Var(latent)
    assert np.isclose(t.var_g["edu"], np.var(a_edu + d))
    assert np.isclose(t.var_D["income"], 0.3**2 * np.var(d))           # dominance passes through too
    assert np.isclose(t.h2["dis"], np.var(a_dis) / t.var["dis.liability"])


def test_genic_variances_and_rg(evaluated):
    pop, real = evaluated
    t = real.truth(pop.values)
    p0 = pop.p0
    assert np.isclose(t.genic["edu.additive"], 0.4) and np.isclose(t.genic["edu.parental_genetic"], 0.05)
    assert np.isclose(t.genic["edu.dominance"], 0.05) and np.isclose(t.genic["income.additive"], 0.2)
    m = p0.size
    full = {}
    for lab in ("edu.additive", "income.additive", "dis.additive"):
        s, b = real.effects(lab)
        full[lab] = np.zeros(m)
        full[lab][s] = b
    b_inc = full["income.additive"] + 0.3 * full["edu.additive"] + 0.2 * full["dis.additive"]
    w = 2 * p0 * (1 - p0)
    assert np.isclose(t.genic_var_A["income"], w @ b_inc**2)
    assert np.isclose(t.genic_var_A["edu"], 0.4)
    ind = last(pop)
    a_edu, a_inc = val(pop, "edu.additive", ind), val(pop, "income.additive", ind) + 0.3 * val(pop, "edu.additive", ind) \
        + 0.2 * val(pop, "dis.additive", ind)
    assert np.isclose(t.rg["edu", "income"], np.corrcoef(a_edu, a_inc)[0, 1])
    assert t.rg["income", "edu"] == t.rg["edu", "income"]
    want = (w @ (full["edu.additive"] * b_inc)) / np.sqrt((w @ full["edu.additive"]**2) * (w @ b_inc**2))
    assert np.isclose(t.rg_genic["edu", "income"], want)
    assert t.genic_current is None
    with pytest.raises(ValueError, match="needs store"):
        real.truth(pop.values, current_freq=True)
    tc = real.truth(pop.values, store=pop.store, current_freq=True)
    s, b = real.effects("edu.additive")
    p = pop.store.genotypes(ind, s).mean(axis=0) / 2
    assert np.isclose(tc.genic_current["edu.additive"], np.sum(2 * p * (1 - p) * b**2))
    p_all = pop.store.genotypes(ind).mean(axis=0) / 2
    assert np.isclose(tc.genic_var_A_current["income"], (2 * p_all * (1 - p_all)) @ b_inc**2)


def test_scope_and_individuals(evaluated):
    pop, real = evaluated
    t = real.truth(pop.values, individuals=np.arange(pop.table.n), trait="income")
    assert t.traits == ["income"] and t.generations == [0, 1, 2] and t.n == pop.table.n
    assert all(lab.startswith("income") for lab in t.labels)
    assert set(t.genic) == {"income.additive"} and t.pinned == []
    assert len(t.rg) == 0
    mask = np.zeros(pop.table.n, bool)
    mask[:N0] = True
    assert real.truth(pop.values, individuals=mask).generations == [0]
    with pytest.raises(KeyError):
        real.truth(pop.values, trait="nope")


def test_relative_correlations(evaluated):
    pop, real = evaluated
    ped = pop.pedigree()
    ind = np.arange(N0, pop.table.n)                                 # generations 1 and 2
    t = real.truth(pop.values, individuals=ind, pedigree=ped,
                   relatives=("full_siblings", "mates", "parent_offspring"))
    from popstatgensim.population.relations import enumerate_relation

    y = pop.values.get("edu")
    sibs = enumerate_relation(ped, "full_siblings", ind)
    a, b = y[sibs[:, 0]], y[sibs[:, 1]]
    want = np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1]                 # double entry
    assert t.n_pairs["full_siblings"] == sibs.shape[0] > 0
    assert np.isclose(t.relatives["full_siblings"]["edu"], want)
    po = enumerate_relation(ped, "parent_offspring", ind)
    assert np.isclose(t.relatives["parent_offspring"]["edu"], np.corrcoef(y[po[:, 0]], y[po[:, 1]])[0, 1])
    assert t.n_pairs["mates"] == N0 // 2                               # generation-1 couples
    assert -1 <= t.relatives["mates"]["edu.additive"] <= 1
    with pytest.raises(ValueError, match="needs pedigree"):
        real.truth(pop.values, relatives=("mates",))


def test_to_dict_is_strict_json(evaluated):
    pop, real = evaluated
    d = real.truth(pop.values, individuals=np.arange(N0)).to_dict()    # founders: some NaN ratios
    s = json.dumps(d, allow_nan=False)
    back = json.loads(s)
    assert back["h2"].keys() == {"edu", "dis", "income"}
    assert "edu.additive~edu.transmission" in back["cov_share"] and "edu~income" in back["rg"]
    assert "effects" not in back
    assert "effects" in real.truth(pop.values).to_dict(effects=True)


def test_truth_needs_evaluated_values(evaluated):
    pop, real = evaluated
    empty = TraitValues(pop.table)
    with pytest.raises(MissingDataError, match="truth"):
        real.truth(empty)
    half = TraitValues(pop.table)
    pop_ctx = pop.context(0)
    real.evaluate(pop_ctx, half)
    with pytest.raises(MissingDataError, match="undefined"):
        real.truth(half, individuals=np.arange(pop.table.n))
