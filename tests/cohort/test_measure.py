"""cohort.measure: exact checks of every measured quantity against a direct computation."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import theory
from popstatgensim.cohort import measure as M
from popstatgensim.quantities import bundles as B
from popstatgensim.population.relations import RELATIONS
from popstatgensim.theory.relatives import PathSignature, predicted_cov


def _am_pop(seed=3, n=600, sites=400, generations=3, partners=None, r=0.5):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=150), psg.Group(by="sibship", var=0.1),
               psg.Noise(var=0.4))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=r),
                        partners=partners or psg.Partners.monogamous(),
                        offspring=psg.Offspring.poisson())
    pop = psg.Population(genome=psg.GenomeMap.uniform(sites, n_chrom=4, morgans=4.0),
                         founders=psg.founders.Independent(n=n), traits=arch, mating=mating,
                         seed=seed)
    return pop.run(generations)


@pytest.fixture(scope="module")
def pop():
    return _am_pop()


def _g_total(pop, ind):
    t = pop.truth(ind, "y")
    s, b = t.effects_A["y"]
    x = pop.genome.genotypes(ind, s).astype(float)
    return (x - 2 * pop.p0[s]) @ b


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


# -- Truth.effects_A ---------------------------------------------------------------------------

def test_truth_effects_A_rebuild_g(pop):
    ind = np.arange(pop.individuals.generation_slice(-1).start, pop.individuals.n)
    np.testing.assert_allclose(_g_total(pop, ind), pop.values.get("y", "additive", individuals=ind),
                               atol=1e-9)
    t = pop.truth(ind)
    np.testing.assert_array_equal(t.p0, pop.p0)
    assert "effects_A" not in t.to_dict() and "p0" not in t.to_dict()
    assert "effects_A" in t.to_dict(effects=True)


# -- mate correlations and segregation variance -----------------------------------------------

def test_mate_correlations_match_union_table(pop):
    mc = B.mate_correlations(pop, "y", values=("y", "g", "additive", "noise"))
    u = pop.unions
    rows = np.flatnonzero(np.asarray(u.generation) == pop.generation)
    mo, fa = np.asarray(u.mother)[rows], np.asarray(u.father)[rows]
    assert mc.generation == pop.generation and mc.n_pairs == rows.size
    y = pop.values.get("y")
    assert mc.rho_y == pytest.approx(_corr(y[mo], y[fa]), abs=1e-12)
    g = pop.values.get("y", "additive")
    assert mc.rho_g == pytest.approx(_corr(g[mo], g[fa]), abs=1e-12)
    assert mc.corr["additive"] == pytest.approx(mc.rho_g, abs=1e-12)        # g = A here
    assert sum(mc.n_pairs_by_round.values()) == mc.n_pairs
    assert mc.rho_y_by_round() == {r: c["y"] for r, c in mc.corr_by_round.items()}
    assert mc.table()[-1]["round"] == "all"
    json.dumps(mc.to_dict())
    assert "Mate correlations of y" in str(mc)
    with pytest.raises(ValueError, match="founders"):
        B.mate_correlations(pop, "y", generation=0)


def test_mate_correlations_per_round_under_polygyny():
    pop = _am_pop(seed=5, partners=psg.Partners(q=[1.0, 0.5]), generations=1)
    mc = B.mate_correlations(pop, "y")
    assert mc.rounds == [0, 1]
    u = pop.unions
    y = pop.values.get("y")
    for r in (0, 1):
        k = (np.asarray(u.generation) == 1) & (np.asarray(u.round) == r)
        mo, fa = np.asarray(u.mother)[k], np.asarray(u.father)[k]
        assert mc.n_pairs_by_round[r] == k.sum()
        assert mc.corr_by_round[r]["y"] == pytest.approx(_corr(y[mo], y[fa]), abs=1e-12)


def test_segregation_variance_by_hand(pop):
    ind = np.arange(pop.individuals.generation_slice(-1).start, pop.individuals.n)
    g = pop.values.get("y", "additive")
    mo, fa = pop.individuals.mother[ind], pop.individuals.father[ind]
    want = np.var(g[ind] - 0.5 * (g[mo] + g[fa]))
    assert B.segregation_variance(pop, "y") == pytest.approx(want, rel=1e-12)
    assert pop.cohort().segregation_variance("y") == pytest.approx(want, rel=1e-12)
    with pytest.raises(ValueError, match="parents"):
        B.segregation_variance(pop, "y", generation=0)


# -- am_quantities ------------------------------------------------------------------------------

def test_am_quantities_match_direct_computation(pop):
    m = B.am_quantities(pop, "y")
    ind = np.arange(pop.individuals.generation_slice(-1).start, pop.individuals.n)
    y = pop.values.get("y", individuals=ind)
    g = pop.values.get("y", "additive", individuals=ind)
    assert m.generation == pop.generation and m.n == ind.size
    assert m.V_A == pytest.approx(np.var(g), rel=1e-10)
    assert m.V_Y == pytest.approx(np.var(y), rel=1e-10)
    assert m.h2 == pytest.approx(m.V_A / m.V_Y, rel=1e-12)
    assert m.V_E == pytest.approx(np.var(y - g), rel=1e-10)
    assert m.h2_cov_free == pytest.approx(m.V_A / (m.V_A + m.V_E), rel=1e-12)
    assert m.corr_g_e == pytest.approx(_corr(g, y - g), abs=1e-10)
    t = pop.truth(ind, "y", current_freq=True)
    assert m.genic_V_A == pytest.approx(t.genic_var_A["y"], rel=1e-12)
    assert m.genic_V_A_current == pytest.approx(t.genic_var_A_current["y"], rel=1e-10)
    s, b = t.effects_A["y"]
    beta = b * np.sqrt(2 * pop.p0[s] * (1 - pop.p0[s]))
    assert m.genic_V_A == pytest.approx(np.sum(beta ** 2), rel=1e-10)
    assert m.M_e == pytest.approx(np.sum(beta ** 2) ** 2 / m.sum_beta4, rel=1e-10)
    # gametic covariance: sum_k b_k^2 Cov(maternal allele, paternal allele)
    h = pop.genome.haplotypes(ind, s).astype(float)
    cov = ((h[:, 0] - h[:, 0].mean(0)) * (h[:, 1] - h[:, 1].mean(0))).mean(0)
    assert m.sum_beta2_a == pytest.approx(float((b * b) @ cov), rel=1e-10, abs=1e-14)
    a_kk = cov / (2 * pop.p0[s] * (1 - pop.p0[s]))
    assert m.mean_a_kk == pytest.approx(a_kk.mean(), rel=1e-10, abs=1e-14)
    # mating fields describe the unions that produced this generation
    mc = B.mate_correlations(pop, "y")
    assert (m.rho_y, m.rho_g, m.n_mate_pairs) == (mc.rho_y, mc.rho_g, mc.n_pairs)
    assert m.var_seg == pytest.approx(B.segregation_variance(pop, "y"), rel=1e-12)
    parents = np.unique(np.concatenate([pop.individuals.mother[ind], pop.individuals.father[ind]]))
    pg = pop.values.get("y", "additive", individuals=parents)
    assert m.parent_V_A == pytest.approx(np.var(pg), rel=1e-10)
    # drift against p0, all sites
    freq = pop.cohort().genotypes.freq
    assert m.drift["mean_abs_dp"] == pytest.approx(np.abs(freq - pop.p0).mean(), rel=1e-10)
    json.dumps(m.to_dict())
    assert "AM measurements of y" in str(m)


def test_am_quantities_founders(pop):
    m = B.am_quantities(pop, "y", generation=0)
    assert m.generation == 0
    assert m.rho_y is None and m.rho_g is None and m.var_seg is None and m.parent_V_A is None
    # p0 is the founder model's latent frequency (D-0099), so the founders already differ from
    # it by the sampling noise of their alleles: the "drift" of generation 0 is that noise
    p0, real = np.asarray(pop.p0), pop.founders.realized_freq()
    assert m.drift["mean_abs_dp"] == pytest.approx(np.mean(np.abs(real - p0)), rel=1e-12)
    assert 0 < m.drift["mean_abs_dp"] < 3 * np.sqrt(0.25 / (2 * pop.founders.n))
    assert m.drift["rel_dhet"] == pytest.approx(
        np.mean(2 * real * (1 - real)) / np.mean(2 * p0 * (1 - p0)) - 1, rel=1e-9)
    assert abs(m.genic_V_A_current / m.genic_V_A - 1) < 0.1
    m2 = B.am_quantities(pop, "y", generation=0, hw_departure=False, drift=False)
    assert m2.sum_beta2_a is None and m2.drift is None
    assert m2.genic_V_A_current == pytest.approx(m.genic_V_A_current, rel=1e-12)


def test_am_quantities_of_a_cohort(pop):
    c = pop.cohort().sample(200)
    m = c.am_quantities("y", drift=False)
    assert m.n == 200 and m.generation == pop.generation
    assert m.V_A == pytest.approx(np.var(c.phenotype("y", "additive")), rel=1e-10)
    assert m.n_mate_pairs == np.unique(c.attr("union")).size


def test_am_quantities_unknown_trait(pop):
    with pytest.raises(KeyError):
        B.am_quantities(pop, "nope")


# -- compare_to_theory and compare_trajectory ---------------------------------------------------

def test_compare_to_theory_evaluates_theory_at_measured_inputs(pop):
    base = B.am_quantities(pop, "y", generation=0)
    m = B.am_quantities(pop, "y")
    cmp = M.compare_to_theory(m, base=base)
    assert [r["equation"] for r in cmp.rows] == [
        "eq:rhog-eq", "eq:VA-eq", "eq:VA-eq-correction", "eq:VA-eq-exact", "eq:hsq-eq",
        "eq:g-seg-var", "eq:g-seg-var-exact"]
    h2_0, VA_0 = base.h2_cov_free, base.V_A
    assert cmp["eq:rhog-eq"]["predicted"] == pytest.approx(theory.predict_rho_g_eq(m.rho_y, h2_0))
    assert cmp["eq:rhog-eq"]["measured"] == m.rho_g
    assert cmp["eq:VA-eq"]["predicted"] == pytest.approx(theory.predict_VA_eq(VA_0, m.rho_g))
    assert cmp["eq:VA-eq-correction"]["predicted"] == pytest.approx(
        theory.predict_VA_eq_corrected(VA_0, m.rho_g, m.M_e))
    assert cmp["eq:VA-eq-exact"]["predicted"] == pytest.approx(
        theory.predict_VA_eq_exact(VA_0, m.sum_beta2_a, m.rho_g))
    assert cmp["eq:hsq-eq"]["measured"] == m.h2_cov_free
    assert cmp["eq:g-seg-var"]["predicted"] == pytest.approx(theory.predict_seg_var(m.V_A, m.rho_g))
    assert cmp["eq:g-seg-var"]["measured"] == m.var_seg
    r = cmp["eq:VA-eq"]
    assert r["rel_err"] == pytest.approx((r["measured"] - r["predicted"]) / r["predicted"])
    # the corrected prediction sits below the plain one under AM
    assert cmp["eq:VA-eq-correction"]["predicted"] < cmp["eq:VA-eq"]["predicted"]
    noisy = M.compare_to_theory(m, base=base, cov_free=False)
    assert noisy["eq:hsq-eq"]["measured"] == m.h2
    assert noisy.inputs["h2_0"] == base.h2
    explicit = M.compare_to_theory(m, VA_0=1.0, h2_0=0.5)
    assert explicit.inputs["VA_0"] == 1.0
    json.dumps(cmp.to_dict())
    assert "eq:VA-eq-exact" in str(cmp) and "eq:VA-eq" in cmp
    with pytest.raises(ValueError, match="base"):
        M.compare_to_theory(m)


def test_compare_to_theory_without_mating_fields_is_nan(pop):
    base = B.am_quantities(pop, "y", generation=0)
    cmp = M.compare_to_theory(base, base=base)
    assert math.isnan(cmp["eq:VA-eq"]["predicted"]) and math.isnan(cmp["eq:VA-eq"]["rel_err"])


def test_compare_trajectory(pop):
    tr = M.compare_trajectory(pop, "y")
    assert [r["generation"] for r in tr.rows] == list(range(pop.n_generations))
    first = tr.rows[0]
    assert first["VA"] == pytest.approx(first["VA_pred"]) == pytest.approx(tr.inputs["h2_0"])
    assert math.isnan(tr.rows[-1]["rho_g"])
    traj = theory.am_trajectory(tr.inputs["h2_0"], tr.inputs["rho_y"], pop.n_generations - 1)
    np.testing.assert_allclose([r["VA_pred"] for r in tr.rows], traj.VA)
    mc = B.mate_correlations(pop, "y", generation=1)
    assert tr.rows[0]["rho_y"] == mc.rho_y
    assert "AM trajectory of y" in str(tr)
    json.dumps(tr.to_dict())


# -- relative covariances -----------------------------------------------------------------------

def _pair_moments(v, a, b, symmetric):
    x, y = v[a], v[b]
    if symmetric:
        x, y = np.r_[x, y], np.r_[y, x]
    return np.mean((x - x.mean()) * (y - y.mean())), _corr(x, y)


def test_relative_covariance_table(pop):
    c = pop.cohort(generations=[-2, -1])
    kinds = ["mates", "parent_offspring", "full_siblings", "first_cousins"]
    rc = c.relative_covariance("y", kinds, values=("y", "g", "group_sibship"))
    assert len(rc.rows) == 12 and rc.n == c.n and rc.generations == c.generations
    y, g, cs = c.phenotype("y"), c.phenotype("y", "additive"), c.phenotype("y", "group_sibship")
    # measured theory inputs
    assert rc.inputs["V_A"] == pytest.approx(np.var(g)) and rc.inputs["V_Y"] == pytest.approx(np.var(y))
    u = pop.unions
    k = np.isin(np.asarray(u.generation), c.generations)
    yall, gall = pop.values.get("y"), pop.values.get("y", "additive")
    mo, fa = np.asarray(u.mother)[k], np.asarray(u.father)[k]
    assert rc.inputs["rho_y"] == pytest.approx(_corr(yall[mo], yall[fa]))
    assert rc.inputs["rho_g"] == pytest.approx(_corr(gall[mo], gall[fa]))
    assert rc.inputs["source"] == dict.fromkeys(("V_A", "V_Y", "rho_y", "rho_g"), "measured")
    assert rc.inputs["generations"] == {"V_A": c.generations, "V_Y": c.generations,
                                        "rho_y": [x - 1 for x in c.generations],
                                        "rho_g": [x - 1 for x in c.generations]}
    # mates: inputs from the mates' own generation and their own matings
    sp = rc.inputs["mates"]
    gen = c.attr("generation")
    pairs = c.pairs("mates")
    sg = sorted(set(gen[pairs.ravel()].tolist()))
    assert sg == [c.generations[0]]                     # the last generation has not mated yet
    own = np.isin(gen, sg)
    assert sp["V_A"] == pytest.approx(np.var(g[own])) and sp["V_Y"] == pytest.approx(np.var(y[own]))
    k2 = np.isin(np.asarray(u.generation), [x + 1 for x in sg])
    mo2, fa2 = np.asarray(u.mother)[k2], np.asarray(u.father)[k2]
    assert sp["rho_y"] == pytest.approx(_corr(yall[mo2], yall[fa2]))
    assert sp["rho_g"] == pytest.approx(_corr(gall[mo2], gall[fa2]))
    assert sp["generations"] == {"V_A": sg, "V_Y": sg, "rho_y": sg, "rho_g": sg}
    assert sp["n_mate_pairs"] == int(k2.sum())
    assert rc.row("mates")["inputs"] == "mates" and rc.row("full_siblings")["inputs"] == "cohort"
    sig = RELATIONS["mates"].signature
    assert rc.row("mates")["pred_cov"] == pytest.approx(
        predicted_cov(sig, sp["V_A"], sp["rho_y"], sp["rho_g"], phenotypic=True))
    assert rc.row("mates")["pred_corr"] == pytest.approx(rc.row("mates")["pred_cov"] / sp["V_Y"])
    ins = [rc.inputs[x] for x in ("V_A", "rho_y", "rho_g")]
    for kind in kinds:
        pairs = c.pairs(kind)
        sym = kind != "parent_offspring"
        for lab, v in (("y", y), ("g", g), ("group_sibship", cs)):
            row = rc.row(kind, lab)
            assert row["n_pairs"] == pairs.shape[0] > 0
            cov, corr = _pair_moments(v, pairs[:, 0], pairs[:, 1], sym)
            assert row["cov"] == pytest.approx(cov, abs=1e-12)
            assert row["corr"] == pytest.approx(corr, abs=1e-12)
            if lab == "group_sibship":
                assert math.isnan(row["pred_cov"]) and math.isnan(row["pred_corr"])
        if kind == "mates":
            continue
        sig = RELATIONS[kind].signature
        assert rc.row(kind, "y")["pred_cov"] == pytest.approx(predicted_cov(sig, *ins, phenotypic=True))
        assert rc.row(kind, "g")["pred_cov"] == pytest.approx(
            predicted_cov(sig, *ins, phenotypic=False))
        assert rc.row(kind)["pred_corr"] == pytest.approx(rc.row(kind)["pred_cov"] / rc.inputs["V_Y"])
    # full siblings: V_A (1 + rho_g) / 2 for both y and g (no proband correction for sinks)
    V_A, rho_g = rc.inputs["V_A"], rc.inputs["rho_g"]
    assert rc.row("full_siblings")["pred_cov"] == pytest.approx(V_A * (1 + rho_g) / 2)
    # the group_sibship component is what makes sibling phenotypes more alike than the theory says
    assert rc.row("full_siblings", "group_sibship")["corr"] == pytest.approx(1.0)
    assert rc.row("first_cousins", "group_sibship")["corr"] < 0.5
    text = str(rc)
    assert "Relative covariances of y" in text and "full_siblings" in text and "pred_corr" in text
    assert f"(generations {c.generations})" in text and "mates of generations" in text
    assert f"mates: theory at" in text and f"their own matings, generation {sg}" in text
    json.dumps(rc.to_dict())
    assert rc.table()[0].keys() == set(rc.columns)


def test_relative_covariance_options(pop):
    c = pop.cohort()
    rc = c.relative_covariance("y", ["full_siblings", PathSignature(4, 2, ((1, 2),))],
                               theory={"rho_g": 0.2, "V_A": 1.0})
    assert [r["kind"] for r in rc.rows[::2]] == ["full_siblings", "first cousins"]
    assert rc.inputs["V_A"] == 1.0 and rc.inputs["source"]["rho_g"] == "given"
    assert rc.row("full_siblings")["pred_cov"] == pytest.approx(0.6)
    assert rc.row(PathSignature(4, 2, ((1, 2),)))["n_pairs"] == c.pairs("first_cousins").shape[0]
    assert "(given: V_A, rho_g)" in str(rc)
    assert rc.inputs["generations"]["V_A"] is None and rc.inputs["generations"]["V_Y"] == c.generations
    with pytest.raises(ValueError, match="theory takes"):
        c.relative_covariance("y", theory={"h2": 0.5})
    # default classes; a class with no pairs in the cohort gives NaNs, not an error
    d = c.relative_covariance("y")
    assert [r["kind"] for r in d.rows[::2]] == list(B.DEFAULT_KINDS)
    po = d.row("parent_offspring")
    assert po["n_pairs"] == 0 and math.isnan(po["cov"]) and not math.isnan(po["pred_cov"])


def test_relative_covariance_founders_have_no_mate_correlation(pop):
    rc = pop.cohort(generation=0).relative_covariance("y", ["full_siblings"])
    assert math.isnan(rc.inputs["rho_y"]) and rc.inputs["n_mate_pairs"] == 0
    assert rc.row("full_siblings")["n_pairs"] == 0
