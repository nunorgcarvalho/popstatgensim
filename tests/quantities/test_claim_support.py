"""Quantity API additions for claim lowering (integration design 3.2-3.4, 5.8): the statistics
``max`` ``min`` ``rms`` ``each``, the site reductions ``sum_sites`` and ``mean_sites``, parent
roles on individual-and-site variables, origin labels, ``Theta_uv`` ``IBS_uv`` ``IBS`` ``g_perp``
``delta`` ``kappa``, and the reserved-name helper."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.population.relations import enumerate_relation
from popstatgensim import quantities as Q
from popstatgensim.quantities import site as S
from popstatgensim.traits.truth import additive_effects


def _pop(n=120, sites=160, generations=3, seed=3, n_causal=40):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.6, n_causal=n_causal), psg.Noise(var=0.4))
    return psg.Population(genome=psg.GenomeMap.uniform(sites, n_chrom=2, morgans=2.0),
                          founders=psg.founders.Independent(n=n), traits=arch,
                          mating=psg.Mating(), seed=seed).run(generations)


@pytest.fixture(scope="module")
def pop():
    return _pop()


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort()


@pytest.fixture(scope="module")
def dense(pop, cohort):
    ids = np.asarray(cohort.idx)
    hap = pop.genome.haplotypes(ids).astype(float)
    p = np.asarray(pop.p0)
    sites, b = additive_effects(pop.architecture, "y")
    beta = np.zeros(p.size)
    beta[sites] = b
    return dict(ids=ids, hap=hap, G=hap.sum(1), p=p, beta=beta, causal=sites,
                g=pop.values.get("y", "additive", individuals=ids), y=pop.values.get("y", None, individuals=ids))


# -- max, min, rms -------------------------------------------------------------------------------

def test_max_min_rms_values_and_standard_errors(pop, cohort, dense):
    g = dense["g"]
    mx, mn, rms = (Q.measure(pop, f"{s}(g)", cohort) for s in ("max", "min", "rms"))
    assert mx.value == pytest.approx(g.max()) and mn.value == pytest.approx(g.min())
    assert rms.value == pytest.approx(np.sqrt(np.mean(g ** 2)))
    assert mx.se_method == "none" and np.isnan(mx.se) and mn.se_method == "none"
    assert rms.se_method == "analytic" and rms.se > 0
    # delta method on mean(z^2)
    sq = g ** 2
    assert rms.se == pytest.approx(np.sqrt(np.var(sq) / g.size) / (2 * rms.value))
    assert rms.n_units == g.size


def test_rms_jackknife_over_pairs_and_max_under_by(pop, cohort):
    m = Q.measure(pop, "rms(g[i] - g[j]; pairs=full_siblings)", cohort)
    assert m.se_method == "jackknife" and m.se > 0 and m.n_groups > 1
    by = Q.measure(pop, "max(g; by=sex)", cohort)
    assert by.index["name"] == "sex" and len(by.value) == 2


def test_max_of_identity_is_floating_point_small(pop, cohort):
    m = Q.measure(pop, "max(abs(g - 0.5*g[mother] - 0.5*g[father] - g_perp))", cohort)
    assert m.value < 1e-12
    assert Q.measure(pop, "rms(g - g)", cohort).value == 0.0


def test_new_statistics_round_trip_the_grammar():
    for text in ("max(abs(g - 2*h_m))", "rms(g[i] - g[j]; pairs=mates)",
                 "each(beta_std**2; over=sites, sites=causal)", "min(sum_sites(beta*x))",
                 "mean(mean_sites(x_u[i]*x_v[j]); pairs=mates)"):
        d = Q.parse(text)
        assert Q.parse(Q.format(d)) == d
    assert {"max", "min", "rms", "each"} <= set(Q.STATISTICS)


def test_extremes_of_exact_pedigree_values_are_exact(pop, cohort):
    m = Q.measure(pop, "max(Theta_hat; pairs=full_siblings)", cohort)
    assert m.se_method == "exact" and m.se == 0.0 and m.value >= 0.25 - 1e-9


# -- each ------------------------------------------------------------------------------------------

def test_each_over_sites_is_a_labeled_vector(pop, cohort, dense):
    m = Q.measure(pop, "each(beta; over=sites, sites=causal)", cohort)
    assert m.index == {"name": "site", "labels": dense["causal"].tolist()}
    np.testing.assert_allclose(m.value, dense["beta"][dense["causal"]])
    assert m.se_method == "exact" and set(m.se) == {0.0}
    d = Q.measure(pop, "each(delta; over=sites, sites=causal)", cohort)
    np.testing.assert_array_equal(d.value, np.sign(dense["beta"][dense["causal"]]))
    w = Q.measure(pop, "each(beta; over=sites, sites=causal, where=beta > 0)", cohort)
    assert all(v > 0 for v in w.value) and len(w.value) == int((dense["beta"] > 0).sum())
    # a cohort value has no standard error
    pn = Q.measure(pop, "each(p_now; over=sites, sites=[1, 5, 9])", cohort)
    assert pn.index["labels"] == [1, 5, 9] and pn.se_method == "none"


def test_each_is_refused_over_individuals_and_pairs(pop, cohort):
    with pytest.raises(ValueError, match="not people"):
        Q.measure(pop, "each(g)", cohort)
    with pytest.raises(ValueError, match="not people"):
        Q.measure(pop, "each(g[i] - g[j]; pairs=mates)", cohort)
    with pytest.raises(ValueError, match="pairs"):
        Q.measure(pop, "each(beta; over=sites, pairs=mates)", cohort)
    with pytest.raises(ValueError, match="by="):
        Q.measure(pop, "each(beta; over=sites, by=site)", cohort)


# -- sum_sites, mean_sites ---------------------------------------------------------------------

def test_sum_sites_recomputes_g_from_genotypes(pop, cohort, dense):
    vals = Q.values(pop, "sum_sites(beta*x)", dense["ids"])
    np.testing.assert_allclose(vals, dense["g"], atol=1e-10)
    np.testing.assert_allclose(Q.values(pop, "sum_sites(beta*x_m) + sum_sites(beta*x_p) - g",
                                        dense["ids"]), 0, atol=1e-10)
    assert Q.measure(pop, "max(abs(sum_sites(beta*x) - g))", cohort).value < 1e-10
    M = dense["p"].size
    np.testing.assert_allclose(Q.values(pop, "mean_sites(beta*x)", dense["ids"]), dense["g"] / M,
                               atol=1e-12)


def test_sum_sites_honors_sites_and_trait_and_weights(pop, cohort, dense):
    s = [3, 4, 10, 70]
    vals = Q.values(pop, "sum_sites(2*x_std*p)", dense["ids"])      # no sites option: all sites
    p, G = dense["p"], dense["G"]
    het = 2 * p * (1 - p)
    xs = np.where(het > 0, (G - 2 * p) / np.sqrt(np.where(het > 0, het, 1)), 0.0)
    np.testing.assert_allclose(vals, (2 * xs * p).sum(1), atol=1e-10)
    m = Q.measure(pop, f"mean(sum_sites(G); sites={s})", cohort)
    assert m.value == pytest.approx(G[:, s].sum(1).mean())
    mm = Q.measure(pop, f"mean(mean_sites(G); sites={s})", cohort)
    assert mm.value == pytest.approx(G[:, s].mean())


def test_sum_sites_on_pairs_and_inside_by_site(pop, cohort, dense):
    # pairs: the sum over sites of the allele product
    m = Q.measure(pop, "mean(sum_sites(x[i]*x[j]); pairs=full_siblings, sites=[0, 1, 2, 3])", cohort)
    from popstatgensim.population.relations import enumerate_relation

    pairs = enumerate_relation(pop.pedigree, "full_siblings", np.asarray(cohort.idx))
    a, b = pairs[:, 0], pairs[:, 1]
    pos = {int(i): k for k, i in enumerate(dense["ids"])}
    keep = [(pos[int(i)], pos[int(j)]) for i, j in zip(a, b) if int(i) in pos and int(j) in pos]
    X = dense["G"] - 2 * dense["p"]
    ref = np.mean([(X[i, :4] * X[j, :4]).sum() for i, j in keep])
    assert m.value == pytest.approx(ref, rel=1e-9)
    # a per-individual reduction inside by=site is the same number at every site
    r = Q.measure(pop, "mean(mean_sites(G); by=site, sites=[1, 2, 3])", cohort)
    assert len(set(np.round(r.value, 12))) == 1


def test_sum_sites_misuse_is_refused(pop, cohort):
    with pytest.raises(ValueError, match="nested"):
        Q.measure(pop, "mean(sum_sites(mean_sites(x)))", cohort)
    with pytest.raises(ValueError, match="over=sites"):
        Q.measure(pop, "sum(sum_sites(beta); over=sites)", cohort)
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(x)", cohort)                           # outside sum_sites
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(x + sum_sites(x))", cohort)            # the bare x is still outside


def test_sum_sites_streams_in_blocks_and_stays_below_a_dense_matrix(monkeypatch):
    """Memory bound: no more than one block of ``n x w`` cells is decoded at a time, and the
    traced peak stays well under the ``n x M`` array a dense evaluation would build."""
    pop = _pop(n=150, sites=1500, generations=2, seed=3, n_causal=100)
    c = pop.cohort()
    n, M = len(c.idx), 1500
    width = 50
    monkeypatch.setattr(S, "MAX_BLOCK_CELLS", n * width)
    sizes: list[int] = []
    decode = S._decode

    def spy(ctx, ids, sites, what):
        out = decode(ctx, ids, sites, what)
        sizes.append(out.size)
        return out

    monkeypatch.setattr(S, "_decode", spy)
    Q.measure(pop, "mean(sum_sites(beta*x))", c)          # warm the shared per-population caches
    sizes.clear()
    tracemalloc.start()
    m = Q.measure(pop, "max(abs(sum_sites(beta*x) - g))", c)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert m.value < 1e-10
    assert max(sizes) <= n * width                         # one block, never n x M
    assert len(sizes) == -(-M // width)                    # ceil(M / width) blocks
    assert peak < 0.5 * n * M * 8                          # under half the dense float matrix
    # the cap works: a smaller block gives more, smaller blocks and the same answer
    sizes.clear()
    monkeypatch.setattr(S, "MAX_BLOCK_CELLS", n * 10)
    m2 = Q.measure(pop, "max(abs(sum_sites(beta*x) - g))", c)
    assert max(sizes) <= n * 10 and len(sizes) == -(-M // 10) and m2.value < 1e-10


# -- parent roles on individual-and-site variables -------------------------------------------

def test_parent_roles_on_site_variables(pop, cohort, dense):
    ids = dense["ids"]
    par = np.column_stack([pop.pedigree.mother[ids], pop.pedigree.father[ids]])
    assert (par >= 0).all()
    m = Q.measure(pop, "mean(x_m[mother]; by=site, sites=[2, 3])", cohort)
    hap_all = pop.genome.haplotypes(par[:, 0]).astype(float)
    np.testing.assert_allclose(m.value, (hap_all[:, 0, [2, 3]] - dense["p"][[2, 3]]).mean(0))
    # parent genetic value from genotypes: sum_sites(beta*x[mother]) = g[mother]
    d = Q.measure(pop, "max(abs(sum_sites(beta*x[mother]) - g[mother]))", cohort)
    assert d.value < 1e-10
    d2 = Q.measure(pop, "max(abs(g - 0.5*sum_sites(beta*x[mother]) - 0.5*sum_sites(beta*x[father])"
                        " - g_perp))", cohort)
    assert d2.value < 1e-10
    # individuals without both parents recorded drop out, as for v[mother]
    founders = pop.cohort(0)
    f = Q.measure(pop, "mean(sum_sites(beta*x[mother]))", founders)
    assert f.n_units == 0


# -- origin labels -------------------------------------------------------------------------------

def test_one_origin_letter_gives_an_origin_level(pop, cohort, dense):
    m = Q.measure(pop, "mean(mean_sites(x_u))", cohort)
    assert m.index == {"name": "origin", "labels": ["m", "p"]}
    hap, p = dense["hap"], dense["p"]
    np.testing.assert_allclose(m.value, [(hap[:, u] - p).mean() for u in range(2)], atol=1e-12)
    s = Q.measure(pop, "var(x_u; by=site, sites=[4, 5])", cohort)
    assert s.index["name"] == ["origin", "site"]
    assert s.index["labels"] == [["m", 4], ["m", 5], ["p", 4], ["p", 5]]
    # the request text is kept as written
    assert m.quantity["args"] == ["mean_sites(x_u)"]


def test_two_origin_letters_give_origin_u_and_origin_v(pop, cohort, dense):
    m = Q.measure(pop, "mean(mean_sites(x_u[i]*x_v[j]); pairs=full_siblings, sites=[1, 2, 3])", cohort)
    assert m.index["name"] == ["origin_u", "origin_v"]
    assert m.index["labels"] == [["m", "m"], ["m", "p"], ["p", "m"], ["p", "p"]]
    mp = Q.measure(pop, "mean(mean_sites(x_m[i]*x_p[j]); pairs=full_siblings, sites=[1, 2, 3])", cohort)
    assert m.value[1] == pytest.approx(mp.value)
    g = Q.measure(pop, "mean(mean_sites(x_u[i]*x_v[j]); pairs=full_siblings, sites=[1, 2, 3])",
                  cohort, on={"generation": "each"})
    assert g.index["name"] == ["generation", "origin_u", "origin_v"]


def test_origin_role_is_the_parent_on_that_side(pop, cohort, dense):
    ids = dense["ids"]
    m = Q.measure(pop, "mean(x_m[u]; by=site, sites=[2, 3])", cohort)
    mother = Q.measure(pop, "mean(x_m[mother]; by=site, sites=[2, 3])", cohort)
    father = Q.measure(pop, "mean(x_m[father]; by=site, sites=[2, 3])", cohort)
    assert m.index["name"] == ["origin", "site"]
    np.testing.assert_allclose(m.value, list(mother.value) + list(father.value))
    del ids
    with pytest.raises(ValueError, match="origin letter"):
        Q.values(pop, "g[u]", dense["ids"])


def test_origin_templates_are_not_applied_to_ordinary_names(pop, cohort):
    # `u` alone is a plain name (an unknown variable here), not a template
    with pytest.raises(ValueError, match="unknown variable"):
        Q.measure(pop, "mean(u)", cohort)


# -- Theta_uv, IBS_uv, IBS ---------------------------------------------------------------------

def test_theta_uv_per_site_averages_to_the_site_averaged_variables(pop, cohort):
    m = Q.measure(pop, "mean(mean_sites(Theta_uv); pairs=full_siblings)", cohort)
    assert m.index["name"] == ["origin_u", "origin_v"]
    for k, name in enumerate(("Theta_mm", "Theta_mp", "Theta_pm", "Theta_pp")):
        ref = Q.measure(pop, f"mean({name}; pairs=full_siblings)", cohort)
        assert m.value[k] == pytest.approx(ref.value, abs=1e-12), name
    # per site: a mean of 0/1 indicators over the pairs
    s = Q.measure(pop, "mean(Theta_uv; pairs=full_siblings, by=site, sites=[0, 1])", cohort)
    assert s.index["name"] == ["origin_u", "origin_v", "site"] and len(s.value) == 8
    assert all(0.0 <= v <= 1.0 for v in s.value)
    # where= on the pair-and-site variable: the fraction of pairs with Theta_uv == 0 at a site
    f = Q.measure(pop, "fraction(Theta_uv == 0; pairs=full_siblings, by=site, sites=[0])", cohort)
    one = Q.measure(pop, "mean(Theta_uv; pairs=full_siblings, by=site, sites=[0])", cohort)
    np.testing.assert_allclose(np.asarray(f.value) + np.asarray(one.value), 1.0, atol=1e-12)


def test_theta_uv_needs_pairs_and_genomes(pop, cohort):
    with pytest.raises(ValueError, match="pairs"):
        Q.measure(pop, "mean(mean_sites(Theta_uv))", cohort)
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(Theta_uv; pairs=full_siblings)", cohort)


def test_ibs_uv_and_ibs_against_dense(pop, cohort, dense):
    from popstatgensim.population.relations import enumerate_relation

    pairs = enumerate_relation(pop.pedigree, "full_siblings", np.asarray(cohort.idx))
    a, b = pairs[:, 0], pairs[:, 1]
    pos = {int(i): k for k, i in enumerate(dense["ids"])}
    ok = [(pos[int(i)], pos[int(j)]) for i, j in zip(a, b) if int(i) in pos and int(j) in pos]
    ia, ib = np.array([k[0] for k in ok]), np.array([k[1] for k in ok])
    hap = dense["hap"]
    ref = {(u, v): (hap[ia, u] == hap[ib, v]).mean(1) for u in range(2) for v in range(2)}
    m = Q.measure(pop, "mean(mean_sites(IBS_uv); pairs=full_siblings, symmetrize=false)", cohort)
    for k, (u, v) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        assert m.value[k] == pytest.approx(ref[(u, v)].mean(), abs=1e-12)
    ibs = Q.measure(pop, "mean(IBS; pairs=full_siblings, symmetrize=false)", cohort)
    assert ibs.value == pytest.approx(np.mean([ref[k].mean() for k in ref]), abs=1e-12)
    assert ibs.value == pytest.approx(np.mean(m.value), abs=1e-12)
    sub = Q.measure(pop, "mean(IBS; pairs=full_siblings, symmetrize=false, sites=[0, 1, 2])", cohort)
    assert sub.value == pytest.approx(np.mean([(hap[ia, u, :3] == hap[ib, v, :3]).mean()
                                               for u in range(2) for v in range(2)]), abs=1e-12)


# -- g_perp, delta, kappa ----------------------------------------------------------------------

def test_g_perp_is_the_segregation_residual(pop, cohort, dense):
    ids = dense["ids"]
    gp = Q.values(pop, "g_perp", ids)
    g = Q.values(pop, "g_add", ids)
    mo, fa = pop.pedigree.mother[ids], pop.pedigree.father[ids]
    np.testing.assert_allclose(gp, g - 0.5 * Q.values(pop, "g_add", mo) - 0.5 * Q.values(pop, "g_add", fa),
                               atol=1e-10)
    # and equals the sum over sites of beta * x_perp
    np.testing.assert_allclose(Q.values(pop, "sum_sites(beta*x_perp)", ids), gp, atol=1e-10)
    var = Q.measure(pop, "var(g_perp)", cohort)
    assert var.value == pytest.approx(np.var(gp))
    # founders have no parents: they drop out of a statistic that reads g_perp
    assert Q.measure(pop, "mean(g_perp)", pop.cohort(0)).n_units == 0
    assert Q.needs("var(g_perp)") >= {"effects"}


def test_delta_is_the_sign_of_beta(pop, cohort, dense):
    m = Q.measure(pop, "mean(delta*beta; over=sites)", cohort)
    assert m.value == pytest.approx(np.abs(dense["beta"]).mean())
    d = Q.measure(pop, "each(delta; over=sites)", cohort)
    np.testing.assert_array_equal(d.value, np.sign(dense["beta"]))
    assert "delta" in Q.VARIABLES and Q.VARIABLES["delta"].unit == "site"


def test_kappa_is_the_kurtosis_of_standardized_effects(pop, cohort, dense):
    k = Q.measure(pop, "kappa", cohort)
    p = dense["p"][dense["causal"]]
    bs = dense["beta"][dense["causal"]] * np.sqrt(2 * p * (1 - p))
    assert k.value == pytest.approx(np.mean(bs ** 4) / np.mean(bs ** 2) ** 2)
    assert k.se_method == "exact" and k.n_units == dense["causal"].size
    # kappa = M / M_e over the causal sites
    me = Q.measure(pop, "M_e", cohort)
    assert k.value == pytest.approx(dense["causal"].size / me.value)
    big = _pop(n=60, sites=600, generations=1, seed=9, n_causal=500)
    kb = Q.measure(big, "kappa", big.cohort())
    assert 2.0 < kb.value < 4.5                                   # normal effects: about 3


def _dist_pop(dist, **extra):
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.6, n_causal=400, dist=dist), psg.Noise(var=0.4))
    return psg.Population(genome=psg.GenomeMap.uniform(500, n_chrom=2, morgans=2.0),
                          founders=psg.founders.Independent(n=40), traits=arch,
                          mating=psg.Mating(), seed=5).run(1)


@pytest.mark.parametrize("dist, expected", [
    ("normal", 3.0), ("laplace", 6.0), ("equal", 1.0), ("equal_symmetric", 1.0),
    # 3 sum w v^2 / (sum w v)^2: weights 0.9 / 0.1, variances 0.5 / 5.5 (mean variance 1)
    (("mixture", (0.9, 0.1), (0.5, 5.5)), 3 * (0.9 * 0.25 + 0.1 * 30.25) / 1.0),
])
def test_kappa_theory_is_the_kurtosis_of_the_effect_distribution_in_the_spec(dist, expected):
    from popstatgensim.traits.effects import effect_distribution_kurtosis

    assert effect_distribution_kurtosis(dist) == pytest.approx(expected)
    pop = _dist_pop(dist)
    k = Q.measure(pop, "kappa_theory", pop.cohort())
    assert k.value == pytest.approx(expected) and k.se_method == "exact"
    # the realized kurtosis keeps its own names and is a draw about the theoretical one
    r = Q.measure(pop, "kappa_realized", pop.cohort())
    assert Q.measure(pop, "kappa", pop.cohort()).value == r.value


def test_kappa_theory_reads_no_draw_and_the_realized_kappa_does():
    """Neither the cohort nor the effect draw is read, so a redraw of the effects leaves it alone
    (one number per population), where the realized kurtosis is redrawn."""
    assert Q.needs("kappa_theory") == set()
    assert Q.needs("kappa_realized") == {"effects"} == Q.needs("kappa")
    assert Q.FUNCTIONS["kappa_theory"].dimensionless and Q.FUNCTIONS["kappa_realized"].dimensionless


def test_kappa_theory_refuses_what_has_no_single_drawn_distribution():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.3, n_causal=50), psg.Additive(var=0.3, n_causal=50, name="B"),
               psg.Noise(var=0.4))
    pop = psg.Population(genome=psg.GenomeMap.uniform(200, n_chrom=2, morgans=2.0),
                         founders=psg.founders.Independent(n=30), traits=arch,
                         mating=psg.Mating(), seed=5).run(1)
    with pytest.raises(ValueError, match="2 additive components"):
        Q.measure(pop, "kappa_theory", pop.cohort())


# -- reserved names -------------------------------------------------------------------------------

def test_reserved_name_helper():
    f = Q.reserved_name
    assert f("g") == "variable" and f("x_u") == "variable" and f("Theta_uv") == "variable"
    assert f("delta") == "variable" and f("g_perp") == "variable" and f("IBS_uv") == "variable"
    assert f("kappa") == "function" and f("M_e") == "function"
    assert f("max") == "statistic" and f("each") == "statistic" and f("rms") == "statistic"
    assert f("sum_sites") == "expression function" and f("log") == "expression function"
    for free in ("additive", "noise", "dominance", "u", "x_w", "Theta_zz"):
        assert f(free) is None and not Q.is_reserved_name(free)
    assert Q.is_reserved_name("A") and Q.is_reserved_name("estimator.h2_greml") in (True, False)


# -- pool=true ----------------------------------------------------------------------------------

def test_pool_makes_one_index_set_and_reports_pairs_per_relation():
    pop = _pop(n=200, sites=80, generations=4, seed=3)
    c = pop.cohort(generations=[1, 2, 3, 4])
    rels = "parent_offspring+grandparent_grandchild+full_siblings"
    sep = Q.measure(pop, f"slope(g[i]*g[j] ~ d_deg; pairs={rels})", c)
    pooled = Q.measure(pop, f"slope(g[i]*g[j] ~ d_deg; pairs={rels}, pool=true)", c)
    # without pool: one value per relation (and coefficient); with it, one fit
    assert sep.index["name"] == ["relation", "coefficient"] and len(sep.value) == 6
    assert pooled.index["name"] == "coefficient" and len(pooled.value) == 2
    counts = pooled.provenance["pairs_by_relation"]
    assert set(counts) == {"parent_offspring", "grandparent_grandchild", "full_siblings"}
    assert pooled.n_units == [sum(counts.values())] * 2
    assert sep.n_units[::2] == [counts[k] for k in counts]
    # the degree (the coalescence-path length) is constant inside a relation, so a per-relation
    # slope on it is undetermined (null, units kept), while pooling spreads it across relations
    assert sep.value[1::2] == [None] * 3 and sep.n_units[1::2] == [counts[k] for k in counts]
    assert all(v is not None for v in pooled.value) and all(e is not None for e in pooled.se)
    sd = Q.measure(pop, f"sd(d_deg; pairs={rels}, pool=true)", c).value
    within = Q.measure(pop, "sd(d_deg; pairs=grandparent_grandchild)", c).value
    assert sd > 5 * within
    # without pool, no provenance entry
    assert "pairs_by_relation" not in sep.provenance


def test_pool_counts_a_pair_in_two_relations_once_and_needs_pairs():
    pop = _pop(n=150, sites=60, generations=3, seed=5)
    c = pop.cohort(generations=[1, 2, 3])
    both = Q.measure(pop, "count(; pairs=parent_offspring+mother_offspring, pool=true)", c)
    po = Q.measure(pop, "count(; pairs=parent_offspring)", c)
    assert both.value == po.value and both.n_units == po.n_units
    assert both.provenance["pairs_by_relation"]["mother_offspring"] > 0
    with pytest.raises(ValueError, match="pairs"):
        Q.measure(pop, "mean(g; pool=true)", c)
    # a request carrying pool round-trips the grammar
    d = Q.parse("mean(g[i]; pairs=close_family, pool=true)")
    assert d["pool"] is True and Q.parse(Q.format(d)) == d
    # origin letters and pooling together keep the provenance
    m = Q.measure(pop, "mean(mean_sites(x_u[i]); pairs=full_siblings+parent_offspring, pool=true)", c)
    assert m.index["name"] == "origin" and "pairs_by_relation" in m.provenance


# -- named relatives: Theta_hat[mother, father], y[mother.mother], two-role sum_sites ----------

@pytest.fixture(scope="module")
def deep():
    return _pop(n=100, sites=80, generations=4, seed=3)


def test_pair_variable_of_two_named_relatives(deep):
    c = deep.cohort()
    ids = np.asarray(c.idx)
    ped = deep.pedigree
    mo, fa = ped.mother[ids], ped.father[ids]
    ref = ped.kinship(mo, fa, None)
    m = Q.measure(deep, "mean(Theta_hat[mother, father])", c)
    assert m.value == pytest.approx(ref.mean()) and m.se_method == "exact" and m.se == 0.0
    assert Q.measure(deep, "max(Theta_hat[mother, father])", c).value == pytest.approx(ref.max())
    np.testing.assert_allclose(Q.values(deep, "Theta_hat[mother, father]", ids), ref)
    # the two slots may be any paths; one-slot reads of individual variables still work
    np.testing.assert_allclose(Q.values(deep, "Theta_hat[mother, mother]", ids), ped.kinship(mo, mo, None))
    f = Q.measure(deep, "mean(f_hat[mother])", c)
    assert f.value == pytest.approx(ped.inbreeding(mo, None).mean())
    assert Q.needs("mean(Theta_hat[mother, father])") == {"pedigree"}
    with pytest.raises(ValueError, match="pair variable"):
        Q.measure(deep, "mean(Theta_hat[mother])", c)
    with pytest.raises(ValueError, match="two roles"):
        Q.measure(deep, "mean(y[mother, father])", c)
    with pytest.raises(ValueError, match="individual statistics"):
        Q.measure(deep, "mean(y[mother.mother]; pairs=full_siblings)", c)


def test_nested_accessors_are_function_applications(deep):
    c = deep.cohort()
    ids = np.asarray(c.idx)
    ped = deep.pedigree
    gm = ped.mother[ped.mother[ids]]
    assert (gm >= 0).all()
    y = Q.values(deep, "y", np.arange(ped.n))
    m = Q.measure(deep, "mean(y[mother.mother])", c)
    assert m.value == pytest.approx(y[gm].mean()) and m.n_units == ids.size
    np.testing.assert_allclose(Q.values(deep, "y[mother.father] - y[father.mother]", ids),
                               y[ped.father[ped.mother[ids]]] - y[ped.mother[ped.father[ids]]])
    # an ancestor not recorded drops the individual, as for v[mother]
    assert Q.measure(deep, "mean(y[mother.mother])", deep.cohort(1)).n_units == 0
    with pytest.raises(ValueError, match="without one recorded"):
        Q.values(deep, "y[mother.mother]", np.asarray(deep.cohort(1).idx))
    # the accessor form is canonical text and round-trips; the dotted walk reads the same
    d = Q.parse("mean(y[mother.mother] + Theta_hat[mother,father])")
    assert d["args"] == ["y[mother(mother)] + Theta_hat[mother, father]"]
    assert Q.parse(Q.format(d)) == d
    # on individual-and-site variables, and inside sum_sites
    s = Q.measure(deep, "max(abs(sum_sites(beta*x[mother.mother]) - g[mother.mother]))", c)
    assert s.value < 1e-10
    # an origin letter in a path: x_m[u.mother] is the mother's mother (u = m), the father's mother (p)
    o = Q.measure(deep, "mean(x_m[u.mother]; by=site, sites=[3])", c)
    assert o.index["labels"] == [["m", 3], ["p", 3]]
    mm = Q.measure(deep, "mean(x_m[mother.mother]; by=site, sites=[3])", c)
    assert o.value[0] == pytest.approx(mm.value[0])


def test_sum_sites_takes_both_roles_of_a_pair(deep):
    c = deep.cohort()
    m = Q.measure(deep, "mean(sum_sites((2*p*q)**0.5 * x[i]*x[j]); pairs=close_family, "
                        "sites=[0, 1, 2, 3, 4, 5])", c)
    assert m.index["name"] == "relation" and len(m.value) > 1
    ref = Q.measure(deep, "mean(sum_sites((2*p*q)**0.5 * x[i]*x[j]); pairs=full_siblings, "
                          "sites=[0, 1, 2, 3, 4, 5])", c)
    k = m.index["labels"].index("full_siblings")
    assert m.value[k] == pytest.approx(ref.value)
    # against a dense computation for one relation, undoubled
    from popstatgensim.population.relations import enumerate_relation

    pairs = enumerate_relation(deep.pedigree, "full_siblings", np.asarray(c.idx))
    ids = np.asarray(c.idx)
    pos = {int(i): k for k, i in enumerate(ids)}
    G = deep.genome.haplotypes(ids).astype(float).sum(1)
    p = np.asarray(deep.p0)
    X = (G - 2 * p) * np.sqrt(2 * p * (1 - p))
    ia = np.array([pos[int(i)] for i in pairs[:, 0]])
    ib = np.array([pos[int(j)] for j in pairs[:, 1]])
    w = Q.measure(deep, "mean(sum_sites((2*p*q)**0.5 * x[i]*x[j]); pairs=full_siblings, "
                        "symmetrize=false, sites=[0, 1, 2, 3, 4, 5])", c)
    assert w.value == pytest.approx((X[ia, :6] * (G[ib, :6] - 2 * p[:6])).sum(1).mean(), rel=1e-9)
    # pooled, with pairs_by_relation
    pl = Q.measure(deep, "mean(sum_sites(x[i]*x[j]); pairs=close_family, pool=true, sites=[0, 1])", c)
    assert pl.index is None and "pairs_by_relation" in pl.provenance


# -- relatives of a pair member in a pair statistic: f_hat[i.mother], Theta_hat[i.mother, i.father] ----

def measure_all(ped, request):
    """A request on every individual of a bare pedigree (with no cohort a request is measured at
    the latest generation, design 3.5)."""
    return Q.measure(ped, request, np.arange(ped.n))


@pytest.fixture(scope="module")
def hand_ped():
    """Founders 0-3; gen 1: 4,5 (full sibs of 0 x 1) and 6,7 (full sibs of 2 x 3); gen 2: 8,9 from
    4 x 5 (full sibs mating) and 10,11 from 6 x 7; gen 3: 12,13 from 8 x 10."""
    from popstatgensim.population import Pedigree

    mother = [-1] * 4 + [0, 0, 2, 2, 4, 4, 6, 6, 8, 8]
    father = [-1] * 4 + [1, 1, 3, 3, 5, 5, 7, 7, 10, 10]
    return Pedigree(np.array(mother), np.array(father), np.array([0] * 4 + [1] * 4 + [2] * 4 + [3] * 2))


def test_relatives_of_a_pair_member_match_hand_values(hand_ped):
    # full-sibling pairs (4,5) (6,7) (8,9) (10,11) (12,13); inbreeding f(8) = f(10) = 1/4, all else 0
    # f_hat[i.mother]: mothers 0, 2, 4, 6, 8 -> 0, 0, 0, 0, 1/4: mean 1/20
    assert measure_all(hand_ped, "mean(f_hat[i.mother]; pairs=full_siblings)").value == pytest.approx(0.05)
    # the same for the father (1, 3, 5, 7, 10) and, as the pairs are full sibs, for j
    assert measure_all(hand_ped, "mean(f_hat[i.father]; pairs=full_siblings)").value == pytest.approx(0.05)
    assert measure_all(hand_ped, "mean(f_hat[j.mother]; pairs=full_siblings)").value == pytest.approx(0.05)
    # Theta of the parents: 0 (0,1), 0 (2,3), 1/4 (4,5 sibs), 1/4 (6,7 sibs), 0 (8,10): mean 1/10
    m = measure_all(hand_ped, "mean(Theta_hat[i.mother, i.father]; pairs=full_siblings)")
    assert m.value == pytest.approx(0.1) and m.n_units == 5
    # the kinship of the pair itself: 1/4 + 1/8 (f_mo + f_fa) + 1/2 Theta(mo, fa) = 1/4, 1/4, 3/8, 3/8, 5/16
    th = measure_all(hand_ped, "mean(Theta_hat; pairs=full_siblings)")
    assert th.value == pytest.approx((1 / 4 + 1 / 4 + 3 / 8 + 3 / 8 + 5 / 16) / 5)
    # the lowered claim of tab:ibd-one-gen holds exactly
    q = ("max(abs(Theta_hat - (1/4 + 1/8*(f_hat[i.mother] + f_hat[i.father]) "
         "+ 1/2*Theta_hat[i.mother, i.father])); pairs=full_siblings)")
    assert measure_all(hand_ped, q).value == pytest.approx(0.0, abs=1e-12)
    # a path of two steps, and the member role j
    assert measure_all(hand_ped, "max(f_hat[i.mother.mother]; pairs=full_siblings)").n_units == 3
    assert Q.parse(Q.format(Q.parse(q))) == Q.parse(q)


def test_pairs_without_a_recorded_relative_are_dropped_everywhere(hand_ped):
    # parent-offspring pairs: the parent has a recorded mother only when it is not a founder
    pairs = enumerate_relation(hand_ped, "parent_offspring", np.arange(14))
    ped = hand_ped
    # which member is i is the relation's: read it off the data
    for role, col in (("i", 0), ("j", 1)):
        keep = ped.mother[pairs[:, col]] >= 0
        if 0 < keep.sum() < len(pairs):
            q = f"mean(f_hat[{role}.mother]; pairs=parent_offspring, symmetrize=false)"
            m = measure_all(hand_ped, q)
            assert m.n_units == keep.sum()
            exp = ped.inbreeding(ped.mother[pairs[keep, col]], None).mean()
            assert m.value == pytest.approx(exp)
            pooled = measure_all(hand_ped, f"mean(f_hat[{role}.mother]; pairs=parent_offspring+full_siblings, "
                                         "pool=true, symmetrize=false)")
            assert pooled.provenance["pairs_by_relation"]["parent_offspring"] == keep.sum()
            assert pooled.provenance["pairs_by_relation"]["full_siblings"] == 5
            break
    else:
        pytest.fail("no role has a partly recorded mother")


def test_symmetric_pair_keeps_both_orders_or_neither(hand_ped):
    # half-sibling-like asymmetry is absent here, so compare doubled and single entry: with both
    # members' mothers recorded the two agree
    a = measure_all(hand_ped, "mean(f_hat[i.mother]; pairs=full_siblings)")
    b = measure_all(hand_ped, "mean(f_hat[i.mother]; pairs=full_siblings, symmetrize=false)")
    assert a.value == pytest.approx(b.value) and a.n_units == b.n_units == 5
    # a path from i or j that is not recorded on a symmetric relation drops the pair as a whole
    r = measure_all(hand_ped, "mean(f_hat[i.mother.mother]; pairs=full_siblings)")
    assert r.n_units == 3 and r.value == pytest.approx(0.0)


def test_pair_frame_role_errors(hand_ped):
    with pytest.raises(ValueError, match="roles of a pair statistic"):
        measure_all(hand_ped, "mean(f_hat[mother]; pairs=full_siblings)")
    with pytest.raises(ValueError, match="two roles"):
        measure_all(hand_ped, "mean(f_hat[i.mother, i.father]; pairs=full_siblings)")
