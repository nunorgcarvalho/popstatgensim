"""popstatgensim.quantities: statistics pooled over every (unit, site) cell (over=units_and_sites).

Checked against dense computations on the whole (units x sites) matrix, including a regressor that
varies only across sites, relatives of a pair member, the jackknife against brute-force
delete-one-group values, and the block bound on what is decoded at once."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim import quantities as Q
from popstatgensim.population.relations import enumerate_relation
from popstatgensim.quantities import site as S

SITES = [3, 8, 21, 40, 77, 100, 131, 150]


@pytest.fixture(scope="module")
def pop():
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.6, n_causal=50), psg.Noise(var=0.4))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.5), partners=psg.Partners(q=[1.0]),
                        offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.uniform(160, n_chrom=4, morgans=4.0),
                          founders=psg.founders.Independent(n=300), traits=arch, mating=mating,
                          seed=11).run(3)


@pytest.fixture(scope="module")
def cohort(pop):
    return pop.cohort(generations=[-1])


@pytest.fixture(scope="module")
def dense(pop, cohort):
    ids = np.asarray(cohort.idx)
    par = pop.individuals.parents_of(ids)
    ok = (par >= 0).all(axis=1)                      # individuals with both parents recorded
    ids, par = ids[ok], par[ok]
    p = np.asarray(pop.p0)[SITES]
    hap = pop.genome.haplotypes(ids).astype(float)[:, :, SITES]
    f = Q.values(pop, "f_hat", ids)
    f_mo = Q.values(pop, "f_hat", par[:, 0])
    couple = pop.pedigree.couple_key(ids)
    return dict(ids=ids, par=par, p=p, hap=hap, f=f, f_mo=f_mo, couple=couple)


def _ols(y, X):
    X1 = np.column_stack([np.ones(len(y)), *X])
    return np.linalg.lstsq(X1, y, rcond=None)[0]


def test_individual_pooled_moments_against_dense(pop, cohort, dense):
    n, m = dense["ids"].size, len(SITES)
    p = dense["p"]
    x_m = dense["hap"][:, 0] - p                                       # (n, m)
    x_p = dense["hap"][:, 1] - p
    pq = np.broadcast_to(p * (1 - p), (n, m))
    sites = f"sites={SITES}"
    get = lambda s: Q.measure(pop, f"{s[:-1]}; over=units_and_sites, {sites})", cohort)
    mm = get("mean(x_m)")
    assert mm.value == pytest.approx(x_m.mean(), abs=1e-12) and mm.n_units == n * m
    assert get("var(x_m)").value == pytest.approx(x_m.var(), abs=1e-12)
    assert get("cov(x_m, x_p)").value == pytest.approx(np.cov(x_m.ravel(), x_p.ravel(), bias=True)[0, 1],
                                                       abs=1e-12)
    assert get("sd(x_m)").value == pytest.approx(x_m.std(), abs=1e-12)
    assert get("corr(x_m, x_p)").value == pytest.approx(np.corrcoef(x_m.ravel(), x_p.ravel())[0, 1])
    assert get("sum(x_m)").value == pytest.approx(x_m.sum(), abs=1e-9)
    assert get("count()").value == n * m
    # a regressor that varies only across sites: one regression over every cell
    s1 = get("slope(x_m * x_p ~ p * q)")
    np.testing.assert_allclose(s1.value, _ols((x_m * x_p).ravel(), [pq.ravel()]), atol=1e-12)
    assert s1.index["name"] == "coefficient" and s1.index["labels"][0] == "intercept"
    # ... plus individual-level regressors (`also`) and a parent's inbreeding
    F = np.broadcast_to(dense["f"][:, None], (n, m))
    Fm = np.broadcast_to(dense["f_mo"][:, None], (n, m))
    s2 = get("slope(x_m * x_p ~ p * q * (1 - f_hat[mother]) + f_hat)")
    np.testing.assert_allclose(s2.value, _ols((x_m * x_p).ravel(), [(pq * (1 - Fm)).ravel(), F.ravel()]),
                               atol=1e-11)
    assert len(s2.value) == 3 and s2.n_units == [n * m] * 3


def test_where_selects_cells(pop, cohort, dense):
    p = dense["p"]
    x = dense["hap"].sum(1) - 2 * p
    for_site = np.broadcast_to(p, x.shape)
    sel = (for_site > 0.3).ravel()
    m = Q.measure(pop, f"mean(x; over=units_and_sites, sites={SITES}, where=p > 0.3)", cohort)
    assert m.value == pytest.approx(x.ravel()[sel].mean(), abs=1e-12) and m.n_units == int(sel.sum())
    # a first block with no selected cell does not break the shift
    m = Q.measure(pop, f"var(x; over=units_and_sites, sites={SITES}, where=site == 150)", cohort)
    assert m.value == pytest.approx(x[:, -1].var(), abs=1e-12)


def test_pair_pooled_against_dense_with_relatives_of_a_member(pop, cohort, dense):
    ids = np.asarray(cohort.idx)
    pairs = enumerate_relation(pop.pedigree, "full_siblings", ids)
    par = pop.individuals.parents_of(pairs[:, 0])
    assert (par >= 0).all() and len(pairs) > 50
    p = dense["p"]
    H = pop.genome.haplotypes(np.arange(pop.individuals.n)).astype(float)[:, :, SITES]
    xi, xj = H[pairs[:, 0], 0] - p, H[pairs[:, 1], 0] - p
    f_mo = Q.values(pop, "f_hat", par[:, 0])
    pq = np.broadcast_to(p * (1 - p), xi.shape)
    Fm = np.broadcast_to(f_mo[:, None], xi.shape)
    opts = f"pairs=full_siblings, symmetrize=false, over=units_and_sites, sites={SITES}"
    m = Q.measure(pop, f"slope(x_m[i] * x_m[j] ~ p * q * (1 - f_hat[i.mother]); {opts})", cohort)
    np.testing.assert_allclose(m.value, _ols((xi * xj).ravel(), [(pq * (1 - Fm)).ravel()]), atol=1e-11)
    assert m.se_method == "jackknife" and m.n_units == [xi.size] * 2
    m = Q.measure(pop, f"cov(x_m[i], x_m[j]; {opts})", cohort)
    assert m.value == pytest.approx(np.cov(xi.ravel(), xj.ravel(), bias=True)[0, 1], abs=1e-12)
    # a pair-and-site variable, with the origins enumerated: it agrees with the value per site
    by = Q.measure(pop, f"mean(Theta_uv; pairs=full_siblings, symmetrize=false, by=site, sites={SITES})",
                   cohort)
    pooled = Q.measure(pop, f"mean(Theta_uv; {opts})", cohort)
    per = np.asarray(by.value).reshape(len(pooled.index["labels"]), len(SITES))
    np.testing.assert_allclose(pooled.value, per.mean(1), atol=1e-12)


def test_double_entry_counts_each_pair_once(pop, cohort):
    q = f"over=units_and_sites, sites={SITES}"
    both = Q.measure(pop, f"count(; pairs=full_siblings, {q})", cohort)
    once = Q.measure(pop, f"count(; pairs=full_siblings, symmetrize=false, {q})", cohort)
    assert both.value == once.value and both.n_units == once.n_units


def test_jackknife_is_delete_one_group_over_the_cells(pop, cohort, dense):
    n, m = dense["ids"].size, len(SITES)
    p = dense["p"]
    x = dense["hap"].sum(1) - 2 * p
    y = x * x
    pq = np.broadcast_to(p * (1 - p), x.shape)
    _, g = np.unique(dense["couple"], return_inverse=True)
    G = g.max() + 1
    assert G > 20
    est = lambda keep: _ols(y[keep].ravel(), [pq[keep].ravel()])
    theta = np.array([est(g != k) for k in range(G)])
    se = np.sqrt((G - 1) / G * ((theta - theta.mean(0)) ** 2).sum(0))
    r = Q.measure(pop, f"slope(x * x ~ p * q; over=units_and_sites, sites={SITES})", cohort)
    np.testing.assert_allclose(r.se, se, rtol=1e-8)
    assert r.n_groups == [G, G]
    # the mean's jackknife SE likewise
    mt = np.array([x[g != k].mean() for k in range(G)])
    r = Q.measure(pop, f"mean(x; over=units_and_sites, sites={SITES})", cohort)
    assert r.se == pytest.approx(np.sqrt((G - 1) / G * ((mt - mt.mean()) ** 2).sum()), rel=1e-8)
    assert Q.measure(pop, f"mean(x; over=units_and_sites, se=none, sites={SITES})", cohort).se_method == "none"


def test_streamed_in_blocks_never_materializes_the_cells(pop, cohort, monkeypatch):
    q = "slope(x_m * x_p ~ p * q + f_hat; over=units_and_sites)"
    whole = Q.measure(pop, q, cohort)
    n = len(cohort.idx)
    bound = n * 9                                           # nine sites a block
    seen = []
    real = S._decode

    def spy(ctx, ids, sites, what):
        out = real(ctx, ids, sites, what)
        seen.append(out.size)
        return out

    monkeypatch.setattr(S, "_decode", spy)
    monkeypatch.setattr(S, "MAX_BLOCK_CELLS", bound)
    blocked = Q.measure(pop, q, cohort)
    assert len(seen) >= 160 // 9 and max(seen) <= 2 * bound      # x_m, x_p: one allele each
    np.testing.assert_allclose(blocked.value, whole.value, atol=1e-12)
    np.testing.assert_allclose(blocked.se, whole.se, rtol=1e-9)
    assert max(seen) < n * 160 / 4                                # far below the whole matrix


def test_pooled_requests_that_are_refused(pop, cohort):
    q = "over=units_and_sites, sites=[1, 2, 3]"
    for bad, why in ((f"mean(x; by=site, {q})", "by="), (f"mean(x; se=analytic, {q})", "no analytic"),
                     (f"quantile(x; {q})", "not available"), (f"max(x; {q})", "not available")):
        with pytest.raises(ValueError, match=why):
            Q.measure(pop, bad, cohort)
    # the unpooled form still asks for by=site
    with pytest.raises(ValueError, match="by=site"):
        Q.measure(pop, "mean(x)", cohort)
