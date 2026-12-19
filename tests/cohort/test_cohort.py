"""Cohort: selection, relatives, designs and the forwarded analyses."""

from __future__ import annotations

import numpy as np
import pytest
from helpers.native_reference import (cohort_ld_scores_native, cohort_rdr_grms_native,
                                      ld_scores_arrays, native_gwas,
                                      rdr_grms_native)
from helpers.populations import falconer_available, rich_arch, simple_arch, small_population

import popstatgensim as psg
from popstatgensim.cohort import Cohort, GenotypeView, gwas, rdr_grms
from popstatgensim.core.errors import MissingDataError
from popstatgensim.population.relations import enumerate_relation


@pytest.fixture(scope="module")
def pop():
    return small_population(n=150, sites=800, traits=rich_arch(),
                            structure=psg.Structure.islands(2, n=150, m=0.05), generations=3)


def test_construction_and_basic_reads(pop):
    c = pop.cohort(generations=[-2, -1])
    assert isinstance(c, Cohort) and len(c) == c.n == 600 and c.generations == [2, 3]
    assert not c.idx.flags.writeable
    np.testing.assert_array_equal(c.phenotype("edu"), pop.values.get("edu")[c.idx])
    np.testing.assert_array_equal(c.phenotype("edu", "additive"), pop.values.get("edu", "additive")[c.idx])
    for name in ("sex", "deme", "generation", "mother", "father", "union"):
        np.testing.assert_array_equal(c.attr(name), np.asarray(getattr(pop.individuals, name))[c.idx])
    with pytest.raises(MissingDataError, match="no attribute"):
        c.attr("height")
    with pytest.raises(ValueError, match="distinct"):
        Cohort(pop, [1, 1])
    with pytest.raises(IndexError):
        Cohort(pop, [pop.individuals.n])
    assert "Cohort(n=600" in repr(c)


def test_genotypes_view_is_cached_and_correct(pop):
    c = pop.cohort().sample(50)
    v = c.genotypes
    assert isinstance(v, GenotypeView) and c.genotypes is v
    np.testing.assert_array_equal(v.dosages(), pop.genome.genotypes(c.idx))
    sv = c.view(np.arange(0, 800, 7))
    np.testing.assert_array_equal(sv.dosages(), pop.genome.genotypes(c.idx, np.arange(0, 800, 7)))


def test_selection(pop):
    c = pop.cohort()
    np.testing.assert_array_equal(c.subset([3, 1]).idx, c.idx[[3, 1]])
    np.testing.assert_array_equal(c.subset(slice(0, 10)).idx, c.idx[:10])
    np.testing.assert_array_equal(c.subset([-1]).idx, c.idx[-1:])
    mask = c.attr("sex") == 1
    np.testing.assert_array_equal(c.where(mask).idx, c.idx[mask])
    with pytest.raises(TypeError):
        c.where(np.arange(c.n))
    s1, s2 = c.sample(40), c.sample(40)
    np.testing.assert_array_equal(s1.idx, s2.idx)                     # stream default: reproducible
    assert s1.n == 40 and np.all(np.diff(np.searchsorted(c.idx, s1.idx)) > 0)
    s3 = c.sample(40, rng=np.random.default_rng(5))
    assert not np.array_equal(s1.idx, s3.idx)
    np.testing.assert_array_equal(c.sample(40, seed=5).idx, s3.idx)
    assert not np.array_equal(c.sample(40, seed=6).idx, s3.idx)
    with pytest.raises(ValueError, match="not both"):
        c.sample(40, rng=np.random.default_rng(5), seed=5)
    a1, a2 = c.ascertain(0.5), c.ascertain(0.5)
    np.testing.assert_array_equal(a1.idx, a2.idx)                     # repeated: the same draw
    np.testing.assert_array_equal(c.ascertain(0.5, seed=3).idx, c.ascertain(0.5, seed=3).idx)
    assert not np.array_equal(c.ascertain(0.5, seed=3).idx, c.ascertain(0.5, seed=4).idx)
    np.testing.assert_array_equal(c.ascertain(0.5, seed=3).idx,
                                  c.ascertain(0.5, rng=np.random.default_rng(3)).idx)
    with pytest.raises(ValueError):
        c.sample(c.n + 1)
    y = c.phenotype("edu")
    top = c.ascertain(lambda co: (co.phenotype("edu") > np.median(y)).astype(float))
    np.testing.assert_array_equal(top.idx, c.idx[y > np.median(y)])
    assert c.ascertain(0.0).n == 0 and c.ascertain(1.0).n == c.n
    with pytest.raises(ValueError):
        c.ascertain(1.5)


def test_pairs_are_positions_of_the_class(pop):
    c = pop.cohort(generations=[-2, -1])
    for kind in ("full_siblings", "parent_offspring", "mates", "first_cousins"):
        pos = c.pairs(kind)
        glob = enumerate_relation(pop.pedigree, kind, c.idx)
        np.testing.assert_array_equal(c.idx[pos], glob)
    assert c.pairs("parent_offspring").shape[0] == 2 * 300


def test_unrelated_leaves_no_close_pair(pop):
    c = pop.cohort(generations=[-2, -1])
    u = c.unrelated(max_kinship=0.05)
    assert 0 < u.n < c.n
    a, b = np.triu_indices(u.n, 1)
    k = pop.pedigree.kinship(u.idx[a], u.idx[b])
    assert k.max() <= 0.05
    # greedy is maximal: every excluded member has a kept relative above the threshold
    out = np.setdiff1d(c.idx, u.idx)
    kk = pop.pedigree.kinship(np.repeat(out, u.n), np.tile(u.idx, out.size)).reshape(out.size, u.n)
    assert (kk.max(axis=1) > 0.05).all()
    assert c.unrelated(base_generation=None).n == u.n
    assert c.unrelated(max_kinship=0.3).n >= u.n


def test_with_parents_and_family_labels():
    pop = small_population(n=100, demes=1, generations=3, linked=False)   # dense: last 2 kept
    c = pop.cohort(generations=[-3, -2, -1])
    kept, mo, fa = c.with_parents()
    assert kept.generations == [3]                   # generation 2's parents were dropped
    np.testing.assert_array_equal(mo, pop.individuals.mother[kept.idx])
    np.testing.assert_array_equal(fa, pop.individuals.father[kept.idx])
    fam = pop.cohort(generations=[0, 1]).family()
    assert (fam[:100] == -1).all() and fam[100:].min() == 0
    m = pop.cohort(generation=1)
    lab = m.family("sibship")
    par = pop.individuals.parents_of(m.idx)
    same = lab[:, None] == lab[None, :]
    assert np.array_equal(same, (par[:, None, 0] == par[None, :, 0]) & (par[:, None, 1] == par[None, :, 1]))
    assert np.array_equal(m.family("mother")[:, None] == m.family("mother")[None, :],
                          par[:, None, 0] == par[None, :, 0])
    with pytest.raises(ValueError):
        m.family("cousins")


def test_design_matrix(pop):
    c = pop.cohort(generations=[-2, -1])
    assert c.design() is None
    D = c.design("deme")
    np.testing.assert_array_equal(D[:, 0], (c.attr("deme") == 1).astype(float))
    G = c.design(["generation", "sex"])
    assert G.shape == (c.n, 2)
    one = pop.cohort().design("generation")
    assert one is None                                # a constant column is dropped
    X = c.design(["edu.additive", "x"] if "x" in pop.individuals.attrs else ["edu.additive"], pcs=2)
    assert X.shape[0] == c.n and X.shape[1] >= 3
    np.testing.assert_array_equal(c.design(np.ones((c.n, 1)) * np.arange(c.n)[:, None]),
                                  np.arange(c.n, dtype=float)[:, None])
    with pytest.raises(MissingDataError):
        c.design("nope")
    # audit batch 5, #26: a column with missing or infinite values is refused, not dropped
    bad = np.arange(c.n, dtype=float)[:, None]
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        c.design(bad)
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="missing or infinite"):
        c.design(bad)


def test_gwas_designs_forward_with_family_information(pop):
    c = pop.cohort()
    a = c.gwas("edu")
    b = gwas(c.genotypes, c.phenotype("edu"), trait="edu")
    np.testing.assert_array_equal(a.beta, b.beta) and a.trait == "edu"
    d = c.gwas("edu", covariates="deme")
    e = gwas(c.genotypes, c.phenotype("edu"), covariates=c.design("deme"))
    np.testing.assert_allclose(d.beta, e.beta)
    s = c.gwas("edu", design="sib_difference")
    t = gwas(c.genotypes, c.phenotype("edu"), design="sib_difference", family=c.family())
    np.testing.assert_allclose(s.beta, t.beta)
    tr = c.gwas("edu", component="additive", design="trio")
    kept, mo, fa = c.with_parents()
    ref = gwas(kept.genotypes, kept.phenotype("edu", "additive"), design="trio",
               mother=GenotypeView(pop.genome, mo), father=GenotypeView(pop.genome, fa))
    np.testing.assert_allclose(tr.direct.beta, ref.direct.beta)
    assert tr.direct.trait == "edu.additive"
    with pytest.raises(MissingDataError, match="trio"):
        pop.cohort(generation=0).gwas("edu", design="trio")


def _records(r):
    return [r.direct, r.parental] if hasattr(r, "parental") else [r]


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
@pytest.mark.parametrize("generations", [None, [-2, -1]])
@pytest.mark.parametrize("design", ["population", "sib_difference", "trio"])
def test_gwas_agrees_with_the_reference(pop, design, generations):
    """Falconer's record equals the numpy reference's. With two generations in the cohort, the
    parents of the offspring are rows of the cohort themselves."""
    c = pop.cohort() if generations is None else pop.cohort(generations=generations)
    with native_gwas():
        a = c.gwas("edu", design=design, covariates="deme")
    b = c.gwas("edu", design=design, covariates="deme")
    d = c.gwas("edu", design=design, covariates="deme", n_threads=2)
    assert type(a) is type(b) is type(d)
    for other in (b, d):
        for u, w in zip(_records(a), _records(other)):
            np.testing.assert_array_equal(np.isnan(u.beta), np.isnan(w.beta))
            np.testing.assert_allclose(u.beta, w.beta, rtol=1e-9, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(u.se, w.se, rtol=1e-9, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(u.freq, w.freq, rtol=1e-12)
            np.testing.assert_array_equal(u.n, w.n)
            assert u.design == w.design and u.trait == w.trait
            np.testing.assert_array_equal(u.site, w.site)
    if design == "trio":
        np.testing.assert_allclose(a.cov, b.cov, rtol=1e-9, atol=1e-14, equal_nan=True)


@pytest.mark.parametrize("native, tol", [
    (True, 1e-10),
    pytest.param(False, 2e-6, marks=pytest.mark.skipif(not falconer_available(),
                                                      reason="Falconer is not installed"))])
def test_rdr_grms_against_a_dense_reference(native, tol):
    """The numpy reference (float64) and Falconer (single precision) against a dense formula."""
    pop = small_population(n=60, sites=300, demes=1, generations=1)
    c = pop.cohort()
    rdr = rdr_grms_native if native else rdr_grms
    kept, (Ko, Kp, Kop) = cohort_rdr_grms_native(c) if native else c.rdr_grms()
    assert kept.n == c.n and [g.label for g in (Ko, Kp, Kop)] == ["o", "p", "op"]
    X = pop.genome.genotypes(c.idx).astype(float)
    par = pop.individuals.parents_of(c.idx)
    G = (pop.genome.genotypes(par[:, 0]) + pop.genome.genotypes(par[:, 1])).astype(float)
    po, pp = X.mean(0) / 2, G.mean(0) / 4
    use = (po > 0) & (po < 1) & (pp > 0) & (pp < 1)
    Zo = (X[:, use] - 2 * po[use]) / np.sqrt(2 * po[use] * (1 - po[use]))
    Zp = (G[:, use] - 4 * pp[use]) / np.sqrt(2 * pp[use] * (1 - pp[use]))
    M = use.sum()
    np.testing.assert_allclose(Ko.K, Zo @ Zo.T / M, atol=tol)
    np.testing.assert_allclose(Kp.K, Zp @ Zp.T / (2 * M), atol=tol)
    np.testing.assert_allclose(Kop.K, (Zo @ Zp.T + Zp @ Zo.T) / (2 * M), atol=tol)
    assert Ko.n_sites == M
    small = rdr(c.genotypes, GenotypeView(pop.genome, par[:, 0]),
                GenotypeView(pop.genome, par[:, 1]), **({"block_size": 17} if native else {}))
    np.testing.assert_allclose(small[2].K, Kop.K, atol=tol)
    with pytest.raises(ValueError, match="sites"):
        rdr(c.genotypes, GenotypeView(pop.genome, par[:, 0], np.arange(10)),
            GenotypeView(pop.genome, par[:, 1]))
    if not native:
        with pytest.raises(MissingDataError):
            pop.cohort(generation=0).rdr_grms()


def test_ld_scores_native_record_convention(pop):
    """The streaming numpy reference follows Falconer's record conventions."""
    c = pop.cohort()
    L = cohort_ld_scores_native(c, window_cm=1.0)
    p = c.genotypes.freq
    poly = (p > 0) & (p < 1)
    np.testing.assert_array_equal(L.site, c.genotypes.sites[poly])
    assert L.m_total == poly.sum() and L.n_ref == c.n
    maf = np.minimum(p, 1 - p)[poly]
    assert L.m_common == pytest.approx((maf > 0.05).sum(), abs=2)
    full = ld_scores_arrays(c.genotypes, window_cm=1.0)
    np.testing.assert_allclose(L.l2, full["l2"][poly])
    La = cohort_ld_scores_native(c, annot=np.column_stack([np.ones(800), np.arange(800) % 2]),
                                 annot_names=["all", "odd"])
    assert La.l2.shape == (poly.sum(), 2) and La.annot_names == ["all", "odd"]
    np.testing.assert_allclose(La.l2[:, 0], L.l2)


@pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")
def test_ld_scores_agree_with_the_reference(pop):
    c = pop.cohort()
    for sites in (None, np.arange(0, 800, 3)):
        a = cohort_ld_scores_native(c, sites=sites)
        b = c.ld_scores(sites=sites)
        np.testing.assert_array_equal(a.site, b.site)
        np.testing.assert_allclose(a.l2, b.l2, rtol=1e-9, atol=1e-9)
        assert (a.m_total, a.m_common, a.n_ref) == (b.m_total, b.m_common, b.n_ref)


def test_ld_blocks_pca_and_grm_forward(pop):
    c = pop.cohort()
    from popstatgensim.cohort import grm, ld_blocks, pca

    np.testing.assert_array_equal(c.grm().K, grm(c.genotypes).K)
    assert c.grm(loco=True).keys() == grm(c.genotypes, loco=True).keys()
    B = c.ld_blocks(block_cm=0.5)
    assert B.n_blocks == ld_blocks(c.genotypes, block_cm=0.5).n_blocks
    np.testing.assert_allclose(c.pca(3).values, pca(c.genotypes, 3).values)


def test_kinship_matrices(pop):
    c = pop.cohort(generations=[-2, -1])
    ib, pk = c.ibd_kinship(), c.pedigree_kinship()
    assert ib.shape == pk.shape == (c.n, c.n)
    np.testing.assert_allclose(ib.toarray(), pop.genome.ibd_kinship(c.idx).toarray())
    sub = np.arange(0, c.n, 25)
    ref = pop.pedigree.kinship(c.idx[sub][:, None], c.idx[sub][None, :])
    np.testing.assert_allclose(pk.toarray()[np.ix_(sub, sub)], ref)
    base = c.pedigree_kinship(base_generation=1)
    assert base.nnz <= pk.nnz
    dense = small_population(n=50, demes=1, generations=1, linked=False)
    with pytest.raises(MissingDataError, match="mosaic"):
        dense.cohort().ibd_kinship()


def test_truth_of_a_cohort(pop):
    c = pop.cohort().sample(100)
    t = c.truth()
    assert t.n == 100 and set(t.traits) == {"edu", "income"}
    t2 = pop.truth(c.idx)
    assert t.h2 == t2.h2
    assert "mates" in c.truth("edu", relatives=["mates"]).relatives


def test_cohort_of_a_population_without_traits():
    pop = small_population(n=40, demes=1, generations=1)
    c = pop.cohort()
    with pytest.raises(MissingDataError):
        c.phenotype("y")
    assert c.genotypes.n == 40


def test_simple_arch_helper_is_usable():
    pop = small_population(n=40, demes=1, traits=simple_arch(), generations=1)
    assert np.isfinite(pop.cohort().phenotype("y")).all()
