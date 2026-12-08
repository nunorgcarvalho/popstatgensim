"""The public analysis functions return the section-10 records with the right conventions."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop
from helpers.native_reference import ld_scores_arrays, ld_scores_view_native as ld_scores

from popstatgensim.cohort import (
    GRM,
    GenotypeView,
    LDBlocks,
    LDScores,
    SumStats,
    TrioSumStats,
    grm,
    gwas,
    intersect,
    ld_blocks,
    pca,
)
from popstatgensim.cohort.grm import grm_matrix
from popstatgensim.cohort.gwas import gwas_arrays
from popstatgensim.cohort.ld import block_bounds


@pytest.fixture(scope="module")
def pop():
    return small_pop(seed=41, m=120, n_chrom=3, morgans=0.6, ld=True, families=20, kids=3,
                     n_founders=40)


@pytest.fixture(scope="module")
def view(pop):
    return GenotypeView(pop.store, pop.last(1))


class Cohortish:
    """Anything with a .genotypes view is accepted where a view is."""

    def __init__(self, view):
        self.genotypes = view


def test_grm_record(view):
    g = grm(view)
    assert isinstance(g, GRM) and g.label == "snp" and g.K.dtype == np.float64
    K, m = grm_matrix(view)
    np.testing.assert_array_equal(g.K, K)
    assert g.n_sites == m
    np.testing.assert_array_equal(g.individuals, view.individuals)
    g32 = grm(Cohortish(view), dtype=np.float32, label="snp2")
    assert g32.K.dtype == np.float32 and g32.label == "snp2"
    loco = grm(view, loco=True)
    assert sorted(loco) == [0, 1, 2]
    assert all(isinstance(v, GRM) for v in loco.values())
    assert [loco[c].label for c in (0, 1, 2)] == ["snp_loco0", "snp_loco1", "snp_loco2"]
    with pytest.raises(ValueError):
        grm(GenotypeView(view.store, np.array([0, 0, 1])))


def test_sumstats_record(pop, view):
    rng = np.random.default_rng(0)
    y = rng.standard_normal((view.n, 2))
    out = gwas(view, y, trait=["a", "b"])
    assert isinstance(out, list) and [s.trait for s in out] == ["a", "b"]
    s = out[0]
    assert isinstance(s, SumStats) and s.design == "population"
    assert (s.a1, s.a2) == ("A", "C")
    np.testing.assert_array_equal(s.site, view.sites)
    np.testing.assert_array_equal(s.chrom, pop.map.chrom[view.sites])
    np.testing.assert_array_equal(s.pos_bp, pop.map.pos_bp[view.sites])
    np.testing.assert_allclose(s.n, view.n)
    np.testing.assert_allclose(s.freq, view.freq)
    ref = gwas_arrays(view, y)
    np.testing.assert_array_equal(s.beta, ref["beta"][:, 0])
    np.testing.assert_allclose(s.z, ref["beta"][:, 0] / ref["se"][:, 0])
    one = gwas(view, y[:, 0], trait="a")
    assert isinstance(one, SumStats)
    sib = gwas(view, y[:, 0], design="sib_difference", family=pop.family[view.individuals])
    assert sib.design == "sib_difference" and sib.n[0] == view.n


def test_trio_record(pop, view):
    y = np.random.default_rng(1).standard_normal(view.n)
    mo = GenotypeView(pop.store, pop.mother[view.individuals])
    fa = GenotypeView(pop.store, pop.father[view.individuals])
    t = gwas(view, y, design="trio", mother=mo, father=fa, trait="y")
    assert isinstance(t, TrioSumStats)
    assert t.direct.design == t.parental.design == "trio"
    ref = gwas_arrays(view, y, design="trio", mother=mo, father=fa)
    np.testing.assert_array_equal(t.parental.beta, ref["beta_parental"][:, 0])
    np.testing.assert_array_equal(t.cov, ref["cov"][:, 0])
    ok = np.isfinite(t.cov)
    assert np.all(np.abs(t.corr[ok]) <= 1 + 1e-12)


def test_ldscores_record(view):
    ld = ld_scores(view, window_cm=5.0)
    assert isinstance(ld, LDScores) and ld.l2.ndim == 1 and ld.n_ref == view.n
    ref = ld_scores_arrays(view, window_cm=5.0)
    np.testing.assert_array_equal(ld.l2, ref["l2"])
    assert ld.m_total == ref["m_total"] and ld.window_cm == 5.0
    a1 = ld_scores(view, window_cm=5.0, annot=np.ones(view.m))
    assert a1.l2.ndim == 1 and isinstance(a1.m_total, float)
    np.testing.assert_allclose(a1.l2, ld.l2)
    a2 = ld_scores(view, window_cm=5.0, annot=np.ones((view.m, 2)))
    assert a2.l2.shape == (view.m, 2) and a2.m_total.shape == (2,)


def test_ldblocks_record(view):
    b = ld_blocks(view, block_cm=4.0, max_sites=12)
    assert isinstance(b, LDBlocks) and b.n_ref == view.n
    np.testing.assert_array_equal(b.site, view.sites)
    np.testing.assert_allclose(b.freq, view.freq)
    bounds = block_bounds(view, block_cm=4.0, max_sites=12)
    assert [sl.start for sl, _ in b.blocks] == bounds[:-1].tolist()
    z = view.standardized()
    for sl, r in b.blocks:
        assert r.dtype == np.float32
        np.testing.assert_allclose(np.diag(r), 1.0)
        zz = z[:, sl]
        nrm = np.sqrt((zz ** 2).sum(0))
        ok = nrm > 0
        ref = zz[:, ok].T @ zz[:, ok] / np.outer(nrm[ok], nrm[ok])
        np.testing.assert_allclose(r[np.ix_(ok, ok)], ref, atol=1e-6)


def test_records_align_by_construction(view):
    y = np.random.default_rng(2).standard_normal(view.n)
    s = gwas(view, y)
    ld = ld_scores(view)
    blk = ld_blocks(view)
    s2, ld2, blk2 = intersect(s, ld, blk)
    assert s2 is s and ld2 is ld and blk2 is blk
    sub = GenotypeView(view.store, view.individuals, view.sites[::2])
    s3, ld3 = intersect(gwas(sub, y), ld)
    np.testing.assert_array_equal(s3.site, ld3.site)


def test_pca_accepts_cohort(view):
    r = pca(Cohortish(view), 3)
    assert r.vectors.shape == (view.n, 3)
