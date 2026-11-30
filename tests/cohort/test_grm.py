"""grm (design section 10): against a dense numpy computation, alpha weighting and LOCO."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.grm import _symmetrize_upper, grm_matrix


@pytest.fixture(scope="module")
def view():
    pop = small_pop(seed=5, m=241, n_chrom=3)
    ind = np.random.default_rng(2).permutation(pop.last(2))[:70]
    return GenotypeView(pop.store, ind)


def dense_grm(x, alpha=-1.0, cols=None):
    x = x.astype(float)
    p = x.mean(0) / 2
    v = 2 * p * (1 - p)
    ok = v > 0
    if cols is not None:
        ok &= cols
    zw = (x[:, ok] - 2 * p[ok]) * v[ok] ** (alpha / 2)
    return zw @ zw.T / np.sum(v[ok] ** (1 + alpha)), int(ok.sum())


@pytest.mark.parametrize("block_size", [None, 13])
def test_grm_matches_dense(view, block_size):
    K_ref, m_ref = dense_grm(view.dosages())
    K, m = grm_matrix(view, block_size=block_size)
    assert m == m_ref and K.shape == (view.n, view.n) and K.dtype == np.float64
    assert K.flags.c_contiguous
    np.testing.assert_array_equal(K, K.T)
    np.testing.assert_allclose(K, K_ref, atol=2e-5)        # float32 block products
    K64, _ = grm_matrix(view, block_size=block_size, block_dtype=np.float64)
    np.testing.assert_allclose(K64, K_ref, atol=1e-11)


@pytest.mark.parametrize("alpha", [0.0, -0.5, -1.25])
def test_grm_alpha(view, alpha):
    K_ref, _ = dense_grm(view.dosages(), alpha)
    K, _ = grm_matrix(view, alpha=alpha, block_size=31, block_dtype=np.float64)
    np.testing.assert_allclose(K, K_ref, atol=1e-11)


def test_grm_loco(view):
    x = view.dosages()
    chrom = view.store.map.chrom[view.sites]
    chroms, Ks, ms = grm_matrix(view, loco=True, block_size=50, block_dtype=np.float64)
    assert chroms == [0, 1, 2]
    for c, K, m in zip(chroms, Ks, ms):
        K_ref, m_ref = dense_grm(x, cols=chrom != c)
        assert m == m_ref
        np.testing.assert_allclose(K, K_ref, atol=1e-11)
        np.testing.assert_array_equal(K, K.T)
    # float32 blocks too
    _, Ks32, _ = grm_matrix(view, loco=True, alpha=0.0)
    for c, K in zip(chroms, Ks32):
        K_ref, _ = dense_grm(x, alpha=0.0, cols=chrom != c)
        np.testing.assert_allclose(K, K_ref, rtol=1e-5, atol=1e-5)


def test_loco_needs_two_chromosomes(view):
    one = view.subset(sites=np.flatnonzero(view.store.map.chrom[view.sites] == 1))
    with pytest.raises(ValueError):
        grm_matrix(one, loco=True)


def test_symmetrize_upper_chunks(monkeypatch):
    import importlib

    g = importlib.import_module("popstatgensim.cohort.grm")    # the package's `grm` is the function

    monkeypatch.setattr(g, "_SYM_CHUNK", 3)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((10, 10))
    S = np.triu(A) + np.triu(A, 1).T
    K = np.asfortranarray(np.triu(A))
    _symmetrize_upper(K)
    np.testing.assert_array_equal(K, S)
