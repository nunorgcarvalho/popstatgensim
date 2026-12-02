"""grm (design section 10): against a dense numpy computation, alpha weighting and LOCO."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from helpers.populations import falconer_available

from popstatgensim.cohort import grm
from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.grm import _symmetrize_upper, grm_matrix
from popstatgensim.core import OptionalDependencyError

needs_falconer = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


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
    K, m = grm_matrix(view, block_size=block_size, backend="native")
    assert m == m_ref and K.shape == (view.n, view.n) and K.dtype == np.float64
    assert K.flags.c_contiguous
    np.testing.assert_array_equal(K, K.T)
    np.testing.assert_allclose(K, K_ref, atol=2e-5)        # float32 block products
    K64, _ = grm_matrix(view, block_size=block_size, block_dtype=np.float64, backend="native")
    np.testing.assert_allclose(K64, K_ref, atol=1e-11)


@pytest.mark.parametrize("alpha", [0.0, -0.5, -1.25])
def test_grm_alpha(view, alpha):
    K_ref, _ = dense_grm(view.dosages(), alpha)
    K, _ = grm_matrix(view, alpha=alpha, block_size=31, block_dtype=np.float64, backend="native")
    np.testing.assert_allclose(K, K_ref, atol=1e-11)


def test_grm_loco(view):
    x = view.dosages()
    chrom = view.store.map.chrom[view.sites]
    chroms, Ks, ms = grm_matrix(view, loco=True, block_size=50, block_dtype=np.float64,
                                backend="native")
    assert chroms == [0, 1, 2]
    for c, K, m in zip(chroms, Ks, ms):
        K_ref, m_ref = dense_grm(x, cols=chrom != c)
        assert m == m_ref
        np.testing.assert_allclose(K, K_ref, atol=1e-11)
        np.testing.assert_array_equal(K, K.T)
    # float32 blocks too
    _, Ks32, _ = grm_matrix(view, loco=True, alpha=0.0, backend="native")
    for c, K in zip(chroms, Ks32):
        K_ref, _ = dense_grm(x, alpha=0.0, cols=chrom != c)
        np.testing.assert_allclose(K, K_ref, rtol=1e-5, atol=1e-5)


@pytest.fixture(params=["native", pytest.param("falconer", marks=needs_falconer)])
def backend(request):
    return request.param


def test_loco_needs_two_chromosomes(view, backend):
    one = view.subset(sites=np.flatnonzero(view.store.map.chrom[view.sites] == 1))
    with pytest.raises(ValueError, match="two chromosomes"):
        grm_matrix(one, loco=True, backend=backend)


@needs_falconer
@pytest.mark.parametrize("alpha", [-1.0, 0.0, -0.5])
@pytest.mark.parametrize("block_size", [None, 13])
def test_falconer_matches_dense(view, alpha, block_size):
    """The Falconer backend (the default) agrees with the dense reference to single precision."""
    K_ref, m_ref = dense_grm(view.dosages(), alpha)
    K, m = grm_matrix(view, alpha=alpha, block_size=block_size)
    assert m == m_ref and K.shape == (view.n, view.n) and K.dtype == np.float64
    assert K.flags.c_contiguous
    np.testing.assert_array_equal(K, K.T)
    np.testing.assert_allclose(K, K_ref, atol=2e-6)
    rec = grm(view, alpha=alpha, dtype=np.float32)
    assert rec.K.dtype == np.float32 and rec.n_sites == m_ref and rec.label == "snp"
    np.testing.assert_allclose(rec.K, K_ref, atol=2e-6)


@needs_falconer
def test_falconer_loco_matches_native_and_dense(view):
    x = view.dosages()
    chrom = view.store.map.chrom[view.sites]
    a = grm(view, loco=True)
    b = grm(view, loco=True, backend="native")
    assert list(a) == list(b) == [0, 1, 2]
    for c in a:
        K_ref, m_ref = dense_grm(x, cols=chrom != c)
        assert a[c].label == b[c].label == f"snp_loco{c}" and a[c].n_sites == m_ref
        np.testing.assert_allclose(a[c].K, K_ref, atol=2e-6)
        np.testing.assert_allclose(a[c].K, b[c].K, atol=2e-6)
        np.testing.assert_array_equal(a[c].individuals, view.individuals)


@needs_falconer
def test_falconer_leaves_out_monomorphic_sites_like_native(view):
    """Sites with no variation in the view carry no weight on either backend."""
    sub = view.subset(individuals=np.arange(5))
    a, b = grm(sub), grm(sub, backend="native")
    assert a.n_sites == b.n_sites < sub.m
    np.testing.assert_allclose(a.K, b.K, atol=2e-6)


def test_backend_argument_and_missing_falconer(view, monkeypatch):
    with pytest.raises(ValueError, match="backend"):
        grm(view, backend="plink")
    monkeypatch.setitem(__import__("sys").modules, "falconer", None)     # as if not installed
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        grm(view)                                                        # the default needs it
    assert grm(view, backend="native").K.shape == (view.n, view.n)
    assert grm(view, backend="auto").K.shape == (view.n, view.n)         # falls back to native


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
