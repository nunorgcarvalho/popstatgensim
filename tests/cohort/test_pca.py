"""pca (design section 10): exact and randomized methods against a dense SVD."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop
from helpers.populations import falconer_available

from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.pca import pca
from popstatgensim.core import OptionalDependencyError
from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore

needs_falconer = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


@pytest.fixture(scope="module")
def view():
    # two unrelated founder groups' descendants would be ideal; a family-structured sample
    # already has a few separated leading components
    pop = small_pop(seed=31, m=400, n_chrom=2, families=25, kids=4, n_founders=60)
    return GenotypeView(pop.store, pop.last(1))


def dense(view, k):
    z = view.standardized()
    m = np.sum((view.freq > 0) & (view.freq < 1))
    U, s, Vt = np.linalg.svd(z, full_matrices=False)
    return U[:, :k], s[:k] ** 2 / m, Vt[:k].T, (z ** 2).sum() / m


def aligned(a, b):
    """Columns of b with signs matched to a."""
    s = np.sign(np.sum(a * b, axis=0))
    return b * s


def test_exact(view):
    U, ev, V, tr = dense(view, 5)
    res = pca(view, 5, method="exact", block_size=37, backend="native")
    assert res.method == "exact" and res.vectors.shape == (view.n, 5)
    np.testing.assert_allclose(res.values, ev, rtol=1e-10)
    np.testing.assert_allclose(res.vectors, aligned(res.vectors, U), atol=1e-8)
    np.testing.assert_allclose(res.loadings, aligned(res.loadings, V), atol=1e-8)
    np.testing.assert_allclose(res.trace, tr, rtol=1e-12)
    # sign convention and consistency Z v = s u
    i = np.argmax(np.abs(res.vectors), axis=0)
    assert np.all(res.vectors[i, np.arange(5)] > 0)
    m = res.n_sites
    np.testing.assert_allclose(view.matvec(res.loadings), res.vectors * np.sqrt(res.values * m),
                               atol=1e-8)


@pytest.fixture(scope="module")
def structured():
    """Founders of three diverged groups: two leading components well above the bulk."""
    rng = np.random.default_rng(8)
    m, per = 500, 40
    p0 = rng.uniform(0.1, 0.9, m)
    haps = []
    for _ in range(3):
        f = 0.1
        p = rng.beta(p0 * (1 - f) / f, (1 - p0) * (1 - f) / f)
        haps.append((rng.random((2 * per, m)) < p).astype(np.uint8))
    fh = FounderHaplotypes(np.concatenate(haps))
    store = MosaicStore(GenomeMap.uniform(m, 2, 2.0), fh)
    return GenotypeView(store, np.arange(3 * per))


def test_randomized(structured):
    view = structured
    U, ev, V, tr = dense(view, 2)
    res = pca(view, 2, method="randomized", rng=np.random.default_rng(3), backend="native")
    assert res.method == "randomized"
    np.testing.assert_allclose(res.values, ev, rtol=1e-5)
    np.testing.assert_allclose(res.vectors, aligned(res.vectors, U), atol=1e-3)
    np.testing.assert_allclose(res.loadings, aligned(res.loadings, V), atol=1e-3)
    more = pca(view, 2, method="randomized", n_iter=12, rng=np.random.default_rng(3),
               backend="native")
    np.testing.assert_allclose(more.values, ev, rtol=1e-10)
    np.testing.assert_allclose(res.trace, tr, rtol=1e-12)
    assert 0 < res.explained.sum() < 1
    again = pca(view, 2, method="randomized", rng=np.random.default_rng(3), backend="native")
    np.testing.assert_array_equal(again.vectors, res.vectors)
    ex = pca(view, 2, method="exact", backend="native")
    np.testing.assert_allclose(res.vectors, ex.vectors, atol=1e-3)     # same sign convention


def test_randomized_full_rank_is_exact(view):
    """With k + oversample >= n the range finder captures everything."""
    U, ev, _, _ = dense(view, 3)
    res = pca(view, 3, method="randomized", oversample=view.n, n_iter=0, backend="native")
    np.testing.assert_allclose(res.values, ev, rtol=1e-9)
    np.testing.assert_allclose(res.vectors, aligned(res.vectors, U), atol=1e-8)


def test_auto_and_validation(view):
    assert pca(view, 2, backend="native").method == "exact"
    for backend in ("native", pytest.param("falconer", marks=needs_falconer)):
        with pytest.raises(ValueError):
            pca(view, 0, backend=backend)
        with pytest.raises(ValueError):
            pca(view, 2, method="power", backend=backend)


@needs_falconer
def test_falconer_exact_equals_native_and_dense(view):
    U, ev, V, tr = dense(view, 5)
    res = pca(view, 5, method="exact")
    nat = pca(view, 5, method="exact", backend="native")
    assert res.method == "exact" and res.vectors.shape == (view.n, 5) and res.loadings.shape == (view.m, 5)
    np.testing.assert_allclose(res.values, ev, rtol=1e-10)
    np.testing.assert_allclose(res.vectors, nat.vectors, atol=1e-9)       # signs included
    np.testing.assert_allclose(res.loadings, nat.loadings, atol=1e-9)
    np.testing.assert_allclose(res.scores, nat.scores, atol=1e-9)
    np.testing.assert_allclose(res.trace, tr, rtol=1e-12)
    assert res.n_sites == nat.n_sites
    np.testing.assert_array_equal(res.individuals, view.individuals)
    np.testing.assert_array_equal(res.sites, view.sites)
    assert pca(view, 2).method == "exact"                                 # auto: small


@needs_falconer
def test_falconer_randomized_converges_where_native_defaults_do_not(structured):
    """Residual-gated block Krylov: structure and the within-group components are accurate."""
    view = structured
    U, ev, V, tr = dense(view, 6)
    res = pca(view, 6, method="randomized", tol=1e-8, max_iter=60, rng=np.random.default_rng(3))
    assert res.method == "randomized"
    np.testing.assert_allclose(res.values, ev, rtol=1e-8)
    np.testing.assert_allclose(res.vectors[:, :2], aligned(res.vectors, U)[:, :2], atol=1e-6)
    np.testing.assert_allclose(res.trace, tr, rtol=1e-12)
    again = pca(view, 6, method="randomized", tol=1e-8, max_iter=60, rng=np.random.default_rng(3))
    # same seed, same result up to multithreaded BLAS summation order (falconer backend)
    np.testing.assert_allclose(again.vectors, res.vectors, rtol=0, atol=1e-8)


@needs_falconer
def test_falconer_rejects_native_only_options_and_native_accepts_them(view):
    with pytest.raises(ValueError, match="native"):
        pca(view, 2, method="randomized", n_iter=2)
    with pytest.raises(ValueError, match="native"):
        pca(view, 2, oversample=5)
    assert pca(view, 2, method="randomized", n_iter=2, oversample=5, backend="native").k == 2


def test_missing_falconer(view, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "falconer", None)
    with pytest.raises(OptionalDependencyError, match="Falconer"):
        pca(view, 2)
    assert pca(view, 2, backend="auto").method == "exact"
