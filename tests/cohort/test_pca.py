"""pca (design section 10): exact and randomized methods against a dense SVD."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.pca import pca
from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore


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
    res = pca(view, 5, method="exact", block_size=37)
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
    res = pca(view, 2, method="randomized", rng=np.random.default_rng(3))
    assert res.method == "randomized"
    np.testing.assert_allclose(res.values, ev, rtol=1e-5)
    np.testing.assert_allclose(res.vectors, aligned(res.vectors, U), atol=1e-3)
    np.testing.assert_allclose(res.loadings, aligned(res.loadings, V), atol=1e-3)
    more = pca(view, 2, method="randomized", n_iter=12, rng=np.random.default_rng(3))
    np.testing.assert_allclose(more.values, ev, rtol=1e-10)
    np.testing.assert_allclose(res.trace, tr, rtol=1e-12)
    assert 0 < res.explained.sum() < 1
    again = pca(view, 2, method="randomized", rng=np.random.default_rng(3))
    np.testing.assert_array_equal(again.vectors, res.vectors)
    ex = pca(view, 2, method="exact")
    np.testing.assert_allclose(res.vectors, ex.vectors, atol=1e-3)     # same sign convention


def test_randomized_full_rank_is_exact(view):
    """With k + oversample >= n the range finder captures everything."""
    U, ev, _, _ = dense(view, 3)
    res = pca(view, 3, method="randomized", oversample=view.n, n_iter=0)
    np.testing.assert_allclose(res.values, ev, rtol=1e-9)
    np.testing.assert_allclose(res.vectors, aligned(res.vectors, U), atol=1e-8)


def test_auto_and_validation(view):
    assert pca(view, 2).method == "exact"
    with pytest.raises(ValueError):
        pca(view, 0)
    with pytest.raises(ValueError):
        pca(view, 2, method="power")
