"""GenotypeView (design section 10): blocks, standardization, products, subsets, .bed packing."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from popstatgensim.cohort.genotypes import GenotypeView, as_view, default_block_size, unpack_bed


@pytest.fixture(scope="module")
def pop():
    return small_pop(seed=3, m=203, n_chrom=3)


@pytest.fixture(scope="module")
def view(pop):
    rng = np.random.default_rng(0)
    ind = rng.permutation(pop.last(2))[:57]           # two generations, shuffled
    return GenotypeView(pop.store, ind)


def dense_z(x):
    p = x.mean(axis=0) / 2
    sd = np.sqrt(2 * p * (1 - p))
    z = np.zeros(x.shape)
    ok = sd > 0
    z[:, ok] = (x[:, ok] - 2 * p[ok]) / sd[ok]
    return z, p


def test_dosages_match_store(pop, view):
    x = view.dosages()
    assert x.dtype == np.uint8 and x.shape == (view.n, view.m)
    np.testing.assert_array_equal(x, pop.store.genotypes(view.individuals))
    pos = np.array([7, 3, 200, 3])
    np.testing.assert_array_equal(view.dosages(pos), x[:, pos])


def test_freq_and_standardized_blocks(view):
    x = view.dosages().astype(float)
    z, p = dense_z(x)
    np.testing.assert_allclose(view.freq, p)
    for dtype, tol in ((np.float32, 1e-5), (np.float64, 1e-12)):
        got = np.zeros_like(z)
        seen = []
        for sl, b in view.blocks(17, dtype=dtype):
            assert b.dtype == dtype and b.shape == (view.n, sl.stop - sl.start)
            got[:, sl] = b
            seen.append(sl)
        assert [s.start for s in seen] == list(range(0, view.m, 17))
        np.testing.assert_allclose(got, z, atol=tol)
    raw = np.concatenate([b for _, b in view.blocks(50, standardize=False, dtype=np.uint8)], 1)
    np.testing.assert_array_equal(raw, x.astype(np.uint8))
    with pytest.raises(ValueError):
        next(view.blocks(standardize=True, dtype=np.uint8))


def test_monomorphic_column_is_zero(pop):
    ind = pop.last(1)[:20]
    x = pop.store.genotypes(ind)
    mono = np.flatnonzero((x == x[:1]).all(axis=0))
    if mono.size == 0:
        pytest.skip("no monomorphic site in this sample")
    v = GenotypeView(pop.store, ind)
    z = np.concatenate([b for _, b in v.blocks(64)], axis=1)
    assert np.all(z[:, mono] == 0)


def test_blocks_by_chromosome(pop, view):
    chrom = pop.map.chrom[view.sites]
    slices = view.block_slices(40, by_chromosome=True)
    assert slices[0].start == 0 and slices[-1].stop == view.m
    for a, b in zip(slices[:-1], slices[1:]):
        assert a.stop == b.start
    for sl in slices:
        assert np.unique(chrom[sl]).size == 1
        assert sl.stop - sl.start <= 40
    # every chromosome start is a block start
    starts = {s.start for s in slices}
    assert set(view.chrom_bounds[:-1].tolist()) <= starts


def test_matvec_rmatvec(view):
    z, _ = dense_z(view.dosages().astype(float))
    rng = np.random.default_rng(1)
    v = rng.standard_normal(view.m)
    V = rng.standard_normal((view.m, 3))
    u = rng.standard_normal(view.n)
    U = rng.standard_normal((view.n, 2))
    np.testing.assert_allclose(view.matvec(v, block_size=23), z @ v, atol=1e-10)
    np.testing.assert_allclose(view.matvec(V), z @ V, atol=1e-10)
    np.testing.assert_allclose(view.rmatvec(u, block_size=23), z.T @ u, atol=1e-10)
    np.testing.assert_allclose(view.rmatvec(U), z.T @ U, atol=1e-10)
    with pytest.raises(ValueError):
        view.matvec(np.ones(view.m + 1))


def test_subset(view):
    x = view.dosages()
    rows = np.array([5, 0, 9])
    sites = np.array([100, 2, 50])
    sub = view.subset(rows, sites)
    np.testing.assert_array_equal(sub.individuals, view.individuals[rows])
    np.testing.assert_array_equal(sub.sites, view.sites[np.sort(sites)])
    np.testing.assert_array_equal(sub.dosages(), x[np.ix_(rows, np.sort(sites))])
    only_sites = view.subset(sites=slice(10, 20))
    np.testing.assert_allclose(only_sites.freq, view.freq[10:20])
    assert only_sites.map.n_sites == 10


def test_sparse_sites_view(pop, view):
    sites = np.array([0, 1, 2, 50, 51, 52, 53, 190, 202])
    v = GenotypeView(pop.store, view.individuals, sites)
    np.testing.assert_array_equal(v.dosages(), pop.store.genotypes(view.individuals, sites))
    got = np.concatenate([b for _, b in v.blocks(4, standardize=False, dtype=np.uint8)], 1)
    np.testing.assert_array_equal(got, v.dosages())


def test_packed_bed_round_trip(pop):
    for n in (1, 4, 5, 6, 7, 33):
        ind = pop.last(1)[:n]
        v = GenotypeView(pop.store, ind)
        bed = v.packed_bed(block_size=29)
        assert bed.dtype == np.uint8 and bed.shape == (v.m, (n + 3) // 4)
        np.testing.assert_array_equal(unpack_bed(bed, n), v.dosages())


def test_packed_bed_plink_codes():
    # one site, five individuals with dosages 2, 1, 0, 2, 1 -> codes 00, 10, 11, 00 | 10 + pad
    # Falconer's convention (falconer.geno.Bed.from_dosage): code = [3, 2, 0][copies of A1]
    from popstatgensim.cohort.genotypes import _pack_bed_block

    d = np.array([[2], [1], [0], [2], [1]], dtype=np.uint8)
    packed = _pack_bed_block(d)
    assert packed.shape == (1, 2)
    assert packed[0, 0] == 0b00111000
    assert packed[0, 1] == 0b00000010          # het, then 00 padding


def test_validation(pop):
    rep = GenotypeView(pop.store, np.array([1, 1, 0]))          # repeats are allowed
    x = rep.dosages()
    np.testing.assert_array_equal(x[0], x[1])
    with pytest.raises(ValueError):
        GenotypeView(pop.store, np.zeros(0, dtype=np.int64))
    with pytest.raises(ValueError):
        GenotypeView(pop.store, np.array([0, 1]), np.array([5, 3]))
    with pytest.raises(TypeError):
        as_view(object())


def test_default_block_size():
    assert default_block_size(10_000, 4) == 2**27 // 40_000
    assert default_block_size(10**7, 8) == 64
    assert default_block_size(10, 4) == 8192
