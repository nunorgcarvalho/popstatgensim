"""The streaming LD Score reference and ld_blocks (design section 10) against dense all-pairs
computations."""

import numpy as np
import pytest
from helpers.cohort_data import small_pop

from helpers.native_reference import COMMON_MAF, ld_scores_arrays

from popstatgensim.cohort.genotypes import GenotypeView
from popstatgensim.cohort.ld import _corr, block_bounds
from popstatgensim.genome import GenomeMap


@pytest.fixture(scope="module")
def view():
    # equal chromosomes: the same cM positions recur on every chromosome, so a window that
    # leaked across a chromosome boundary would pick up sites at distance 0
    pop = small_pop(seed=21, m=150, n_chrom=3, morgans=0.3, ld=True, n_founders=40,
                    families=20, kids=2)
    return GenotypeView(pop.store, pop.last(1))


def dense_r(x):
    x = x.astype(float)
    xc = x - x.mean(0)
    nrm = np.sqrt((xc ** 2).sum(0))
    r = np.zeros((x.shape[1], x.shape[1]))
    ok = nrm > 0
    r[np.ix_(ok, ok)] = (xc[:, ok].T @ xc[:, ok]) / np.outer(nrm[ok], nrm[ok])
    np.fill_diagonal(r, 1.0)
    return r, ok


def dense_l2(view, window, annot=None):
    x = view.dosages()
    n = x.shape[0]
    r, ok = dense_r(x)
    cm = view.map.pos_cm
    chrom = view.map.chrom
    r2u = r ** 2 - (1 - r ** 2) / (n - 2)
    w = (np.abs(cm[:, None] - cm[None, :]) <= window) & (chrom[:, None] == chrom[None, :])
    w &= ok[:, None] & ok[None, :]
    A = np.ones((x.shape[1], 1)) if annot is None else annot.reshape(x.shape[1], -1)
    return (np.where(w, r2u, 0.0) @ A), ok


def test_corr_is_pearson(view):
    z = view.standardized()
    zn = (z ** 2).sum(0)
    r = _corr(z, zn, z, zn)
    ref, ok = dense_r(view.dosages())
    np.fill_diagonal(r, 1.0)
    np.testing.assert_allclose(r[np.ix_(ok, ok)], ref[np.ix_(ok, ok)], atol=1e-12)


@pytest.mark.parametrize("window,block", [(1.0, 7), (2.5, 50), (0.0, 13), (100.0, 16), (3.0, None)])
def test_ld_scores_match_dense(view, window, block):
    ref, ok = dense_l2(view, window)
    res = ld_scores_arrays(view, window_cm=window, block_size=block)
    np.testing.assert_allclose(res["l2"], ref[:, 0], atol=1e-10)
    np.testing.assert_array_equal(res["poly"], ok)
    if window == 0.0:
        np.testing.assert_allclose(res["l2"][ok], 1.0)


def test_window_edges_exact():
    """Sites exactly at the window distance are included; across chromosomes never."""
    cm = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 0.0, 0.5, 1.0])
    chrom = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    pos_bp = np.array([1, 2, 3, 4, 5, 1, 2, 3])
    mp = GenomeMap.from_arrays(chrom, pos_bp, cm, chrom_cm=np.array([2.0, 1.0]))
    pop = small_pop(seed=2, map=mp, n_founders=30, families=15, kids=2, ld=True)
    v = GenotypeView(pop.store, pop.last(1))
    for window in (0.5, 1.0):
        ref, _ = dense_l2(v, window)
        for block in (1, 2, 3, 8):
            res = ld_scores_arrays(v, window_cm=window, block_size=block)
            np.testing.assert_allclose(res["l2"], ref[:, 0], atol=1e-10)


def test_partitioned_and_counts(view):
    rng = np.random.default_rng(0)
    annot = np.column_stack([np.ones(view.m), rng.integers(0, 2, view.m), rng.random(view.m)])
    ref, ok = dense_l2(view, 2.0, annot)
    res = ld_scores_arrays(view, window_cm=2.0, annot=annot, block_size=11)
    np.testing.assert_allclose(res["l2"], ref, atol=1e-10)
    np.testing.assert_allclose(res["m_total"], annot[ok].sum(0))
    maf = np.minimum(view.freq, 1 - view.freq)
    np.testing.assert_allclose(res["m_common"], annot[ok & (maf >= COMMON_MAF)].sum(0))
    single = ld_scores_arrays(view, window_cm=2.0)
    np.testing.assert_allclose(single["l2"], res["l2"][:, 0], atol=1e-10)
    assert single["m_total"] == ok.sum()


def test_block_bounds(view):
    chrom = view.map.chrom
    cm = view.map.pos_cm
    for kw in (dict(block_cm=2.0), dict(block_cm=0.7, max_sites=4),
               dict(boundaries=np.array([3, 17, 60])), dict(block_cm=None, max_sites=9)):
        b = block_bounds(view, **kw)
        assert b[0] == 0 and b[-1] == view.m and np.all(np.diff(b) > 0)
        for lo, hi in zip(b[:-1], b[1:]):
            assert np.unique(chrom[lo:hi]).size == 1
            if kw.get("max_sites"):
                assert hi - lo <= kw["max_sites"]
            if kw.get("block_cm"):
                assert np.unique(np.floor(cm[lo:hi] / kw["block_cm"])).size == 1
        assert set(view.chrom_bounds.tolist()) <= set(b.tolist())
    b = block_bounds(view, boundaries=np.array([3, 17, 60]), max_sites=None)
    assert {3, 17, 60} <= set(b.tolist())
    # the cap splits into near-equal pieces
    b = block_bounds(view, block_cm=None, max_sites=7)
    sizes = np.diff(b)
    for c0, c1 in zip(view.chrom_bounds[:-1], view.chrom_bounds[1:]):
        s = sizes[(b[:-1] >= c0) & (b[:-1] < c1)]
        assert s.max() - s.min() <= 1


def test_ld_blocks_matrices(view):
    # the record type is checked once records.py is merged; here the matrices
    ref, ok = dense_r(view.dosages())
    b = block_bounds(view, block_cm=2.0, max_sites=10)
    for lo, hi in zip(b[:-1], b[1:]):
        z = view._block(int(lo), int(hi), True, np.float64)
        zn = (z ** 2).sum(0)
        r = _corr(z, zn, z, zn)
        np.fill_diagonal(r, 1.0)
        np.testing.assert_allclose(r, ref[lo:hi, lo:hi], atol=1e-12)
