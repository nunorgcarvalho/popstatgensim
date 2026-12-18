"""Exact IBD from mosaics (design section 5): kernels against plain references, structural
relationships exactly, and statistical expectations of relative pairs and pedigree kinship."""

import numpy as np
import pytest
import scipy.sparse as sp
from helpers.cohort_data import small_pop
from helpers.genome_reference import mosaic_lists, ref_origin_at

from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore, draw_transmission
from popstatgensim.genome.ibd import (
    haplotype_ibd,
    ibd_kinship,
    ibd_segments,
    ibd_sharing,
    sharing_ticks,
)
from popstatgensim.population import Pedigree

Z = 6.0


# -- plain references -------------------------------------------------------------------------

def ref_pair(lists, total, a0, a1, b0, b1):
    """(ibd1, ibd2, pair-count) ticks of two individuals from list-form haplotypes."""
    haps = [lists[h] for h in (a0, a1, b0, b1)]
    cuts = sorted(set(x for left, _ in haps for x in left) | {0})
    ends = cuts[1:] + [total]
    s1 = s2 = sc = 0
    for x, e in zip(cuts, ends):
        f = [int(ref_origin_at(left, founder, [x])[0]) for left, founder in haps]
        m = [f[0] == f[2], f[0] == f[3], f[1] == f[2], f[1] == f[3]]
        if (m[0] and m[3]) or (m[1] and m[2]):
            s2 += e - x
        elif any(m):
            s1 += e - x
        sc += sum(m) * (e - x)
    return s1, s2, sc


def ref_kinship(lists, total, n):
    phi = np.zeros((n, n))
    for r in range(n):
        for s in range(n):
            phi[r, s] = ref_pair(lists, total, 2 * r, 2 * r + 1, 2 * s, 2 * s + 1)[2] / (4 * total)
    return phi


# -- fixtures ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pop():
    # three generations with random couples drawn from the previous one: sibling and cousin
    # matings happen, so some individuals are inbred
    return small_pop(seed=7, m=40, n_chrom=3, morgans=2.0, n_founders=24, families=12, kids=3,
                     generations=3, dense=True)


@pytest.fixture(scope="module")
def relatives():
    """One generation from unrelated founders: per family a mother, two fathers; kids 0 and 1
    are full siblings, kid 2 their maternal half sibling."""
    k = 300
    mp = GenomeMap.uniform(20, n_chrom=5, morgans=5.0)
    rng = np.random.default_rng(99)
    fh = FounderHaplotypes((rng.random((6 * k, 20)) < 0.5).astype(np.uint8))
    store = MosaicStore(mp, fh)
    mo = np.repeat(3 * np.arange(k), 3)
    fa = (3 * np.arange(k))[:, None] + np.array([1, 1, 2])[None, :]
    fa = fa.reshape(-1)
    store.add_generation(mo, fa, None, transmission=draw_transmission(mp, 2 * mo.size, rng))
    kids = np.arange(3 * k, 6 * k).reshape(k, 3)
    return store, kids, mo.reshape(k, 3)[:, 0], fa.reshape(k, 3)


# -- kernels against references ---------------------------------------------------------------

def test_sharing_ticks_matches_reference(pop):
    ind = np.arange(pop.store.n_individuals)
    mos = pop.store.mosaics(ind)
    lists = mosaic_lists(mos)
    total = pop.map.total_ticks
    rng = np.random.default_rng(0)
    pairs = rng.integers(0, ind.size, size=(150, 2))
    pairs[:20, 1] = pairs[:20, 0]                         # self pairs
    got = sharing_ticks(pop.map, mos, pairs)
    for (r, s), g in zip(pairs, got):
        assert tuple(g) == ref_pair(lists, total, 2 * r, 2 * r + 1, 2 * s, 2 * s + 1)


def test_kinship_matrix_matches_reference(pop):
    ind = np.concatenate([pop.last(2), np.arange(5)])     # two generations and a few founders
    mos = pop.store.mosaics(ind)
    phi = ibd_kinship(pop.map, mos)
    assert sp.issparse(phi) and phi.shape == (ind.size, ind.size)
    ref = ref_kinship(mosaic_lists(mos), pop.map.total_ticks, ind.size)
    np.testing.assert_allclose(phi.toarray(), ref, atol=1e-15)
    # only pairs sharing a founder haplotype are stored
    assert phi.nnz == np.count_nonzero(ref)
    # the store method agrees and is in the order given
    np.testing.assert_allclose(pop.store.ibd_kinship(ind).toarray(), ref, atol=1e-15)


def test_sharing_record_and_identity(pop):
    ind = pop.last(1)
    pairs = np.array([(a, b) for a in ind[:15] for b in ind[:15]])
    sh = pop.store.ibd_sharing(pairs)
    np.testing.assert_array_equal(sh.i, pairs[:, 0])
    np.testing.assert_allclose(sh.ibd0 + sh.ibd1 + sh.ibd2, 1.0)
    assert np.all((sh.ibd1 >= 0) & (sh.ibd2 >= 0) & (sh.ibd0 >= -1e-15))
    tpm = pop.map.ticks_per_morgan
    np.testing.assert_allclose(sh.shared_cm, (sh.ibd1 + sh.ibd2) * pop.map.total_ticks / tpm * 100)
    phi = pop.store.ibd_kinship(ind[:15]).toarray().reshape(-1)
    np.testing.assert_allclose(sh.kinship, phi, atol=1e-15)
    same = pop.store.ibd_sharing(pairs[:, 0], pairs[:, 1])
    np.testing.assert_array_equal(same.kinship, sh.kinship)
    # self pairs: IBD2 everywhere, kinship (1 + F)/2 >= 1/2
    self_ = pop.store.ibd_sharing(ind, ind)
    np.testing.assert_allclose(self_.ibd2, 1.0)
    assert np.all(self_.kinship >= 0.5)


def test_outbred_kinship_identity():
    """Without inbreeding, kinship = IBD1/4 + IBD2/2 exactly."""
    p = small_pop(seed=3, m=10, n_chrom=2, n_founders=80, families=40, kids=3, generations=2)
    ind = np.arange(p.store.n_individuals)
    self_ = p.store.ibd_sharing(ind, ind)
    outbred = ind[np.isclose(self_.kinship, 0.5)]
    a, b = np.meshgrid(outbred[::3], outbred[::3])
    sh = p.store.ibd_sharing(a.ravel(), b.ravel())
    np.testing.assert_allclose(sh.kinship, sh.ibd1 / 4 + sh.ibd2 / 2, atol=1e-15)


def test_segments_against_origin(pop):
    """IBD at every site (from the dense store's founder origin) is covered by the segments."""
    ind = pop.last(1)
    origin = pop.dense.origin(ind)
    ticks = pop.map.ticks.astype(np.int64)
    rng = np.random.default_rng(1)
    for r, s in rng.integers(0, ind.size, size=(40, 2)):
        seg = pop.store.ibd_segments(ind[r], ind[s])
        assert np.all(seg.end_tick > seg.start_tick)
        bounds = pop.map.chrom_ticks.astype(np.int64)
        assert np.all(seg.start_tick >= bounds[seg.chrom])
        assert np.all(seg.end_tick <= bounds[seg.chrom + 1])
        np.testing.assert_allclose(seg.length_cm,
                                   (seg.end_tick - seg.start_tick) / pop.map.ticks_per_morgan * 100)
        for si in range(2):
            for sj in range(2):
                want = origin[r, si] == origin[s, sj]
                sel = (seg.hap_i == si) & (seg.hap_j == sj)
                covered = np.zeros(ticks.size, dtype=bool)
                for a, b, f in zip(seg.start_tick[sel], seg.end_tick[sel], seg.founder[sel]):
                    inside = (ticks >= a) & (ticks < b)
                    covered |= inside
                    assert np.all(origin[r, si, inside] == f)
                np.testing.assert_array_equal(covered, want)
        # lengths add up to the kinship's pair count
        tot = sharing_ticks(pop.map, pop.store.mosaics(ind[[r, s]]), [[0, 1]])[0, 2]
        assert int((seg.end_tick - seg.start_tick).sum()) == tot


def test_haplotype_ibd_runs():
    mp = GenomeMap.uniform(4, n_chrom=1, morgans=1.0)
    T = mp.total_ticks
    from popstatgensim.genome import Mosaic

    mos = Mosaic(np.array([0, 3, 5]), np.array([0, 10, 20, 0, 15], dtype=np.uint32),
                 np.array([7, 8, 7, 7, 8], dtype=np.int32))
    s, e, f = haplotype_ibd(mp, mos, 0, 1)
    # hap0: 7 [0,10) 8 [10,20) 7 [20,T); hap1: 7 [0,15) 8 [15,T)
    assert s.tolist() == [0, 15] and e.tolist() == [10, 20] and f.tolist() == [7, 8]
    segs = ibd_segments(mp, Mosaic.identity(4), 0, 1)
    assert segs.n_segments == 0


# -- relationships: exact structure and expectations ------------------------------------------

def test_parent_offspring_exact(relatives):
    store, kids, mothers, fathers = relatives
    sh = store.ibd_sharing(kids[:, 0], mothers)
    np.testing.assert_array_equal(sh.ibd1, 1.0)
    np.testing.assert_array_equal(sh.ibd2, 0.0)
    np.testing.assert_allclose(sh.kinship, 0.25)
    sh = store.ibd_sharing(kids[:, 2], fathers[:, 2])
    np.testing.assert_array_equal(sh.ibd1, 1.0)
    # unrelated founders and unrelated in-laws share nothing
    sh = store.ibd_sharing(mothers, fathers[:, 0])
    np.testing.assert_array_equal(sh.ibd0, 1.0)


def _mean_ok(x, mu):
    se = x.std(ddof=1) / np.sqrt(x.size)
    assert abs(x.mean() - mu) < Z * max(se, 1e-12), (x.mean(), mu, se)


def test_full_siblings(relatives):
    store, kids, _, _ = relatives
    sh = store.ibd_sharing(kids[:, 0], kids[:, 1])
    _mean_ok(sh.ibd2, 0.25)
    _mean_ok(sh.ibd1, 0.5)
    _mean_ok(sh.kinship, 0.25)
    np.testing.assert_allclose(sh.kinship, sh.ibd1 / 4 + sh.ibd2 / 2, atol=1e-15)


def test_half_siblings(relatives):
    store, kids, _, _ = relatives
    sh = store.ibd_sharing(kids[:, 0], kids[:, 2])
    np.testing.assert_array_equal(sh.ibd2, 0.0)               # different, unrelated fathers
    _mean_ok(sh.ibd1, 0.5)
    _mean_ok(sh.kinship, 0.125)


def test_kinship_matrix_against_pedigree(pop):
    """Realized kinship is zero where pedigree kinship is, and equals it in expectation."""
    ped = Pedigree(pop.mother, pop.father, pop.generation)
    ind = pop.last(2)
    ibd = pop.store.ibd_kinship(ind).toarray()
    exp = ped.kinship_matrix(ind).toarray()
    off = ~np.eye(ind.size, dtype=bool)
    assert np.all(ibd[off & (exp == 0)] == 0)
    d = (ibd - exp)[np.triu(off)]
    _mean_ok(d[exp[np.triu(off)] > 0], 0.0)
    _mean_ok(np.diag(ibd) - np.diag(exp), 0.0)


def test_kinship_against_pedigree_larger():
    p = small_pop(seed=17, m=10, n_chrom=4, morgans=4.0, n_founders=200, families=100, kids=3,
                  generations=4)
    ped = Pedigree(p.mother, p.father, p.generation)
    ind = p.last(1)
    ibd = p.store.ibd_kinship(ind).toarray()
    exp = ped.kinship_matrix(ind).toarray()
    iu = np.triu_indices(ind.size, 1)
    rel = exp[iu] > 0
    assert np.all(ibd[iu][~rel] == 0)
    checked = []
    for level in np.unique(np.round(exp[iu][rel], 6)):
        sel = np.isclose(exp[iu], level) & rel
        if sel.sum() >= 30:
            _mean_ok(ibd[iu][sel], level)
            checked.append(level)
    assert len(checked) >= 3          # sibs, cousins and more distant classes


def test_ibd_kinship_dense_tiled_and_chunked_csr_parity(pop, monkeypatch):
    """Exact parity across direct CSR, forced chunked CSR, direct dense, and L2-tiled dense
    in float64 and float32 on an inbred multi-generation population."""
    from popstatgensim.genome import Mosaic
    from popstatgensim.genome import ibd as ibd_mod

    ind = np.concatenate([pop.last(2), np.arange(5)])
    mos = pop.store.mosaics(ind)
    ref = ref_kinship(mosaic_lists(mos), pop.map.total_ticks, ind.size)
    # confirm fixture actually has autozygous individuals (F > 0)
    assert np.any(np.diag(ref) > 0.5 + 1e-6)

    # 1. Direct packed upper-triangle CSR (default)
    phi_direct = ibd_kinship(pop.map, mos)
    assert sp.issparse(phi_direct) and phi_direct.dtype == np.float64
    assert phi_direct.has_canonical_format
    assert phi_direct.nnz == np.count_nonzero(ref)
    np.testing.assert_allclose(phi_direct.toarray(), ref, atol=1e-15)

    # 2. Forced tiny-chunk CSR (splits inside single founder groups)
    with monkeypatch.context() as mp:
        mp.setattr(ibd_mod, "_DIRECT_CSR_MAX_N", 0)
        mp.setattr(ibd_mod, "_DIRECT_CSR_OVERFLOW_MAX_N", 0)
        phi_chunked = ibd_kinship(pop.map, mos, chunk_overlaps=19)
        phi_chunked_f32 = ibd_kinship(pop.map, mos, dtype=np.float32, chunk_overlaps=19)
    assert sp.issparse(phi_chunked) and phi_chunked.dtype == np.float64
    assert phi_chunked.nnz == np.count_nonzero(ref)
    np.testing.assert_allclose(phi_chunked.toarray(), ref, atol=1e-15)
    assert sp.issparse(phi_chunked_f32) and phi_chunked_f32.dtype == np.float32
    np.testing.assert_allclose(phi_chunked_f32.toarray(), ref, atol=1e-6)

    # 3. Direct dense upper-tri (n <= _TILE_BLOCK_SIZE), float64 and float32
    d64 = ibd_kinship(pop.map, mos, dense=True, dtype=np.float64)
    d32 = ibd_kinship(pop.map, mos, dense=True, dtype=np.float32)
    assert isinstance(d64, np.ndarray) and d64.dtype == np.float64
    assert isinstance(d32, np.ndarray) and d32.dtype == np.float32
    np.testing.assert_allclose(d64, ref, atol=1e-15)
    np.testing.assert_allclose(d32, ref, atol=1e-6)

    # 4. Direct dense in-place float64 path (n > _TILE_BLOCK_SIZE, n <= _DIRECT_DENSE_F64_MAX_N)
    with monkeypatch.context() as mp:
        mp.setattr(ibd_mod, "_TILE_BLOCK_SIZE", 5)
        mp.setattr(ibd_mod, "_DIRECT_DENSE_F64_MAX_N", 1000)
        d64_inplace = ibd_kinship(pop.map, mos, dense=True, dtype=np.float64)
    np.testing.assert_allclose(d64_inplace, ref, atol=1e-15)

    # 5. L2-cache-tiled dense path (both float64 and float32) with uneven tail block
    with monkeypatch.context() as mp:
        mp.setattr(ibd_mod, "_TILE_BLOCK_SIZE", 7)
        mp.setattr(ibd_mod, "_DIRECT_DENSE_F64_MAX_N", 0)
        t64 = ibd_kinship(pop.map, mos, dense=True, dtype=np.float64)
        t32 = ibd_kinship(pop.map, mos, dense=True, dtype=np.float32)
    assert t64.dtype == np.float64 and t32.dtype == np.float32
    np.testing.assert_allclose(t64, ref, atol=1e-15)
    np.testing.assert_allclose(t32, ref, atol=1e-6)

    # 6. Store forwarding
    np.testing.assert_allclose(pop.store.ibd_kinship(ind, dense=True, dtype=np.float32),
                               ref, atol=1e-6)

    # 7. Edge cases: n=0, n=1 autozygous (F=1 => Phi=1.0), unrelated founders (0 overlaps)
    empty_mos = Mosaic(np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.uint32),
                       np.zeros(0, dtype=np.int32))
    assert ibd_kinship(pop.map, empty_mos).shape == (0, 0)
    assert ibd_kinship(pop.map, empty_mos, dense=True, dtype=np.float32).shape == (0, 0)

    auto_mos = Mosaic(np.array([0, 1, 2], dtype=np.int64),
                      np.array([0, 0], dtype=np.uint32),
                      np.array([3, 3], dtype=np.int32))
    np.testing.assert_allclose(ibd_kinship(pop.map, auto_mos, dense=True), [[1.0]], atol=1e-15)
    np.testing.assert_allclose(ibd_kinship(pop.map, auto_mos).toarray(), [[1.0]], atol=1e-15)

    unrel_mos = Mosaic.identity(10)
    np.testing.assert_array_equal(ibd_kinship(pop.map, unrel_mos, dense=True), 0.5 * np.eye(5))
    np.testing.assert_array_equal(ibd_kinship(pop.map, unrel_mos).toarray(), 0.5 * np.eye(5))

    with pytest.raises(ValueError, match="floating-point"):
        ibd_kinship(pop.map, mos, dtype=np.int64)
    with pytest.raises(ValueError, match="chunk_overlaps"):
        ibd_kinship(pop.map, mos, chunk_overlaps=0)
