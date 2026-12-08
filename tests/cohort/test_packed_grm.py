"""Packed GRM records: Falconer's single-precision triangles kept as they are, ``K`` on demand.

The Falconer backends return packed records; the estimators hand the triangles to Falconer
without a dense copy. Everything downstream must be identical, bit for bit, to fitting the
dense matrices the records expand to (which is what the records used to hold).
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers.native_reference import grm_native
from helpers.populations import falconer_available, small_population

from popstatgensim.cohort import GRM, dgrm, grm, grm_partition, rdr_grms
from popstatgensim.cohort.grm import grm_matrix
from popstatgensim.cohort.records import _FULL_CHECK_N, pack_triangle, unpack_triangle
from popstatgensim.cohort.records import load as load_record

needs_falconer = pytest.mark.skipif(not falconer_available(), reason="Falconer is not installed")


def _sym(n, seed=0):
    A = np.random.default_rng(seed).standard_normal((n, n))
    return (A + A.T) / 2


# ---- the record itself (no Falconer needed) ----------------------------------------------------
def test_pack_unpack_round_trip():
    K = _sym(7).astype(np.float32).astype(np.float64)
    tri = pack_triangle(K)
    assert tri.dtype == np.float32 and tri.size == 7 * 8 // 2
    assert np.array_equal(tri[:7], K[:, 0])                  # column 0, rows 0..6
    U = unpack_triangle(tri, 7)
    assert U.flags.c_contiguous and U.dtype == np.float64 and np.array_equal(U, K)


def test_from_packed_record():
    K = _sym(6, 1).astype(np.float32)
    g = GRM.from_packed(pack_triangle(K), 40, np.arange(10, 16), "o")
    assert g.n == 6 and g.n_sites == 40 and g.label == "o" and g.dtype == np.float64
    assert g.packed is not None and g.packed.nbytes == 4 * 21
    assert np.array_equal(g.K, K.astype(np.float64)) and g.K is not g.K   # fresh each access
    g32 = GRM.from_packed(pack_triangle(K), 40, dtype=np.float32)
    assert g32.K.dtype == np.float32 and np.array_equal(g32.K, K)
    assert GRM(K, 40).packed is None
    with pytest.raises(ValueError, match="n\\(n\\+1\\)/2"):
        GRM.from_packed(np.zeros(5, np.float32), 1)
    bad = pack_triangle(K)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        GRM.from_packed(bad, 1)


def test_packed_subset_and_files(tmp_path):
    K = _sym(9, 2).astype(np.float32).astype(np.float64)
    ind = np.arange(100, 109)
    packed = GRM.from_packed(pack_triangle(K), 12, ind, "snp")
    dense = GRM(K, 12, ind, "snp")
    want = [107, 101, 104, 100]
    a, b = packed.subset(want), dense.subset(want)
    assert a.packed is not None and np.array_equal(a.K, b.K)
    np.testing.assert_array_equal(a.individuals, want)
    packed.save(tmp_path / "g.npz")
    back = load_record(tmp_path / "g.npz")
    assert back.packed is not None and np.array_equal(back.packed, packed.packed)
    assert back.dtype == packed.dtype and back.label == "snp" and back.n_sites == 12
    np.testing.assert_array_equal(back.individuals, ind)
    pa, pb = packed.to_gcta(tmp_path / "p"), dense.to_gcta(tmp_path / "d")
    for x, y in zip(pa[:2], pb[:2]):
        assert open(x, "rb").read() == open(y, "rb").read()


# ---- the sampled symmetry check (audit item P2) -------------------------------------------------
def test_small_matrices_are_checked_in_full():
    K = _sym(50)
    K[3, 40] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        GRM(K, 1)


def test_large_matrices_are_checked_on_a_sample_and_in_full_on_request():
    n = _FULL_CHECK_N + 76
    K = _sym(n, 3)
    state = np.random.get_state()
    GRM(K, 1)
    after = np.random.get_state()
    assert all(np.array_equal(x, y) for x, y in zip(state, after))   # global RNG untouched
    one = K.copy()
    one[5, n - 7] += 1.0                       # one asymmetric pair: the sample misses it
    GRM(one, 1)
    with pytest.raises(ValueError, match="symmetric"):
        GRM(one, 1, validate=True)
    with pytest.raises(ValueError, match="symmetric"):
        GRM(np.random.default_rng(4).standard_normal((n, n)), 1)   # asymmetric throughout


# ---- the Falconer backends: packed records, identical numbers -----------------------------------
@pytest.fixture(scope="module")
def pop():
    return small_population(n=80, sites=300, n_chrom=3, demes=1, generations=1, seed=17)


@needs_falconer
def test_falconer_records_are_packed_and_equal_the_dense_path(pop):
    c = pop.cohort()
    g = grm(c)
    assert g.packed is not None and g.packed.dtype == np.float32
    K, m = grm_matrix(c)
    assert np.array_equal(g.K, K) and g.n_sites == m
    g32 = grm(c, dtype=np.float32)
    assert g32.K.dtype == np.float32 and np.array_equal(g32.K, grm_matrix(c, dtype=np.float32)[0])
    lo = grm(c, loco=True)
    chroms, Ks, ms = grm_matrix(c, loco=True)
    assert list(lo) == chroms
    for ch, Kc in zip(chroms, Ks):
        assert lo[ch].packed is not None and np.array_equal(lo[ch].K, Kc)
    assert dgrm(c).packed is not None
    assert all(r.packed is not None for r in grm_partition(c, "maf2"))
    assert grm_native(c).packed is None                        # reference records stay dense


def _table(res):
    return [(e.name, e.estimate, e.se) for e in res.table()]


#: One thread: Falconer's multithreaded reductions are not deterministic (about 1e-14
#: relative from run to run), and the claim here is bit-for-bit identity.
ONE = dict(n_threads=1)


@needs_falconer
def test_fits_on_packed_records_equal_fits_on_their_dense_matrices(pop):
    from popstatgensim.estimators import greml, he, rdr

    c = pop.cohort()
    used, R = c.rdr_grms(n_threads=1)
    assert all(r.packed is not None for r in R)
    dense = [GRM(r.K, r.n_sites, r.individuals, r.label) for r in R]
    y = np.random.default_rng(5).standard_normal(used.n)
    assert _table(greml(y, R, **ONE)) == _table(greml(y, dense, **ONE))
    assert _table(he(y, R, **ONE)) == _table(he(y, dense, **ONE))
    assert _table(rdr(y, R, **ONE)) == _table(rdr(y, dense, **ONE))
    pcs = np.random.default_rng(6).standard_normal((used.n, 2))
    assert _table(rdr(y, R, **ONE, pcs=pcs, pc_effect="random")) == \
        _table(rdr(y, dense, **ONE, pcs=pcs, pc_effect="random"))
    mixed = [R[0], dense[1], R[2]]
    assert _table(greml(y, mixed, **ONE)) == _table(greml(y, dense, **ONE))
    P = list(grm_partition(c, "maf2", n_threads=1))
    Pd = [GRM(r.K, r.n_sites, r.individuals, r.label) for r in P]
    yc = np.random.default_rng(7).standard_normal(c.n)
    assert _table(greml(yc, P, **ONE, snp_counts="n_sites")) == \
        _table(greml(yc, Pd, **ONE, snp_counts="n_sites"))
    with pytest.raises(ValueError, match="individuals"):
        he(y[:-1], R)
    with pytest.raises(ValueError, match="individuals"):
        rdr(y[:-1], R)
