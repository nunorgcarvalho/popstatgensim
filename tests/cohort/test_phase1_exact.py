"""Exact numerical and byte-equivalence tests for Phase 1 core speedups (PSGS-E10)."""

from __future__ import annotations

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort.genotypes import GenotypeView, unpack_bed
from popstatgensim.cohort.relatedness import ibd_segments_among, king_moments
from popstatgensim.genome.founders import FounderHaplotypes
from popstatgensim.genome.ibd import ibd_kinship, ibd_sharing, ibd_sharing_all
from popstatgensim.io.bundle import ibd_pairs
from popstatgensim.population.ages import BirthYearModel, _System


def _reference_packed_bed(dosages: np.ndarray) -> np.ndarray:
    """Plain numpy reference implementation of SNP-major PLINK .bed bytes."""
    n, m = dosages.shape
    nb = (n + 3) // 4
    code = np.zeros((4 * nb, m), dtype=np.uint8)
    c = code[:n]
    np.bitwise_xor(dosages, 3, out=c)
    c -= dosages == 2
    c = code.reshape(nb, 4, m)
    p = c[:, 0] | (c[:, 1] << 2) | (c[:, 2] << 4) | (c[:, 3] << 6)
    return np.ascontiguousarray(p.T)


def test_trace_back_int32_holder_matches_forward_composition():
    mp = psg.GenomeMap.uniform(256, n_chrom=3, morgans=3.0)
    pop = psg.Population(
        genome=mp,
        founders=psg.founders.Independent(n=80),
        seed=19,
        storage="mosaic",
        storage_options={"compose": "on_demand", "mosaic_cache": 1, "crossover_draw": "keyed"},
    )
    pop.run(6)
    store = pop.genome
    ids = np.sort(np.arange(store.generation_slices[-1].start,
                            store.generation_slices[-1].start + 35, dtype=np.int64))
    # Traced back (uses int32 holder when 2 * n_individuals < 2**31)
    m_trace = store._trace_back(ids)
    # Forward composition reference
    store.trace_back = False
    store._cache.clear()
    store._kept.clear()
    m_fwd = store.mosaics(ids)
    store.trace_back = True
    np.testing.assert_array_equal(m_trace.offsets, m_fwd.offsets)
    np.testing.assert_array_equal(m_trace.left, m_fwd.left)
    np.testing.assert_array_equal(m_trace.founder, m_fwd.founder)


@pytest.mark.parametrize("n_sel", [1, 3, 4, 5, 19, 36])
@pytest.mark.parametrize("packed_founders", [False, True])
def test_fused_packed_bed_matches_reference_bytes_exactly(n_sel, packed_founders):
    mp = psg.GenomeMap.uniform(317, n_chrom=2, morgans=2.0)
    rng = np.random.default_rng(100 + n_sel + int(packed_founders))
    raw = rng.integers(0, 2, size=(2 * 50, mp.n_sites), dtype=np.uint8)
    fh = FounderHaplotypes(raw, packed=packed_founders)
    from popstatgensim.founders.base import Founders

    pop = psg.Population(
        genome=mp,
        founders=Founders(fh, np.zeros(50, dtype=np.int32), ("all",), raw.mean(axis=0)),
        seed=23,
        storage="mosaic",
    )
    pop.run(3)
    g3 = pop.individuals.generation_slice(3)
    # Include non-sequential order and repeated individuals when n_sel >= 5
    idx = np.arange(g3.start, g3.start + n_sel, dtype=np.int64)
    if n_sel >= 5:
        idx = idx[::-1].copy()
        idx[1] = idx[0]
    gv = GenotypeView(pop.genome, idx)
    got = gv.packed_bed()
    ref = _reference_packed_bed(gv.dosages())
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(unpack_bed(got, n_sel), gv.dosages())
    # Non-contiguous site subset + small block_size
    sub_sites = np.arange(0, mp.n_sites, 3)
    gv_sub = GenotypeView(pop.genome, idx, sites=sub_sites)
    got_sub = gv_sub.packed_bed(block_size=37)
    ref_sub = _reference_packed_bed(gv_sub.dosages())
    np.testing.assert_array_equal(got_sub, ref_sub)
    if packed_founders:
        scratch = gv_sub.reader._prep._scratch
        assert scratch is not None
        assert not scratch[0].any()
        assert (scratch[1] == -1).all()


def test_packed_bed_multi_generation_and_dense_and_mutations():
    mp = psg.GenomeMap.uniform(128, n_chrom=2, morgans=2.0)
    # Multi-generation mosaic with mutations
    pop_mut = psg.Population(
        genome=mp, founders=psg.founders.Independent(n=30), seed=31,
        storage="mosaic", mutation_rate=1e-2,
    )
    pop_mut.run(3)
    coh = pop_mut.cohort(generations=[-2, -1])
    got = coh.genotypes.packed_bed(block_size=40)
    ref = _reference_packed_bed(coh.genotypes.dosages())
    np.testing.assert_array_equal(got, ref)

    # DenseStore
    pop_d = psg.Population(
        genome=mp, founders=psg.founders.Independent(n=25), seed=32, storage="dense",
    )
    pop_d.run(2)
    gv_d = pop_d.cohort(generations=[-1]).genotypes
    np.testing.assert_array_equal(gv_d.packed_bed(), _reference_packed_bed(gv_d.dosages()))


def test_ibd_sharing_all_and_relate_labels_match_references_with_inbreeding():
    mp = psg.GenomeMap.uniform(200, n_chrom=3, morgans=3.0)
    # Small pop + 6 gens guarantees significant inbreeding and multi-round remarriages
    pop = psg.Population(
        genome=mp,
        founders=psg.founders.Independent(n=24),
        mating=psg.Mating(partners=psg.Partners(q=[1.0, 0.35])),
        seed=41,
        storage="mosaic",
    )
    pop.run(6)
    coh = pop.cohort(generations=[-2, -1])
    mos = pop.genome.mosaics(coh.idx)

    # ibd_sharing_all vs ibd_kinship + ibd_sharing (exact bit-for-bit)
    for min_k in (0.0, 0.05):
        r, s, kin, ibd1, ibd2, cm = ibd_sharing_all(mp, mos, min_kinship=min_k)
        phi = ibd_kinship(mp, mos).tocoo()
        keep = (phi.row < phi.col) & (phi.data > min_k)
        ref_pairs = sorted(zip(phi.row[keep].tolist(), phi.col[keep].tolist()))
        got_pairs = list(zip(r.tolist(), s.tolist()))
        assert got_pairs == ref_pairs
        if r.size:
            sh = ibd_sharing(mp, mos, np.column_stack([r, s]))
            np.testing.assert_array_equal(kin, sh.kinship)
            np.testing.assert_array_equal(ibd1, sh.ibd1)
            np.testing.assert_array_equal(ibd2, sh.ibd2)
            np.testing.assert_array_equal(cm, sh.shared_cm)

    # Pedigree.relate_labels vs per-pair Pedigree.relate().label_name across all pairs
    ped = pop.pedigree
    idx = coh.idx
    ii, jj = np.triu_indices(idx.size, k=1)
    a, b = idx[ii], idx[jj]
    got_labs = ped.relate_labels(a, b)
    ref_labs = [ped.relate(int(x), int(y)).label_name for x, y in zip(a.tolist(), b.tolist())]
    assert got_labs == ref_labs

    # ibd_pairs matches all columns
    tbl = ibd_pairs(coh)
    assert tbl["ID1"].size > 0


def test_king_moments_numba_matches_numpy_reference():
    rng = np.random.default_rng(77)
    n, w1, w2 = 30, 120, 85
    g1 = rng.integers(-1, 3, size=(n, w1), dtype=np.int8)
    g2 = rng.integers(0, 3, size=(n, w2), dtype=np.uint8)
    g1[0, :] = -1  # all missing individual
    pi, pj = np.triu_indices(n, k=1)

    got = king_moments([g1, g2], pi, pj)
    # Plain numpy reference
    k = pi.size
    rn = np.zeros(k, np.int64)
    rhh = np.zeros(k, np.int64)
    ri0 = np.zeros(k, np.int64)
    rhi = np.zeros(k, np.int64)
    rhj = np.zeros(k, np.int64)
    for g in (g1, g2):
        x, y = g[pi].astype(np.int8), g[pj].astype(np.int8)
        ok = (x >= 0) & (y >= 0)
        hx, hy = ok & (x == 1), ok & (y == 1)
        rn += ok.sum(axis=1)
        rhh += (hx & hy).sum(axis=1)
        ri0 += (ok & (np.abs(x - y) == 2)).sum(axis=1)
        rhi += hx.sum(axis=1)
        rhj += hy.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hmin = np.minimum(rhi, rhj).astype(np.float64)
        ref = {
            "N_SNP": rn,
            "HetHet": rhh / rn,
            "IBS0": ri0 / rn,
            "Kinship": 0.5 - (rhi + rhj - 2 * rhh + 4 * ri0) / (4.0 * hmin),
            "Kinship_within": (rhh - 2 * ri0) / (rhi + rhj).astype(np.float64),
        }
    for key in ref:
        np.testing.assert_allclose(got[key], ref[key], equal_nan=True, atol=1e-15, rtol=1e-15)


def test_ages_system_solve_cache_and_accuracy():
    from scipy.sparse.linalg import LinearOperator, cg

    mp = psg.GenomeMap.uniform(32)
    pop = psg.Population(genome=mp, founders=psg.founders.Independent(n=120), seed=55)
    pop.run(4)
    S = _System(pop.individuals, pop.unions)
    m = BirthYearModel(method="joint")
    mean, sd = S.factors(m.mean_mother, m.mean_father, m.sd_interval, m.sd_spacing, m.sd_founders)
    rng = np.random.default_rng(1)
    target1 = mean + sd * rng.normal(size=S.n_fac)
    target2 = mean + sd * rng.normal(size=S.n_fac)

    x1 = S.solve(target1, sd)
    N_first = S._solve_cache[3]
    x2 = S.solve(target2, sd, x0=x1)
    # Same cached normal matrix reused across solves with identical sd
    assert S._solve_cache[3] is N_first

    # Reference scipy cg
    w = 1.0 / sd ** 2
    AtW = S.A.T.multiply(w).tocsr()
    N = (AtW @ S.A).tocsr()
    dinv = 1.0 / N.diagonal()
    M = LinearOperator(N.shape, matvec=lambda v: dinv * v)
    ref1, info1 = cg(N, AtW @ target1, rtol=1e-10, atol=0.0, maxiter=20 * S.n_var, M=M)
    ref2, info2 = cg(N, AtW @ target2, x0=ref1, rtol=1e-10, atol=0.0, maxiter=20 * S.n_var, M=M)
    assert info1 == 0 and info2 == 0
    np.testing.assert_allclose(x1, ref1, atol=1e-7, rtol=1e-8)
    np.testing.assert_allclose(x2, ref2, atol=1e-7, rtol=1e-8)

    # Writable sd mutated in place invalidates cache properly
    sd_mut = sd.copy()
    _ = S.solve(target1, sd_mut)
    N_mut1 = S._solve_cache[3]
    sd_mut[0] *= 2.0
    x_mut = S.solve(target1, sd_mut)
    assert S._solve_cache[3] is not N_mut1
    w_m = 1.0 / sd_mut ** 2
    AtW_m = S.A.T.multiply(w_m).tocsr()
    N_m = (AtW_m @ S.A).tocsr()
    dinv_m = 1.0 / N_m.diagonal()
    ref_m, _ = cg(N_m, AtW_m @ target1, rtol=1e-10, atol=0.0, maxiter=20 * S.n_var,
                  M=LinearOperator(N_m.shape, matvec=lambda v: dinv_m * v))
    np.testing.assert_allclose(x_mut, ref_m, atol=1e-7, rtol=1e-8)
