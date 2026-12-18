"""Relatedness evidence (cohort/relatedness.py): all-pairs exact IBD segments, IBD states,
pair summaries, KING moment statistics and true pair types."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import popstatgensim as psg
from popstatgensim.cohort import relatedness as R
from popstatgensim.population import relatives as REL


@pytest.fixture(scope="module")
def pop():
    p = psg.Population(genome=psg.GenomeMap.uniform(600, n_chrom=3, morgans=3.0),
                       founders=psg.founders.Independent(n=120), seed=4, storage="mosaic")
    p.run(4)
    return p


@pytest.fixture(scope="module")
def idx(pop):
    return pop.cohort(generations=[-2, -1]).idx


def test_all_pairs_segments_and_states_match_the_per_pair_reference(pop, idx):
    seg = R.ibd_segments_among(pop, idx, 0.0)
    st = R.ibd_states(pop, seg)
    s = R.pair_ibd_summary(pop, seg, st)
    allp = np.array(list(itertools.combinations(idx.tolist(), 2)))
    ref = pop.genome.ibd_sharing(allp[:, 0], allp[:, 1])
    sharing = ref.ibd1 + ref.ibd2 > 0
    # exactly the pairs that share anything, with the same IBD1 and IBD2 proportions
    got = set(zip(s.i.tolist(), s.j.tolist()))
    assert got == set(map(tuple, allp[sharing].tolist()))
    ref2 = pop.genome.ibd_sharing(s.i, s.j)
    np.testing.assert_allclose(s.ibd1, ref2.ibd1, atol=1e-12)
    np.testing.assert_allclose(s.ibd2, ref2.ibd2, atol=1e-12)
    # i comes first in cohort order; segments are sorted by pair, chromosome, start
    pos = {g: k for k, g in enumerate(idx.tolist())}
    assert all(pos[a] < pos[b] for a, b in zip(seg.i.tolist(), seg.j.tolist()))
    assert (seg.end_tick > seg.start_tick).all() and set(np.unique(st.state)) <= {1, 2}
    # a pair's merged haplotype segments cover exactly the store's founder pieces
    for q in range(0, s.n, max(1, s.n // 25)):
        a, b = s.i[q], s.j[q]
        pieces = pop.genome.ibd_segments(a, b)
        m = (seg.i == a) & (seg.j == b)
        assert seg.length_cm[m].sum() == pytest.approx(pieces.length_cm.sum())
        assert m.sum() <= pieces.n_segments
    # segments never cross a chromosome end
    bounds = np.asarray(pop.genome.map.chrom_ticks)
    assert (seg.start_tick >= bounds[seg.chrom]).all()
    assert (seg.end_tick <= bounds[seg.chrom + 1]).all()


def test_threshold_and_summary_counts(pop, idx):
    seg = R.ibd_segments_among(pop, idx, 5.0)
    assert seg.n and seg.length_cm.min() >= 5.0
    s = R.pair_ibd_summary(pop, seg)
    assert (s.ibd0 + s.ibd1 + s.ibd2 == pytest.approx(1.0))
    assert (s.n_seg_merged <= s.n_seg_ibd1 + s.n_seg_ibd2).all()
    assert (s.max_seg_cm >= 5.0).all()
    np.testing.assert_allclose(s.kinship, s.ibd1 / 4 + s.ibd2 / 2)
    assert s.len_ibd1_cm.sum() + 2 * 0 <= seg.length_cm.sum() + 1e-9


def test_pair_types_agree_with_the_relative_enumerators(pop, idx):
    ped = pop.pedigree
    cases = {"PO": REL.parent_offspring(ped, idx), "FS": REL.full_siblings(ped, idx),
             "GP": REL.grandparent_grandchild(ped, idx), "AV": REL.avuncular(ped, idx),
             "1C": REL.first_cousins(ped, idx)}
    for label, pairs in cases.items():
        if not pairs.size:
            continue
        tp = R.pair_types(ped, pairs[:, 0], pairs[:, 1])
        simple = (tp["code"] != "CX") & (tp["code"] != "DFC")
        assert simple.mean() > 0.5, label
        # in a small population a pair can also be closer relatives (siblings whose parents
        # are siblings too); the most recent common ancestors decide
        assert (tp["label"][simple] == label).mean() > 0.95, label
    po = cases["PO"]
    tp = R.pair_types(ped, po[:, 0], po[:, 1])          # (parent, child): parent's view
    ok = tp["code"] != "CX"
    assert set(tp["code"][ok]) == {"u0v1a1"} and (tp["degree"][ok] == 1).all()
    rev = R.pair_types(ped, po[:, 1], po[:, 0])
    assert set(rev["code"][rev["code"] != "CX"]) == {"u1v0a1"}
    av = cases["AV"]
    tp = R.pair_types(ped, av[:, 0], av[:, 1])          # (aunt or uncle, niece or nephew)
    ok = tp["code"] != "CX"
    assert set(tp["code"][ok]) == {"u1v2a2"} and (tp["degree"][ok] == 2).all()
    np.testing.assert_allclose(tp["kinship"][ok], ped.kinship(av[ok, 0], av[ok, 1]))
    # unrelated within a window: base generation just below the pair
    gen = np.asarray(ped.generation)
    fc = cases["1C"]
    g = int(gen[fc[:, 0]].max())
    fc = fc[gen[fc[:, 0]] == g]
    tp = R.pair_types(ped, fc[:, 0], fc[:, 1], base_generation=g - 1)
    assert set(tp["code"]) == {"UN"} and (tp["degree"] == -1).all()


def test_related_pairs_window(pop, idx):
    ped = pop.pedigree
    gen = np.asarray(ped.generation)
    base = int(gen[idx].min()) - 2
    rel = R.related_pairs(ped, idx, base)
    phi = ped.kinship(rel[:, 0], rel[:, 1], base)
    assert (phi > 0).all()
    fs = REL.full_siblings(ped, idx)
    got = {tuple(sorted(p)) for p in rel.tolist()}
    assert {tuple(sorted(p)) for p in fs.tolist()} <= got


def _king_reference(G, a, b):
    """Plain-loop KING moments for one pair of genotype rows (negative = missing)."""
    x, y = G[a], G[b]
    ok = (x >= 0) & (y >= 0)
    x, y = x[ok], y[ok]
    hh, i0 = np.sum((x == 1) & (y == 1)), np.sum(np.abs(x - y) == 2)
    hi, hj = np.sum(x == 1), np.sum(y == 1)
    return ok.sum(), hh / ok.sum(), i0 / ok.sum(), 0.5 - (hi + hj - 2 * hh + 4 * i0) / (
        4 * min(hi, hj))


def test_king_moments_match_a_reference_with_missing_calls():
    rng = np.random.default_rng(1)
    G = rng.integers(0, 3, size=(12, 700)).astype(np.int8)
    G[3] = G[2]                                         # a duplicate
    G[rng.random(G.shape) < 0.05] = -9
    pi, pj = np.array([0, 2, 5, 7]), np.array([1, 3, 6, 11])
    km = R.king_moments(iter([G[:, :300], G[:, 300:]]), pi, pj, max_cells=500)
    for q in range(pi.size):
        n, hh, i0, kin = _king_reference(G, pi[q], pj[q])
        assert km["N_SNP"][q] == n
        assert km["HetHet"][q] == pytest.approx(hh) and km["IBS0"][q] == pytest.approx(i0)
        assert km["Kinship"][q] == pytest.approx(kin)
    assert km["Kinship"][1] == pytest.approx(0.5) and km["IBS0"][1] == 0


def test_king_infer_type_rules():
    ibd1 = np.array([0.0, 1.0, 0.5, 0.5, 0.25, 0.12, 0.0, 0.3])
    ibd2 = np.array([1.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.3])
    assert R.king_infer_type(ibd1, ibd2).tolist() == [
        "Dup/MZ", "PO", "FS", "2nd", "3rd", "4th", "UN", "FS"]


def test_ticks_to_bp_interpolates_and_clamps(pop):
    mp = pop.genome.map
    c = np.array([0, 0, 1])
    sites = np.array([0, 5, mp.chrom_sites[1] + 3])
    got = R.ticks_to_bp(mp, c, np.asarray(mp.ticks, dtype=np.int64)[sites])
    np.testing.assert_array_equal(got, np.asarray(mp.pos_bp)[sites])
    assert R.ticks_to_bp(mp, [0], [0])[0] == mp.pos_bp[0]


def _lexsort_order(*keys):
    return np.lexsort(keys[::-1])


def test_packed_order_equals_lexsort_including_ties_and_fallback():
    rng = np.random.default_rng(0)
    for n, hi in [(1, 3), (50, 4), (5000, 7), (5000, 10**6)]:
        ks = [rng.integers(0, hi, n) for _ in range(4)]
        np.testing.assert_array_equal(R._packed_order(*ks), _lexsort_order(*ks))
    assert R._packed_order(np.zeros(0, np.int64)).size == 0
    # fields too wide to pack in 63 bits fall back to lexsort
    wide = [rng.integers(0, 2**40, 300) for _ in range(2)]
    wide[0][:150] = wide[0][150:]
    np.testing.assert_array_equal(R._packed_order(*wide), _lexsort_order(*wide))
    # negative values fall back too
    neg = [rng.integers(-3, 3, 400), rng.integers(0, 5, 400)]
    np.testing.assert_array_equal(R._packed_order(*neg), _lexsort_order(*neg))


def test_exact_ibd_output_identical_to_the_lexsort_implementation(pop, idx, monkeypatch):
    for sub, cm in [(idx, 0.0), (idx[::2], 2.0)]:
        new = R.ibd_segments_among(pop, sub, cm)
        new_st = R.ibd_states(pop, new)
        with monkeypatch.context() as mp:
            mp.setattr(R, "_packed_order", _lexsort_order)
            old = R.ibd_segments_among(pop, sub, cm)
            old_st = R.ibd_states(pop, old)
        assert new.n > 0
        for a, b in [(new, old), (new_st, old_st)]:
            for f in a.__dataclass_fields__:
                np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_ibd_segments_among_striped_matches_unstriped_and_edge_cases(pop, idx, monkeypatch):
    """Forced tiny-chunk individual striping produces bit-identical HaplotypeSegments."""
    import numba

    for min_cm in (0.0, 2.0, 5.0):
        ref = R.ibd_segments_among(pop, idx, min_cm=min_cm)
        striped = R.ibd_segments_among(pop, idx, min_cm=min_cm, max_chunk_overlaps=35)
        tiny = R.ibd_segments_among(pop, idx, min_cm=min_cm, max_chunk_overlaps=1)
        assert ref.n > 0
        for got in (striped, tiny):
            for f in ref.__dataclass_fields__:
                np.testing.assert_array_equal(getattr(got, f), getattr(ref, f))

    # Exercise the multi-thread stripe count+fill branch too (still respects NUMBA_NUM_THREADS)
    ref2 = R.ibd_segments_among(pop, idx[:40], min_cm=2.0)
    with monkeypatch.context() as mp:
        mp.setattr(numba, "get_num_threads", lambda: 2)
        par2 = R.ibd_segments_among(pop, idx[:40], min_cm=2.0, max_chunk_overlaps=35)
    for f in ref2.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(par2, f), getattr(ref2, f))

    # Exact boundary length: segment with length == min_cm is included
    all_seg = R.ibd_segments_among(pop, idx[:30], min_cm=0.0)
    cut = float(np.median(all_seg.length_cm))
    at_cut = R.ibd_segments_among(pop, idx[:30], min_cm=cut, max_chunk_overlaps=15)
    assert at_cut.n == int(np.sum(all_seg.length_cm >= cut))

    # Edge cases: empty, single individual, unrelated founders (0 segments)
    assert R.ibd_segments_among(pop, np.array([], dtype=np.int64), 0.0).n == 0
    assert R.ibd_segments_among(pop, idx[:1], 0.0).n == 0
    founders_idx = np.arange(20, dtype=np.int64)
    assert R.ibd_segments_among(pop, founders_idx, 0.0).n == 0


def test_ibd_band_kinship_exact_parity_and_inbreeding():
    """Fused one-pass ibd_band_kinship matches 2 * ibd_kinship, per-band segment sums,
    and ibd_segments_among in both float64 and float32, including inbred cohorts and
    forced tiny-chunk striping."""
    from popstatgensim.genome.ibd import ibd_kinship

    # Small inbred multi-generation population (autozygous F > 0) with 3 chromosomes
    mp = psg.GenomeMap.uniform(300, n_chrom=3, morgans=3.0)
    p = psg.Population(genome=mp, founders=psg.founders.Independent(n=18), seed=13,
                       storage="mosaic")
    p.run(6)
    idx = p.cohort(generations=[-2, -1]).idx
    mos = p.genome.mosaics(idx)
    edges = [2.0, 5.0, 15.0, 40.0]

    res64 = R.ibd_band_kinship(p, idx, edges, dtype=np.float64)
    res32 = R.ibd_band_kinship(p, idx, edges, dtype=np.float32)
    res_striped = R.ibd_band_kinship(p, idx, edges, dtype=np.float64, max_chunk_overlaps=25)
    res32_striped = R.ibd_band_kinship(p, idx, edges, dtype=np.float32, max_chunk_overlaps=25)

    # 1. K_all matches 2 * ibd_kinship exactly (including diagonal 1 + F_i > 1 for inbreds)
    k_ref = 2.0 * ibd_kinship(mp, mos, dense=True)
    assert np.any(np.diag(k_ref) > 1.0 + 1e-6)
    assert res64.K_all.dtype == np.float64
    assert res32.K_all.dtype == np.float32
    np.testing.assert_allclose(res64.K_all, k_ref, atol=1e-14)
    np.testing.assert_allclose(res32.K_all, k_ref, atol=1e-6)
    np.testing.assert_array_equal(res_striped.K_all, res64.K_all)
    np.testing.assert_array_equal(res32_striped.K_all, res32.K_all)

    # 2. Band keys and exact additivity: sum(bands) == offdiag(K_all)
    expected_keys = [(0.0, 2.0), (2.0, 5.0), (5.0, 15.0), (15.0, 40.0), (40.0, np.inf)]
    assert list(res64.bands.keys()) == expected_keys
    assert list(res32.bands.keys()) == expected_keys
    assert res64.edges == tuple(edges)
    assert res64.L_cm == pytest.approx(300.0)

    k_off = k_ref.copy()
    np.fill_diagonal(k_off, 0.0)
    sum64 = sum(res64.bands.values())
    sum32 = sum(b.astype(np.float64) for b in res32.bands.values())
    np.testing.assert_allclose(sum64, k_off, atol=1e-14)
    np.testing.assert_allclose(sum32, k_off, atol=1e-6)
    for bk in expected_keys:
        assert res64.bands[bk].dtype == np.float64
        assert res32.bands[bk].dtype == np.float32
        np.testing.assert_array_equal(np.diag(res64.bands[bk]), 0.0)
        np.testing.assert_array_equal(res64.bands[bk], res64.bands[bk].T)
        np.testing.assert_array_equal(res_striped.bands[bk], res64.bands[bk])
        np.testing.assert_array_equal(res32_striped.bands[bk], res32.bands[bk])
        np.testing.assert_allclose(res32.bands[bk], res64.bands[bk], atol=1e-6)

    # 3. Callable bands match manual band_matrices from ibd_segments_among
    seg_ref = R.ibd_segments_among(p, idx, min_cm=edges[0])
    pos = {int(g): k for k, g in enumerate(idx.tolist())}
    pi = np.array([pos[int(g)] for g in seg_ref.i], dtype=np.int64)
    pj = np.array([pos[int(g)] for g in seg_ref.j], dtype=np.int64)
    ln = seg_ref.length_cm
    n = idx.size
    for lo, hi in expected_keys[1:]:
        sel = (ln >= lo) & (ln < hi)
        K_man = np.zeros((n, n), dtype=np.float64)
        np.add.at(K_man, (pi[sel], pj[sel]), ln[sel] / (2.0 * res64.L_cm))
        K_man = K_man + K_man.T
        np.testing.assert_allclose(res64.bands[(lo, hi)], K_man, atol=1e-14)
    # Remainder band matches K_off - sum(callable bands)
    rem_ref = k_off - sum(res64.bands[bk] for bk in expected_keys[1:])
    np.testing.assert_allclose(res64.bands[(0.0, edges[0])], rem_ref, atol=1e-14)

    # 4. Returned segments are bit-identical to ibd_segments_among(min_cm=edges[0])
    assert res64.segments is not None
    for got_seg in (res64.segments, res32.segments, res_striped.segments):
        for f in seg_ref.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(got_seg, f), getattr(seg_ref, f))

    # 5. return_segments=False and custom min_cm
    no_seg = R.ibd_band_kinship(p, idx, edges, return_segments=False)
    assert no_seg.segments is None
    np.testing.assert_array_equal(no_seg.K_all, res64.K_all)
    seg_all = R.ibd_segments_among(p, idx, min_cm=0.0)
    res_min0 = R.ibd_band_kinship(p, idx, edges, min_cm=0.0)
    for f in seg_all.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(res_min0.segments, f), getattr(seg_all, f))

    # 6. Empty edges, single individual (inbred), empty cohort, unrelated founders
    res_empty_edges = R.ibd_band_kinship(p, idx, [])
    assert list(res_empty_edges.bands.keys()) == [(0.0, np.inf)]
    np.testing.assert_allclose(res_empty_edges.bands[(0.0, np.inf)], k_off, atol=1e-14)

    inbred_i = int(np.argmax(np.diag(k_ref)))
    res_one = R.ibd_band_kinship(p, idx[inbred_i:inbred_i + 1], edges)
    np.testing.assert_allclose(res_one.K_all, [[k_ref[inbred_i, inbred_i]]], atol=1e-15)
    assert res_one.segments.n == 0

    res_zero = R.ibd_band_kinship(p, np.array([], dtype=np.int64), edges)
    assert res_zero.K_all.shape == (0, 0) and res_zero.segments.n == 0

    f_idx = np.arange(10, dtype=np.int64)
    res_unrel = R.ibd_band_kinship(p, f_idx, edges)
    np.testing.assert_array_equal(res_unrel.K_all, np.eye(10))
    for b in res_unrel.bands.values():
        np.testing.assert_array_equal(b, 0.0)
    assert res_unrel.segments.n == 0

    # 7. Human-like multi-chrom map (verifies total_ticks vs L_cm agreement)
    gm_h = psg.GenomeMap.human_like(2000, n_chrom=4)
    p_h = psg.Population(genome=gm_h, founders=psg.founders.Independent(n=20), seed=5,
                         storage="mosaic")
    p_h.run(4)
    idx_h = p_h.cohort(generations=[-1]).idx
    res_h = R.ibd_band_kinship(p_h, idx_h, [2.0, 10.0, 50.0])
    k_h_ref = 2.0 * ibd_kinship(gm_h, p_h.genome.mosaics(idx_h), dense=True)
    np.testing.assert_allclose(res_h.K_all, k_h_ref, atol=1e-14)
    k_h_off = k_h_ref.copy()
    np.fill_diagonal(k_h_off, 0.0)
    np.testing.assert_allclose(sum(res_h.bands.values()), k_h_off, atol=1e-14)

    # 8. Validation errors
    with pytest.raises(ValueError, match="strictly positive"):
        R.ibd_band_kinship(p, idx, [0.0, 5.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        R.ibd_band_kinship(p, idx, [5.0, 5.0])
    with pytest.raises(ValueError, match="floating-point"):
        R.ibd_band_kinship(p, idx, edges, dtype=np.int32)


def test_few_generation_sparse_cohort_ukb_like_parity(monkeypatch):
    """Few-generation, coarse-mosaic, sparse cohort (ukb_like regime): verifies chunked CSR,
    L2-tiled dense float32, chrom/stripe-streamed segments, and fused ibd_band_kinship(float32)."""
    from popstatgensim.genome import ibd as ibd_mod

    mp = psg.GenomeMap.human_like(1200, n_chrom=6)
    p = psg.Population(
        genome=mp,
        founders=psg.founders.Independent(n=3000),
        mating=psg.Mating(offspring=psg.Offspring.equal()),
        seed=29,
        storage="mosaic",
    )
    p.run(6)
    sl = p.genome.generation_slices[6]
    rng = np.random.default_rng(31)
    idx = np.sort(rng.choice(np.arange(sl.start, sl.stop, dtype=np.int64), size=200, replace=False))
    mos = p.genome.mosaics(idx)

    # Confirm genuinely sparse relatedness
    phi_direct = ibd_mod.ibd_kinship(mp, mos)
    assert phi_direct.nnz < 0.25 * idx.size * idx.size

    # Forced chunked CSR + forced L2-tiled dense float32
    with monkeypatch.context() as m:
        m.setattr(ibd_mod, "_DIRECT_CSR_MAX_N", 0)
        m.setattr(ibd_mod, "_DIRECT_CSR_OVERFLOW_MAX_N", 0)
        phi_chunked = ibd_mod.ibd_kinship(mp, mos, chunk_overlaps=2000)
        m.setattr(ibd_mod, "_TILE_BLOCK_SIZE", 64)
        m.setattr(ibd_mod, "_DIRECT_DENSE_F64_MAX_N", 0)
        phi_d32 = ibd_mod.ibd_kinship(mp, mos, dense=True, dtype=np.float32)

    assert phi_chunked.nnz == phi_direct.nnz
    np.testing.assert_allclose(phi_chunked.toarray(), phi_direct.toarray(), atol=1e-15)
    np.testing.assert_allclose(phi_d32, phi_direct.toarray(), atol=1e-6)

    # Fused ibd_band_kinship(float32) vs 2 * phi_d32 and ibd_segments_among
    edges = [2.0, 5.0, 13.0, 35.0, 100.0]
    res = R.ibd_band_kinship(p, idx, edges, dtype=np.float32)
    seg = R.ibd_segments_among(p, idx, min_cm=2.0)
    assert res.K_all.dtype == np.float32
    np.testing.assert_allclose(res.K_all, 2.0 * phi_d32, atol=1e-6)
    k_off = res.K_all.copy()
    np.fill_diagonal(k_off, 0.0)
    b_sum = sum(v.astype(np.float64) for v in res.bands.values())
    np.testing.assert_allclose(b_sum, k_off.astype(np.float64), atol=1e-6)
    for f in seg.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(res.segments, f), getattr(seg, f))
