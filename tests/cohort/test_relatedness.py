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
