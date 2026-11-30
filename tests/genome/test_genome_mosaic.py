"""Mosaics and compose (design section 4.5)."""

import numpy as np
import pytest
from helpers.genome_reference import (
    lists_to_arrays,
    mosaic_lists,
    random_minimal_mosaic,
    ref_compose,
    ref_decode,
    ref_mark,
)

from popstatgensim.genome import GenomeMap, Mosaic, Transmission, compose, draw_transmission
from popstatgensim.genome import kernels
from popstatgensim.genome.store import _tick_index


def _switch_lists(t):
    return [t.switches[t.offsets[q]:t.offsets[q + 1]].tolist() for q in range(t.n_gametes)]


def test_identity_and_take():
    m = Mosaic.identity(6)
    assert m.n_haps == 6 and m.n_segments == 6
    m.validate()
    s = m.take(np.array([5, 0, 0]))
    assert np.array_equal(s.founder, [5, 0, 0]) and np.array_equal(s.offsets, [0, 1, 2, 3])
    for a in (m.offsets, m.left, m.founder):
        assert not a.flags.writeable


def test_compose_handcrafted():
    # parent 0: hap0 = founder 0 on [0, 50), founder 1 on [50, inf); hap1 = founder 2 everywhere
    parents = Mosaic(np.array([0, 2, 3]), np.array([0, 50, 0]), np.array([0, 1, 2]))
    t = Transmission(np.array([0, 1, 0]), np.array([0, 2, 3, 4]), np.array([30, 60, 40, 50]))
    out = compose(parents, np.array([0, 0, 0]), t)
    # gamete 0: hap0 on [0,30) -> f0; hap1 on [30,60) -> f2; hap0 on [60, inf) -> f1
    # gamete 1: hap1 on [0,40) -> f2; hap0 on [40, inf) -> f0 then f1 at 50
    # gamete 2: hap0 on [0,50) -> f0; hap1 from 50 -> f2
    assert mosaic_lists(out) == [([0, 30, 60], [0, 2, 1]), ([0, 40, 50], [2, 0, 1]),
                                 ([0, 50], [0, 2])]
    out.validate()


def test_compose_merges_equal_founders():
    # both haplotypes of the parent copy founder 3 around the switch: the segments merge
    parents = Mosaic(np.array([0, 2, 4]), np.array([0, 10, 0, 5]), np.array([1, 3, 2, 3]))
    t = Transmission(np.array([0]), np.array([0, 1]), np.array([20]))
    out = compose(parents, np.array([0]), t)
    assert mosaic_lists(out) == [([0, 10], [1, 3])]


@pytest.mark.parametrize("seed", range(5))
def test_compose_against_reference(seed):
    rng = np.random.default_rng(seed)
    total = 200
    n_par = 15
    lists = random_minimal_mosaic(rng, 2 * n_par, n_founders=4, total_ticks=total,
                                  mean_segments=5.0)
    parents = Mosaic(*lists_to_arrays(lists))
    g = 120
    sw_lists, starts = [], rng.integers(0, 2, size=g)
    for _ in range(g):
        sw_lists.append(sorted(set(rng.integers(1, total, size=rng.poisson(3)).tolist())))
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in sw_lists])])
    t = Transmission(starts, offsets, np.array([x for s in sw_lists for x in s], dtype=np.uint32))
    pog = rng.integers(0, n_par, size=g)
    out = compose(parents, pog, t)
    assert mosaic_lists(out) == ref_compose(lists, pog, starts, sw_lists)
    out.validate(total)


def test_mosaic_minimality_over_generations():
    m = GenomeMap.uniform(100, n_chrom=4, morgans=4.0)
    rng = np.random.default_rng(9)
    mos = Mosaic.identity(40)
    for _ in range(6):
        n = 20
        pog = rng.integers(0, mos.n_haps // 2, size=2 * n)
        t = draw_transmission(m, 2 * n, rng)
        new = compose(mos, pog, t)
        new.validate(m.total_ticks)
        assert np.all(new.left[new.offsets[:-1]] == 0)
        mos = new


def test_validate_rejects_bad_mosaics():
    with pytest.raises(ValueError):
        Mosaic(np.array([0, 1]), np.array([5]), np.array([0])).validate()
    with pytest.raises(ValueError):
        Mosaic(np.array([0, 2]), np.array([0, 5]), np.array([1, 1])).validate()
    with pytest.raises(ValueError):
        Mosaic(np.array([0, 2]), np.array([0, 0]), np.array([1, 2])).validate()
    with pytest.raises(ValueError):
        Mosaic(np.array([0, 0, 1]), np.array([0]), np.array([1]))


def test_compose_checks_inputs():
    parents = Mosaic.identity(4)
    t = Transmission(np.array([0, 0]), np.array([0, 0, 0]), np.zeros(0, dtype=np.uint32))
    with pytest.raises(IndexError):
        compose(parents, np.array([0, 2]), t)
    with pytest.raises(ValueError):
        compose(parents, np.array([0]), t)
    with pytest.raises(ValueError):
        compose(Mosaic.identity(3), np.array([0, 0]), t)


def test_decode_kernels_against_reference():
    rng = np.random.default_rng(21)
    k, total = 6, 300
    lists = random_minimal_mosaic(rng, 10, n_founders=k, total_ticks=total, mean_segments=6.0)
    mos = Mosaic(*lists_to_arrays(lists))
    ticks = np.sort(rng.integers(0, total, size=40)).astype(np.uint32)
    ticks[5:8] = ticks[5]                                    # sites sharing a tick
    fa = rng.integers(0, 2, size=(k, 40), dtype=np.uint8)
    ref = ref_decode(mos, ticks, fa)
    hap_rows = np.arange(10, dtype=np.int64).reshape(5, 2)
    out_rows = np.array([4, 2, 0, 1, 3], dtype=np.int64)
    ident = np.arange(k, dtype=np.int32)
    tix, tsh = _tick_index(ticks)
    out = np.empty((5, 2, 40), dtype=np.uint8)
    kernels.decode_haplotypes(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks, tix,
                              tsh, fa, 0, ident, out, 0)
    assert np.array_equal(out[out_rows], ref.reshape(5, 2, 40))
    dos = np.empty((5, 40), dtype=np.uint8)
    kernels.decode_dosage(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks, tix,
                          tsh, fa, 0, ident, dos, 0)
    assert np.array_equal(dos[out_rows], ref.reshape(5, 2, 40).sum(axis=1))
    # column offsets into a wider founder array and a wider output
    wide_f = np.zeros((k, 47), dtype=np.uint8)
    wide_f[:, 3:43] = fa
    wide_out = np.full((5, 2, 52), 9, dtype=np.uint8)
    kernels.decode_haplotypes(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks,
                              tix, tsh, wide_f, 3, ident, wide_out, 12)
    assert np.array_equal(wide_out[:, :, 12:], out) and np.all(wide_out[:, :, :12] == 9)
    wide_dos = np.full((5, 45), 9, dtype=np.uint8)
    kernels.decode_dosage(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks,
                          tix, tsh, wide_f, 3, ident, wide_dos, 5)
    assert np.array_equal(wide_dos[:, 5:], dos) and np.all(wide_dos[:, :5] == 9)
    org = np.empty((5, 2, 40), dtype=np.int32)
    kernels.decode_origin(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks, tix,
                          tsh, org)
    for h, (left, founder) in enumerate(lists):
        idx = np.searchsorted(left, ticks.astype(np.int64), side="right") - 1
        assert np.array_equal(org[out_rows[h // 2], h % 2], np.array(founder)[idx])
    # a permuted founder block through row_of
    perm = rng.permutation(k)
    row_of = np.empty(k, dtype=np.int32)
    row_of[perm] = np.arange(k, dtype=np.int32)
    out2 = np.empty_like(out)
    kernels.decode_haplotypes(mos.offsets, mos.left, mos.founder, hap_rows, out_rows, ticks,
                              tix, tsh, fa[perm], 0, row_of, out2, 0)
    assert np.array_equal(out2, out)


def test_mark_founders_against_reference():
    rng = np.random.default_rng(22)
    lists = random_minimal_mosaic(rng, 12, n_founders=30, total_ticks=1000, mean_segments=4.0)
    mos = Mosaic(*lists_to_arrays(lists))
    hap_rows = np.arange(12, dtype=np.int64).reshape(6, 2)[[0, 3, 5]]
    for t_lo, t_hi in [(0, 0), (0, 999), (100, 400), (500, 500), (998, 999)]:
        mark = np.zeros(30, dtype=np.uint8)
        kernels.mark_founders(mos.offsets, mos.left, mos.founder, hap_rows, t_lo, t_hi, mark)
        assert np.array_equal(np.flatnonzero(mark), ref_mark(mos, hap_rows, t_lo, t_hi, 30))


def test_csr_take_against_numpy():
    rng = np.random.default_rng(23)
    lengths = rng.integers(0, 5, size=20)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    values = rng.integers(0, 100, size=offsets[-1]).astype(np.uint32)
    rows = rng.integers(0, 20, size=15).astype(np.int64)
    new_off = np.concatenate([[0], np.cumsum(lengths[rows])]).astype(np.int64)
    out = np.empty(new_off[-1], dtype=np.uint32)
    kernels.csr_take(offsets, values, rows, new_off, out)
    ref = np.concatenate([values[offsets[r]:offsets[r + 1]] for r in rows])
    assert np.array_equal(out, ref)


@pytest.mark.parametrize("seed", range(4))
def test_tick_index_lower_bound(seed):
    rng = np.random.default_rng(seed)
    w = int(rng.integers(1, 60))
    # clustered ticks with ties: buckets of very uneven occupancy
    ticks = np.sort(np.concatenate([rng.integers(0, 50, size=w),
                                    rng.integers(10**6, 10**6 + 9, size=w),
                                    rng.integers(0, 2**31, size=w)])).astype(np.uint32)
    table, shift = _tick_index(ticks)
    probes = np.concatenate([ticks.astype(np.int64), ticks.astype(np.int64) + 1,
                             ticks.astype(np.int64) - 1, [0, 2**32 - 1],
                             rng.integers(0, 2**32, size=50)])
    for x in probes:
        assert kernels._tick_lower_bound(ticks, table, shift, int(x)) == \
            np.searchsorted(ticks, x, side="left")


@pytest.mark.parametrize("packed", [False, True])
def test_decode_mosaic_against_reference(packed):
    from popstatgensim.genome import FounderHaplotypes, decode_mosaic
    rng = np.random.default_rng(31)
    map = GenomeMap.uniform(90, n_chrom=3, morgans=3.0)
    panel = rng.integers(0, 2, size=(7, 90), dtype=np.uint8)
    fh = FounderHaplotypes(panel, packed=packed)
    lists = random_minimal_mosaic(rng, 5, n_founders=7, total_ticks=map.total_ticks,
                                  mean_segments=6.0)
    mos = Mosaic(*lists_to_arrays(lists))
    for sites in (None, slice(10, 70), np.array([0, 3, 3, 40, 89])):
        idx = np.arange(90)[sites] if not isinstance(sites, np.ndarray) else sites
        idx = np.arange(90) if sites is None else idx
        got = decode_mosaic(map, fh, mos, sites, founder_block_bytes=7 * 8)
        assert got.shape == (5, idx.size)
        assert np.array_equal(got, ref_decode(mos, map.ticks[idx], panel[:, idx]))
    with pytest.raises(ValueError):
        decode_mosaic(map, FounderHaplotypes(panel[:3]), mos)
