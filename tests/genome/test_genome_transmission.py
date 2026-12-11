"""Transmission records and the recombination model (design section 4.4)."""

import numpy as np
import pytest
from helpers.genome_reference import ref_assemble, strand_at, strand_at_fast

from popstatgensim.genome import (
    GenomeMap,
    Transmission,
    UnlinkedTransmission,
    draw_transmission,
    draw_unlinked_transmission,
)
from popstatgensim.genome import kernels
from popstatgensim.genome import transmission as tmod

# z per comparison: a two-sided normal test at z = 6 fails with p ~ 2e-9, so even the tests
# making ~70 comparisons fail less than once in 10**6 runs
Z = 6.0


def _assemble(counts, u, bnd, chrom_ticks, start):
    counts = np.asarray(counts, dtype=np.int64)
    per = counts.sum(axis=1)
    u_off = np.concatenate([[0], np.cumsum(per)[:-1]]).astype(np.int64)
    ub = per + bnd.sum(axis=1)
    ub_off = np.concatenate([[0], np.cumsum(ub)[:-1]]).astype(np.int64)
    buf = np.empty(int(ub.sum()), dtype=np.uint32)
    st = np.array(start, dtype=np.uint8)
    n_out = np.empty(len(per), dtype=np.int64)
    kernels.assemble_switches(counts, np.asarray(u, dtype=np.float64), u_off,
                              np.asarray(bnd, dtype=np.uint8), chrom_ticks, st, ub_off, buf, n_out)
    lists = [buf[ub_off[g]:ub_off[g] + n_out[g]].tolist() for g in range(len(per))]
    return lists, st


def test_assemble_switches_handcrafted():
    chrom_ticks = np.array([0, 100, 150, 400], dtype=np.uint32)
    # gamete 0: a crossover at tick 0 (u = 0) folds into start; boundary at 100 cancels with a
    #   crossover drawn exactly at 100; two crossovers on chromosome 2 at the same tick cancel.
    # gamete 1: unsorted crossovers within a chromosome are sorted.
    counts = np.array([[1, 1, 2], [3, 0, 0]])
    u = np.array([0.0, 0.0, 0.5, 0.5, 0.9, 0.1, 0.5])
    bnd = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    lists, st = _assemble(counts, u, bnd, chrom_ticks, [0, 1])
    assert lists[0] == []
    assert st[0] == 1
    assert lists[1] == [10, 50, 90, 150]
    assert st[1] == 1
    ref_lists, ref_st = ref_assemble(counts, u, bnd, chrom_ticks, [0, 1])
    assert lists == ref_lists and np.array_equal(st, ref_st)


def test_assemble_switches_random_against_reference():
    rng = np.random.default_rng(3)
    chrom_ticks = np.array([0, 7, 9, 10, 30], dtype=np.uint32)   # tiny chromosomes: many ties
    counts = rng.poisson(1.5, size=(300, 4))
    u = rng.random(counts.sum())
    bnd = rng.integers(0, 2, size=(300, 3), dtype=np.uint8)
    start = rng.integers(0, 2, size=300, dtype=np.uint8)
    lists, st = _assemble(counts, u, bnd, chrom_ticks, start)
    ref_lists, ref_st = ref_assemble(counts, u, bnd, chrom_ticks, start)
    assert lists == ref_lists
    assert np.array_equal(st, ref_st)


def test_draw_is_valid_and_reproducible(monkeypatch):
    m = GenomeMap.uniform(100, n_chrom=4, morgans=2.0)
    t1 = draw_transmission(m, 1001, np.random.default_rng(7))
    t2 = draw_transmission(m, 1001, np.random.default_rng(7))
    assert t1 == t2
    assert t1.start.dtype == np.uint8 and t1.offsets.dtype == np.int64
    assert t1.switches.dtype == np.uint32
    assert t1.switches.max() < m.total_ticks and t1.switches.min() > 0
    # chunked drawing assembles a valid record (validated by the constructor)
    monkeypatch.setattr(tmod, "DRAW_CHUNK", 7)
    t3 = draw_transmission(m, 50, np.random.default_rng(1))
    assert t3.n_gametes == 50
    assert draw_transmission(m, 0, np.random.default_rng(1)).n_gametes == 0


def test_mean_switches_per_gamete():
    """E[switches] = map length + (C - 1)/2; within-chromosome crossovers ~ Poisson(length)."""
    m = GenomeMap.uniform(10, n_chrom=5, morgans=5.0)
    g = 200_000
    t = draw_transmission(m, g, np.random.default_rng(11))
    n = np.diff(t.offsets)
    expected = m.morgans + (m.n_chrom - 1) / 2
    var = m.morgans + (m.n_chrom - 1) / 4
    assert abs(n.mean() - expected) < Z * np.sqrt(var / g)
    # boundary switches: each boundary carries a switch with probability 1/2
    on_boundary = np.isin(t.switches, m.chrom_ticks[1:-1])
    frac = on_boundary.sum() / (g * (m.n_chrom - 1))
    assert abs(frac - 0.5) < Z * np.sqrt(0.25 / (g * (m.n_chrom - 1)))
    # within-chromosome crossovers per chromosome
    inner = t.switches[~on_boundary]
    per_chrom = np.bincount(np.searchsorted(m.chrom_ticks, inner, side="right") - 1,
                            minlength=m.n_chrom) / g
    assert np.all(np.abs(per_chrom - m.chrom_cm / 100) < Z * np.sqrt(m.chrom_cm / 100 / g))


def test_recombination_fraction_matches_haldane():
    d = np.array([0.0, 0.01, 0.05, 0.2, 0.5, 1.0, 2.5])          # Morgans from the first site
    m = GenomeMap.from_arrays(np.zeros(d.size, dtype=np.int32), np.arange(1, d.size + 1),
                              100 * d, chrom_cm=np.array([300.0]))
    g = 200_000
    t = draw_transmission(m, g, np.random.default_rng(12))
    st = strand_at_fast(t, m.ticks)
    rec = (st[:, 1:] != st[:, :1]).mean(axis=0)
    r = (1 - np.exp(-2 * d[1:])) / 2
    se = np.sqrt(np.maximum(r * (1 - r), 1e-12) / g)
    assert np.all(np.abs(rec - r) < Z * se + 1e-12)
    assert np.all(st[:, 0] == t.start)                  # site 0 is at tick 0


def test_independent_assortment_between_chromosomes():
    m = GenomeMap.uniform(4, n_chrom=4, morgans=0.4)
    g = 100_000
    t = draw_transmission(m, g, np.random.default_rng(13))
    st = strand_at_fast(t, m.ticks)
    rec = (st[:, 1:] != st[:, :-1]).mean(axis=0)
    assert np.all(np.abs(rec - 0.5) < Z * np.sqrt(0.25 / g))


def test_strand_helpers_agree():
    m = GenomeMap.uniform(50, n_chrom=3, morgans=3.0)
    t = draw_transmission(m, 40, np.random.default_rng(2))
    assert np.array_equal(strand_at(t, m.ticks), strand_at_fast(t, m.ticks))
    assert np.array_equal(t.strand(m.ticks), strand_at(t, m.ticks))


def test_take():
    m = GenomeMap.uniform(50, n_chrom=3, morgans=3.0)
    t = draw_transmission(m, 30, np.random.default_rng(4))
    rows = np.array([29, 0, 5, 5, 17])
    s = t.take(rows)
    assert np.array_equal(s.start, t.start[rows])
    for i, q in enumerate(rows):
        assert np.array_equal(s.switches[s.offsets[i]:s.offsets[i + 1]],
                              t.switches[t.offsets[q]:t.offsets[q + 1]])
    assert t.take(np.zeros(0, dtype=np.int64)).n_gametes == 0


@pytest.mark.parametrize("start, offsets, switches", [
    ([0], [0, 2], [5, 5]),            # not strictly increasing
    ([0], [0, 2], [7, 5]),
    ([0], [0, 1], [0]),               # a switch at tick 0
    ([2], [0, 0], []),                # bad start
    ([0, 1], [0, 1], [3]),            # offsets length
    ([0], [0, 1], [3, 4]),            # offsets end
])
def test_validation(start, offsets, switches):
    with pytest.raises((ValueError, TypeError)):
        Transmission(np.array(start), np.array(offsets), np.array(switches, dtype=np.int64))


def _verdict(start, offsets, switches):
    try:
        Transmission(start, offsets, switches)
    except ValueError as e:
        return str(e)
    return None


def test_compiled_check_matches_numpy_check():
    """The compiled check of the package's own dtypes gives the numpy check's verdict and
    message, on valid records and on records broken in each way (some in several)."""
    rng = np.random.default_rng(11)
    seen = set()
    for trial in range(400):
        g = int(rng.integers(0, 6))
        n = rng.integers(0, 4, size=g)
        off = np.zeros(g + 1, dtype=np.int64)
        np.cumsum(n, out=off[1:])
        sw = np.concatenate([np.sort(rng.choice(np.arange(1, 40), size=k, replace=False))
                             for k in n] or [np.zeros(0)]).astype(np.int64)
        st = rng.integers(0, 2, size=g)
        for _ in range(int(rng.integers(0, 3))):
            what = int(rng.integers(0, 4))
            if what == 0 and g > 1:              # offsets decrease (same end)
                q = int(rng.integers(1, g))
                off[q] = off[q + 1] + 1 if off[q + 1] + 1 <= off[-1] else off[q]
            elif what == 1 and g:
                st[int(rng.integers(0, g))] = 2
            elif what == 2 and sw.size:
                sw[int(rng.integers(0, sw.size))] = 0
            elif what == 3 and sw.size > 1:
                i = int(rng.integers(1, sw.size))
                sw[i] = sw[i - 1]
        fast = _verdict(st.astype(np.uint8), off, sw.astype(np.uint32))
        slow = _verdict(st.astype(np.int64), off, sw)
        assert fast == slow
        seen.add(fast)
    assert len(seen) == 5                         # valid, and each of the four messages


def test_equal_ticks_across_gametes_are_allowed():
    t = Transmission(np.array([0, 1]), np.array([0, 2, 3]), np.array([5, 9, 5]))
    assert t.n_gametes == 2 and np.array_equal(t.n_switches, [2, 1])


def test_unlinked_draw():
    t = draw_unlinked_transmission(13, 20_000, np.random.default_rng(5))
    assert isinstance(t, UnlinkedTransmission) and t.strand_bits.shape == (20_000, 2)
    assert np.all(t.strand_bits[:, -1] & 0x07 == 0)      # padding bits are zero
    st = t.strand(13)
    assert abs(st.mean() - 0.5) < Z * np.sqrt(0.25 / st.size)
    rec = (st[:, 1:] != st[:, :-1]).mean(axis=0)
    assert np.all(np.abs(rec - 0.5) < Z * np.sqrt(0.25 / 20_000))
    s = t.take(np.array([3, 1]))
    assert np.array_equal(s.strand_bits, t.strand_bits[[3, 1]])


@pytest.mark.parametrize("nu", [None, 3.0])
def test_draw_rows_is_the_full_draw_of_those_rows(nu):
    """`draw_transmission_rows` gives the full draw's records of the rows asked for, in any
    order, with repeats, across chunks, with and without crossover interference."""
    m = GenomeMap.human_like(3000).with_interference(nu)
    n = 3 * tmod.DRAW_CHUNK // 2 if nu is None else 5000
    full = draw_transmission(m, n, np.random.default_rng(4))
    rng = np.random.default_rng(0)
    for rows in (np.arange(n), rng.choice(n, 700), np.array([n - 1, 0, 5, 5]),
                 np.zeros(0, dtype=np.int64)):
        got = tmod.draw_transmission_rows(m, n, np.random.default_rng(4), rows)
        assert got == full.take(rows)
