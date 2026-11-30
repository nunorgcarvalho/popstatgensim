"""GenomeMap and the tick axis (design section 4.2)."""

import numpy as np
import pytest

from popstatgensim.genome import GenomeMap


def test_uniform_layout_and_dtypes():
    m = GenomeMap.uniform(10, n_chrom=3, morgans=1.5, bp_per_cm=1e5)
    assert m.n_sites == 10 and m.n_chrom == 3
    assert m.chrom.dtype == np.int32 and m.pos_bp.dtype == np.int64
    assert m.pos_cm.dtype == np.float64 and m.chrom_cm.dtype == np.float64
    assert m.ticks.dtype == np.uint32 and m.chrom_ticks.dtype == np.uint32
    assert np.array_equal(np.bincount(m.chrom), [4, 3, 3])
    assert np.allclose(m.chrom_cm, 50.0)
    assert m.morgans == pytest.approx(1.5)
    # evenly spaced at (k + 1/2) L / n_c
    assert np.allclose(m.pos_cm[:4], (np.arange(4) + 0.5) * 50.0 / 4)
    for a in (m.chrom, m.pos_bp, m.pos_cm, m.chrom_cm, m.ticks, m.chrom_ticks):
        assert a.flags.c_contiguous and not a.flags.writeable


def test_tick_axis_formula():
    m = GenomeMap.uniform(40, n_chrom=4, morgans=40.0)
    tpm = min(np.floor(2**31 / 40.0), 2**26)
    assert m.ticks_per_morgan == tpm
    widths = np.rint(m.chrom_cm / 100 * tpm).astype(np.int64)
    assert np.array_equal(m.chrom_ticks, np.concatenate([[0], np.cumsum(widths)]))
    expect = (m.chrom_ticks[m.chrom].astype(np.int64)
              + np.rint(m.pos_cm / 100 * tpm).astype(np.int64))
    assert np.array_equal(m.ticks.astype(np.int64), expect)
    assert m.chrom_ticks[-1] <= 2**31 + m.n_chrom
    # short maps are capped at 2**26 ticks per Morgan
    assert GenomeMap.uniform(5, morgans=0.01).ticks_per_morgan == 2**26


def test_ticks_sorted_and_inside_chromosomes():
    m = GenomeMap.human_like(5000)
    assert np.all(np.diff(m.ticks.astype(np.int64)) >= 0)
    lo = m.chrom_ticks[m.chrom]
    hi = m.chrom_ticks[m.chrom + 1]
    assert np.all((m.ticks >= lo) & (m.ticks < hi))


def test_sites_sharing_a_tick_and_clipping():
    chrom = np.array([0, 0, 0, 1, 1, 2])
    pos_bp = np.array([1, 2, 3, 1, 2, 1])
    pos_cm = np.array([0.0, 5.0, 5.0, 10.0, 10.0, 0.0])
    m = GenomeMap.from_arrays(chrom, pos_bp, pos_cm)
    # chrom_cm inferred from the last positions; chromosome 2 has length 0 but one tick
    assert np.allclose(m.chrom_cm, [5.0, 10.0, 0.0])
    assert m.ticks[1] == m.ticks[2] and m.ticks[3] == m.ticks[4]
    assert m.ticks[0] == 0
    # a site at the very end of its chromosome is clipped to the last tick
    assert m.ticks[2] == m.chrom_ticks[1] - 1
    assert m.chrom_ticks[3] - m.chrom_ticks[2] == 1
    assert m.ticks[5] == m.chrom_ticks[2]
    assert np.array_equal(m.chrom_sites, [0, 3, 5, 6])


def test_subset_keeps_the_tick_axis():
    m = GenomeMap.human_like(2000, n_chrom=5)
    sites = np.array([0, 7, 400, 401, 1999])
    s = m.subset(sites)
    assert np.array_equal(s.ticks, m.ticks[sites])
    assert np.array_equal(s.chrom_ticks, m.chrom_ticks)
    assert s.ticks_per_morgan == m.ticks_per_morgan
    assert np.array_equal(m.subset(slice(10, 20)).ticks, m.ticks[10:20])
    with pytest.raises(ValueError):
        m.subset(np.array([5, 3]))


def test_human_like():
    m = GenomeMap.human_like(10_000)
    assert m.n_chrom == 22 and m.n_sites == 10_000
    assert m.morgans == pytest.approx(35.6)
    counts = np.bincount(m.chrom)
    assert counts[0] > counts[21] > 0
    small = GenomeMap.human_like(1000, n_chrom=2)
    assert np.allclose(small.chrom_cm, m.chrom_cm[:2])
    with pytest.raises(ValueError):
        GenomeMap.human_like(100, n_chrom=23)


def test_unlinked():
    m = GenomeMap.unlinked_sites(17)
    assert m.unlinked and m.morgans == 0.0 and m.n_sites == 17
    assert m.ticks.shape == (17,)


def test_equality_and_frozen():
    a = GenomeMap.uniform(20, n_chrom=2)
    b = GenomeMap.uniform(20, n_chrom=2)
    assert a == b and a != GenomeMap.uniform(20, n_chrom=1)
    with pytest.raises(Exception):
        a.unlinked = True


@pytest.mark.parametrize("kwargs, err", [
    (dict(chrom=[0, 1, 0], pos_bp=[1, 1, 2], pos_cm=[0, 0, 0], chrom_cm=[1, 1]), ValueError),
    (dict(chrom=[0, 0], pos_bp=[5, 5], pos_cm=[0, 1], chrom_cm=[1]), ValueError),
    (dict(chrom=[0, 0], pos_bp=[1, 2], pos_cm=[1, 0.5], chrom_cm=[1]), ValueError),
    (dict(chrom=[0, 0], pos_bp=[1, 2], pos_cm=[0, 2], chrom_cm=[1]), ValueError),
    (dict(chrom=[0, 2], pos_bp=[1, 2], pos_cm=[0, 0], chrom_cm=[1, 1]), ValueError),
    (dict(chrom=[0], pos_bp=[1], pos_cm=[np.nan], chrom_cm=[1]), ValueError),
    (dict(chrom=[0.0], pos_bp=[1], pos_cm=[0], chrom_cm=[1]), TypeError),
])
def test_validation(kwargs, err):
    with pytest.raises(err):
        GenomeMap(**{k: np.asarray(v) for k, v in kwargs.items()})


def test_inputs_not_mutated():
    chrom = np.zeros(3, dtype=np.int64)
    pos_bp = np.array([1, 2, 3])
    pos_cm = np.array([0.0, 0.5, 1.0])
    GenomeMap(chrom, pos_bp, pos_cm, np.array([1.0]))
    assert chrom.flags.writeable and pos_cm.flags.writeable


def test_to_dict_round_trip():
    import json

    maps = [GenomeMap.uniform(50, n_chrom=3, morgans=1.5, bp_per_cm=1e5),
            GenomeMap.human_like(300, n_chrom=5), GenomeMap.unlinked_sites(40),
            GenomeMap.uniform(50).subset(np.array([1, 4, 9])),
            GenomeMap.from_arrays(np.array([0, 0, 1]), np.array([1, 5, 2]), np.array([0.0, 1.0, 0.5]))]
    kinds = ["uniform", "human_like", "unlinked_sites", "arrays", "arrays"]
    for m, kind in zip(maps, kinds):
        d = json.loads(json.dumps(m.to_dict()))
        assert d["kind"] == kind
        back = GenomeMap.from_dict(d)
        assert back == m and np.array_equal(back.ticks, m.ticks)
    assert len(json.dumps(GenomeMap.human_like(100_000).to_dict())) < 100
    with pytest.raises(ValueError, match="unknown GenomeMap kind"):
        GenomeMap.from_dict({"kind": "sphere"})
