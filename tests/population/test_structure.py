"""Tests of population/structure.py: deme layouts, migration matrices and the migration step."""

import json

import numpy as np
import pytest

from popstatgensim.core import SpecError, Streams
from popstatgensim.population import Structure


def test_panmictic_is_one_deme_without_migration():
    s = Structure.panmictic(100)
    assert s.sizes == (100,) and s.n_demes == 1 and s.n == 100
    assert np.array_equal(s.migration_matrix(), np.eye(1))
    birth = np.zeros(50, np.int32)
    assert np.array_equal(s.migrate(birth, np.random.default_rng(0)), birth)


def test_islands_matrix():
    s = Structure.islands(4, n=10, m=0.3)
    M = s.migration_matrix()
    assert s.sizes == (10, 10, 10, 10)
    assert np.allclose(np.diag(M), 0.7)
    off = M[~np.eye(4, dtype=bool)]
    assert np.allclose(off, 0.1)
    assert np.allclose(M.sum(1), 1)
    assert np.array_equal(Structure.islands(1, n=5, m=0.5).migration_matrix(), np.eye(1))


def test_grid_is_row_major_symmetric_and_doubly_stochastic():
    s = Structure.grid(3, 2, n=7, m=0.2)
    M = s.migration_matrix()
    assert s.n_demes == 6 and s.sizes == (7,) * 6
    assert np.allclose(M, M.T)
    assert np.allclose(M.sum(0), 1) and np.allclose(M.sum(1), 1)
    # coords: deme = iy * nx + ix
    assert np.array_equal(s.coords[4], [1.0, 1.0])
    # neighbors of deme 0 (corner) are 1 (right) and 3 (above), each m/4; it keeps 1 - m/2
    assert M[0, 1] == pytest.approx(0.05) and M[0, 3] == pytest.approx(0.05)
    assert M[0, 0] == pytest.approx(0.9)
    # interior-free 3x2 grid: deme 1 has 3 neighbors
    assert M[1, 1] == pytest.approx(1 - 0.15)
    assert M[0, 4] == 0.0


def test_grid_with_per_deme_sizes():
    s = Structure.grid(2, 2, n=[1, 2, 3, 4], m=0.1)
    assert s.sizes == (1, 2, 3, 4) and s.n == 10
    with pytest.raises(ValueError):
        Structure.grid(2, 2, n=[1, 2], m=0.1)


@pytest.mark.parametrize("bad", [
    dict(sizes=()),
    dict(sizes=(0, 0)),
    dict(sizes=(5, -1)),
    dict(sizes=(5, 5), migration=[[1.0, 0.0]]),
    dict(sizes=(5, 5), migration=[[0.5, 0.6], [0.0, 1.0]]),
    dict(sizes=(5, 5), migration=[[1.5, -0.5], [0.0, 1.0]]),
    dict(sizes=(5, 5), coords=[[0, 0]]),
    dict(sizes=(5, 5), names=("a", "a")),
    dict(sizes=(5, 5), names=("a",)),
])
def test_validation(bad):
    with pytest.raises(SpecError):
        Structure(**bad)


def test_round_trip_through_json():
    for s in (Structure.panmictic(10), Structure.islands(3, 5, 0.1),
              Structure.grid(2, 3, n=4, m=0.4).replace(names=tuple("abcdef"))):
        d = json.loads(json.dumps(s.to_dict()))
        assert Structure.from_dict(d) == s


def test_migration_frequencies_match_the_matrix():
    s = Structure.islands(3, n=100, m=0.3)
    birth = np.repeat(np.arange(3), 20_000).astype(np.int32)
    mating = s.migrate(birth, Streams(1).get("migration", 1))
    for k in range(3):
        freq = np.bincount(mating[birth == k], minlength=3) / 20_000
        # sd of a frequency near 0.15 with n = 20000 is 0.0025; 0.015 is 6 sd
        assert np.allclose(freq, s.migration_matrix()[k], atol=0.015)


def test_migration_is_reproducible_and_never_hits_zero_probability_demes():
    s = Structure(sizes=(5, 5, 5), migration=[[0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]])
    birth = np.tile(np.arange(3), 3000).astype(np.int32)
    a = s.migrate(birth, Streams(3).get("migration", 2))
    b = s.migrate(birth, Streams(3).get("migration", 2))
    assert np.array_equal(a, b)
    assert not np.any((birth == 0) & (a == 1))
    assert np.all(a[birth == 1] == 1)
    assert not np.any((birth == 2) & (a == 0))


def test_migrate_rejects_unknown_demes():
    s = Structure.islands(2, 5, 0.1)
    with pytest.raises(ValueError):
        s.migrate(np.array([0, 2]), np.random.default_rng(0))


def test_presets_name_demes_as_the_founder_generators():
    from popstatgensim import founders as F
    from popstatgensim.genome import GenomeMap

    assert Structure.panmictic(10).names == ("deme0",)
    assert Structure.islands(3, n=5, m=0.1).names == ("deme0", "deme1", "deme2")
    assert Structure.islands(1, n=5, m=0.0).names == ("deme0",)
    assert Structure.grid(3, 2, n=5, m=0.1).names == ("x0y0", "x1y0", "x2y0", "x0y1", "x1y1", "x2y1")
    assert Structure(sizes=(1, 2)).names is None
    assert Structure(sizes=(1, 2)).deme_names == ("deme0", "deme1")
    rng = np.random.default_rng(0)
    m = GenomeMap.uniform(20)
    assert tuple(F.Structured.grid(3, 2, n=2, fst_by_level=[0.01, 0.01]).generate(m, rng).deme_names) == \
        Structure.grid(3, 2, n=2, m=0.0).names
    assert tuple(F.Structured.islands(3, n=2, fst=0.1).generate(m, rng).deme_names) == \
        Structure.islands(3, n=2, m=0.0).names
    assert tuple(F.Independent(n=4).generate(m, rng).deme_names) == Structure.panmictic(4).names


def test_migrate_and_move_families_match_numpy_reference_bit_for_bit():
    from popstatgensim.population.structure import Dispersal

    # Migration with zero-probability entries and cached cum
    s = Structure(
        sizes=(10, 10, 10, 10),
        coords=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dispersal=Dispersal(stay=0.4, scale=0.8, long=0.1),
        family_moves=Dispersal(stay=0.5, scale=1.2, long=0.05),
    )
    rng_b = np.random.default_rng(17)
    birth = rng_b.integers(0, 4, size=500, dtype=np.int32)
    got_m = s.migrate(birth, np.random.default_rng(101))
    # Reference numpy searchsorted
    u_m = np.random.default_rng(101).random(birth.size)
    cum_m = np.cumsum(s.migration_matrix(), axis=1)
    cum_m[:, -1] = np.inf
    ref_m = np.empty(birth.size, dtype=np.int32)
    for k in np.unique(birth):
        sel = birth == k
        ref_m[sel] = np.searchsorted(cum_m[k], u_m[sel], side="right")
    np.testing.assert_array_equal(got_m, ref_m)
    assert "_migration_cum_cache" in s.__dict__

    # move_families with shuffled unions and twins
    union = rng_b.integers(0, 120, size=500, dtype=np.int64)
    # Place a few twin pairs within the same union
    co = np.full(500, -1, dtype=np.int64)
    for u_id in range(15):
        pos = np.flatnonzero(union == u_id)
        if pos.size >= 3:
            co[pos[1]] = pos[2]
            co[pos[2]] = pos[1]
    got_f = s.move_families(union, birth, co, np.random.default_rng(202))
    # Reference loop
    u_f = np.random.default_rng(202).random(birth.size)
    order = np.lexsort((np.arange(union.size), union))
    su = union[order]
    first = np.ones(su.size, bool)
    first[1:] = su[1:] != su[:-1]
    start = np.flatnonzero(first)
    rank = np.arange(su.size) - np.repeat(start, np.diff(np.append(start, su.size)))
    ref_f = birth.copy()
    pos_rank = np.empty_like(rank)
    pos_rank[order] = rank
    twin_follow = (co >= 0) & (pos_rank > np.where(co >= 0, pos_rank[np.maximum(co, 0)],
                                                   np.iinfo(np.int64).max))
    cum_f = np.cumsum(s._family_matrix(), axis=1)
    cum_f[:, -1] = np.inf
    for r in range(1, int(rank.max()) + 1):
        cur = order[rank == r]
        prev = order[np.flatnonzero(rank == r) - 1]
        src = ref_f[prev]
        new = src.copy()
        mv = ~twin_follow[cur]
        if (~mv).any():
            new[~mv] = ref_f[co[cur[~mv]]]
        for k in np.unique(src[mv]):
            sel = mv & (src == k)
            new[sel] = np.searchsorted(cum_f[k], u_f[cur[sel]], side="right")
        ref_f[cur] = new
    np.testing.assert_array_equal(got_f, ref_f)
    assert "_family_cum_cache" in s.__dict__


def test_founder_sex_and_coords_match_reference():
    import popstatgensim as psg
    from popstatgensim.founders.base import Founders
    from popstatgensim.genome.founders import FounderHaplotypes
    from popstatgensim.simulation.population import _half_male

    rng = np.random.default_rng(7)
    D, n = 25, 1000
    deme = rng.integers(0, D, size=n, dtype=np.int32)
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    x[deme == 3] = np.nan
    y[0] = np.inf
    mp = psg.GenomeMap.uniform(16)
    fh = FounderHaplotypes(np.zeros((2 * n, 16), dtype=np.uint8))
    f = Founders(fh, deme, tuple(f"d{k}" for k in range(D)), np.full(16, 0.5),
                 attrs={"x": x, "y": y})
    pop = psg.Population(genome=mp, founders=psg.founders.Independent(n=10), seed=5)
    pop._numbering = D
    pop._pending_map = True

    got_sex = pop._founder_sex(f)
    ref_sex = np.zeros(n, np.int8)
    for k in np.unique(deme):
        sel = np.flatnonzero(deme == k)
        ref_sex[sel] = _half_male(sel.size, pop.streams.get("sex", 0, int(k)))
    np.testing.assert_array_equal(got_sex, ref_sex)

    got_xy = pop._founder_coords(f)
    pts = np.column_stack([x, y])
    ref_xy = np.full((D, 2), np.nan)
    for k in range(D):
        sel = (deme == k) & np.all(np.isfinite(pts), axis=1)
        if sel.any():
            ref_xy[k] = pts[sel].mean(axis=0)
    np.testing.assert_allclose(got_xy, ref_xy, equal_nan=True, atol=1e-14)
