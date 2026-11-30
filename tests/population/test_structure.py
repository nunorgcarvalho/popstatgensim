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
    # neighbours of deme 0 (corner) are 1 (right) and 3 (above), each m/4; it keeps 1 - m/2
    assert M[0, 1] == pytest.approx(0.05) and M[0, 3] == pytest.approx(0.05)
    assert M[0, 0] == pytest.approx(0.9)
    # interior-free 3x2 grid: deme 1 has 3 neighbours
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
