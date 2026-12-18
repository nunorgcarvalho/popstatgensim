"""Region maps (`population.regions`): the shared interface for structured founders."""

import numpy as np
import pytest

from popstatgensim.population.regions import (
    cell_adjacency, gb_regions, partition_regions, regions_for_structure,
)
from popstatgensim.population.structure import Dispersal, Structure


def _grid(nx, ny, cell=20.0):
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    ix, iy = ix.ravel(), iy.ravel()
    return np.column_stack([cell * (ix + 0.5), cell * (iy + 0.5)])


def _connected(cells, nbrs):
    cells = set(cells.tolist())
    start = next(iter(cells))
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for b in nbrs[a].tolist():
            if b in cells and b not in seen:
                seen.add(b)
                stack.append(b)
    return seen == cells


def test_uniform_grid_splits_evenly():
    xy = _grid(8, 8)
    R = partition_regions(xy, np.ones(64), 4, cell=20.0, adjacency_radius=1)
    assert R.k == 4 and R.region.shape == (64,)
    assert np.array_equal(np.bincount(R.region), [16, 16, 16, 16])
    assert not R.isolate.any()
    nbrs = cell_adjacency(xy, 20.0, 1)
    for r in range(R.k):
        assert _connected(R.cells(r), nbrs)


def test_interface_invariants():
    xy = _grid(10, 6)
    rng = np.random.default_rng(1)
    w = rng.integers(1, 1000, 60).astype(float)
    R = partition_regions(xy, w, 5, cell=20.0)
    A = R.adjacency
    assert A.dtype == bool and (A == A.T).all() and not A.diagonal().any()
    assert np.isclose(R.population.sum(), w.sum())
    D = R.deme_map()
    assert D.shape == (5, 60)
    assert np.allclose(D.sum(axis=1), 1.0)
    assert ((D > 0).sum(axis=0) == 1).all()              # each cell in exactly one row
    assert np.array_equal(D.argmax(axis=0), R.region)
    with pytest.raises(ValueError):
        R.region[0] = 1                                   # read-only


def test_population_balance_with_uneven_density():
    xy = _grid(12, 12)
    w = np.exp(-((xy[:, 0] - 60) ** 2 + (xy[:, 1] - 180) ** 2) / 2e4) * 1e4 + 10
    R = partition_regions(xy, w, 6, cell=20.0)
    share = R.population / R.population.sum()
    assert np.abs(share - 1 / 6).max() < 0.25 / 6          # within a cell's weight


def test_isolates_are_own_regions():
    xy = _grid(6, 6)
    iso = {"corner": (xy[:, 0] < 40) & (xy[:, 1] < 40)}
    R = partition_regions(xy, np.ones(36), 3, cell=20.0, isolates=iso)
    assert R.k == 4 and R.names[-1] == "corner" and R.isolate.tolist() == [False] * 3 + [True]
    assert np.array_equal(R.cells(3), np.flatnonzero(iso["corner"]))
    assert R.adjacency[3].any()
    # an empty mask is dropped; overlapping masks are refused
    R2 = partition_regions(xy, np.ones(36), 3, cell=20.0, isolates={"none": np.zeros(36, bool)})
    assert R2.k == 3
    with pytest.raises(ValueError):
        partition_regions(xy, np.ones(36), 3, cell=20.0,
                          isolates={"a": iso["corner"], "b": iso["corner"]})


def test_disconnected_piece_joins_neighbor():
    # two blobs joined by a thin bridge: the staircase cut can strand a piece; every region
    # must end up connected
    a = _grid(5, 5)
    b = _grid(5, 5) + np.array([200.0, 0.0])
    bridge = np.array([[110.0, 10.0], [130.0, 10.0], [150.0, 10.0], [170.0, 10.0],
                       [190.0, 10.0]])
    xy = np.vstack([a, bridge, b])
    w = np.ones(len(xy))
    nbrs = cell_adjacency(xy, 20.0, 1)
    for k in (2, 3, 4, 5):
        R = partition_regions(xy, w, k, cell=20.0, adjacency_radius=1)
        for r in range(R.k):
            assert _connected(R.cells(r), nbrs)


@pytest.mark.parametrize("k", [4, 6, 8])
def test_gb_regions(k):
    R = gb_regions(k)
    assert R.n_cells == 789
    assert R.k == k + 2
    assert R.names[-2:] == ("orkney_shetland", "hebrides_northwest")
    assert R.isolate.sum() == 2
    main = R.population[~R.isolate]
    share = main / main.sum()
    assert np.abs(share * k - 1).max() < 0.2               # roughly equal population
    nbrs = cell_adjacency(R.coords, 20.0, 2)
    for r in np.flatnonzero(~R.isolate):                    # isolates are rule-defined islands
        assert _connected(R.cells(r), nbrs)
    # the isolates are small and border the northern mainland region only
    assert (R.population[R.isolate] < 2e5).all()
    R0 = gb_regions(k, isolates=False)
    assert R0.k == k and not R0.isolate.any()


def test_gb_regions_deterministic():
    assert np.array_equal(gb_regions(6).region, gb_regions(6).region)


def test_regions_for_structure():
    S = Structure.map(8, 6, [10] * 48, 20.0, Dispersal(stay=0.5, scale=20.0, long=0.0))
    R = regions_for_structure(S, 4)
    assert R.n_cells == S.n_demes and R.k == 4
    assert np.allclose(R.population, 120)


def test_bad_inputs():
    xy = _grid(3, 3)
    with pytest.raises(ValueError):
        partition_regions(xy, np.ones(9), 0, cell=20.0)
    with pytest.raises(ValueError):
        partition_regions(xy, np.ones(9), 10, cell=20.0)
    with pytest.raises(ValueError):
        partition_regions(xy, -np.ones(9), 2, cell=20.0)
