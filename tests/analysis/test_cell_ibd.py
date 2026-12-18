"""Cell-level IBD statistics (the simulated side of the 20 km real targets)."""
import numpy as np
import pytest

from popstatgensim.analysis import cell_ibd as CI


def toy_grid():
    ix = np.array([0, 1, 2, 0, 5])
    iy = np.array([0, 0, 0, 1, 7])
    cell = 20.0
    centers = np.column_stack([cell * (ix + 0.5), cell * (iy + 0.5)])
    return CI.CellGrid("toy", cell, (0.0, 0.0), 6, 8, ix, iy, centers, np.ones(5, int))


def test_real_grid_cells_round_trip():
    g = CI.cell_grid("gb_1975_20km")
    assert g.n_cells == 789
    assert np.array_equal(CI.cells_of(g.centers[:, 0], g.centers[:, 1], g), np.arange(789))
    assert CI.cells_of([-5.0], [10.0], g)[0] == -1
    db = g.distance_bins()
    assert db[0, 0] == 0 and (np.diag(db) == 0).all()


def test_statistics_match_brute_force():
    rng = np.random.default_rng(4)
    g = toy_grid()
    n_all = 1000
    idx = np.sort(rng.choice(n_all, 80, replace=False))
    cell = rng.integers(-1, 5, idx.size)
    m = 3000
    a, b = rng.choice(idx, m), rng.choice(idx, m)
    keep = a != b
    a, b = a[keep], b[keep]
    L = rng.uniform(2, 15, a.size)
    bands = [(2, 6), (6, np.inf)]
    drop = np.unique(np.minimum(a[:20], b[:20]) * n_all + np.maximum(a[:20], b[:20]))
    seg, pairs = CI.cell_pair_counts(a, b, L, idx, cell, 5, bands, n_all=n_all, drop=drop)
    out = CI.cell_statistics(seg, pairs, g, ["2-6", "6+"], min_n=5)

    # brute force over people
    pos = {int(v): k for k, v in enumerate(idx)}
    dset = set(drop.tolist())
    d = np.hypot(*(g.centers[:, None, :] - g.centers[None, :, :]).transpose(2, 0, 1))
    P_same = P_betw = 0
    P_near = 0                                   # (0, 20] km
    for i in range(idx.size):
        for j in range(i + 1, idx.size):
            ci, cj = cell[i], cell[j]
            if ci < 0 or cj < 0 or idx[i] * n_all + idx[j] in dset:
                continue
            if ci == cj:
                P_same += 1
            else:
                P_betw += 1
                P_near += d[ci, cj] <= 20 + 1e-9
    for k, (lo, hi) in enumerate(bands):
        S_same = S_betw = S_near = 0
        for x, y, l in zip(a, b, L):
            key = min(x, y) * n_all + max(x, y)
            cx, cy = cell[pos[int(x)]], cell[pos[int(y)]]
            if key in dset or cx < 0 or cy < 0 or not (lo <= l < hi):
                continue
            if cx == cy:
                S_same += 1
            else:
                S_betw += 1
                S_near += d[cx, cy] <= 20 + 1e-9
        rec = out["bands"][["2-6", "6+"][k]]
        assert rec["same_over_between"] == pytest.approx((S_same / P_same) / (S_betw / P_betw))
        assert rec["distance"]["0-20"]["rel_to_between"] == pytest.approx(
            (S_near / P_near) / (S_betw / P_betw))
    assert out["pairs_same_cell"] == P_same
    assert out["pairs_between_cells"] == P_betw
    assert out["bands"]["2-6"]["cell_self"]


def test_cell_order_matches_structure_map_demes():
    """The region map's cells (Part B) are `Structure.map(..., drop_empty=True)`'s demes on the
    full grid; `cell_grid` must list the same cells in the same order."""
    from popstatgensim.population.maps import population_grid
    from popstatgensim.population.structure import Dispersal, Structure

    g = population_grid("gb_1975_20km")
    S = Structure.map(g.nx, g.ny, g.population.ravel(), g.cell,
                      Dispersal(stay=0.85, scale=25.4, long=0.08), origin=g.origin, drop_empty=True)
    cg = CI.cell_grid("gb_1975_20km")
    assert S.n_demes == cg.n_cells
    assert np.allclose(np.asarray(S.coords), cg.centers)
