"""Shipped population grids (`population.maps`)."""

from __future__ import annotations

import numpy as np
import pytest

from popstatgensim.population.maps import POPULATION_GRIDS, population_grid


def test_gb_grid_loads_with_provenance():
    g = population_grid("gb_1975_20km")
    assert (g.nx, g.ny, g.cell, g.origin) == (33, 61, 20.0, (0.0, 0.0))
    assert 54e6 < g.total < 56e6                      # Great Britain, 1975
    assert (g.population > 0).sum() == 789
    meta = g.provenance
    for k in ("source", "license", "year", "derivation", "sha256", "url"):
        assert meta[k]
    assert "CC BY 4.0" in meta["license"]
    # London is the densest place; nothing in Northern Ireland (west of Kintyre at its latitude)
    iy, ix = np.unravel_index(np.argmax(g.population), g.population.shape)
    assert 500 <= ix * 20 <= 560 and 160 <= iy * 20 <= 200
    assert g.population[26, 7] == 0                   # Belfast's cell (E 146, N 530 km)
    with pytest.raises(ValueError):
        population_grid("nowhere")
    assert set(POPULATION_GRIDS) >= {"gb_1975_20km"}


def test_sizes_add_up_and_drop_small_cells():
    g = population_grid("gb_1975_20km")
    s = g.sizes(100_000)
    assert s.sum() == 100_000 and s.shape == (g.nx * g.ny,)
    assert ((s > 0) <= (g.population.ravel() > 0)).all()
    s50 = g.sizes(100_000, min_size=50)
    assert s50.sum() == 100_000 and s50[s50 > 0].min() >= 50
    assert (s50 > 0).sum() < (s > 0).sum()
