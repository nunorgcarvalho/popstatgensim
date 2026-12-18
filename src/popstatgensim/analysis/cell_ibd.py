"""IBD by birth cell on a population grid: the simulated side of the 20 km real targets.

The real targets (D-0206; popstatgensim ``validation/deep_time/structured_founders/real/
summarize_cells.py``, groundwork note of 2026-12-18) bin UK Biobank birthplaces into the 20 km
cells of ``gb_1975_20km`` and report, per length band:

* the **same-cell ratio**: the within-cell rate over the between-cell rate (segments per pair);
* the **distance profile**: the rate between cells whose centers are a given distance apart,
  over the pooled between-cell rate, in bins same cell, (0, 20], (20, 40], ..., (140, 150] km,
  then 150-300, 300-450, 450-600, > 600 km, and the dispersal refit's 1-50, 50-100, 100-150 km;
* **per-cell self ratios**: for each cell with at least ``min_n`` people, its within-cell rate
  over its rate to all other cells.

Here the same statistics come from a (n_bands, C, C) symmetric matrix of segment sums per cell pair
and a (C, C) matrix of person pairs, so the same function serves exact run-in segments, the
analytic founder background (``region_ancestry.expected_place_pairs`` with cells as places), or
their sum. Distances between cells are between cell centers; a 10 km bin k holds
(10 (k - 1), 10 k] km, as in the real code. Cells are the grid's populated cells in row-major
order (``iy * nx + ix``), the order `Structure.map` uses with ``drop_empty`` on the full grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CellGrid", "cell_grid", "cells_of", "cell_pair_counts", "cell_statistics",
           "FINE_BINS", "COARSE_BINS", "REFIT_BINS"]

FINE_BINS = [("same", 0, 0)] + [(f"{a}-{a + 20}", a, a + 20) for a in range(0, 140, 20)] \
    + [("140-150", 140, 150)]
COARSE_BINS = [("150-300", 150, 300), ("300-450", 300, 450), ("450-600", 450, 600),
               (">600", 600, 100000)]
REFIT_BINS = [("1-50", 0, 50), ("50-100", 50, 100), ("100-150", 100, 150)]


@dataclass(frozen=True)
class CellGrid:
    """The populated cells of a grid: ``ix``, ``iy`` (C,), centers (C, 2) km, people (C,)."""

    name: str
    cell: float
    origin: tuple
    nx: int
    ny: int
    ix: np.ndarray
    iy: np.ndarray
    centers: np.ndarray
    population: np.ndarray

    @property
    def n_cells(self) -> int:
        return int(self.ix.size)

    def distance_bins(self) -> np.ndarray:
        """(C, C) 10 km bin of the distance between cell centers: 0 same cell, k for
        (10 (k - 1), 10 k] km."""
        c = self.centers
        d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
        return np.where(d < 1e-6, 0, 1 + np.floor((d - 1e-6) / 10.0)).astype(np.int64)


def cell_grid(name: str = "gb_1975_20km") -> CellGrid:
    """The populated cells of a shipped population grid (`population.maps`)."""
    from ..population.maps import population_grid

    g = population_grid(name)
    iy, ix = np.nonzero(g.population > 0)          # row-major: iy * nx + ix ascending
    centers = np.column_stack([g.origin[0] + g.cell * (ix + 0.5), g.origin[1] + g.cell * (iy + 0.5)])
    return CellGrid(name, g.cell, tuple(g.origin), g.nx, g.ny, ix, iy, centers,
                    g.population[iy, ix])


def cells_of(x, y, grid: CellGrid) -> np.ndarray:
    """Cell index (0..C-1) of each coordinate (km), or -1 outside the populated cells."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ix = np.floor((x - grid.origin[0]) / grid.cell).astype(np.int64)
    iy = np.floor((y - grid.origin[1]) / grid.cell).astype(np.int64)
    lut = np.full(grid.nx * grid.ny, -1, dtype=np.int64)
    lut[grid.iy * grid.nx + grid.ix] = np.arange(grid.n_cells)
    ok = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny) & np.isfinite(x) & np.isfinite(y)
    out = np.full(x.shape, -1, dtype=np.int64)
    out[ok] = lut[iy[ok] * grid.nx + ix[ok]]
    return out


def cell_pair_counts(seg_i, seg_j, length_cm, idx, cell, n_cells: int, bands, *, n_all: int,
                     drop=None):
    """Segment counts and person-pair counts per cell pair.

    Parameters
    ----------
    seg_i, seg_j : (m,) int
        Global ids of each segment's two people (both in ``idx``).
    length_cm : (m,) float
    idx : (n,) int, sorted
        The people measured; ``cell`` aligned with it (-1: no cell, left out).
    bands : list of (lo, hi) cM
    n_all : int
        Pair keys are ``min * n_all + max`` (as ``close_pairs`` makes them).
    drop : (d,) int, optional
        Keys of left-out pairs (close relatives).

    Returns
    -------
    seg : (n_bands, C, C) symmetric segment counts; pairs : (C, C) symmetric person pairs.
    """
    idx = np.asarray(idx, dtype=np.int64)
    cell = np.asarray(cell, dtype=np.int64)
    drop = np.zeros(0, np.int64) if drop is None else np.asarray(drop, dtype=np.int64)
    C = int(n_cells)
    n = np.bincount(cell[cell >= 0], minlength=C).astype(float)
    pairs = np.outer(n, n)
    np.fill_diagonal(pairs, n * (n - 1) / 2)
    if drop.size:
        ca = cell[np.searchsorted(idx, drop // n_all)]
        cb = cell[np.searchsorted(idx, drop % n_all)]
        ok = (ca >= 0) & (cb >= 0)
        ca, cb = ca[ok], cb[ok]
        np.subtract.at(pairs, (ca, cb), 1.0)
        off = ca != cb
        np.subtract.at(pairs, (cb[off], ca[off]), 1.0)
    seg_i, seg_j = np.asarray(seg_i, np.int64), np.asarray(seg_j, np.int64)
    L = np.asarray(length_cm, float)
    key = np.minimum(seg_i, seg_j) * n_all + np.maximum(seg_i, seg_j)
    qi, qj = cell[np.searchsorted(idx, seg_i)], cell[np.searchsorted(idx, seg_j)]
    ok = ~np.isin(key, drop) & (qi >= 0) & (qj >= 0)
    seg = np.zeros((len(bands), C, C))
    for k, (lo, hi) in enumerate(bands):
        m = ok & (L >= lo) & (L < hi)
        flat = np.bincount(qi[m] * C + qj[m], minlength=C * C).reshape(C, C)
        seg[k] = flat + flat.T - np.diag(np.diag(flat))
    return seg, pairs


def _bins_of(lo, hi, nmax):
    if hi == 0:
        return [0]
    return list(range(1 + lo // 10, min(nmax, 1 + hi // 10)))


def cell_statistics(seg, pairs, grid: CellGrid, band_names, *, n=None, min_n: int = 100) -> dict:
    """Same-cell ratio, distance profile and per-cell self ratios (see the module notes) from
    per-cell-pair segment sums ``seg`` (n_bands, C, C) and person pairs ``pairs`` (C, C).

    Segment sums may be counts or expectations (or their sum, e.g. founder background plus
    run-in). Per-cell rows are given for cells with at least ``min_n`` people: ``n`` (C,) people
    per cell, by default read from the pair counts' diagonal."""
    seg = np.asarray(seg, float)
    pairs = np.asarray(pairs, float)
    C = pairs.shape[0]
    db = grid.distance_bins()
    nmax = int(db.max()) + 1
    iu = np.triu_indices(C)
    np_bin = np.bincount(db[iu], weights=pairs[iu], minlength=nmax)
    np_between = np_bin[1:].sum()
    diag = np.diag(pairs)
    if n is None:                               # n (n - 1) / 2 = diag, up to dropped pairs
        n = 0.5 + np.sqrt(0.25 + 2 * diag)
    n = np.asarray(n, float)
    np_row = pairs.sum(1) - diag
    out = {"pairs_same_cell": float(diag.sum()), "pairs_between_cells": float(np_between),
           "bands": {}}
    for k, name in enumerate(band_names):
        s = seg[k]
        sb = np.bincount(db[iu], weights=s[iu], minlength=nmax)
        between = sb[1:].sum() / np_between if np_between else np.nan
        same = sb[0] / np_bin[0] if np_bin[0] else np.nan
        rec = {"same_cell_rate": float(same), "between_cell_rate": float(between),
               "same_over_between": float(same / between), "distance": {}, "cell_self": []}
        for kind, spec in (("fine", FINE_BINS), ("coarse", COARSE_BINS), ("refit_50km", REFIT_BINS)):
            for bname, lo, hi in spec:
                ix = _bins_of(lo, hi, nmax)
                npb = np_bin[ix].sum()
                if npb > 0:
                    rec["distance"][bname] = {"kind": kind, "people_pairs": float(npb),
                                              "segments": float(sb[ix].sum()),
                                              "rel_to_between": float(sb[ix].sum() / npb / between)}
        within = np.diag(s)
        row = s.sum(1) - within
        for c in np.flatnonzero(n >= min_n):
            if diag[c] > 0 and np_row[c] > 0 and row[c] > 0:
                rec["cell_self"].append({"cell": int(c), "ix": int(grid.ix[c]), "iy": int(grid.iy[c]),
                                         "n": int(round(n[c])),
                                         "self_ratio": float((within[c] / diag[c]) / (row[c] / np_row[c]))})
        v = np.array([r["self_ratio"] for r in rec["cell_self"]])
        rec["cell_self_summary"] = ({"cells": int(v.size), "median": float(np.median(v)),
                                     "q10": float(np.quantile(v, 0.1)),
                                     "q90": float(np.quantile(v, 0.9))} if v.size else {"cells": 0})
        out["bands"][name] = rec
    return out
