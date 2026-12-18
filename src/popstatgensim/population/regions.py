"""Regions: a few contiguous groups of map cells, for structured founders.

A **region map** is the interface between the map of the forward simulation (its cells, the demes
of `Structure.map`) and a coalescent history with one deme per region (structured founders). It
is a `RegionMap`:

* ``region``: (n_cells,) int64, the region id ``0..K-1`` of each cell, in the cells' own order
  (the deme order of the structure, or the populated cells of a `PopulationGrid` in row-major
  order, as `Structure.map(..., drop_empty=True)` numbers them);
* ``names``: K unique region names;
* ``isolate``: (K,) bool, whether a region is a named isolate (cut out by a rule, not by the
  population split);
* ``adjacency``: (K, K) bool, symmetric, False on the diagonal: regions with cells within
  ``adjacency_radius`` cells of each other (so islands across a narrow sea count as neighbors);
* ``population``: (K,) the population of each region under the map it was built from.

`RegionMap.deme_map` gives the (K, n_cells) founders' deme map: row r is the population of r's
cells, normalized to sum to 1, zero elsewhere. `RegionMap.from_labels` builds a map from labels
alone (no coordinates or adjacency), and `RegionMap.to_dict` / `RegionMap.from_dict` write it as
JSON (a profile's ``structured_founders: {regions: ...}``). This is the one region map class:
``founders.RegionMap`` is the same class, and the founders' placement functions
(`founders.regional`) and the analysis (`analysis.region_ancestry`) take it.

**How the split is made** (`partition_regions`). Isolates (optional) are taken out first, each by
a boolean mask over the cells. The other cells are split by recursive population bisection: a set
of cells that is to hold ``k`` regions is cut in two, along its longer axis (easting or northing),
at the cell where the cumulative population (cells sorted along the axis, then across it) reaches
``floor(k/2)/k`` of the set's total; the two parts are split again until each holds one region.
The cut is a staircase along the grid lines, so regions have roughly equal populations (to
within about one cell's population; a London cell holds about 2 million people in 1975). A
region whose cells are not all connected (cells are connected when within ``adjacency_radius``
cells of each other, Chebyshev distance) keeps its largest piece; each smaller piece joins the
neighboring region it touches most.

`gb_regions` applies this to the 1975 Great Britain grid (``gb_1975_20km``), with two optional
isolates defined by simple rules on the British National Grid (`GB_ISOLATES`).

Glossary and parameters: ``docs/architecture/regions.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["RegionMap", "partition_regions", "regions_for_structure", "gb_regions",
           "GB_ISOLATES", "cell_adjacency"]


#: Isolates of the 20 km British National Grid (km; easting x, northing y of a cell's center),
#: name -> rule. ``orkney_shetland``: cells centered north of 980 km (the Caithness coast ends at
#: about 977 km) and east of 260 km. ``hebrides_northwest``: the other cells centered north of
#: 780 km and west of 260 km: the Outer Hebrides, Skye and the small isles, the outlying islands
#: north of Lewis, and the mainland of the far northwest Highlands (Wester Ross, west and north
#: Sutherland, Lochalsh, Knoydart). 20 km cells cannot separate Skye from the facing mainland, so
#: the Hebrides and the far northwest are one isolate. Mull, Islay and Jura stay with the mainland.
GB_ISOLATES: dict[str, str] = {
    "orkney_shetland": "y > 980 and x > 260",
    "hebrides_northwest": "y > 780 and x < 260 and not orkney_shetland",
}


def _gb_isolate_masks(coords: np.ndarray) -> dict[str, np.ndarray]:
    x, y = coords[:, 0], coords[:, 1]
    ork = (y > 980.0) & (x > 260.0)
    heb = (y > 780.0) & (x < 260.0) & ~ork
    return {"orkney_shetland": ork, "hebrides_northwest": heb}


@dataclass(frozen=True)
class RegionMap:
    """Regions over a set of cells (module notes)."""

    region: np.ndarray
    names: tuple[str, ...]
    isolate: np.ndarray
    adjacency: np.ndarray
    population: np.ndarray
    coords: np.ndarray | None = field(default=None, repr=False)
    population_by_cell: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        names = tuple(str(s) for s in self.names)
        K = len(names)
        if K < 1:
            raise ValueError("a region map needs at least one region")
        r = np.asarray(self.region)
        if r.ndim != 1 or r.size == 0 or r.dtype.kind not in "iu":
            raise ValueError("region must be a non-empty 1-d integer array (one region per cell)")
        if r.min() < 0 or r.max() >= K:
            raise ValueError(f"region must be a 1-d array of ids in 0..{K - 1}")
        if np.bincount(r, minlength=K).min() == 0:
            raise ValueError("every region must hold at least one cell")
        if len(set(names)) != K:
            raise ValueError("region names must be unique")
        iso = np.asarray(self.isolate, dtype=bool)
        if iso.shape != (K,):
            raise ValueError(f"isolate must have one flag per region ({K})")
        A = np.asarray(self.adjacency, dtype=bool)
        if A.shape != (K, K) or not (A == A.T).all() or A.diagonal().any():
            raise ValueError("adjacency must be a symmetric (K, K) bool array, False on the "
                             "diagonal")
        pop = np.asarray(self.population, dtype=np.float64)
        if pop.shape != (K,):
            raise ValueError(f"population must have one entry per region ({K})")
        if self.coords is not None and np.shape(self.coords) != (r.size, 2):
            raise ValueError(f"coords must be ({r.size}, 2)")
        if self.population_by_cell is not None and np.shape(self.population_by_cell) != (r.size,):
            raise ValueError(f"population_by_cell must have {r.size} entries")
        object.__setattr__(self, "names", names)

    @classmethod
    def from_labels(cls, region, names, isolate=None, *, population_by_cell=None,
                    adjacency=None, coords=None) -> "RegionMap":
        """A region map from each cell's region id alone. ``isolate`` defaults to all False;
        ``adjacency`` to no neighbors (unknown); ``population`` is the sum of
        ``population_by_cell`` over each region's cells, or NaN when it is not given."""
        r = np.asarray(region)
        if r.dtype.kind not in "iu":
            raise ValueError("region must be integer region ids")
        r = r.astype(np.int64)
        K = len(tuple(names))
        iso = np.zeros(K, dtype=bool) if isolate is None or len(isolate) == 0 \
            else np.asarray(isolate, dtype=bool)
        A = np.zeros((K, K), dtype=bool) if adjacency is None else np.asarray(adjacency, bool)
        if population_by_cell is None:
            pop, wc = np.full(K, np.nan), None
        else:
            wc = np.asarray(population_by_cell, dtype=np.float64)
            if wc.shape != r.shape:
                raise ValueError(f"population_by_cell must have {r.size} entries")
            pop = np.bincount(r, weights=wc, minlength=K) if r.size and r.min() >= 0 \
                else np.full(K, np.nan)
        xy = None if coords is None else np.asarray(coords, dtype=np.float64)
        for a in (r, iso, A, pop, wc, xy):
            if a is not None:
                a.flags.writeable = False
        return cls(region=r, names=tuple(names), isolate=iso, adjacency=A, population=pop,
                   coords=xy, population_by_cell=wc)

    def to_dict(self) -> dict:
        """The map as JSON: ``region``, ``names``, ``isolate``, ``adjacency``, ``population`` and,
        when known, ``coords`` and ``population_by_cell``."""
        out = {"region": np.asarray(self.region).tolist(), "names": list(self.names),
               "isolate": np.asarray(self.isolate, dtype=bool).tolist(),
               "adjacency": np.asarray(self.adjacency, dtype=bool).tolist(),
               "population": [None if not np.isfinite(x) else float(x)
                              for x in np.asarray(self.population, dtype=np.float64)]}
        if self.coords is not None:
            out["coords"] = np.asarray(self.coords).tolist()
        if self.population_by_cell is not None:
            out["population_by_cell"] = np.asarray(self.population_by_cell).tolist()
        return out

    @classmethod
    def from_dict(cls, d) -> "RegionMap":
        """The inverse of `to_dict`; only ``region`` and ``names`` are required
        (`from_labels` fills the rest)."""
        bad = set(d) - {"region", "names", "isolate", "adjacency", "population", "coords",
                        "population_by_cell"}
        if bad:
            raise ValueError(f"region map: unknown keys {sorted(bad)}")
        if "region" not in d or "names" not in d:
            raise ValueError("a region map needs region and names")
        rm = cls.from_labels(np.asarray(d["region"], dtype=np.int64), tuple(d["names"]),
                             d.get("isolate"), population_by_cell=d.get("population_by_cell"),
                             adjacency=d.get("adjacency"), coords=d.get("coords"))
        if d.get("population") is not None and d.get("population_by_cell") is None:
            pop = np.array([np.nan if x is None else float(x) for x in d["population"]])
            pop.flags.writeable = False
            rm = cls(region=rm.region, names=rm.names, isolate=rm.isolate,
                     adjacency=rm.adjacency, population=pop, coords=rm.coords)
        return rm

    @property
    def k(self) -> int:
        """Number of regions."""
        return len(self.names)

    @property
    def K(self) -> int:
        """Number of regions (the founders' modules' name for `k`)."""
        return self.k

    @property
    def n_cells(self) -> int:
        return int(np.asarray(self.region).size)

    def cells(self, r: int) -> np.ndarray:
        """Indices of the cells of region ``r``."""
        return np.flatnonzero(self.region == r)

    def deme_map(self, population=None) -> np.ndarray:
        """(K, n_cells) float64: row r is the population of r's cells (``population``, or the one
        the map was built from), normalized to sum to 1; zero outside r. A region with no
        population is spread evenly over its cells."""
        if population is None and self.population_by_cell is None:
            raise ValueError("this region map has no cell populations; pass population")
        w = (np.asarray(self.population_by_cell, dtype=np.float64) if population is None
             else np.asarray(population, dtype=np.float64))
        if w.shape != (self.n_cells,):
            raise ValueError(f"population must have {self.n_cells} entries")
        out = np.zeros((self.k, self.n_cells))
        for r in range(self.k):
            c = self.cells(r)
            tot = w[c].sum()
            out[r, c] = w[c] / tot if tot > 0 else 1.0 / c.size
        return out

    def summary(self) -> list[dict]:
        """One dict per region: name, isolate, cells, population, share, bounding box (km) of
        the cell centers (when the map has coordinates), neighbors."""
        tot = float(np.sum(self.population))
        out = []
        for r in range(self.k):
            row = {
                "name": self.names[r], "isolate": bool(self.isolate[r]),
                "cells": int(self.cells(r).size), "population": float(self.population[r]),
                "share": float(self.population[r]) / tot if tot > 0 else float("nan"),
            }
            if self.coords is not None:
                xy = np.asarray(self.coords)[self.cells(r)]
                row["x_range"] = (float(xy[:, 0].min()), float(xy[:, 0].max()))
                row["y_range"] = (float(xy[:, 1].min()), float(xy[:, 1].max()))
            row["neighbors"] = [self.names[s] for s in np.flatnonzero(self.adjacency[r])]
            out.append(row)
        return out


def cell_adjacency(coords, cell: float, radius: int = 2) -> list[np.ndarray]:
    """Neighbors of each cell: the other cells within ``radius`` cells (Chebyshev distance on
    the cell centers, in units of ``cell``)."""
    from scipy.spatial import cKDTree

    xy = np.asarray(coords, dtype=np.float64)
    tree = cKDTree(xy)
    nb = tree.query_ball_point(xy, r=(radius + 0.5) * cell, p=np.inf)
    return [np.array(sorted(set(n) - {i}), dtype=np.int64) for i, n in enumerate(nb)]


def _components(cells: np.ndarray, nbrs: list[np.ndarray]) -> list[np.ndarray]:
    inset = set(cells.tolist())
    seen: set[int] = set()
    comps = []
    for c in cells.tolist():
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in nbrs[a].tolist():
                if b in inset and b not in seen:
                    seen.add(b)
                    stack.append(b)
        comps.append(np.array(sorted(comp), dtype=np.int64))
    return comps


def _bisect(cells: np.ndarray, k: int, xy: np.ndarray, w: np.ndarray) -> list[np.ndarray]:
    if k == 1:
        return [cells]
    k1 = k // 2
    pts = xy[cells]
    ext = pts.max(axis=0) - pts.min(axis=0)
    ax = 1 if ext[1] >= ext[0] else 0          # cut across the longer axis
    order = np.lexsort((pts[:, 1 - ax], pts[:, ax]))
    cum = np.cumsum(w[cells][order])
    target = cum[-1] * k1 / k
    # first cut position with cumulative population closest to the target, leaving enough
    # cells on each side for the regions still to make
    lo, hi = k1, cells.size - (k - k1)
    i = int(np.clip(np.argmin(np.abs(cum - target)) + 1, lo, hi))
    return (_bisect(np.sort(cells[order[:i]]), k1, xy, w)
            + _bisect(np.sort(cells[order[i:]]), k - k1, xy, w))


def partition_regions(coords, population, k: int, *, cell: float, isolates=None,
                      adjacency_radius: int = 2, names=None) -> RegionMap:
    """Split cells into ``k`` contiguous regions of roughly equal population, plus isolates.

    Parameters
    ----------
    coords : (n, 2) float
        Cell centers (km).
    population : (n,) float
        People per cell (the map the regions balance).
    k : int
        Number of regions made by the population split (isolates come on top).
    cell : float
        Side of a cell (km).
    isolates : dict of str -> (n,) bool, optional
        Named isolates, each its own region, taken out before the split (in this order, after
        the ``k`` split regions). An empty mask is dropped. Masks must not overlap. An isolate
        is taken as given: it need not be connected (a group of islands).
    adjacency_radius : int
        Cells within this many cells (Chebyshev) are connected, for contiguity and for region
        adjacency.
    names : sequence of str, optional
        Names of the ``k`` split regions (default ``"region0"``, ... ordered as made: south to
        north first, then west to east).

    Returns
    -------
    RegionMap
    """
    xy = np.asarray(coords, dtype=np.float64)
    w = np.asarray(population, dtype=np.float64)
    n = xy.shape[0]
    if xy.shape != (n, 2) or w.shape != (n,):
        raise ValueError("coords must be (n, 2) and population (n,)")
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("population must be finite and >= 0")
    k = int(k)
    iso_names, iso_masks = [], []
    taken = np.zeros(n, dtype=bool)
    for nm, m in (isolates or {}).items():
        m = np.asarray(m, dtype=bool)
        if m.shape != (n,):
            raise ValueError(f"isolate {nm!r}: mask must have {n} entries")
        if (m & taken).any():
            raise ValueError(f"isolate {nm!r} overlaps an earlier isolate")
        if m.any():
            iso_names.append(str(nm))
            iso_masks.append(m)
            taken |= m
    rest = np.flatnonzero(~taken)
    if k < 1 or k > rest.size:
        raise ValueError(f"k must be in 1..{rest.size}, got {k}")
    nbrs = cell_adjacency(xy, cell, adjacency_radius)

    region = np.full(n, -1, dtype=np.int64)
    for r, cs in enumerate(_bisect(rest, k, xy, w)):
        region[cs] = r
    # contiguity: a region keeps its largest piece (by population, then cells); other pieces
    # join the neighboring split region they touch most
    for _ in range(4 * k):
        moved = False
        for r in range(k):
            comps = _components(np.flatnonzero(region == r), nbrs)
            if len(comps) <= 1:
                continue
            comps.sort(key=lambda c: (w[c].sum(), c.size), reverse=True)
            for comp in comps[1:]:
                touch = np.concatenate([nbrs[c] for c in comp.tolist()])
                lab = region[touch]
                lab = lab[(lab >= 0) & (lab != r)]
                if lab.size == 0:
                    continue                   # touches nothing else: stays (an island)
                region[comp] = int(np.bincount(lab).argmax())
                moved = True
        if not moved:
            break
    for j, m in enumerate(iso_masks):
        region[m] = k + j
    K = k + len(iso_masks)
    counts = np.bincount(region, minlength=K)
    if (counts == 0).any():                    # a split region absorbed entirely: renumber
        keep = np.flatnonzero(counts > 0)
        remap = np.full(K, -1, dtype=np.int64)
        remap[keep] = np.arange(keep.size)
        region = remap[region]
        K = keep.size
    else:
        keep = np.arange(K)
    split_names = (list(names) if names is not None else [f"region{r}" for r in range(k)])
    if len(split_names) != k:
        raise ValueError(f"names must have {k} entries")
    all_names = tuple((split_names + iso_names)[i] for i in keep)
    isolate = np.array([i >= k for i in keep], dtype=bool)

    A = np.zeros((K, K), dtype=bool)
    for c in range(n):
        A[region[c], region[nbrs[c]]] = True
    A = A | A.T
    np.fill_diagonal(A, False)
    pop = np.bincount(region, weights=w, minlength=K)
    for a in (region, isolate, A, pop):
        a.flags.writeable = False
    xy = xy.copy()
    xy.flags.writeable = False
    wc = w.copy()
    wc.flags.writeable = False
    return RegionMap(region=region, names=all_names, isolate=isolate, adjacency=A,
                     population=pop, coords=xy, population_by_cell=wc)


def regions_for_structure(structure, k: int, *, isolates=None, gb_isolates: bool = False,
                          adjacency_radius: int = 2, population=None, names=None) -> RegionMap:
    """`partition_regions` on the demes of a map `Structure` (its ``coords``, and ``sizes`` as the
    population unless ``population`` is given). The cell side is read from the coordinates.
    ``gb_isolates=True`` adds `GB_ISOLATES` (British National Grid coordinates)."""
    xy = np.asarray(structure.coords, dtype=np.float64)
    w = np.asarray(structure.sizes if population is None else population, dtype=np.float64)
    iso = dict(isolates or {})
    if gb_isolates:
        iso = {**_gb_isolate_masks(xy), **iso}
    return partition_regions(xy, w, k, cell=_cell_side(xy), isolates=iso,
                             adjacency_radius=adjacency_radius, names=names)


def _cell_side(xy: np.ndarray) -> float:
    d = np.diff(np.unique(np.round(xy[:, 0], 9)))
    d2 = np.diff(np.unique(np.round(xy[:, 1], 9)))
    d = np.concatenate([d, d2])
    if d.size == 0:
        return 1.0
    return float(d[d > 0].min())


def gb_regions(k: int = 6, *, isolates: bool = True, grid: str = "gb_1975_20km",
               adjacency_radius: int = 2, names=None) -> RegionMap:
    """Regions of the 1975 Great Britain grid: its populated cells in row-major order (the demes
    of `Structure.map(..., drop_empty=True)` when no cell is dropped by ``min_size``), split into
    ``k`` regions by population, plus the `GB_ISOLATES` when ``isolates``."""
    from .maps import population_grid

    g = population_grid(grid)
    P = g.population.ravel()
    keep = np.flatnonzero(P > 0)
    ix, iy = keep % g.nx, keep // g.nx
    xy = np.column_stack([g.origin[0] + g.cell * (ix + 0.5), g.origin[1] + g.cell * (iy + 0.5)])
    iso = _gb_isolate_masks(xy) if isolates else None
    return partition_regions(xy, P[keep], k, cell=g.cell, isolates=iso,
                             adjacency_radius=adjacency_radius, names=names)
