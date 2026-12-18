# Regions: a few contiguous groups of map cells

Module: `src/popstatgensim/population/regions.py`. Tests: `tests/test_regions.py`.

This is the shared **region map** for structured founders: a split of the forward map's cells
into a few regions, each of which becomes one deme of the founders' coalescent history. It was
cut down on 2026-12-18 (user) from a larger plan (a distance kernel, a changing map and a matched
migration window) to the good-enough version: a few regions of roughly equal population, on top
of the `@7` dispersal unchanged.

## Glossary

- **Cell**: one square of the forward map (20 km on `gb_1975_20km`), one deme of `Structure.map`.
- **Region**: a group of cells; one deme of the founders' history.
- **Region map**: the `RegionMap` object below; the interface the founder side reads. It is the
  only region map class: `founders.RegionMap` is the same class (merged 2026-12-18).
- **Isolate**: a region cut out by a fixed rule (islands, the far northwest), not by the
  population split.
- **Split regions**: the regions made by the population split; they are contiguous.
- **Connected cells**: cells within `adjacency_radius` cells of each other (Chebyshev distance
  of the cell centers), so islands across a narrow sea (Anglesey, the Isle of Wight) connect.

## Interface

`RegionMap` fields:

| field | type | meaning |
|---|---|---|
| `region` | (n_cells,) int64 | region id 0..K-1 of each cell, in the cells' own order |
| `names` | K str | region names: `region0..` for split regions (made south to north first), then the isolates' names |
| `isolate` | (K,) bool | True for isolates |
| `adjacency` | (K, K) bool | symmetric, False on the diagonal; regions with connected cells |
| `population` | (K,) float | population of each region under the map used |
| `coords` | (n_cells, 2) or None | cell centers, km (None for a map built from labels alone) |
| `population_by_cell` | (n_cells,) | the map used |

Methods: `k` (and its alias `K`), `n_cells`, `cells(r)`, `deme_map(population=None)` (a (K, n_cells) founders' deme
map: row r is the population of r's cells normalized to 1, zero elsewhere; the form `Population`
accepts as `deme_map`), `summary()`.

Constructors:
- `gb_regions(k=6, isolates=True)`: the 789 populated cells of `gb_1975_20km` in row-major order
  (the deme order of `Structure.map(..., drop_empty=True)` when `min_size` drops no cell).
- `regions_for_structure(structure, k, gb_isolates=False)`: on the demes of any map
  `Structure` (use this when `min_size` dropped cells, so the cell order always matches).
- `partition_regions(coords, population, k, cell=..., isolates=None)`: the general form.
- `RegionMap.from_labels(region, names, isolate=None, population_by_cell=None, adjacency=None,
  coords=None)`: from labels alone (no neighbors and NaN populations unless given).
- `RegionMap.to_dict()` / `RegionMap.from_dict(d)`: JSON, for a profile's
  `structured_founders: {regions: ...}`.

All arrays are read-only. The UK-like population family uses it through the opt-in
`structured_founders` (`regions_for_structure` on the map, or a given map;
`docs/architecture/ukb_like_cohort.md`, "Structured founders").

## Parameters

| parameter | default | meaning |
|---|---|---|
| `k` | 6 (`gb_regions`) | number of split regions; isolates come on top (K = k + isolates) |
| `isolates` | GB rules on (`gb_regions`), none otherwise | name -> boolean mask over cells |
| `adjacency_radius` | 2 cells | connection distance for contiguity and adjacency |
| `population` | the map's (or the structure's sizes) | what the split balances |

## How the split is made

1. Isolates are taken out.
2. The other cells are split by recursive population bisection: a set that is to hold `k`
   regions is cut along its longer axis, at the cell where the cumulative population (cells
   sorted along the axis, then across) reaches `floor(k/2)/k` of the total. The cut is a
   staircase along grid lines. Each part is split again.
3. A split region that is not connected keeps its largest piece; each other piece joins the
   neighboring region it touches most.

Populations come out equal to within about one cell's population (a London cell holds about 2
million people in 1975). On `gb_1975_20km`, k = 6 gives mainland shares 0.149-0.180, and k = 4
or 8 are within 20% of equal (tested).

## Great Britain isolates (`GB_ISOLATES`)

Rules on the cell centers, British National Grid km (x easting, y northing):

| isolate | rule | 1975 population |
|---|---|---|
| `orkney_shetland` | y > 980 and x > 260 | about 37,000 |
| `hebrides_northwest` | y > 780 and x < 260, not the above | about 68,000 |

20 km cells cannot separate Skye from the mainland facing it, so the Hebrides (Outer Hebrides,
Skye, the small isles) and the far northwest Highlands are one isolate. Mull, Islay and Jura stay
with the mainland. Isolates are taken as given and need not be connected (they are island
groups). Pass `isolates=False` (or your own masks) to change this.

## What was not built (scope cut, 2026-12-18)

The distance kernel `P ∝ D^α K(d)` with Sinkhorn balancing, the log-linear changing map, and the
aggregation of the cell kernel to a region migration matrix were stopped before any code was
written. One finding from the design pass, for whoever resumes it: under exact balancing
(inflow equals outflow, with any fixed row and column targets), the destination-density factor
`D^α` is absorbed into the Sinkhorn column scaling, because a matrix scaling with fixed margins
is unique. So α has no effect on a balanced kernel and cannot be fitted; it matters only without
balancing.
