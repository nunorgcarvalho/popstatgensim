# Structured founders: fast-path point with region shares (Part C, 2026-12-18)

- `fast_point.py`: the dispersal refit's fast path (`../dispersal/fit_point.py`) plus founder
  region shares carried down the pedigree, IBD by 20 km birth cell (same-cell ratio, distance
  profile, per-cell self ratios, as the real 20 km targets) and the analytic founder background
  of a multi-region history (`--demes`), alone and added to the run-in counts. Region map from
  Part B's partition (`--regions K`, `population.regions.gb_regions`; `--isolates` adds its two
  isolates) or a saved `--region-map` (`RegionMap.to_dict` JSON, or a `.npy` of labels).
  Aggregates only.

The library code is `popstatgensim.analysis` (docs/architecture/founder_ibd_analytic.md).
