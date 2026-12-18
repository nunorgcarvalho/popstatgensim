"""Structured founders, Part C: one fast-path point with region shares, cell statistics and the
analytic founder background.

Extends the dispersal refit's fast path (``../dispersal/fit_point.py``: same population, run-in
and mobility arguments) with:

* **region shares** a_i(r) of the cohort, carried down the pedigree from founder region labels.
  The labels are the founders' cells through a region map: Part B's partition of the grid
  (``--regions K``, `population.regions.gb_regions`, plus its two isolates with ``--isolates``),
  or a saved `RegionMap` (``--region-map``: the JSON of `RegionMap.to_dict`, or a ``.npy`` int
  array over the grid's populated cells);
* **IBD by 20 km birth cell** (exact run-in segments): same-cell ratio, distance profile and
  per-cell self ratios, as the real 20 km targets;
* **the analytic founder background** for a multi-region history (``--demes``: a demes YAML whose
  sampled demes, in order, are the K regions; Part A's histories), with the run-in length as the
  offset: per region pair and band, and summed over the cohort's place pairs from the per-place
  sums of a and a a^T only. The cell statistics are given for the run-in alone, the background
  alone and their sum.

Aggregates only; every component is saved. Run (smoke size):
``python fast_point.py --long-e 0.02 --n-cohort 2000 --curve-scale 0.02 --regions 4
--demes history.yaml --out DIR``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "dispersal"))
sys.path.insert(0, os.path.dirname(HERE))

BANDS = ((2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, np.inf))
BAND_NAMES = ("2-4", "4-6", "6-10", "10+")


def load_region_map(path, grid):
    """A saved region map: the JSON of `RegionMap.to_dict`, or a ``.npy`` int array of region ids
    over the grid's populated cells (names ``region0``, ...)."""
    from popstatgensim.population.regions import RegionMap

    if str(path).endswith(".json"):
        with open(path) as fh:
            return RegionMap.from_dict(json.load(fh))
    lab = np.load(path).astype(np.int64)
    return RegionMap.from_labels(lab, tuple(f"region{r}" for r in range(int(lab.max()) + 1)),
                                 population_by_cell=grid.population if lab.size == grid.n_cells
                                 else None, coords=grid.centers if lab.size == grid.n_cells
                                 else None)


def founder_cells(pop, grid, structure) -> np.ndarray:
    """Cells of the founders, read after the first generation: today's profile spreads founders
    of one founder deme over the map's cells at the first mating (deme_map), and records each
    adult's home deme (home_deme, in the numbering of the first epoch's structure).
    Founders that had no partner (no home deme) get -1."""
    from popstatgensim.analysis.cell_ibd import cells_of
    from popstatgensim.population.structure import HOME_DEME_ATTR

    rows = pop.individuals.generation_slice(0)
    home = np.asarray(pop.individuals.attrs[HOME_DEME_ATTR])[rows].astype(np.int64)
    out = np.full(home.size, -1, dtype=np.int64)
    ok = home >= 0
    c = np.asarray(structure.coords)[home[ok]]
    out[ok] = cells_of(c[:, 0], c[:, 1], grid)
    return out


def founder_labels(pop, grid, structure, region_map, K):
    """Founder region labels: the founders' own demes when the founders come from K demes (Part
    A's structured founders: founder deme = region), else their cells through the region map.
    Founders without a cell (never mated) get region 0; they have no descendants."""
    from popstatgensim.analysis.region_ancestry import founder_labels_from_cells

    rows = pop.individuals.generation_slice(0)
    deme = np.asarray(pop.individuals.deme)[rows]
    if np.unique(deme).size == K and deme.max() == K - 1:
        return deme.astype(np.int64), "founder demes"
    fc = founder_cells(pop, grid, structure)
    lab = np.zeros(fc.size, dtype=np.int64)
    lab[fc >= 0] = founder_labels_from_cells(fc[fc >= 0], region_map)
    return lab, "founder home cells through the region map"


def main():
    import fit_point as FP

    ap = argparse.ArgumentParser()
    ap.add_argument("--runin", type=int, default=30)
    ap.add_argument("--t-switch", type=int, default=3)
    ap.add_argument("--long-e", type=float, required=True)
    ap.add_argument("--scale-e", type=float, default=25.4)
    ap.add_argument("--stay-e", type=float, default=0.85)
    ap.add_argument("--n-cohort", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sites", type=int, default=3000)
    ap.add_argument("--n-chrom", type=int, default=4)
    ap.add_argument("--curve-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--region-map", help="RegionMap JSON (to_dict), or a .npy int array over "
                    "the grid's populated cells")
    ap.add_argument("--regions", type=int, default=0,
                    help="K: Part B's population split of the grid (gb_regions)")
    ap.add_argument("--isolates", action="store_true",
                    help="with --regions: add the two GB isolates as regions of their own")
    ap.add_argument("--demes", help="demes YAML of the founders' multi-region history")
    ap.add_argument("--min-n", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import runin_pilot as RP
    from popstatgensim.analysis import cell_ibd as CI
    from popstatgensim.analysis import founder_ibd as F
    from popstatgensim.analysis import region_ancestry as RA
    from popstatgensim.cohort.relatedness import ibd_segments_among

    os.makedirs(a.out, exist_ok=True)
    tag = (f"s_R{a.runin}_t{a.t_switch}_l{a.long_e:g}_n{a.n_cohort}_seed{a.seed}"
           + ("" if a.curve_scale == 1 else f"_x{a.curve_scale:g}"))
    path = os.path.join(a.out, tag + ".json")
    rec = {"tag": tag, "args": vars(a)}

    def save():
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, default=float)

    t0 = time.time()
    grid = CI.cell_grid("gb_1975_20km")
    sim, pop, ny, n0, table, eps, ep = FP.build(a)
    if a.region_map:
        rm = load_region_map(a.region_map, grid)
        rec["region_map"] = {"source": a.region_map}
    elif a.regions:
        from popstatgensim.population.regions import gb_regions

        rm = gb_regions(a.regions, isolates=a.isolates, grid=grid.name)
        rec["region_map"] = {"source": f"gb_regions(k={a.regions}, isolates={a.isolates})",
                             "regions": rm.summary()}
    else:
        rm = None
    if rm is not None and rm.n_cells != grid.n_cells:
        raise ValueError(f"region map has {rm.n_cells} cells, the grid {grid.n_cells}")
    first_structure = eps[0][1]
    tm = RP.trait_mating(pop.mating)
    (g1, _), rest = eps[0], eps[1:]
    pop.run(g1, mating=tm)
    for g, S in rest:
        pop.run(g, structure=S)
    rec["t_run_s"] = time.time() - t0
    RP.log(f"{tag}: ran in {rec['t_run_s']:.0f} s")

    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    n_all = pop.individuals.n
    drop = np.asarray(RP.close_pairs(pop, idx), dtype=np.int64)
    x = np.asarray(pop.individuals.attrs["x"], dtype=float)[idx]
    y = np.asarray(pop.individuals.attrs["y"], dtype=float)[idx]
    cell = CI.cells_of(x, y, grid)
    rec["cohort"] = {"n": int(idx.size), "close_pairs_deg3": int(drop.size),
                     "in_grid_cells": float((cell >= 0).mean())}
    seg = ibd_segments_among(pop, idx, min_cm=BANDS[0][0])
    span = float(np.sum(pop.map.chrom_cm))
    rec["map_cm"] = span
    S_run, P = CI.cell_pair_counts(seg.i, seg.j, np.asarray(seg.length_cm), idx, cell,
                                   grid.n_cells, BANDS, n_all=n_all, drop=drop)
    n_cell = np.bincount(cell[cell >= 0], minlength=grid.n_cells)
    rec["runin"] = CI.cell_statistics(S_run, P, grid, BAND_NAMES, n=n_cell, min_n=a.min_n)
    save()

    if rm is not None:
        K = rm.k
        labels, how = founder_labels(pop, grid, first_structure, rm, K)
        rec["region_map"].update(names=list(rm.names),
                                 cells_per_region=np.bincount(rm.region, minlength=K).tolist(),
                                 founder_labels_from=how)
        rec["founders_per_region"] = np.bincount(labels, minlength=K).tolist()
        A = RA.region_shares_of(pop, labels, K, keep=idx)
        pos = {"i": np.searchsorted(idx, drop // n_all), "j": np.searchsorted(idx, drop % n_all)}
        drop_rows = np.column_stack([pos["i"], pos["j"]])
        sums_cell = RA.place_sums(A, cell, grid.n_cells)
        reg = A.argmax(1)                         # main region of each cohort member
        rec["region_shares"] = {"mean": A.mean(0).tolist(),
                                "mean_by_main_region": [A[reg == r].mean(0).tolist() if (reg == r).any()
                                                        else None for r in range(K)],
                                "cell_sums": sums_cell.to_dict()}
        save()
        if a.demes:
            fi = F.founder_ibd(a.demes, BANDS, t_offset=a.runin, genome_cm=list(pop.map.chrom_cm))
            fst = F.deme_fst(a.demes)
            rec["founder_ibd"] = fi.to_dict()
            rec["founder_fst"] = {"T": fst["T"].tolist(), "fst": fst["fst"].tolist(),
                                  "populations": fst["populations"]}
            E = RA.expected_place_pairs(sums_cell, fi.per_person_pair, drop=drop_rows,
                                        shares=A, place=cell)
            rec["background"] = CI.cell_statistics(E, P, grid, BAND_NAMES, n=n_cell, min_n=a.min_n)
            rec["background_plus_runin"] = CI.cell_statistics(E + S_run, P, grid, BAND_NAMES,
                                                              n=n_cell, min_n=a.min_n)
            sums_reg = RA.place_sums(A, reg, K)
            rec["by_main_region"] = {
                "founder_fst": RA.expected_place_fst(sums_reg, fst["T"], t_offset=a.runin)["fst"].tolist(),
                "background_within_between": RA.within_between_ratio(
                    RA.expected_place_pairs(sums_reg, fi.per_person_pair),
                    RA.place_pair_counts(sums_reg.n)).tolist()}
    rec["t_total_s"] = time.time() - t0
    rec["peak_gb"] = RP.peak_gb()
    save()
    RP.log(f"{tag}: done in {rec['t_total_s']:.0f} s")


if __name__ == "__main__":
    main()
