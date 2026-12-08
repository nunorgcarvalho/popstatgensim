"""Reading published genetic maps (sex-averaged or sex-specific) into a `GenomeMap`.

The files are text tables with one row per marker and a header line: whitespace-separated
columns, of which one is the physical position (bp) and one the cumulative genetic position
(cM). The default columns fit both

* Bherer et al. (2017, Nat Commun 8:14994; github.com/cbherer/Bherer_etal_SexualDimorphismRecombination,
  ``Refined_genetic_map_b37/{female,male,sexavg}_chr{1..22}.txt``: ``chr pos rate cM``), and
* the HapMap II GRCh37 map (``genetic_map_GRCh37_chr{1..22}.txt``:
  ``Chromosome Position(bp) Rate(cM/Mb) Map(cM)``).

Sex-specific maps are read as separate female and male maps (form (a) of `GenomeMap`): two
files per chromosome, or one file with two cM columns (call `read_genetic_map` once per column
and pass the knots to `GenomeMap.from_genetic_maps`). The sex-averaged map is their mean. A
sex-averaged map plus a ratio per site (form (b)) goes through `GenomeMap.with_sex_ratios`.

A copy of the Bherer et al. b37 maps is under ``/n/groups/price/nuno/resources/gmap/Bherer2017_b37``
on O2 (see its README). For a quick sex-specific map without files, use
`GenomeMap.with_sex_ratio` instead (one genome-wide female-to-male ratio).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..genome.map import GenomeMap

__all__ = ["read_genetic_map", "load_genetic_maps"]


def read_genetic_map(path, pos_col: int = 1, cm_col: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """``(pos_bp, cm)`` of one chromosome's genetic map file (module notes).

    Lines whose position column is not a number (headers) are skipped; ``pos_col`` and
    ``cm_col`` are 0-based column indices. Positions must increase and cM must not decrease.
    """
    pos, cm = [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) <= max(pos_col, cm_col):
                continue
            try:
                p, c = float(parts[pos_col]), float(parts[cm_col])
            except ValueError:
                continue
            pos.append(p)
            cm.append(c)
    if not pos:
        raise ValueError(f"{path}: no map rows found")
    pos_bp = np.rint(np.asarray(pos)).astype(np.int64)
    cm_arr = np.asarray(cm, dtype=np.float64)
    if np.any(np.diff(pos_bp) <= 0):
        raise ValueError(f"{path}: positions must be strictly increasing")
    if np.any(np.diff(cm_arr) < 0):
        raise ValueError(f"{path}: cM must be non-decreasing")
    return pos_bp, cm_arr


def load_genetic_maps(directory, *, n_sites: int | None = None, sites=None,
                      chroms=range(1, 23), pattern: str = "{sex}_chr{chrom}.txt",
                      average: str | None = None, female: str | None = "female",
                      male: str | None = "male", pos_col: int = 1, cm_col: int = 3) -> GenomeMap:
    """A `GenomeMap` from per-chromosome genetic map files in ``directory``.

    File names are ``pattern.format(sex=<label>, chrom=<chrom>)`` for each of ``chroms`` and
    each label given (``average``, ``female``, ``male``; ``None`` skips one). The defaults
    read Bherer et al. (2017)'s ``Refined_genetic_map_b37`` directory as a sex-specific map
    (its sex-averaged map is the mean of the female and male maps, which is how Bherer et al.'s
    ``sexavg`` files are built). For a sex-averaged map only, give ``average`` and
    ``female=male=None`` (e.g. ``average="sexavg"``, or HapMap II with
    ``pattern="genetic_map_GRCh37_chr{chrom}.txt"``). ``n_sites`` / ``sites`` place the sites (see
    `GenomeMap.from_genetic_maps`; chromosome ``c`` of ``sites`` is ``chroms[c]``).
    """
    root = Path(directory)
    chroms = list(chroms)

    def read(label):
        if label is None:
            return None
        return [read_genetic_map(root / pattern.format(sex=label, chrom=c), pos_col, cm_col)
                for c in chroms]

    return GenomeMap.from_genetic_maps(read(average), read(female), read(male),
                                       n_sites=n_sites, sites=sites)
