"""PLINK 1 binary genotype export (``.bed`` / ``.bim`` / ``.fam``).

The ``.bed`` is written by streaming `GenotypeView.packed_bed` over blocks of sites, so the
dense genotype matrix is never held: memory is one block of packed genotypes (about 64 MB).

Conventions (design section 10):

* ``.bed``: SNP-major, magic ``6c 1b 01``; the dosage counts allele ``"A"``, which is A1 (the
  first allele column of the ``.bim``): ``00`` = two copies of A, ``10`` = one, ``11`` = none.
  No missing calls.
* ``.bim``: chromosome code (the map's chromosome index + 1), site name ``"s<site index>"`` (as
  in `cohort.records.site_names`, `SumStats.to_ldsc` and the bundle's ``variants.tsv``),
  position in cM from the chromosome's start, base-pair position, A1 = ``A``, A2 = ``C``.
* ``.fam``: FID, IID, PAT, MAT, SEX, phenotype ``-9``; ids as in `popstatgensim.io.ids`
  (parents only when exported too, by default: PLINK treats any non-zero parent as present).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .ids import DEFAULT_PREFIX, resolve, sample_table

__all__ = ["write_plink", "write_bed", "write_bim", "write_fam", "BED_MAGIC"]

BED_MAGIC = b"\x6c\x1b\x01"

#: Bytes of packed genotypes per streamed block.
_BLOCK_BYTES = 2**26

# A1 dosage summed over the four 2-bit codes of a .bed byte (00 -> 2, 10 -> 1, 11 -> 0, 01 -> 0)
_DOSE = np.array([2, 0, 1, 0], dtype=np.int64)
_BYTE_DOSE = (_DOSE[np.arange(256) & 3] + _DOSE[(np.arange(256) >> 2) & 3]
              + _DOSE[(np.arange(256) >> 4) & 3] + _DOSE[(np.arange(256) >> 6) & 3])


def write_bed(view, path, *, block_size: int | None = None) -> np.ndarray:
    """Write ``view`` as a PLINK ``.bed`` file, streaming; returns the in-sample frequency of
    allele ``"A"`` at each site ((m,) float64, computed from the written bytes)."""
    n, m = view.n, view.m
    nb = (n + 3) // 4
    w = max(1, _BLOCK_BYTES // max(nb, 1)) if block_size is None else int(block_size)
    if w < 1:
        raise ValueError("block_size must be positive")
    pad = 4 * nb - n
    counts = np.empty(m, dtype=np.int64)
    with open(path, "wb") as fh:
        fh.write(BED_MAGIC)
        for a in range(0, m, w):
            b = min(m, a + w)
            packed = view.subset(sites=slice(a, b)).packed_bed()
            fh.write(packed.tobytes())
            counts[a:b] = _BYTE_DOSE[packed].sum(axis=1) - 2 * pad
    return counts / (2.0 * n)


def write_bim(view, path) -> None:
    """Write the ``.bim`` of ``view``'s sites."""
    mp = view.store.map
    s = view.sites
    chrom = (np.asarray(mp.chrom)[s] + 1).tolist()
    cm = np.asarray(mp.pos_cm)[s].tolist()
    bp = np.asarray(mp.pos_bp)[s].tolist()
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(f"{c}\ts{i}\t{x!r}\t{p}\tA\tC\n"
                      for c, i, x, p in zip(chrom, s.tolist(), cm, bp))


def write_fam(table: dict, path) -> None:
    """Write a ``.fam`` from `ids.sample_table` columns."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(f"{f} {i} {p} {m} {s} -9\n" for f, i, p, m, s in
                      zip(table["FID"].tolist(), table["IID"].tolist(), table["PAT"].tolist(),
                          table["MAT"].tolist(), table["SEX"].tolist()))


def write_plink(data, prefix, *, sites=None, pop=None, id_prefix: str = DEFAULT_PREFIX,
                fid="sibship", parents: str = "in_export", by_chromosome: bool = False,
                block_size: int | None = None) -> list[str]:
    """Write genotypes as PLINK 1 ``<prefix>.bed/.bim/.fam``.

    Parameters
    ----------
    data : Cohort or GenotypeView
        A cohort gives the ``.fam`` its families, parents and sexes; a bare `GenotypeView` has
        none (FID = IID, parents ``0``, sex ``0``) unless ``pop`` is given.
    prefix : path
        Output prefix. With ``by_chromosome=True`` one file set per chromosome is written as
        ``<prefix><code>.bed/.bim/.fam`` (e.g. ``prefix="genotypes/chr"`` gives
        ``genotypes/chr1.bed``, ...), with the same ``.fam`` in each.
    sites : optional
        Global site indices of a cohort to write (default all; a view writes its own sites).
    pop : Population, optional
        The population of a bare `GenotypeView`.
    id_prefix, fid, parents : see `popstatgensim.io.ids`
        By default parental ids are written only for parents that are exported too, so PLINK
        sees the others as founders.
    block_size : int, optional
        Sites per streamed block (default: about 64 MB of packed genotypes).

    Returns
    -------
    list of str
        The paths written.
    """
    pop, idx, view = resolve(data, pop)
    if sites is not None:
        if view is not getattr(data, "genotypes", None):
            raise ValueError("sites= selects sites of a cohort; subset a GenotypeView instead")
        view = data.view(sites)
    table = sample_table(pop, idx, id_prefix, fid, parents)
    prefix = os.fspath(prefix)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    parts = [(prefix, view)]
    if by_chromosome:
        bounds = view.chrom_bounds
        chrom = np.asarray(view.store.map.chrom)[view.sites]
        parts = [(f"{prefix}{int(chrom[a]) + 1}", view.subset(sites=slice(int(a), int(b))))
                 for a, b in zip(bounds[:-1], bounds[1:])]
    out = []
    for pre, v in parts:
        write_bed(v, pre + ".bed", block_size=block_size)
        write_bim(v, pre + ".bim")
        write_fam(table, pre + ".fam")
        out += [pre + ".bed", pre + ".bim", pre + ".fam"]
    return out
