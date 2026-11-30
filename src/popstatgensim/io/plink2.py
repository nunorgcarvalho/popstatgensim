"""PLINK 2 genotype export (``.pgen`` / ``.pvar`` / ``.psam``), the bundle's default format.

The ``.pgen`` is written with ``pgenlib`` (optional dependency, ``pip install
'popstatgensim[export]'``) by streaming `GenotypeView` blocks of sites, so the dense genotype
matrix is never held. Sites, ids, chromosome codes, centimorgans and the sample table are exactly
those of `popstatgensim.io.plink.write_plink`; only the container differs.

Allele orientation
------------------
popstatgensim's dosage counts allele ``"A"``, the effect allele of every simulated effect,
summary statistic and score weight. The files are written so that **ALT = ``A``** and **REF =
``C``** (``.pvar``), and a stored genotype value is the number of ALT copies (0, 1, 2; no
missing calls). This is verified, not assumed:

* ``pgenlib.PgenWriter.append_biallelic`` stores, per variant, the number of ALT alleles, and
  PLINK 2 reads it back as ALT. Checked with plink2 (v2.0.0-a.7.1): on a file whose ``A``
  frequency is 0.8, ``plink2 --pfile ... --freq`` reports ``ALT_FREQS = 0.8`` with REF ``C``,
  ALT ``A``; ``--glm ... omit-ref`` tests allele ``A`` and returns a beta of the same sign as
  the simulated effect of ``A``; ``--score`` with a weight file naming allele ``A`` gives
  scores equal to the weight times the ``A`` dosage.
* Relation to `write_plink`: there A1 = ``A`` (the counted allele, first allele column of the
  ``.bim``) and A2 = ``C``. PLINK 2 reads a ``.bed`` with A1 as ALT and A2 as REF, so
  ``plink2 --bfile x --make-pgen`` produces the same alleles as this writer, and
  ``plink2 --pfile y --make-bed`` gives back A1 = ``A``. Effects from the two file sets agree
  in sign and size.

**Caveat on PLINK 2 defaults.** PLINK 2 does not test or count ALT by default in every command:

* ``--glm`` by default reports the effect of the **non-major** allele (``A1`` column), which is
  ``C`` at sites where ``A`` is the major allele, flipping the sign of the effect of ``A``
  relative to the simulator's truth.
* ``--export A`` likewise counts the non-major allele unless ``--export-allele`` is given.
* ``--freq`` (``ALT_FREQS``), ``--score`` (allele named in the weight file; the score file's
  allele column must be ``A``) and ``--make-bed`` (A1 = ALT) follow ALT / the named allele.
* ``.pvar`` REF is not a genome reference: PLINK 2 reports ``PROVISIONAL_REF?`` = ``Y``.

**Keeping effect signs aligned.** `write_pgen` also writes ``<prefix>.counted.tsv``: one line per
site, no header, ``s<site index>`` and the counted allele ``A`` (tab separated; PLINK 2 would read
a header line as an unknown variant). With it, these invocations give effects, dosages and
scores of allele ``A``, the simulator's effect allele (checked against plink2 v2.0.0-a.7.1 in
the tests)::

    # association: always test ALT = A (the A1 column of the output is A at every site)
    plink2 --pfile <prefix> --pheno <phenotypes> --glm omit-ref --out <out>
    # dosage matrix (.raw), counting A at every site (columns s<i>_A)
    plink2 --pfile <prefix> --export A --export-allele <prefix>.counted.tsv --out <out>
    # polygenic score from per-allele weights of A (columns: ID, allele A, weight)
    plink2 --pfile <prefix> --score <weights> 1 2 3 cols=+scoresums --out <out>

The same file works for a PLINK 1 file set of `write_plink` (``--bfile`` in place of
``--pfile``), and in PLINK 1.9 as ``--a1-allele <prefix>.counted.tsv`` or ``--recode A
--recode-allele <prefix>.counted.tsv``.

``.pvar``: ``#CHROM POS ID REF ALT CM`` (chromosome code = the map's chromosome index + 1, bp
position, ``s<site index>``, ``C``, ``A``, cM from the chromosome start). ``.psam``:
``#FID IID PAT MAT SEX`` with the ids and the ``parents=`` rule of `popstatgensim.io.ids`.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..core.errors import require
from .ids import DEFAULT_PREFIX, resolve, sample_table

__all__ = ["write_counted", "write_pgen", "write_pvar", "write_psam"]


def write_pvar(view, path) -> None:
    """Write the ``.pvar`` of ``view``'s sites (REF ``C``, ALT ``A``, plus a ``CM`` column)."""
    mp = view.store.map
    s = view.sites
    chrom = (np.asarray(mp.chrom)[s] + 1).tolist()
    cm = np.asarray(mp.pos_cm)[s].tolist()
    bp = np.asarray(mp.pos_bp)[s].tolist()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tCM\n")
        fh.writelines(f"{c}\t{p}\ts{i}\tC\tA\t{x!r}\n"
                      for c, i, x, p in zip(chrom, s.tolist(), cm, bp))


def write_counted(view, path) -> None:
    """Write the counted-allele file of ``view``'s sites: ``s<site index>`` and ``A`` per line,
    tab separated, no header (``plink2 --export-allele``; see the module notes)."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(f"s{i}\tA\n" for i in np.asarray(view.sites).tolist())


def write_psam(table: dict, path) -> None:
    """Write a ``.psam`` from `ids.sample_table` columns."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("#FID\tIID\tPAT\tMAT\tSEX\n")
        fh.writelines(f"{f}\t{i}\t{p}\t{m}\t{s}\n" for f, i, p, m, s in
                      zip(table["FID"].tolist(), table["IID"].tolist(), table["PAT"].tolist(),
                          table["MAT"].tolist(), table["SEX"].tolist()))


def write_pgen_file(view, path, *, block_size: int | None = None) -> np.ndarray:
    """Write ``view`` as a ``.pgen`` (ALT = ``A`` dosage), streaming; returns the in-sample
    frequency of allele ``"A"`` at each site ((m,) float64, from the streamed counts)."""
    pgenlib = require("pgenlib", "export")
    n, m = view.n, view.m
    if n < 1 or m < 1:
        raise ValueError("a .pgen needs at least one individual and one site")
    counts = np.empty(m, dtype=np.int64)
    w = pgenlib.PgenWriter(os.fsencode(os.fspath(path)), n, m)
    try:
        for sl, x in view.blocks(block_size, standardize=False, dtype=np.uint8):
            g = np.ascontiguousarray(x.T, dtype=np.int8)         # (sites, n), ALT = A copies
            w.append_biallelic_batch(g)
            counts[sl] = g.sum(axis=1, dtype=np.int64)
    finally:
        w.close()
    return counts / (2.0 * n)


def write_pgen(data, prefix, *, sites=None, pop=None, id_prefix: str = DEFAULT_PREFIX,
               fid="sibship", parents: str = "in_export", by_chromosome: bool = False,
               block_size: int | None = None) -> list[str]:
    """Write genotypes as PLINK 2 ``<prefix>.pgen/.pvar/.psam`` and the counted-allele file
    ``<prefix>.counted.tsv`` (see the module notes for the allele orientation, ALT = ``A`` = the
    dosage counted everywhere in popstatgensim, and for the plink2 invocations that keep effect
    signs aligned with the simulator: ``--glm omit-ref`` and ``--export A --export-allele
    <prefix>.counted.tsv``).

    Parameters
    ----------
    data : Cohort or GenotypeView
        A cohort gives the ``.psam`` its families, parents and sexes; a bare `GenotypeView` has
        none (FID = IID, parents ``0``, sex ``0``) unless ``pop`` is given.
    prefix : path
        Output prefix. With ``by_chromosome=True`` one file set per chromosome is written as
        ``<prefix><code>.pgen/.pvar/.psam/.counted.tsv`` (e.g. ``prefix="genotypes/chr"`` gives
        ``genotypes/chr1.pgen``, ...), with the same ``.psam`` in each.
    sites : optional
        Global site indices of a cohort to write (default all; a view writes its own sites).
    pop : Population, optional
        The population of a bare `GenotypeView`.
    id_prefix, fid, parents : see `popstatgensim.io.ids`
        By default parental ids are written only for parents that are exported too.
    block_size : int, optional
        Sites per streamed block (default: about 128 MiB of uint8 genotypes, at most 8192 sites).

    Returns
    -------
    list of str
        The paths written.

    Raises
    ------
    OptionalDependencyError
        If ``pgenlib`` is not installed (``pip install 'popstatgensim[export]'``).
    """
    require("pgenlib", "export")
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
        write_pgen_file(v, pre + ".pgen", block_size=block_size)
        write_pvar(v, pre + ".pvar")
        write_psam(table, pre + ".psam")
        write_counted(v, pre + ".counted.tsv")
        out += [pre + ".pgen", pre + ".pvar", pre + ".psam", pre + ".counted.tsv"]
    return out
