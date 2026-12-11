"""PLINK genotype writers: ``plink1`` (``.bed/.bim/.fam``) and ``plink2`` (``.pgen/.pvar/.psam``).

Both stream `ExportContext.genotype_blocks`, so they carry the same missing calls, ids, alleles
and sexes. Sex is in PLINK coding (1 male, 2 female, 0 unknown), fixed by the formats.

``plink1``
    ``.bed``: SNP-major, missing calls as ``01``; it counts the ``.bim``'s A1, which is ALT
    (`VariantScheme.bim_a1="alt"`, as ``plink2 --make-bed`` writes) or the in-sample minor
    allele (``"minor"``, as PLINK 1.9 writes; ties keep ALT). ``.bim``: chromosome label, id,
    cM (``0`` or the map, `VariantScheme.bim_cm`), bp, A1, A2. ``.fam``: FID IID PAT MAT SEX
    PHENO (PHENO = `MissingCodes.fam_phenotype`). Options: ``parents`` (``"none"``, the default,
    as in biobank releases, or ``"in_export"``: a parent's IID when that parent is exported).
``plink2``
    ``.pgen`` through ``pgenlib`` (extra ``export``); the stored value is the ALT count, missing
    calls stored as missing. ``.pvar``: ``#CHROM POS ID REF ALT`` (plus ``CM`` with option
    ``cm=True``). ``.psam``: ``#FID IID SEX`` (option ``fid=False``: ``#IID SEX``; option
    ``parents="in_export"`` adds ``PAT MAT``).

    Option ``phased=True`` writes the hardcalls with phase (every call phased, pgenlib
    ``hardcall_phase_present``): the first allele of a genotype is the maternal haplotype and the
    second the paternal one, the same convention as the haplotype 1 / haplotype 2 of
    `hapibd.ibd` (export/ibd.py; "0|1" is maternal 0, paternal 1). A missing call is missing on
    both haplotypes. plink2 ``--export vcf`` then writes ``maternal|paternal``.

With ``{chrom}`` in the output path each chromosome gets its own file set (the sample file is
the same in each).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..core.errors import require
from .coding import PLINK_SEX
from .context import MISSING_DOSAGE
from .tables import write_delimited
from .writers import writer

__all__ = ["write_plink1", "write_plink2", "BED_MAGIC", "pack_bed"]

BED_MAGIC = b"\x6c\x1b\x01"

# 2-bit .bed code of an A1 dosage: 0 -> 11, 1 -> 10, 2 -> 00; missing -> 01
_CODE = np.array([0b11, 0b10, 0b00], dtype=np.uint8)


def pack_bed(d: np.ndarray) -> np.ndarray:
    """(w, ceil(n/4)) uint8 ``.bed`` bytes of an (n, w) int8 A1-dosage block (-9 missing)."""
    n, w = d.shape
    miss = d == MISSING_DOSAGE
    codes = _CODE[np.where(miss, 0, d).astype(np.intp)]
    codes[miss] = 0b01
    nb = (n + 3) // 4
    c = np.zeros((w, 4 * nb), dtype=np.uint8)
    c[:, :n] = codes.T                     # padding codes are 00, as PLINK writes
    c = c.reshape(w, nb, 4)
    return (c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)).astype(np.uint8)


def _slice(ctx, chrom) -> slice:
    return slice(0, ctx.m) if chrom is None else ctx.variants.slice_of(chrom)


def _parents(ctx, parents: str):
    if parents == "none":
        z = np.full(ctx.n, ctx.layout.missing.parent)
        return z, z
    if parents == "in_export":
        return ctx.parent_ids("father"), ctx.parent_ids("mother")
    raise ValueError(f"parents must be 'none' or 'in_export', got {parents!r}")


def _sibling(ctx, template: str, chrom) -> str:
    """Path of a ``bim_path``/``fam_path`` template under the export root (``{chrom}`` optional)."""
    if "{chrom}" in template:
        return os.fspath(ctx.path(template, chrom))
    return os.fspath(ctx.path(template))


def _a1_is_ref(ctx, sl: slice) -> np.ndarray:
    """(w,) bool: sites whose ``.bim`` A1 is REF (``bim_a1="minor"`` and ALT is major)."""
    if ctx.layout.variants.bim_a1 == "alt":
        return np.zeros(sl.stop - sl.start, dtype=bool)
    alt = np.zeros(sl.stop - sl.start)
    obs = np.zeros(sl.stop - sl.start)
    for part, g in ctx.genotype_blocks(sl):
        ok = g != MISSING_DOSAGE
        alt[part.start - sl.start:part.stop - sl.start] = np.where(ok, g, 0).sum(axis=0)
        obs[part.start - sl.start:part.stop - sl.start] = 2 * ok.sum(axis=0)
    return alt > obs / 2


@writer("plink1", kind="genotypes", sex="plink", chromosome=True)
def write_plink1(ctx, path, *, chrom=None, sex_coding=PLINK_SEX, parents: str = "none",
                 block_size: int | None = None, bim_path: str | None = None,
                 fam_path: str | None = None, fam_phenotype: str | None = None) -> list[Path]:
    """Write ``<path>.bed/.bim/.fam`` (see the module notes)."""
    path = os.fspath(path)
    bim = path + ".bim" if bim_path is None else _sibling(ctx, bim_path, chrom)
    fam = path + ".fam" if fam_path is None else _sibling(ctx, fam_path, chrom)
    sl = _slice(ctx, chrom)
    flip = _a1_is_ref(ctx, sl)
    with open(path + ".bed", "wb") as fh:
        fh.write(BED_MAGIC)
        for part, g in ctx.genotype_blocks(sl, block_size):
            f = flip[part.start - sl.start:part.stop - sl.start]
            if f.any():
                g[:, f] = np.where(g[:, f] == MISSING_DOSAGE, MISSING_DOSAGE, 2 - g[:, f])
            fh.write(pack_bed(g).tobytes())
    v = ctx.variants
    ref, alt = v.ref[sl], v.alt[sl]
    cm = v.cm[sl] if ctx.layout.variants.bim_cm == "map" else np.zeros(sl.stop - sl.start,
                                                                         dtype=np.int64)
    write_delimited(bim, {"chrom": v.label[sl], "id": v.id[sl], "cm": cm, "pos": v.pos[sl],
                          "a1": np.where(flip, ref, alt), "a2": np.where(flip, alt, ref)},
                    header=False)
    pat, mat = _parents(ctx, parents)
    s = ctx.samples
    write_delimited(fam, {
        "FID": s.fid, "IID": s.iid, "PAT": pat, "MAT": mat,
        "SEX": sex_coding.encode(s.sex, ctx.layout.missing.table),
        "PHENO": np.full(ctx.n, ctx.layout.missing.fam_phenotype if fam_phenotype is None
                         else fam_phenotype)}, sep=" ", header=False)
    out = [Path(path + ".bed"), Path(bim)]
    # one .fam shared by all chromosomes is written (identically) by each call but listed once
    if "{chrom}" in (fam_path or "{chrom}") or chrom is None or chrom == ctx.chromosomes()[0]:
        out.append(Path(fam))
    return out


@writer("plink2", kind="genotypes", sex="plink", chromosome=True)
def write_plink2(ctx, path, *, chrom=None, sex_coding=PLINK_SEX, fid: bool = True,
                 parents: str = "none", cm: bool = False, phased: bool = False,
                 block_size: int | None = None) -> list[Path]:
    """Write ``<path>.pgen/.pvar/.psam`` (see the module notes; needs ``pgenlib``)."""
    pgenlib = require("pgenlib", "export")
    path = os.fspath(path)
    sl = _slice(ctx, chrom)
    w = pgenlib.PgenWriter(os.fsencode(path + ".pgen"), ctx.n, variant_ct=sl.stop - sl.start,
                           hardcall_phase_present=phased)
    try:
        if phased:
            for _, h in ctx.haplotype_blocks(sl, block_size):
                # (w, 2n) alleles, sample-major: maternal, paternal; -9 on both when missing
                a = np.ascontiguousarray(h.transpose(2, 0, 1).reshape(h.shape[2], -1),
                                         dtype=np.int32)
                w.append_alleles_batch(a, all_phased=True)
        else:
            for _, g in ctx.genotype_blocks(sl, block_size):
                w.append_biallelic_batch(np.ascontiguousarray(g.T))
    finally:
        w.close()
    v = ctx.variants
    cols = {"#CHROM": v.label[sl], "POS": v.pos[sl], "ID": v.id[sl], "REF": v.ref[sl],
            "ALT": v.alt[sl]}
    if cm:
        cols["CM"] = v.cm[sl]
    write_delimited(path + ".pvar", cols)
    s = ctx.samples
    cols = {"#FID": s.fid, "IID": s.iid} if fid else {"#IID": s.iid}
    if parents != "none":
        cols["PAT"], cols["MAT"] = _parents(ctx, parents)
    cols["SEX"] = sex_coding.encode(s.sex, "NA")
    write_delimited(path + ".psam", cols)
    return [Path(path + e) for e in (".pgen", ".pvar", ".psam")]
