"""KING 2.3 outputs: ``.kin0`` (``--kinship``), ``.seg`` and ``.segments.gz`` (``--ibdseg``).

Formats are those of KING 2.3.2 as written by the binary on a simulated fileset (tab separated,
4 decimals, ids as in the ``.fam``, rows in sample order with the earlier sample first):

=====================  =====================================================================
``king.kin0``          ``FID1 ID1 FID2 ID2 N_SNP HetHet IBS0 Kinship``
``king.seg``           ``FID1 ID1 FID2 ID2 IBD1Seg IBD2Seg PropIBD InfType``
``king.segments``      ``FID1 ID1 FID2 ID2 IBDType Chr StartMB StopMB StartSNP StopSNP N_SNP
                       Length`` (gzipped; KING's header has an empty field between
                       ``StopSNP`` and ``N_SNP`` that its rows do not, reproduced by default)
=====================  =====================================================================

**``.kin0``** statistics are KING's own moment estimators computed from the exported genotypes
(missing calls included): ``N_SNP`` variants called in both, ``HetHet`` and ``IBS0`` as
proportions, ``Kinship`` the KING-robust between-family estimator; on a simulated fileset they
equal KING's to the printed precision. With ``max_degree`` (KING's ``--degree``) only pairs
with ``Kinship > 2^-(max_degree + 1.5)`` are written. KING scans every pair; here pairs whose
exact (IBD since the founders) kinship is below ``candidate_ratio`` times the threshold are not
computed (``candidates="all"`` computes every pair, up to `ALL_PAIRS_LIMIT` samples). KING's
estimator is noisy with few variants, so on a small fileset it can let unrelated pairs pass the
threshold that this writer leaves out.

**``.seg`` and ``.segments.gz``** come from the exact IBD segments, as unphased IBD1/IBD2 runs
(not from KING's own segment inference from genotypes): runs shorter than ``min_mb`` are
dropped (KING: "Short IBD segments (<3Mb) are not reported/utilized"), and only pairs with at
least one run longer than ``pair_min_mb`` are written ("Sample pairs without any long IBD
segments (>10Mb) are excluded"). ``IBD1Seg`` and ``IBD2Seg`` are base pairs in each state over
the genome span of the exported variants; ``InfType`` follows KING's rules
(`cohort.relatedness.king_infer_type`). A segment's ``StartMB``/``StopMB`` are the positions of
its first and last exported variant.

Withdrawn samples appear under their placeholders, as KING sees them in the genotype files.
KING's ``--ibdseg`` refuses a ``.bed`` whose A1 is not the minor allele: write the PLINK files
with ``VariantScheme(bim_a1="minor")`` to run real KING on the same export.

Every file's settings go to the truth sidecar's ``evidence_profile.json``.
"""

from __future__ import annotations

import gzip
import os
import shutil
from pathlib import Path

import numpy as np

from ..cohort import relatedness as R
from . import evidence as E
from .tables import pair_columns, segment_columns, write_delimited
from .writers import writer

__all__ = ["write_kin0", "kin0_pairs", "write_seg", "write_segments", "ALL_PAIRS_LIMIT",
           "kinship_threshold"]

#: Most samples for which ``candidates="all"`` computes every pair.
ALL_PAIRS_LIMIT = 5000

_F4 = ".4f"


def kinship_threshold(max_degree: int) -> float:
    """KING's lower kinship bound of degree ``max_degree``: ``2^-(max_degree + 1.5)``."""
    return float(2.0 ** -(max_degree + 1.5))


def _gzip(tmp: Path, path: Path) -> None:
    # mtime=0 and no file name in the header: the same export gives byte-identical files
    with open(tmp, "rb") as src, open(path, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    os.unlink(tmp)


def kin0_pairs(ctx, max_degree: int | None = 4, candidates: str = "ibd",
               candidate_ratio: float = 0.5, block_size: int | None = None):
    """KING's between-family statistics of the pairs `write_kin0` would write.

    Returns ``(pi, pj, stats)``: global indices of the kept pairs and a dict with the arrays
    ``N_SNP``, ``HetHet``, ``IBS0`` and ``Kinship`` (same length). Options as in `write_kin0`;
    other writers (e.g. UK Biobank's relatedness file) reuse this and lay the columns out
    their own way.
    """
    if ctx.layout.ids.fid != "iid":
        raise NotImplementedError("king.kin0 writes between-family pairs; with family FIDs KING "
                                  "would split pairs into .kin and .kin0 (use IdScheme(fid='iid'))")
    n = ctx.n
    if candidates == "all" or max_degree is None:
        if max_degree is None and candidates != "all":
            raise ValueError("max_degree=None writes every pair: set candidates='all'")
        if n > ALL_PAIRS_LIMIT:
            raise ValueError(f"candidates='all' is limited to {ALL_PAIRS_LIMIT} samples")
        a, b = np.triu_indices(n, k=1)
        pi, pj = ctx.samples.idx[a], ctx.samples.idx[b]
    elif candidates == "ibd":
        s = E.summary(ctx, 0.0)
        keep = s.kinship >= candidate_ratio * kinship_threshold(max_degree)
        pi, pj = s.i[keep], s.j[keep]
    else:
        raise ValueError(f"candidates must be 'ibd' or 'all', got {candidates!r}")
    km = R.king_moments((g for _, g in ctx.genotype_blocks(block_size=block_size)),
                        ctx.positions(pi), ctx.positions(pj))
    keep = np.ones(pi.size, dtype=bool) if max_degree is None else \
        km["Kinship"] > kinship_threshold(max_degree)
    return pi[keep], pj[keep], {k: km[k][keep] for k in ("N_SNP", "HetHet", "IBS0", "Kinship")}


@writer("king.kin0", kind="pairs")
def write_kin0(ctx, path, *, chrom=None, sex_coding=None, max_degree: int | None = 4,
               candidates: str = "ibd", candidate_ratio: float = 0.5,
               block_size: int | None = None) -> list[Path]:
    """KING ``--kinship [--degree max_degree]`` between-family table (see the module notes).

    Options
    -------
    max_degree : int or None
        Write pairs up to this degree (``--degree``); None writes every pair (needs
        ``candidates="all"``).
    candidates : {"ibd", "all"}
        Which pairs to compute: those whose exact kinship is at least ``candidate_ratio`` times
        the threshold, or all.
    """
    pi, pj, st = kin0_pairs(ctx, max_degree, candidates, candidate_ratio, block_size)
    cols = pair_columns(ctx, pi, pj, st, order="sample")
    p = write_delimited(path, cols, float_format=_F4)
    E.record_profile(ctx, p, {
        "tool": "king", "version": "2.3.2 format", "mode": "kinship", "profile": "king_kin",
        "max_degree": max_degree, "candidates": candidates, "candidate_ratio": candidate_ratio,
        "inclusion_rule": ("all pairs" if max_degree is None else
                           f"Kinship > {kinship_threshold(max_degree):.6g} (2^-(degree+1.5))")})
    return [p]


def _seg_runs(ctx, min_mb: float, pair_min_mb: float):
    """State runs of at least ``min_mb`` (positions at their first and last exported variant)
    of the pairs with a run longer than ``pair_min_mb``."""
    mp = ctx.cohort.pop.genome.map
    st = E.states(ctx, 0.0)
    code = st.chrom.astype(np.int64) + 1
    sbp = R.ticks_to_bp(mp, st.chrom, st.start_tick)
    ebp = R.ticks_to_bp(mp, st.chrom, st.end_tick)
    first, last, count = ctx.variants.span(code, sbp, ebp)
    ok = count > 0
    pos = ctx.variants.pos
    smb = np.where(ok, pos[np.maximum(first, 0)], 0) / 1e6
    emb = np.where(ok, pos[np.maximum(last, 0)], 0) / 1e6
    ok &= (emb - smb) >= min_mb
    n_all = ctx.cohort.pop.individuals.n
    key = st.i * n_all + st.j
    long_keys = np.unique(key[ok & ((emb - smb) > pair_min_mb)])
    ok &= np.isin(key, long_keys)
    return st, ok, sbp, ebp, smb, emb


@writer("king.seg", kind="pairs")
def write_seg(ctx, path, *, chrom=None, sex_coding=None, min_mb: float = 3.0,
              pair_min_mb: float = 10.0) -> list[Path]:
    """KING ``--ibdseg`` pair table (see the module notes)."""
    st, ok, _, _, smb, emb = _seg_runs(ctx, min_mb, pair_min_mb)
    n_all = ctx.cohort.pop.individuals.n
    key = st.i[ok] * n_all + st.j[ok]
    keys, inv = np.unique(key, return_inverse=True)
    ln = (emb - smb)[ok] * 1e6
    state = st.state[ok]
    span = E.span_bp(ctx)
    i1 = np.bincount(inv[state == 1], weights=ln[state == 1], minlength=keys.size) / span
    i2 = np.bincount(inv[state == 2], weights=ln[state == 2], minlength=keys.size) / span
    cols = pair_columns(ctx, keys // n_all, keys % n_all,
                        {"IBD1Seg": i1, "IBD2Seg": i2, "PropIBD": i1 / 2 + i2,
                         "InfType": R.king_infer_type(i1, i2)}, order="sample")
    p = write_delimited(path, cols, float_format=_F4)
    E.record_profile(ctx, p, {
        "tool": "king", "version": "2.3.2 format", "mode": "ibdseg", "profile": "king_seg",
        "min_mb": min_mb, "pair_min_mb": pair_min_mb, "span_mb": span / 1e6,
        "inclusion_rule": f"pairs with an IBD segment longer than {pair_min_mb} Mb "
                          f"(segments shorter than {min_mb} Mb ignored)"})
    return [p]


@writer("king.segments", kind="segments")
def write_segments(ctx, path, *, chrom=None, sex_coding=None, min_mb: float = 3.0,
                   pair_min_mb: float = 10.0, header_quirk: bool = True) -> list[Path]:
    """KING ``--ibdseg`` segment table, gzipped (see the module notes)."""
    st, ok, _, _, smb, emb = _seg_runs(ctx, min_mb, pair_min_mb)
    i, j, _ = E.canonical(ctx, st.i[ok], st.j[ok], "sample")
    code = st.chrom[ok].astype(np.int64) + 1
    s_bp = np.rint(smb[ok] * 1e6).astype(np.int64)
    e_bp = np.rint(emb[ok] * 1e6).astype(np.int64)
    kind = np.where(st.state[ok] == 2, "IBD2", "IBD1")
    cols = segment_columns(ctx, i, j, code, s_bp, e_bp,
                           {"IBDType": kind, "StartMB": s_bp / 1e6, "StopMB": e_bp / 1e6,
                            "Length": (e_bp - s_bp) / 1e6}, order="sample")
    names = ["FID1", "ID1", "FID2", "ID2", "IBDType", "Chr", "StartMB", "StopMB", "StartSNP",
             "StopSNP", "N_SNP", "Length"]
    cols = {k: cols[k] for k in names}
    fmt = {"StartMB": ".3f", "StopMB": ".3f", "Length": ".1f"}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    from .tables import format_column

    out = [format_column(cols[k], "NA", fmt.get(k)) for k in names]
    head = names[:10] + ([""] if header_quirk else []) + names[10:]
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(head) + "\n")
        for row in zip(*out):
            fh.write("\t".join(row) + "\n")
    _gzip(tmp, path)
    E.record_profile(ctx, path, {
        "tool": "king", "version": "2.3.2 format", "mode": "ibdseg segments",
        "profile": "segments", "min_mb": min_mb, "pair_min_mb": pair_min_mb, "units": "Mb",
        "header_quirk": header_quirk,
        "inclusion_rule": f"IBD1/IBD2 runs of at least {min_mb} Mb of pairs with a run longer "
                          f"than {pair_min_mb} Mb"})
    return [path]
