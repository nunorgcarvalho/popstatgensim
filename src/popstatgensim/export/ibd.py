"""IBD segment files from the exact segments: hap-IBD's ``.ibd.gz`` and a long segment table.

=====================  =====================================================================
``hapibd.ibd``         hap-IBD's output, per chromosome (``{chrom}`` in the path), gzipped
                       when the path ends in ``.gz``, no header, tab separated:
                       ``sample1 hap1 sample2 hap2 chrom start end cM`` (haplotype 1 or 2,
                       base-pair start and end, length in cM)
``ibd.segments``       one table with a header: ``id1 hap1 id2 hap2 chrom start_bp end_bp
                       start_cm end_cm ibd_type p_ibd`` (pedImpute's ``segments`` input);
                       ``level="haplotype"`` gives haplotype segments (``ibd_type`` NA),
                       ``level="state"`` unphased IBD1/IBD2 runs (haplotypes NA)
=====================  =====================================================================

Segments are exact (IBD since the founders), merged where contiguous and cut at chromosome
ends (`cohort.relatedness.ibd_segments_among`), and kept when at least ``min_cm`` long (hap-IBD's
default output threshold is 2 cM; h2est runs it at 4). Haplotype 1 is the maternal one (the
first allele of a phased genotype in this package's convention). Base-pair positions are
interpolated on the simulated map. Pairs are in sample order (``order="sample"``) or with
``id1 <= id2`` as strings (``order="string"``); a pair's haplotype columns move with its ids.

On a site-resolution store (``genome_resolution: "site"`` in the export manifest; an
effectively unlinked map, see `genome.MosaicStore`), segment ends lie midway between adjacent
sites rather than at the true crossover positions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..cohort import relatedness as R
from . import evidence as E
from .king import _gzip
from .tables import pair_columns, write_delimited
from .writers import writer

__all__ = ["write_hapibd", "write_segment_table"]


def _hap_rows(ctx, min_cm: float, order: str, chrom: int | None = None):
    s = E.segments(ctx, min_cm)
    sel = np.ones(s.n, dtype=bool) if chrom is None else s.chrom == chrom - 1
    i, j, swap = E.canonical(ctx, s.i[sel], s.j[sel], order)
    hi, hj = s.hap_i[sel], s.hap_j[sel]
    hi, hj = np.where(swap, hj, hi), np.where(swap, hi, hj)
    return s, sel, i, j, hi, hj


@writer("hapibd.ibd", kind="segments", chromosome=True)
def write_hapibd(ctx, path, *, chrom=None, sex_coding=None, min_cm: float = 2.0,
                 order: str = "sample") -> list[Path]:
    """hap-IBD ``.ibd`` file of one chromosome (see the module notes)."""
    mp = ctx.cohort.pop.genome.map
    s, sel, i, j, hi, hj = _hap_rows(ctx, min_cm, order, chrom)
    c = s.chrom[sel]
    start = R.ticks_to_bp(mp, c, s.start_tick[sel])
    end = R.ticks_to_bp(mp, c, s.end_tick[sel])
    label = np.full(i.size, ctx.chrom_label(chrom), dtype=object)
    cols = pair_columns(ctx, i, j, {"hap1": hi.astype(np.int64) + 1,
                                    "hap2": hj.astype(np.int64) + 1, "chrom": label,
                                    "start": start, "end": end, "cM": s.length_cm[sel]},
                        order=order, fid=False, names=("sample1", "sample2"))
    cols = {k: cols[k] for k in ("sample1", "hap1", "sample2", "hap2", "chrom", "start", "end",
                                 "cM")}
    path = Path(path)
    gz = path.name.endswith(".gz")
    tmp = path.with_name(path.name + ".tmp") if gz else path
    write_delimited(tmp, cols, header=False, float_format=".3f")
    if gz:
        _gzip(tmp, path)
    E.record_profile(ctx, path, {
        "tool": "hap-ibd", "mode": "ibd", "profile": "segments", "phased": True,
        "min_cm": min_cm, "inclusion_rule": f"haplotype segments of at least {min_cm} cM"})
    return [path]


@writer("ibd.segments", kind="segments")
def write_segment_table(ctx, path, *, chrom=None, sex_coding=None, min_cm: float = 2.0,
                        level: str = "haplotype", order: str = "string") -> list[Path]:
    """Long IBD segment table of all chromosomes (see the module notes)."""
    mp = ctx.cohort.pop.genome.map
    if level == "haplotype":
        s, sel, i, j, hi, hj = _hap_rows(ctx, min_cm, order)
        c, st, en = s.chrom[sel], s.start_tick[sel], s.end_tick[sel]
        scm, ecm = s.start_cm[sel], s.end_cm[sel]
        h1 = (hi.astype(np.float64) + 1)
        h2 = (hj.astype(np.float64) + 1)
        kind = np.full(i.size, np.nan)
    elif level == "state":
        r = E.states(ctx, min_cm)
        i, j, _ = E.canonical(ctx, r.i, r.j, order)
        c, st, en, scm, ecm = r.chrom, r.start_tick, r.end_tick, r.start_cm, r.end_cm
        h1 = h2 = np.full(i.size, np.nan)
        kind = r.state.astype(np.float64)
    else:
        raise ValueError(f"level must be 'haplotype' or 'state', got {level!r}")
    label = np.array([ctx.chrom_label(x + 1) for x in c.tolist()], dtype=object)
    cols = pair_columns(ctx, i, j, {
        "hap1": h1, "hap2": h2, "chrom": label, "start_bp": R.ticks_to_bp(mp, c, st),
        "end_bp": R.ticks_to_bp(mp, c, en), "start_cm": scm, "end_cm": ecm,
        "ibd_type": kind, "p_ibd": np.ones(i.size)}, order=order, fid=False,
        names=("id1", "id2"))
    cols = {k: cols[k] for k in ("id1", "hap1", "id2", "hap2", "chrom", "start_bp", "end_bp",
                                 "start_cm", "end_cm", "ibd_type", "p_ibd")}
    fmt = lambda v: str(int(v)) if float(v).is_integer() else format(v, ".4f")  # noqa: E731
    p = write_delimited(path, cols, float_format=fmt)
    E.record_profile(ctx, p, {
        "tool": "simulation", "mode": f"exact {level} segments", "profile": "segments",
        "phased": level == "haplotype", "min_cm": min_cm,
        "inclusion_rule": (f"haplotype segments of at least {min_cm} cM" if level == "haplotype"
                           else f"IBD1/IBD2 runs from haplotype segments of at least {min_cm} cM")})
    return [p]

