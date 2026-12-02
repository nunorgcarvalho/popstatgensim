"""Out-of-package writers for the export interface tests (one per row kind, named in layouts as
``"helpers.export_writers:<function>"``). They show how a module plugs into
`popstatgensim.export` without being built in."""

from __future__ import annotations

import numpy as np

from popstatgensim.export import pair_columns, segment_columns, write_delimited, writer


@writer("demo.pairs", kind="pairs")
def write_demo_pairs(ctx, path, *, chrom=None, sex_coding=None, order="sample"):
    """Every parent-offspring pair among the exported samples, with a constant value column,
    and a truth table of the global indices."""
    par = ctx.cohort.pop.individuals.parents_of(ctx.samples.idx)
    i, j = [], []
    for k in (0, 1):
        has = (par[:, k] >= 0) & ctx.exported(par[:, k])
        i.append(ctx.samples.idx[has])
        j.append(par[has, k])
    i, j = np.concatenate(i), np.concatenate(j)
    cols = pair_columns(ctx, i, j, {"Kinship": np.full(i.size, 0.25)}, order=order)
    p = write_delimited(path, cols)
    ctx.add_truth("demo_pairs.tsv", {"i": i, "j": j})
    return [p]


@writer("demo.segments", kind="segments", chromosome=True)
def write_demo_segments(ctx, path, *, chrom=None, sex_coding=None):
    """One whole-chromosome segment per parent-offspring pair (on ``chrom``)."""
    par = ctx.cohort.pop.individuals.parents_of(ctx.samples.idx)
    has = (par[:, 0] >= 0) & ctx.exported(par[:, 0])
    i, j = ctx.samples.idx[has], par[has, 0]
    sl = ctx.variants.slice_of(chrom)
    lo, hi = ctx.variants.pos[sl.start], ctx.variants.pos[sl.stop - 1]
    k = i.size
    cols = segment_columns(ctx, i, j, np.full(k, chrom), np.full(k, lo), np.full(k, hi),
                           {"IBDType": np.full(k, "IBD1"), "StartMB": np.full(k, lo / 1e6),
                            "StopMB": np.full(k, hi / 1e6)})
    return [write_delimited(path, cols)]


@writer("demo.sex", kind="samples", sex="configurable")
def write_demo_sex(ctx, path, *, chrom=None, sex_coding=None, sep="\t"):
    """IID and sex in the output's coding (raises without one)."""
    if sex_coding is None:
        raise ValueError("this table writes sex; set the output's sex_coding")
    miss = ctx.layout.missing.table
    rows = ctx.samples.released
    return [write_delimited(path, {"IID": ctx.samples.iid[rows],
                                   "sex": sex_coding.encode(ctx.samples.sex[rows], miss)},
                            sep=sep, missing=miss)]


@writer("demo.nosex", kind="samples")
def write_demo_nosex(ctx, path, *, chrom=None, sex_coding=None):
    return [write_delimited(path, {"IID": ctx.samples.iid})]


@writer("demo.plinksex", kind="samples", sex="plink")
def write_demo_plinksex(ctx, path, *, chrom=None, sex_coding=None):
    return [write_delimited(path, {"IID": ctx.samples.iid,
                                   "SEX": sex_coding.encode(ctx.samples.sex, "NA")})]


def not_a_writer(ctx, path, **options):
    return []
