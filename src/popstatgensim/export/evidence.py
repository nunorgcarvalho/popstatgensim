"""Relatedness evidence shared by the KING, IBD and relatives writers of one export.

Exact IBD among the exported samples is computed once per export (and per minimum segment
length) and cached in the `ExportContext`; every writer that uses it records how its file was
produced in the truth sidecar's ``evidence_profile.json`` (tool, mode, thresholds, inclusion
rule, map), which an inference method needs to choose its likelihoods and to read an absent
pair correctly, but which a real release would not carry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..cohort import relatedness as R

__all__ = ["segments", "states", "summary", "span_bp", "record_profile", "canonical",
           "PROFILE_FILE"]

#: Name of the evidence profile in the truth sidecar.
PROFILE_FILE = "evidence_profile.json"


def segments(ctx, min_cm: float = 0.0) -> R.HaplotypeSegments:
    """Haplotype IBD segments of at least ``min_cm`` among the exported samples (cached)."""
    key = ("ibd_segments", float(min_cm))
    if key not in ctx._cache:
        base = ("ibd_segments", 0.0)
        if base in ctx._cache:
            s = ctx._cache[base]
            ok = s.length_cm >= min_cm
            ctx._cache[key] = R.HaplotypeSegments(*(getattr(s, f)[ok] for f in (
                "i", "j", "hap_i", "hap_j", "chrom", "start_tick", "end_tick", "start_cm",
                "end_cm")))
        else:
            ctx._cache[key] = R.ibd_segments_among(ctx.cohort.pop, ctx.samples.idx, min_cm)
    return ctx._cache[key]


def states(ctx, min_cm: float = 0.0) -> R.StateSegments:
    """Unphased IBD1/IBD2 runs from `segments` (cached)."""
    key = ("ibd_states", float(min_cm))
    if key not in ctx._cache:
        ctx._cache[key] = R.ibd_states(ctx.cohort.pop, segments(ctx, min_cm))
    return ctx._cache[key]


def summary(ctx, min_cm: float = 0.0) -> R.PairIBD:
    """Per-pair IBD summaries from `segments` (cached)."""
    key = ("ibd_summary", float(min_cm))
    if key not in ctx._cache:
        ctx._cache[key] = R.pair_ibd_summary(ctx.cohort.pop, segments(ctx, min_cm),
                                             states(ctx, min_cm))
    return ctx._cache[key]


def span_bp(ctx) -> float:
    """The genome span the exported variants cover: per chromosome, last minus first position
    (KING's denominator for IBD proportions)."""
    v = ctx.variants
    total = 0
    for c in ctx.chromosomes():
        sl = v.slice_of(c)
        total += int(v.pos[sl.stop - 1] - v.pos[sl.start])
    return float(total)


def canonical(ctx, i, j, order: str):
    """``(i, j, swap)`` with each pair's members put in the canonical order of
    `tables.pair_order` (``swap`` marks pairs whose members were exchanged, so per-member
    columns can be exchanged too)."""
    from .tables import pair_order

    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    if order == "none":
        return i, j, np.zeros(i.size, dtype=bool)
    _, swap = pair_order(ctx, i, j, order)
    return np.where(swap, j, i), np.where(swap, i, j), swap


def record_profile(ctx, path: Path, profile: dict) -> None:
    """Record how the evidence file ``path`` was produced in the truth sidecar's
    `PROFILE_FILE` (keyed by its path relative to the export root)."""
    store = ctx._cache.setdefault("evidence_profile", {})
    p = Path(path)
    try:
        rel = p.relative_to(ctx.root).as_posix()
    except ValueError:
        rel = p.relative_to(ctx.truth_root).as_posix()
    mp = ctx.cohort.pop.genome.map
    map_info = {"kind": mp.to_dict().get("kind", "arrays"), "morgans": float(mp.morgans)}
    if mp.sex_specific:     # written only when present, so other profiles are unchanged
        map_info.update(morgans_female=mp.sex_morgans("female"),
                        morgans_male=mp.sex_morgans("male"), sex_ratio_fm=mp.sex_ratio_fm)
    store[rel] = {**profile, "map": map_info,
                  "ibd": "exact segments since the founders (simulation)"}
    out = ctx.truth_root / PROFILE_FILE
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=1, sort_keys=True)
        fh.write("\n")
    if out not in ctx.truth_files:
        ctx.truth_files.append(out)
