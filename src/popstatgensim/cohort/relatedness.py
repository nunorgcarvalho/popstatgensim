"""Relatedness evidence for a cohort, and the true relationships beside it.

What relationship-inference methods (KING, IBD callers, pedigree reconstruction such as
pedImpute) read about pairs of people, computed from the simulation, with the truth alongside:

* `ibd_segments_among`: exact IBD segments between the haplotypes of **every** pair of cohort
  members, found in one sweep over founder segments (no pair is looked at unless it shares a
  founder haplotype), contiguous pieces merged, cut at chromosome ends, thresholded at a minimum
  length as a segment caller would be;
* `ibd_states`: the segments as unphased IBD1/IBD2 runs per pair (what KING ``--ibdseg`` or
  IBIS report), and `pair_ibd_summary`: per-pair IBD proportions, segment counts and lengths;
* `king_moments`: KING's moment statistics (``N_SNP``, ``HetHet``, ``IBS0``, ``Kinship``) from
  genotypes with missing calls, for chosen pairs; `king_seg_stats` and `king_infer_type`: KING's
  segment proportions in base pairs and its degree call;
* `pair_types`: the true relationship of pairs from the pedigree, as ``(u, v, a)`` with a code
  ``u{u}v{v}a{a}``, a label (``PO``, ``FS``, ``HS``, ``GP``, ``AV``, ``1C``, ...), a degree and the
  pedigree kinship; `related_pairs` lists the pedigree relatives among cohort members.

All IBD here is **since the founders** (see `genome.ibd`), so "background" sharing among nominal
non-relatives comes from ancestors deeper than the pedigree window used for the truth; run more
generations before sampling for more of it. Exact IBD needs a mosaic store
(``storage="mosaic"`` on a linked map).

Pairs are reported by global index with ``i`` the member that comes first in the order given
(cohort order for the segment functions).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.errors import MissingDataError

__all__ = ["HaplotypeSegments", "IBDBandKinship", "StateSegments", "PairIBD",
           "ibd_segments_among", "ibd_band_kinship", "ibd_states", "pair_ibd_summary",
           "king_moments", "king_seg_stats", "king_infer_type", "pair_types", "related_pairs",
           "ticks_to_bp", "TYPE_LABELS"]


def _kern():
    from ..genome import _ibd_kernels

    return _ibd_kernels


def _store(pop):
    store = pop.genome
    if not hasattr(store, "mosaics"):
        raise MissingDataError("exact IBD needs the mosaic store (storage='mosaic' on a linked "
                               "map); this population keeps dense genotypes")
    return store


@dataclass(frozen=True)
class HaplotypeSegments:
    """IBD segments between haplotypes of pairs of individuals.

    Attributes
    ----------
    i, j : (s,) int64
        Global indices of the two individuals (``i`` first in cohort order).
    hap_i, hap_j : (s,) int8
        Haplotype of each (0 maternal, 1 paternal).
    chrom : (s,) int32
        Chromosome (map index; code = index + 1).
    start_tick, end_tick : (s,) int64
        ``[start, end)`` on the map's tick axis.
    start_cm, end_cm : (s,) float64
        Genetic positions from the chromosome's start.

    Rows are sorted by pair, chromosome and start.
    """

    i: np.ndarray
    j: np.ndarray
    hap_i: np.ndarray
    hap_j: np.ndarray
    chrom: np.ndarray
    start_tick: np.ndarray
    end_tick: np.ndarray
    start_cm: np.ndarray
    end_cm: np.ndarray

    @property
    def n(self) -> int:
        return int(self.i.size)

    @property
    def length_cm(self) -> np.ndarray:
        return self.end_cm - self.start_cm


@dataclass(frozen=True)
class IBDBandKinship:
    """Exact length-banded IBD relatedness matrices and optional thresholded segments.

    Attributes
    ----------
    K_all : (n, n) ndarray
        Total realized relatedness ``2 * Phi`` (absolute IBD-share units, diagonal
        ``1 + F_i``), matching ``2 * ibd_kinship(map, mosaics).toarray()``.
    bands : dict[tuple[float, float], np.ndarray]
        Mapping ``(lo, hi) -> (n, n)`` symmetric zero-diagonal relatedness matrix for each
        band ``(0.0, edges[0])``, ``(edges[0], edges[1])``, ..., ``(edges[-1], inf)`` in
        absolute IBD-share units ``sum_ticks / (2 * total_ticks)``. Sums identically to
        off-diagonal ``K_all``.
    segments : HaplotypeSegments | None
        All merged haplotype IBD segments with ``length_cm >= min_cm`` (ready for MRCA
        tracing), or ``None`` when ``return_segments=False``.
    edges : tuple[float, ...]
        Ascending positive cut points in cM.
    L_cm : float
        Total genetic length of the map in cM (``sum(map.chrom_cm)``).
    """

    K_all: np.ndarray
    bands: dict[tuple[float, float], np.ndarray]
    segments: HaplotypeSegments | None
    edges: tuple[float, ...]
    L_cm: float


@dataclass(frozen=True)
class StateSegments:
    """Unphased IBD runs of pairs: maximal runs in state IBD1 or IBD2 (`ibd_states`).

    Attributes are those of `HaplotypeSegments` without the haplotypes, plus ``state`` (int8,
    1 or 2). Rows are sorted by pair, chromosome and start.
    """

    i: np.ndarray
    j: np.ndarray
    chrom: np.ndarray
    start_tick: np.ndarray
    end_tick: np.ndarray
    start_cm: np.ndarray
    end_cm: np.ndarray
    state: np.ndarray

    @property
    def n(self) -> int:
        return int(self.i.size)

    @property
    def length_cm(self) -> np.ndarray:
        return self.end_cm - self.start_cm


@dataclass(frozen=True)
class PairIBD:
    """Per-pair summaries of thresholded IBD segments (`pair_ibd_summary`).

    Attributes
    ----------
    i, j : (k,) int64
    n_seg : (k,) int64
        Haplotype segments (each haplotype pair's segments counted separately).
    ibd1, ibd2 : (k,) float64
        Proportion of the genome (in cM) in state IBD1 and IBD2; ``ibd0 = 1 - ibd1 - ibd2``.
    len_ibd1_cm, len_ibd2_cm : (k,) float64
    n_seg_ibd1, n_seg_ibd2 : (k,) int64
        Runs in each state.
    n_seg_merged : (k,) int64
        IBD regions (either state) after merging gaps shorter than ``merge_gap_cm``.
    max_seg_cm : (k,) float64
        Longest haplotype segment.
    kinship : (k,) float64
        ``ibd1 / 4 + ibd2 / 2``.
    """

    i: np.ndarray
    j: np.ndarray
    n_seg: np.ndarray
    ibd1: np.ndarray
    ibd2: np.ndarray
    len_ibd1_cm: np.ndarray
    len_ibd2_cm: np.ndarray
    n_seg_ibd1: np.ndarray
    n_seg_ibd2: np.ndarray
    n_seg_merged: np.ndarray
    max_seg_cm: np.ndarray
    kinship: np.ndarray

    @property
    def n(self) -> int:
        return int(self.i.size)

    @property
    def ibd0(self) -> np.ndarray:
        return 1.0 - self.ibd1 - self.ibd2


def _cut_chromosomes(map, s, e, *extra):
    """Cut ``[s, e)`` tick runs at chromosome boundaries; returns ``(chrom, s, e, *extra)``."""
    bounds = np.asarray(map.chrom_ticks, dtype=np.int64)
    c0 = np.searchsorted(bounds, s, side="right") - 1
    c1 = np.searchsorted(bounds, e - 1, side="right") - 1
    reps = (c1 - c0 + 1).astype(np.int64)
    idx = np.repeat(np.arange(s.size), reps)
    chrom = c0[idx] + (np.arange(idx.size) - np.repeat(np.cumsum(reps) - reps, reps))
    st = np.maximum(s[idx], bounds[chrom])
    en = np.minimum(e[idx], bounds[chrom + 1])
    return (chrom.astype(np.int32), st, en, *(x[idx] for x in extra))


def _cm(map, chrom, ticks) -> np.ndarray:
    base = np.asarray(map.chrom_ticks, dtype=np.int64)[chrom]
    return (np.asarray(ticks, dtype=np.int64) - base) * (100.0 / map.ticks_per_morgan)


def _packed_order(*keys) -> np.ndarray:
    """Stable ordering by ``keys`` (most significant first), equal to
    ``np.lexsort(keys[::-1])``, with one argsort on a packed 64-bit key when the fields fit.

    Each field must be a non-negative integer array; its width is the bit length of its
    maximum. If the widths sum to more than 63 bits (or a field is negative) the function falls
    back to ``np.lexsort``, so the result is always the lexsort result.
    """
    keys = [np.asarray(k) for k in keys]
    n = keys[0].size
    if n == 0:
        return np.zeros(0, dtype=np.intp)
    widths = []
    for k in keys:
        if int(k.min()) < 0:
            return np.lexsort(keys[::-1])
        widths.append(int(k.max()).bit_length())
    if sum(widths) > 63:
        return np.lexsort(keys[::-1])
    packed = np.zeros(n, dtype=np.int64)
    for k, w in zip(keys, widths):
        packed <<= w
        packed |= k.astype(np.int64)
    return np.argsort(packed, kind="stable")


def _empty_haplotype_segments() -> HaplotypeSegments:
    z = np.zeros(0, dtype=np.int64)
    return HaplotypeSegments(
        i=z, j=z, hap_i=z.astype(np.int8), hap_j=z.astype(np.int8),
        chrom=z.astype(np.int32), start_tick=z, end_tick=z,
        start_cm=z.astype(np.float64), end_cm=z.astype(np.float64),
    )


def _build_stripes(per_ind: np.ndarray, max_chunk_overlaps: int) -> list[tuple[int, int, int]]:
    """Partition individuals into contiguous stripes ``(i0, i1, m_stripe)`` whose overlap counts
    sum to at most ``max_chunk_overlaps`` (unless a single individual exceeds it)."""
    n = int(per_ind.shape[0])
    stripes: list[tuple[int, int, int]] = []
    i0 = -1
    last_nz = -1
    acc = 0
    for i in range(n):
        ci = int(per_ind[i])
        if ci == 0:
            continue
        if acc > 0 and acc + ci > max_chunk_overlaps:
            stripes.append((i0, last_nz + 1, acc))
            i0 = i
            last_nz = i
            acc = ci
        else:
            if acc == 0:
                i0 = i
            last_nz = i
            acc += ci
    if acc > 0:
        stripes.append((i0, last_nz + 1, acc))
    return stripes


def _iter_chrom_stripes(mp, mosaic, n: int, max_chunk_overlaps: int, *,
                        collect_diag: bool = False):
    """Stream distinct-individual raw overlap pieces one chromosome and one individual stripe
    at a time so each emitted chunk has at most ``max_chunk_overlaps`` overlaps.

    Yields ``(chrom, c_start, ea, eb, es, ee)``. If ``collect_diag`` is True, ``diag_ticks``
    (passed back as the final item or updated in-place via the returned array) accumulates
    same-individual autozygosity ticks across all chromosomes.
    """
    import numba

    from ..genome.ibd import _group_segments_by_founder_arrays

    k = _kern()
    bounds = np.asarray(mp.chrom_ticks, dtype=np.int64)
    total = int(mp.total_ticks)
    n_haps = int(mosaic.n_haps)
    hap_dtype = np.int32 if n_haps < (1 << 31) else np.int64
    tick_dtype = np.uint32 if total < (1 << 32) else np.int64
    cur = np.asarray(mosaic.offsets[:-1], dtype=np.int64).copy()
    start_p = np.empty(n_haps, dtype=np.int64)
    cnt_p = np.empty(n_haps, dtype=np.int64)
    per_ind = np.zeros(n, dtype=np.int64)
    diag_ticks = np.zeros(n if collect_diag else 1, dtype=np.int64)
    n_threads = max(1, int(numba.get_num_threads()))

    def _gen():
        for c in range(mp.n_chrom):
            c_start = int(bounds[c])
            c_end = int(bounds[c + 1])
            n_seg_c = int(k.slice_mosaic_chrom_count(
                mosaic.offsets, mosaic.left, cur, c_start, c_end, start_p, cnt_p
            ))
            if n_seg_c == 0:
                continue
            c_hap = np.empty(n_seg_c, dtype=hap_dtype)
            c_s = np.empty(n_seg_c, dtype=tick_dtype)
            c_e = np.empty(n_seg_c, dtype=tick_dtype)
            c_f = np.empty(n_seg_c, dtype=mosaic.founder.dtype)
            k.slice_mosaic_chrom_fill(
                mosaic.offsets, mosaic.left, mosaic.founder, start_p, cnt_p,
                c_start, c_end, total, c_hap, c_s, c_e, c_f,
            )
            hap, start, end, group_off = _group_segments_by_founder_arrays(
                c_hap, c_s, c_e, c_f, total
            )
            del c_hap, c_s, c_e, c_f
            if group_off.size <= 1:
                continue
            per_ind.fill(0)
            k.overlap_count_per_ind_chrom(
                hap, start, end, group_off, n, n_threads, collect_diag, per_ind, diag_ticks
            )
            m_chr = int(per_ind.sum())
            if m_chr == 0:
                continue
            if m_chr <= max_chunk_overlaps:
                stripes = [(0, n, m_chr)]
            else:
                stripes = _build_stripes(per_ind, max_chunk_overlaps)
            for i0, i1, m_stripe in stripes:
                h0, h1 = 2 * i0, 2 * i1
                ea = np.empty(m_stripe, dtype=hap_dtype)
                eb = np.empty(m_stripe, dtype=hap_dtype)
                es = np.empty(m_stripe, dtype=tick_dtype)
                ee = np.empty(m_stripe, dtype=tick_dtype)
                if n_threads == 1:
                    k.overlap_fill_stripe_seq(hap, start, end, group_off, h0, h1, ea, eb, es, ee)
                else:
                    counts = np.zeros(group_off.size - 1, dtype=np.int64)
                    k.overlap_count_stripe_par(hap, start, end, group_off, h0, h1, counts)
                    out_off = np.zeros(counts.size + 1, dtype=np.int64)
                    np.cumsum(counts, out=out_off[1:])
                    k.overlap_fill_stripe_par(hap, start, end, group_off, h0, h1,
                                              out_off[:-1], ea, eb, es, ee)
                yield c, c_start, h0, h1, ea, eb, es, ee

    return _gen(), diag_ticks


def _assemble_haplotype_segments(mp, idx: np.ndarray, parts: list) -> HaplotypeSegments:
    """Concatenate surviving chunk segments and apply final canonical ordering."""
    if not parts:
        return _empty_haplotype_segments()
    ea = np.concatenate([p[0] for p in parts])
    eb = np.concatenate([p[1] for p in parts])
    chrom = np.concatenate([p[2] for p in parts])
    st = np.concatenate([p[3] for p in parts])
    en = np.concatenate([p[4] for p in parts])
    scm = _cm(mp, chrom, st)
    ecm = _cm(mp, chrom, en)
    order = _packed_order(ea >> 1, eb >> 1, chrom, st)
    ea, eb, chrom, st, en, scm, ecm = (x[order] for x in (ea, eb, chrom, st, en, scm, ecm))
    return HaplotypeSegments(
        i=idx[ea >> 1], j=idx[eb >> 1], hap_i=(ea & 1).astype(np.int8),
        hap_j=(eb & 1).astype(np.int8), chrom=chrom, start_tick=st,
        end_tick=en, start_cm=scm, end_cm=ecm,
    )


def ibd_segments_among(pop, idx, min_cm: float = 0.0, *,
                       max_chunk_overlaps: int = 4_000_000) -> HaplotypeSegments:
    """Exact IBD segments of length at least ``min_cm`` between the haplotypes of every pair of
    the individuals ``idx`` (global indices).

    Segments are streamed one chromosome at a time (and in individual ``ea``-stripes when a
    chromosome's raw overlaps exceed ``max_chunk_overlaps``). Within each chunk, touching
    pieces of the same haplotype pair are merged and segments shorter than ``min_cm`` are
    discarded immediately, keeping transient memory strictly bounded even for large cohorts.
    Within an individual (its own two haplotypes) nothing is reported.

    Parameters
    ----------
    pop : Population
        With a mosaic store.
    idx : (n,) int
        Distinct global indices; ``i`` of each segment is the one earlier in ``idx``.
    min_cm : float
        Minimum segment length (cM), as a caller's detection threshold.
    max_chunk_overlaps : int, default 4_000_000
        Maximum raw overlaps processed per chromosome/stripe chunk.
    """
    store = _store(pop)
    mp = store.map
    idx = np.asarray(idx, dtype=np.int64)
    if np.unique(idx).size != idx.size:
        raise ValueError("idx must be distinct")
    max_chunk_overlaps = int(max_chunk_overlaps)
    if max_chunk_overlaps < 1:
        raise ValueError("max_chunk_overlaps must be at least 1")
    n = int(idx.size)
    if n < 2:
        return _empty_haplotype_segments()

    mosaic = store.ibd_mosaics(idx)
    k = _kern()
    cm_per_tick = 100.0 / float(mp.ticks_per_morgan)
    min_cm_f = float(min_cm)
    parts = []

    gen, _ = _iter_chrom_stripes(mp, mosaic, n, max_chunk_overlaps, collect_diag=False)
    for c, c_start, h0, h1, ea, eb, es, ee in gen:
        b_eb, b_es, b_ee, ea_off = k.bucket_overlaps_by_ea(ea, eb, es, ee, h0, h1)
        hap_dtype = ea.dtype
        del ea, eb, es, ee
        k.sort_ea_buckets(b_eb, b_es, b_ee, ea_off)
        keep_cnt = np.empty(h1 - h0, dtype=np.int64)
        k.merge_ea_buckets_count(b_eb, b_es, b_ee, ea_off, c_start, cm_per_tick, min_cm_f,
                                 keep_cnt)
        keep_off = np.zeros(keep_cnt.size + 1, dtype=np.int64)
        np.cumsum(keep_cnt, out=keep_off[1:])
        n_keep = int(keep_off[-1])
        if n_keep > 0:
            o_ea = np.empty(n_keep, dtype=hap_dtype)
            o_eb = np.empty(n_keep, dtype=hap_dtype)
            o_st = np.empty(n_keep, dtype=np.int64)
            o_en = np.empty(n_keep, dtype=np.int64)
            k.merge_ea_buckets_fill(
                b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick, min_cm_f,
                keep_off, o_ea, o_eb, o_st, o_en,
            )
            parts.append((o_ea, o_eb, np.full(n_keep, c, dtype=np.int32), o_st, o_en))
        del b_eb, b_es, b_ee, ea_off, keep_cnt, keep_off

    return _assemble_haplotype_segments(mp, idx, parts)


def ibd_band_kinship(
    pop,
    idx,
    edges,
    *,
    min_cm: float | None = None,
    return_segments: bool = True,
    dtype=np.float64,
    max_chunk_overlaps: int = 4_000_000,
) -> IBDBandKinship:
    """Fused one-pass exact length-banded IBD relatedness matrices and thresholded segments.

    Streams the mosaic one chromosome and individual stripe at a time, merging touching
    founder pieces per haplotype pair, accumulating each merged segment's exact ``int64`` tick
    length into its length band ``(lo, hi)`` (including the remainder band ``(0.0, edges[0])``),
    accumulating within-individual autozygosity for ``K_all``'s diagonal, and optionally
    collecting all merged segments of length at least ``min_cm``.

    Parameters
    ----------
    pop : Population
        With a mosaic store.
    idx : (n,) int
        Distinct global indices of the cohort.
    edges : sequence of float
        Strictly increasing positive cut points in cM (e.g. ``[2, 5, 13, 35, 100]``). Produces
        ``len(edges) + 1`` bands: ``(0.0, edges[0])``, ``(edges[0], edges[1])``, ...,
        ``(edges[-1], inf)``.
    min_cm : float, optional
        Minimum length (cM) for returned ``segments``. Defaults to ``edges[0]`` (or ``0.0``
        when ``edges`` is empty).
    return_segments : bool, default True
        When True, collect and return `HaplotypeSegments` for segments ``>= min_cm``.
    dtype : numpy dtype, default np.float64
        Floating-point dtype of ``K_all`` and the band matrices (``np.float64`` or
        ``np.float32``).
    max_chunk_overlaps : int, default 4_000_000
        Maximum raw overlaps held per chromosome/stripe chunk.

    Returns
    -------
    IBDBandKinship
    """
    from numba.typed import List as NumbaList

    store = _store(pop)
    mp = store.map
    idx = np.asarray(idx, dtype=np.int64)
    if np.unique(idx).size != idx.size:
        raise ValueError("idx must be distinct")
    out_dtype = np.dtype(dtype)
    if out_dtype.kind != "f":
        raise ValueError(f"dtype must be a floating-point dtype, got {dtype!r}")
    max_chunk_overlaps = int(max_chunk_overlaps)
    if max_chunk_overlaps < 1:
        raise ValueError("max_chunk_overlaps must be at least 1")

    edges_arr = np.asarray(edges, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(edges_arr)) or np.any(edges_arr <= 0.0):
        raise ValueError("edges must be finite and strictly positive")
    if edges_arr.size > 1 and np.any(np.diff(edges_arr) <= 0.0):
        raise ValueError("edges must be strictly increasing")
    edges_tuple = tuple(float(e) for e in edges_arr.tolist())
    bounds_cm = [0.0] + list(edges_tuple) + [np.inf]
    band_keys = list(zip(bounds_cm[:-1], bounds_cm[1:]))
    n_bands = len(band_keys)
    seg_min_cm = (edges_tuple[0] if edges_tuple else 0.0) if min_cm is None else float(min_cm)
    L_cm = float(np.sum(np.asarray(mp.chrom_cm, dtype=np.float64)))

    n = int(idx.size)
    if n == 0:
        return IBDBandKinship(
            K_all=np.zeros((0, 0), dtype=out_dtype),
            bands={bk: np.zeros((0, 0), dtype=out_dtype) for bk in band_keys},
            segments=_empty_haplotype_segments() if return_segments else None,
            edges=edges_tuple,
            L_cm=L_cm,
        )

    mosaic = store.ibd_mosaics(idx)
    total = int(mp.total_ticks)
    cm_per_tick = 100.0 / float(mp.ticks_per_morgan)
    k = _kern()
    want_segs = bool(return_segments)
    use_full = out_dtype == np.float64

    if use_full:
        band_acc = NumbaList()
        for _ in range(n_bands):
            band_acc.append(np.zeros((n, n), dtype=np.int64))
    else:
        n_tri = n * (n - 1) // 2
        band_tri = NumbaList()
        for _ in range(n_bands):
            band_tri.append(np.zeros(n_tri, dtype=np.int64))
        r_idx = np.arange(n, dtype=np.int64)
        row_off = r_idx * n - (r_idx * (r_idx + 1)) // 2 - (r_idx + 1)

    parts = []
    gen, diag_ticks = _iter_chrom_stripes(mp, mosaic, n, max_chunk_overlaps, collect_diag=True)
    for c, c_start, h0, h1, ea, eb, es, ee in gen:
        b_eb, b_es, b_ee, ea_off = k.bucket_overlaps_by_ea(ea, eb, es, ee, h0, h1)
        hap_dtype = ea.dtype
        del ea, eb, es, ee
        k.sort_ea_buckets(b_eb, b_es, b_ee, ea_off)
        keep_cnt = np.empty(h1 - h0, dtype=np.int64)
        if use_full:
            k.merge_ea_buckets_bands_full(
                b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick, edges_arr,
                seg_min_cm, want_segs, band_acc, keep_cnt,
            )
        else:
            k.merge_ea_buckets_bands_tri(
                b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick, edges_arr,
                seg_min_cm, want_segs, row_off, band_tri, keep_cnt,
            )
        if want_segs:
            keep_off = np.zeros(keep_cnt.size + 1, dtype=np.int64)
            np.cumsum(keep_cnt, out=keep_off[1:])
            n_keep = int(keep_off[-1])
            if n_keep > 0:
                o_ea = np.empty(n_keep, dtype=hap_dtype)
                o_eb = np.empty(n_keep, dtype=hap_dtype)
                o_st = np.empty(n_keep, dtype=np.int64)
                o_en = np.empty(n_keep, dtype=np.int64)
                k.merge_ea_buckets_fill(
                    b_eb, b_es, b_ee, ea_off, h0, c_start, cm_per_tick, seg_min_cm,
                    keep_off, o_ea, o_eb, o_st, o_en,
                )
                parts.append((o_ea, o_eb, np.full(n_keep, c, dtype=np.int32), o_st, o_en))
            del keep_off
        del b_eb, b_es, b_ee, ea_off, keep_cnt

    K_all = np.empty((n, n), dtype=out_dtype)
    if use_full:
        k.sum_bands_full_to_k_all(band_acc, diag_ticks, total, K_all)
        bands = {}
        for b, bk in enumerate(band_keys):
            arr_i64 = band_acc[b]
            arr_f64 = arr_i64.view(np.float64)
            k.finalize_band_full_inplace(arr_i64, arr_f64, total)
            bands[bk] = arr_f64
        del band_acc
    else:
        k.sum_bands_tri_to_k_all(band_tri, diag_ticks, n, total, K_all)
        tri_list = [band_tri[b] for b in range(n_bands)]
        del band_tri
        bands = {}
        for b, bk in enumerate(band_keys):
            mat = np.empty((n, n), dtype=out_dtype)
            k.unpack_strict_tri_band(tri_list[b], n, total, mat)
            tri_list[b] = None
            bands[bk] = mat

    segments = _assemble_haplotype_segments(mp, idx, parts) if want_segs else None
    return IBDBandKinship(K_all=K_all, bands=bands, segments=segments,
                          edges=edges_tuple, L_cm=L_cm)


def ibd_states(pop, segments: HaplotypeSegments) -> StateSegments:
    """Unphased IBD1/IBD2 runs of each pair from its haplotype segments: IBD2 where the two
    individuals' haplotypes are covered one to one, IBD1 where any other haplotype pair is."""
    mp = pop.genome.map
    s = segments
    if s.n == 0:
        z = np.zeros(0, np.int64)
        return StateSegments(z, z, z.astype(np.int32), z, z, z.astype(float), z.astype(float),
                             z.astype(np.int8))
    order = _packed_order(s.i, s.j, s.chrom, s.start_tick)
    i, j, c = s.i[order], s.j[order], s.chrom[order]
    combo = (2 * s.hap_i[order].astype(np.int64) + s.hap_j[order]).astype(np.int64)
    st, en = s.start_tick[order], s.end_tick[order]
    brk = np.ones(i.size, dtype=bool)
    brk[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1]) | (c[1:] != c[:-1])
    first = np.flatnonzero(brk)
    group_off = np.append(first, i.size).astype(np.int64)
    cap = 2 * i.size
    og, os_, oe = np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap, np.int64)
    ostate = np.empty(cap, np.int64)
    w = _kern().pair_states(group_off, combo, st, en, og, os_, oe, ostate)
    g, rs, re_, state = og[:w], os_[:w], oe[:w], ostate[:w]
    gi, gj, gc = i[first][g], j[first][g], c[first][g]
    return StateSegments(i=gi, j=gj, chrom=gc, start_tick=rs, end_tick=re_,
                         start_cm=_cm(mp, gc, rs), end_cm=_cm(mp, gc, re_),
                         state=state.astype(np.int8))


def pair_ibd_summary(pop, segments: HaplotypeSegments, states: StateSegments | None = None,
                     merge_gap_cm: float = 1.0) -> PairIBD:
    """Per-pair IBD proportions, lengths and counts of the pairs with segments (see `PairIBD`);
    proportions are of the whole map length (all chromosomes, cM)."""
    mp = pop.genome.map
    states = ibd_states(pop, segments) if states is None else states
    genome_cm = float(np.asarray(mp.chrom_cm).sum())
    n_all = pop.individuals.n
    key_seg = segments.i * n_all + segments.j
    keys, inv_seg = np.unique(key_seg, return_inverse=True)
    k = keys.size
    n_seg = np.bincount(inv_seg, minlength=k)
    max_seg = np.zeros(k)
    if segments.n:
        np.maximum.at(max_seg, inv_seg, segments.length_cm)
    inv_st = np.searchsorted(keys, states.i * n_all + states.j)
    ln = states.length_cm
    one, two = states.state == 1, states.state == 2
    len1 = np.bincount(inv_st[one], weights=ln[one], minlength=k)
    len2 = np.bincount(inv_st[two], weights=ln[two], minlength=k)
    n1 = np.bincount(inv_st[one], minlength=k)
    n2 = np.bincount(inv_st[two], minlength=k)
    # merged IBD regions: states are sorted by pair, chromosome, start
    if states.n:
        new = np.ones(states.n, dtype=bool)
        same = (inv_st[1:] == inv_st[:-1]) & (states.chrom[1:] == states.chrom[:-1])
        new[1:] = ~same | ((states.start_cm[1:] - states.end_cm[:-1]) >= merge_gap_cm)
        merged = np.bincount(inv_st[new], minlength=k)
    else:
        merged = np.zeros(k, dtype=np.int64)
    ibd1, ibd2 = len1 / genome_cm, len2 / genome_cm
    return PairIBD(i=keys // n_all, j=keys % n_all, n_seg=n_seg, ibd1=ibd1, ibd2=ibd2,
                   len_ibd1_cm=len1, len_ibd2_cm=len2, n_seg_ibd1=n1, n_seg_ibd2=n2,
                   n_seg_merged=merged, max_seg_cm=max_seg, kinship=ibd1 / 4 + ibd2 / 2)


# -- KING ------------------------------------------------------------------------------------

def ticks_to_bp(map, chrom, ticks) -> np.ndarray:
    """Base-pair positions of tick positions on chromosomes ``chrom`` (map indices), linear
    between the map's sites and clamped to the first and last site of the chromosome."""
    chrom = np.asarray(chrom, dtype=np.int64)
    ticks = np.asarray(ticks, dtype=np.float64)
    out = np.zeros(ticks.shape, dtype=np.int64)
    st = np.asarray(map.ticks, dtype=np.float64)
    bp = np.asarray(map.pos_bp, dtype=np.float64)
    offs = map.chrom_sites
    for c in np.unique(chrom).tolist():
        sel = chrom == c
        a, b = int(offs[c]), int(offs[c + 1])
        if a == b:
            raise ValueError(f"chromosome index {c} has no sites")
        out[sel] = np.rint(np.interp(ticks[sel], st[a:b], bp[a:b])).astype(np.int64)
    return out


def king_infer_type(ibd1, ibd2) -> np.ndarray:
    """KING's ``InfType`` from ``IBD1Seg`` and ``IBD2Seg`` (the rules of KING 2.3's plotting
    script): ``Dup/MZ``, ``PO``, ``FS``, ``2nd``, ``3rd``, ``4th``, ``UN``."""
    ibd1, ibd2 = np.asarray(ibd1, dtype=np.float64), np.asarray(ibd2, dtype=np.float64)
    prop = ibd1 / 2 + ibd2
    out = np.full(ibd1.shape, "UN", dtype=object)
    out[(prop > 0.04419) & (prop <= 0.08839)] = "4th"
    out[(prop > 0.08839) & (prop <= 0.17678)] = "3rd"
    out[(prop > 0.17678) & (ibd1 + ibd2 <= 0.9)] = "2nd"
    out[(prop > 0.35355) & (ibd2 >= 0.08)] = "FS"
    out[(ibd1 + ibd2 > 0.96) | ((ibd1 + ibd2 > 0.9) & (ibd2 < 0.08))] = "PO"
    out[ibd2 > 0.7] = "Dup/MZ"
    return out.astype(str) if out.size else np.zeros(0, dtype=str)


def king_seg_stats(pop, states: StateSegments, span_bp: float) -> dict:
    """KING ``--ibdseg`` pair proportions from IBD runs: per pair (sorted by ``i``, ``j``),
    ``IBD1Seg`` and ``IBD2Seg`` (base pairs in each state over ``span_bp``, the genome span
    covered by the genotyped variants, as KING measures it), ``PropIBD`` and ``InfType``.
    Returns ``{"i", "j", "IBD1Seg", "IBD2Seg", "PropIBD", "InfType"}``."""
    mp = pop.genome.map
    n_all = pop.individuals.n
    key = states.i * n_all + states.j
    keys, inv = np.unique(key, return_inverse=True)
    sbp = ticks_to_bp(mp, states.chrom, states.start_tick)
    ebp = ticks_to_bp(mp, states.chrom, states.end_tick)
    ln = (ebp - sbp).astype(np.float64)
    one, two = states.state == 1, states.state == 2
    k = keys.size
    i1 = np.bincount(inv[one], weights=ln[one], minlength=k) / span_bp
    i2 = np.bincount(inv[two], weights=ln[two], minlength=k) / span_bp
    return {"i": keys // n_all, "j": keys % n_all, "IBD1Seg": i1, "IBD2Seg": i2,
            "PropIBD": i1 / 2 + i2, "InfType": king_infer_type(i1, i2)}


def king_moments(blocks, pi, pj, *, max_cells: int = 20_000_000) -> dict:
    """KING's moment statistics for pairs of rows ``(pi[k], pj[k])`` of genotype blocks.

    Parameters
    ----------
    blocks : iterable of (n, w) int arrays
        Genotype blocks (ALT dosages 0/1/2; any negative value is a missing call), e.g.
        ``(g for _, g in ctx.genotype_blocks())`` of an export.
    pi, pj : (k,) int
        Rows of the two members of each pair.
    max_cells : int
        Pair-by-variant cells held at once.

    Returns
    -------
    dict
        ``N_SNP`` (variants called in both), ``HetHet`` and ``IBS0`` (proportions of
        ``N_SNP``: both heterozygous; opposite homozygotes), ``Kinship`` (KING-robust between
        families: ``1/2 - (h_i + h_j - 2 N_HetHet + 4 N_IBS0) / (4 min(h_i, h_j))``, ``h`` the
        heterozygote counts over the jointly called variants) and ``Kinship_within`` (the
        within-family form, ``(N_HetHet - 2 N_IBS0) / (h_i + h_j)``).
    """
    pi = np.ascontiguousarray(pi, dtype=np.int64)
    pj = np.ascontiguousarray(pj, dtype=np.int64)
    k = pi.size
    n = np.zeros(k, np.int64)
    hh = np.zeros(k, np.int64)
    i0 = np.zeros(k, np.int64)
    hi = np.zeros(k, np.int64)
    hj = np.zeros(k, np.int64)
    kern = _kern().king_moments_block
    for g in blocks:
        g = np.ascontiguousarray(g)
        if k == 0 or g.shape[1] == 0:
            continue
        kern(g, pi, pj, n, hh, i0, hi, hj)
    with np.errstate(divide="ignore", invalid="ignore"):
        hmin = np.minimum(hi, hj).astype(np.float64)
        kin = 0.5 - (hi + hj - 2 * hh + 4 * i0) / (4.0 * hmin)
        within = (hh - 2 * i0) / (hi + hj).astype(np.float64)
        return {"N_SNP": n, "HetHet": hh / n, "IBS0": i0 / n, "Kinship": kin,
                "Kinship_within": within}


# -- true relationships ----------------------------------------------------------------------

#: Labels of relationship codes ``u{u}v{v}a{a}`` (from the first member's view: ``u`` meioses
#: up from the first member to the common ancestors, ``v`` down to the second).
TYPE_LABELS = {
    "u1v0a1": "PO", "u0v1a1": "PO", "u1v1a2": "FS", "u1v1a1": "HS",
    "u2v0a1": "GP", "u0v2a1": "GP", "u2v1a2": "AV", "u1v2a2": "AV",
    "u2v1a1": "HAV", "u1v2a1": "HAV", "u2v2a2": "1C", "u2v2a1": "H1C",
    "u3v0a1": "GGP", "u0v3a1": "GGP", "u3v1a2": "GAV", "u1v3a2": "GAV",
    "u3v2a2": "1C1R", "u2v3a2": "1C1R", "u3v3a2": "2C", "u3v1a1": "HGAV", "u1v3a1": "HGAV",
}


def _check_discrete(ped) -> None:
    gen = np.asarray(ped.generation)
    for par in (np.asarray(ped.mother), np.asarray(ped.father)):
        has = par >= 0
        if not np.all(gen[par[has]] == gen[has] - 1):
            raise NotImplementedError("pair_types needs every parent one generation before its "
                                      "child (the simulator's discrete generations)")


def pair_types(pedigree, i, j, *, base_generation: int | None = None) -> dict:
    """The true relationship of each pair ``(i[k], j[k])`` from the pedigree.

    Parameters
    ----------
    pedigree : Pedigree
        With discrete generations (every parent one generation before its child).
    i, j : (k,) int
        Global indices; the code is from ``i``'s view.
    base_generation : int, optional
        Individuals of this generation or earlier are treated as unrelated founders (as in
        `Pedigree.kinship`); pairs whose common ancestors are all at or before it are
        ``UN``. Default: the true founders.

    Returns
    -------
    dict of (k,) arrays
        ``u``, ``v`` (meioses from ``i`` and from ``j`` up to the most recent common ancestors;
        -1 when unrelated), ``a`` (1 or 2 common ancestors; the number of MRCAs otherwise),
        ``code`` (``u{u}v{v}a{a}``; ``DFC`` for double first cousins; ``CX`` for any other
        complex relationship; ``MZ`` identical twins, whose ``u``, ``v`` and ``a`` are those of
        full siblings; ``UN`` unrelated), ``label`` (`TYPE_LABELS`, ``deg{d}`` for
        other simple types, else the code), ``degree`` (``u + v - (a - 1)``, 2 for ``DFC``, 0
        for ``MZ``, -1 for ``UN`` and ``CX``), ``mrca_generation`` (-1 when unrelated) and
        ``kinship`` (the pedigree kinship relative to ``base_generation``; genetic, so 1/2 for
        identical twins and 1/4 between a twin's child and the co-twin, whose label stays
        avuncular: see `Pedigree`).
    """
    _check_discrete(pedigree)
    i = np.asarray(i, dtype=np.int64).reshape(-1)
    j = np.asarray(j, dtype=np.int64).reshape(-1)
    k = i.size
    gen = np.asarray(pedigree.generation).astype(np.int64)
    n_mrca, t_hat, pj, mx = pedigree.mrca_sets(i, j, base_generation)
    related = np.isfinite(t_hat)
    t = np.where(related, t_hat, 0).astype(np.int64)
    u = np.where(related, gen[i] - t, -1)
    v = np.where(related, gen[j] - t, -1)
    a = n_mrca.copy()
    kin = pedigree.kinship(i, j, base_generation) if k else np.zeros(0)
    simple = related & ((n_mrca == 1) | (n_mrca == 2))
    two = np.flatnonzero(n_mrca == 2)
    if two.size:
        # two MRCAs make a full relationship only when they are a couple whose shared child
        # leads to both members (the Max-MRCAs clauses); otherwise the pair is complex
        chk = pedigree.max_mrcas_pairs(i[two], j[two], base_generation)
        simple[two[chk["violated"]]] = False
    lineal = related & ((u == 0) | (v == 0))
    simple[lineal] = n_mrca[lineal] == 1
    dfc = related & (n_mrca == 4) & (u == 2) & (v == 2) & np.isclose(kin, 0.125)
    code = np.full(k, "CX", dtype=object)
    code[~related] = "UN"
    code[dfc] = "DFC"
    for q in np.flatnonzero(simple).tolist():
        code[q] = f"u{u[q]}v{v[q]}a{a[q]}"
    degree = np.full(k, -1, dtype=np.int64)
    degree[simple] = (u + v - (a - 1))[simple]
    degree[dfc] = 2
    mz = pedigree.mz_pairs(i, j)
    if mz.any():   # identical twins: structurally full siblings, genetically one genome
        code[mz] = "MZ"
        degree[mz] = 0
    label = np.array([TYPE_LABELS.get(c, f"deg{d}" if c.startswith("u") else c)
                      for c, d in zip(code.tolist(), degree.tolist())], dtype=object)
    as_str = lambda x: x.astype(str) if x.size else np.zeros(0, dtype=str)  # noqa: E731
    return {"u": u, "v": v, "a": a, "code": as_str(code), "label": as_str(label),
            "degree": degree, "mrca_generation": np.where(related, t, -1), "kinship": kin}


def related_pairs(pedigree, idx, base_generation: int | None = None) -> np.ndarray:
    """(k, 2) int64 pairs of ``idx`` (global indices) with positive pedigree kinship relative to
    ``base_generation``, each pair once with the earlier member of ``idx`` first."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size < 2:
        return np.zeros((0, 2), dtype=np.int64)
    phi = pedigree.kinship_matrix(idx, base_generation).tocoo()
    keep = (phi.row < phi.col) & (phi.data > 0)
    r, c = phi.row[keep], phi.col[keep]
    order = np.lexsort((c, r))
    return np.column_stack([idx[r[order]], idx[c[order]]])
