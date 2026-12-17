"""Exact IBD from mosaics (design section 5).

A mosaic gives, for every haplotype, segments ``[left, next left)`` of the tick axis, each
copying one founder haplotype. Two haplotypes are identical by descent where they copy the same
founder haplotype, so IBD segments, IBD state proportions and realized kinship are exact (to the
tick resolution of the map, about a base pair for a human-sized genome) and cost time in the
number of segments, not of sites.

**This is IBD since the founders.** Founder haplotypes are treated as unrelated, so relatedness
among the founders (shared ancestry before generation 0, population structure, LD) is not in
these numbers; it is in the founders' alleles. Genomic GRMs therefore differ from these
matrices by that background.

Definitions, for two individuals ``i`` (haplotypes ``a0, a1``) and ``j`` (``b0, b1``) at a
position: ``c`` = the number of the four haplotype pairs ``(a_s, b_t)`` copying the same founder
haplotype. The state is **IBD2** when the haplotypes pair up one to one (``a0~b0`` and
``a1~b1``, or ``a0~b1`` and ``a1~b0``), **IBD1** when ``c > 0`` otherwise, **IBD0** when
``c = 0``. The realized kinship is the genome average of ``c / 4``: the probability that an
allele drawn at random from each individual is IBD. For outbred individuals (neither copies the
same founder haplotype on both of its own haplotypes) ``c <= 2`` and ``kinship = IBD1/4 +
IBD2/2`` exactly; with inbreeding the kinship counts every matching pair (``kinship(i, i) =
(1 + F_i)/2``). Proportions are of the whole tick axis (all chromosomes).

Mosaic rows ``2r`` and ``2r+1`` are the two haplotypes of the ``r``-th individual, as returned
by `MosaicStore.mosaics`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .map import GenomeMap
from .mosaic import Mosaic

__all__ = ["IBDSegments", "IBDSharing", "haplotype_ibd", "ibd_segments", "ibd_sharing",
           "ibd_kinship", "ibd_sharing_all", "sharing_ticks"]


def _kern():
    from . import _ibd_kernels

    return _ibd_kernels


def _cm(map: GenomeMap, ticks) -> np.ndarray:
    return np.asarray(ticks, dtype=np.float64) * (100.0 / map.ticks_per_morgan)


@dataclass(frozen=True)
class IBDSegments:
    """IBD segments between the haplotypes of two individuals.

    Attributes
    ----------
    hap_i, hap_j : (s,) int8
        Which haplotype (0 maternal, 1 paternal) of each individual the segment is on.
    chrom : (s,) int32
    start_tick, end_tick : (s,) int64
        ``[start, end)`` on the map's tick axis.
    start_cm, end_cm : (s,) float64
        Genetic positions from the chromosome's start.
    founder : (s,) int32
        The founder haplotype both copy.

    Segments are maximal runs of one founder haplotype, cut at chromosome boundaries, sorted by
    haplotype pair then position.
    """

    hap_i: np.ndarray
    hap_j: np.ndarray
    chrom: np.ndarray
    start_tick: np.ndarray
    end_tick: np.ndarray
    start_cm: np.ndarray
    end_cm: np.ndarray
    founder: np.ndarray

    @property
    def n_segments(self) -> int:
        return int(self.chrom.shape[0])

    @property
    def length_cm(self) -> np.ndarray:
        """(s,) segment lengths in cM."""
        return self.end_cm - self.start_cm


@dataclass(frozen=True)
class IBDSharing:
    """IBD state proportions and realized kinship of pairs of individuals.

    Attributes
    ----------
    i, j : (k,) int64
        The pairs (as given: global indices for the store method).
    ibd0, ibd1, ibd2 : (k,) float64
        Proportion of the genome in each IBD state.
    kinship : (k,) float64
        Realized kinship coefficient (see the module docstring).
    shared_cm : (k,) float64
        Length of the genome in state IBD1 or IBD2, in cM (each position counted once).
    """

    i: np.ndarray
    j: np.ndarray
    ibd0: np.ndarray
    ibd1: np.ndarray
    ibd2: np.ndarray
    kinship: np.ndarray
    shared_cm: np.ndarray


def _hap_bounds(mosaic: Mosaic, h: int, total: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = int(mosaic.offsets[h]), int(mosaic.offsets[h + 1])
    start = mosaic.left[a:b].astype(np.int64)
    end = np.empty_like(start)
    end[:-1] = start[1:]
    end[-1] = total
    return start, end, mosaic.founder[a:b]


def haplotype_ibd(map: GenomeMap, mosaic: Mosaic, a: int, b: int
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IBD runs between mosaic haplotypes ``a`` and ``b``: ``(start, end, founder)``.

    ``start``, ``end`` (int64 ticks, ``[start, end)``) and ``founder`` (int32) of the maximal
    runs on which both copy the same founder haplotype (not cut at chromosome boundaries).
    """
    total = map.total_ticks
    sa, ea, fa = _hap_bounds(mosaic, int(a), total)
    sb, eb, fb = _hap_bounds(mosaic, int(b), total)
    cuts = np.union1d(sa, sb)
    ia = np.searchsorted(sa, cuts, side="right") - 1
    ib = np.searchsorted(sb, cuts, side="right") - 1
    same = fa[ia] == fb[ib]
    ends = np.append(cuts[1:], total)
    f = fa[ia]
    # merge consecutive IBD pieces that copy the same founder
    keep = same.copy()
    keep[1:] &= ~(same[:-1] & (f[1:] == f[:-1]))
    starts = cuts[keep]
    # a run ends where the next piece is not IBD to the same founder
    last = same.copy()
    last[:-1] &= ~(same[1:] & (f[1:] == f[:-1]))
    return starts, ends[last], f[keep].astype(np.int32)


def ibd_segments(map: GenomeMap, mosaic: Mosaic, i: int, j: int) -> IBDSegments:
    """IBD segments between individuals ``i`` and ``j`` (rows ``2i, 2i+1`` and ``2j, 2j+1``),
    over the four haplotype pairs, cut at chromosome boundaries."""
    bounds = map.chrom_ticks.astype(np.int64)
    parts = []
    for si in range(2):
        for sj in range(2):
            s, e, f = haplotype_ibd(map, mosaic, 2 * i + si, 2 * j + sj)
            if s.size == 0:
                continue
            c0 = np.searchsorted(bounds, s, side="right") - 1
            c1 = np.searchsorted(bounds, e - 1, side="right") - 1
            reps = (c1 - c0 + 1).astype(np.int64)
            idx = np.repeat(np.arange(s.size), reps)
            chrom = c0[idx] + (np.arange(idx.size) - np.repeat(np.cumsum(reps) - reps, reps))
            st = np.maximum(s[idx], bounds[chrom])
            en = np.minimum(e[idx], bounds[chrom + 1])
            parts.append((np.full(idx.size, si, np.int8), np.full(idx.size, sj, np.int8),
                          chrom.astype(np.int32), st, en, f[idx]))
    if not parts:
        z = np.zeros(0, dtype=np.int64)
        return IBDSegments(z.astype(np.int8), z.astype(np.int8), z.astype(np.int32), z, z,
                           z.astype(float), z.astype(float), z.astype(np.int32))
    hi, hj, chrom, st, en, f = (np.concatenate(x) for x in zip(*parts))
    base = bounds[chrom]
    return IBDSegments(hi, hj, chrom, st, en, _cm(map, st - base), _cm(map, en - base), f)


def sharing_ticks(map: GenomeMap, mosaic: Mosaic, pairs) -> np.ndarray:
    """(k, 3) int64 ticks in IBD1, in IBD2, and summed over the four haplotype pairs, for
    ``pairs`` (k, 2) of individual rows of ``mosaic``."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    n_ind = mosaic.n_haps // 2
    if pairs.size and (pairs.min() < 0 or pairs.max() >= n_ind):
        raise IndexError("pair index out of range of the mosaic's individuals")
    rows = np.empty((pairs.shape[0], 4), dtype=np.int64)
    rows[:, 0] = 2 * pairs[:, 0]
    rows[:, 1] = 2 * pairs[:, 0] + 1
    rows[:, 2] = 2 * pairs[:, 1]
    rows[:, 3] = 2 * pairs[:, 1] + 1
    out = np.zeros((pairs.shape[0], 3), dtype=np.int64)
    if pairs.shape[0]:
        _kern().pair_sharing(mosaic.offsets, mosaic.left, mosaic.founder, rows,
                             np.int64(map.total_ticks), out)
    return out


def ibd_sharing(map: GenomeMap, mosaic: Mosaic, pairs, labels=None) -> IBDSharing:
    """IBD state proportions, realized kinship and shared cM for pairs of individuals.

    Parameters
    ----------
    map : GenomeMap (linked)
    mosaic : Mosaic
        Rows ``2r, 2r+1`` are individual ``r``.
    pairs : (k, 2) int
        Individual rows of ``mosaic``.
    labels : (n,) int64, optional
        Names of the mosaic's individuals reported in ``i``, ``j`` (default the rows).
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    t = sharing_ticks(map, mosaic, pairs).astype(np.float64)
    total = float(map.total_ticks)
    ibd1, ibd2 = t[:, 0] / total, t[:, 1] / total
    lab = (lambda r: r) if labels is None else (lambda r: np.asarray(labels)[r])
    return IBDSharing(i=lab(pairs[:, 0]), j=lab(pairs[:, 1]), ibd0=1.0 - ibd1 - ibd2,
                      ibd1=ibd1, ibd2=ibd2, kinship=t[:, 2] / (4.0 * total),
                      shared_cm=_cm(map, t[:, 0] + t[:, 1]))


def _group_segments_by_founder(mosaic: Mosaic, total: int):
    """Group all segments of ``mosaic`` by founder haplotype (skipping singleton founders),
    sorted by start within each group, using compact int32/uint32 arrays when safe."""
    n_seg = int(mosaic.left.shape[0])
    hap_dtype = np.int32 if mosaic.n_haps < (1 << 31) else np.int64
    tick_dtype = np.uint32 if total < (1 << 32) else np.int64
    if n_seg == 0:
        return (np.zeros(0, dtype=hap_dtype), np.zeros(0, dtype=tick_dtype),
                np.zeros(0, dtype=tick_dtype), np.zeros(1, dtype=np.int64))
    off = mosaic.offsets
    hap = np.repeat(np.arange(mosaic.n_haps, dtype=hap_dtype), np.diff(off))
    start = mosaic.left.astype(tick_dtype, copy=False)
    end = np.empty(n_seg, dtype=tick_dtype)
    end[:-1] = start[1:]
    end[off[1:] - 1] = total
    founder = mosaic.founder
    f_max = int(founder.max())
    if f_max >= 0 and f_max < max(2_000_000, 4 * n_seg):
        return _kern().group_by_founder_and_start(hap, start, end, founder, f_max + 1)
    # Fallback for extremely sparse/large founder ids: packed 64-bit sort if it fits
    wf = f_max.bit_length() if f_max >= 0 else 64
    ws = int(total).bit_length()
    if f_max >= 0 and wf + ws <= 63:
        packed = (founder.astype(np.int64) << ws) | start.astype(np.int64)
        order = np.argsort(packed, kind="stable")
    else:
        order = np.lexsort((start, founder))
    hap, start, end, founder = hap[order], start[order], end[order], founder[order]
    cut = np.flatnonzero(founder[1:] != founder[:-1]) + 1
    group_off = np.concatenate([[0], cut, [founder.size]]).astype(np.int64)
    return hap, start, end, group_off


def ibd_kinship(map: GenomeMap, mosaic: Mosaic):
    """Sparse realized kinship matrix of the individuals of ``mosaic``.

    Only pairs of haplotypes that copy a common founder haplotype somewhere are visited: the
    segments of all haplotypes are grouped by founder haplotype and, within a group, swept in
    order of start to emit the overlapping pairs. Cost is linear in the segments plus the
    number of overlapping segment pairs (which bounds the number of stored entries); unrelated
    pairs are never looked at.

    Returns
    -------
    scipy.sparse.csr_matrix, (n, n) float64
        ``Phi[r, s]`` = realized kinship of individuals ``r`` and ``s`` (rows ``2r, 2r+1`` of
        the mosaic); ``Phi[r, r] = (1 + F_r)/2`` with ``F_r`` the realized autozygosity. Zero
        entries are not stored.
    """
    import scipy.sparse as sp

    n = mosaic.n_haps // 2
    total = int(map.total_ticks)
    hap, start, end, group_off = _group_segments_by_founder(mosaic, total)
    k = _kern()
    counts = np.zeros(max(group_off.size - 1, 0), dtype=np.int64)
    if counts.size:
        k.overlap_count(hap, start, end, group_off, counts)
    out_off = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=out_off[1:])
    n_pairs = int(out_off[-1])
    ea = np.empty(n_pairs, dtype=hap.dtype)
    eb = np.empty(n_pairs, dtype=hap.dtype)
    el = np.empty(n_pairs, dtype=start.dtype)
    if n_pairs:
        k.overlap_fill(hap, start, end, group_off, out_off[:-1].copy(), ea, eb, el)
    ia, ib = ea >> 1, eb >> 1
    w = el.astype(np.float64) / (4.0 * float(total))
    # every haplotype pair is emitted once: mirror it (a within-individual pair adds 2x to
    # the diagonal, as both orders count); the diagonal's own pairs (a, a) give 1/2
    diag = np.arange(n, dtype=ia.dtype)
    rows = np.concatenate([ia, ib, diag])
    cols = np.concatenate([ib, ia, diag])
    vals = np.concatenate([w, w, np.full(n, 0.5)])
    phi = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    phi.sum_duplicates()
    return phi


def ibd_sharing_all(map: GenomeMap, mosaic: Mosaic, min_kinship: float = 0.0
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-sweep exact IBD sharing for all distinct pairs ``(r < s)`` with realized kinship
    strictly above ``min_kinship``.

    Returns ``(r, s, kinship, ibd1, ibd2, shared_cm)``, with ``r, s`` individual rows of
    ``mosaic`` (``r < s``). Matches `ibd_kinship` + `ibd_sharing` exactly in one sweep.
    """
    n = mosaic.n_haps // 2
    total = int(map.total_ticks)
    hap, start, end, group_off = _group_segments_by_founder(mosaic, total)
    k = _kern()
    counts = np.zeros(max(group_off.size - 1, 0), dtype=np.int64)
    if counts.size:
        k.overlap_count_diff_ind(hap, start, end, group_off, counts)
    out_off = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=out_off[1:])
    m = int(out_off[-1])
    if m == 0:
        z_i = np.zeros(0, dtype=np.int64)
        z_f = np.zeros(0, dtype=np.float64)
        return z_i, z_i, z_f, z_f, z_f, z_f
    ea = np.empty(m, dtype=hap.dtype)
    eb = np.empty(m, dtype=hap.dtype)
    es = np.empty(m, dtype=start.dtype)
    ee = np.empty(m, dtype=start.dtype)
    k.overlap_fill_pieces_diff_ind(hap, start, end, group_off, out_off[:-1].copy(), ea, eb, es, ee)
    # ea < eb and (ea >> 1) < (eb >> 1) because distinct individuals have disjoint [2i, 2i+1]
    ia = ea >> 1
    ib = eb >> 1
    combo = (((ea & 1) << 1) | (eb & 1)).astype(np.int8)
    del ea, eb
    # Group overlap pieces by individual pair (ia, ib)
    if n < (1 << 31):
        key = ia.astype(np.int64) * np.int64(n) + ib.astype(np.int64)
        order = np.argsort(key, kind="stable")
        skey = key[order]
        del key
        cuts = np.flatnonzero(skey[1:] != skey[:-1]) + 1
        first = np.empty(cuts.size + 1, dtype=np.int64)
        first[0] = 0
        first[1:] = cuts
        pair_off = np.empty(cuts.size + 2, dtype=np.int64)
        pair_off[:-1] = first
        pair_off[-1] = skey.size
        pr = skey[first] // np.int64(n)
        ps = skey[first] % np.int64(n)
        del skey
    else:
        order = np.lexsort((ib, ia))
        sia, sib = ia[order], ib[order]
        cuts = np.flatnonzero((sia[1:] != sia[:-1]) | (sib[1:] != sib[:-1])) + 1
        first = np.empty(cuts.size + 1, dtype=np.int64)
        first[0] = 0
        first[1:] = cuts
        pair_off = np.empty(cuts.size + 2, dtype=np.int64)
        pair_off[:-1] = first
        pair_off[-1] = sia.size
        pr, ps = sia[first].astype(np.int64), sib[first].astype(np.int64)
        del sia, sib
    combo, es, ee = combo[order], es[order], ee[order]
    del order, ia, ib
    n_pairs = pr.shape[0]
    s1 = np.empty(n_pairs, dtype=np.int64)
    s2 = np.empty(n_pairs, dtype=np.int64)
    sc = np.empty(n_pairs, dtype=np.int64)
    k.pair_ibd_totals(pair_off, combo, es, ee, s1, s2, sc)
    tot_f = float(total)
    kin = sc.astype(np.float64) / (4.0 * tot_f)
    keep = kin > min_kinship
    if not keep.all():
        pr, ps, kin, s1, s2 = pr[keep], ps[keep], kin[keep], s1[keep], s2[keep]
    s1f = s1.astype(np.float64)
    s2f = s2.astype(np.float64)
    return pr, ps, kin, s1f / tot_f, s2f / tot_f, _cm(map, s1f + s2f)
