"""Plain Python/numpy reference implementations of the genome kernels, for tests.

Written for clarity, not speed: every function works one gamete or one haplotype at a time
straight from the definitions in docs/architecture/beta_design.md (sections 4.2-4.6).
"""

from __future__ import annotations

import numpy as np

INF = 1 << 40


def ref_assemble(counts, u, bnd, chrom_ticks, start):
    """Reference of `kernels.assemble_switches`: per-gamete switch lists and starts."""
    counts = np.asarray(counts)
    n_g, n_c = counts.shape
    out, new_start = [], np.array(start, dtype=np.uint8).copy()
    ui = 0
    for g in range(n_g):
        events = []
        for c in range(n_c):
            lo, hi = int(chrom_ticks[c]), int(chrom_ticks[c + 1])
            if c > 0 and bnd[g, c - 1]:
                events.append(lo)
            for _ in range(counts[g, c]):
                events.append(lo + min(int(u[ui] * (hi - lo)), hi - lo - 1))
                ui += 1
        kept = []
        for x in sorted(set(events)):
            if events.count(x) % 2:
                if x == 0:
                    new_start[g] ^= 1
                else:
                    kept.append(x)
        out.append(kept)
    return out, new_start


def mosaic_lists(mos):
    """Mosaic as a list of (left list, founder list) per haplotype."""
    return [(list(map(int, mos.left[mos.offsets[h]:mos.offsets[h + 1]])),
             list(map(int, mos.founder[mos.offsets[h]:mos.offsets[h + 1]])))
            for h in range(mos.n_haps)]


def ref_compose(parents, pog, start, switch_lists):
    """Reference of `compose` on list-form parents: returns list-form gamete mosaics."""
    out = []
    for q, p in enumerate(pog):
        strands = [2 * p + start[q], 2 * p + 1 - start[q]]
        bounds = [0] + list(switch_lists[q]) + [INF]
        pieces = []
        for i in range(len(bounds) - 1):
            a, b = bounds[i], bounds[i + 1]
            left, founder = parents[strands[i % 2]]
            for s in range(len(left)):
                seg_a = left[s]
                seg_b = left[s + 1] if s + 1 < len(left) else INF
                lo, hi = max(a, seg_a), min(b, seg_b)
                if lo < hi:
                    pieces.append((lo, founder[s]))
        merged = []
        for lo, f in pieces:
            if not merged or merged[-1][1] != f:
                merged.append((lo, f))
        out.append(([x for x, _ in merged], [f for _, f in merged]))
    return out


def ref_origin_at(left, founder, ticks):
    """Founder id of a list-form haplotype at each tick."""
    idx = np.searchsorted(np.asarray(left, dtype=np.int64), np.asarray(ticks, dtype=np.int64),
                          side="right") - 1
    return np.asarray(founder, dtype=np.int32)[idx]


def ref_decode(mos, ticks, founder_alleles_at_sites):
    """(n_haps, w) alleles of every mosaic haplotype at sites with the given ticks.

    ``founder_alleles_at_sites`` is (K, w): founder haplotype alleles at the same sites.
    """
    out = np.empty((mos.n_haps, len(ticks)), dtype=np.uint8)
    for h, (left, founder) in enumerate(mosaic_lists(mos)):
        f = ref_origin_at(left, founder, ticks)
        out[h] = founder_alleles_at_sites[f, np.arange(len(ticks))]
    return out


def strand_at(t, ticks):
    """(G, m) strand of each gamete at each tick: start xor parity of switches <= tick."""
    ticks = np.asarray(ticks, dtype=np.int64)
    out = np.empty((t.n_gametes, ticks.shape[0]), dtype=np.uint8)
    for q in range(t.n_gametes):
        sw = np.asarray(t.switches[t.offsets[q]:t.offsets[q + 1]], dtype=np.int64)
        out[q] = (int(t.start[q]) + np.searchsorted(sw, ticks, side="right")) % 2
    return out


def strand_at_fast(t, ticks):
    """Vectorized `strand_at` for many gametes (keys gamete * 2**32 + tick)."""
    ticks = np.asarray(ticks, dtype=np.int64)
    q = np.repeat(np.arange(t.n_gametes, dtype=np.int64), np.diff(t.offsets))
    keys = q * (1 << 32) + t.switches.astype(np.int64)
    probe = np.arange(t.n_gametes, dtype=np.int64)[:, None] * (1 << 32) + ticks[None, :]
    n_le = np.searchsorted(keys, probe, side="right") - t.offsets[:-1, None]
    return ((t.start[:, None].astype(np.int64) + n_le) % 2).astype(np.uint8)


def ref_dense_linked(P, pidx, t, ticks):
    """Reference of `kernels.dense_apply_linked`: (n, 2, M) offspring arrays."""
    st = strand_at(t, ticks)
    g, m = len(pidx), len(ticks)
    out = np.empty((g // 2, 2, m), dtype=P.dtype)
    for q in range(g):
        out[q // 2, q % 2] = P[pidx[q], st[q], np.arange(m)]
    return out


def ref_dense_unlinked(P, pidx, strand_bits):
    """Reference of `kernels.dense_apply_unlinked`."""
    m = P.shape[2]
    st = np.unpackbits(strand_bits, axis=1, count=m)
    g = len(pidx)
    out = np.empty((g // 2, 2, m), dtype=P.dtype)
    for q in range(g):
        out[q // 2, q % 2] = P[pidx[q], st[q], np.arange(m)]
    return out


def ref_mark(mos, hap_rows, t_lo, t_hi, k):
    """Reference of `kernels.mark_founders`: sorted founders overlapping ``[t_lo, t_hi]``."""
    seen = set()
    for h in np.asarray(hap_rows).ravel():
        left, founder = mosaic_lists(mos)[h]
        for s in range(len(left)):
            seg_b = left[s + 1] if s + 1 < len(left) else INF
            if left[s] <= t_hi and seg_b > t_lo:
                seen.add(founder[s])
    return np.array(sorted(seen), dtype=np.int64)


def random_minimal_mosaic(rng, n_haps, n_founders, total_ticks, mean_segments=4.0):
    """List-form random minimal mosaics on ``[0, total_ticks)`` with founders < n_founders."""
    out = []
    for _ in range(n_haps):
        k = rng.poisson(mean_segments)
        cuts = sorted(set(rng.integers(1, total_ticks, size=k).tolist()))
        left = [0] + cuts
        founder = rng.integers(0, n_founders, size=len(left)).tolist()
        ml, mf = [], []
        for a, f in zip(left, founder):
            if not mf or mf[-1] != f:
                ml.append(a)
                mf.append(f)
        out.append((ml, mf))
    return out


def lists_to_arrays(lists):
    """(offsets, left, founder) arrays of list-form mosaics."""
    lengths = [len(left) for left, _ in lists]
    offsets = np.zeros(len(lists) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    left = np.array([x for lft, _ in lists for x in lft], dtype=np.uint32)
    founder = np.array([f for _, fd in lists for f in fd], dtype=np.int32)
    return offsets, left, founder
