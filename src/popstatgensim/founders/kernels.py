"""Numba kernels of the founder generators (imported lazily by the generators that use them)."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

__all__ = ["copy_read", "copy_take", "copy_key", "draw_bits", "pack_bits", "pack_site",
           "transpose_tile"]


@njit(cache=True, inline="always")
def _dense_source(v, leaf, a, cumq, P):
    """Panel row chosen by the uniform ``v``: leaf ``leaf`` (or, for an admixed haplotype with
    ``a >= 0``, the leaf where ``v`` falls in ``cumq[a]``), then a uniform haplotype of it."""
    if a >= 0:
        n_leaves = cumq.shape[1]
        leaf = 0
        while leaf < n_leaves - 1 and v >= cumq[a, leaf]:
            leaf += 1
        lo = cumq[a, leaf - 1] if leaf > 0 else 0.0
        width = cumq[a, leaf] - lo
        v = (v - lo) / width if width > 0 else 0.0
    h = int(v * P)
    if h >= P:
        h = P - 1
    return leaf * P + h


_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_TWO53 = 1.0 / 9007199254740992.0


@njit(cache=True, inline="always")
def _mix(z):
    """SplitMix64's finalizer: a bijective mixing of a 64-bit integer."""
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def copy_key(seed, row):
    """Key of the switch stream of haplotype ``row``."""
    return _mix(np.uint64(seed) ^ _mix(np.uint64(row) + _GOLDEN))


@njit(cache=True, inline="always")
def _bits53(key, ctr):
    return _mix(key + (ctr + np.uint64(1)) * _GOLDEN) >> np.uint64(11)


@njit(cache=True, inline="always")
def _source_at(key, j, thr, src, leaf, adm, cumq, P):
    """The row copied at site ``j`` given the row ``src`` copied before it: a fresh draw when
    uniform ``3 j`` falls below the switch probability. Both uniforms are drawn and the new row
    selected without a branch (the switch is a coin flip at most sites); the same rows as
    `_dense_source` after a branch."""
    c = np.uint64(3) * np.uint64(j)
    v = np.float64(_bits53(key, c + np.uint64(1))) * _TWO53
    if adm < 0:
        h = np.int64(v * P)
        cand = leaf * P + (h if h < P else P - 1)
    else:
        cand = _dense_source(v, leaf, adm, cumq, P)
    return cand if _bits53(key, c) < thr[j] else src


@njit(cache=True, inline="always")
def _source_back(key, j, thr, leaf, adm, cumq, P):
    """The row copied at site ``j``, looking back to the last switch at or before it."""
    three = np.uint64(3)
    while _bits53(key, three * np.uint64(j)) >= thr[j]:
        j -= 1
    return _dense_source(np.float64(_bits53(key, three * np.uint64(j) + np.uint64(1))) * _TWO53,
                         leaf, adm, cumq, P)


@njit(cache=True, inline="always")
def _allele(key, j, src, leaf, adm, ov_idx, ov_thr, panel, P, overlay):
    """Allele at site ``j`` of a haplotype copying panel row ``src``: the panel's, or at an
    overlay site a draw from uniform ``3 j + 2`` (selected without a branch)."""
    x = panel[src, j]
    if overlay:
        o = ov_idx[j]
        lf = leaf if adm < 0 else src // P
        d = np.uint8(_bits53(key, np.uint64(3) * np.uint64(j) + np.uint64(2))
                     < ov_thr[lf, o if o > 0 else 0])
        x = d if o >= 0 else x
    return x


@njit(cache=True, parallel=True)
def copy_read(rows, a, b, thr, ov_idx, ov_thr, panel, row_leaf, row_adm, cumq, P, seed, out):
    """Alleles of haplotypes ``rows`` at sites ``a:b`` into ``out`` (len(rows), b - a).

    Each haplotype copies a panel row and re-chooses it, afresh, at site ``j`` when uniform
    number ``3 j`` of its counter-based stream (`copy_key`, SplitMix64) falls below the switch
    probability ``thr[j] / 2^53`` (``1 - exp(-expected switches in the gap)``; ``2^53``, a
    certain switch, at the first site of every chromosome); uniform ``3 j + 1`` then picks the
    new row. That is the Poisson copying process exactly (only a gap's last switch matters, and
    its row is a fresh draw). At an overlay site (``ov_idx[j] = o >= 0``) the allele is not
    copied but drawn: 1 when uniform ``3 j + 2`` is below ``ov_thr[leaf, o] / 2^53``, the
    frequency of the leaf of the row being copied (its own leaf, or for an admixed haplotype
    the leaf of its current ancestry tract). As every site has its own uniforms, any haplotype
    and site range can be drawn alone: the row in force at ``a`` is found by looking back to
    the last switch.
    """
    overlay = ov_thr.shape[1] > 0
    for k in prange(rows.shape[0]):
        r = rows[k]
        leaf = row_leaf[r]
        adm = row_adm[r]
        key = copy_key(seed, r)
        if b <= a:
            continue
        src = _source_back(key, a, thr, leaf, adm, cumq, P)
        out[k, 0] = _allele(key, a, src, leaf, adm, ov_idx, ov_thr, panel, P, overlay)
        for jj in range(a + 1, b):
            src = _source_at(key, jj, thr, src, leaf, adm, cumq, P)
            out[k, jj - a] = _allele(key, jj, src, leaf, adm, ov_idx, ov_thr, panel, P, overlay)


@njit(cache=True, parallel=True)
def copy_take(rows, sites, thr, ov_idx, ov_thr, panel, row_leaf, row_adm, cumq, P, seed, back,
              out):
    """Alleles of haplotypes ``rows`` at the sorted sites ``sites`` into ``out``
    (len(rows), len(sites)): the alleles `copy_read` gives at those sites.

    Two walks from site to site, both exact. Forward (``back`` False, for dense reads): check
    for a switch at every site in between, and look back to the last switch (as `copy_read` does
    at its first site) across a gap of more than 64 sites. Backward (``back`` True, for sparse
    reads): look back from the new site for the last switch, but no further than the site before
    (where the row in force is known); one uniform per site passed and a second only at the
    switch found, so a read of scattered sites does not pay for the sites before the last switch.
    """
    overlay = ov_thr.shape[1] > 0
    n_s = sites.shape[0]
    three = np.uint64(3)
    for k in prange(rows.shape[0]):
        r = rows[k]
        leaf = row_leaf[r]
        adm = row_adm[r]
        key = copy_key(seed, r)
        src = np.int64(0)
        cur = np.int64(-1)                 # the site ``src`` is in force at
        for i in range(n_s):
            s = sites[i]
            if back:
                j = s
                while j > cur and _bits53(key, three * np.uint64(j)) >= thr[j]:
                    j -= 1
                if j > cur:                # the last switch in (cur, s]: its row
                    v = np.float64(_bits53(key, three * np.uint64(j) + np.uint64(1))) * _TWO53
                    src = _dense_source(v, leaf, adm, cumq, P)
            elif cur < 0 or s - cur > 64:
                src = _source_back(key, s, thr, leaf, adm, cumq, P)
            else:
                for jj in range(cur + 1, s + 1):
                    src = _source_at(key, jj, thr, src, leaf, adm, cumq, P)
            cur = s
            out[k, i] = _allele(key, s, src, leaf, adm, ov_idx, ov_thr, panel, P, overlay)


_MAGIC = np.uint64(0x8040201008040201)   # gathers the low bits of 8 bytes, first byte on top


@njit(cache=True, inline="always")
def _bit(x, t, f):
    return np.int64(x < t) | f


@njit(cache=True, nogil=True)
def _draw_run(u, o, wi, r0, ra, rb, a, c, t, f, out, counts, packed):
    """Rows ``ra:rb`` (one threshold row ``t``, ``f``) of one segment: see `draw_bits`.

    Byte columns of 8 sites, rows innermost: the 8 thresholds and counts stay in registers and
    each row costs one contiguous read of 8 uniforms and one byte store."""
    nb = wi >> 3
    for jb in range(nb):
        j = c + (jb << 3)
        t0, t1, t2, t3 = t[j], t[j + 1], t[j + 2], t[j + 3]
        t4, t5, t6, t7 = t[j + 4], t[j + 5], t[j + 6], t[j + 7]
        f0, f1, f2, f3 = np.int64(f[j]), np.int64(f[j + 1]), np.int64(f[j + 2]), np.int64(f[j + 3])
        f4, f5, f6, f7 = np.int64(f[j + 4]), np.int64(f[j + 5]), np.int64(f[j + 6]), np.int64(f[j + 7])
        n0 = n1 = n2 = n3 = n4 = n5 = n6 = n7 = 0
        col = (a + j) >> 3
        for r in range(ra, rb):
            q = o + (r - r0) * wi + (jb << 3)
            b0, b1 = _bit(u[q], t0, f0), _bit(u[q + 1], t1, f1)
            b2, b3 = _bit(u[q + 2], t2, f2), _bit(u[q + 3], t3, f3)
            b4, b5 = _bit(u[q + 4], t4, f4), _bit(u[q + 5], t5, f5)
            b6, b7 = _bit(u[q + 6], t6, f6), _bit(u[q + 7], t7, f7)
            n0 += b0
            n1 += b1
            n2 += b2
            n3 += b3
            n4 += b4
            n5 += b5
            n6 += b6
            n7 += b7
            if packed:
                out[r, col] = ((b0 << 7) | (b1 << 6) | (b2 << 5) | (b3 << 4) | (b4 << 3)
                               | (b5 << 2) | (b6 << 1) | b7)
            else:
                out[r, a + j], out[r, a + j + 1] = b0, b1
                out[r, a + j + 2], out[r, a + j + 3] = b2, b3
                out[r, a + j + 4], out[r, a + j + 5] = b4, b5
                out[r, a + j + 6], out[r, a + j + 7] = b6, b7
        counts[a + j] += n0
        counts[a + j + 1] += n1
        counts[a + j + 2] += n2
        counts[a + j + 3] += n3
        counts[a + j + 4] += n4
        counts[a + j + 5] += n5
        counts[a + j + 6] += n6
        counts[a + j + 7] += n7
    rem = wi - (nb << 3)
    if rem:                                       # a partial last byte (only at the map's end)
        j = c + (nb << 3)
        for r in range(ra, rb):
            q = o + (r - r0) * wi + (nb << 3)
            byte = 0
            for s in range(rem):
                bit = _bit(u[q + s], t[j + s], np.int64(f[j + s]))
                counts[a + j + s] += bit
                byte = (byte << 1) | bit
                if not packed:
                    out[r, a + j + s] = bit
            if packed:
                out[r, (a + j) >> 3] = byte << (8 - rem)


@njit(cache=True, nogil=True)
def draw_bits(u, seg_off, seg_w, r0, r1, a, row_thr, thr, full, out, counts, packed):
    """Bernoulli alleles of rows ``r0:r1`` at sites ``a:a + W``, written straight into storage.

    Thresholding, bit packing, column counts and the copy into the store in one pass. The
    ``W`` sites are consecutive segments (stream blocks) of ``seg_w[i]`` sites, each with its
    own row-major uniforms.

    Parameters
    ----------
    u : (N,) uint32
        Uniform 32-bit integers: ``u[seg_off[i] + (r - r0) * seg_w[i] + j]`` decides row ``r``
        at site ``j`` of segment ``i``.
    seg_off, seg_w : (S,) int64
        Offset in ``u`` and width of each segment; the widths sum to ``W``, and every one but
        the last is a multiple of 8.
    r0, r1 : int
        Rows to fill.
    a : int
        First site, a multiple of 8.
    row_thr : (K,) int64
        Row of ``thr`` and ``full`` used by each haplotype row (rows sharing one are handled
        together, so consecutive rows of one deme are fastest).
    thr : (T, W) uint32
        Allele 1 is drawn when ``u < thr`` ...
    full : (T, W) uint8
        ... or when ``full`` is 1 (frequency 1).
    out : (K, M) uint8, or (K, ceil(M / 8)) uint8 when ``packed``
        The store: alleles, or ``np.packbits(alleles, axis=1)`` (most significant bit first);
        the bytes of sites ``a:a + W`` are overwritten, trailing bits of a partial byte with 0.
    counts : (M,) int64, updated in place
        ``counts[a + j]`` is increased by the number of allele-1 draws at site ``a + j``.
    packed : bool
    """
    ra = r0
    while ra < r1:
        k = row_thr[ra]
        rb = ra + 1
        while rb < r1 and row_thr[rb] == k:
            rb += 1
        t = thr[k]
        f = full[k]
        c = 0
        for i in range(seg_w.shape[0]):
            _draw_run(u, seg_off[i], seg_w[i], r0, ra, rb, a, c, t, f, out, counts, packed)
            c += seg_w[i]
        ra = rb


@njit(cache=True)
def pack_bits(blk, a, out, counts, packed):
    """Write a ``(K, w)`` uint8 block of alleles at sites ``a:a + w`` into the store.

    ``out``, ``counts`` and ``packed`` as in `draw_bits`; nonzero entries count as allele 1 in
    the packed store (as ``np.packbits`` does), and ``counts`` adds the entries themselves.
    """
    k, w = blk.shape
    nb = (w + 7) >> 3
    b0 = a >> 3
    bits = np.zeros(nb * 8, dtype=np.uint8)
    bits64 = bits.view(np.uint64)
    local = np.zeros(w, dtype=np.int64)
    for r in range(k):
        for j in range(w):
            v = blk[r, j]
            local[j] += v
            bits[j] = np.uint8(v != 0)
        if packed:
            for jb in range(nb):
                out[r, b0 + jb] = np.uint8((bits64[jb] * _MAGIC) >> np.uint64(56))
        else:
            for j in range(w):
                out[r, a + j] = blk[r, j]
    for j in range(w):
        counts[a + j] += local[j]


# ---------------------------------------------------------------------------------------------
# Tree-sequence founders (`treeseq.TreeSequenceHaplotypes`): a tile is decoded one site at a
# time (every haplotype at once), so it is packed per site and then bit-transposed to rows.
# ---------------------------------------------------------------------------------------------

_T1 = np.uint64(0x00AA00AA00AA00AA)
_T2 = np.uint64(0x0000CCCC0000CCCC)
_T3 = np.uint64(0x00000000F0F0F0F0)


@njit(cache=True)
def pack_site(g, row):
    """Pack site alleles ``g`` (one 0/1 per haplotype) into ``row``: haplotype ``r`` at bit
    ``7 - r % 8`` of byte ``r // 8`` (``np.packbits`` order; the padding bits stay 0)."""
    k = g.shape[0]
    full = k >> 3
    for b in range(full):
        r = b << 3
        x = 0
        for i in range(8):
            x = (x << 1) | (g[r + i] & 1)
        row[b] = np.uint8(x)
    if k & 7:
        x = 0
        for i in range(k & 7):
            x |= (g[(full << 3) + i] & 1) << (7 - i)
        row[full] = np.uint8(x)


@njit(cache=True, parallel=True)
def transpose_tile(P, n_rows, out):
    """Bit-transpose ``P`` (sites, ceil(K/8)), site ``j`` packed by `pack_site`, into ``out``
    (K, sites/8): row ``r`` holds haplotype ``r``'s alleles at sites ``j`` as bit ``7 - j % 8``
    of byte ``j // 8``, as ``np.packbits(axis=1)``. ``P`` has a multiple of 8 rows (padding
    sites zero); only the first ``n_rows`` rows of ``out`` are written."""
    n_c = P.shape[0] >> 3
    n_h = P.shape[1]
    for h in prange(n_h):
        r0 = h << 3
        nr = min(8, n_rows - r0)
        for c in range(n_c):
            j0 = c << 3
            x = np.uint64(0)
            for i in range(8):                      # site j0 + i: byte i from the top
                x = (x << np.uint64(8)) | np.uint64(P[j0 + i, h])
            t = (x ^ (x >> np.uint64(7))) & _T1
            x = x ^ t ^ (t << np.uint64(7))
            t = (x ^ (x >> np.uint64(14))) & _T2
            x = x ^ t ^ (t << np.uint64(14))
            t = (x ^ (x >> np.uint64(28))) & _T3
            x = x ^ t ^ (t << np.uint64(28))
            for k in range(nr):                     # haplotype r0 + k: byte k from the top
                out[r0 + k, c] = np.uint8((x >> np.uint64(56 - 8 * k)) & np.uint64(0xFF))
