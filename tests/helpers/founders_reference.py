"""Reference computations for founder-generator tests: F_ST, r^2 by distance, kernel oracle."""

import numpy as np


def hudson_fst(pa, pb, na, nb):
    """Hudson's F_ST (Bhatia et al. 2013) as a ratio of averages over sites.

    ``pa``, ``pb``: sample allele frequencies; ``na``, ``nb``: sample sizes in haplotypes.
    """
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    num = (pa - pb) ** 2 - pa * (1 - pa) / (na - 1) - pb * (1 - pb) / (nb - 1)
    den = pa * (1 - pb) + pb * (1 - pa)
    return num.sum() / den.sum()


def r2_at_lag(h, lag):
    """Unbiased r^2 between sites ``j`` and ``j + lag`` of haplotypes ``h`` (K, M).

    Returns the per-pair values ``r^2 - (1 - r^2) / (K - 2)`` for pairs where both sites are
    polymorphic.
    """
    h = np.asarray(h, dtype=np.float64)
    k = h.shape[0]
    p = h.mean(axis=0)
    sd = h.std(axis=0)
    x, y = h[:, :-lag], h[:, lag:]
    cov = (x * y).mean(axis=0) - p[:-lag] * p[lag:]
    ok = (sd[:-lag] > 0) & (sd[lag:] > 0)
    r2 = cov[ok] ** 2 / (sd[:-lag][ok] ** 2 * sd[lag:][ok] ** 2)
    return r2 - (1 - r2) / (k - 2), np.flatnonzero(ok)


def _dense_source(v, leaf, a, cumq, P):
    if a >= 0:
        q = cumq[a]
        leaf = min(int(np.sum(v >= q[:-1])), len(q) - 1)
        lo = q[leaf - 1] if leaf > 0 else 0.0
        v = (v - lo) / (q[leaf] - lo)
    return leaf * P + min(int(v * P), P - 1)


def copy_block_reference(panel, carry, ev_off, ev_col, ev_src, dcol, dprob, du, row_leaf,
                         row_adm, cumq, P):
    """Plain numpy version of ``founders.kernels.copy_block``: returns (out, new carry)."""
    k, w = carry.shape[0], panel.shape[1]
    out = np.empty((k, w), dtype=np.uint8)
    carry = carry.copy()
    for r in range(k):
        s = carry[r]
        cols, srcs = ev_col[ev_off[r]:ev_off[r + 1]], ev_src[ev_off[r]:ev_off[r + 1]]
        for j in range(w):
            d = np.flatnonzero(dcol == j)
            if d.size and du[r, d[0]] < dprob[d[0]]:
                s = _dense_source(du[r, d[0]] / dprob[d[0]], row_leaf[r], row_adm[r], cumq, P)
            hit = np.flatnonzero(cols == j)
            if hit.size:
                s = srcs[hit[-1]]
            out[r, j] = panel[s, j]
        carry[r] = s
    return out, carry


def assemble_reference(rows, n_sites, packed, blocks):
    """The numpy block assembly ``founders.base._assemble`` used before its compiled kernel:
    returns (haplotypes, pooled frequency)."""
    from popstatgensim.genome.founders import PACK_THRESHOLD, FounderHaplotypes

    if packed is None:
        packed = rows * n_sites > PACK_THRESHOLD
    buf = (np.zeros((rows, (n_sites + 7) // 8), dtype=np.uint8) if packed
           else np.empty((rows, n_sites), dtype=np.uint8))
    counts = np.zeros(n_sites, dtype=np.int64)
    for a, blk in blocks:
        b = a + blk.shape[1]
        counts[a:b] = blk.sum(axis=0, dtype=np.int64)
        if packed:
            buf[:, a // 8:(b + 7) // 8] = np.packbits(blk, axis=1)
        else:
            buf[:, a:b] = blk
    haps = (FounderHaplotypes.from_packed(buf, n_sites, copy=False) if packed
            else FounderHaplotypes(buf, packed=False))
    return haps, counts / rows


def frequency_model_reference(spec, genome, rng, packed=None):
    """Founders of a frequency-model spec (`Independent`, `Structured`) drawn the way
    ``_FrequencyModel.generate`` drew them before the tiled kernel: one ``_draw_block`` per
    stream block of ``_block_width(2 n)`` sites, assembled with numpy. The oracle for the
    bit-for-bit identity of the founder stream."""
    from popstatgensim.founders import base

    r_layout, r_freq, r_alleles = rng.spawn(3)
    layout = spec._layout(r_layout)
    m, k = genome.n_sites, 2 * layout.n
    groups, adm = layout.hap_groups(), layout.hap_ancestry()
    w = base._block_width(k)
    leaf = []

    def blocks():
        for a, p in base._freq_blocks(spec._leaf_freq(m, r_freq), w):
            leaf.append(p)
            yield a, base._draw_block(r_alleles, p, k, groups, adm)

    haps, _ = assemble_reference(k, m, packed, blocks())
    return layout.founders(haps, latent_reference(layout, np.concatenate(leaf, axis=1))), r_alleles


def latent_reference(layout, leaf_freq):
    """The latent reference frequency (decision D-0099) as the mean over haplotype rows of each
    row's own drawing frequency: its leaf's, or its ancestry mixture of leaves'."""
    rows = []
    for r0, r1, leaf in layout.hap_groups():
        rows.append(np.repeat(leaf_freq[leaf][None, :], r1 - r0, axis=0))
    adm = layout.hap_ancestry()
    if adm is not None:
        rows.append(np.clip(adm[1] @ leaf_freq, 0.0, 1.0))
    return np.concatenate(rows, axis=0).mean(axis=0)
