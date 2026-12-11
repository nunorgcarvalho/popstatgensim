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


_U64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64
    return z ^ (z >> 31)


def _bits53(key, ctr):
    return _mix((key + (ctr + 1) * _GOLDEN) & _U64) >> 11


def copy_read_reference(rows, a, b, thr, ov_idx, ov_thr, panel, row_leaf, row_adm, cumq, P,
                        seed):
    """Plain Python version of ``founders.kernels.copy_read``, walking every site from 0."""
    out = np.empty((len(rows), b - a), dtype=np.uint8)
    for k, r in enumerate(rows):
        key = _mix(seed ^ _mix((int(r) + _GOLDEN) & _U64))
        src = None
        for j in range(b):
            if _bits53(key, 3 * j) < int(thr[j]):
                src = _dense_source(_bits53(key, 3 * j + 1) / 2.0 ** 53, row_leaf[r],
                                    row_adm[r], cumq, P)
            if j >= a:
                o = ov_idx[j]
                out[k, j - a] = (panel[src, j] if o < 0
                                 else int(_bits53(key, 3 * j + 2) < int(ov_thr[src // P, o])))
    return out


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
    roots = []

    def blocks():
        for root, leaves in spec._freq_chunks(m, r_freq):
            roots.append(root)
            for a, p in base._freq_blocks([leaves], w):
                yield a + sum(r.size for r in roots[:-1]), base._draw_block(r_alleles, p, k,
                                                                          groups, adm)

    haps, _ = assemble_reference(k, m, packed, blocks())
    # p0 is the model's root (ancestral) frequency, drawn from afs (decisions D-0099, D-0101)
    return layout.founders(haps, np.concatenate(roots)), r_alleles
