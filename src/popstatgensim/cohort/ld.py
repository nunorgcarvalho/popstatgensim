"""Linkage disequilibrium from a reference genotype view: LD Scores and LD blocks (section 10).

Correlations are Pearson correlations of allele-``"A"`` dosages in the view's sample, computed
from the standardized blocks of `GenotypeView.blocks` and renormalized by the columns' sample
norms (so they do not assume Hardy-Weinberg proportions). Monomorphic sites have no defined
correlation: they get correlation 0 with every other site, LD Score 0, and are not counted in
``m_total`` / ``m_common``.

This is the native reference implementation, written for clarity and exactness; the production
LD Score path calls Falconer's C kernel through the estimator layer. It is still streaming: a
sliding window of standardized columns over site blocks, never an ``m x m`` matrix.
"""

from __future__ import annotations

import numpy as np

from .genotypes import as_view, default_block_size
from .records import LDBlocks, LDScores

__all__ = ["ld_scores", "ld_scores_arrays", "ld_blocks", "block_bounds", "MAX_BLOCK_SITES"]

#: Default cap on the number of sites in one LD block (see `ld_blocks`).
MAX_BLOCK_SITES = 1000

#: Minor allele frequency at or above which a site counts in ``m_common`` (LDSC's M_5_50).
COMMON_MAF = 0.05


def _corr(za, na, zb, nb) -> np.ndarray:
    """Pearson correlations between standardized columns with squared norms ``na``, ``nb``."""
    r = za.T @ zb
    den = np.sqrt(np.outer(na, nb))
    np.divide(r, den, out=r, where=den > 0)
    r[den <= 0] = 0.0
    np.clip(r, -1.0, 1.0, out=r)
    return r


def ld_scores_arrays(view, *, window_cm: float = 1.0, annot=None,
                     block_size: int | None = None) -> dict:
    """The numerics of `ld_scores`, returning a dict of plain arrays (keys ``l2``, ``m_total``,
    ``m_common``, ``poly``)."""
    view = as_view(view)
    n, m = view.n, view.m
    if n < 3:
        raise ValueError("LD Scores need at least 3 reference individuals")
    window_cm = float(window_cm)
    if not window_cm >= 0:
        raise ValueError("window_cm must be non-negative")
    one = annot is None
    A = np.ones((m, 1)) if one else np.asarray(annot, dtype=np.float64)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2 or A.shape[0] != m:
        raise ValueError(f"annot must have {m} rows")
    cm = view.map.pos_cm
    freq = view.freq
    poly = (freq > 0) & (freq < 1)
    l2 = np.zeros((m, A.shape[1]))
    bs = default_block_size(n, 8) if block_size is None else int(block_size)
    corr_bias = 1.0 / (n - 2)
    bounds = view.chrom_bounds

    def r2u(r):
        return r * r - (1.0 - r * r) * corr_bias

    for c0, c1 in zip(bounds[:-1], bounds[1:]):
        c0, c1 = int(c0), int(c1)
        buf_lo = c0                                   # first position held in the buffer
        buf = np.zeros((n, 0))
        buf_norm = np.zeros(0)
        for a in range(c0, c1, bs):
            b = min(c1, a + bs)
            z = view._block(a, b, True, np.float64)
            zn = np.einsum("ij,ij->j", z, z)
            # pairs inside the block (self pairs included: r = 1, unbiased r^2 = 1)
            r = _corr(z, zn, z, zn)
            np.fill_diagonal(r, 1.0)
            w = (np.abs(cm[a:b, None] - cm[None, a:b]) <= window_cm)
            w &= poly[a:b, None] & poly[None, a:b]
            u = np.where(w, r2u(r), 0.0)
            l2[a:b] += u @ A[a:b]
            # pairs with earlier sites still within the window of this block's first site
            lo = int(np.searchsorted(cm[c0:a], cm[a] - window_cm, side="left")) + c0
            if lo < a:
                keep = lo - buf_lo
                P, Pn = buf[:, keep:], buf_norm[keep:]
                r = _corr(P, Pn, z, zn)
                w = (np.abs(cm[lo:a, None] - cm[None, a:b]) <= window_cm)
                w &= poly[lo:a, None] & poly[None, a:b]
                u = np.where(w, r2u(r), 0.0)
                l2[a:b] += u.T @ A[lo:a]
                l2[lo:a] += u @ A[a:b]
                buf = np.concatenate([P, z], axis=1)
                buf_norm = np.concatenate([Pn, zn])
                buf_lo = lo
            else:
                buf, buf_norm, buf_lo = z, zn, a
    maf = np.minimum(freq, 1.0 - freq)
    m_total = A[poly].sum(axis=0)
    m_common = A[poly & (maf >= COMMON_MAF)].sum(axis=0)
    if one:
        return dict(l2=l2[:, 0], m_total=float(m_total[0]), m_common=float(m_common[0]),
                    poly=poly)
    return dict(l2=l2, m_total=m_total, m_common=m_common, poly=poly)


def ld_scores(view, *, window_cm: float = 1.0, annot=None, block_size: int | None = None):
    """LD Scores of every site of a reference view, in an exact centimorgan window.

    ``l2[j] = Σ_k r̃²_jk`` over sites ``k`` on the same chromosome with
    ``|cM_j - cM_k| <= window_cm`` (``k = j`` included), where
    ``r̃² = r² - (1 - r²) / (n - 2)`` is the bias-corrected squared correlation in the
    ``n`` reference individuals. With ``annot`` (an ``(m,)`` or ``(m, n_annot)`` array), the
    partitioned scores ``l2[j, a] = Σ_k r̃²_jk annot[k, a]``.

    Parameters
    ----------
    view : GenotypeView or cohort
        The reference panel (sites define the score's sites).
    window_cm : float
        Half-width of the window in cM (inclusive).
    annot : (m,) or (m, n_annot) array, optional
    block_size : int, optional
        Sites per block of the sliding window.

    Returns
    -------
    LDScores
        ``m_total`` (``m_common``) is the number (annotation sum) of the *polymorphic* sites of
        the reference view (with minor allele frequency >= 5%): monomorphic sites carry no
        heritability and are not counted, so LDSC's ``M`` (``M_5_50``) is the number of
        polymorphic (common) reference sites. ``n_ref = n``.

    Notes
    -----
    Memory: the standardized block plus the columns of the earlier sites still in the window
    (``n x (block + window width)`` float64), and the ``(block, block + window)`` correlations.
    """
    view = as_view(view)
    res = ld_scores_arrays(view, window_cm=window_cm, annot=annot, block_size=block_size)
    l2 = res["l2"] if np.ndim(annot) != 1 else res["l2"][:, 0]
    mt, mc = res["m_total"], res["m_common"]
    if np.ndim(annot) == 1:
        mt, mc = float(mt[0]), float(mc[0])
    return LDScores(site=view.sites, l2=l2, m_total=mt, m_common=mc,
                    window_cm=float(window_cm), n_ref=view.n)


def block_bounds(view, *, block_cm: float | None = 1.0, boundaries=None,
                 max_sites: int | None = MAX_BLOCK_SITES) -> np.ndarray:
    """Start positions of the LD blocks of a view, plus its end: ``(k+1,)`` int64.

    Blocks partition the view's sites in order and never span two chromosomes. They are cut at
    every chromosome start and either every ``block_cm`` along each chromosome (a block holds
    the sites with ``floor(cM / block_cm)`` equal) or at the given ``boundaries`` (positions in
    the view where a block starts). A block wider than ``max_sites`` is then split into the
    fewest pieces of at most ``max_sites`` sites, of near-equal size.
    """
    view = as_view(view)
    m = view.m
    chrom = view.map.chrom
    cuts = [view.chrom_bounds]
    if boundaries is not None:
        b = np.asarray(boundaries)
        if b.ndim != 1 or (b.size and b.dtype.kind not in "iu"):
            raise ValueError("boundaries must be a 1-D integer array of view positions")
        b = b.astype(np.int64)
        if b.size and (b.min() < 0 or b.max() > m):
            raise ValueError(f"boundaries must lie in [0, {m}]")
        cuts.append(b)
    elif block_cm is not None:
        block_cm = float(block_cm)
        if not block_cm > 0:
            raise ValueError("block_cm must be positive")
        idx = np.floor(view.map.pos_cm / block_cm).astype(np.int64)
        change = (idx[1:] != idx[:-1]) | (chrom[1:] != chrom[:-1])
        cuts.append(np.flatnonzero(change) + 1)
    bounds = np.unique(np.concatenate(cuts))
    if max_sites is not None:
        max_sites = int(max_sites)
        if max_sites < 1:
            raise ValueError("max_sites must be positive")
        out = [0]
        for a, b in zip(bounds[:-1], bounds[1:]):
            k = -(-(int(b) - int(a)) // max_sites)
            out.extend(np.rint(np.linspace(a, b, k + 1)[1:]).astype(np.int64).tolist())
        bounds = np.asarray(out, dtype=np.int64)
    return bounds.astype(np.int64)


def ld_blocks(view, *, block_cm: float | None = 1.0, boundaries=None,
              max_sites: int | None = MAX_BLOCK_SITES):
    """Dense within-block LD (correlation) matrices of a reference view, for PRS-CS.

    Parameters
    ----------
    view : GenotypeView or cohort
        The reference panel.
    block_cm : float, optional
        Cut a block every ``block_cm`` cM along each chromosome (ignored when ``boundaries`` is
        given).
    boundaries : (k,) int, optional
        Positions in the view where blocks start (chromosome starts are always added).
    max_sites : int or None
        Cap on the sites per block (default `MAX_BLOCK_SITES` = 1000); larger blocks are split
        into near-equal consecutive pieces. PRS-CS costs grow with the cube of the block size
        (a ``w x w`` factorization per block per MCMC iteration), and 1000 is above the typical
        size of the LD blocks PRS-CS ships with its reference panels (about 1700 blocks over
        roughly a million HapMap3 sites, a few hundred sites each), so ordinary maps are not
        affected while a dense map cannot produce blocks that stall the sampler.

    Returns
    -------
    LDBlocks
        Blocks partition the sites in order, never span chromosomes; each matrix is the float32
        Pearson correlation of the block's dosages with unit diagonal (monomorphic sites: zero
        off the diagonal). ``freq`` is the view's allele-``"A"`` frequency, ``n_ref = n``.
    """
    view = as_view(view)
    bounds = block_bounds(view, block_cm=block_cm, boundaries=boundaries, max_sites=max_sites)
    blocks = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        a, b = int(a), int(b)
        z = view._block(a, b, True, np.float64)
        zn = np.einsum("ij,ij->j", z, z)
        r = _corr(z, zn, z, zn)
        np.fill_diagonal(r, 1.0)
        blocks.append((slice(a, b), r.astype(np.float32)))
    return LDBlocks(site=view.sites, blocks=blocks, n_ref=view.n, freq=view.freq)
