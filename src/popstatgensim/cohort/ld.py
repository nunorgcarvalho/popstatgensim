"""Linkage disequilibrium from a reference genotype view: LD blocks (section 10).

Correlations are Pearson correlations of allele-``"A"`` dosages in the view's sample, computed
from the standardized blocks of `GenotypeView.blocks` and renormalized by the columns' sample
norms (so they do not assume Hardy-Weinberg proportions). Monomorphic sites have no defined
correlation: they get correlation 0 with every other site, LD Score 0, and are not counted in
``m_total`` / ``m_common``.

LD Scores are Falconer's (`estimators.ld_scores`); the numpy streaming reference they are
tested against lives in ``tests/helpers/native_reference.py``.
"""

from __future__ import annotations

import numpy as np

from .genotypes import as_view
from .records import LDBlocks

__all__ = ["ld_blocks", "block_bounds", "MAX_BLOCK_SITES"]

#: Default cap on the number of sites in one LD block (see `ld_blocks`).
MAX_BLOCK_SITES = 1000

def _corr(za, na, zb, nb) -> np.ndarray:
    """Pearson correlations between standardized columns with squared norms ``na``, ``nb``."""
    r = za.T @ zb
    den = np.sqrt(np.outer(na, nb))
    np.divide(r, den, out=r, where=den > 0)
    r[den <= 0] = 0.0
    np.clip(r, -1.0, 1.0, out=r)
    return r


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
