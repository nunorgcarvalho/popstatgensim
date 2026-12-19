"""Observed haplotypes: a phasing-error model (switch and flip errors) for exported phased data.

A phasing program does not recover the true haplotypes. Between two consecutive heterozygous
sites of a sample it may assign the two alleles to the wrong haplotypes from then on (a **switch
error**), or mis-phase one heterozygous site only (a **flip error**, an isolated switch pair).
`phased_blocks` yields the simulated haplotypes with such errors applied, in blocks of
consecutive variants, for phased writers to use in place of the exact haplotypes. The genotypes
(unphased dosages) are never changed.

Model (per sample and chromosome, along its heterozygous sites in order; homozygous sites carry
no phase):

* **switch**: at every heterozygous site after the sample's first one on the chromosome the
  haplotype assignment toggles, from there on, with probability ``p``. With
  ``switch_per_het`` that is a constant; with ``switch_per_mb`` it is
  ``(1 - exp(-2 rate d)) / 2``, with ``d`` the distance in Mb to the previous heterozygous site
  of the sample: the probability of an odd number of switches of a Poisson switch process of
  that rate along the chromosome, observed only at heterozygous sites.
* **flip**: independently at every heterozygous site, with probability ``flip_rate``, that one
  site is reported with its two alleles exchanged.

Randomness comes from the export's named streams ``"phase_switch"`` and ``"phase_flip"``, keyed
by chunk of ``_CHUNK`` variants, so the draws depend on the seed, the chunk and the sample count
only, never on the block size a writer streams with. With all rates 0 nothing is drawn and the
haplotypes are returned unchanged (bit-identical).
"""

from __future__ import annotations

import numpy as np

from ..core.spec import Spec

__all__ = ["PhaseErrors", "phased_blocks"]

_CHUNK = 256


class PhaseErrors(Spec):
    """Phasing-error rates of the observed haplotypes. All 0 (the default): phasing is exact.

    Parameters
    ----------
    switch_per_het : float
        Probability of a switch between a heterozygous site and the previous one of the
        sample, constant in distance.
    switch_per_mb : float
        Switch rate per megabase of a Poisson switch process: the phase toggles between two
        heterozygous sites ``d`` Mb apart with the probability of an odd number of switches,
        ``(1 - exp(-2 rate d)) / 2``. Not combined with ``switch_per_het``.
    flip_rate : float
        Probability that a heterozygous site is reported with its alleles exchanged (this site
        only).
    """

    switch_per_het: float = 0.0
    switch_per_mb: float = 0.0
    flip_rate: float = 0.0

    def validate(self) -> None:
        for name in ("switch_per_het", "flip_rate"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        if self.switch_per_mb < 0.0:
            raise ValueError(f"switch_per_mb must be >= 0, got {self.switch_per_mb}")
        if self.switch_per_het and self.switch_per_mb:
            raise ValueError("set switch_per_het or switch_per_mb, not both")

    @property
    def active(self) -> bool:
        return bool(self.switch_per_het or self.switch_per_mb or self.flip_rate)


def phased_blocks(ctx, sl: slice | None = None, block_size: int | None = None):
    """Iterate over the observed haplotypes in blocks of consecutive exported variants.

    Yields ``(slice, (n, 2, w) int8)``: the ALT alleles of the maternal and paternal haplotype
    (index 0, 1) with the layout's `PhaseErrors` applied, and missing calls
    (`MISSING_DOSAGE`) on both haplotypes. ``sl`` restricts to a range; the error process
    restarts at every chromosome start. ``ctx.phase_stats`` accumulates the number of
    heterozygous sites and of switch and flip draws that took effect (for the provenance).
    """
    from .context import MISSING_DOSAGE

    cfg = ctx.layout.phase_errors
    sl = slice(0, ctx.m) if sl is None else sl
    bounds = _chromosome_ranges(ctx, sl)
    stats = ctx.phase_stats
    for lo, hi in bounds:
        sub = ctx.view.subset(sites=slice(lo, hi))
        reader = ctx.view.reader
        carry_par = np.zeros(ctx.n, dtype=bool)
        carry_pos = np.full(ctx.n, -np.inf)
        for part in sub.block_slices(block_size):
            a, b = lo + part.start, lo + part.stop
            h = reader.haplotypes(ctx.view.sites[a:b]).astype(np.int8)
            if cfg.active:
                h, carry_par, carry_pos = _apply(ctx, cfg, h, a, b, lo, carry_par, carry_pos,
                                                 stats)
            miss = ctx.missing_mask(a, b)
            if miss.any():
                h[np.broadcast_to(miss[:, None, :], h.shape)] = MISSING_DOSAGE
            yield slice(a, b), h


def _chromosome_ranges(ctx, sl: slice) -> list[tuple[int, int]]:
    out = []
    for c in ctx.chromosomes():
        s = ctx.variants.slice_of(c)
        lo, hi = max(s.start, sl.start), min(s.stop, sl.stop)
        if lo < hi:
            out.append((lo, hi))
    return out


def _uniform(ctx, name: str, a: int, b: int) -> np.ndarray:
    """(n, b - a) uniforms of stream ``name`` at exported variants ``a:b``, by fixed chunk."""
    out = np.empty((ctx.n, b - a))
    for c in range(a // _CHUNK, (b - 1) // _CHUNK + 1):
        lo, hi = c * _CHUNK, min((c + 1) * _CHUNK, ctx.m)
        u = ctx.rng(name, c).random((ctx.n, hi - lo))
        s, e = max(lo, a), min(hi, b)
        out[:, s - a:e - a] = u[:, s - lo:e - lo]
    return out


def _apply(ctx, cfg, h, a, b, chrom_start, carry_par, carry_pos, stats):
    het = h[:, 0, :] != h[:, 1, :]
    posmb = ctx.variants.pos[a:b].astype(np.float64) / 1e6
    idx = np.where(het, posmb[None, :], -np.inf)
    last = np.maximum.accumulate(idx, axis=1)
    last = np.maximum(last, carry_pos[:, None])
    prev = np.concatenate([carry_pos[:, None], last[:, :-1]], axis=1)
    has_prev = np.isfinite(prev)
    if cfg.switch_per_mb:
        # an odd number of switches of the Poisson process (audit batch 5, #8)
        p = -0.5 * np.expm1(-2.0 * cfg.switch_per_mb * np.where(has_prev, posmb[None, :] - prev, 0.0))
    else:
        p = np.full(het.shape, cfg.switch_per_het)
    sw = het & has_prev & (_uniform(ctx, "phase_switch", a, b) < p) if (
        cfg.switch_per_mb or cfg.switch_per_het) else np.zeros_like(het)
    par = carry_par[:, None] ^ ((np.cumsum(sw, axis=1) & 1).astype(bool))
    flip = het & (_uniform(ctx, "phase_flip", a, b) < cfg.flip_rate) if cfg.flip_rate \
        else np.zeros_like(het)
    swap = (par ^ flip) & het
    stats["het"] += int(het.sum())
    stats["switch"] += int(sw.sum())
    stats["flip"] += int(flip.sum())
    h0, h1 = h[:, 0, :], h[:, 1, :]
    out = np.stack([np.where(swap, h1, h0), np.where(swap, h0, h1)], axis=1)
    return out, par[:, -1].copy(), last[:, -1].copy()
