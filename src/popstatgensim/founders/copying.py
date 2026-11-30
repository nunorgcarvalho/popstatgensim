"""Linkage disequilibrium without a coalescent: founders as mosaics of a small panel."""

from __future__ import annotations

import math

import numpy as np

from ..genome.map import GenomeMap
from .base import (
    FounderSpec,
    Founders,
    _assemble,
    _block_width,
    _draw_block,
    _freq_blocks,
    _FrequencyModel,
)

__all__ = ["Copying", "expected_r2", "expected_ld_score"]

#: Gaps with more expected switches than this are drawn per haplotype as Bernoulli events
#: (exact, and bounds the number of events per block whatever the rate).
_DENSE_GAP = 1.0


class Copying(FounderSpec, kind="copying"):
    """Founders with linkage disequilibrium, copied from a small panel (a Li-Stephens-like model).

    For each leaf deme of ``base`` (an `Independent` or `Structured`), a panel of ``panel_size``
    haplotypes is drawn with independent sites at that deme's frequencies. Each founder
    haplotype then copies one panel haplotype of its deme, chosen uniformly, and re-chooses
    (uniformly, possibly the same one) at the events of a Poisson process along the genetic map
    of rate ``switches_per_morgan``, and afresh at the start of every chromosome. An admixed
    founder of a `Structured` base picks, at each re-choice, a leaf with its ancestry proportions
    and then a haplotype of that leaf's panel, giving short ancestry tracts. Needs a linked map.

    Demes, names, admixture proportions and coordinates are those of ``base``; with the same
    ``rng``, so are the leaf frequencies. ``Founders.site_attrs["switch_rate"]`` holds the
    switch rate (per Morgan) at each site.

    Expected LD. Let ``P = panel_size``, ``rho`` the switch rate and ``d`` the distance in
    Morgans between two sites of one chromosome. A founder copies the same panel haplotype at
    both with probability ``c(d) = 1/P + (1 - 1/P) exp(-rho d)``. Within a deme, in the limit of
    many founders, the haplotype frequencies are ``c f_11 + (1 - c) f_1 f_2`` (``f`` the panel's),
    so allele frequencies equal the panel's (the deme's frequencies in expectation) and
    ``D = c D_panel``, ``r^2 = c^2 r^2_panel``. Panel sites are independent and exchangeable, so
    given its allele counts a panel's pairing is a uniform permutation and
    ``E[r^2_panel] = 1/(P - 1)`` exactly for sites polymorphic in the panel. Hence::

        E[r^2](d) = c(d)^2 / (P - 1),        c(d) = 1/P + (1 - 1/P) exp(-rho d)

    which falls from ``1/(P - 1)`` at ``d = 0`` to the floor ``1/(P^2 (P - 1))`` (chance LD
    among the panel's haplotypes, present even between chromosomes) with an excess decaying as
    ``exp(-2 rho d)``: `r2_decay_cm` ``= 50 / rho`` is the distance over which the excess falls
    by ``e``. A sample of ``K`` founder haplotypes adds the usual ``~1/K`` to the plain r^2.

    LD Scores. With ``delta`` sites per Morgan spread evenly and a window of ``W`` Morgans on
    each side, the expected LD Score is (`expected_ld_score`)::

        l = 1 + 2 delta / (P - 1) * integral_0^W c(d)^2 dd
          = 1 + 2 delta / (P - 1) * [W/P^2 + 2 (1 - 1/P)(1 - e^{-rho W}) / (P rho)
                                     + (1 - 1/P)^2 (1 - e^{-2 rho W}) / (2 rho)]
          ~ 1 + delta / (rho P)     (rho W >> 1, P >> 1)

    so ``panel_size`` sets the level of r^2 and ``switches_per_morgan`` its reach; the LD Score
    is roughly the number of sites within ``1/rho`` Morgans divided by ``P``. Use `for_targets`
    to choose both from a target mean LD Score and decay length. The founders' allele
    frequencies are the panel's, multiples of ``1/P``: small panels mean strong LD but a coarse
    frequency spectrum (and rare alleles lost).

    Regional variation. LD Score regression needs LD Scores that vary along the genome. With
    ``rate_variation = v > 0``, the rate is ``rho * m_r`` on consecutive regions of
    ``region_cm`` centimorgans (from each chromosome's start), with independent lognormal
    multipliers ``m_r = exp(sigma Z - sigma^2 / 2)``, ``sigma^2 = log(1 + v^2)`` (mean 1,
    coefficient of variation ``v``). Within a region much longer than the LD window, the excess
    LD Score ``l - 1`` is about ``delta / (rho m_r P)``: ``1/m_r`` is lognormal with the same
    ``sigma``, so across regions ``l - 1`` has coefficient of variation ``v`` and its mean is
    inflated by ``1 + v^2`` (`expected_ld_score` integrates this exactly over the multiplier).
    ``region_cm`` sets the scale of the variation; keep it several times the LD Score window
    (default 5 cM against a 1 cM window), or the window averages the variation away.

    Random substreams: ``rng.spawn(5)`` gives the layout, frequency, panel, region-multiplier
    and switch streams; the first two are the ones ``base.generate`` would use.
    """

    base: FounderSpec
    panel_size: int = 64
    switches_per_morgan: float = 50.0
    rate_variation: float = 0.0
    region_cm: float = 5.0

    def validate(self):
        if not isinstance(self.base, _FrequencyModel):
            raise ValueError("base must be a frequency model (Independent or Structured), got "
                             f"{type(self.base).__name__}")
        if self.panel_size < 2:
            raise ValueError(f"panel_size must be >= 2, got {self.panel_size}")
        if not (self.switches_per_morgan >= 0 and math.isfinite(self.switches_per_morgan)):
            raise ValueError("switches_per_morgan must be finite and >= 0")
        if not (self.rate_variation >= 0 and math.isfinite(self.rate_variation)):
            raise ValueError("rate_variation must be finite and >= 0")
        if not self.region_cm > 0:
            raise ValueError("region_cm must be > 0")

    # -- expectations -----------------------------------------------------------------------

    @property
    def r2_decay_cm(self) -> float:
        """Distance (cM) over which the excess r^2 falls by a factor e: ``50 / rho``."""
        rho = self.switches_per_morgan
        return math.inf if rho == 0 else 50.0 / rho

    def expected_r2(self, distance_cm) -> np.ndarray:
        """Expected r^2 within a deme at ``distance_cm`` (uniform rate; see the class docstring)."""
        return expected_r2(distance_cm, self.panel_size, self.switches_per_morgan)

    def expected_ld_score(self, map: GenomeMap | None = None, *, sites_per_morgan=None,
                          window_cm: float = 1.0) -> float:
        """Expected mean LD Score within a deme for a map (or a site density per Morgan)."""
        delta = _density(map, sites_per_morgan)
        return expected_ld_score(self.panel_size, self.switches_per_morgan, delta,
                                 window_cm=window_cm, rate_variation=self.rate_variation)

    @classmethod
    def for_targets(cls, base: FounderSpec, map: GenomeMap | None = None, *,
                    mean_ld_score: float, r2_decay_cm: float = 1.0,
                    sites_per_morgan: float | None = None, window_cm: float = 1.0,
                    rate_variation: float = 0.0, region_cm: float = 5.0) -> "Copying":
        """A `Copying` whose expected mean LD Score is ``mean_ld_score``, decaying over about
        ``r2_decay_cm``.

        The site density comes from ``map`` (``n_sites / morgans``) or ``sites_per_morgan``.
        Steps: ``rho = 50 / r2_decay_cm``; the real panel size giving the target LD Score at that
        rate is found and rounded to an integer ``P >= 2`` (down, or up if rounding down cannot
        reach the target); then ``rho`` is re-solved so that `expected_ld_score` equals the
        target exactly at that integer ``P``. The decay length achieved is
        ``result.r2_decay_cm``, close to the request when ``P`` is large. With
        ``rate_variation`` the target is the mean over regions.

        Raises ValueError when no panel of 2 or more haplotypes reaches the target at that
        decay length (the message gives the largest reachable LD Score): ask for a longer decay
        or use a denser map.
        """
        from scipy.optimize import brentq

        delta = _density(map, sites_per_morgan)
        target = float(mean_ld_score)
        if not target > 1.0:
            raise ValueError("mean_ld_score must be > 1")
        if not r2_decay_cm > 0:
            raise ValueError("r2_decay_cm must be > 0")
        rho0 = 50.0 / r2_decay_cm

        def ld(p, rho):
            return expected_ld_score(p, rho, delta, window_cm=window_cm,
                                     rate_variation=rate_variation)

        top = ld(2.0, rho0)
        if top < target:
            raise ValueError(
                f"mean LD Score {target:g} is out of reach at r2_decay_cm={r2_decay_cm:g} with "
                f"{delta:.4g} sites per Morgan: the largest (panel_size=2) is {top:.4g}; "
                "increase r2_decay_cm or the site density")
        hi = 4.0
        while ld(hi, rho0) > target:
            hi *= 2.0
        p_real = brentq(lambda p: ld(p, rho0) - target, 2.0, hi, xtol=1e-9)
        best = None
        for p in sorted({max(2, math.floor(p_real)), max(2, math.ceil(p_real))}):
            if ld(p, 0.0) < target or ld(p, 1e12) > target:
                continue                          # no rate reaches the target with this panel
            rho_hi = max(rho0, 1.0)
            while ld(p, rho_hi) > target:
                rho_hi *= 2.0
            rho = brentq(lambda r: ld(p, r) - target, 0.0, rho_hi, xtol=1e-12, rtol=1e-12)
            score = abs(math.log(max(rho, 1e-300) / rho0))
            if best is None or score < best[0]:
                best = (score, p, rho)
        if best is None:                          # pragma: no cover - guarded by the checks above
            raise ValueError("could not reach the target LD Score with an integer panel size")
        _, p, rho = best
        return cls(base=base, panel_size=int(p), switches_per_morgan=float(rho),
                   rate_variation=rate_variation, region_cm=region_cm)

    # -- generation -------------------------------------------------------------------------

    def switch_process(self, map: GenomeMap, rng: np.random.Generator):
        """Per-site switch rate and gap intensities, drawing region multipliers from ``rng``.

        Returns ``(rate, lam)``: ``rate[j]`` is the switch rate (per Morgan) at site ``j`` and
        ``lam[j]`` the expected number of switches between sites ``j-1`` and ``j`` (``inf`` at
        the first site of each chromosome, where the copied haplotype is always re-chosen).
        """
        chrom = map.chrom.astype(np.int64)
        pos = map.pos_cm.astype(np.float64)
        rc = self.region_cm
        n_reg = np.maximum(1, np.ceil(map.chrom_cm / rc).astype(np.int64))
        reg_off = np.concatenate([[0], np.cumsum(n_reg)])
        total = int(reg_off[-1])
        if self.rate_variation > 0:
            s2 = math.log1p(self.rate_variation ** 2)
            mult = np.exp(math.sqrt(s2) * rng.standard_normal(total) - s2 / 2)
        else:
            mult = np.ones(total)
        # cumulative multiplier-weighted cM at the start of every region, restarting per chromosome
        cum = np.concatenate([[0.0], np.cumsum(mult * rc)])
        cum = cum[:-1] - np.repeat(cum[reg_off[:-1]], n_reg)
        k = np.minimum(np.floor(pos / rc).astype(np.int64), n_reg[chrom] - 1)
        g = reg_off[chrom] + k
        r = cum[g] + mult[g] * (pos - k * rc)
        rho = self.switches_per_morgan
        lam = np.empty(map.n_sites)
        lam[1:] = np.maximum(np.diff(r), 0.0) * (rho / 100.0)
        starts = np.ones(map.n_sites, dtype=bool)
        starts[1:] = chrom[1:] != chrom[:-1]
        lam[starts] = np.inf
        return rho * mult[g], lam

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        """Draw the founders (see the class docstring); ``map`` must be linked."""
        from . import kernels

        if map.unlinked:
            raise ValueError("Copying needs a linked map (LD along a genetic map)")
        base = self.base
        r_layout, r_freq, r_panel, r_regions, r_switch = rng.spawn(5)
        layout = base._layout(r_layout)
        n_leaves, P = layout.n_leaves, self.panel_size
        k, m = 2 * layout.n, map.n_sites
        rate, lam = self.switch_process(map, r_regions)
        dense = ~(lam <= _DENSE_GAP)                    # chromosome starts and long gaps
        g = np.cumsum(np.where(dense, 0.0, lam))        # cumulative intensity of short gaps
        p_dense = -np.expm1(-lam)                       # P(at least one switch); 1 at starts
        row_leaf = np.repeat(layout.deme().astype(np.int64), 2)
        row_leaf[row_leaf >= n_leaves] = -1
        adm = layout.hap_ancestry()
        cumq = None if adm is None else np.cumsum(adm[1], axis=1)
        adm_r0 = 0 if adm is None else adm[0]
        panel_groups = [(leaf * P, (leaf + 1) * P, leaf) for leaf in range(n_leaves)]
        w = _block_width(max(k, P * n_leaves))
        carry = np.full(k, -1, dtype=np.int32)

        def events(a: int, b: int):
            g0 = g[a - 1] if a > 0 else 0.0
            span = g[b - 1] - g0
            counts = r_switch.poisson(span, size=k) if span > 0 else np.zeros(k, np.int64)
            rows = np.repeat(np.arange(k, dtype=np.int64), counts)
            x = g0 + r_switch.random(rows.size) * span
            cols = np.minimum(np.searchsorted(g[a:b], x, side="left"), b - a - 1)
            dcols = np.flatnonzero(dense[a:b])
            if dcols.size:
                hit = r_switch.random((dcols.size, k)) < p_dense[a + dcols][:, None]
                ci, ri = np.nonzero(hit)
                rows = np.concatenate([rows, ri.astype(np.int64)])
                cols = np.concatenate([cols, dcols[ci].astype(np.int64)])
            leaf = row_leaf[rows]
            mixed = np.flatnonzero(leaf < 0)
            if mixed.size:
                u = r_switch.random(mixed.size)
                q = cumq[rows[mixed] - adm_r0]
                leaf[mixed] = np.minimum((u[:, None] >= q).sum(axis=1), n_leaves - 1)
            src = leaf * P + r_switch.integers(0, P, size=rows.size)
            order = np.lexsort((cols, rows))
            off = np.zeros(k + 1, dtype=np.int64)
            np.cumsum(np.bincount(rows, minlength=k), out=off[1:])
            return off, np.ascontiguousarray(cols[order]), np.ascontiguousarray(src[order])

        def blocks():
            for a, p in _freq_blocks(base._leaf_freq(m, r_freq), w):
                b = a + p.shape[1]
                panel = _draw_block(r_panel, p, P * n_leaves, panel_groups)
                off, cols, src = events(a, b)
                out = np.empty((k, b - a), dtype=np.uint8)
                kernels.copy_block(panel, carry, off, cols, src, out)
                yield a, out

        haps, freq = _assemble(k, m, packed, blocks())
        return layout.founders(haps, freq, {"switch_rate": rate})


# ---------------------------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------------------------

def _density(map: GenomeMap | None, sites_per_morgan: float | None) -> float:
    if (map is None) == (sites_per_morgan is None):
        raise ValueError("give exactly one of map and sites_per_morgan")
    if map is not None:
        if map.unlinked or map.morgans <= 0:
            raise ValueError("the map must be linked with a positive length")
        return map.n_sites / map.morgans
    if not sites_per_morgan > 0:
        raise ValueError("sites_per_morgan must be > 0")
    return float(sites_per_morgan)


def expected_r2(distance_cm, panel_size: float, switches_per_morgan: float) -> np.ndarray:
    """``c(d)^2 / (P - 1)`` with ``c(d) = 1/P + (1 - 1/P) exp(-rho d)``, ``d`` in Morgans.

    The expected r^2 between two sites of one chromosome within a deme of `Copying` founders
    (many founders, sites polymorphic in the panel).
    """
    P = float(panel_size)
    d = np.asarray(distance_cm, dtype=np.float64) / 100.0
    c = 1.0 / P + (1.0 - 1.0 / P) * np.exp(-switches_per_morgan * d)
    return c * c / (P - 1.0)


def _excess(P: float, rho, delta: float, W: float):
    a, b = 1.0 / P, 1.0 - 1.0 / P
    rho = np.asarray(rho, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = np.where(rho > 0, -np.expm1(-rho * W) / rho, W)
        e2 = np.where(rho > 0, -np.expm1(-2.0 * rho * W) / (2.0 * rho), W)
    return 2.0 * delta / (P - 1.0) * (a * a * W + 2.0 * a * b * e1 + b * b * e2)


def expected_ld_score(panel_size: float, switches_per_morgan: float, sites_per_morgan: float, *,
                      window_cm: float = 1.0, rate_variation: float = 0.0) -> float:
    """Expected mean LD Score of `Copying` founders within a deme (see `Copying`).

    ``1 + 2 delta / (P - 1) * integral_0^W c(d)^2 dd`` for ``delta = sites_per_morgan`` sites
    spread evenly and a window of ``W = window_cm / 100`` Morgans on each side. With
    ``rate_variation`` the excess is averaged over the lognormal rate multiplier (40-point
    Gauss-Hermite quadrature), assuming regions much longer than the window.
    """
    P = float(panel_size)
    if P < 2:
        raise ValueError("panel_size must be >= 2")
    W = window_cm / 100.0
    rho = float(switches_per_morgan)
    if rate_variation > 0:
        z, wts = np.polynomial.hermite_e.hermegauss(40)
        s2 = math.log1p(rate_variation ** 2)
        mult = np.exp(math.sqrt(s2) * z - s2 / 2)
        ex = float(np.sum(wts * _excess(P, rho * mult, sites_per_morgan, W)) / np.sum(wts))
    else:
        ex = float(_excess(P, rho, sites_per_morgan, W))
    return 1.0 + ex
