"""Linkage disequilibrium without a coalescent: founders as mosaics of a small panel."""

from __future__ import annotations

import math

import numpy as np

from ..genome.founders import FounderHaplotypes, _as_index
from ..genome.map import GenomeMap
from .base import (
    FounderSpec,
    Founders,
    _block_width,
    _draw_block,
    _finish_store,
    _freq_blocks,
    _FrequencyModel,
    _new_store,
    _root,
)

__all__ = ["Copying", "CopyingHaplotypes", "expected_r2", "expected_ld_score"]

#: Mean gap between the sites of a `CopyingHaplotypes.take` at or above which each row walks
#: back from every site rather than forward through the sites between (both are exact; at a
#: switch probability near 1/2 the backward walk is faster from a mean gap of about 4).
_SPARSE_GAP = 4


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
    ``rng``, so are the leaf frequencies and the reference frequency ``freq`` (``p0``, the
    base's root frequency: the panels' model frequency, decision D-0101).
    ``Founders.site_attrs["switch_rate"]`` holds the switch rate (per Morgan) at each site.

    Expected LD. Let ``P = panel_size``, ``rho`` the switch rate and ``d`` the distance in
    Morgans between two sites of one chromosome. A founder keeps copying the same panel
    haplotype from one site to the other with probability ``exp(-rho d)`` (no switch between
    them); otherwise its copy at the second site is uniform on the panel and independent of the
    first. Within a deme, in the limit of many founders, the haplotype frequencies are therefore
    ``exp(-rho d) f_11 + (1 - exp(-rho d)) f_1 f_2`` (``f`` the panel's), so allele frequencies
    equal the panel's (the deme's frequencies in expectation), ``D = exp(-rho d) D_panel`` and
    ``r^2 = exp(-2 rho d) r^2_panel``. Panel sites are independent and exchangeable, so given its
    allele counts a panel's pairing is a uniform permutation and ``E[r^2_panel] = 1/(P - 1)``
    exactly for sites polymorphic in the panel. Hence (`expected_r2`)::

        E[r^2](d) = exp(-2 rho d) / (P - 1)

    falling from ``1/(P - 1)`` at ``d = 0`` by a factor ``e`` every `r2_decay_cm`
    ``= 50 / rho`` centimorgans. Sites on different chromosomes are copied independently, so
    there is no LD between chromosomes beyond sampling. A sample of ``K`` founder haplotypes
    adds the usual ``~1/K`` to the plain sample r^2.

    LD Scores. With ``delta`` sites per Morgan spread evenly and a window of ``W`` Morgans on
    each side, the expected LD Score is (`expected_ld_score`)::

        l = 1 + 2 delta / (P - 1) * integral_0^W exp(-2 rho d) dd
          = 1 + delta (1 - exp(-2 rho W)) / (rho (P - 1))
          ~ 1 + delta / (rho (P - 1))        (rho W >> 1)

    so ``panel_size`` sets the level of r^2 and ``switches_per_morgan`` its reach: the excess
    LD Score is the number of sites within ``1/rho`` Morgans divided by ``P - 1``. Use
    `for_targets` to choose both from a target mean LD Score and decay length. The founders' allele
    frequencies are the panel's, multiples of ``1/P``: small panels mean strong LD but a coarse
    frequency spectrum (and rare alleles lost).

    Regional variation. LD Score regression needs LD Scores that vary along the genome. With
    ``rate_variation = v > 0``, the rate is ``rho * m_r`` on consecutive regions of
    ``region_cm`` centimorgans (from each chromosome's start), with independent lognormal
    multipliers ``m_r = exp(sigma Z - sigma^2 / 2)``, ``sigma^2 = log(1 + v^2)`` (mean 1,
    coefficient of variation ``v``). Within a region much longer than the LD window, the excess
    LD Score ``l - 1`` is about ``delta / (rho m_r (P - 1))``: ``1/m_r`` is lognormal with the
    same ``sigma``, so across regions ``l - 1`` has coefficient of variation ``v`` and its mean
    is inflated by ``1 + v^2`` (`expected_ld_score` averages the windowed formula over the
    multiplier).
    ``region_cm`` sets the scale of the variation; keep it several times the LD Score window
    (default 5 cM against a 1 cM window), or the window averages the variation away.

    Rare-variant overlay. A panel of ``P`` haplotypes loses most alleles rarer than about
    ``1/(2P)`` (they are fixed in the panel) and turns the rest into frequency ``1/P``. With
    ``overlay_maf = c > 0`` (``"auto"``: ``c = 1/(2P)``), sites whose root MAF is below ``c`` are
    not copied: each founder allele there is drawn independently at the frequency of the leaf of
    the panel row being copied (its own leaf; an admixed haplotype's current ancestry tract).
    Those sites keep the spectrum's frequencies and have no LD; the others are copied as above.
    ``p0`` is unchanged (the base's root frequency). A shortcut: rare variants with realistic
    haplotype structure would need a genealogy (``Coalescent``).

    Drawing. The panels (``panel_size`` rows per leaf over every site) are drawn up front;
    each founder haplotype is then copied from them by a counter-based switch stream of its own
    (`CopyingHaplotypes`), so its alleles can be drawn alone, on demand (``generate(...,
    lazy=True)``, and ``storage_options: {lazy_founders: true}`` on a mosaic population), and
    the eager draw is the same as the lazy one. In a gap between sites only the last switch
    matters, and its row is a fresh draw: each site has three uniforms, one deciding a switch
    (probability ``1 - exp(-expected switches in the gap)``, certain at a chromosome's first
    site), one choosing the new row and one drawing an overlay allele. That is the Poisson process exactly, at a bounded cost
    per site whatever the switch rate.

    Random substreams: ``rng.spawn(5)`` gives the layout, frequency, panel, region-multiplier
    and switch streams; the first two are the ones ``base.generate`` would use. The switch
    stream gives one 63-bit seed of the per-haplotype streams (`kernels.copy_key`).
    """

    base: FounderSpec
    panel_size: int = 64
    switches_per_morgan: float = 50.0
    rate_variation: float = 0.0
    region_cm: float = 5.0
    overlay_maf: float | str = 0.0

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
        if isinstance(self.overlay_maf, str):
            if self.overlay_maf != "auto":
                raise ValueError(f"overlay_maf must be a number or 'auto', got "
                                 f"{self.overlay_maf!r}")
        elif not 0.0 <= self.overlay_maf <= 0.5:
            raise ValueError("overlay_maf must be in [0, 0.5]")

    @property
    def overlay_cut(self) -> float:
        """The overlay's MAF bound: ``overlay_maf``, or ``1 / (2 P)`` for ``"auto"``."""
        if self.overlay_maf == "auto":
            return 1.0 / (2.0 * self.panel_size)
        return float(self.overlay_maf)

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
            if ld(p, 0.0) < target:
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

    def layout(self, rng: np.random.Generator) -> Founders:
        """The founders without alleles (`FounderSpec.layout`): the base's layout, from the
        first substream as in `generate`."""
        return self.base.layout(rng)

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None, lazy: bool = False) -> Founders:
        """Draw the founders (see the class docstring); ``map`` must be linked.

        ``lazy=True`` returns founders whose haplotypes (`CopyingHaplotypes`) copy their panel
        rows when read: the panels, switch intensities and layout are drawn now (memory of the
        panels, ``panel_size`` rows per leaf, plus a cursor per haplotype), the alleles never
        stored. Lazy and eager founders are the same for the same ``rng``.
        """
        hap, layout, root, rate = self._setup(map, rng)
        if not lazy:
            hap = hap.materialize(packed)
        return layout.founders(hap, root, {"switch_rate": rate})

    def _setup(self, map: GenomeMap, rng: np.random.Generator):
        """The layout pass: (lazy haplotypes, layout, root frequency, switch rate)."""
        if map.unlinked:
            raise ValueError("Copying needs a linked map (LD along a genetic map)")
        base = self.base
        r_layout, r_freq, r_panel, r_regions, r_switch = rng.spawn(5)
        layout = base._layout(r_layout)
        n_leaves, P = layout.n_leaves, self.panel_size
        k, m = 2 * layout.n, map.n_sites
        rate, lam = self.switch_process(map, r_regions)
        # switch probability per gap as a 53-bit threshold (certain at chromosome starts)
        p_switch = -np.expm1(-lam)                      # 1 where lam is inf
        thr = np.minimum(np.floor(p_switch * 2.0**53), 2.0**53).astype(np.uint64)
        # panels: P haplotypes per leaf, independent sites at the leaf's frequencies
        rows = P * n_leaves
        panel = np.empty((rows, m), dtype=np.uint8)
        groups = [(leaf * P, (leaf + 1) * P, leaf) for leaf in range(n_leaves)]
        roots: list[np.ndarray] = []
        cut = self.overlay_cut
        leaf_blocks: list[np.ndarray] = []          # leaf frequencies, kept for the overlay
        for a, p in _freq_blocks(base._leaf_freq(m, r_freq, roots), _block_width(rows)):
            panel[:, a:a + p.shape[1]] = _draw_block(r_panel, p, rows, groups)
            if cut > 0:
                leaf_blocks.append(p.astype(np.float64, copy=False))
        row_leaf = np.repeat(layout.deme().astype(np.int64), 2)
        row_adm = np.full(k, -1, dtype=np.int64)
        row_leaf[row_leaf >= n_leaves] = -1
        adm = layout.hap_ancestry()
        if adm is None:
            cumq = np.ones((1, n_leaves))
        else:
            cumq = np.ascontiguousarray(np.cumsum(adm[1], axis=1))
            row_adm[adm[0]:] = np.arange(k - adm[0])
        seed = int(r_switch.integers(0, 2**63, dtype=np.int64))
        root = _root(roots)
        # rare-variant overlay: sites whose root MAF is below the cut are drawn, not copied,
        # at the frequency of the copied row's leaf
        ov_sites = np.flatnonzero(np.minimum(root, 1.0 - root) < cut) if cut > 0 \
            else np.zeros(0, dtype=np.int64)
        ov_idx = np.full(m, -1, dtype=np.int64)
        ov_idx[ov_sites] = np.arange(ov_sites.size)
        if ov_sites.size:
            leaf_p = np.concatenate(leaf_blocks, axis=1)[:, ov_sites]
            ov_thr = np.minimum(np.floor(np.clip(leaf_p, 0.0, 1.0) * 2.0**53),
                                2.0**53).astype(np.uint64)
        else:
            ov_thr = np.zeros((n_leaves, 0), dtype=np.uint64)
        hap = CopyingHaplotypes(panel, thr, row_leaf, row_adm, cumq, P, seed, ov_idx, ov_thr)
        # p0: the root frequency of the base model the panels are drawn from (D-0101)
        return hap, layout, root, rate


class CopyingHaplotypes(FounderHaplotypes):
    """Founder haplotypes of `Copying`, copied from the panels when read (always "lazy").

    Holds the panels ``(P * leaves, M)``, each gap's switch probability and each haplotype's
    leaf (or ancestry); each read copies the rows and sites asked for (`kernels.copy_read`).
    Every haplotype has a counter-based stream with its own uniforms at every site, so the
    alleles do not depend on what is read or in which order, and a read costs the sites read
    plus a look back to the last switch before its first site. Use
    `Copying.generate(..., lazy=True)` (or ``storage_options: {lazy_founders: true}`` on a
    population) to get one; `materialize` stores every allele. Once reads have copied as many
    alleles as the whole matrix holds (a run that reads every generation at every site), every
    allele is copied once and kept packed, if that fits ``bulk_bytes`` (default
    `lazy.BULK_BYTES`; a population's ``founder_cache_bytes``), and later reads are served
    from it: the same alleles, copied once instead of on every read.
    """

    #: Sites per window that mosaic decoders read at a time (`genome.store`).
    decode_width = 4096
    #: Rows per slab when reading many rows over many sites (bounds the temporary).
    _SLAB_BYTES = 2**27

    def __init__(self, panel, thr, row_leaf, row_adm, cumq, P, seed, ov_idx=None, ov_thr=None):
        self._panel = np.ascontiguousarray(panel, dtype=np.uint8)
        self._thr = np.ascontiguousarray(thr, dtype=np.uint64)
        m = self._thr.shape[0]
        self._ov_idx = np.ascontiguousarray(np.full(m, -1, np.int64) if ov_idx is None
                                            else ov_idx, dtype=np.int64)
        self._ov_thr = np.ascontiguousarray(np.zeros((panel.shape[0] // max(int(P), 1), 0))
                                            if ov_thr is None else ov_thr, dtype=np.uint64)
        self._row_leaf = np.ascontiguousarray(row_leaf, dtype=np.int64)
        self._row_adm = np.ascontiguousarray(row_adm, dtype=np.int64)
        self._cumq = np.ascontiguousarray(cumq, dtype=np.float64)
        self._P = int(P)
        self._seed = int(seed)
        self._n_haps = int(row_leaf.shape[0])
        self._n_sites = int(self._thr.shape[0])
        self._bits = None
        self._alleles = None
        from .lazy import BULK_BYTES

        self.bulk_bytes = BULK_BYTES
        self._bulk: FounderHaplotypes | None = None   # every allele, once kept
        self._copied = 0                               # alleles copied by reads so far
        self._bulk_building = False

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        """Bytes held: panels, switch probabilities and row tables."""
        return int(self._panel.nbytes + self._thr.nbytes + self._row_leaf.nbytes
                   + self._row_adm.nbytes + self._cumq.nbytes + self._ov_idx.nbytes
                   + self._ov_thr.nbytes + (self._bulk.nbytes if self._bulk is not None else 0))

    @property
    def bulk(self) -> bool:
        """Whether every allele is kept (after reads that copied the whole matrix)."""
        return self._bulk is not None

    def clear_cache(self) -> None:
        """Drop the kept matrix."""
        self._bulk = None

    def _maybe_bulk(self) -> bool:
        """Keep every allele, packed, once reads have copied as many alleles as the whole
        matrix holds (`lazy.BULK_TRIGGER` times) and it fits ``bulk_bytes``; True if kept.
        Reads are then served from it (the same alleles)."""
        if self._bulk is not None:
            return True
        if self._bulk_building or not self.bulk_bytes:
            return False
        from .lazy import BULK_TRIGGER

        k, m = self._n_haps, self._n_sites
        if self._copied < BULK_TRIGGER * k * m:
            return False
        if k * ((m + 7) // 8) > self.bulk_bytes:
            self.bulk_bytes = 0                  # does not fit: stop asking
            return False
        self._bulk_building = True
        try:
            self._bulk = self.materialize(packed=True)
        finally:
            self._bulk_building = False
        return True

    def _copy(self, urows: np.ndarray, a: int, b: int) -> np.ndarray:
        from . import kernels

        out = np.empty((urows.shape[0], b - a), dtype=np.uint8)
        self._copied += out.size
        if out.size:
            kernels.copy_read(urows, np.int64(a), np.int64(b), self._thr, self._ov_idx,
                              self._ov_thr, self._panel,
                              self._row_leaf, self._row_adm, self._cumq, np.int64(self._P),
                              np.uint64(self._seed), out)
        return out

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        """Alleles at sites ``start:stop`` as (K, stop-start) uint8 (rows ``rows`` if given)."""
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        if self._maybe_bulk():
            return self._bulk.block(start, stop, rows)
        if rows is None:
            return self._copy(np.arange(self._n_haps, dtype=np.int64), start, stop)
        rows = _as_index(rows, self._n_haps, "rows")
        urows, inv = np.unique(rows, return_inverse=True)
        out = self._copy(urows.astype(np.int64), start, stop)
        return out if urows.shape[0] == rows.shape[0] and np.array_equal(urows, rows) \
            else out[inv.reshape(-1)]

    def take(self, sites, rows=None) -> np.ndarray:
        """Alleles at the given sites as (K, len(sites)) uint8 (rows ``rows`` if given)."""
        from . import kernels

        if self._maybe_bulk():
            return self._bulk.take(sites, rows)
        sites = _as_index(sites, self._n_sites, "sites")
        if rows is None:
            urows, inv = np.arange(self._n_haps, dtype=np.int64), None
        else:
            rows = _as_index(rows, self._n_haps, "rows")
            urows, inv = np.unique(rows, return_inverse=True)
            if urows.shape[0] == rows.shape[0] and np.array_equal(urows, rows):
                inv = None
        k = urows.shape[0] if inv is None else rows.shape[0]
        if sites.shape[0] == 0 or k == 0:
            return np.empty((k, sites.shape[0]), dtype=np.uint8)
        ordered = bool(np.all(sites[1:] >= sites[:-1]))
        order = None if ordered else np.argsort(sites, kind="stable")
        ss = np.ascontiguousarray(sites if ordered else sites[order])
        out = np.empty((urows.shape[0], ss.shape[0]), dtype=np.uint8)
        self._copied += out.size
        # sparse reads (4 or more sites apart on average) look back from each site instead
        back = int(ss[-1]) - int(ss[0]) >= _SPARSE_GAP * ss.shape[0]
        kernels.copy_take(np.ascontiguousarray(urows, dtype=np.int64), ss, self._thr,
                          self._ov_idx, self._ov_thr, self._panel, self._row_leaf, self._row_adm,
                          self._cumq, np.int64(self._P), np.uint64(self._seed), back, out)
        if order is not None:
            res = np.empty_like(out)
            res[:, order] = out
            out = res
        return out if inv is None else out[inv.reshape(-1)]

    def _slab_rows(self, width: int) -> int:
        return max(1, self._SLAB_BYTES // max(1, width))

    def polymorphic(self, sites) -> np.ndarray:
        """Bool mask: both alleles occur among the founder haplotypes at each of ``sites`` (the
        same as ``0 < allele_freq(sites) < 1``). Rows are copied in growing slabs, and a site
        is no longer read once both alleles have been seen at it, so a common site costs a few
        hundred rows instead of all of them."""
        sites = _as_index(sites, self._n_sites, "sites")
        if self._bulk is not None:
            return super().polymorphic(sites)
        seen0 = np.zeros(sites.shape[0], dtype=bool)
        seen1 = np.zeros(sites.shape[0], dtype=bool)
        todo = np.arange(sites.shape[0], dtype=np.int64)
        r0, step = 0, 256
        while todo.shape[0] and r0 < self._n_haps:
            r1 = min(self._n_haps, r0 + step)
            blk = self.take(sites[todo], np.arange(r0, r1, dtype=np.int64))
            seen1[todo] |= blk.any(axis=0)
            seen0[todo] |= ~blk.all(axis=0)
            todo = todo[~(seen0[todo] & seen1[todo])]
            r0, step = r1, min(2 * step, self._slab_rows(max(1, todo.shape[0])))
        return seen0 & seen1

    def allele_freq(self, sites=None) -> np.ndarray:
        """Realized frequency of allele 1 over all haplotypes (copies every row read)."""
        if sites is not None:
            return super().allele_freq(sites)
        total = np.zeros(self._n_sites, dtype=np.int64)
        step = self._slab_rows(self._n_sites)
        for r0 in range(0, self._n_haps, step):
            r1 = min(self._n_haps, r0 + step)
            total += self.block(0, self._n_sites, np.arange(r0, r1)).sum(axis=0, dtype=np.int64)
        return total / max(self._n_haps, 1)

    def materialize(self, packed: bool | None = None) -> FounderHaplotypes:
        """Every allele in an eager `FounderHaplotypes` (packed when ``2*n*M`` is large)."""
        k, m = self._n_haps, self._n_sites
        packed, buf = _new_store(k, m, packed)
        step = self._slab_rows(m)
        for r0 in range(0, k, step):
            r1 = min(k, r0 + step)
            blk = self.block(0, m, np.arange(r0, r1))
            if packed:
                buf[r0:r1] = np.packbits(blk, axis=1)
            else:
                buf[r0:r1] = blk
        return _finish_store(buf, m, packed)

    def __repr__(self) -> str:
        return (f"CopyingHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"panel={self._panel.shape[0]} rows)")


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
    """``exp(-2 rho d) / (P - 1)``, with ``d`` the distance in Morgans.

    The expected r^2 between two sites of one chromosome within a deme of `Copying` founders
    (many founders, sites polymorphic in the panel); see `Copying`.
    """
    d = np.asarray(distance_cm, dtype=np.float64) / 100.0
    return np.exp(-2.0 * switches_per_morgan * d) / (float(panel_size) - 1.0)


def _excess(P: float, rho, delta: float, W: float):
    """``2 delta / (P - 1) * integral_0^W exp(-2 rho d) dd``, vectorized over ``rho``."""
    rho = np.asarray(rho, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        e2 = np.where(rho > 0, -np.expm1(-2.0 * rho * W) / (2.0 * rho), W)
    return 2.0 * delta / (P - 1.0) * e2


def expected_ld_score(panel_size: float, switches_per_morgan: float, sites_per_morgan: float, *,
                      window_cm: float = 1.0, rate_variation: float = 0.0) -> float:
    """Expected mean LD Score of `Copying` founders within a deme (see `Copying`).

    ``1 + delta (1 - exp(-2 rho W)) / (rho (P - 1))`` for ``delta = sites_per_morgan`` sites
    spread evenly and a window of ``W = window_cm / 100`` Morgans on each side (the integral
    approximation of the sum over sites, accurate when sites are dense on the scale
    ``1 / (2 rho)``; the sum is a little smaller when they are not). With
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
