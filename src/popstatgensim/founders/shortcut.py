"""Shortcut founders, generator D: nested label panels calibrated to the analytic founder IBD.

Design and prototype: thesisMgr ``notes/fam_impute/ibd_bands_theory/deffreml.pdf`` section 8
("Shortcut founders") and ``checks/shortcut_proto.py`` ([M52-peeling], task-20261218-061649);
decisions D-0212 (generator D approved) and D-0213 (p0 is the model frequency). Architecture
note: ``docs/architecture/shortcut_founders.md``.

**Model.** Depth above the hand-off is cut into bins ``0 = e_0 < e_1 < ... < e_J = tau_max``
(by default 18 bins up to 300 generations, `FINE_18`); bin ``l`` has mean coalescence depth
``tau_l``. Founder haplotypes are level 0. Each level-``(l-1)`` haplotype is cut into chunks of
length Exp(``lam_l``), ``lam_l = tau_l - tau_{l-1}`` per Morgan, and each chunk copies one
haplotype of the level-``l`` panel: of its own region's panel with probability ``alpha_l``, else
of a region drawn by population share (the own region included), and uniformly among that
region's ``P_{l,r}`` haplotypes. Once ``alpha`` reaches 0 the regions are pooled: one panel of
``P_l`` haplotypes from then on. A founder haplotype's **label** at ``x`` is its level-``J``
ancestor there; two founder haplotypes are IBD where their labels agree. Chunk rates add along a
path, so a pair whose lineages meet at level ``l`` shares a segment of length Exp(``2 tau_l``),
the coalescent's length at depth ``tau_l``; labels nest like a genealogy, so IBD is transitive.

**Calibration** (`calibrate_levels`), level by level with the exact pair chain: the probability
that a pair of lineages has not met and sits in regions ``(r', s')``, for every starting pair of
regions ``(r, s)``. At level ``l`` the panel sizes ``P_{l,r}`` match each region's within-region
target ``F_l(r, r)`` and ``alpha_l`` matches the share-weighted between-region target; ``F_l(r,
s)`` is the probability that the pair coalesces in bin ``l``, from the coalescence densities of
`analysis.founder_ibd` (the single calibration target), for the `RegionalHistory` at the
hand-off. With equal regions this is the prototype's calibration (its ``a`` is ``alpha + (1 -
alpha) / K``); with unequal regions (the Great Britain isolates) the panels follow each region's
own target.

**Laziness.** Every chunk process is counter-based (`founders._shortcut_kernels`): a label is
composed only over the pieces asked for, and an allele needs the label at one position.

**Alleles and p0** (D-0213). Each level-``J`` ancestor carries an allele at every site, drawn
independently at the site's model frequency ``p_k`` (the root frequency of ``base``); a founder's
allele is its label's. ``p0`` is ``p_k`` (D-0101's rule). The realized frequency is a diagnostic
(`Founders.realized_freq`).

**Depth cut.** Labels end at ``tau_max``; founders are independent below it, so IBD here means
IBD since ``R + tau_max`` generations before today.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.spec import field
from ..genome.founders import FounderHaplotypes, _as_index
from ..genome.map import GenomeMap
from .base import FounderSpec, Founders, NoAlleles
from .regional import RegionalHistory, founder_counts

__all__ = ["FINE_18", "Shortcut", "NestedLabels", "ShortcutHaplotypes", "calibration_targets",
           "calibrate_levels", "compose_mosaic"]

#: The prototype's 18 depth bins (generations above the hand-off): 5 wide near the founders,
#: 40 at the top (``EDGE_SETS['fine_18']``).
FINE_18 = (0.0, 5.0, 10.0, 15.0, 20.0, 27.0, 35.0, 45.0, 55.0, 67.0, 80.0, 97.0, 115.0, 137.0,
           160.0, 190.0, 220.0, 260.0, 300.0)
#: `ShortcutHaplotypes.labels_at` reads a chromosome's sites by point walks below this many
#: sites per Morgan, and composes each row's labels over their span above it (measured
#: break-even: about 470 sites per Morgan on one thread).
POINT_SITES_PER_MORGAN = 500.0
#: Largest panel size per region (a region with no within-region target at a level).
P_MAX = 1 << 28


def _kern():
    from . import _shortcut_kernels

    return _shortcut_kernels


# ---------------------------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------------------------

def calibration_targets(history: RegionalHistory, runin: float, edges=FINE_18, *,
                        dt: float = 1.0, nodes: int = 4) -> dict[str, Any]:
    """Bin masses ``F`` (J, K, K): the probability that a pair of founder haplotypes in regions
    ``r, s`` coalesces in depth bin ``l``; and ``tau`` (J,), each bin's mean depth weighted by
    the share-weighted within-region density. From `analysis.founder_ibd.coalescence_densities`
    of the history at the hand-off (time 0 = the founders)."""
    from ..analysis.founder_ibd import coalescence_densities

    e = np.asarray(edges, dtype=np.float64)
    if e.ndim != 1 or e.size < 2 or e[0] != 0 or np.any(np.diff(e) <= 0):
        raise ValueError("edges must start at 0 and increase")
    dens = coalescence_densities(history.demography(float(runin)), list(history.demes),
                                 t_max=float(e[-1]), dt=dt, nodes=nodes, method="pair_chain")
    t, fw = dens.t, dens.f_w
    s = history.shares
    within = np.einsum("r,rrm->m", s * s, fw)
    J, K = e.size - 1, history.K
    F = np.zeros((J, K, K))
    tau = np.zeros(J)
    for l in range(J):
        sel = (t >= e[l]) & (t < e[l + 1])
        F[l] = fw[..., sel].sum(-1)
        w = within[sel]
        tau[l] = float((t[sel] * w).sum() / w.sum()) if w.sum() > 0 else 0.5 * (e[l] + e[l + 1])
    return {"F": F, "tau": tau, "edges": e, "shares": s, "t": t, "f_w": fw}


def _nnls(G, f):
    from scipy.optimize import nnls

    x, _ = nnls(G, f)
    return x


def calibrate_levels(F: np.ndarray, tau: np.ndarray, shares) -> list[dict[str, Any]]:
    """Fit ``alpha_l`` and the panel sizes level by level (see the module docstring).

    Returns one dict per level: ``tau``, ``lam``, ``alpha``, ``pooled``, ``P`` ((K,) per region,
    or (1,) pooled), the targets ``F`` (K, K) and the model's ``F_model`` (K, K)."""
    F = np.asarray(F, dtype=np.float64)
    s = np.asarray(shares, dtype=np.float64)
    J, K = F.shape[0], s.size
    I = np.eye(K)
    V = np.zeros((K, K, K, K))
    for r in range(K):
        for q in range(K):
            V[r, q, r, q] = 1.0
    wb = np.outer(s, s)
    np.fill_diagonal(wb, 0.0)
    ws = np.outer(s, s)
    pooled = K == 1
    out, tprev = [], 0.0
    ar = np.arange(K)

    def model(alpha, Fl):
        A = alpha * I + (1.0 - alpha) * np.outer(np.ones(K), s)
        W = np.einsum("rsab,ac,bd->rscd", V, A, A)
        D = W[:, :, ar, ar]                       # (K, K, K): mass with both in region c
        x = _nnls(D[ar, ar], np.diag(Fl))         # 1 / P per region from the within targets
        Fb = float((wb * (D @ x)).sum() / wb.sum())
        return Fb, x, W, D

    for l in range(J):
        Fl = F[l]
        alpha = 0.0
        if not pooled:
            target = float((wb * Fl).sum() / wb.sum())
            fb0 = model(0.0, Fl)[0]
            if fb0 <= target:
                pooled = True
            else:
                lo, hi = 0.0, 1.0 - 1e-12
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    if model(mid, Fl)[0] > target:
                        lo = mid
                    else:
                        hi = mid
                alpha = 0.5 * (lo + hi)
                fb, x, W, D = model(alpha, Fl)
                # the between target is out of reach (regions mixed, ratio at or below 1):
                # pool the regions from here on, as the prototype does
                if abs(fb - target) > 1e-3 * target:
                    pooled = True
        if not pooled:
            with np.errstate(divide="ignore"):
                P = np.where(x > 0, np.rint(1.0 / np.maximum(x, 1e-300)), P_MAX)
            P = np.clip(P, 1, P_MAX).astype(np.int64)
            Fm = D @ (1.0 / P)
            W[:, :, ar, ar] *= (1.0 - 1.0 / P)
            V = W
        if pooled:
            alpha = 0.0
            mass = V.sum((2, 3))
            target = float((ws * Fl).sum())
            P = np.array([max(1, min(P_MAX, int(round(float((ws * mass).sum()) / target))))
                          if target > 0 else P_MAX], dtype=np.int64)
            Fm = mass / P[0]
            V = V * (1.0 - 1.0 / P[0])
        out.append({"level": l + 1, "tau": float(tau[l]), "lam": float(tau[l] - tprev),
                    "alpha": float(alpha), "pooled": bool(pooled), "P": P.tolist(),
                    "F": Fl.tolist(), "F_model": np.asarray(Fm).tolist()})
        tprev = float(tau[l])
    return out


# ---------------------------------------------------------------------------------------------
# The labels
# ---------------------------------------------------------------------------------------------

@dataclass
class NestedLabels:
    """The lazy label mosaics of the founder haplotypes (generator D).

    Attributes
    ----------
    levels : list of dict
        `calibrate_levels`'s output.
    region : (n_haps,) int
        Region of each founder haplotype (row ``2i + k`` is haplotype ``k`` of founder ``i``).
    shares : (K,) float
    chrom_ticks : (C + 1,) int64
        Chromosome bounds on the map's tick axis.
    ticks_per_morgan : float
    seed : int
        Seed of every chunk process.
    """

    levels: list
    region: np.ndarray
    shares: np.ndarray
    chrom_ticks: np.ndarray
    ticks_per_morgan: float
    seed: int

    def __post_init__(self):
        lv = self.levels
        J, K = len(lv), int(np.asarray(self.shares).size)
        self.region = np.ascontiguousarray(self.region, dtype=np.int64)
        self.chrom_ticks = np.ascontiguousarray(self.chrom_ticks, dtype=np.int64)
        self.shares = np.asarray(self.shares, dtype=np.float64)
        self._lam = np.array([d["lam"] for d in lv], dtype=np.float64)
        if np.any(self._lam <= 0):
            raise ValueError("chunk rates must be > 0 (bin means must increase)")
        self._width = np.maximum(1, np.rint(self.ticks_per_morgan / self._lam)).astype(np.int64)
        self._alpha = np.array([d["alpha"] for d in lv], dtype=np.float64)
        self._pooled = np.array([d["pooled"] for d in lv], dtype=np.uint8)
        self._cum = np.cumsum(self.shares)
        self._cum[-1] = 1.0
        self._P = np.ones((J, K), dtype=np.int64)
        self._off = np.zeros((J, K + 1), dtype=np.int64)
        for l, d in enumerate(lv):
            p = np.asarray(d["P"], dtype=np.int64)
            self._P[l, :p.size] = p
            self._off[l, 1:p.size + 1] = np.cumsum(p)
            if p.size < K:
                self._off[l, p.size + 1:] = self._off[l, p.size]
        self.n_labels = int(self._off[-1, -1])
        self._seed = int(self.seed) & ((1 << 63) - 1)

    @property
    def J(self) -> int:
        return len(self.levels)

    @property
    def n_haps(self) -> int:
        return int(self.region.size)

    def _args(self):
        return (self._lam, self._width, float(self.ticks_per_morgan), self._alpha, self._pooled,
                self._cum, self._P, self._off)

    def region_of(self, level: int, ids) -> np.ndarray:
        """Region of haplotypes ``ids`` of ``level`` (0: founder haplotypes; 0 when pooled)."""
        ids = np.asarray(ids, dtype=np.int64)
        if level == 0:
            return self.region[ids]
        if self._pooled[level - 1]:
            return np.zeros(ids.shape, dtype=np.int64)
        return np.searchsorted(self._off[level - 1], ids, side="right") - 1

    def _split_chrom(self, owner, start, end, hap):
        b = self.chrom_ticks
        start = np.asarray(start, dtype=np.int64)
        end = np.asarray(end, dtype=np.int64)
        c0 = np.searchsorted(b, start, side="right") - 1
        c1 = np.searchsorted(b, end - 1, side="right") - 1
        reps = (c1 - c0 + 1).astype(np.int64)
        idx = np.repeat(np.arange(start.size), reps)
        chrom = c0[idx] + (np.arange(idx.size) - np.repeat(np.cumsum(reps) - reps, reps))
        st = np.maximum(start[idx], b[chrom])
        en = np.minimum(end[idx], b[chrom + 1])
        return (np.asarray(owner, dtype=np.int64)[idx], st, en,
                np.asarray(hap, dtype=np.int64)[idx], chrom.astype(np.int64))

    def _compose_chunk(self, o, s, e, i, c, upto):
        k = _kern()
        reg = self.region_of(0, i)
        for lvl in range(upto):
            span = float((e - s).sum()) / self.ticks_per_morgan
            cap = int(1.3 * (o.size + span * self._lam[lvl]) + 1024)
            while True:
                bufs = (np.empty(cap, np.int64), np.empty(cap, np.int64),
                        np.empty(cap, np.int64), np.empty(cap, np.int64))
                n = k.compose_level(np.uint64(self._seed), lvl, o, s, e, i, reg, c,
                                    self.chrom_ticks, *self._args(), *bufs)
                if n >= 0:
                    break
                cap *= 2
            o, s, e, i = (b[:n] for b in bufs)
            c = np.searchsorted(self.chrom_ticks, s, side="right") - 1
            reg = self.region_of(lvl + 1, i)
        return o, s, e, i

    def compose(self, owner, start, end, hap, *, upto: int | None = None,
                chunk: int = 1 << 18, n_threads: int | None = None):
        """Labels over query intervals: each ``[start, end)`` (ticks) of founder haplotype
        ``hap`` (owner ``owner``) becomes the pieces of its level-``upto`` ancestors (default
        ``J``: the labels). Queries are cut at chromosome bounds, and no piece crosses one.
        Returns ``(owner, start, end, label)`` int64 arrays in query order, touching pieces of
        one owner with the same label merged within a chromosome (queries of one owner must be given in order of position). Chunks of ``chunk``
        queries run on ``n_threads`` threads (default: numba's thread count); the result does
        not depend on either."""
        import numba

        k = _kern()
        upto = self.J if upto is None else int(upto)
        qo, qs, qe, qid, qc = self._split_chrom(owner, start, end, hap)
        keep = qe > qs
        qo, qs, qe, qid, qc = qo[keep], qs[keep], qe[keep], qid[keep], qc[keep]
        jobs = [tuple(x[a:a + chunk] for x in (qo, qs, qe, qid, qc))
                for a in range(0, qo.size, chunk)]
        nt = int(numba.get_num_threads()) if n_threads is None else max(1, int(n_threads))
        if nt > 1 and len(jobs) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(min(nt, len(jobs))) as ex:
                parts = list(ex.map(lambda j: self._compose_chunk(*j, upto), jobs))
        else:
            parts = [self._compose_chunk(*j, upto) for j in jobs]
        if not parts:
            z = np.zeros(0, np.int64)
            return z, z, z, z
        o, s, e, i = (np.concatenate(x) for x in zip(*parts))
        if len(parts) > 1:
            keep = np.empty(o.size, dtype=np.bool_)
            k.merge_runs(o, s, e, i, self.chrom_ticks, keep)
            if not keep.all():
                first = np.flatnonzero(keep)
                last = np.r_[first[1:] - 1, o.size - 1]
                o, s, e, i = o[first], s[first], e[last], i[first]
        return o, s, e, i

    def ancestors_at(self, hap, ticks, level: int | None = None) -> np.ndarray:
        """The level-``level`` ancestor (default: the label) of founder haplotypes ``hap`` at
        positions ``ticks`` (paired arrays; any shape). One compiled walk per point, on
        numba's threads: the same as `compose` at that point."""
        level = self.J if level is None else int(level)
        if not 0 <= level <= self.J:
            raise ValueError(f"level must be in [0, {self.J}]")
        h, x = np.broadcast_arrays(np.asarray(hap, dtype=np.int64),
                                   np.asarray(ticks, dtype=np.int64))
        shape = h.shape
        h = np.ascontiguousarray(h.reshape(-1))
        x = np.ascontiguousarray(x.reshape(-1))
        out = np.empty(h.size, dtype=np.int64)
        if h.size:
            _kern().labels_at_points(np.uint64(self._seed), h, x, level, self.region,
                                     self.chrom_ticks, *self._args(), out)
        return out.reshape(shape)

    def summary(self) -> dict[str, Any]:
        return {"J": self.J, "n_labels": self.n_labels, "levels": [
            {k: d[k] for k in ("level", "tau", "lam", "alpha", "pooled", "P")}
            for d in self.levels]}


def compose_mosaic(mosaic, labels: NestedLabels, total_ticks: int):
    """The mosaic whose "founder" at each position is the label of the founder haplotype copied
    there (eq. bg-labels of the design): cohort haplotypes ``h, h'`` are IBD at ``x`` exactly
    where their composed founders agree. Touching pieces with the same label are merged."""
    from ..genome.mosaic import Mosaic

    off = np.asarray(mosaic.offsets, dtype=np.int64)
    n = int(mosaic.n_haps)
    owner = np.repeat(np.arange(n, dtype=np.int64), np.diff(off))
    start = np.asarray(mosaic.left, dtype=np.int64)
    end = np.empty_like(start)
    end[:-1] = start[1:]
    end[off[1:] - 1] = int(total_ticks)
    o, s, _, lab = labels.compose(owner, start, end, np.asarray(mosaic.founder, dtype=np.int64))
    if lab.size and lab.max() >= (1 << 31):
        raise OverflowError("labels do not fit the mosaic's int32 founder ids")
    new_off = np.zeros(n + 1, dtype=np.int64)
    np.add.at(new_off, o + 1, 1)
    np.cumsum(new_off, out=new_off)
    return Mosaic(new_off, s.astype(np.uint32), lab.astype(np.int32))


# ---------------------------------------------------------------------------------------------
# Founder haplotypes
# ---------------------------------------------------------------------------------------------

class ShortcutHaplotypes(FounderHaplotypes):
    """Alleles of shortcut founders, drawn on read from their labels (always "lazy").

    The allele of founder haplotype ``h`` at site ``k`` is that of its label
    ``lambda_h(x_k)``: a uniform hashed from (seed, site, label) below the site's model
    frequency. ``ibd_labels`` (`NestedLabels`) lets the exact-IBD functions compose the cohort's
    founder pieces with the labels (`genome.store.GenomeStore.ibd_mosaics`).
    """

    decode_width = 1024

    def __init__(self, labels: NestedLabels, map: GenomeMap, p: np.ndarray, seed: int):
        self.ibd_labels = labels
        self._ticks = np.asarray(map.ticks, dtype=np.int64)
        self._chrom_sites = np.asarray(map.chrom_sites, dtype=np.int64)
        p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
        if p.shape != (map.n_sites,):
            raise ValueError("p must have one frequency per site")
        self._thr = np.minimum(np.floor(p * 2.0 ** 53), 2.0 ** 53).astype(np.uint64)
        self._seed = int(seed) & ((1 << 63) - 1)
        self._n_haps = labels.n_haps
        self._n_sites = int(map.n_sites)
        self._bits = None
        self._alleles = None
        self.provenance: dict[str, Any] | None = None

    @property
    def packed(self) -> bool:
        return True

    @property
    def lazy(self) -> bool:
        return True

    @property
    def nbytes(self) -> int:
        return int(self._ticks.nbytes + self._thr.nbytes + self.ibd_labels.region.nbytes)

    def clear_cache(self) -> None:
        """Nothing is kept."""

    def labels_at(self, sites, rows=None) -> np.ndarray:
        """(R, len(sites)) int64 labels of founder haplotypes ``rows`` at ``sites``."""
        sites = _as_index(sites, self._n_sites, "sites")
        rows = (np.arange(self._n_haps, dtype=np.int64) if rows is None
                else _as_index(rows, self._n_haps, "rows"))
        out = np.empty((rows.size, sites.size), dtype=np.int64)
        if not sites.size or not rows.size:
            return out
        order = np.argsort(sites, kind="stable")
        ss = sites[order]
        tk = self._ticks[ss]
        chrom = np.searchsorted(self._chrom_sites, ss, side="right") - 1
        k = _kern()
        R = rows.size
        L = self.ibd_labels
        for c in np.unique(chrom):
            sel = np.flatnonzero(chrom == c)
            t0, t1 = int(tk[sel[0]]), int(tk[sel[-1]]) + 1
            # sparse sites: walk the levels at each (row, site) point (about 1.5 us each, on
            # numba's threads) rather than compose each row's labels over the whole span
            # (about 0.7 ms per row and Morgan, one thread); both give the same labels
            if sel.size < POINT_SITES_PER_MORGAN * (t1 - t0) / L.ticks_per_morgan:
                out[:, order[sel]] = L.ancestors_at(rows[:, None], tk[sel][None, :])
                continue
            o, s, e, lab = self.ibd_labels.compose(np.arange(R, dtype=np.int64),
                                                   np.full(R, t0, np.int64),
                                                   np.full(R, t1, np.int64), rows)
            k.labels_at_sites(o, s, e, lab, np.arange(R, dtype=np.int64),
                              np.ascontiguousarray(tk[sel]), np.ascontiguousarray(order[sel]),
                              out)
        return out

    def alleles_at(self, rows, sites) -> np.ndarray:
        """Alleles (uint8) of founder haplotypes ``rows`` at sites ``sites``: paired arrays of
        any (broadcast) shape, one point each. Each point walks the label levels at its own
        position only, so this is the cheap read when each row is needed at few sites (a
        cohort's decode needs one founder row per haplotype and site); `take` gives the same
        alleles."""
        r, k = np.broadcast_arrays(np.asarray(rows, dtype=np.int64),
                                   np.asarray(sites, dtype=np.int64))
        shape = r.shape
        r = np.ascontiguousarray(r.reshape(-1))
        k = np.ascontiguousarray(k.reshape(-1))
        out = np.empty(r.size, dtype=np.uint8)
        if r.size:
            if r.min() < 0 or r.max() >= self._n_haps:
                raise IndexError(f"rows out of range [0, {self._n_haps})")
            if k.min() < 0 or k.max() >= self._n_sites:
                raise IndexError(f"sites out of range [0, {self._n_sites})")
            L = self.ibd_labels
            _kern().alleles_at_points(np.uint64(L._seed), np.uint64(self._seed), r, k,
                                      self._ticks, self._thr, L.J, L.region, L.chrom_ticks,
                                      *L._args(), out)
        return out.reshape(shape)

    def alleles_at_origin(self, origin: np.ndarray, cols: np.ndarray, *,
                          dedup: bool = True) -> np.ndarray:
        """(N, 2, w) uint8 alleles from a decoded origin array: ``origin[i, k, j]`` (int32) is
        the founder haplotype copied at site ``cols[j]`` (negative: none, gives 0). The genome
        store decodes cohorts of these founders this way (one point per haplotype and site)."""
        org = np.ascontiguousarray(origin, dtype=np.int32)
        cols = np.ascontiguousarray(cols, dtype=np.int64)
        if org.ndim != 3 or org.shape[1] != 2 or org.shape[2] != cols.size:
            raise ValueError("origin must be (N, 2, len(cols))")
        out = np.empty(org.shape, dtype=np.uint8)
        if org.size:
            if int(org.max()) >= self._n_haps:
                raise IndexError(f"origin out of range [0, {self._n_haps})")
            if cols.size and (cols.min() < 0 or cols.max() >= self._n_sites):
                raise IndexError(f"sites out of range [0, {self._n_sites})")
            if dedup:
                # relatives read together copy the same founder haplotype at the same sites:
                # draw each distinct (founder haplotype, site) once
                w = np.int64(cols.size)
                key = org.astype(np.int64) * w + np.arange(cols.size, dtype=np.int64)
                key[org < 0] = -1
                uk, inv = np.unique(key.reshape(-1), return_inverse=True)
                v = np.zeros(uk.size, dtype=np.uint8)
                ok = uk >= 0
                v[ok] = self.alleles_at(uk[ok] // w, cols[uk[ok] % w])
                return v[inv].reshape(org.shape)
            L = self.ibd_labels
            _kern().alleles_at_origin(np.uint64(L._seed), np.uint64(self._seed), org, cols,
                                      self._ticks, self._thr, L.J, L.region, L.chrom_ticks,
                                      *L._args(), out)
        return out

    def take(self, sites, rows=None) -> np.ndarray:
        sites = _as_index(sites, self._n_sites, "sites")
        lab = self.labels_at(sites, rows)
        out = np.empty(lab.shape, dtype=np.uint8)
        _kern().label_alleles(np.uint64(self._seed), lab, sites, self._thr[sites], out)
        return out

    def block(self, start: int, stop: int, rows=None) -> np.ndarray:
        start, stop = int(start), int(stop)
        if not 0 <= start <= stop <= self._n_sites:
            raise IndexError(f"block [{start}, {stop}) out of range [0, {self._n_sites}]")
        return self.take(np.arange(start, stop, dtype=np.int64), rows)

    def allele_freq(self, sites=None) -> np.ndarray:
        sites = (np.arange(self._n_sites, dtype=np.int64) if sites is None
                 else _as_index(sites, self._n_sites, "sites"))
        out = np.empty(sites.size, dtype=np.float64)
        step = max(1, (1 << 26) // max(self._n_haps, 1))
        for a in range(0, sites.size, step):
            out[a:a + step] = self.take(sites[a:a + step]).mean(axis=0)
        return out

    def materialize(self) -> FounderHaplotypes:
        """Every allele, stored."""
        return FounderHaplotypes(self.block(0, self._n_sites))

    def __repr__(self) -> str:
        return (f"ShortcutHaplotypes(n_haplotypes={self._n_haps}, n_sites={self._n_sites}, "
                f"levels={self.ibd_labels.J})")


# ---------------------------------------------------------------------------------------------
# The founder spec
# ---------------------------------------------------------------------------------------------

_CAL_CACHE: dict[str, tuple] = {}


class Shortcut(FounderSpec, kind="shortcut"):
    """Shortcut founders (generator D) on a given linked map: the founders of a
    `RegionalHistory` at the hand-off, carrying the background IBD as label mosaics.

    Parameters
    ----------
    history : RegionalHistory
        Regions (names, population weights), the size curve, migration ``m`` and merge time
        ``t_merge``; only the islands layout is supported.
    n_founders : int
        Founders in all, split by region population (`founder_counts`), in region order.
    runin : float
        Generations from the hand-off to today (``R``).
    base : FounderSpec, optional
        The frequency model whose root frequencies are the sites' model frequencies ``p_k``
        (an `Independent` or `Structured`; a `Copying`'s base is used). Default:
        ``Independent`` with its default spectrum (uniform on 0.05-0.95).
    edges : tuple of float
        Depth bin edges (generations above the hand-off), starting at 0; default `FINE_18`.

    Random substreams: ``rng.spawn(3)`` gives the frequency stream (for ``base.root_freq``), the
    label seed and the allele seed.
    """

    history: RegionalHistory
    n_founders: int
    runin: float
    base: FounderSpec | None = None
    edges: tuple[float, ...] = FINE_18

    def validate(self):
        if self.n_founders < 1:
            raise ValueError("n_founders must be >= 1")
        if self.runin < 0:
            raise ValueError("runin must be >= 0")
        if self.history.layout != "islands":
            raise ValueError("shortcut founders support the islands layout only")
        e = np.asarray(self.edges, dtype=np.float64)
        if e.ndim != 1 or e.size < 2 or e[0] != 0 or np.any(np.diff(e) <= 0):
            raise ValueError("edges must start at 0 and increase")
        if self.base is not None:
            self._freq_model()

    def _freq_model(self):
        from .base import _FrequencyModel
        from .copying import Copying
        from .structured import Independent

        b = Independent(n=1) if self.base is None else self.base
        if isinstance(b, Copying):
            b = b.base
        if not isinstance(b, _FrequencyModel):
            raise ValueError(f"base must be a frequency model (Independent, Structured or "
                             f"Copying), got {type(b).__name__}")
        return b

    def counts(self) -> np.ndarray:
        return founder_counts(self.n_founders, self.history.weights)

    def hap_region(self) -> np.ndarray:
        """Region of each founder haplotype (rows ``2i``, ``2i + 1`` of founder ``i``)."""
        return np.repeat(np.repeat(np.arange(self.history.K, dtype=np.int64), self.counts()), 2)

    def calibration(self) -> tuple[dict, list]:
        """``(targets, levels)``: `calibration_targets` and `calibrate_levels` (cached per
        history, run-in and edges)."""
        import json

        key = json.dumps([self.history.to_dict(), float(self.runin), list(self.edges)],
                         sort_keys=True, default=str)
        if key not in _CAL_CACHE:
            tg = calibration_targets(self.history, self.runin, self.edges)
            _CAL_CACHE[key] = (tg, calibrate_levels(tg["F"], tg["tau"], tg["shares"]))
        return _CAL_CACHE[key]

    def labels(self, map: GenomeMap, seed: int) -> NestedLabels:
        _, levels = self.calibration()
        return NestedLabels(levels, self.hap_region(), self.history.shares,
                            np.asarray(map.chrom_ticks, dtype=np.int64),
                            float(map.ticks_per_morgan), int(seed))

    def layout(self, rng: np.random.Generator) -> Founders:
        n = int(self.n_founders)
        return Founders(NoAlleles(2 * n), self.hap_region()[::2].astype(np.int32),
                        list(self.history.demes), np.zeros(0))

    def generate(self, map: GenomeMap, rng: np.random.Generator, *,
                 packed: bool | None = None) -> Founders:
        if map.unlinked or map.morgans <= 0:
            raise ValueError("shortcut founders need a linked map")
        r_freq, r_lab, r_all = rng.spawn(3)
        p = self._freq_model().root_freq(map.n_sites, r_freq)
        lab = self.labels(map, int(r_lab.integers(0, 1 << 62)))
        h = ShortcutHaplotypes(lab, map, p, int(r_all.integers(0, 1 << 62)))
        h.provenance = {"kind": "shortcut", "generator": "D (nested label panels)",
                        "runin": float(self.runin), "edges": list(self.edges),
                        "history": self.history.summary(self.runin), **lab.summary()}
        return Founders(h, self.hap_region()[::2].astype(np.int32), list(self.history.demes),
                        np.clip(p, 0.0, 1.0))

    def make(self, genome, rng: np.random.Generator, *, lazy: bool = True,
             cache_bytes: int | None = None, **_):
        if not isinstance(genome, GenomeMap):
            raise TypeError("shortcut founders fill a given map: genome must be a GenomeMap")
        return genome, self.generate(genome, rng)
