"""Regions for structured founders: the region map, founder counts and placement on cells, and a
minimal multi-deme coalescent history (design: thesisMgr ``notes/uk_structured_founders_design.md``
sections 3-4; decisions D-0198 to D-0204; scaled back on 2026-12-18 to a few regions, K about
4-8, with shortcut founders as the main use).

**Region map** (the interface shared with the region partition): an int array of length
``n_cells`` giving each map cell's region id ``0..K-1``, plus the regions' names and isolate
flags (`RegionMap`). Founders are counted per region in proportion to the region's population
(`founder_counts`) and placed on the cells of their region in proportion to the cells' sizes
(`region_deme_map` for a `Population`'s ``deme_map``; `place_founders` for an explicit draw).

**Regional history** (`RegionalHistory`): K regional demes whose sizes are the region's share of
an effective-size curve (``uk_fitted@2``), connected by one backward migration rate (islands or
stepping-stone), all merging into the curve's own deme ``t_merge`` generations above the hand-off.
It is the reference for shortcut founders and the source of the analytic pair coalescence
densities ``f_rs(t)`` (`RegionalHistory.pair_coalescence`), computed with msprime's demography
debugger. With ``s_r`` the region shares, the pooled coalescence rate of two random lineages at
the hand-off equals the curve's, ``sum_r s_r^2 / (2 s_r Ne) = 1 / (2 Ne)``; further back,
structure lowers it (Mazet et al. 2016), which `RegionalHistory.pooled_coalescence` reports.

**Not here (dropped with the scale-back, 2026-12-18):** a matched window of H generations above
the hand-off with the run-in kernel's backward migration matrix m_rs (D-0201), a deep epoch with a
periphery size multiplier and migration penalty for isolates, and the continental pulse (D-0202).
Each would be one more block of epochs, migrations or pulses in `RegionalHistory.graph`: the
window as K x K migrations from the hand-off to ``R + H``, the deep epoch's multipliers on the
region sizes and rates above ``R + H``, and the pulse as one demes pulse per region from a
continental deme split off the curve's deme. See ``docs/architecture/structured_founders.md``.
"""

from __future__ import annotations

import dataclasses
import keyword
import math
import re
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..core.spec import Spec
from . import histories as _hist

__all__ = ["RegionMap", "region_weights", "founder_counts", "region_deme_map", "place_founders",
           "RegionalHistory", "deme_names", "check_panmictic_runin"]


# ---------------------------------------------------------------------------------------------
# The region map and placement
# ---------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RegionMap:
    """Each map cell's region: ``labels`` (n_cells,) ints in ``0..K-1``; ``names`` and
    ``isolates`` (K,) the regions' names and isolate flags (metadata; isolates are the regions
    the full design would treat as peripheral)."""

    labels: np.ndarray
    names: tuple[str, ...]
    isolates: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        lab = np.asarray(self.labels)
        if lab.ndim != 1 or lab.size == 0 or lab.dtype.kind not in "iu":
            raise ValueError("labels must be a non-empty 1-d integer array (one region per cell)")
        names = tuple(str(s) for s in self.names)
        K = len(names)
        if K < 1 or len(set(names)) != K:
            raise ValueError("names must be K >= 1 distinct region names")
        if lab.min() < 0 or lab.max() >= K:
            raise ValueError(f"labels must lie in 0..{K - 1}")
        missing = sorted(set(range(K)) - set(np.unique(lab).tolist()))
        if missing:
            raise ValueError(f"regions {missing} have no cells")
        iso = tuple(bool(b) for b in self.isolates) or (False,) * K
        if len(iso) != K:
            raise ValueError(f"isolates must have one flag per region ({K})")
        lab = lab.astype(np.int32)
        lab.flags.writeable = False
        object.__setattr__(self, "labels", lab)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "isolates", iso)

    @property
    def K(self) -> int:
        """Number of regions."""
        return len(self.names)

    @property
    def n_cells(self) -> int:
        return int(self.labels.shape[0])


def _cell_sizes(region_map: RegionMap, cell_sizes) -> np.ndarray:
    w = np.asarray(cell_sizes, dtype=np.float64)
    if w.shape != (region_map.n_cells,):
        raise ValueError(f"cell_sizes must have one entry per cell ({region_map.n_cells}), "
                         f"got shape {w.shape}")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0)):
        raise ValueError("cell_sizes must be finite and >= 0")
    return w


def region_weights(region_map: RegionMap, cell_sizes) -> np.ndarray:
    """The region population vector: the sum of ``cell_sizes`` over each region's cells, (K,)."""
    w = _cell_sizes(region_map, cell_sizes)
    out = np.bincount(region_map.labels, weights=w, minlength=region_map.K)
    empty = np.flatnonzero(out <= 0)
    if empty.size:
        raise ValueError(f"regions {[region_map.names[i] for i in empty]} have no population")
    return out


def founder_counts(n: int, weights) -> np.ndarray:
    """Founders per region, (K,) ints summing to ``n``, in proportion to ``weights`` (largest
    remainder; ties go to the lower index). Every region must get at least one founder."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must be a non-empty vector of positive region populations")
    n = int(n)
    exact = n * w / w.sum()
    base = np.floor(exact).astype(np.int64)
    left = n - int(base.sum())
    order = np.lexsort((np.arange(w.size), -(exact - base)))
    base[order[:left]] += 1
    if np.any(base < 1):
        raise ValueError(f"{n} founders leave some of the {w.size} regions empty; give more "
                         "founders or fewer regions")
    return base


def region_deme_map(region_map: RegionMap, cell_sizes) -> np.ndarray:
    """(K, n_cells) float: row ``r`` holds the sizes of region ``r``'s cells, normalized, zero
    elsewhere. It is a `Population`'s ``deme_map`` for founders whose deme is their region (in
    region order): each founder goes to a cell of its region with probability proportional to
    the cell's size, independently."""
    w = _cell_sizes(region_map, cell_sizes)
    tot = region_weights(region_map, w)
    out = np.zeros((region_map.K, region_map.n_cells))
    out[region_map.labels, np.arange(region_map.n_cells)] = w / tot[region_map.labels]
    return out


def place_founders(region, region_map: RegionMap, cell_sizes, rng: np.random.Generator, *,
                   method: Literal["multinomial", "proportional"] = "multinomial") -> np.ndarray:
    """Each founder's cell, (n,) int32, given its region ``region`` (n,).

    ``"multinomial"`` draws each founder's cell independently with probability proportional to
    the cell's size within its region (what a `Population` does with `region_deme_map`).
    ``"proportional"`` gives each cell of a region its largest-remainder share of the region's
    founders and shuffles them among the founders, so the counts per cell have no sampling noise.
    """
    region = np.asarray(region)
    if region.ndim != 1 or (region.size and (region.min() < 0 or region.max() >= region_map.K)):
        raise ValueError(f"region must be a 1-d array of region ids in 0..{region_map.K - 1}")
    P = region_deme_map(region_map, cell_sizes)
    out = np.empty(region.shape[0], dtype=np.int32)
    for r in range(region_map.K):
        who = np.flatnonzero(region == r)
        if who.size == 0:
            continue
        cells = np.flatnonzero(P[r] > 0)
        p = P[r, cells]
        if method == "multinomial":
            out[who] = cells[rng.choice(cells.size, size=who.size, p=p)]
        elif method == "proportional":
            c = founder_counts_allow_zero(who.size, p)
            out[who] = rng.permutation(np.repeat(cells, c))
        else:
            raise ValueError(f"method must be 'multinomial' or 'proportional', got {method!r}")
    return out


def founder_counts_allow_zero(n: int, weights) -> np.ndarray:
    """`founder_counts` without the at-least-one rule (for cells within a region)."""
    w = np.asarray(weights, dtype=np.float64)
    exact = int(n) * w / w.sum()
    base = np.floor(exact).astype(np.int64)
    order = np.lexsort((np.arange(w.size), -(exact - base)))
    base[order[:int(n) - int(base.sum())]] += 1
    return base


def deme_names(names) -> tuple[str, ...]:
    """Region names made valid, distinct demes names (Python identifiers): other characters
    become ``_``, a leading digit or keyword gets an ``r_`` prefix."""
    out = []
    for s in names:
        d = re.sub(r"\W", "_", str(s)) or "r"
        if d[0].isdigit() or keyword.iskeyword(d):
            d = "r_" + d
        while d in out:
            d += "_"
        out.append(d)
    return tuple(out)


def check_panmictic_runin(founders, panmictic_runin: int) -> None:
    """Refuse a panmictic run-in with structured founders (D-0198; design section 3, principle 4):
    one generation of random mating across the map erases every link between ancestry and place.

    ``founders`` is a `founders.source.FounderSource`, a `RegionalHistory`, or a
    `founders.Coalescent` (structured when it samples more than one deme)."""
    if int(panmictic_runin) <= 0:
        return
    from .coalescent import Coalescent

    if isinstance(founders, RegionalHistory):
        structured = founders.K > 1
    elif isinstance(founders, Coalescent):
        structured = len(founders.samples) > 1
    else:
        structured = bool(getattr(founders, "structured", False))
    if structured:
        raise ValueError(f"a panmictic run-in ({int(panmictic_runin)} generations) cannot follow "
                         "structured founders: random mating across the map would erase the link "
                         "between ancestry and place (D-0198). Run geography from the hand-off "
                         "(panmictic_runin = 0).")


# ---------------------------------------------------------------------------------------------
# A minimal regional history
# ---------------------------------------------------------------------------------------------

class RegionalHistory(Spec):
    """K regional demes on an effective-size curve, one migration rate, one merge.

    Times are generations **above the hand-off**; the graph (`graph`) is written in time before
    today, with the hand-off at ``runin``, so ``founders.Coalescent(demography=..., runin=R,
    handoff_curve=True)`` reads it like the package's named histories (D-0152).

    Parameters
    ----------
    weights : (K,) float
        Region populations (any scale; `region_weights` of a region map). Region ``r``'s size at
        any time below the merge is ``s_r Ne(t)``, ``s_r = weights[r] / sum(weights)``.
    names : tuple of str
        Region names (made into demes names by `deme_names`).
    isolates : tuple of bool
        Isolate flags (metadata only in this minimal history).
    curve : str
        A named history with ``handoff="curve"`` (`founders.histories`): its deme's size curve
        is split among the regions and continues above the merge.
    migration : float
        Backward probability per generation that a lineage leaves its region (``m``).
    layout : {"islands", "stepping_stone"}
        ``"islands"``: a leaving lineage goes to another region in proportion to its size.
        ``"stepping_stone"``: to one of its neighbors in ``adjacency``, equally.
    adjacency : (K, K) array, optional
        Symmetric 0/1 neighbors, for ``"stepping_stone"``.
    t_merge : float
        Generations above the hand-off at which every region merges (backward) into the curve's
        deme.
    """

    weights: NDArray[np.float64]
    names: tuple[str, ...]
    isolates: tuple[bool, ...] = ()
    curve: str = "uk_fitted@2"
    migration: float = 1e-3
    layout: Literal["islands", "stepping_stone"] = "islands"
    adjacency: NDArray[np.float64] | None = None
    t_merge: float = 100.0

    def validate(self):
        w = np.asarray(self.weights)
        K = len(self.names)
        if w.shape != (K,) or K < 1:
            raise ValueError(f"weights must have one entry per region name ({K})")
        if not (np.all(np.isfinite(w)) and np.all(w > 0)):
            raise ValueError("weights must be > 0")
        if len(set(self.names)) != K:
            raise ValueError("region names must be distinct")
        if self.isolates and len(self.isolates) != K:
            raise ValueError(f"isolates must have one flag per region ({K})")
        h = _hist.history(self.curve)
        if h.handoff != "curve":
            raise ValueError(f"history {self.curve} is not one size curve (handoff='curve')")
        if not (0.0 <= self.migration < 1.0):
            raise ValueError(f"migration must lie in [0, 1), got {self.migration}")
        if not (self.t_merge > 0 and math.isfinite(self.t_merge)):
            raise ValueError(f"t_merge must be > 0, got {self.t_merge}")
        if self.layout == "stepping_stone":
            if self.adjacency is None:
                raise ValueError("a stepping-stone layout needs adjacency")
            A = np.asarray(self.adjacency)
            if A.shape != (K, K) or not np.array_equal(A, A.T) or np.any(np.diag(A) != 0) \
                    or not np.all(np.isin(A, (0, 1))):
                raise ValueError("adjacency must be a symmetric 0/1 (K, K) matrix with a zero "
                                 "diagonal")
            if K > 1 and np.any(A.sum(1) == 0) and self.migration > 0:
                raise ValueError("every region needs a neighbor in adjacency")
        elif self.adjacency is not None:
            raise ValueError("adjacency is for layout='stepping_stone'")

    # -- derived ----------------------------------------------------------------------------

    @property
    def K(self) -> int:
        return len(self.names)

    @property
    def shares(self) -> np.ndarray:
        """Region shares ``s_r`` (sum 1)."""
        w = np.asarray(self.weights, dtype=np.float64)
        return w / w.sum()

    @property
    def demes(self) -> tuple[str, ...]:
        """The regions' demes names, in region order."""
        return deme_names(self.names)

    @property
    def ancestor(self) -> str:
        """Name of the curve's deme above the merge."""
        d = _hist.history(self.curve).deme
        return d if d not in self.demes else d + "_anc"

    def migration_matrix(self) -> np.ndarray:
        """(K, K) backward migration: ``M[r, s]`` is the probability per generation that a
        lineage in region ``r`` moves to region ``s`` (zero diagonal)."""
        K, m = self.K, float(self.migration)
        M = np.zeros((K, K))
        if K == 1 or m == 0:
            return M
        if self.layout == "islands":
            s = self.shares
            for r in range(K):
                o = s.copy()
                o[r] = 0.0
                M[r] = m * o / o.sum()
        else:
            A = np.asarray(self.adjacency, dtype=np.float64)
            M = m * A / A.sum(1, keepdims=True)
        return M

    def ne(self, t_before_today: float) -> float:
        """The curve's effective size ``t`` generations before today."""
        return _hist.history(self.curve).size_at(t_before_today)

    # -- the graph --------------------------------------------------------------------------

    def graph(self, runin: float) -> dict[str, Any]:
        """The demes graph (dict, generations, time before today): regions from today to
        ``runin + t_merge`` with sizes ``s_r Ne(t)`` (the curve's epochs, cut at the merge, each
        scaled), migration from the hand-off to the merge, and the curve's deme above."""
        import demes

        R = float(runin)
        if R < 0:
            raise ValueError(f"runin must be >= 0, got {runin}")
        T = R + float(self.t_merge)
        h = _hist.history(self.curve)
        g = demes.Builder.fromdict(dict(h.graph)).resolve()
        eps = g[h.deme].epochs
        anc_eps, low = [], []
        for ep in eps:                       # oldest first
            fn = ep.size_function
            if ep.end_time >= T:
                anc_eps.append({"end_time": float(ep.end_time), "start_size": float(ep.start_size),
                                "end_size": float(ep.end_size), "size_function": fn})
            elif ep.start_time > T:          # spans the merge: cut it there
                cut = _hist._size_at(ep, T)
                anc_eps.append({"end_time": T, "start_size": float(ep.start_size),
                                "end_size": cut, "size_function": fn})
                low.append((T, ep.end_time, cut, float(ep.end_size), fn))
            else:
                low.append((float(ep.start_time), float(ep.end_time), float(ep.start_size),
                            float(ep.end_size), fn))
        for e in anc_eps:
            if e["start_size"] == e["end_size"]:
                e["size_function"] = "constant"
        out_demes = [{"name": self.ancestor, "epochs": anc_eps,
                      "description": f"{self.curve} above the merge"}]
        for r, name in enumerate(self.demes):
            s = float(self.shares[r])
            epochs = []
            for _start, end, n0, n1, fn in low:
                e = {"end_time": float(end), "start_size": s * n0, "end_size": s * n1,
                     "size_function": fn if n0 != n1 else "constant"}
                epochs.append(e)
            out_demes.append({"name": name, "ancestors": [self.ancestor], "start_time": T,
                              "epochs": epochs, "description": str(self.names[r])})
        migs = []
        M = self.migration_matrix()
        for r in range(self.K):
            for s in range(self.K):
                if M[r, s] > 0:   # backward r -> s is forward s -> r: demes source s, dest r
                    migs.append({"source": self.demes[s], "dest": self.demes[r],
                                 "rate": float(M[r, s]), "start_time": T, "end_time": R})
        return {"time_units": "generations",
                "description": f"regional history on {self.curve}: K={self.K}, "
                               f"{self.layout}, m={self.migration:g}, t_merge={self.t_merge:g}",
                "demes": out_demes, "migrations": migs}

    def demography(self, runin: float):
        """The msprime.Demography in hand-off time (the graph shifted by ``runin``)."""
        import msprime

        return msprime.Demography.from_demes(_hist.shift_graph(self.graph(runin), runin))

    def coalescent(self, n_founders: int, runin: float, **kw):
        """A `founders.Coalescent` sampling ``n_founders`` founders from the regions in
        proportion to their populations (`founder_counts`), in region order; ``kw`` are further
        `Coalescent` fields (chromosomes, genetic map, DTWF window, library ...)."""
        from .coalescent import Coalescent

        counts = founder_counts(n_founders, self.weights)
        samples = {d: int(c) for d, c in zip(self.demes, counts)}
        return Coalescent(samples=samples, demography=self.graph(runin), runin=float(runin),
                          handoff_curve=True, **kw)

    # -- analytic targets (msprime's demography debugger) -----------------------------------

    def pair_coalescence(self, runin: float, steps) -> dict[str, np.ndarray]:
        """Coalescence of two lineages sampled at the hand-off in regions ``r`` and ``s``, at
        ``steps`` generations above it: ``rate`` (the hazard), ``survival`` (probability of no
        coalescence yet) and ``density`` ``f_rs(t) = rate * survival``, each (K, K, T),
        symmetric in ``r, s``."""
        dem = self.demography(runin)
        dbg = dem.debug()
        t = np.asarray(steps, dtype=np.float64)
        K = self.K
        rate = np.empty((K, K, t.size))
        surv = np.empty((K, K, t.size))
        for r in range(K):
            for s in range(r, K):
                lin = ({self.demes[r]: 2} if r == s
                       else {self.demes[r]: 1, self.demes[s]: 1})
                a, p = dbg.coalescence_rate_trajectory(t, lineages=lin)
                rate[r, s] = rate[s, r] = a
                surv[r, s] = surv[s, r] = p
        return {"steps": t, "rate": rate, "survival": surv, "density": rate * surv}

    def pooled_coalescence(self, runin: float, steps, pair=None) -> dict[str, np.ndarray]:
        """Pooled coalescence of two founders drawn at random (regions in proportion to their
        shares): ``rate``, ``survival``, ``iicr = 1 / (2 rate)`` and the curve's own ``ne`` at
        the same times (generations above the hand-off). ``pair`` reuses `pair_coalescence`."""
        pc = self.pair_coalescence(runin, steps) if pair is None else pair
        s = self.shares
        W = np.outer(s, s)[:, :, None]
        S = (W * pc["survival"]).sum((0, 1))
        D = (W * pc["density"]).sum((0, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = D / S
            iicr = 1.0 / (2.0 * rate)
        ne = np.array([self.ne(float(runin) + x) for x in pc["steps"]])
        return {"steps": pc["steps"], "rate": rate, "survival": S, "iicr": iicr, "ne": ne}

    def summary(self, runin: float) -> dict[str, Any]:
        """Every derived component, for a build record: shares, deme names, the migration
        matrix, the merge time before today and each region's size at the hand-off."""
        R = float(runin)
        return {"curve": self.curve, "K": self.K, "names": list(self.names),
                "demes": list(self.demes), "isolates": list(self.isolates or (False,) * self.K),
                "shares": self.shares.tolist(), "layout": self.layout,
                "migration": float(self.migration),
                "migration_matrix": self.migration_matrix().tolist(),
                "t_merge_above_handoff": float(self.t_merge),
                "t_merge_before_today": R + float(self.t_merge),
                "handoff_sizes": (self.shares * self.ne(R)).tolist(),
                "ne_at_handoff": self.ne(R)}

    @classmethod
    def from_region_map(cls, region_map: RegionMap, cell_sizes, **kw) -> "RegionalHistory":
        """A history whose regions are those of ``region_map``, weighted by ``cell_sizes``."""
        return cls(weights=region_weights(region_map, cell_sizes), names=region_map.names,
                   isolates=region_map.isolates, **kw)
