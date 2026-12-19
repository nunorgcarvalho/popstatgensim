"""The pluggable founder layer for structured founders: one small interface that msprime founders
and (future) shortcut founders both implement (design: ``docs/architecture/structured_founders.md``).

A **founder source** (`FounderSource`) knows how many founders there are, which region each comes
from, and how to draw their genomes. It returns a `FounderDraw`:

- ``region`` (n,) int and ``region_names``: each founder's region (the founders' demes);
- ``founders`` / ``map``: the founder genomes (`Founders`) and their `GenomeMap`, or None when only
  the pedigree is wanted (`FounderSource.layout`, the pedigree-only fast path);
- ``p0``: the reference allele frequency used to center and scale. For msprime founders it is the
  realized frequency pooled over all founders of every region (D-0204, D-0144); founder counts
  follow region populations, so the pool is population-weighted. Regional frequencies are
  diagnostics only (`FounderDraw.regional_freq`). For shortcut founders it is the model
  frequency of the top-level labels' alleles (D-0213, D-0101's rule);
- ``extras``: anything else a source records per founder or per site, open-ended and never
  type-checked (for shortcut founders, ``ibd_label``: the lazy label mosaics,
  `founders.shortcut.NestedLabels`).

Placement on the map is shared: `FounderSource.deme_map` turns a region map (`population.regions.RegionMap`) and
cell sizes into the (K, n_cells) ``deme_map`` a `Population` uses, and `FounderDraw.place` draws
cells explicitly. `founders.regional.check_panmictic_runin` refuses a panmictic run-in with a
structured source (D-0198).

Sources:

- `MsprimeFounders`: a `founders.regional.RegionalHistory` simulated by `founders.Coalescent`.
  `spec` is that `Coalescent`, ready for a population spec's ``founders`` slot.
- `ShortcutFounders`: [M52-peeling]'s generator D (nested label panels, `founders.shortcut`),
  calibrated to the pair coalescence densities of a `RegionalHistory`; `spec` is the
  `founders.shortcut.Shortcut` founder spec.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core.spec import Spec, field
from ..genome.map import GenomeMap
from .base import Founders, FounderSpec
from .regional import (RegionalHistory, RegionMap, deme_names, founder_counts, place_founders,
                       region_deme_map)

__all__ = ["FounderDraw", "FounderSource", "MsprimeFounders", "ShortcutFounders"]


@dataclasses.dataclass
class FounderDraw:
    """What a founder source returns (see the module docstring)."""

    region: np.ndarray
    region_names: list[str]
    founders: Founders | None = None
    map: GenomeMap | None = None
    p0: np.ndarray | None = None
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)
    extras: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.region = np.asarray(self.region, dtype=np.int32)
        self.region_names = [str(s) for s in self.region_names]
        if self.region.ndim != 1 or (self.region.size and (
                self.region.min() < 0 or self.region.max() >= len(self.region_names))):
            raise ValueError("region must be a 1-d array indexing region_names")
        if self.founders is not None:
            if self.founders.n != self.region.size:
                raise ValueError("founders and region disagree on the number of founders")
            if not np.array_equal(self.founders.deme, self.region):
                raise ValueError("the founders' demes must be their regions")
            if self.p0 is not None and np.shape(self.p0) != (self.founders.n_sites,):
                raise ValueError("p0 must have one entry per site")

    @property
    def n(self) -> int:
        return int(self.region.size)

    @property
    def has_genomes(self) -> bool:
        return self.founders is not None and self.founders.n_sites > 0

    def regional_freq(self, sites=None) -> np.ndarray:
        """(K, M) realized allele frequency per region: a diagnostic (F_ST, checks), never used to
        center or scale (D-0204)."""
        if not self.has_genomes:
            raise ValueError("no founder genomes were drawn")
        return self.founders.deme_freq(sites)

    def place(self, region_map: RegionMap, cell_sizes, rng: np.random.Generator,
              method: str = "multinomial") -> np.ndarray:
        """Each founder's cell (`founders.regional.place_founders`); the region map's regions
        must be the draw's, in the same order."""
        _check_same_regions(self.region_names, region_map)
        return place_founders(self.region, region_map, cell_sizes, rng, method=method)


def _check_same_regions(names, region_map: RegionMap) -> None:
    a, b = list(deme_names(names)), list(deme_names(region_map.names))
    if a != b:
        raise ValueError(f"the founders' regions {a} are not the region map's {b} (same order "
                         "needed)")


class FounderSource(Spec, abstract=True):
    """Base of founder sources (see the module docstring). Subclasses give the region
    populations (`region_weights`), names, the number of founders and `draw`."""

    def region_weights(self) -> np.ndarray:
        raise NotImplementedError

    def region_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    def n_total(self) -> int:
        raise NotImplementedError

    @property
    def K(self) -> int:
        return len(self.region_names())

    @property
    def structured(self) -> bool:
        """True with more than one region (a panmictic run-in is then refused, D-0198)."""
        return self.K > 1

    def counts(self) -> np.ndarray:
        """Founders per region (`founders.regional.founder_counts`)."""
        return founder_counts(self.n_total, self.region_weights())

    def layout(self, rng: np.random.Generator | None = None) -> FounderDraw:
        """The founders' regions without genomes: region ``k`` holds the next ``counts()[k]``
        founders, in region order (the order `draw` returns them in)."""
        c = self.counts()
        return FounderDraw(region=np.repeat(np.arange(c.size, dtype=np.int32), c),
                           region_names=list(deme_names(self.region_names())),
                           provenance={"kind": self.kind, "layout_only": True})

    def draw(self, genome, rng: np.random.Generator, **kw) -> FounderDraw:
        """The founders with genomes on ``genome`` (a genome slot or map, per source)."""
        raise NotImplementedError

    def deme_map(self, region_map: RegionMap, cell_sizes) -> np.ndarray:
        """The (K, n_cells) ``deme_map`` placing these founders on the cells of their regions in
        proportion to cell sizes (`founders.regional.region_deme_map`)."""
        _check_same_regions(self.region_names(), region_map)
        return region_deme_map(region_map, cell_sizes)


class MsprimeFounders(FounderSource, kind="msprime"):
    """Founders from a regional coalescent history (msprime).

    Parameters
    ----------
    history : RegionalHistory
    n_founders : int
        Founders in all (split by region population, `founders.regional.founder_counts`).
    runin : float
        The run-in's length: the hand-off is ``runin`` generations before today.
    coalescent : dict
        Further `founders.Coalescent` fields (chromosomes, genetic_map, length_bp,
        recombination_rate, recent_model, library_size, ...).
    """

    history: RegionalHistory
    n_founders: int
    runin: float
    coalescent: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if self.n_founders < 1:
            raise ValueError("n_founders must be >= 1")
        if self.runin < 0:
            raise ValueError("runin must be >= 0")
        bad = {"samples", "demography", "runin", "model", "handoff_curve",
               "handoff_size"} & set(self.coalescent)
        if bad:
            raise ValueError(f"coalescent may not set {sorted(bad)}: the history sets them")

    def region_weights(self) -> np.ndarray:
        return np.asarray(self.history.weights, dtype=np.float64)

    def region_names(self) -> tuple[str, ...]:
        return tuple(self.history.names)

    @property
    def n_total(self) -> int:
        return int(self.n_founders)

    @property
    def spec(self):
        """The `founders.Coalescent` this source simulates (a population's ``founders`` slot)."""
        return self.history.coalescent(self.n_founders, self.runin, **dict(self.coalescent))

    def draw(self, genome, rng: np.random.Generator, **kw) -> FounderDraw:
        """Simulate (or read from the cache) the founders; ``genome`` is the site selection
        (`study.genome.Sites`). ``kw`` go to `Coalescent.make`."""
        mp, f = self.spec.make(genome, rng, **kw)
        lay = self.layout()
        if not np.array_equal(f.deme, lay.region):
            raise RuntimeError("msprime listed the founders in another order than the regions")
        return FounderDraw(region=f.deme, region_names=f.deme_names, founders=f, map=mp,
                           p0=f.freq,
                           provenance={"kind": self.kind, **dict(f.haplotypes.provenance or {}),
                                       "history": self.history.summary(self.runin)})


class ShortcutFounders(FounderSource, kind="shortcut"):
    """Shortcut founders, generator D ([M52-peeling]'s design; D-0212): founders whose
    haplotypes are mosaics of ancestral labels from nested panels, calibrated level by level to
    the pair coalescence densities ``f_rs(t)`` of a `RegionalHistory` (`founders.shortcut`).

    - ``draw(map, rng)`` fills a given linked `GenomeMap` and returns a `FounderDraw` with the
      founders in region order (`layout`), ``founders.deme`` = region;
    - ``p0`` is the model frequency of the top-level labels' alleles (D-0213, D-0101's rule):
      the root frequency of ``base``; the realized pooled frequency is a diagnostic;
    - ``extras["ibd_label"]`` holds the lazy label mosaics (`founders.shortcut.NestedLabels`),
      which the exact-IBD functions compose with the cohort's founder pieces
      (`genome.store.GenomeStore.ibd_mosaics`); ``extras["levels"]`` the calibrated levels.

    Parameters
    ----------
    n_founders : int
    weights, names : region populations and names (as the region map's)
    history : RegionalHistory, optional
        The regional history the labels are calibrated to; its weights and names must be
        ``weights`` and ``names``. Needed by `draw` and `spec` (not by `layout`).
    runin : float
        Generations from the hand-off to today.
    base : FounderSpec, optional
        Frequency model of the sites' model frequencies (`founders.shortcut.Shortcut`).
    params : dict
        Further `founders.shortcut.Shortcut` fields (``edges``).
    """

    n_founders: int
    weights: NDArray[np.float64]
    names: tuple[str, ...]
    history: RegionalHistory | None = None
    runin: float = 0.0
    base: Any = None
    params: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if self.n_founders < 1:
            raise ValueError("n_founders must be >= 1")
        if np.asarray(self.weights).shape != (len(self.names),):
            raise ValueError("weights must have one entry per region name")
        if self.runin < 0:
            raise ValueError("runin must be >= 0")
        if self.history is not None:
            if tuple(self.history.names) != tuple(self.names) or not np.allclose(
                    np.asarray(self.history.weights, float) / np.sum(self.history.weights),
                    np.asarray(self.weights, float) / np.sum(self.weights)):
                raise ValueError("the history's regions and weights must be the source's")
        bad = set(self.params) - {"edges"}
        if bad:
            raise ValueError(f"params: unknown keys {sorted(bad)} (edges)")

    def region_weights(self) -> np.ndarray:
        return np.asarray(self.weights, dtype=np.float64)

    def region_names(self) -> tuple[str, ...]:
        return tuple(self.names)

    @property
    def n_total(self) -> int:
        return int(self.n_founders)

    @property
    def spec(self):
        """The `founders.shortcut.Shortcut` founder spec (a population's ``founders`` slot)."""
        from .shortcut import Shortcut

        if self.history is None:
            raise ValueError("shortcut founders need a RegionalHistory to calibrate to")
        base = self.base
        if isinstance(base, dict):
            base = FounderSpec.from_dict(base)
        return Shortcut(history=self.history, n_founders=int(self.n_founders),
                        runin=float(self.runin), base=base, **dict(self.params))

    def draw(self, genome, rng: np.random.Generator, **kw) -> FounderDraw:
        """Draw the founders on ``genome`` (a linked `GenomeMap`)."""
        sp = self.spec
        mp, f = sp.make(genome, rng)
        lay = self.layout()
        if not np.array_equal(f.deme, lay.region):
            raise RuntimeError("shortcut founders are not in region order")
        lab = f.haplotypes.ibd_labels
        return FounderDraw(region=f.deme, region_names=f.deme_names, founders=f, map=mp,
                           p0=f.freq,
                           provenance={"kind": self.kind, **dict(f.haplotypes.provenance or {})},
                           extras={"ibd_label": lab, "levels": sp.calibration()[1]})
