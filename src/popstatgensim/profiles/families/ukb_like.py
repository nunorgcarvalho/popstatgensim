"""The UK Biobank-like families: a population of Britain born about 1900-1970, and UK Biobank's
recruitment (docs/architecture/ukb_like_cohort.md, docs/architecture/profiles_design.md).

* `UK1900To1970` (population family ``uk_1900_1970``): mating (partner and offspring numbers,
  partners matched by age, twins), birth years drawn during the run, and, for version 3, a map of
  Britain where adults settle near their birthplace, families move between births and people
  move once more after their children are born (the later move, `population.LaterMove`). The
  versions are ``population:uk_1900_1970@1..3``.
* versions ``ascertainment:ukb_like@1`` and ``@2`` (UK Biobank's birth window, a sampled
  fraction and family-based referral) are settings of the generic family ``window``
  (`families.window`);
* `UKBCenters` (ascertainment family ``ukb_centers``): recruitment by distance to UK Biobank's
  22 assessment centers, with age-, sex- and center-specific participation and referral of
  relatives and mates: version ``ascertainment:ukb_like@3``.

The pairs are ``simulation:ukb_like@1..3``. `UNIFORM_MAP` is a null map for version 3:
``profiles.population("uk_1900_1970@3", density=None, grid=UNIFORM_MAP)`` puts the same number of
people in every cell of a rectangle covering the centers, which separates what the real
population density does from what recruitment does.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

import numpy as np

from ...cohort import calibration as _calibration  # noqa: F401  (registers the statistics)
from ..base import AscertainmentFamily, PopulationFamily
from ._founders import check_genome_slot, founder_refs, founder_spec

__all__ = ["UK1900To1970", "UKBCenters", "UNIFORM_MAP", "founder_deme_map"]

#: A null map for version 3: a uniformly populated rectangle of 20 x 30 cells of 20 km from
#: (200, 120) km on the British National Grid, covering the 22 centers (version 3's map until
#: 2026-12-09). Use it as the ``grid`` parameter of ``population:uk_1900_1970@3`` (with
#: ``density=None``).
UNIFORM_MAP: dict = {"nx": 20, "ny": 30, "cell": 20.0, "origin": [200.0, 120.0]}


def founder_deme_map(structure) -> list[list[float]]:
    """(1, D) founders' deme map of a map structure: founders spread over the demes in proportion
    to their sizes (evenly on a uniform map)."""
    w = np.asarray(structure.sizes, dtype=np.float64)
    return [(w / w.sum()).tolist()]


class UK1900To1970(PopulationFamily, kind="uk_1900_1970"):
    """Britain-like families of people born about 1900-1970 (see the module notes).

    Parameters
    ----------
    partners, offspring : {"uk_1970", "ukb_parents"}
        Presets of `mating.Partners` and `mating.Offspring` (`mating.presets`).
    mpf_scale : float, optional
        For ``"ukb_parents"``: multi-partner fertility as the 1970 cohort's times this; the
        offspring pmf is derived for the resulting partner curve. None: the preset's own scale.
    age_assortment : float
        Correlation of partners' ages (`mating.Assortment` on ``"age"``).
    mating_revision : {1, 2}
        The `mating.Mating` revision (name provisional): 2 nests the matching rounds, so the
        number of mates follows the partner curve, and standardizes the age index within each
        sex; the ``"ukb_parents"`` and ``"uk_1970"`` offspring pmfs are then those derived with
        a uniform split of children over three or more mates (`mating.presets`). 1 is what the
        released versions 1-7 simulate, with the audit's known deviations (batch 5 #4, #19, #20;
        see `mating.Mating`). The default is 1 because a family's unwritten defaults are part of
        its frozen behavior (the released versions do not write this parameter, and their
        digests must not change). No released version uses 2: by D-0242 versions 1-7 stay as
        released with the deviation documented, and version 8 moves to the yearly model; 2 is
        for user-built profiles that keep the rounds model.
    birth_years : dict
        `population.BirthYearModel` keywords (drawn during the run; ``method: forward``).
    generations : int
        Generations run after the founders.
    twins : dict, optional
        `mating.Twins` keywords (``mz``, ``dz``); None: no twins.
    density : str, optional
        A population grid of `population.maps` (a dataset): the map's cells with people, each
        with offspring in proportion to its people (cells that would get fewer than
        ``min_size`` get none).
    min_size : int
        See ``density``.
    grid : dict, optional
        A uniform rectangle ``{nx, ny, cell, origin}`` instead of ``density`` (`UNIFORM_MAP`).
    dispersal, family_moves : dict, optional
        `population.Dispersal` keywords: where adults settle, and how families move between
        births (None: they do not). Need a map.
    dispersal_history : list of dict, optional
        Earlier epochs of mobility (D-0176), oldest first. Each is ``{generations, dispersal,
        family_moves}``: that many run-in generations mate under these `population.Dispersal`
        keywords (``family_moves`` left out: the profile's own; null: families do not move).
        The remaining ``generations`` minus their sum, at least one, use ``dispersal`` and
        ``family_moves`` above (the recent epoch, fitted to relatives' birthplaces). Every epoch
        has the same map: only the kernels change, never the cells, sizes, names or ``coords``.
        The build makes one schedule phase per epoch (`structures`). A ``panmictic_runin``
        replaces the first generations of the oldest epochs (an epoch it covers is dropped).
        None (the default): one epoch.
    births : {"fixed", "adults", "unions"}
        Births per cell (`population.Structure`).
    later_move : dict, optional
        `population.LaterMove` keywords (``prob``, ``mean`` in km): a move after the children
        are born, read by recruitment at ``"residence"``. Needs a map.
    founders : {"independent", "realistic", "coalescent"}
        The founders' genotypes: sites in linkage equilibrium at frequencies uniform on
        0.05-0.95, `founders.realistic` (linkage disequilibrium by copying a small panel,
        frequencies from the UK Biobank array's spectrum; version 4's, D-0134), or the long time
        scale (`founders.Coalescent`; the genome slot is then a site selection). Founder
        genotypes do not enter the genealogy: the same seed gives the same pedigree, births and
        places either way.
    coalescent : dict, optional
        For ``founders: coalescent``: `founders.Coalescent` keywords plus ``deme`` and
        ``handoff_ratio`` (`profiles.families._founders`). What it leaves out is filled at build
        (D-0152, `profiles.base`): the history ``uk_fitted@1`` (provisional: valid for cohorts
        near 20,000 with a 50-generation run-in), the run-in (``generations``) and the version's
        measured ``handoff_ratio`` (0.82 for version 5).
    size_curve : dict, optional
        Generation sizes from an effective-size curve (D-0169, D-0174; version 6): ``history``
        (a named curve history, ``handoff="curve"``, e.g. ``uk_fitted@2``), ``ne_over_n`` (the
        census is the curve's size over it; 0.82, the measured hand-off ratio), ``tail`` (the
        last generations shaped by a census series instead, scaled so the latest has
        ``n_per_generation``; 6) and ``tail_shape`` (``ew_births``: England and Wales live
        births per generation; None: flat). The founders are the census at the hand-off,
        ``generations`` before today (`founders.histories.handoff_founders`), and the run-in's
        sizes are `founders.histories.runin_census` (the population's ``target_sizes``). Needs
        ``founders: coalescent``, whose history defaults to the curve's, or structured shortcut
        founders (``structured_founders: {source: shortcut}``). None (the default):
        every generation has ``n_per_generation``, as before.
    interference_nu : float, optional
        Crossover interference of the meioses: the gamma-renewal model of shape ``nu``
        (`GenomeMap.with_interference`), set on the genome slot's map. None (the default):
        Haldane's meiosis. Version 5's is 4 (D-0145). Meioses draw from their own random
        stream, so the genealogy is the same either way for a seed; only the genomes differ.
    structured_founders : dict, optional
        Founders from K regions of the map instead of one deme (opt-in; D-0198 to D-0204,
        ``docs/architecture/structured_founders.md``). Keys: ``regions`` (an int K: the map's
        cells split into K contiguous regions of roughly equal population,
        `population.regions.regions_for_structure`; or a region map as
        `population.regions.RegionMap.to_dict`, one region per cell of the map); ``isolates``
        (with an int K: add the two Great Britain isolates, `population.regions.GB_ISOLATES`;
        default False); ``source`` (``"msprime"``, the default: a `founders.RegionalHistory`
        simulated by msprime, `founders.MsprimeFounders`; ``"shortcut"``: generator D, shortcut
        founders, `founders.ShortcutFounders` (nested label panels calibrated to the regional history,
        `founders.shortcut`), with ``founders`` ``independent`` or ``realistic`` (the sites'
        model frequencies, D-0213) and with or without a ``size_curve``; with more than one
        region it needs an explicit ``history`` ``migration`` and ``t_merge``); ``history`` (`founders.RegionalHistory` keywords:
        ``curve``, ``migration``, ``layout``, ``t_merge``; a stepping-stone layout uses the
        region map's adjacency; the curve defaults to the coalescent's or size curve's history,
        which must then be a curve). Each founder comes from a region, in proportion to the
        regions' populations, and is placed on a cell of its region in proportion to the cells'
        sizes (the population's ``deme_map``). Needs a map; source ``msprime`` needs ``founders:
        coalescent``; the
        family's ``coalescent`` keywords other than the history (chromosomes, genetic map, DTWF
        window, library ...) go to the regional history's `founders.Coalescent`. A panmictic
        run-in is refused with more than one region (`founders.check_panmictic_runin`). None
        (the default): one founder deme, as before.
    """

    behavior = 1
    data_fields = ("density",)
    #: The later move changes no genealogy: it can change on a built population.
    post_build_fields = ("later_move",)
    #: The default history of ``founders: coalescent`` (D-0152; provisional).
    coalescent_history = "uk_fitted@1"

    partners: Literal["uk_1970", "ukb_parents"]
    offspring: Literal["uk_1970", "ukb_parents"]
    mpf_scale: float | None = None
    age_assortment: float = 0.9
    mating_revision: int = 1
    birth_years: dict[str, Any]
    generations: int = 10
    twins: dict[str, float] | None = None
    density: str | None = None
    min_size: int = 0
    grid: dict[str, Any] | None = None
    dispersal: dict[str, Any] | None = None
    family_moves: dict[str, Any] | None = None
    dispersal_history: tuple[dict[str, Any], ...] | None = None
    births: Literal["fixed", "adults", "unions"] = "fixed"
    later_move: dict[str, float] | None = None
    founders: Literal["independent", "realistic", "coalescent"] = "independent"
    interference_nu: float | None = None
    coalescent: dict[str, Any] | None = None
    size_curve: dict[str, Any] | None = None
    panmictic_runin: int = 0
    founder_n: int | None = None
    structured_founders: dict[str, Any] | None = None

    @classmethod
    def dataset_refs(cls, values):
        return {**super().dataset_refs(values), **founder_refs(values)}

    def validate(self):
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")
        if self.panmictic_runin < 0 or self.panmictic_runin >= self.generations:
            raise ValueError(
                f"panmictic_runin must lie in [0, generations), got {self.panmictic_runin} "
                f"(generations={self.generations})"
            )
        if self.founder_n is not None and self.founder_n < 2:
            raise ValueError(f"founder_n must be >= 2, got {self.founder_n}")
        if self.interference_nu is not None and not (np.isfinite(self.interference_nu)
                                                     and self.interference_nu > 0):
            raise ValueError(f"interference_nu must be positive, got {self.interference_nu}")
        if isinstance(self.mating_revision, bool) or self.mating_revision not in (1, 2):
            raise ValueError(f"mating_revision must be 1 or 2, got {self.mating_revision!r}")
        if self.mpf_scale is not None:
            if self.partners != "ukb_parents":
                raise ValueError("mpf_scale applies to partners 'ukb_parents' only")
            if self.mpf_scale < 0:
                raise ValueError(f"mpf_scale must be >= 0, got {self.mpf_scale}")
        if self.density is not None and self.grid is not None:
            raise ValueError("give a density grid or a uniform grid, not both")
        has_map = self.density is not None or self.grid is not None
        if not has_map:
            for k in ("dispersal", "family_moves", "dispersal_history", "later_move"):
                if getattr(self, k) is not None:
                    raise ValueError(f"{k} needs a map (density or grid)")
        elif self.dispersal is None:
            raise ValueError("a map needs a dispersal kernel")
        if self.grid is not None and set(self.grid) != {"nx", "ny", "cell", "origin"}:
            raise ValueError("grid must have exactly nx, ny, cell and origin")
        if self.size_curve is not None:
            self._size_curve()
        if self.dispersal_history is not None:
            self._epochs()
        if self.structured_founders is not None:
            self._structured_founders()
        # the parts check themselves
        self.mating()
        self.birth_year_model()
        if self.later_move is not None:
            from ...population.structure import LaterMove

            LaterMove(**self.later_move)

    # the parts --------------------------------------------------------------------------------

    def _size_curve(self) -> dict:
        """``size_curve`` completed and checked: ``{history, ne_over_n, tail, tail_shape}``."""
        from ...founders import histories

        sc = dict(self.size_curve)
        bad = set(sc) - {"history", "ne_over_n", "tail", "tail_shape"}
        if bad:
            raise ValueError(f"size_curve: unknown keys {sorted(bad)} (history, ne_over_n, tail, "
                             "tail_shape)")
        if "history" not in sc or "ne_over_n" not in sc:
            raise ValueError("size_curve needs history and ne_over_n")
        h = histories.history(sc["history"])
        if h.handoff != "curve":
            raise ValueError(f"size_curve: history {h.name} is not a curve history "
                             "(handoff='curve')")
        if not float(sc["ne_over_n"]) > 0:
            raise ValueError("size_curve: ne_over_n must be > 0")
        sc.setdefault("tail", 0)
        sc.setdefault("tail_shape", None)
        if not 0 <= int(sc["tail"]) <= self.generations:
            raise ValueError(f"size_curve: tail must lie in 0..generations ({self.generations})")
        if sc["tail_shape"] not in (None, "ew_births"):
            raise ValueError("size_curve: tail_shape must be 'ew_births' or None")
        shortcut = (self.structured_founders is not None
                    and (self.structured_founders.get("source") or "msprime") == "shortcut")
        if self.founders != "coalescent" and not shortcut:
            raise ValueError("size_curve needs founders: coalescent (the founders are the "
                             "curve's census at the hand-off), or structured_founders with "
                             "source 'shortcut'")
        model = (self.coalescent or {}).get("model")
        if model is not None and model != sc["history"]:
            raise ValueError(f"size_curve's history {sc['history']} and the coalescent history "
                             f"{model} must be the same curve")
        return sc

    def _epochs(self) -> list[tuple[int, dict, dict | None]]:
        """Every epoch of mobility, oldest first, as ``(generations, dispersal, family_moves)``;
        the last is the profile's own ``dispersal`` and ``family_moves``."""
        from ...population.structure import Dispersal

        out = []
        for i, ep in enumerate(self.dispersal_history or ()):
            bad = set(ep) - {"generations", "dispersal", "family_moves"}
            if bad:
                raise ValueError(f"dispersal_history[{i}]: unknown keys {sorted(bad)} "
                                 "(generations, dispersal, family_moves)")
            if "generations" not in ep or "dispersal" not in ep:
                raise ValueError(f"dispersal_history[{i}] needs generations and dispersal")
            g = ep["generations"]
            if isinstance(g, bool) or int(g) != g or int(g) < 1:
                raise ValueError(f"dispersal_history[{i}]: generations must be an integer >= 1, "
                                 f"got {g!r}")
            fm = ep.get("family_moves", self.family_moves)
            Dispersal(**ep["dispersal"])
            if fm is not None:
                Dispersal(**fm)
            out.append((int(g), dict(ep["dispersal"]), None if fm is None else dict(fm)))
        rest = int(self.generations) - sum(e[0] for e in out)
        if rest < 1:
            raise ValueError(f"dispersal_history covers {self.generations - rest} generations; it "
                             f"must leave at least one of the {self.generations} to the recent "
                             "epoch (dispersal, family_moves)")
        out.append((rest, dict(self.dispersal), None if self.family_moves is None
                    else dict(self.family_moves)))
        return out

    def _structured_founders(self) -> dict:
        """``structured_founders`` completed and checked: ``{regions, isolates, source,
        history}`` (see the parameter)."""
        sf = dict(self.structured_founders)
        bad = set(sf) - {"regions", "isolates", "source", "history"}
        if bad:
            raise ValueError(f"structured_founders: unknown keys {sorted(bad)} (regions, "
                             "isolates, source, history)")
        if "regions" not in sf:
            raise ValueError("structured_founders needs regions (an int K or a region map)")
        reg = sf["regions"]
        if isinstance(reg, Mapping):
            from ...population.regions import RegionMap

            RegionMap.from_dict(reg)
            if sf.get("isolates"):
                raise ValueError("structured_founders: isolates go with an int number of "
                                 "regions; a region map carries its own")
        elif isinstance(reg, bool) or not isinstance(reg, (int, np.integer)) or int(reg) < 1:
            raise ValueError(f"structured_founders: regions must be an int >= 1 or a region "
                             f"map, got {reg!r}")
        sf["isolates"] = bool(sf.get("isolates", False))
        sf.setdefault("source", "msprime")
        if sf["source"] not in ("msprime", "shortcut"):
            raise ValueError(f"structured_founders: source must be 'msprime' or 'shortcut', got "
                             f"{sf['source']!r}")
        hist = dict(sf.get("history") or {})
        badh = set(hist) - {"curve", "migration", "layout", "t_merge"}
        if badh:
            raise ValueError(f"structured_founders.history: unknown keys {sorted(badh)} (curve, "
                             "migration, layout, t_merge)")
        sf["history"] = hist
        if sf["source"] == "shortcut":
            # the shortcut's labels are calibrated to the regional history, so its migration
            # and merge time are model choices: never fall back to RegionalHistory's defaults
            if isinstance(reg, Mapping):
                from ...population.regions import RegionMap

                k = RegionMap.from_dict(reg).k
            else:
                k = int(reg) + (2 if sf["isolates"] else 0)
            missing = [key for key in ("migration", "t_merge") if key not in hist]
            if k > 1 and missing:
                raise ValueError("structured_founders with source 'shortcut' needs an explicit "
                                 f"regional history: set history {' and '.join(missing)} (the "
                                 "backward migration rate m and the merge time T in generations); "
                                 "RegionalHistory's defaults are placeholders, not calibrated")
        if self.density is None and self.grid is None:
            raise ValueError("structured_founders needs a map (density or grid)")
        if sf["source"] == "msprime" and self.founders != "coalescent":
            raise ValueError("structured_founders with source 'msprime' needs founders: "
                             "coalescent")
        return sf

    def region_map(self, n_per_generation: int, data: Mapping | None = None):
        """The `population.regions.RegionMap` of ``structured_founders`` over the map's cells at
        ``n_per_generation`` (its cells are the map structure's demes), or None without it."""
        if self.structured_founders is None:
            return None
        from ...population.regions import RegionMap, regions_for_structure

        sf = self._structured_founders()
        S = self.structure(n_per_generation, data)
        reg = sf["regions"]
        if isinstance(reg, Mapping):
            rm = RegionMap.from_dict(reg)
            if rm.n_cells != len(S.sizes):
                raise ValueError(f"structured_founders: the region map has {rm.n_cells} cells, "
                                 f"the map {len(S.sizes)}")
            return rm
        return regions_for_structure(S, int(reg), gb_isolates=sf["isolates"])

    def founder_source(self, n_founders: int, n_per_generation: int,
                       coalescent: Mapping[str, Any] | None = None,
                       data: Mapping | None = None):
        """``(source, region_map)`` of ``structured_founders`` for ``n_founders`` founders: a
        `founders.FounderSource` (`MsprimeFounders` or `ShortcutFounders`) and the region map.
        ``coalescent`` is the completed ``coalescent`` parameter (the profile fills it at
        build); its history and run-in are replaced by the regional history's."""
        from ...founders import histories
        from ...founders.regional import RegionalHistory, region_weights
        from ...founders.source import MsprimeFounders, ShortcutFounders

        sf = self._structured_founders()
        rm = self.region_map(n_per_generation, data)
        sizes = np.asarray(self.structure(n_per_generation, data).sizes, dtype=np.float64)
        co = dict(coalescent or {})
        hist = dict(sf["history"])
        model = co.pop("model", None)
        if sf["source"] == "shortcut":
            # generator D: the founders' alleles take the sites' model frequencies from the
            # profile's founder model (D-0213); the labels are calibrated to the history
            if self.founders == "coalescent":
                raise ValueError("structured_founders with source 'shortcut' draws its own "
                                 "founders: give founders 'independent' or 'realistic' (the "
                                 "sites' model frequencies), not 'coalescent'")
            if "curve" not in hist and histories.is_named(model) and \
                    histories.history(model).handoff == "curve":
                hist["curve"] = model
            from ._founders import founder_spec

            base = founder_spec(self.founders, int(n_founders))
            h = RegionalHistory.from_region_map(rm, sizes, **hist)
            return ShortcutFounders(n_founders=int(n_founders), weights=region_weights(rm, sizes),
                                    names=rm.names, history=h, runin=float(self.generations),
                                    base=base), rm
        if co.get("demography") is not None:
            raise ValueError("structured_founders: the regional history replaces the coalescent "
                             "demography; leave coalescent demography unset")
        model_curve = (model if histories.is_named(model)
                       and histories.history(model).handoff == "curve" else None)
        if "curve" in hist:
            if model_curve is not None and model_curve != hist["curve"]:
                raise ValueError(f"structured_founders: history curve {hist['curve']} and the "
                                 f"coalescent history {model_curve} must be the same curve")
        elif model_curve is not None:
            hist["curve"] = model_curve
        else:
            raise ValueError(f"structured_founders: the coalescent history {model} is not a size "
                             "curve; set structured_founders.history.curve (e.g. uk_fitted@2)")
        for k in ("deme", "runin", "handoff_ratio", "handoff_size", "handoff_curve", "samples",
                  "demography"):
            co.pop(k, None)
        if "dtwf_window" in co:
            w = co.pop("dtwf_window")
            if co.get("recent_model") is not None:
                raise ValueError("give coalescent dtwf_window or recent_model, not both")
            co["recent_model"] = (None if w is None or (not isinstance(w, str) and float(w) == 0.0)
                                  else ("dtwf", w))
        h = RegionalHistory.from_region_map(rm, sizes, **hist)
        return MsprimeFounders(history=h, n_founders=int(n_founders),
                               runin=float(self.generations), coalescent=co), rm

    def runin_sizes(self, n_per_generation: int) -> tuple[int, dict[int, int]] | None:
        """``(founders, {generation: size})`` of ``size_curve`` at ``n_per_generation``, or
        None without a size curve."""
        if self.size_curve is None:
            return None
        from ...founders import histories

        sc = self._size_curve()
        R = int(self.generations)
        n0 = histories.handoff_founders(sc["history"], R, handoff_ratio=float(sc["ne_over_n"]))
        table = histories.runin_census(sc["history"], R, n_per_generation=int(n_per_generation),
                                       handoff_ratio=float(sc["ne_over_n"]),
                                       tail=int(sc["tail"]), tail_shape=sc["tail_shape"])
        return int(n0), table

    def generation_sizes(self, n_per_generation: int) -> dict[int, int] | None:
        """Target sizes keyed from the latest generation (0; the founders are ``-generations``)
        under ``size_curve`` (`runin_sizes`), or None without one. ``n_per_generation`` is the
        latest generation's size; the tail scales with it, the curve above the tail does not."""
        sizes = self.runin_sizes(int(n_per_generation))
        if sizes is None:
            return None
        R = int(self.generations)
        out = {g - R: int(n) for g, n in sizes[1].items()}
        out[-R] = int(sizes[0])
        return dict(sorted(out.items(), reverse=True))

    def mating(self):
        """The `Mating` (partner and offspring numbers, age matching, twins)."""
        from ...mating import Assortment, Mating, Offspring, Partners, Twins
        from ...mating.presets import (UKB_PARENTS_MPF_SCALE, derive_ukb_parents_offspring_pmf,
                                       offspring_preset, ukb_parents_q)

        rev = int(self.mating_revision)
        assortment = Assortment(r=self.age_assortment, on="age")
        twins = None if not self.twins else Twins(**self.twins)
        if self.partners == "ukb_parents" and self.mpf_scale is not None \
                and self.mpf_scale != UKB_PARENTS_MPF_SCALE:
            if self.offspring != "ukb_parents":
                raise ValueError("mpf_scale derives the offspring pmf of 'ukb_parents'; "
                                 "offspring must be 'ukb_parents' too")
            q = ukb_parents_q(self.mpf_scale)
            return Mating(partners=Partners(q=q),
                          offspring=Offspring.pmf(derive_ukb_parents_offspring_pmf(
                              q, revision=rev)),
                          assortment=assortment, twins=twins, revision=rev)
        return Mating(partners=Partners.preset(self.partners),
                      offspring=Offspring.pmf(offspring_preset(self.offspring, rev)),
                      assortment=assortment, twins=twins, revision=rev)

    def birth_year_model(self):
        """The `BirthYearModel` (drawn during the run)."""
        from ...population import BirthYearModel

        return BirthYearModel(**self.birth_years)

    def structure(self, n_per_generation: int, data: Mapping | None = None):
        """The map (`Structure.map`) at ``n_per_generation`` offspring per generation, or None
        without a map."""
        from ...population.structure import Dispersal, LaterMove, Structure

        if self.density is None and self.grid is None:
            return None
        d = Dispersal(**self.dispersal)
        fm = None if self.family_moves is None else Dispersal(**self.family_moves)
        lm = None if self.later_move is None else LaterMove(**self.later_move)
        if self.density is not None:
            if data and "density" in data:
                g = data["density"].load()
            else:
                from ...population.maps import population_grid

                g = population_grid(self.density)
            sizes = g.sizes(int(n_per_generation), int(self.min_size))
            return Structure.map(g.nx, g.ny, sizes.tolist(), g.cell, d, origin=g.origin,
                                 births=self.births, family_moves=fm, drop_empty=True,
                                 later_move=lm)
        m = self.grid
        return Structure.map(m["nx"], m["ny"], float(n_per_generation), m["cell"], d,
                             origin=tuple(m["origin"]), births=self.births, family_moves=fm,
                             later_move=lm)

    def structures(self, n_per_generation: int, data: Mapping | None = None):
        """``[(generations, Structure), ...]``, one per epoch of ``dispersal_history``, oldest
        first, covering the run; the last is `structure`. The structures differ only in their
        ``dispersal`` and ``family_moves``. None without a map."""
        from ...population.structure import Dispersal

        S = self.structure(n_per_generation, data)
        if S is None:
            return None
        out = []
        for g, d, fm in self._epochs()[:-1]:
            out.append((g, S.replace(dispersal=Dispersal(**d),
                                     family_moves=None if fm is None else Dispersal(**fm))))
        out.append((self._epochs()[-1][0], S))
        return out

    # the family's interface -------------------------------------------------------------------

    def apply_post_build(self, pop) -> None:
        """Set the later move on a built population (the structure in force, which
        `Population.positions` reads at ``"residence"``)."""
        from ...population.structure import LaterMove

        if pop.structure is None:
            if self.later_move is not None:
                raise ValueError("a later move needs a population with a map")
            return
        lm = None if self.later_move is None else LaterMove(**self.later_move)
        pop.structure = pop.structure.replace(later_move=lm)

    def build(self, n_per_generation, slots, data) -> dict:
        genome = slots.get("genome")
        if genome is not None and not isinstance(genome, Mapping):
            genome = genome.to_dict()
        if genome is not None and self.interference_nu is not None:
            given = genome.get("interference_nu")
            if given is not None and float(given) != float(self.interference_nu):
                raise ValueError(f"the genome slot sets interference_nu = {given}, the profile "
                                 f"{self.interference_nu}; change the profile's parameter "
                                 "interference_nu instead")
            genome = {**genome, "interference_nu": float(self.interference_nu)}
        traits = slots.get("traits")
        if traits is not None and not isinstance(traits, Mapping):
            traits = traits.to_dict()
        check_genome_slot(self.founders, genome)
        sizes = self.runin_sizes(int(n_per_generation))
        if sizes is not None and self.founder_n is not None:
            raise ValueError("give founder_n or size_curve, not both: the size curve sets the "
                             "founders (the census at the hand-off)")
        if sizes is not None:
            n_founders = int(sizes[0])
        elif self.founder_n is not None:
            n_founders = int(self.founder_n)
        else:
            n_founders = int(n_per_generation)
        co = self.coalescent
        if sizes is not None:
            co = {**(co or {}), "model": self.size_curve["history"]}
        # founder_n alone needs a resize to n_per_generation after the founders; a size curve
        # sizes every generation itself (target_sizes)
        resize = sizes is None and n_founders != int(n_per_generation)
        # the epochs of mobility, oldest first, covering every generation (one without a
        # dispersal history; None without a map); a panmictic run-in takes the first generations
        # of the oldest epochs, and an epoch it covers entirely is dropped
        eps = self.structures(n_per_generation, data)
        P = int(self.panmictic_runin)
        founders_d = founder_deme = None          # structured founders (opt-in)
        if self.structured_founders is not None:
            from ...founders.regional import check_panmictic_runin

            src, rm = self.founder_source(n_founders, n_per_generation, co, data)
            check_panmictic_runin(src, P)
            founders_d = src.spec.to_dict()
            # every epoch has the same cells and sizes; only the kernels change
            founder_deme = src.deme_map(rm, eps[0][1].sizes).tolist()
        if eps is not None and P > 0:
            left, trimmed = P, []
            for g, S_ep in eps:
                cut = min(g, left)
                left -= cut
                if g - cut > 0:
                    trimmed.append((g - cut, S_ep))
            eps = trimmed
        if P > 0:
            from ...mating import Mating
            from ...population.structure import Structure

            n_geo = int(self.generations) - P
            phase2: dict[str, Any] = {
                "generations": n_geo if eps is None else eps[0][0],
                "mating": self.mating().to_dict(),
            }
            if eps is not None:
                phase2["structure"] = eps[0][1].to_dict()
                phase2["deme_map"] = (founder_deme_map(eps[0][1]) if founder_deme is None
                                      else founder_deme)
            elif resize:
                phase2["structure"] = Structure(sizes=(int(n_per_generation),)).to_dict()
            spec = {
                "genome": genome,
                "founders": (founder_spec(self.founders, n_founders, co) if founders_d is None
                             else founders_d),
                "mating": Mating().to_dict(),
                "birth_years": self.birth_year_model().to_dict(),
                "schedule": [{"generations": P}, phase2],
            }
            if resize and eps is None:
                spec["structure"] = Structure(sizes=(n_founders,)).to_dict()
        else:
            spec = {
                "genome": genome,
                "founders": (founder_spec(self.founders, n_founders, co) if founders_d is None
                             else founders_d),
                "mating": self.mating().to_dict(),
                "birth_years": self.birth_year_model().to_dict(),
                "schedule": [{"generations": int(self.generations) if eps is None
                              else eps[0][0]}],
            }
            if eps is not None:
                # the first epoch's structure is the population's
                spec["structure"] = eps[0][1].to_dict()
                spec["deme_map"] = (founder_deme_map(eps[0][1]) if founder_deme is None
                                    else founder_deme)
            elif resize:
                from ...population.structure import Structure

                spec["structure"] = Structure(sizes=(int(n_per_generation),)).to_dict()
        if eps is not None:
            # each later epoch is a phase that changes only the structure's kernels
            spec["schedule"] += [{"generations": g, "structure": S_ep.to_dict()}
                                 for g, S_ep in eps[1:]]
        if sizes is not None:
            spec["target_sizes"] = {"sizes": {str(g): int(n) for g, n in sizes[1].items()}}
        if traits is not None:
            spec["traits"] = traits
        for k in ("storage", "storage_options", "keep_genotypes"):
            if slots.get(k) is not None:
                spec[k] = slots[k]
        return spec

    def slot_aspect(self, slot, aspect, value):
        if (slot, aspect) != ("genome", "map_length"):
            raise NotImplementedError(f"slot aspect {slot}.{aspect}")
        from ...genome.map import GenomeMap

        if not isinstance(value, GenomeMap) and dict(value).get("kind") == "sites":
            return None                 # a site selection: the founders make the map
        g = value if isinstance(value, GenomeMap) else GenomeMap.from_dict(dict(value))
        return round(float(g.morgans), 6)


class UKBCenters(AscertainmentFamily, kind="ukb_centers"):
    """Recruitment by distance to UK Biobank's assessment centers. Compiles to the stages

    * ``eligible``: born in ``birth_window``;
    * ``reach`` (a filter): living (`Population.positions` at ``at``, by default
      ``"residence"``: after the population's later move) within ``reach_km`` of the nearest of
      ``centers`` (the ``center`` and ``center_distance`` variables);
    * ``base``: taking part, at the marginal rate ``fraction`` of those reached (``log`` link),
      with ``match`` terms that give the participants the shares by center
      (``center_participants``, counts), the birth-year quantiles (``year_quantiles``) and the
      female share (``female_share``), and a shared effect by nuclear family and center
      (``family_sd``);
    * ``relatives``: referral (``noisy_or``) of parents and children
      (``enrich_parent_offspring``), full siblings (``enrich_siblings``) and twins
      (``enrich_twins``, on top of being full siblings) of a participant, among those reached;
    * ``mates``: referral of the mates of a participant (``enrich_mates``), among those reached.

    The knobs are fields, so `calibration.calibrate_design` fits them (on the family instance).
    """

    behavior = 1

    birth_window: tuple[int, int] = (1937, 1970)
    reach_km: float
    centers: dict[str, tuple[float, float]]
    at: Literal["home", "birth", "residence"] = "residence"
    center_participants: dict[str, int] | None = None
    year_quantiles: tuple[float, ...] | None = None
    female_share: float | None = None
    fraction: float
    family_sd: float = 0.0
    enrich_siblings: float = 0.0
    enrich_parent_offspring: float = 0.0
    enrich_twins: float = 0.0
    enrich_mates: float = 0.0

    def validate(self) -> None:
        if not self.centers:
            raise ValueError("centers must name at least one center")
        if self.center_participants is not None:
            if set(self.center_participants) - set(self.centers):
                raise ValueError("center_participants names centers not in centers")
            if any(v < 0 for v in self.center_participants.values()) or \
                    sum(self.center_participants.values()) <= 0:
                raise ValueError("center_participants must be counts >= 0 with a positive total")
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")
        for k in ("enrich_siblings", "enrich_parent_offspring", "enrich_twins", "enrich_mates"):
            if not 0.0 <= getattr(self, k) <= 1.0:
                raise ValueError(f"{k} must be in [0, 1], got {getattr(self, k)}")
        if self.family_sd < 0:
            raise ValueError(f"family_sd must be >= 0, got {self.family_sd}")
        if self.reach_km <= 0:
            raise ValueError(f"reach_km must be > 0, got {self.reach_km}")
        if self.female_share is not None and not 0.0 < self.female_share < 1.0:
            raise ValueError(f"female_share must be in (0, 1), got {self.female_share}")

    @property
    def center_shares(self) -> dict[str, float] | None:
        """Participants per center as shares (None when not matched)."""
        if not self.center_participants:
            return None
        tot = sum(self.center_participants.values())
        return {k: v / tot for k, v in self.center_participants.items()}

    @property
    def places(self):
        """The centers as `Places` (``center`` and ``center_distance``)."""
        from ...cohort.ascertainment import Places

        return Places(points={k: tuple(v) for k, v in self.centers.items()}, at=self.at)

    def to_ascertainment(self, facts=None, data=None):
        from ...cohort.ascertainment import (Ascertainment, AtRisk, Base, Match, RelativesIn,
                                             Shared, Stage)

        names = list(self.centers)
        terms = []
        shares = self.center_shares
        if shares:
            terms.append(Match(on="center", table={str(names.index(k)): float(v)
                                                   for k, v in shares.items()}))
        if self.year_quantiles is not None:
            terms.append(Match(on="birth_year", quantiles=self.year_quantiles))
        if self.female_share is not None:
            terms.append(Match(on="sex", table={"female": self.female_share,
                                                "male": 1.0 - self.female_share}))
        shared = (() if self.family_sd <= 0 else
                  (Shared(by=("nuclear_family", "center"), sd=float(self.family_sd)),))
        stages = [
            Stage(name="eligible", at_risk=AtRisk(birth_year=self.birth_window)),
            Stage(name="reach", at_risk=AtRisk(stage="eligible", attribute={
                "center_distance": (None, float(self.reach_km))})),
            Stage(name="base", at_risk=AtRisk(stage="reach"), link="log",
                  base=Base(rate=self.fraction), terms=tuple(terms), shared=shared),
            Stage(name="relatives", link="noisy_or",
                  at_risk=AtRisk(stage="reach", relative_of="base",
                                 relations=("parent_offspring", "full_siblings", "twins")),
                  terms=(RelativesIn(relation="parent_offspring",
                                     prob=self.enrich_parent_offspring),
                         RelativesIn(relation="full_siblings", prob=self.enrich_siblings),
                         RelativesIn(relation="twins", prob=self.enrich_twins))),
            Stage(name="mates", link="noisy_or",
                  at_risk=AtRisk(stage="reach", relative_of=("base", "relatives"),
                                 relations="mates"),
                  terms=(RelativesIn(relation="mates", prob=self.enrich_mates),)),
        ]
        return Ascertainment(name="ukb_like", stages=tuple(stages),
                             sample=("base", "relatives", "mates"),
                             places={"center": self.places})

    def centers_of(self, pop, idx):
        """(center code, distance to it) of the individuals ``idx``: the nearest center to where
        each lives (at ``at``)."""
        pl = self.places
        return pl.nearest(pop.positions(np.asarray(idx, dtype=np.int64), at=pl.at))
