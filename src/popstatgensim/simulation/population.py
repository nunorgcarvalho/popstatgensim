"""The `Population` orchestrator (design section 9).

A `Population` owns one simulation: the genetic map, the founders, the genome store, the
individual and union tables, the trait values, the realized trait architecture and the named
random streams. Construction makes generation 0 from the founders and evaluates the traits on
it; each `Population.run` step then makes one generation, in this order:

1. **migration and mating** read the adults' current trait values
   (`mating.MatingContext.from_tables`, then `Mating.pair`);
2. **meiosis**: ``genome.add_generation(mother, father, ...)`` draws the transmission records;
3. **tables**: the unions and offspring are appended (`MatingResult.append_to`), and the
   offspring's coordinate and ancestry attributes are filled;
4. **traits**: every trait is evaluated on the new generation;
5. **recorders** (user callables) run and their results go to the log.

With ``birth_years=`` (opt-in, default off) the population also draws birth years as it goes:
the founders' at construction, and each new generation's in step 3 from its parents'
(`population.ages`, ``method="forward"``), stored as the individual attribute ``"birth_year"``.
Mating then reads the adults' age as the named source ``"age"`` (`MatingContext.values_of`), so
``Assortment(r, on="age")`` (or ``on={"edu": 1.0, "age": 1.0}``) matches partners by age.

Random streams
--------------
Every draw comes from a named stream of ``pop.streams`` (`core.Streams`), so a stream's values
do not depend on anything else drawn: changing the trait model leaves the founders, the
pedigree (unless traits drive mating) and the genomes unchanged.

=================================== ===========================================================
stream                              draws
=================================== ===========================================================
``("founders")``                    the founders (`FounderSpec.generate`)
``("founders", key)``               the founders under ``founder_draw=key`` (`redraw_founders`)
``("sex", 0, deme)``                founders' sexes: exactly half male per founder deme
``("migration", g)``                each adult's mating deme (`Structure.migrate`)
``("deme_map", g)``                 random re-assignment of demes when ``deme_map`` splits
``("mating", g, deme)``             pairing and offspring numbers (`Mating.pair`)
``("sex", g, deme)``                offspring sexes
``("meiosis", g)``                  transmission records of generation ``g``
``("mutation", g)``                 de novo mutations of generation ``g`` (rate > 0 only)
``("birth_years:run", g, round)``   birth years drawn during the run (``birth_years=`` only)
``"effects:<t.c>"``, ``"noise:<t.c>"``, ...  the trait engine's per-component streams (see
                                    `traits.engine`); an added trait's effects with ``draw_key=k``
                                    use ``("effects:<t.c>", k)``
=================================== ===========================================================

``g`` is always the index of the generation being made.

Structure and deme numbering
----------------------------
Without a `Structure`, founders in several demes keep them: the population infers a structure
with the founders' deme counts as sizes, no migration, the founders' deme names and, when every
founder deme has ``x``/``y`` coordinates, those coordinates (recorded in
``log[0]["inferred_structure"]``; admixed founders are a deme like any other). Founders in one
deme without a structure make one deme whose size is kept constant. With a structure, each deme
produces exactly ``sizes[k]`` children per generation; to pool structured founders into one deme,
pass ``structure=Structure.panmictic(n), deme_map=0``.

The structure (and the mating model) may be replaced at any `run`; the replacement stays in
force for later runs. Adults' birth demes are carried onto the new structure's demes **by
index** when the two have the same number of demes and, where both carry deme names (founders
always do; a structure does when it has ``names``, as every preset has), the same names in the
same order; a mismatch of names is an error that shows both lists, unless ``deme_map`` is given.
When the numbers differ (and also at
construction, when the founders have a different number of demes than the structure, e.g.
`founders.Structured` with admixture, whose admixed founders form an extra last deme) an explicit
``deme_map`` is required:

- an int array of length ``D_old``: old deme ``k`` goes to new deme ``deme_map[k]`` (merges,
  renumbering, or embedding into a larger structure);
- an int: every adult goes to that deme;
- a float array ``(D_old, D_new)`` with rows summing to 1: each adult of old deme ``k`` goes to
  new deme ``l`` with probability ``deme_map[k, l]``, independently (splits; stream
  ``("deme_map", g)``).

The map applies to the adults of the first generation made under the new structure; their
children are born in the new numbering. Deme-indexed state follows the index: a persistent
``Group(by="deme")`` effect drawn for deme ``k`` applies to whoever is born in deme ``k`` under
any structure, and ``Field(on="deme")`` reads the coordinates of the structure in force when a
generation was born (the field itself is a fixed function of position).

Storage and genotype retention
------------------------------
``storage="auto"`` keeps a `MosaicStore` for a linked map and a `DenseStore` for an unlinked one
(``"mosaic"`` or ``"dense"`` force one; ``storage_options`` go to the store). ``keep_genotypes``
says how many generations' genotypes are kept: ``None`` is the store's default (a mosaic store
keeps everything; a dense store the latest 2 generations), an int keeps the latest that many,
``"all"`` keeps everything. A mosaic store keeps every transmission record, so every generation
stays decodable whatever the setting; there an int sets how many recent generations' composed
mosaics stay cached (``mosaic_cache``), a memory/speed trade-off. Operations that need dropped
genotypes (a cohort's genotypes, ``Cohort.with_parents``, `add_trait`, ``truth(current_freq=True)``)
raise or log a message that names ``keep_genotypes``.

On a linked map whose adjacent sites are effectively unlinked (mean adjacent recombination
fraction at least 0.4, e.g. sites Morgans apart), the mosaic store works at site resolution:
genotypes are the same, memory is like a dense genome's, and IBD boundaries lie midway between
sites (`genome.MosaicStore`, ``storage_options={"resolution": ...}`` to force either).

Skipping modules
----------------
``skip=`` names modules the population does not run, for runs that need only part of the joint
model (for example many pedigrees inside an optimizer). The modules are:

=========== ==================================================================================
module      what skipping it leaves out
=========== ==================================================================================
``genome``  founder alleles, the genome store, meiosis and mutation: ``pop.genome`` is None,
            the founders have no sites (`founders.NoAlleles`) and any read of genotypes raises
            `MissingDataError`. Implies ``traits`` (traits are read from genomes).
``traits``  realizing and evaluating the trait architecture: ``pop.values`` holds no traits and
            `add_trait` and `truth` raise. Mating that reads a trait then raises.
=========== ==================================================================================

``skip=PEDIGREE_ONLY`` (``("genome", "traits")``, also spelled ``skip="pedigree_only"``) runs
the pedigree alone: migration, mating, twins, sexes, birth years, places and moves, and the
pedigree with its kinship (``pop.pedigree``). Skipping draws nothing in place of a skipped
module, and the skipped modules' streams are separate from the pedigree's, so with the same seed
the pedigree (parents, unions, sexes, demes, birth years, places) is exactly that of the full
run whenever mating does not read trait values. ``pop.skip`` is the resolved set; `spec`
records it.

De novo mutation
----------------
``mutation_rate=nu`` (default 0) flips each transmitted allele with probability ``nu``
independently (the psgw Gamete formation box, ``G' = (1 - D) G + D (1 - G)``,
``D ~ Bernoulli(nu)``); ``nu`` may be one rate per site. The flips are drawn in step 2 from the
stream ``("mutation", g)`` (`genome.mutation.draw_mutations`, cost proportional to the number of
mutations) and stored with the generation's records. At rate 0 nothing is drawn or stored and
the population is exactly that of a simulator without mutation. Mutations change alleles only:
founder origins and IBD are by descent from the founders, as before (a mutated site stays IBD
with the founder segment it descends from). ``p0`` stays the founder model's latent frequency
(D-0099), so under mutation it is the generation-0 expectation, not the current one (the
expected frequency moves toward 1/2 as ``1/2 + (p0 - 1/2)(1 - 2 nu)^t``); causal sites chosen
among founder-polymorphic sites (D-0102) are chosen from the founders, so a site monomorphic in
the founders stays out of them even if a mutation makes it polymorphic later. A mosaic store
carries the flips with its founder segments at tick resolution, so with mutation an ``"auto"``
resolution is tick resolution (genotypes are the same at either resolution); a store forced to
site resolution does not take mutations.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from ..core.errors import MissingDataError, SpecError
from ..core.rng import Streams
from ..founders.base import Founders, FounderSpec
from ..genome.map import GenomeMap
from ..genome.mutation import draw_mutations, mutation_rate as _mutation_rate, rate_is_zero
from ..genome.store import make_store
from ..mating.context import MatingContext
from ..mating.model import Mating, _half_male, as_mating
from ..mating.yearly.model import YearlyMating
from ..population.individuals import Individuals, Unions
from ..population.structure import Structure
from ..traits.architecture import Architecture, Correlation, Trait
from ..traits.components.genetic import GeneticComponent
from ..traits.values import TraitValues

__all__ = ["Population", "MODULES", "PEDIGREE_ONLY"]

#: Modules a population can skip (``Population(skip=...)``), each with the modules that need it.
MODULES = {"genome": ("traits",), "traits": ()}
#: ``skip=`` for a pedigree-only run.
PEDIGREE_ONLY = ("genome", "traits")


def resolve_skip(skip) -> frozenset:
    """The set of skipped modules from ``skip=``: None, a module name, ``"pedigree_only"``, or
    an iterable of names; a skipped module also skips the modules that need it (`MODULES`)."""
    if skip is None:
        return frozenset()
    if isinstance(skip, str):
        skip = (skip,)
    names = []
    for x in skip:
        names += list(PEDIGREE_ONLY) if str(x) == "pedigree_only" else [str(x)]
    bad = sorted(set(names) - set(MODULES))
    if bad:
        raise ValueError(f"skip names unknown modules {bad}; the modules are "
                         f"{', '.join(MODULES)} (or 'pedigree_only')")
    out = set(names)
    for m in names:
        out.update(MODULES[m])
    return frozenset(out)

log = logging.getLogger(__name__)

_ANCESTRY = "ancestry_"


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _as_spec(x, cls, what: str):
    if x is None or isinstance(x, cls):
        return x
    if isinstance(x, Mapping):
        return cls.from_dict(x)
    raise TypeError(f"{what} must be a {cls.__name__} (or a dict for one), got {type(x).__name__}")


def _mz_clones(res) -> np.ndarray | None:
    """``clone=`` for the genome store: each identical twin after the first takes its co-twin's
    gametes (None when the generation has no identical twins)."""
    if res.co_twin is None:
        return None
    co = np.asarray(res.co_twin, dtype=np.int64)
    second = (np.asarray(res.twin_mz) == 1) & (co < np.arange(co.size))
    if not second.any():
        return None
    return np.where(second, co, -1)


def _move_families(S, res, ctx, rng):
    """Children's birth demes under ``S.family_moves`` (`Structure.move_families`), and each
    adult's home: the deme of the last birth of its last union with children (in union order),
    else its mating deme."""
    import dataclasses

    deme = S.move_families(res.union, res.deme, res.co_twin, rng)
    home = np.asarray(ctx.mating_deme, dtype=np.int32).copy()
    if deme.size:
        ind = np.asarray(ctx.individuals, dtype=np.int64)
        srt = np.argsort(ind, kind="stable")
        last = np.full(res.n_unions, -1, np.int64)     # last child of each union
        np.maximum.at(last, np.asarray(res.union, dtype=np.int64), np.arange(res.union.size))
        has = np.flatnonzero(last >= 0)
        d = deme[last[has]]
        for parent in (res.union_mother, res.union_father):
            p = srt[np.searchsorted(ind, np.asarray(parent)[has], sorter=srt)]
            # an adult's last union with children (unions are in order) sets its home
            rp = p[::-1]
            _, first = np.unique(rp, return_index=True)
            home[rp[first]] = d[::-1][first]
    return dataclasses.replace(res, deme=deme), home


def _mating_reads_traits(mating, non_trait_sources: frozenset[str]) -> bool:
    """Whether ``mating`` reads any trait value from ``TraitValues``."""
    if type(mating) is not Mating:
        fn = getattr(mating, "reads_traits", None)
        return True if fn is None else bool(fn(non_trait_sources))
    a = mating.assortment
    if a is not None:
        for src in (a.female_source, a.male_source):
            if src is not None:
                for key in src:
                    if key not in non_trait_sources:
                        return True
    fert = mating.offspring.fertility
    if fert is not None:
        src_key, _ = fert
        if src_key not in non_trait_sources:
            return True
    return False


def _arch_has_transmission(spec: Architecture) -> bool:
    """Whether any component reads parents' stored trait values across generations."""
    return any("parental_value" in c.tags().reads for t in spec.traits for c in t.components)


def _arch_freeze_keys(spec: Architecture) -> list[tuple[str, str]]:
    """``(label, key)`` pairs of parameters frozen on the first valid generation evaluated."""
    from ..traits.components.base import LIABILITY
    from ..traits.components.environmental import Group
    from ..traits.components.relational import Covariate, Interaction

    out: list[tuple[str, str]] = []
    for t in spec.traits:
        for c in t.components:
            label = f"{t.name}.{c.name}"
            if isinstance(c, Group) and c.corr_with is not None:
                out.append((label, "loading"))
            elif isinstance(c, Covariate) and c.standardize:
                out.append((label, "standardization"))
            elif isinstance(c, Interaction):
                out.append((label, "standardization"))
        if t.link is not None:
            out.append((f"{t.name}.{LIABILITY}", "threshold"))
    return out


def _show_names(names, limit: int = 12) -> str:
    names = list(names)
    shown = ", ".join(map(str, names[:limit]))
    return f"[{shown}{', ...' if len(names) > limit else ''}] ({len(names)})"


class _DemeMap:
    """A normalized ``deme_map``: ``index`` (D_old,) int or ``prob`` (D_old, D_new) float."""

    def __init__(self, deme_map, d_old: int, d_new: int) -> None:
        self.raw = deme_map
        self.index = self.prob = None
        a = np.asarray(deme_map)
        if a.ndim == 0:
            if a.dtype.kind not in "iu":
                raise ValueError(f"a scalar deme_map must be an int deme index, got {deme_map!r}")
            a = np.full(d_old, int(a), dtype=np.int64)
        if a.ndim == 1:
            if a.size and a.dtype.kind not in "iu":
                raise ValueError("a 1-d deme_map must hold integer deme indices")
            if a.shape != (d_old,):
                raise ValueError(f"deme_map must have one entry per old deme ({d_old}), got "
                                 f"{a.shape[0]}")
            if a.size and (a.min() < 0 or a.max() >= d_new):
                raise ValueError(f"deme_map entries must be new deme indices in 0..{d_new - 1}")
            self.index = a.astype(np.int64)
        elif a.ndim == 2:
            p = a.astype(np.float64)
            if p.shape != (d_old, d_new):
                raise ValueError(f"a deme_map of probabilities must be (old demes, new demes) = "
                                 f"({d_old}, {d_new}), got {p.shape}")
            if not np.all(np.isfinite(p)) or (p < 0).any() or not np.allclose(p.sum(1), 1.0, atol=1e-9):
                raise ValueError("every row of a deme_map of probabilities must be >= 0 and sum to 1")
            self.prob = p
        else:
            raise ValueError("deme_map must be an int, a (D_old,) int array or a (D_old, D_new) "
                             "array of probabilities")

    def apply(self, birth: np.ndarray, rng_fn: Callable[[], np.random.Generator]) -> np.ndarray:
        if self.index is not None:
            return self.index[birth].astype(np.int32)
        u = rng_fn().random(birth.size)
        cum = np.cumsum(self.prob, axis=1)
        cum[:, -1] = np.inf
        out = np.empty(birth.size, np.int32)
        for k in np.unique(birth):
            sel = birth == k
            out[sel] = np.searchsorted(cum[k], u[sel], side="right")
        return out

    def to_json(self):
        return _jsonable(self.raw)


class Population:
    """A forward-time simulation of one population (design section 9).

    ``pop.map`` is the `GenomeMap` given as ``genome=``; ``pop.genome`` is the `GenomeStore` that
    holds every individual's genome on it.

    Parameters
    ----------
    genome : GenomeMap
        The genetic map (linked, or `GenomeMap.unlinked_sites`).
    founders : FounderSpec, dict, or Founders
        A founder generator (``founders.Independent``, ``founders.Structured``, ...), drawn
        with the stream ``("founders")``; or founders already drawn (then `spec` cannot
        describe the population).
    traits : Architecture, optional
        The trait architecture (default: none; add traits later with `add_trait`).
    mating : Mating, optional
        Default ``Mating()``: random, monogamous, equal family sizes.
    structure : Structure, optional
        Demes and migration (default: one deme of constant size).
    seed : int, optional
        Seed of every random stream (drawn from the OS if None; read it from ``pop.seed``).
    storage : {"auto", "mosaic", "dense"}
        Genome store; ``"auto"`` is mosaic for a linked map, dense for an unlinked one.
    storage_options : dict, optional
        Passed to the store (``mosaic_cache``, ``keep_last``, ``track_origin``, ...), except
        ``lazy_founders``: True draws the founder alleles on demand, when they are read
        (`founders.lazy`; the same alleles as the full draw). It applies to a mosaic store and a
        frequency-model founder spec (`Independent`, `Structured`) on the default generator;
        otherwise the founders are drawn in full as usual. Default True (genomes on demand; the
        genotypes are bit-identical to ``False``, which draws every founder allele up front).
        ``compose`` (default ``"auto"``) is the store's own option: when a new generation's
        mosaics are composed.
        ``founder_cache_bytes`` (default 1 GiB; 0 off) bounds the packed founder matrix that
        on-demand founders (frequency models and `Copying`) keep once reads have drawn pieces worth its size (a run that reads every
        generation at every site), so it is drawn once and not on each read.
        ``founder_tiles`` (default None) is for founders read from tree sequences
        (`founders.Coalescent`, `founders.TreeSequence`): True (or a directory, or
        ``{"dir", "processes"}``) decodes every founder tile once, in parallel processes, into
        a file that later reads and later runs with the same realization and sites reuse
        (`founders.treeseq`, tile store; the alleles are the same). Unset, the store is used
        from `founders.treeseq.TILE_STORE_MIN_FOUNDERS` (100,000) founders on, when a default
        directory exists; False never.
    keep_genotypes : None, int or "all"
        Generations whose genotypes are kept (see the module docstring): None the store's
        default (mosaic: all; dense: the latest 2), an int the latest that many, ``"all"``
        everything.
    deme_map : optional
        How the founders' demes map onto ``structure``'s demes, when their numbers or names
        differ (see the module docstring); used by the first `run`.
    founder_sex : (n,) int array of 0 (female) / 1 (male), optional
        The founders' sexes, instead of exactly half male per deme (a designed pedigree sets
        them; see `from_pedigree`).
    founder_draw : int, optional
        Key of the founders' stream: the founders are drawn from ``("founders", founder_draw)``
        instead of ``("founders")``. Two populations that differ only in this key have the same
        pedigree (unless mating reads trait values) and the same transmissions but independent
        founder alleles; `redraw_founders` makes one from a population that already ran.
    birth_years : BirthYearModel or dict, optional
        Draw birth years during the run (default None: none are drawn, and nothing else changes).
        Needs ``method="forward"``: the founders' years are drawn at construction and each
        generation's as it is born, from its parents' (see `population.ages`), and stored as the
        attribute ``"birth_year"`` (re-anchored each generation so the latest generation's mean
        is ``latest_mean``). Mating reads the adults' age (years older than their generation's
        mean) as the source ``"age"``, so ``Mating(assortment=Assortment(r, on="age"))`` gives
        age-matched couples. The lineage weight is solved each generation from the mates'
        realized age correlation ``r``, which keeps the gap and sibling spreads and a stationary
        within-generation spread; the gap slope on the parent's year is then about
        ``s (1 + r) - 1`` (near 0 for ``r`` near 1, at the price of a wider within-generation
        spread). ``pop.log[g]["birth_years"]`` has each generation's realized ``r``, weight,
        spreads and limit redraws. Not available with `from_pedigree` (use
        `population.assign_birth_years` after building it).
    mutation_rate : float or (M,) float array, optional
        Probability that a transmitted allele flips (de novo mutation; see the module
        docstring), or one such rate per site. Default 0: no mutation, nothing drawn, results
        identical to a simulator without mutation.
    target_sizes : SizeTrajectory or mapping of generation to size, optional
        Target size of each generation (`population.SizeTrajectory`; default None: the
        structure's ``sizes``, or the adults' number without a structure, every generation).
        Read through `target_size` as each generation is made and handed to the mating model
        as the context's ``sizes``, rescaled over the demes to the target: the rounds model
        makes exactly that many offspring, the yearly model that many in expectation (soft size
        regulation) or exactly (``size="exact"``).
    skip : str or iterable of str, optional
        Modules not to run (see "Skipping modules" in the module docstring): ``"genome"``,
        ``"traits"``, or ``"pedigree_only"`` (= `PEDIGREE_ONLY`, both). Default None: run all.
        Without the genome, ``genome`` may be None (then ``pop.map`` is None).

    Attributes
    ----------
    map : GenomeMap
    founders : Founders
    individuals : Individuals
        Every individual of every generation, by global index.
    unions : Unions
    genome : GenomeStore
    values : TraitValues
    architecture : RealizedArchitecture
        The realized trait architecture: effects, frozen parameters, diagnostics.
    streams : Streams
    mating : Mating
        The mating model in force.
    structure : Structure or None
        The structure in force (inferred from the founders when they have several demes and
        none was given).
    log : list of dict
        ``log[g]`` is the record of generation ``g``: migration, mating and trait-engine
        diagnostics, recorder outputs and per-stage timing (plain JSON values).
    """

    def __init__(self, genome: GenomeMap, founders, traits: Architecture | None = None,
                 mating: Mating | None = None, structure: Structure | None = None,
                 seed: int | None = None, storage: str = "auto",
                 storage_options: Mapping[str, Any] | None = None, deme_map=None,
                 keep_genotypes: int | str | None = None, founder_sex=None,
                 founder_draw: int | None = None, birth_years=None, mutation_rate=None,
                 target_sizes=None, skip=None) -> None:
        t0 = time.perf_counter()
        self.streams = Streams(seed)
        self.skip = resolve_skip(skip)
        self.storage_options = dict(storage_options or {})
        # founders that supply the map (a tree sequence's sites) are made first: the genome is
        # then their site selection (study.genome.Sites), and the map comes from them
        self._genome_slot = None
        made = None
        if "genome" in self.skip:
            self._init_without_genome(genome, founders, mutation_rate)
        elif not isinstance(founders, Founders):
            fspec = _as_spec(founders, FounderSpec, "founders")
            if fspec is not None and fspec.supplies_map:
                from ..founders.coalescent import _as_sites

                self._genome_slot = _as_sites(genome)
                genome, made = self._make_founders(fspec, self._genome_slot, founder_draw)
        if storage not in ("auto", "mosaic", "dense"):
            raise ValueError(f"storage must be 'auto', 'mosaic' or 'dense', got {storage!r}")
        self.keep_genotypes = keep_genotypes
        if "genome" in self.skip:
            self.storage = storage
            store_options = {}
        else:
            if not isinstance(genome, GenomeMap):
                raise TypeError(f"genome must be a GenomeMap, got {type(genome).__name__}")
            self.map = genome
            self.storage = (("dense" if genome.unlinked else "mosaic") if storage == "auto"
                            else storage)
            if self.storage == "mosaic":
                # the crossover mode is written into the options (so the spec and saved files
                # record the mode used, whatever the default of a later version)
                self.storage_options.setdefault("crossover_draw", "keyed")
            self.mutation_rate = _mutation_rate(mutation_rate, genome.n_sites)
            store_options = self._retention_options(keep_genotypes)
        if self.storage == "mosaic" and not rate_is_zero(self.mutation_rate):
            # flips ride on founder segments: tick resolution (same genotypes as site resolution)
            res = store_options.get("resolution", "auto")
            if res == "site":
                raise ValueError("mutation_rate > 0 needs a mosaic store at tick resolution "
                                 "(storage_options resolution 'auto' or 'tick') or storage='dense'")
            store_options["resolution"] = "tick"
        traits = Architecture() if traits is None else _as_spec(traits, Architecture, "traits")
        self.mating = Mating() if mating is None else as_mating(mating)
        self.mate_history = None
        from ..population.size import as_size_trajectory

        self.target_sizes = as_size_trajectory(target_sizes)
        self.structure = _as_spec(structure, Structure, "structure")
        given_structure = self.structure
        self._stage_hook: Callable[[str, int, float], None] | None = None

        # -- founders --------------------------------------------------------------------------
        if "genome" in self.skip:
            f = self.founders = self._layout_founders(founders, founder_draw)
        elif isinstance(founders, Founders):
            self.founder_spec = None
            f = founders
        elif made is not None:
            self.founder_spec = fspec
            f = made
        else:
            self.founder_spec = _as_spec(founders, FounderSpec, "founders")
            if self.founder_spec is None:
                raise TypeError("founders are required")
            f = self._draw_founders(genome, founder_draw)
        if "genome" not in self.skip and f.n_sites != genome.n_sites:
            raise ValueError(f"founders have {f.n_sites} sites but the map has {genome.n_sites}")
        self.founders = f
        self._numbering = max(f.n_demes, int(f.deme.max()) + 1 if f.deme.size else 1)
        self._deme_names: list[str] | None = list(f.deme_names[: self._numbering])
        self._pending_map = None
        inferred = None
        if self.structure is None and self._numbering > 1:
            if deme_map is not None:
                raise ValueError("deme_map maps the founders' demes onto a structure; without "
                                 "structure= the founders keep their demes (no map needed)")
            self.structure = inferred = self._infer_structure(f)
        if self.structure is not None:
            self._pending_map = self._check_numbering(self.structure, deme_map, "the founders")
        elif deme_map is not None:
            raise ValueError("deme_map maps demes onto a structure; there is none")
        t_founders = time.perf_counter() - t0

        # -- genome and tables -----------------------------------------------------------------
        self.genome = (None if "genome" in self.skip
                       else make_store(genome, f.haplotypes, self.storage, **store_options))
        self.individuals = Individuals()
        self.unions = Unions()
        if founder_sex is None:
            fsex = self._founder_sex(f)
        else:
            fsex = np.asarray(founder_sex, dtype=np.int8)
            if fsex.shape != (f.n,):
                raise ValueError(f"the population has {f.n} founders but founder_sex (the pedigree's "
                                 f"founders) has {fsex.size} entries")
        self.individuals.append(sex=fsex, mother=-1, father=-1, union=-1,
                                deme=f.deme, attrs=self._founder_attrs(f))
        self.values = TraitValues(self.individuals)
        self._pending_trait_gens: set[int] = set()
        self._evaluating_traits = False
        self.values._resolver = self
        self._ped = None
        self.birth_years = None
        if birth_years is not None:
            from ..population.ages import _run_founders, _run_model

            self.birth_years = _run_model(birth_years)
            _run_founders(self.individuals, self.birth_years, self.streams)
        self._coords: list[np.ndarray | None] = [self._founder_coords(f)]

        # -- traits ----------------------------------------------------------------------------
        t1 = time.perf_counter()
        coords = self._coords[0]
        if coords is None and self.structure is not None:
            coords = self.structure.coords
        # a skipped traits module realizes nothing (the spec keeps the traits given)
        if "traits" in self.skip:
            from ..traits.engine import RealizedArchitecture

            self.architecture = RealizedArchitecture(Architecture(), f.freq, {}, {}, None)
        else:
            self.architecture = traits.realize(genome, f, self.streams, coords=coords)
        self.architecture._on_state = lambda: self._ensure_traits_for(None)
        t_realize = time.perf_counter() - t1
        self.log: list[dict] = []
        self._initial = {
            "traits": traits.to_dict(),
            "mating": self.mating.to_dict(),
            "structure": None if given_structure is None else given_structure.to_dict(),
            "deme_map": _jsonable(deme_map),
            "founder_draw": None if founder_draw is None else int(founder_draw),
            "pedigree": None,
        }
        if self.skip:
            self._initial["skip"] = sorted(self.skip)
        if self.birth_years is not None:
            self._initial["birth_years"] = self.birth_years.to_dict()
        if self.target_sizes is not None:
            self._initial["target_sizes"] = self.target_sizes.to_dict()
        self.schedule: list[dict] = []
        self.added_traits: list[dict] = []
        t2 = time.perf_counter()
        self._eval_or_defer(0, eager=self._needs_eager_traits())
        self.log.append({
            "generation": 0, "n": f.n,
            "founders": self._founder_log(f),
            "traits": self.architecture.diagnostics.get(0, {}),
            "inferred_structure": None if inferred is None else inferred.to_dict(),
            "timing": {"founders": t_founders, "realize": t_realize,
                       "traits": time.perf_counter() - t2},
        })

    # -- construction helpers -------------------------------------------------------------------

    def _init_without_genome(self, genome, founders, mutation_rate) -> None:
        """Construction without the genome module: the map is kept when one is given (a
        `GenomeMap`; a site selection or None gives no map), nothing is drawn on it."""
        if mutation_rate is not None and np.any(np.asarray(mutation_rate, dtype=float) != 0):
            raise ValueError("mutation_rate > 0 needs the genome module (it is skipped)")
        self.mutation_rate = 0.0
        self.map = genome if isinstance(genome, GenomeMap) else None
        if not isinstance(genome, GenomeMap) and genome is not None:
            self._genome_slot = genome
            fspec = None if isinstance(founders, Founders) else _as_spec(founders, FounderSpec,
                                                                       "founders")
            if fspec is not None and fspec.supplies_map:
                from ..founders.coalescent import _as_sites

                self._genome_slot = _as_sites(genome)

    def _layout_founders(self, founders, founder_draw: int | None) -> Founders:
        """The founders without alleles (genome module skipped): the spec's `layout` from the
        founders' stream, else the founders drawn in full with their alleles dropped."""
        from ..founders.base import NoAlleles

        if isinstance(founders, Founders):
            self.founder_spec = None
            f = founders
        else:
            self.founder_spec = _as_spec(founders, FounderSpec, "founders")
            if self.founder_spec is None:
                raise TypeError("founders are required")
            rng = (self.streams.get("founders") if founder_draw is None
                   else self.streams.get("founders", founder_draw))
            f = self.founder_spec.layout(rng)
            if f is not None:
                return f
            log.info("founders %s have no layout without alleles: drawn in full, alleles dropped",
                     self.founder_spec.kind)
            if self.founder_spec.supplies_map:
                _, f = self._make_founders(self.founder_spec, self._genome_slot, founder_draw)
            else:
                if self.map is None:
                    raise ValueError(f"founders {self.founder_spec.kind!r} need a genome map to "
                                     "be drawn (they have no layout without alleles)")
                f = self.founder_spec.generate(self.map, rng)
        return Founders(NoAlleles(2 * f.n), f.deme, list(f.deme_names), np.zeros(0),
                        dict(f.attrs))

    def _draw_founders(self, genome: GenomeMap, founder_draw: int | None) -> Founders:
        """Draw the founders of ``founder_spec``: on demand with ``lazy_founders`` when
        eligible (see ``storage_options``), else in full."""
        def rng():
            return (self.streams.get("founders") if founder_draw is None
                    else self.streams.get("founders", founder_draw))

        if self.storage_options.get("lazy_founders", True) and self.storage == "mosaic":
            from ..founders.lazy import BULK_BYTES, lazy_founders

            f = lazy_founders(self.founder_spec, genome, rng(),
                                bulk_bytes=int(self.storage_options.get("founder_cache_bytes", BULK_BYTES)))
            if f is not None:
                return f
        return self.founder_spec.generate(genome, rng())

    def _make_founders(self, spec: FounderSpec, slot, founder_draw: int | None):
        """Map and founders of a spec that supplies the map (`FounderSpec.make`)."""
        from ..founders.lazy import BULK_BYTES

        rng = (self.streams.get("founders") if founder_draw is None
               else self.streams.get("founders", founder_draw))
        mp, f = spec.make(slot, rng, cache_bytes=int(self.storage_options.get(
            "founder_cache_bytes", BULK_BYTES)))
        from ..founders.treeseq import apply_tile_option

        apply_tile_option(f, self.storage_options.get("founder_tiles"))
        if not self.storage_options.get("lazy_founders", True):
            # every allele up front (the same alleles); the provenance stays with the founders
            src = f.haplotypes
            f = Founders(src.materialize(), f.deme, f.deme_names, f.freq, f.attrs, f.site_attrs)
            src.clear_cache()
            f.haplotypes.provenance = src.provenance
            f.haplotypes.source = src          # its tree sequences, for saving
        return mp, f

    def _founder_log(self, f: Founders) -> dict:
        """Generation 0's log entry for the founders (with the provenance of founders from a
        tree sequence: realization, recipe digests, site selection)."""
        out = {"n": f.n, "kind": None if self.founder_spec is None else self.founder_spec.kind,
               "deme_names": list(f.deme_names),
               "deme_sizes": np.bincount(f.deme, minlength=f.n_demes).tolist()}
        prov = getattr(f.haplotypes, "provenance", None)
        if prov is not None:
            out["provenance"] = _jsonable(prov)
        return out

    def _draw_mutations(self, g: int, n_gametes: int):
        """De novo mutations of generation ``g`` from stream ``("mutation", g)``; None (and no
        draw at all) at mutation rate 0."""
        if rate_is_zero(self.mutation_rate):
            return None
        return draw_mutations(self.map.n_sites, n_gametes, self.mutation_rate,
                              self.streams.get("mutation", g))

    def _mutation_rate_spec(self):
        """The mutation rate as a spec writes it: None at rate 0, else a float or a list."""
        r = self.mutation_rate
        if rate_is_zero(r):
            return None
        return r.tolist() if isinstance(r, np.ndarray) else float(r)

    def _retention_options(self, keep) -> dict:
        """Store options for ``keep_genotypes`` merged into ``storage_options``."""
        opts = dict(self.storage_options)
        opts.pop("lazy_founders", None)
        opts.pop("founder_cache_bytes", None)
        opts.pop("founder_tiles", None)
        if keep is None:
            return opts
        if not (keep == "all" or (isinstance(keep, (int, np.integer)) and not isinstance(keep, bool)
                                  and keep >= 1)):
            raise ValueError(f"keep_genotypes must be None, a positive int or 'all', got {keep!r}")
        key = "keep_last" if self.storage == "dense" else "mosaic_cache"
        if key in opts:
            raise ValueError(f"give keep_genotypes or storage_options[{key!r}], not both")
        if self.storage == "dense":
            opts["keep_last"] = None if keep == "all" else int(keep)
        elif keep != "all":
            opts["mosaic_cache"] = int(keep)
        return opts

    @staticmethod
    def _deme_coord_means(deme, x, y, D: int) -> np.ndarray:
        """Per-deme mean ``(x, y)`` over founders with finite coordinates (NaN for empty demes)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        out = np.full((D, 2), np.nan)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return out
        dk = np.asarray(deme, dtype=np.int64)[ok]
        xk, yk = x[ok], y[ok]
        valid = (dk >= 0) & (dk < D)
        if not valid.all():
            dk, xk, yk = dk[valid], xk[valid], yk[valid]
        if dk.size == 0:
            return out
        cnt = np.bincount(dk, minlength=D)
        has = cnt > 0
        out[has, 0] = np.bincount(dk, weights=xk, minlength=D)[has] / cnt[has]
        out[has, 1] = np.bincount(dk, weights=yk, minlength=D)[has] / cnt[has]
        return out

    def _infer_structure(self, f: Founders) -> Structure:
        """The founders' demes as a structure: their counts, no migration, their names and
        (when every deme has them) their coordinates."""
        D = self._numbering
        sizes = tuple(int(c) for c in np.bincount(f.deme, minlength=D))
        names = tuple(self._deme_names)
        coords = None
        if "x" in f.attrs and "y" in f.attrs:
            xy = self._deme_coord_means(f.deme, f.attrs["x"], f.attrs["y"], D)
            coords = xy if np.all(np.isfinite(xy)) else None
        return Structure(sizes=sizes, names=names if len(set(names)) == D else None,
                         coords=coords)

    def _founder_sex(self, f: Founders) -> np.ndarray:
        """Exactly half male per founder deme (stream ``("sex", 0, deme)``)."""
        sex = np.zeros(f.n, np.int8)
        if f.n == 0:
            return sex
        deme = np.asarray(f.deme)
        order = np.argsort(deme, kind="stable")
        sd = deme[order]
        cuts = np.flatnonzero(sd[1:] != sd[:-1]) + 1
        starts = np.empty(cuts.size + 1, dtype=np.int64)
        stops = np.empty(cuts.size + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = cuts
        stops[:-1] = cuts
        stops[-1] = sd.size
        for a, b in zip(starts.tolist(), stops.tolist()):
            k = int(sd[a])
            sex[order[a:b]] = _half_male(b - a, self.streams.get("sex", 0, k))
        return sex

    @staticmethod
    def _founder_attrs(f: Founders) -> dict:
        out = {}
        for name, a in f.attrs.items():
            a = np.asarray(a)
            if a.dtype.kind not in "fi":       # later generations need a missing value
                a = a.astype(np.float64)
            out[name] = a
        return out

    def _founder_coords(self, f: Founders) -> np.ndarray | None:
        """Coordinates of the founder demes: the structure's when it numbers the founders'
        demes as they are (same count, no deme_map), else the per-deme mean of the founders'
        ``x``/``y`` attributes (NaN for a deme without coordinates, e.g. "admixed")."""
        S = self.structure
        if S is not None and S.coords is not None and self._pending_map is None:
            return np.asarray(S.coords, dtype=np.float64)
        if "x" in f.attrs and "y" in f.attrs:
            return self._deme_coord_means(f.deme, f.attrs["x"], f.attrs["y"], self._numbering)
        return None

    def _check_numbering(self, S: Structure, deme_map, who: str) -> _DemeMap | None:
        """Validate how the current deme numbering meets ``S``; returns the map to apply."""
        d_old, d_new = self._numbering, S.n_demes
        if deme_map is None:
            if d_old != d_new:
                names = (f" ({', '.join(self.founders.deme_names[:d_old])})"
                         if who == "the founders" and d_old <= 8 else "")
                raise ValueError(
                    f"{who} have {d_old} demes{names} but the structure has {d_new}; demes carry "
                    "over by index only when the numbers agree. Pass deme_map= to say where each "
                    f"of the {d_old} old demes goes: an int array of new deme indices (merge or "
                    "embed), an int (everyone to one deme), or a (old, new) array of "
                    "probabilities (split)")
            old = self._deme_names
            if S.names is not None and old is not None and tuple(old) != tuple(S.names):
                raise ValueError(
                    f"{who} and the structure both name their {d_new} demes, differently:\n"
                    f"  {who}: {_show_names(old)}\n  structure: {_show_names(S.names)}\n"
                    "demes carry over by index only when the names agree; rename them, or pass "
                    "deme_map= to state the correspondence (deme_map=list(range(D)) keeps the "
                    "order)")
            return None
        return _DemeMap(deme_map, d_old, d_new)

    # -- basic properties -----------------------------------------------------------------------

    @property
    def seed(self) -> int:
        """The resolved seed of every random stream."""
        return self.streams.seed

    @property
    def n_generations(self) -> int:
        """Number of generations, founders included."""
        return self.individuals.n_generations

    @property
    def generation(self) -> int:
        """Index of the latest generation."""
        return self.individuals.n_generations - 1

    @property
    def n(self) -> int:
        """Number of individuals over every generation, founders included (``individuals.n``,
        ``pedigree.n``); ``n_latest`` is the size of the latest generation."""
        return int(self.individuals.n)

    @property
    def n_latest(self) -> int:
        """Size of the latest generation (``n`` is the count over every generation)."""
        return int(self.individuals.generation_sizes[-1])

    @property
    def p0(self) -> np.ndarray:
        """(M,) reference allele frequencies ``p0``: the founder model's root (ancestral)
        frequencies (`founders.Founders.freq`), not counts over the drawn founders; those are
        ``founders.realized_freq()``."""
        return self.founders.freq

    @property
    def pedigree(self):
        """The `population.Pedigree` of every individual (built on first use, rebuilt when
        generations are added; includes childless unions as matings)."""
        key = (self.individuals.n, self.unions.n)
        if self._ped is None or self._ped[0] != key:
            from ..population.pedigree import Pedigree

            self._ped = (key, Pedigree.from_individuals(self.individuals, self.unions))
        return self._ped[1]

    def coords(self, generation: int) -> np.ndarray | None:
        """Deme coordinates in force when ``generation`` was born (None if none)."""
        g = self.individuals.generation_slice(generation)  # validates the index
        del g
        return self._coords[generation]

    def positions(self, individuals, at: str = "home") -> np.ndarray:
        """(k, 2) positions of ``individuals`` on the map (NaN where unknown).

        ``at="birth"``: the coordinates of the birth deme, under the structure in force when the
        person was born. ``at="home"``: where the person lives as an adult, the deme it mated in
        (the attribute ``"home_deme"``, recorded under a structure with a `Dispersal` kernel),
        under the structure in force when its children were born; the birth deme for people who
        never mated (the latest generation) or when no home was recorded. ``at="residence"``:
        where the person lives later, after the later move of the structure in force
        (`Structure.later_move`, keyed by the population's seed and the person's index); the
        home when the structure has none.
        """
        from ..population.structure import HOME_DEME_ATTR

        if at not in ("home", "birth", "residence"):
            raise ValueError(f"at must be 'home', 'birth' or 'residence', got {at!r}")
        if at == "residence":
            xy = self.positions(individuals, at="home")
            lm = None if self.structure is None else self.structure.later_move
            if lm is None:
                return xy
            idx = np.asarray(individuals, dtype=np.int64).reshape(-1)
            return lm.apply(xy, idx, self.seed)
        ind = self.individuals
        idx = np.asarray(individuals, dtype=np.int64).reshape(-1)
        gen = np.asarray(ind.generation)[idx]
        deme = np.asarray(ind.deme)[idx].astype(np.int64)
        out = np.full((idx.size, 2), np.nan)
        use_gen = gen.copy()
        if at == "home" and HOME_DEME_ATTR in ind.attrs:
            home = np.asarray(ind.attrs[HOME_DEME_ATTR])[idx].astype(np.int64)
            has = home >= 0
            deme = np.where(has, home, deme)
            use_gen = np.where(has, gen + 1, gen)
        for g in np.unique(use_gen):
            c = self._coords[int(g)] if 0 <= g < len(self._coords) else None
            if c is None:
                continue
            sel = np.flatnonzero(use_gen == g)
            ok = sel[deme[sel] < c.shape[0]]
            out[ok] = c[deme[ok], :2]
        return out

    def group_tables(self) -> dict:
        """The population's group-level tables (`Structure` ``groups`` of the structure in
        force): grouping -> variable -> level -> value."""
        S = self.structure
        return {} if S is None else S.groups

    def __repr__(self) -> str:
        traits = self.architecture.spec.trait_names
        S = "none" if self.structure is None else f"{self.structure.n_demes} demes"
        return (f"Population(generations={self.n_generations}, n={self.n}, "
                f"n_latest={self.n_latest}, "
                f"sites={None if self.map is None else self.map.n_sites}, "
                f"storage={self.storage!r}, structure={S}, traits={traits}, seed={self.seed}"
                + (f", skip={sorted(self.skip)})" if self.skip else ")"))

    # -- running --------------------------------------------------------------------------------

    def target_size(self, generation: int) -> int:
        """The target size of ``generation`` (the number of individuals to be born in it): the
        entry of ``target_sizes`` in force, else the population's own size, the structure's
        ``sum(sizes)`` (without a structure, the size of the latest generation)."""
        sl = self.individuals.generation_slice(-1)
        own = (int(np.sum(self.structure.sizes)) if self.structure is not None
               else int(sl.stop - sl.start))
        if self.target_sizes is None:
            return own
        return self.target_sizes.target_size(generation, default=own)

    def run(self, generations: int = 1, *, mating: Mating | None = None,
            structure: Structure | None = None, deme_map=None,
            recorders: Callable | Iterable[Callable] | Mapping[str, Callable] | None = None
            ) -> "Population":
        """Make ``generations`` more generations; returns ``self``.

        Parameters
        ----------
        generations : int
        mating, structure : optional
            Replace the mating model or the structure, from this run on (they stay in force for
            later runs).
        deme_map : optional
            How the adults' current demes map onto ``structure``'s demes (see the module
            docstring); required when the numbers of demes differ.
        recorders : callable, list of callables or dict of name to callable, optional
            Called as ``fn(pop, g)`` after each generation ``g`` of this run; each result is
            stored in ``pop.log[g]["recorders"][name]`` (name: the dict key or the function's
            ``__name__``). Recorders do not change the population and are not part of `spec`.
        """
        generations = int(generations)
        if generations < 0:
            raise ValueError("generations must be >= 0")
        new_mating = as_mating(mating)
        new_structure = _as_spec(structure, Structure, "structure")
        S = self.structure if new_structure is None else new_structure
        if new_structure is not None:
            dmap = self._check_numbering(new_structure, deme_map, "the latest generation's adults")
        elif deme_map is not None:
            if S is None:
                raise ValueError("deme_map maps demes onto a structure; there is none")
            dmap = _DemeMap(deme_map, self._numbering, S.n_demes)
        else:
            dmap = self._pending_map
        recs = self._recorders(recorders)
        if new_mating is not None:
            self.mating = new_mating
        if new_structure is not None:
            self.structure = new_structure
        # a map not used by this run (zero generations) waits for the next one
        self._pending_map = dmap if generations == 0 else None
        self.schedule.append({
            "generations": generations,
            "mating": None if new_mating is None else new_mating.to_dict(),
            "structure": None if new_structure is None else new_structure.to_dict(),
            "deme_map": None if deme_map is None else _jsonable(deme_map),
        })
        for i in range(generations):
            self._step(dmap if i == 0 else None, recs)
        return self

    @staticmethod
    def _recorders(recorders) -> dict[str, Callable]:
        if recorders is None:
            return {}
        if callable(recorders):
            recorders = [recorders]
        if isinstance(recorders, Mapping):
            out = dict(recorders)
        else:
            out = {}
            for i, fn in enumerate(recorders):
                out[getattr(fn, "__name__", f"recorder{i}")] = fn
        for name, fn in out.items():
            if not callable(fn):
                raise TypeError(f"recorder {name!r} is not callable")
        return out

    def _stage(self, stage: str, g: int, t: float, timing: dict) -> float:
        now = time.perf_counter()
        timing[stage] = now - t
        if self._stage_hook is not None:  # profiling hook (benchmarks/bench_population.py)
            self._stage_hook(stage, g, timing[stage])
        return time.perf_counter()

    def _step(self, dmap: _DemeMap | None, recorders: dict) -> None:
        g = self.n_generations
        S = self.structure
        timing: dict[str, float] = {}
        t = time.perf_counter()
        rows = self.individuals.generation_slice(-1)
        birth = None
        if S is not None:
            birth = np.asarray(self.individuals.deme[rows])
            if dmap is not None:
                birth = dmap.apply(birth, lambda: self.streams.get("deme_map", g))
            elif birth.size and int(birth.max()) >= S.n_demes:  # pragma: no cover - checked earlier
                raise ValueError(f"adults born in deme {int(birth.max())}, but the structure has "
                                 f"{S.n_demes} demes; pass deme_map=")
        # (1) migration and mating
        sources = None
        yearly = isinstance(self.mating, YearlyMating)
        from ..population.ages import BIRTH_YEAR_ATTR

        if (self.birth_years is not None or yearly) and BIRTH_YEAR_ATTR in self.individuals.attrs:
            year = np.asarray(self.individuals.attrs[BIRTH_YEAR_ATTR], dtype=np.float64)
            sources = {}
            if self.birth_years is not None:
                sources["age"] = float(year[rows].mean()) - year
            if yearly:          # the yearly model runs on the adults' birth years
                sources["birth_year"] = year
        ctx = MatingContext.from_tables(self.individuals, self.streams,
                                        values=None if "traits" in self.skip else self.values,
                                        structure=S, unions=self.unions, birth_deme=birth,
                                        sources=sources,
                                        coords=None if S is None else S.coords)
        if self.target_sizes is not None:
            from ..population.size import rescale_sizes

            ctx.sizes = rescale_sizes(ctx.sizes, self.target_size(g))
        try:
            res = self.mating.pair(ctx)
        except MissingDataError as e:
            if "traits" not in self.skip:
                raise
            raise MissingDataError(f"{e} (the traits module is skipped: skip="
                                   f"{sorted(self.skip)}; mating that reads traits needs it)") from None
        home = ctx.mating_deme
        if S is not None and S.family_moves is not None:   # families move between births
            res, home = _move_families(S, res, ctx, self.streams.get("family_moves", g))
        if S is not None and S.dispersal is not None:   # where each adult lives
            from ..population.structure import HOME_DEME_ATTR

            self.individuals.add_attr(HOME_DEME_ATTR, np.asarray(home).astype(np.int32),
                                      generation=g - 1)
        t = self._stage("mating", g, t, timing)
        # (2) meiosis
        if self.genome is not None:
            self.genome.add_generation(res.mother, res.father, self.streams.get("meiosis", g),
                                       clone=_mz_clones(res),
                                       mutations=self._draw_mutations(g, 2 * len(res.mother)))
            t = self._stage("meiosis", g, t, timing)
        # (3) tables
        new = res.append_to(self.individuals, self.unions)
        coords = None if S is None or S.coords is None else np.asarray(S.coords, dtype=np.float64)
        self._coords.append(coords)
        self._numbering = 1 if S is None else S.n_demes
        self._deme_names = None if S is None or S.names is None else list(S.names)
        self._offspring_attrs(g, new, res, coords)
        if res.adult_birth_year is not None:      # drawn by the mating model (founders)
            self.individuals.add_attr(BIRTH_YEAR_ATTR, res.adult_birth_year, generation=g - 1)
        if res.birth_year is not None:            # the mechanism's birth years
            self.individuals.add_attr(BIRTH_YEAR_ATTR, res.birth_year, generation=g)
        if res.birth_year_mating is not None:     # the same births in the parents' calendar
            self.individuals.add_attr("birth_year_mating", res.birth_year_mating, generation=g)
        if res.history is not None:
            from ..population.mate_history import MatePairHistory

            self.mate_history = MatePairHistory.concat([self.mate_history, res.history])
        by_diag = None
        if self.birth_years is not None and res.birth_year is None:
            from ..population.ages import _run_generation

            by_diag = _run_generation(self.individuals, self.birth_years, g, self.streams)
            if res.co_twin is not None:
                from ..population.ages import share_twin_years

                share_twin_years(self.individuals, new)
        t = self._stage("tables", g, t, timing)
        # (4) traits
        self._eval_or_defer(g, eager=self._needs_eager_traits(recorders))
        t = self._stage("traits", g, t, timing)
        entry = {
            "generation": g, "n": int(new.stop - new.start),
            "structure": None if S is None else {"n_demes": S.n_demes, "n": S.n},
            "deme_map": None if dmap is None else dmap.to_json(),
            "migration": self._migration_log(ctx, S),
            "mating": res.diagnostics,
            "traits": self.architecture.diagnostics.get(g, {}),
            "recorders": {},
            "timing": timing,
        }
        if by_diag is not None:
            entry["birth_years"] = by_diag
        self.log.append(entry)
        # (5) recorders
        for name, fn in recorders.items():
            entry["recorders"][name] = fn(self, g)
        if recorders:
            timing["recorders"] = time.perf_counter() - t

    @staticmethod
    def _migration_log(ctx: MatingContext, S: Structure | None) -> dict | None:
        if S is None:
            return None
        birth, mate = ctx.birth_deme, ctx.mating_deme
        moved = birth != mate
        D = S.n_demes
        return {"n_migrants": int(moved.sum()),
                "emigrants": np.bincount(birth[moved], minlength=D).tolist(),
                "immigrants": np.bincount(mate[moved], minlength=D).tolist(),
                "adults_by_mating_deme": np.bincount(mate, minlength=D).tolist()}

    def _offspring_attrs(self, g: int, rows: slice, res, coords: np.ndarray | None) -> None:
        """Coordinates of the birth deme (``x``, ``y``) and expected ancestry (parents' mean)."""
        ind = self.individuals
        attrs = ind.attrs
        n = rows.stop - rows.start
        if coords is not None and coords.shape[1] == 2:
            for j, name in enumerate(("x", "y")):
                ind.add_attr(name, coords[res.deme, j], generation=g)
        for name in [a for a in attrs if a.startswith(_ANCESTRY)]:
            col = np.asarray(attrs[name], dtype=np.float64)
            if n:
                ind.add_attr(name, 0.5 * (col[res.mother] + col[res.father]), generation=g)

    def _can_defer_store(self) -> bool:
        """Whether the genome store retains genotypes so deferred generations can be evaluated later."""
        return self.storage != "dense" or self.genome.keep_last is None

    def _has_unfrozen_params(self) -> bool:
        frozen = self.architecture.frozen
        return any(key not in frozen.get(lab, {})
                   for lab, key in _arch_freeze_keys(self.architecture.spec))

    def _needs_eager_traits(self, recorders: dict | None = None) -> bool:
        """Whether traits must be evaluated on every generation as it is created."""
        if not self.architecture.spec.traits:
            return False
        if not self._can_defer_store():
            return True
        if recorders:
            return True
        non_trait = frozenset({"age"}) if self.birth_years is not None else frozenset()
        if _mating_reads_traits(self.mating, non_trait):
            return True
        if _arch_has_transmission(self.architecture.spec):
            return True
        return False

    def _eval_or_defer(self, g: int, *, eager: bool) -> None:
        """Evaluate generation ``g``'s traits now when required, else defer until read."""
        if not self.architecture.spec.traits:
            return
        if eager:
            self._evaluate(g, track_sites=True)
        elif self._has_unfrozen_params():
            # Freeze parameters in the first valid generation without enabling track_sites or
            # triggering compose='auto' eager mode on subsequent neutral run-in generations.
            was_hot = getattr(self.genome, "_hot", False)
            self._evaluate(g, track_sites=False)
            if hasattr(self.genome, "_hot"):
                self.genome._hot = was_hot
        else:
            self._pending_trait_gens.add(g)

    def _declared_trait_schema(self) -> dict[str, list[str | None]]:
        from ..traits.components.base import LIABILITY

        out: dict[str, list[str | None]] = {}
        for t in self.architecture.spec.traits:
            comps: list[str | None] = [c.name for c in t.components]
            if t.link is not None:
                comps.append(LIABILITY)
            comps.append(None)
            out[t.name] = comps
        return out

    def _ensure_traits_for(self, gens: list[int] | None) -> None:
        """Materialize pending trait evaluations for ``gens`` (None = all pending generations)."""
        if not self._pending_trait_gens or self._evaluating_traits:
            return
        todo = (sorted(self._pending_trait_gens) if gens is None
                else sorted(self._pending_trait_gens.intersection(gens)))
        if not todo:
            return
        self._evaluating_traits = True
        was_hot = getattr(self.genome, "_hot", False)
        try:
            for g in todo:
                self._pending_trait_gens.discard(g)
                self._evaluate(g, track_sites=False)
                if g < len(self.log) and isinstance(self.log[g], dict):
                    self.log[g]["traits"] = self.architecture.diagnostics.get(g, {})
        finally:
            if hasattr(self.genome, "_hot"):
                self.genome._hot = was_hot
            self._evaluating_traits = False

    def _evaluate(self, g: int, traits=None, *, track_sites: bool = True) -> None:
        from ..traits.engine import TraitContext

        if "traits" in self.skip or not self.architecture.spec.traits:
            return
        ctx = TraitContext(self.genome, self.individuals, self.values, self.streams, self.p0, g,
                           coords=self._coords[g])
        self.architecture.evaluate(ctx, self.values, traits=traits, track_sites=track_sites)

    # -- traits after the fact ------------------------------------------------------------------

    def _prior_draw_keys(self) -> dict:
        """The draw keys of the traits added after the run (the architecture is realized again
        whenever a trait is added, and each earlier trait must be drawn with its own key)."""
        return {a["trait"]["name"]: a.get("draw_key") for a in self.added_traits}

    def add_trait(self, name: str, *components, link=None, correlate=(),
                  draw_key: int | None = None, warn_skipped: bool = True) -> "Population":
        """Add a trait to a population that has already run; returns ``self``.

        The trait is realized from its own streams (so its effects are those it would have had
        if declared at construction) and evaluated on every generation whose genotypes are
        still available (and, if it has parental genetic components, whose parents' genotypes
        are), oldest first. Values of skipped generations stay undefined (NaN); they are listed
        in ``pop.log[-1]["added_traits"]``. The new trait was not there when mates were chosen,
        so mating never depended on it.

        Parameters
        ----------
        name : str
        *components : Component
        link : Link, optional
        correlate : sequence of (a, b, r)
            Effect correlations among the new trait's own genetic components.
        draw_key : int, optional
            Keys the draw of the new trait's effects (and field features): the same trait added
            to the same genomes with two keys has two independent effect draws, and the genomes
            do not change. None (default) is the draw the trait would have had at construction.
        warn_skipped : bool
            Log a warning for the generations that have no genotypes left (default). A ``traits``
            node of the study graph passes False: its population keeps what the study measures
            (`study.retention`) and the other generations are skipped on purpose.
        """
        if "traits" in self.skip:
            raise MissingDataError(f"add_trait: the population skipped the traits module "
                                   f"(skip={sorted(self.skip)})")
        trait = Trait(name=name, components=components, link=link)
        cors = tuple(Correlation(a=a, b=b, r=r) for a, b, r in correlate)
        if draw_key is not None and (isinstance(draw_key, bool) or int(draw_key) != draw_key
                                     or draw_key < 0):
            raise ValueError(f"draw_key must be an int >= 0 or None, got {draw_key!r}")
        self.architecture.add_trait(trait, cors, map=self.map, founders=self.founders,
                                    streams=self.streams, prior_keys=self._prior_draw_keys(),
                                    draw_key=None if draw_key is None else int(draw_key))
        parental = any(isinstance(c, GeneticComponent) and c.needs_parents for c in trait.components)
        eager = self._needs_eager_traits()
        can_defer = not eager
        done, skipped = [], []
        for g in range(self.n_generations):
            rows = self.individuals.generation_slice(g)
            ok = self.genome.has_genotypes(rows)
            if ok and parental and g > 0:
                par = np.unique(self.individuals.parents_of(rows).ravel())
                ok = self.genome.has_genotypes(par[par >= 0])
            if ok:
                if g in self._pending_trait_gens:
                    if not can_defer or self._has_unfrozen_params():
                        self._pending_trait_gens.discard(g)
                        self._evaluate(g, track_sites=eager)
                        if g < len(self.log) and isinstance(self.log[g], dict):
                            self.log[g]["traits"] = self.architecture.diagnostics.get(g, {})
                else:
                    self._evaluate(g, traits=[name], track_sites=eager)
                done.append(g)
            else:
                skipped.append(g)
        self.added_traits.append({"trait": trait.to_dict(),
                                  "correlations": [c.to_dict() for c in cors],
                                  "after": len(self.schedule),
                                  "draw_key": None if draw_key is None else int(draw_key)})
        self.log[-1].setdefault("added_traits", {})[name] = {"evaluated": done, "skipped": skipped}
        if skipped and warn_skipped:
            log.warning("add_trait(%r): generations %s have no genotypes left (%s) and stay "
                        "undefined", name, skipped, self._retention_text())
        return self

    # -- reading --------------------------------------------------------------------------------

    def _retention_text(self) -> str:
        if self.genome is None:
            return (f"the population skipped the genome module (skip={sorted(self.skip)}); "
                    "build it without skip= to have genotypes")
        if self.storage == "dense" and self.genome.keep_last is not None:
            rule = f"the dense store keeps the latest {self.genome.keep_last} generations"
        else:
            rule = "every generation is kept"
        advice = ("construct the Population with keep_genotypes='all' or a larger int to keep more"
                  if self.storage != "dense" else
                  "use the mosaic store (storage='mosaic', the default for a linked map: it keeps "
                  "every generation's genotypes at far lower memory), or keep_genotypes='all' or a "
                  "larger int on the dense store")
        return f"keep_genotypes={self.keep_genotypes!r}: {rule}; {advice}"

    def genotypes_available(self) -> list[int]:
        """Generations whose genotypes can still be decoded."""
        ind = self.individuals
        if self.genome is None:
            return []
        return [g for g in range(ind.n_generations)
                if self.genome.has_genotypes(ind.generation_slice(g))]

    def require_genotypes(self, individuals, what: str = "this operation") -> None:
        """Raise `MissingDataError` naming ``keep_genotypes`` if any of ``individuals`` (global
        indices, a slice or a mask) belongs to a generation whose genotypes were dropped."""
        ind = self.individuals
        idx = np.arange(ind.n)[individuals] if isinstance(individuals, slice) else np.asarray(individuals)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if idx.size == 0 or (self.genome is not None and self.genome.has_genotypes(idx)):
            return
        have = set(self.genotypes_available())
        gone = sorted(set(np.asarray(ind.generation)[idx].tolist()) - have)
        raise MissingDataError(f"{what} needs the genotypes of generation(s) {gone}, which are no "
                               f"longer kept ({self._retention_text()})")

    def cohort(self, generation: int | None = None, *, generations=None, idx=None):
        """A `Cohort`: one generation (default the latest), several, or explicit indices.

        ``pop.cohort(generation=-1)``, ``pop.cohort(generations=[-2, -1])`` or
        ``pop.cohort(idx=array)`` (global indices, in cohort order).
        """
        from ..cohort.cohort import Cohort

        given = sum(x is not None for x in (generation, generations, idx))
        if given > 1:
            raise ValueError("give one of generation, generations or idx")
        if idx is not None:
            return Cohort(self, idx)
        if generations is None:
            generations = [-1 if generation is None else generation]
        if isinstance(generations, (int, np.integer)):
            generations = [generations]
        parts = []
        seen = set()
        for g in generations:
            rows = self.individuals.generation_slice(int(g))
            if rows.start in seen:
                raise ValueError(f"generation {g} is listed twice")
            seen.add(rows.start)
            parts.append(np.arange(rows.start, rows.stop, dtype=np.int64))
        return Cohort(self, np.concatenate(parts) if parts else np.zeros(0, np.int64))

    def truth(self, individuals=None, trait=None, *, relatives=(), current_freq: bool = False):
        """The true variance decomposition (`traits.Truth`) of ``individuals`` (default the
        latest generation); ``relatives`` names relationship classes whose pair correlations
        to add (uses the pedigree)."""
        if "traits" in self.skip:
            raise MissingDataError(f"the population skipped the traits module "
                                   f"(skip={sorted(self.skip)})")
        if not self.architecture.spec.traits:
            raise MissingDataError("the population has no traits")
        if current_freq:
            rows = self.individuals.generation_slice(-1) if individuals is None else individuals
            self.require_genotypes(rows, "truth(current_freq=True)")
        return self.architecture.truth(self.values, individuals, trait, store=self.genome,
                                       current_freq=current_freq,
                                       pedigree=self.pedigree if relatives else None,
                                       relatives=relatives)

    # -- specification --------------------------------------------------------------------------

    def spec(self) -> dict:
        """The complete population spec (`study.PopulationSpec`, schema ``psgs.population/1``) as
        plain JSON; `from_spec` rebuilds the population exactly (same seed, same phases, same
        added traits).

        ``schedule`` lists the `run` calls made so far (with the mating model, structure or
        ``deme_map`` each one replaced, null when it did not) and ``added_traits`` the `add_trait`
        calls, each with the number of phases that had run (``after``). Recorders are not
        included (they only write to the log).
        """
        from ..study.spec import PopulationSpec

        if self.founder_spec is None:
            raise SpecError("Population.spec: the founders were given as arrays, not as a "
                            "FounderSpec; use founders.FromArrays to make them describable")
        if self._initial.get("not_describable"):
            raise SpecError(f"Population.spec: {self._initial['not_describable']}")
        return PopulationSpec.from_dict({
            "genome": self._genome_spec(),
            "founders": self.founder_spec.to_dict(),
            "traits": self._initial["traits"],
            "mating": self._initial["mating"],
            "structure": self._initial["structure"],
            "deme_map": self._initial["deme_map"],
            "seed": self._seed_spec(),
            "schedule": [dict(p) for p in self.schedule],
            "added_traits": [dict(a) for a in self.added_traits],
            "storage": self.storage,
            "storage_options": _jsonable(dict(self.storage_options)),
            "keep_genotypes": _jsonable(self.keep_genotypes),
            "founder_draw": self._initial.get("founder_draw"),
            "pedigree": self._initial.get("pedigree"),
            "birth_years": self._initial.get("birth_years"),
            "target_sizes": self._initial.get("target_sizes"),
            "mutation_rate": self._mutation_rate_spec(),
            "skip": self._initial.get("skip"),
        }).to_dict()

    def _genome_spec(self):
        if getattr(self, "_genome_slot", None) is not None:
            return self._genome_slot.to_dict()
        return None if self.map is None else self.map.to_dict()

    def _seed_spec(self) -> dict:
        """The seed as a spec writes it: ``{project, replicate, value}``. A population built from
        a spec keeps the shape that spec had; any other has a plain integer seed."""
        kept = self._initial.get("seed_spec")
        if kept is not None and kept.get("value") == self.seed:
            return dict(kept)
        return {"project": None, "replicate": None, "value": self.seed}

    @classmethod
    def from_spec(cls, spec: Mapping) -> "Population":
        """Rebuild a population from a population spec (`study.PopulationSpec` or its dict; its
        ``seed`` is ``{project, replicate, value}`` or an integer, and ``value`` is what the
        streams use): construct it, then run every phase of ``schedule`` and add every
        trait of ``added_traits`` after its ``after`` phases (null: after the last)."""
        from ..study.spec import PopulationSpec

        ps = spec if isinstance(spec, PopulationSpec) else PopulationSpec.from_dict(spec)
        genome = (ps.genome if ps.founders.supplies_map or ps.genome is None
                  else ps.genome.build())
        options = dict(genome=genome, founders=ps.founders, traits=ps.traits,
                       mating=ps.mating, structure=ps.structure, seed=ps.seed.value,
                       storage=ps.storage, storage_options=ps.storage_options or None,
                       deme_map=ps.deme_map, keep_genotypes=ps.keep_genotypes,
                       founder_draw=ps.founder_draw)
        if ps.birth_years is not None:
            options["birth_years"] = ps.birth_years
        if ps.mutation_rate is not None:
            options["mutation_rate"] = ps.mutation_rate
        if ps.target_sizes is not None:
            options["target_sizes"] = ps.target_sizes
        if ps.skip is not None:
            options["skip"] = ps.skip
        if ps.pedigree is None:
            pop = cls(**options)
        else:
            pop = cls.from_pedigree(ps.pedigree, **options)
        pop._initial["seed_spec"] = ps.seed.to_dict()
        n = len(ps.schedule)

        def add(i: int) -> None:
            for a in ps.added_traits:
                if (n if a.after is None else a.after) == i:
                    pop.add_trait(a.trait.name, *a.trait.components, link=a.trait.link,
                                  correlate=[(c.a, c.b, c.r) for c in a.correlations],
                                  draw_key=a.draw_key)

        add(0)
        for i, ph in enumerate(ps.schedule, 1):
            pop.run(ph.generations, mating=ph.mating, structure=ph.structure,
                    deme_map=ph.deme_map)
            add(i)
        return pop

    # -- designed pedigrees and redraws (simulation/designed.py, simulation/redraws.py) ----------

    @classmethod
    def from_pedigree(cls, pedigree, genome, founders, **options) -> "Population":
        """A population on a designed pedigree (a ``psgs.pedigree/1`` spec or `DesignedPedigree`).

        The founders are the pedigree's founders (one per founder; the sexes the pedigree gives
        them, not the usual half male), and each later generation is exactly the pedigree's:
        the same individuals, parents and matings, with transmissions drawn from the usual
        ``("meiosis", g)`` streams and traits evaluated as always. Any ``run`` afterwards makes
        generations from the last one with the mating model, as for a population that arrived
        there by random mating. ``options`` are the other `Population` arguments (``traits``,
        ``mating``, ``seed``, ``storage``, ...).

        ``founders`` must make as many founders as the pedigree has (``founders.Independent(n=...)``
        with ``n`` the number of founders); `read_pedigree` gives it as ``n_founders``. The
        population's generations are the pedigree's computed generations: a founder is generation
        0 whatever ``generation`` the spec gives it. Offspring are born in their mother's deme.

        With ``copies: n`` in the spec the design is repeated as ``n`` disjoint families
        (``founders`` then makes ``n * n_founders``). The individual attribute ``role`` is the
        position of each person's id in the design (``ped.role_ids``), the same in every copy,
        and is -1 for individuals born in generations run afterwards.
        """
        from .designed import read_pedigree
        from .redraws import add_designed_generations

        if options.get("birth_years") is not None:
            raise ValueError("birth_years= (drawn during the run) is not available on a designed "
                             "pedigree; use population.assign_birth_years after building it")
        ped = read_pedigree(pedigree)
        n0 = ped.n_founders
        pop = cls(genome=genome, founders=founders, founder_sex=ped.sex[:n0], **options)
        add_designed_generations(pop, ped)
        pop.individuals.add_attr("role", ped.role)
        pop._initial["pedigree"] = ped.to_dict()
        return pop

    def redraw_founders(self, key: int | None = None, *, draw: int | None = None) -> "Population":
        """The same population with new founder alleles: a new `Population`, ``self`` unchanged.

        Name the draw one of two ways. ``redraw_founders(key)`` is the founders' *stream key*
        itself. ``redraw_founders(draw=r)`` is the study's draw index (``draws.founders = r`` in
        a study spec): the stream key is that index combined with this population's own
        ``founder_draw`` (`study.spec.combine_draw`), which is what a study of draw ``r`` builds,
        so ``pop.redraw_founders(draw=r)`` and the population of ``run_study`` at
        ``draws.founders = r`` have the same founders. ``draw=0`` is this population's own
        founders drawn again.

        The new population has this one's individuals, sexes, parents, unions, offspring
        attributes and every transmission record (so the pedigree and who copies which parental
        haplotype at each site are as they were) and founders drawn from the stream
        ``("founders", key)``. Traits are realized again on the new founders from their own
        streams (same causal sites and raw effect draws; scaling follows the new frequencies
        when ``afs`` is random) and evaluated on every generation, added traits included. It is
        the expectation over founder alleles with the pedigree and transmissions held fixed
        (inventory gap G11); the keys 0, 1, ... give independent replicates.

        The mating is not run again, so this also holds the pedigree fixed when mating reads
        trait values. In that case `spec` of the result raises: re-running its spec would make
        a different pedigree. Otherwise ``spec()`` carries ``founder_draw=key`` and `from_spec`
        reproduces the result. Needs every transmission record (a mosaic store has them; give a
        dense store ``keep_genotypes="all"``).
        """
        from .redraws import redraw_founders

        if self.genome is None:
            raise MissingDataError(f"redraw_founders: the population skipped the genome module "
                                   f"(skip={sorted(self.skip)})")
        return redraw_founders(self, key, draw=draw)

    # -- persistence (io/population.py) ---------------------------------------------------------

    def save(self, path, *, overwrite: bool = False, compress: bool = False,
             founders: str = "auto"):
        """Save the population's state to the directory ``path`` (arrays and JSON, no pickles).

        The founders' haplotypes, every generation's transmission record, the tables, values,
        realized architecture, log and spec are written; `load` restores a population that is
        indistinguishable from this one and continues `run` with the same draws. See
        `popstatgensim.io.population` for the layout. ``overwrite`` replaces an existing saved
        population; ``compress`` zip-compresses the arrays. Returns the path.
        """
        from ..io.population import write_population

        if self.skip:
            raise NotImplementedError(f"save: a population that skipped modules "
                                      f"(skip={sorted(self.skip)}) cannot be saved yet; its spec "
                                      "(pop.spec()) rebuilds it with Population.from_spec")
        private = {"numbering": self._numbering,
                   "pending_map": None if self._pending_map is None else self._pending_map.to_json(),
                   "deme_names": self._deme_names, "coords": list(self._coords),
                   "initial": self._initial}
        return write_population(self, path, private, overwrite=overwrite, compress=compress,
                                founders=founders)

    @classmethod
    def load(cls, path, *, verify: bool = True, lazy_founders: bool | None = None) -> "Population":
        """Load a population written by `save` (``verify`` checks every array's checksum).

        Founders saved as a recipe are regenerated, on demand when the saved ``storage_options``
        say so; ``lazy_founders`` True/False overrides that (the alleles are the same)."""
        from ..io.population import read_population

        parts = read_population(path, verify=verify, lazy_founders=lazy_founders)
        private = parts.pop("private")
        pop = cls.__new__(cls)
        for name in ("map", "founders", "founder_spec", "genome", "individuals", "unions",
                     "values", "architecture", "log", "storage", "storage_options",
                     "keep_genotypes", "mating", "structure", "schedule", "added_traits"):
            setattr(pop, name, parts[name])
        pop._genome_slot = parts["genome_slot"]
        pop.streams = Streams(parts["seed"])
        pop.mutation_rate = _mutation_rate(parts["mutation_rate"], pop.map.n_sites)
        pop._stage_hook = None
        pop.skip = frozenset()
        pop._ped = None
        pop._pending_trait_gens = set()
        pop._evaluating_traits = False
        pop.values._resolver = pop
        pop.architecture._on_state = lambda: pop._ensure_traits_for(None)
        pop._deme_names = private["deme_names"]
        pop._numbering = private["numbering"]
        pop._coords = private["coords"]
        pop._initial = private["initial"]
        by = pop._initial.get("birth_years")
        if by is not None:
            from ..population.ages import _run_model

            by = _run_model(by)
        pop.birth_years = by
        from ..population.size import as_size_trajectory

        pop.target_sizes = as_size_trajectory(pop._initial.get("target_sizes"))
        pop.mate_history = parts.get("mate_history")
        pm = private["pending_map"]
        pop._pending_map = (None if pm is None
                            else _DemeMap(pm, pop._numbering, pop.structure.n_demes))
        return pop
