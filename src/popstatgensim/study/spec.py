"""The study spec (integration design section 2.2).

A study is a population (with its schedule of mating phases), cohorts sampled from it and
measurements requested on them. All classes are `core.spec.Spec` subclasses: frozen, validated,
with a JSON round trip. `study.complete` turns what a person writes into the *complete* form, in
which every field is present and every seed has its resolved integer ``value``.

::

    schema: psgs.study/1
    population:
      schema: psgs.population/1
      genome:    {kind: unlinked_sites, n_sites: 2000}
      founders:  {kind: independent, n: 20000}
      traits:    {traits: [{name: y, components: [{kind: additive, var: 0.5},
                                                  {kind: noise, var: 0.5}]}]}
      seed:      {project: 1, replicate: 0}           # or an integer; completion adds `value`
      schedule:
        - {generations: 2}
        - {generations: 10, mating: {assortment: {on: y, r: 0.4}}}
    draws:     {founders: 0, traits: 0, cohort: 0}  # replicate indices below the population
    redraw:    [traits]                             # the levels the study must be able to redraw
    cohorts:
      latest: {generations: [-1]}
      sample: {from: latest, n: 5000}
    measurements:
      - {id: va, quantity: "var(g)", on: {generation: each}}

Phases
------
``schedule`` is the list of ``Population.run`` calls. A phase of ``g`` generations may carry a
``mating``, ``structure`` or ``deme_map`` that **replaces** (never merges with) the one in force
and stays in force for later phases; ``null`` means unchanged. `effective_phases` gives the mating
and structure in force during each phase, for readers that need them.

Seed and draws
--------------
``population.seed`` is ``{project, replicate, value}`` once complete: ``value`` is the integer
every random stream of the population derives from. A sheet gives ``{project: p, replicate: r}``
(``value`` is then ``H(p, r, population)``, recomputed whenever ``project`` is set) or a plain
integer (kept as ``{project: null, replicate: null, value: n}``). Completion never replaces a
structure by a value, so every path a sheet may set exists in the completion.

``draws`` holds the replicate index of the levels below the population: ``draws.founders = r``
keys the founders' stream (the population is simulated again with the r-th draw of founder alleles;
with nothing genetic driving mating or fertility the pedigree and every transmission record equal
those of draw 0, and a study that asks for ``r > 0`` while a trait drives mating is refused, since
a different pedigree would result); ``draws.traits = r`` gives
every trait that is simulated after the population (the ``traits`` node of simmgr) its r-th effect
draw on the same genomes, and ``draws.cohort = r`` gives every sampled cohort its r-th sample. Index
0 is the draw an entry has without ``draws`` (the unkeyed effect draw, equal to declaring the trait
at construction; ``seed_key`` as written). The index is combined with each entry's own
``draw_key`` or ``seed_key`` by `combine_draw`, which keeps distinguishing entries within a study.

``redraw`` lists the levels (``traits``, ``founders``) the study must be able to redraw. It is a
property of the scenario, the same in every study of it whatever its draw index, so that draw 0
and draw 7 have the same population node; a ``draws`` index other than 0 for a level that is not
listed is refused when the study is completed. ``redraw: [traits]`` moves every trait that can
leave the population node to the ``traits`` node and makes `study.complete` resolve the dense
store's retention to the generations the measured traits need (see `study.retention`). A trait that
cannot leave (it drives mating or fertility, or its effects are correlated with those of one that
does) is left as it is; the redraw is refused only when no trait can move. ``redraw_traits`` is
written by `study.complete` (a sheet's value is ignored): the traits the redraw covers, which is
part of the complete spec and so of its digest.

Redraws and designed pedigrees
------------------------------
``added_traits[i].draw_key`` keys the draw of that trait's effects (two keys, two independent
effect draws on the same genomes). ``founder_draw`` keys the founders' stream: two populations
that differ only in it have independent founder alleles on the same transmissions (and the same
pedigree unless mating reads trait values). ``pedigree`` (a ``psgs.pedigree/1`` spec) replaces
the random mating of the first generations by the given matings: the founders are the
pedigree's founders and each later generation is made as the pedigree says, with the usual
transmission streams; the ``schedule`` then runs from its last generation. The pedigree spec
may also carry ``copies: n`` (default 1; ``complete`` fills it): the design is repeated as ``n``
disjoint families in one population (``founders.n`` is then ``n`` times the design's founders),
so that statistics over individuals have a sample. The individual attribute ``role`` is the
person's position in the design, the same in every copy, so a request reads ``mean(f_hat;
where=role == E)`` or ``mean(f_hat; by=role)`` (``by=role`` labels the groups by id; individuals
born after the design have ``role`` -1).

Cohorts
-------
A cohort is a set of individuals. ``from`` names the cohort it refines (none: the whole
population); the steps then run in this fixed order: ``generations`` (negative values count from
the latest), ``unrelated``, ``ascertain``, ``with_parents``, and ``n`` (a sample without
replacement). Sampling and ascertainment draw from the population's streams
``("study:sample", seed_key, size, n)`` and ``("study:ascertain", seed_key, size)``, never from a
seed of their own, so a cohort is reproducible from the population's seed and its ``seed_key``.

``ascertain`` is a probability (each member kept independently, a one-stage design) or a design of
the stage language (`cohort.ascertainment.Ascertainment`): inline as a dict or YAML text, or the
name of a preset (`cohort.sampling.DESIGNS`; the presets need birth years, so the population has
``birth_years``). A design is stored in the spec as its canonical dict, a preset name expanded, so
the study's digest follows the design and not its spelling; a spec that does not use a design
keeps its digest. A design draws from the streams of its own ``stream`` (seed derived from
``("study:ascertain", seed_key, size)``; ``seed_key: 0`` draws as ``ascertain(pop, design)``
does). The cohort carries the design's record (``cohort.ascertainment``), which exports and
`StudyResult.write` write as JSON and as a markdown card, counts only (`export.ascertainment`).
A later ``with_parents`` or ``n`` step keeps the record and lists itself under ``then``.

Profiles
--------
``population.profile``, ``cohorts.<name>.ascertain.profile`` and the top-level ``simulation`` name
profiles (`popstatgensim.profiles`); `study.complete` expands them, keeping each key with its
pinned reference and a ``provenance`` block (`profiles.study`). In a complete spec an ``ascertain``
of a profile is ``{profile, <params>, design, provenance}`` and draws with ``design``
(`ascertain_design`).

Measurements
------------
``{id, quantity, on, args}``: the quantity is a request of the quantity API (text or dict form),
``on`` is ``{generation: each | <int> | [<int>, ...]}`` or ``{cohort: <name>}``.

Exports
-------
``exports`` (optional) lists bundle exports of cohorts, ``{cohort: <name>, traits: <names> | null,
options: {...}}`` (`ExportSpec`); each becomes an ``export`` node in simmgr, and the retention counts
the generations of the cohort. Locally `run_study(spec, exports_to=dir)` (or `StudyResult.write`) runs
them as bundles in ``dir/export_<i>/``. A study without it completes to a spec without the key.

Records
-------
``records`` names the expensive intermediates that estimators share (integration design 3.7):
``{kind: grm | grm_partition | sumstats | ld_scores | ld_blocks, on: {cohort: <name>}, args: {...}}``; the
arguments of each kind are in `quantities.estimators`. An estimator measurement
(``quantity: estimator.greml``, ...) must be ``on: {cohort: <name>}`` and its record arguments
(``grms``, ``sumstats``, ``ld``, ...) name records of this section. Two records with the same
kind, arguments and cohort are one record however they are named.
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from ..core.errors import SpecError
from ..core.spec import Spec, field
from ..founders.base import FounderSpec
from ..mating.model import Mating
from ..mating.yearly.model import YearlyMating
from ..population.ages import BirthYearModel
from ..population.size import SizeTrajectory
from ..population.structure import Structure
from ..traits.architecture import Architecture, Correlation, Trait
from .genome import GenomeSpec

__all__ = ["POPULATION_SCHEMA", "STUDY_SCHEMA", "PhaseSpec", "AddedTrait", "SeedSpec", "DrawsSpec",
           "combine_draw", "added_trait_is_random", "cohort_is_random", "PopulationSpec",
           "UnrelatedSpec", "CohortSpec", "RecordSpec", "GrmRecord", "GrmPartitionRecord", "SumstatsRecord",
           "LdScoresRecord", "LdBlocksRecord", "ExportSpec", "EXPORT_OPTIONS", "MeasurementSpec", "ToolSpec", "StudySpec",
           "effective_phases", "n_generations", "REDRAW_LEVELS", "ascertain_design"]

STUDY_SCHEMA = "psgs.study/1"
POPULATION_SCHEMA = "psgs.population/1"


class PhaseSpec(Spec):
    """``generations`` more generations, optionally under a new mating model or structure."""

    generations: int
    mating: Mating | YearlyMating | None = None
    structure: Structure | None = None
    deme_map: Any = None

    def validate(self):
        if self.generations < 0:
            raise ValueError(f"generations must be >= 0, got {self.generations}")
        _check_deme_map(self.deme_map)


class AddedTrait(Spec):
    """A trait added after ``after`` phases have run (`Population.add_trait`).

    ``after`` is the number of phases already run, ``0`` to ``len(schedule)``; ``null`` (sheets
    only) means after the last phase, which `complete` writes out.

    ``draw_key`` keys the draw of the trait's effects: the same trait with two keys has two
    independent effect draws on the same genomes (the genomes never depend on an added trait that
    does not drive mating). ``null`` is the unkeyed draw, the effects the trait would have had if
    declared with the population.
    """

    trait: Trait
    correlations: tuple[Correlation, ...] = ()
    after: int | None = None
    draw_key: int | None = None

    def validate(self):
        if self.after is not None and self.after < 0:
            raise ValueError(f"after must be >= 0, got {self.after}")
        if self.draw_key is not None and self.draw_key < 0:
            raise ValueError(f"draw_key must be >= 0, got {self.draw_key}")


class SeedSpec(Spec):
    """The seed of a population as completed: ``value`` is the integer every stream derives from.

    ``project`` and ``replicate`` are both set when the value was derived from them
    (`study.complete.derive_seed`; completion recomputes ``value`` whenever ``project`` is set)
    and both null when the sheet gave a plain integer.
    """

    project: int | None = None
    replicate: int | None = None
    value: int

    def validate(self):
        for k in ("project", "replicate", "value"):
            v = getattr(self, k)
            if v is not None and v < 0:
                raise ValueError(f"{k} must be >= 0, got {v}")
        if (self.project is None) != (self.replicate is None):
            raise ValueError("project and replicate are both set or both null")


#: The levels a study can declare it must be able to redraw (``StudySpec.redraw``).
REDRAW_LEVELS = ("traits", "founders")


class DrawsSpec(Spec):
    """Replicate indices of the levels below the population (see the module notes)."""

    founders: int = 0
    traits: int = 0
    cohort: int = 0

    def validate(self):
        for k in ("founders", "traits", "cohort"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} must be >= 0, got {getattr(self, k)}")


def combine_draw(key: int | None, draw: int) -> int | None:
    """The stream key of an entry with its own ``key`` (``draw_key`` or ``seed_key``, null for
    the unkeyed draw) under the study's replicate index ``draw``.

    Index 0 returns ``key`` unchanged, so a study without ``draws`` is what it was. A positive
    index maps the pair ``(key, draw)`` injectively to an integer in a range no plain key
    reaches in practice (``2**32`` and above), so entries stay distinct within a replicate and
    replicates stay distinct for an entry.
    """
    if draw == 0:
        return key
    a, b = (0 if key is None else int(key) + 1), int(draw) - 1
    return (1 << 32) + (a + b) * (a + b + 1) // 2 + b


def added_trait_is_random(added: Mapping | AddedTrait) -> bool:
    """Whether the effect draw of an added trait (dict or `AddedTrait`) has anything random in
    it: a genetic component without explicit effects, a ``field`` component, or correlations (a
    correlated set is always drawn). A trait with explicit effects does not change with
    ``draws.traits``."""
    from ..traits.components.environmental import Field
    from ..traits.components.genetic import GeneticComponent

    at = added if isinstance(added, AddedTrait) else AddedTrait.from_dict(added)
    if at.correlations:
        return True
    return any(isinstance(c, Field) or (isinstance(c, GeneticComponent) and c.effects is None)
               for c in at.trait.components)


def cohort_is_random(cohort: Mapping | None) -> bool:
    """Whether a cohort (dict) has a sampling step: ``ascertain`` or ``n``. A census cohort and
    one that only filters (``generations``, ``unrelated``, ``with_parents``) do not change with
    ``draws.cohort``."""
    c = dict(cohort or {})
    return c.get("ascertain") is not None or c.get("n") is not None


def _check_deme_map(deme_map) -> None:
    def ok(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if deme_map is None or (isinstance(deme_map, int) and not isinstance(deme_map, bool)):
        return
    if isinstance(deme_map, (list, tuple)) and all(
            ok(v) or (isinstance(v, (list, tuple)) and all(map(ok, v))) for v in deme_map):
        return
    raise ValueError("deme_map must be null, an int, a list of ints or a list of lists of "
                     f"probabilities, got {deme_map!r}")


class PopulationSpec(Spec):
    """Everything that determines one simulated population (schema ``psgs.population/1``).

    ``seed`` is a `SeedSpec`; ``from_dict`` also takes a plain integer (``{project: null,
    replicate: null, value: n}``). A sheet's ``{project, replicate}`` has no ``value`` yet and is
    resolved by `study.complete`. ``storage`` is ``"auto"`` only before completion.

    ``birth_years`` (a `BirthYearModel` with ``method: forward``, opt-in) draws birth years during
    the run and lets mating read ``"age"`` (`Population`); when null it is left out of the dict,
    so specs without it are unchanged.

    ``target_sizes`` (a `SizeTrajectory`, opt-in) gives the target size of each generation
    (`Population`); when null it is left out of the dict.

    ``mutation_rate`` (de novo mutation, `Population`) is a probability or a list of per-site
    probabilities; null or 0 (the default) means no mutation and is left out of the dict, so
    specs without mutation are unchanged.

    ``skip`` lists the modules the population does not run (`Population`, ``skip=``); when null
    it is left out of the dict, so specs without it are unchanged.

    ``profile`` (written by `study.complete` from ``population.profile``, `profiles.study`) is the
    population profile the rest was expanded from: ``{ref, n_per_generation, params,
    provenance}``. It is provenance, not identity (the population node and the seed are taken
    without it); when null it is left out of the dict.
    """

    schema: Literal["psgs.population/1"] = POPULATION_SCHEMA
    genome: GenomeSpec | None
    founders: FounderSpec
    traits: Architecture = field(default_factory=Architecture)
    mating: Mating | YearlyMating = field(default_factory=Mating)
    structure: Structure | None = None
    deme_map: Any = None
    seed: SeedSpec
    schedule: tuple[PhaseSpec, ...] = ()
    added_traits: tuple[AddedTrait, ...] = ()
    storage: Literal["auto", "mosaic", "dense"] = "auto"
    storage_options: dict[str, Any] = field(default_factory=dict)
    keep_genotypes: int | Literal["all"] | None = None
    founder_draw: int | None = None
    pedigree: Any = None
    birth_years: BirthYearModel | None = None
    target_sizes: SizeTrajectory | None = None
    mutation_rate: Any = None
    profile: dict[str, Any] | None = None
    skip: tuple[str, ...] | None = None

    def validate(self):
        _check_deme_map(self.deme_map)
        if self.skip is not None:
            from ..simulation.population import resolve_skip

            resolve_skip(self.skip)
        if self.genome is None and "genome" not in (self.skip or ()) \
                and "pedigree_only" not in (self.skip or ()):
            raise ValueError("genome is required unless skip names the genome module")
        if self.profile is not None:
            _check_profile_block(self.profile, "profile", ("ref", "n_per_generation", "params",
                                                           "provenance"))
        if self.mutation_rate is not None:
            from ..genome.mutation import mutation_rate

            mutation_rate(self.mutation_rate)
        if self.birth_years is not None:
            if self.birth_years.method != "forward":
                raise ValueError("birth_years drawn during the run need method: forward")
            if self.pedigree is not None:
                raise ValueError("birth_years drawn during the run are not available on a "
                                 "designed pedigree")
        if self.founder_draw is not None and self.founder_draw < 0:
            raise ValueError(f"founder_draw must be >= 0, got {self.founder_draw}")
        if self.pedigree is not None:
            from ..simulation.designed import read_pedigree

            read_pedigree(self.pedigree)
        if self.keep_genotypes is not None and self.keep_genotypes != "all" \
                and self.keep_genotypes < 1:
            raise ValueError(f"keep_genotypes must be null, 'all' or an int >= 1, got "
                             f"{self.keep_genotypes!r}")
        names = list(self.traits.trait_names)
        for i, a in enumerate(self.added_traits):
            if a.after is not None and a.after > len(self.schedule):
                raise ValueError(f"added_traits[{i}].after is {a.after} but the schedule has "
                                 f"{len(self.schedule)} phases")
            if a.trait.name in names:
                raise ValueError(f"added_traits[{i}] repeats the trait name {a.trait.name!r}")
            names.append(a.trait.name)

    @classmethod
    def from_dict(cls, data: Mapping, *, _loc: str | None = None) -> "PopulationSpec":
        if isinstance(data, Mapping) and _is_int(data.get("seed")):
            data = {**data, "seed": {"project": None, "replicate": None, "value": data["seed"]}}
        return super().from_dict(data, _loc=_loc)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if out.get("birth_years") is None:
            out.pop("birth_years", None)
        if out.get("target_sizes") is None:
            out.pop("target_sizes", None)
        if out.get("mutation_rate") in (None, 0, 0.0):
            out.pop("mutation_rate", None)
        if out.get("profile") is None:
            out.pop("profile", None)
        if not out.get("skip"):
            out.pop("skip", None)
        return out

    @property
    def n_generations(self) -> int:
        """Generations after the run, founders included."""
        return n_generations(self.to_dict())


class UnrelatedSpec(Spec):
    """`Cohort.unrelated`: keep a subset with no pair above ``max_kinship``."""

    max_kinship: float = 0.05
    base_generation: Literal["auto"] | int | None = "auto"

    def validate(self):
        if not 0 <= self.max_kinship <= 1:
            raise ValueError(f"max_kinship must be in [0, 1], got {self.max_kinship}")


def _check_profile_block(block, where: str, keys) -> None:
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping, got {block!r}")
    extra = sorted(set(block) - set(keys))
    if extra:
        raise ValueError(f"{where}: unknown keys {extra}; allowed: {', '.join(keys)}")
    if block.get("provenance") is None:
        raise ValueError(f"{where}: a profile reference is expanded by study.complete; complete "
                         "the study first")


def ascertain_design(a):
    """The design an ``ascertain`` value draws with: the stage-language dict of a profile
    (``{profile, ..., design, provenance}``, as completion writes it), else the value itself (a
    probability, a design dict or None)."""
    if isinstance(a, Mapping) and "profile" in a:
        return a["design"]
    return a


def _design_dict(a) -> dict:
    """The canonical dict of an ascertainment design given as a dict, YAML text or a preset name
    (`cohort.ascertainment.Ascertainment`; names are those of `cohort.sampling.DESIGNS`)."""
    from ..cohort.ascertainment import Ascertainment
    from ..cohort.sampling import DESIGNS, SamplingDesign, as_ascertainment

    if isinstance(a, str):
        if "\n" in a or ":" in a:
            return Ascertainment.from_yaml(a).to_dict()
        if a not in DESIGNS:
            raise ValueError(f"ascertain names {a!r}, which is not a preset design "
                             f"(presets: {sorted(DESIGNS)}); give a probability, a design as a "
                             "dict or YAML, or a preset name")
        return SamplingDesign.preset(a).to_ascertainment().to_dict()
    if "profile" in a:
        # an ascertainment profile, expanded by `study.complete` (`profiles.study`): its design is
        # what is drawn; the reference, parameters and provenance are kept beside it
        if a.get("design") is None or a.get("provenance") is None:
            raise ValueError(f"ascertain names the profile {a['profile']!r}, which study.complete "
                             "expands; complete the study first")
        return {**a, "design": as_ascertainment(dict(a["design"])).to_dict()}
    if "ascertainment" in a and len(a) == 1:
        a = a["ascertainment"]
    return as_ascertainment(dict(a)).to_dict()


class CohortSpec(Spec):
    """A named set of individuals; see the module docstring. In dicts the key ``source`` is
    written ``from``."""

    source: str | None = None
    generations: tuple[int, ...] | None = None
    unrelated: UnrelatedSpec | None = None
    ascertain: float | dict[str, Any] | str | None = None
    with_parents: bool = False
    n: int | None = None
    seed_key: int = 0

    def validate(self):
        if self.n is not None and self.n < 0:
            raise ValueError(f"n must be >= 0, got {self.n}")
        a = self.ascertain
        if isinstance(a, float):
            if not 0 <= a <= 1:
                raise ValueError(f"ascertain must be a probability, got {a}")
        elif a is not None:
            # a design: kept as its canonical dict, so that the study's digest follows the design
            # (a preset name is expanded, so the digest does not follow later edits of the preset)
            object.__setattr__(self, "ascertain", _design_dict(a))
        if self.seed_key < 0:
            raise ValueError(f"seed_key must be >= 0, got {self.seed_key}")
        if self.generations is not None and len(set(self.generations)) != len(self.generations):
            raise ValueError(f"generations lists a generation twice: {list(self.generations)}")

    @classmethod
    def from_dict(cls, data: Mapping, *, _loc: str | None = None) -> "CohortSpec":
        if isinstance(data, Mapping) and "from" in data:
            if "source" in data:
                raise SpecError(f"{_loc or cls.__name__}: give 'from', not 'source'")
            data = {("source" if k == "from" else k): v for k, v in data.items()}
        elif isinstance(data, Mapping) and "source" in data:
            raise SpecError(f"{_loc or cls.__name__}: unknown key 'source'; the key is 'from'")
        return super().from_dict(data, _loc=_loc)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        return {("from" if k == "source" else k): v for k, v in out.items()}


class MeasurementSpec(Spec):
    """One requested measurement (``id``, ``quantity``, where it is taken and its arguments)."""

    id: str
    quantity: Any
    on: dict[str, Any]
    args: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not self.id:
            raise ValueError("id must be a non-empty string")
        if not isinstance(self.quantity, (str, dict)) or not self.quantity:
            raise ValueError(f"quantity must be a non-empty string or dict, got {self.quantity!r}")
        keys = set(self.on)
        if keys not in ({"generation"}, {"cohort"}):
            raise ValueError("on must have exactly one key, 'generation' or 'cohort', got "
                             f"{sorted(keys)}")
        if "generation" in keys:
            g = self.on["generation"]
            ok = g == "each" or _is_int(g) or (isinstance(g, (list, tuple)) and g
                                               and all(map(_is_int, g)))
            if not ok:
                raise ValueError("on.generation must be 'each', an int or a non-empty list of "
                                 f"ints, got {g!r}")
        elif not isinstance(self.on["cohort"], str):
            raise ValueError(f"on.cohort must be a cohort name, got {self.on['cohort']!r}")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class RecordSpec(Spec, abstract=True):
    """One named record of a cohort; the kinds are `GrmRecord`, `GrmPartitionRecord`,
    `SumstatsRecord`, `LdScoresRecord` and `LdBlocksRecord` (``kind: grm`` and so on in dicts)."""

    on: dict[str, Any]
    args: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        from ..quantities.estimators import _normalize

        if set(self.on) != {"cohort"} or not isinstance(self.on["cohort"], str):
            raise ValueError(f"on must be {{cohort: <name>}}, got {self.on!r}")
        _normalize({"kind": type(self).kind, "on": self.on, "args": self.args}, "record")


class GrmRecord(RecordSpec, kind="grm"):
    """A relationship matrix (args: component, sites, alpha, label, depth; for component ``rdr``
    also imputed and min_theta_perp, which build the RDR matrices from imputed parents)."""


class GrmPartitionRecord(RecordSpec, kind="grm_partition"):
    """One GRM per class of a SNP partition (args: partition (required), names, rest, alpha,
    prefix, ld_window_cm, block_size); ``estimator.greml`` fits them with their SNP counts and
    reports ``enrichment[<class>]``."""


class SumstatsRecord(RecordSpec, kind="sumstats"):
    """Per-site association statistics (args: trait, design, covariates, pcs, sites)."""


class LdScoresRecord(RecordSpec, kind="ld_scores"):
    """LD Scores of the cohort as a reference panel (args: window_cm, sites)."""


class LdBlocksRecord(RecordSpec, kind="ld_blocks"):
    """Dense within-block LD of the cohort as a reference panel (args: block_cm, ...)."""


#: The options of `io.export_bundle` an export may set (the rest of its arguments are the node's).
EXPORT_OPTIONS = ("id_prefix", "fid", "by_chromosome", "genotype_format", "ibd_min_kinship",
                  "label_min_kinship", "relatives", "block_size", "person")


class ExportSpec(Spec):
    """One bundle export of a cohort (``{cohort, traits, options}``): the bundle `io.export_bundle`
    writes (the format h2est reads). ``traits`` are the traits exported (``null``: all), ``options``
    are bundle options (`EXPORT_OPTIONS`). An export reads the genotypes and the trait values of
    the generations of its cohort, which the retention counts."""

    cohort: str
    traits: Any = None
    options: dict[str, Any] = field(default_factory=dict)

    def validate(self):
        if not isinstance(self.cohort, str) or not self.cohort:
            raise ValueError(f"cohort must be a cohort name, got {self.cohort!r}")
        t = self.traits
        if t is not None and not (isinstance(t, str) or (
                isinstance(t, (list, tuple)) and all(isinstance(x, str) for x in t))):
            raise ValueError(f"traits must be a trait name, a list of names or null, got {t!r}")
        bad = set(self.options) - set(EXPORT_OPTIONS)
        if bad:
            raise ValueError(f"options: {sorted(bad)} are not bundle options of a node "
                             f"(allowed: {list(EXPORT_OPTIONS)})")


class ToolSpec(Spec):
    """The tool and the behavior version of each node kind that produced a complete spec."""

    name: Literal["popstatgensim"] = "popstatgensim"
    behavior: dict[str, int]


class StudySpec(Spec):
    """A population, cohorts sampled from it and measurements on them (``psgs.study/1``)."""

    schema: Literal["psgs.study/1"] = STUDY_SCHEMA
    population: PopulationSpec
    draws: DrawsSpec = field(default_factory=DrawsSpec)
    redraw: tuple[str, ...] = ()
    redraw_traits: tuple[str, ...] = ()
    cohorts: dict[str, CohortSpec] = field(default_factory=dict)
    records: dict[str, RecordSpec] = field(default_factory=dict)
    measurements: tuple[MeasurementSpec, ...] = ()
    exports: tuple[ExportSpec, ...] = ()
    simulation: dict[str, Any] | None = None
    tool: ToolSpec | None = None

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        if out.get("simulation") is None:
            out.pop("simulation", None)  # optional: a study without it keeps its digest
        if not self.exports:
            del out["exports"]      # optional section: a study without it keeps its digest
        if not self.redraw_traits:
            del out["redraw_traits"]   # written by `complete` when a traits redraw covers traits
        return out

    def validate(self):
        if self.simulation is not None:
            _check_profile_block(self.simulation, "simulation",
                                 ("ref", "n_cohort", "cohort", "population", "ascertainment",
                                  "provenance"))
        bad = [r for r in self.redraw if r not in REDRAW_LEVELS]
        if bad or len(set(self.redraw)) != len(self.redraw):
            raise ValueError(f"redraw lists each of {list(REDRAW_LEVELS)} at most once, got "
                             f"{list(self.redraw)}")
        for name, c in self.cohorts.items():
            if not name:
                raise ValueError("a cohort name must be non-empty")
            if c.source is not None and c.source not in self.cohorts:
                raise ValueError(f"cohorts[{name!r}].from names {c.source!r}, which is not a "
                                 f"cohort; cohorts: {sorted(self.cohorts)}")
        for name in self.cohorts:  # cycles
            seen, cur = [name], self.cohorts[name].source
            while cur is not None:
                if cur in seen:
                    raise ValueError(f"cohorts derive from each other in a cycle: "
                                     f"{' -> '.join(seen + [cur])}")
                seen.append(cur)
                cur = self.cohorts[cur].source
        for name, r in self.records.items():
            if not name:
                raise ValueError("a record name must be non-empty")
            if r.on["cohort"] not in self.cohorts:
                raise ValueError(f"records[{name!r}].on.cohort names {r.on['cohort']!r}, which is "
                                 f"not a cohort; cohorts: {sorted(self.cohorts)}")
        for i, e in enumerate(self.exports):
            if e.cohort not in self.cohorts:
                raise ValueError(f"exports[{i}].cohort names {e.cohort!r}, which is not a "
                                 f"cohort; cohorts: {sorted(self.cohorts)}")
        ids = [m.id for m in self.measurements]
        for i, m in enumerate(self.measurements):
            _check_estimator(i, m, self.records)
            if ids.index(m.id) != i:
                raise ValueError(f"measurements[{i}]: the id {m.id!r} is used twice")
            c = m.on.get("cohort")
            if c is not None and c not in self.cohorts:
                raise ValueError(f"measurements[{i}].on.cohort names {c!r}, which is not a "
                                 f"cohort; cohorts: {sorted(self.cohorts)}")


def _check_estimator(i: int, m: "MeasurementSpec", records: Mapping) -> None:
    """An estimator measurement is on a cohort and names records that exist."""
    from ..quantities.grammar import parse
    from ..quantities.registry import FUNCTIONS

    try:
        q = parse(m.quantity)
    except ValueError:
        return                                       # reported by `complete` with its location
    f = FUNCTIONS.get(q["stat"])
    if f is None or not f.rows:
        return
    if "cohort" not in m.on:
        raise ValueError(f"measurements[{i}]: an estimator is requested on a cohort "
                         "(on: {cohort: <name>})")
    opts = {**{k: v for k, v in q.items() if k not in ("stat", "args")}, **m.args}
    for arg in f.records:
        v = opts.get(arg)
        for ref in (v if isinstance(v, (list, tuple)) else [] if v is None else [v]):
            if isinstance(ref, str) and ref not in records:
                raise ValueError(f"measurements[{i}].{arg} names the record {ref!r}; records: "
                                 f"{sorted(records)}")


def n_generations(population: Mapping) -> int:
    """Generations after the whole schedule has run, founders included, from a population dict."""
    ped = population.get("pedigree")
    if ped is not None:
        from ..simulation.designed import read_pedigree

        base = read_pedigree(ped).n_generations
    else:
        base = 1
    return base + sum(int(p["generations"]) for p in population.get("schedule") or ())


def effective_phases(population: Mapping) -> list[dict]:
    """The mating model and structure in force during each phase of ``schedule``.

    Takes a population dict (complete or not) and returns, for each phase, ``{"generations",
    "mating", "structure", "first_generation"}`` where ``mating`` and ``structure`` are the dicts
    in force while the phase runs (a phase's override if it has one, else the latest earlier
    one, else the population's own) and ``first_generation`` is the index of the first
    generation the phase makes. A structure of ``None`` means none was given (the founders' demes
    or one deme apply).
    """
    mating, structure = population.get("mating"), population.get("structure")
    out, g = [], n_generations({**population, "schedule": ()})
    for ph in population.get("schedule") or ():
        if ph.get("mating") is not None:
            mating = ph["mating"]
        if ph.get("structure") is not None:
            structure = ph["structure"]
        out.append({"generations": int(ph["generations"]), "mating": mating,
                    "structure": structure, "first_generation": g})
        g += int(ph["generations"])
    return out
