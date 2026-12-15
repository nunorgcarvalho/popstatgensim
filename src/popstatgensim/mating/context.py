"""What mating reads (:class:`MatingContext`) and what it returns (:class:`MatingResult`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.errors import MissingDataError
from ..core.rng import Streams

__all__ = ["MatingContext", "MatingResult"]


def _split_source(key: str) -> tuple[str, str | None]:
    trait, _, comp = key.partition(".")
    return trait, (comp or None)


class MatingContext:
    """The adults of one generation, as mating sees them.

    Built from plain arrays plus the population's tables, so tests and the ``Population``
    orchestrator construct it the same way. :meth:`from_tables` does the usual construction from
    an :class:`~popstatgensim.population.Individuals` table (including the migration step).

    Parameters
    ----------
    individuals : (n,) int
        Global indices of the adults.
    sex : (n,) int
        0 female, 1 male.
    mating_deme : (n,) int
        Deme each adult mates in, ``0..D-1`` (all 0 without structure).
    sizes : (D,) int
        Offspring each mating deme must produce.
    generation : int
        Index of the offspring generation being made (>= 1); keys the random streams
        ``("mating", generation, deme)`` and ``("sex", generation, deme)``.
    streams : Streams
    values : TraitValues, optional
        Needed when assortment or fertility read traits.
    pedigree : Pedigree, optional
        Needed for ``avoid_relatives``; built lazily from ``table`` (and ``unions``) when omitted.
    table, unions : Individuals, Unions, optional
        Source of a lazily built pedigree.
    birth_deme : (n,) int, optional
        Recorded in diagnostics only.
    sources : dict of str to (N,) float array, optional
        Named per-individual values that are not traits, indexed by global index like the trait
        values (``N`` at least the largest adult index + 1), readable by :meth:`values_of` under
        their name. ``Population`` gives ``{"age": ...}`` when it draws birth years during the
        run (``Population(birth_years=...)``), so ``Assortment(on={"edu": 1.0, "age": 1.0})``
        can match partners on age. None (default): trait values only.
    coords : (D, 2) float array, optional
        Coordinates of the demes; `YearlyMating` reads an adult's ``"x"`` and ``"y"`` as those of
        its mating deme.
    """

    def __init__(self, *, individuals, sex, mating_deme, sizes, generation: int, streams: Streams,
                 values=None, pedigree=None, table=None, unions=None, birth_deme=None,
                 sources=None, births: str = "fixed", coords=None) -> None:
        self.individuals = np.ascontiguousarray(individuals, dtype=np.int64)
        n = self.individuals.size
        self.sex = np.ascontiguousarray(sex, dtype=np.int8)
        self.mating_deme = np.ascontiguousarray(mating_deme, dtype=np.int32)
        self.sizes = np.ascontiguousarray(sizes, dtype=np.int64)
        if self.sex.shape != (n,) or self.mating_deme.shape != (n,):
            raise ValueError("sex and mating_deme must have one entry per adult")
        if not np.isin(self.sex, (0, 1)).all():
            raise ValueError("sex must be 0 (female) or 1 (male)")
        if self.sizes.ndim != 1 or self.sizes.size == 0 or (self.sizes < 0).any():
            raise ValueError("sizes must be a non-empty 1-d array of non-negative counts")
        if n and (self.mating_deme.min() < 0 or self.mating_deme.max() >= self.sizes.size):
            raise ValueError(f"mating_deme must be in 0..{self.sizes.size - 1}")
        if int(generation) < 0:
            raise ValueError("generation must be >= 0")
        self.generation = int(generation)
        self.streams = streams
        self.values = values
        self._pedigree = pedigree
        self._table = table
        self._unions = unions
        self.birth_deme = None if birth_deme is None else np.asarray(birth_deme, dtype=np.int32)
        self.sources = {} if sources is None else dict(sources)
        self.births = str(births)
        self.coords = None if coords is None else np.asarray(coords, dtype=np.float64)
        for name in self.sources:
            if not isinstance(name, str) or not name or "." in name:
                raise ValueError(f"source names must be non-empty strings without '.', got {name!r}")

    @classmethod
    def from_tables(cls, individuals, streams: Streams, *, values=None, structure=None,
                    unions=None, parents_generation: int = -1, pedigree=None,
                    birth_deme=None, sources=None, coords=None) -> "MatingContext":
        """Context for mating one generation of an :class:`Individuals` table.

        The adults are generation ``parents_generation`` (default: the latest). With a
        ``structure``, each adult's mating deme is drawn from its birth deme's migration row
        with the stream ``("migration", g)``, ``g`` the offspring generation, and the deme sizes
        come from the structure (`Structure.births_for`: fixed, or following the adults mating in
        each deme; under ``births="unions"`` only their total, which `Mating.pair` allocates). Without one, the population is one deme and keeps its size.

        ``birth_deme`` (one entry per adult) overrides the table's ``deme`` column as the birth
        deme the structure sees: the population passes the adults' demes renumbered onto a new
        structure when the structure changes between runs (see ``Population.run``'s
        ``deme_map``).
        """
        rows = individuals.generation_slice(parents_generation)
        idx = np.arange(rows.start, rows.stop, dtype=np.int64)
        g = int(individuals.generation[rows.start]) + 1
        if birth_deme is None:
            birth = np.asarray(individuals.deme[rows])
        else:
            birth = np.asarray(birth_deme)
            if birth.shape != (idx.size,) or (birth.size and birth.dtype.kind not in "iu"):
                raise ValueError(f"birth_deme must be an integer array with one entry per adult "
                                 f"({idx.size})")
            if birth.size and birth.min() < 0:
                raise ValueError("birth_deme must be >= 0")
        births = "fixed"
        if structure is None:
            mating, sizes = np.zeros(idx.size, np.int32), np.array([idx.size])
        else:
            if birth.size and birth.max() >= structure.n_demes:
                raise ValueError(f"adults were born in deme {int(birth.max())}, but the structure "
                                 f"has only {structure.n_demes} demes")
            mating = structure.migrate(birth, streams.get("migration", g))
            sizes = structure.births_for(mating)
            births = structure.births
        return cls(individuals=idx, sex=individuals.sex[rows], mating_deme=mating, sizes=sizes,
                   generation=g, streams=streams, values=values, pedigree=pedigree,
                   table=individuals, unions=unions, birth_deme=birth, sources=sources,
                   births=births, coords=coords)

    @property
    def n(self) -> int:
        return int(self.individuals.size)

    @property
    def n_demes(self) -> int:
        return int(self.sizes.size)

    @property
    def pedigree(self):
        """The pedigree (built on first use from ``table`` and ``unions`` when not given)."""
        if self._pedigree is None:
            if self._table is None:
                raise MissingDataError("this mating needs the pedigree (avoid_relatives); give "
                                       "MatingContext a pedigree or the individual table")
            from ..population.pedigree import Pedigree
            self._pedigree = Pedigree.from_individuals(self._table, self._unions)
        return self._pedigree

    def values_of(self, source: str) -> np.ndarray:
        """(n,) float64 values of ``"trait"`` (observed value) or ``"trait.component"`` for the
        adults, or of a named source of ``sources`` (e.g. ``"age"``)."""
        if source in self.sources:
            if self.values is not None and source in self.values.traits():
                raise ValueError(f"{source!r} is both a trait and a named source of the mating "
                                 "context; rename the trait")
            v = np.asarray(self.sources[source], dtype=np.float64)[self.individuals]
            bad = ~np.isfinite(v)
            if bad.any():
                raise MissingDataError(f"{int(bad.sum())} adults have no finite value of {source!r}")
            return v
        if self.values is None:
            raise MissingDataError(f"mating reads {source!r}, but the context has no trait values")
        trait, comp = _split_source(source)
        v = np.asarray(self.values.get(trait, comp, individuals=self.individuals), dtype=np.float64)
        bad = ~np.isfinite(v)
        if bad.any():
            raise MissingDataError(f"{int(bad.sum())} adults have no finite value of {source!r}")
        return v

    def __repr__(self) -> str:
        return (f"MatingContext(n={self.n}, generation={self.generation}, "
                f"demes={self.n_demes}, sizes_total={int(self.sizes.sum())})")


@dataclass(frozen=True)
class MatingResult:
    """The unions and offspring of one generation.

    Union rows (``u`` of them, in the order they were formed: deme by deme, round by round):
    ``union_mother``, ``union_father`` (int64 global indices), ``union_round`` (int32, 0-based),
    ``union_deme`` (int32 mating deme, -1 for unions of a pooled group), ``union_n_offspring``
    (int32; unions without offspring are kept).

    Offspring (``n`` of them, ordered by deme): ``mother``, ``father`` (int64), ``union`` (int64
    row of the union arrays above), ``sex`` (int8), ``deme`` (int32), and, when the mating model
    makes twins (`mating.Twins`), ``co_twin`` (int64 position of the co-twin in this generation,
    -1 for none) and ``twin_mz`` (int8: 1 identical, 0 fraternal, -1 not a twin); both None
    otherwise.

    A model that runs through years (`YearlyMating`) also gives ``birth_year`` (the children's
    birth years, float64), ``history`` (a `population.MatePairHistory` of every mate-pair spell),
    and ``adult_birth_year`` (the adults' birth years, when they had none and the model drew
    them), and ``birth_year_mating`` (the children's birth years in their parents' calendar, when
    the recorded ones differ: ``YearlyMating(birth_years="stationary")``); all are None from
    `Mating`.

    ``diagnostics`` is a JSON-safe dict: per deme the counts of adults by sex, per round the
    proposed and formed pairs, constraint rejections, drops and realized correlation, the offspring
    allocation report, and any pooling of demes that lacked a sex.
    """

    generation: int
    union_mother: np.ndarray
    union_father: np.ndarray
    union_round: np.ndarray
    union_deme: np.ndarray
    union_n_offspring: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    union: np.ndarray
    sex: np.ndarray
    deme: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    co_twin: np.ndarray | None = None
    twin_mz: np.ndarray | None = None
    birth_year: np.ndarray | None = None
    adult_birth_year: np.ndarray | None = None
    history: object | None = None
    birth_year_mating: np.ndarray | None = None

    @property
    def n_unions(self) -> int:
        return int(self.union_mother.size)

    @property
    def n_offspring(self) -> int:
        return int(self.mother.size)

    @property
    def edges(self) -> np.ndarray:
        """(u, 2) int64 mate pairs (mother, father)."""
        return np.column_stack([self.union_mother, self.union_father])

    def append_to(self, individuals, unions) -> slice:
        """Append the unions, then the offspring, to the population tables.

        Returns the offspring's global index range. Union indices are offset by the number of
        unions already in the table.
        """
        if individuals.n_generations != self.generation:
            raise ValueError(f"this result makes generation {self.generation}, but the table has "
                             f"{individuals.n_generations} generations")
        u0 = unions.n
        unions.append(mother=self.union_mother, father=self.union_father,
                      generation=self.generation, n_offspring=self.union_n_offspring,
                      round=self.union_round)
        attrs = None
        if self.co_twin is not None:
            from .twins import CO_TWIN_ATTR, TWIN_MZ_ATTR

            start = individuals.n
            co = np.asarray(self.co_twin, dtype=np.int64)
            attrs = {CO_TWIN_ATTR: np.where(co >= 0, co + start, -1),
                     TWIN_MZ_ATTR: np.asarray(self.twin_mz, dtype=np.int8)}
        return individuals.append(sex=self.sex, mother=self.mother, father=self.father,
                                  union=self.union + u0, deme=self.deme, attrs=attrs)
