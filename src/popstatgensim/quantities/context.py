"""`QuantityContext`: one source (a population or a bare pedigree), one cohort, and caches.

Many requests evaluated together share one context, so a value column, a pair list or the
kinship of a pair list is computed once (integration design, section 3.6). Population-wide
columns are shared between a context and the contexts made from it by :meth:`restrict` (one per
generation for ``on: {generation: each}``); pair lists are per cohort.

With a bare `Pedigree` as the source ("exact pedigree mode") only pedigree variables work;
anything that needs trait values raises `MissingDataError`.
"""

from __future__ import annotations

import zlib

import numpy as np

from ..core.errors import MissingDataError

__all__ = ["QuantityContext"]


def _is_population(x) -> bool:
    return hasattr(x, "values") and hasattr(x, "pedigree") and hasattr(x, "individuals")


class QuantityContext:
    """Evaluation context of quantity requests.

    Parameters
    ----------
    source : Population or Pedigree
    cohort : Cohort, array of global indices, or None
        The individuals requests are evaluated on. ``None`` is every individual, marked
        ``explicit = False``: `evaluate` then measures a request that names no generation at the
        latest one (integration design, section 3.5). A cohort given, even every individual, is
        measured as it is.
    """

    def __init__(self, source, cohort=None, *, _shared: dict | None = None) -> None:
        if _is_population(source):
            self.pop, self.ped = source, None
        elif hasattr(source, "mate_edges") and hasattr(source, "kinship"):
            self.pop, self.ped = None, source
        else:
            raise TypeError("a quantity source is a Population or a Pedigree")
        #: whether the caller named the cohort (`evaluate` leaves a named cohort as it is)
        self.explicit = cohort is not None
        if cohort is None:
            ids = np.arange(self.n_population, dtype=np.int64)
        else:
            ids = np.asarray(getattr(cohort, "idx", cohort), dtype=np.int64).reshape(-1)
            if ids.size and (ids.min() < 0 or ids.max() >= self.n_population):
                raise IndexError(f"global index out of range [0, {self.n_population})")
        self.ids = ids
        self._shared = {} if _shared is None else _shared
        self._local: dict = {}

    # -- the source --------------------------------------------------------------------------

    @property
    def source(self):
        return self.pop if self.pop is not None else self.ped

    @property
    def pedigree(self):
        return self.pop.pedigree if self.pop is not None else self.ped

    @property
    def n_population(self) -> int:
        return int(self.pop.individuals.n if self.pop is not None else self.ped.n)

    @property
    def has_values(self) -> bool:
        return self.pop is not None and bool(self.pop.architecture.spec.traits)

    @property
    def values(self):
        if self.pop is None:
            raise MissingDataError("trait values are not available from a bare Pedigree "
                                   "(exact pedigree mode serves pedigree variables only)")
        return self.pop.values

    @property
    def architecture(self):
        if not self.has_values:
            raise MissingDataError("the source has no traits")
        return self.pop.architecture.spec

    def trait(self, name: str | None, *, required: bool = True) -> str | None:
        """The trait a variable refers to: ``name``, else the population's only trait."""
        if self.pop is None:
            raise MissingDataError("trait values are not available from a bare Pedigree "
                                   "(exact pedigree mode serves pedigree variables only)")
        if name is None and self.has_values:
            names = self.architecture.trait_names
            if len(names) == 1:
                name = names[0]
        if name is None:
            if required:
                raise ValueError("this request reads a trait: give trait=<name> or qualify the "
                                 "variable (edu.g)")
            return None
        if self.has_values:
            self.architecture[name]                    # KeyError for an unknown trait
        return name

    def trait_has_component(self, trait: str | None, name: str) -> bool:
        if trait is None:
            return False
        return any(c.name == name for c in self.architecture[trait].components)

    def individual_column(self, name: str) -> np.ndarray:
        if self.pop is not None:
            ind = self.pop.individuals
            if name in ("sex", "deme", "generation", "mother", "father", "union"):
                return np.asarray(getattr(ind, name))
            return np.asarray(ind.attrs[name])
        col = getattr(self.ped, name, None)
        if col is None:
            raise MissingDataError(f"the pedigree has no {name!r} column")
        return np.asarray(col)

    def role_ids(self) -> list[str]:
        """The ids of the designed pedigree's persons, in the order of the ``role`` numbers (empty
        for a population or pedigree without one)."""
        spec = self.pop._initial.get("pedigree") if self.pop is not None else None
        return [] if spec is None else [r["id"] for r in spec["individuals"]]

    def attribute_names(self) -> list[str]:
        return list(self.pop.individuals.attrs) if self.pop is not None else []

    def stream(self, name: str, *key: int) -> np.random.Generator:
        """A named random stream: the population's, or one keyed by the name for a pedigree."""
        if self.pop is not None:
            return self.pop.streams.get(name, *key)
        return np.random.default_rng([zlib.crc32(name.encode()), *map(int, key)])

    # -- caches ------------------------------------------------------------------------------

    def population_column(self, key, build) -> np.ndarray:
        """A population-wide array, built once per source and shared with restricted contexts."""
        if key not in self._shared:
            self._shared[key] = np.asarray(build(), dtype=np.float64)
        return self._shared[key]

    def cached(self, key, build):
        """A per-cohort cached object (pair lists)."""
        if key not in self._local:
            self._local[key] = build()
        return self._local[key]

    def kinship(self, a: np.ndarray, b: np.ndarray, base_generation=None) -> np.ndarray:
        ped = self.pedigree
        key = ("kinship", base_generation, a.tobytes(), b.tobytes())
        return self.cached(key, lambda: ped.kinship(a, b, base_generation))

    def parents(self, ids: np.ndarray) -> np.ndarray:
        """(k, 2) mother and father of each id (-1 unknown)."""
        ped = self.pedigree
        return np.column_stack([ped.mother[ids], ped.father[ids]])

    def birth_group(self, ids: np.ndarray) -> np.ndarray:
        """Jackknife group of each individual: the couple it was born to, itself if unknown."""
        ped = self.pedigree
        key = ped.couple_key(ids)
        n = np.int64(ped.n)
        return np.where(key >= 0, key, n * n + ids)

    def restrict(self, ids) -> "QuantityContext":
        """A context on other individuals of the same source, sharing population-wide caches."""
        return QuantityContext(self.source, ids, _shared=self._shared)

    def latest(self) -> "QuantityContext":
        """The context of the individuals of the latest generation: where a request that names
        no generation is measured (design 3.5). A source with no generation column (a bare
        pedigree that has none) is one generation, so this is the context itself."""
        def build():
            try:
                gen = np.asarray(self.individual_column("generation"))
            except MissingDataError:
                return self
            if gen.size == 0:
                return self
            return self.restrict(self.ids[gen[self.ids] == gen[self.ids].max()]) if self.ids.size else self
        return self.cached("latest", build)

    def __repr__(self) -> str:
        kind = "Population" if self.pop is not None else "Pedigree"
        return f"QuantityContext({kind}, n={self.ids.size})"
