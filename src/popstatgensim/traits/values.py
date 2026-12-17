"""Storage of per-individual trait values, by global index, across generations."""

from __future__ import annotations

import numpy as np

from ..core._table import read_only
from ..core.errors import MissingDataError
from ..population.individuals import Individuals, _as_index

__all__ = ["TraitValues"]

_RELATIONS = ("mother", "father", "parents_mean")


class TraitValues:
    """Per-individual values of every (trait, component), all generations, global index.

    Each (trait, component) is a float64 column as long as the individual table, NaN wherever it
    was never set. ``component=None`` stands for the trait's observed value ``y``. Columns grow
    by doubling as generations are added.

    Parameters
    ----------
    individuals : Individuals
        The individual table the values are indexed by; used for lengths and parent lookups.
    """

    def __init__(self, individuals: Individuals) -> None:
        self._ind = individuals
        self._cols: dict[str, dict[str | None, np.ndarray]] = {}
        self._resolver = None

    def _resolve_gens(self, individuals=None, relation: str | None = None) -> None:
        res = self._resolver
        if res is None or not res._pending_trait_gens:
            return
        if individuals is None:
            res._ensure_traits_for(None)
            return
        idx = _as_index(individuals, self._ind.n)
        if idx.size == 0:
            return
        if relation is None:
            gens = np.unique(np.asarray(self._ind.generation)[idx]).tolist()
        else:
            if relation not in _RELATIONS:
                raise ValueError(f"relation must be one of {_RELATIONS} or None, got {relation!r}")
            par = self._ind.parents_of(idx)
            p = par[par >= 0]
            if p.size == 0:
                return
            gens = np.unique(np.asarray(self._ind.generation)[p]).tolist()
        res._ensure_traits_for(gens)

    def _buffer(self, trait: str, component: str | None, create: bool = False) -> np.ndarray:
        comps = self._cols.get(trait)
        if comps is None or component not in comps:
            if not create:
                if comps is None:
                    raise MissingDataError(f"no values for trait {trait!r}; traits with values: "
                                           f"{self.traits()}")
                what = "observed value (component None)" if component is None else f"component {component!r}"
                raise MissingDataError(f"trait {trait!r} has no {what}; components with values: "
                                       f"{self.components(trait)}")
            comps = self._cols.setdefault(trait, {})
            comps[component] = np.full(max(16, self._ind.n), np.nan)
        buf, n = comps[component], self._ind.n
        if buf.shape[0] < n:
            new = np.full(max(n, 2 * buf.shape[0]), np.nan)
            new[: buf.shape[0]] = buf
            buf = comps[component] = new
        return buf

    def set_generation(self, trait: str, component: str | None, generation_slice, values) -> None:
        """Store the values of one (trait, component) for a block of individuals.

        Parameters
        ----------
        trait : str
        component : str or None
            None sets the observed value ``y``.
        generation_slice : slice or int
            Global index range, normally ``individuals.generation_slice(g)``; an int is taken as
            the generation ``g`` itself.
        values : (k,) array_like of float, or a scalar
            One value per individual in the range. Existing values there are overwritten.
        """
        if not isinstance(trait, str) or not trait:
            raise TypeError(f"trait must be a non-empty str, got {trait!r}")
        if component is not None and (not isinstance(component, str) or not component):
            raise TypeError(f"component must be None or a non-empty str, got {component!r}")
        rows = generation_slice
        if not isinstance(rows, slice):
            rows = self._ind.generation_slice(rows)
        start, stop, step = rows.indices(self._ind.n)
        if step != 1 or (rows.stop is not None and rows.stop > self._ind.n):
            raise ValueError(f"rows {rows} are not a contiguous range of the {self._ind.n} individuals")
        v = np.asarray(values, dtype=np.float64)
        k = max(stop - start, 0)
        if v.ndim == 0:
            v = np.full(k, v)
        if v.shape != (k,):
            raise ValueError(f"values for {trait!r}/{component!r} must have shape ({k},), got {v.shape}")
        self._buffer(trait, component, create=True)[start:stop] = v

    def get(self, trait: str, component: str | None = None, individuals=None,
            relation: str | None = None) -> np.ndarray:
        """Values of one (trait, component), float64, NaN where undefined.

        Parameters
        ----------
        trait : str
        component : str or None
            None returns the observed value ``y``.
        individuals : array_like of int, boolean mask, slice, or None
            Global indices; None means everyone (a read-only view is returned).
        relation : {"mother", "father", "parents_mean"} or None
            Return the value of each individual's mother, father, or the mean of the two,
            looked up through the pedigree; NaN where the parent is missing (founders) or its
            value is undefined.

        Returns
        -------
        (k,) float64 array
        """
        self._resolve_gens(individuals, relation)
        if trait not in self._cols or component not in self._cols[trait]:
            res = self._resolver
            if (res is not None and res._pending_trait_gens
                    and component in res._declared_trait_schema().get(trait, ())):
                if relation is not None and relation not in _RELATIONS:
                    raise ValueError(f"relation must be one of {_RELATIONS} or None, got {relation!r}")
                idx = _as_index(individuals, self._ind.n)
                return np.full(idx.size, np.nan, dtype=np.float64)
        buf, n = self._buffer(trait, component), self._ind.n
        if relation is None:
            if individuals is None:
                return read_only(buf[:n])
            return buf[_as_index(individuals, n)]
        if relation not in _RELATIONS:
            raise ValueError(f"relation must be one of {_RELATIONS} or None, got {relation!r}")
        parents = self._ind.parents_of(individuals)
        vals = np.where(parents >= 0, buf[np.maximum(parents, 0)], np.nan)
        if relation == "parents_mean":
            return vals.mean(axis=1)
        return np.ascontiguousarray(vals[:, 0 if relation == "mother" else 1])

    @property
    def table(self) -> Individuals:
        """The individual table the values are indexed by."""
        return self._ind

    def traits(self) -> list[str]:
        """Traits with at least one stored column, in the order they were first set."""
        names = list(self._cols)
        res = self._resolver
        if res is not None and res._pending_trait_gens:
            for t in res._declared_trait_schema():
                if t not in self._cols:
                    names.append(t)
        return names

    def components(self, trait: str) -> list[str]:
        """Named components of ``trait`` with stored values (the observed value is not listed)."""
        if trait in self._cols:
            return [c for c in self._cols[trait] if c is not None]
        res = self._resolver
        if res is not None and res._pending_trait_gens:
            schema = res._declared_trait_schema()
            if trait in schema:
                return [c for c in schema[trait] if c is not None]
        raise MissingDataError(f"no values for trait {trait!r}; traits with values: {self.traits()}")

    def has(self, trait: str, component: str | None = None) -> bool:
        """Whether values were stored for (trait, component)."""
        if component in self._cols.get(trait, {}):
            return True
        res = self._resolver
        if res is not None and res._pending_trait_gens:
            return component in res._declared_trait_schema().get(trait, ())
        return False

    def __repr__(self) -> str:
        return f"TraitValues(n={self._ind.n}, traits={self.traits()})"
