"""The individual table and the union (mating) table, over all generations.

Individuals are identified by a global index ``i`` (int64). Founders are ``0..N0-1`` and each
later generation is one contiguous block appended after the previous one: every call to
:meth:`Individuals.append` adds exactly one generation. Because of that, any individual that
already exists belongs to an earlier generation than the one being appended, so "parents come
from an earlier generation" holds by construction.

All column accessors return read-only views of the filled rows; a view taken before a later
append keeps showing correct values for its rows.
"""

from __future__ import annotations

import operator

import numpy as np

from ..core._table import Table, missing_value
from ..core.errors import PedigreeError

__all__ = ["Individuals", "Unions"]

_INDIVIDUAL_COLUMNS = {
    "generation": np.int32,
    "sex": np.int8,
    "mother": np.int64,
    "father": np.int64,
    "union": np.int64,
    "deme": np.int32,
}
_UNION_COLUMNS = {
    "mother": np.int64,
    "father": np.int64,
    "generation": np.int32,
    "n_offspring": np.int32,
    "round": np.int32,
}


def _ints(name: str, values, n: int | None = None, dtype=np.int64) -> np.ndarray:
    """Validate an integer column (a scalar is broadcast when ``n`` is given)."""
    a = np.asarray(values)
    if a.size == 0:
        a = a.astype(dtype)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integers, got dtype {a.dtype}")
    if n is not None and a.ndim == 0:
        a = np.full(n, a)
    if a.ndim != 1 or (n is not None and a.shape[0] != n):
        want = f"({n},)" if n is not None else "1-d"
        raise ValueError(f"{name} must have shape {want}, got {a.shape}")
    info = np.iinfo(dtype)
    if a.size and (a.min() < info.min or a.max() > info.max):
        raise ValueError(f"{name} has values outside the range of {np.dtype(dtype)}")
    return a.astype(dtype)


def _as_index(individuals, n: int) -> np.ndarray:
    """Global indices (int64, 1-d) from an int array, a boolean mask, a slice or None (all)."""
    if individuals is None:
        return np.arange(n, dtype=np.int64)
    if isinstance(individuals, slice):
        return np.arange(n, dtype=np.int64)[individuals]
    a = np.atleast_1d(np.asarray(individuals))
    if a.dtype == bool:
        if a.shape != (n,):
            raise ValueError(f"a boolean mask of individuals must have shape ({n},), got {a.shape}")
        return np.flatnonzero(a)
    if a.size == 0:
        return np.empty(0, np.int64)
    if a.dtype.kind not in "iu" or a.ndim != 1:
        raise TypeError(f"individuals must be a 1-d array of global indices, got {a.dtype} {a.shape}")
    if a.min() < 0 or a.max() >= n:
        raise IndexError(f"individual index out of range: global indices run 0..{n - 1}")
    return a.astype(np.int64, copy=False)


class Individuals:
    """Append-only struct of arrays over all generations. Row ``i`` is global individual ``i``.

    Columns (read-only views, length ``n``):

    ``generation`` (int32, 0 for founders), ``sex`` (int8: 0 female, 1 male), ``mother`` and
    ``father`` (int64 global index, -1 for founders), ``union`` (int64 row of
    :class:`Unions` that produced the individual, -1 for founders), ``deme`` (int32, 0 without
    structure), and ``attrs``, a dict of extra per-individual columns such as coordinates.
    """

    def __init__(self) -> None:
        self._t = Table(_INDIVIDUAL_COLUMNS)
        self._attrs: list[str] = []
        self._starts = [0]  # generation g occupies rows starts[g]:starts[g+1]

    # --- columns -------------------------------------------------------------------------------

    @property
    def n(self) -> int:
        return self._t.n

    def __len__(self) -> int:
        return self._t.n

    generation = property(lambda self: self._t.column("generation"))
    sex = property(lambda self: self._t.column("sex"))
    mother = property(lambda self: self._t.column("mother"))
    father = property(lambda self: self._t.column("father"))
    union = property(lambda self: self._t.column("union"))
    deme = property(lambda self: self._t.column("deme"))

    @property
    def attrs(self) -> dict[str, np.ndarray]:
        """Extra columns, as read-only views (add or update them with :meth:`add_attr`)."""
        return {name: self._t.column(name) for name in self._attrs}

    # --- generations ---------------------------------------------------------------------------

    @property
    def n_generations(self) -> int:
        return len(self._starts) - 1

    @property
    def generation_sizes(self) -> np.ndarray:
        """(n_generations,) int64 number of individuals in each generation."""
        return np.diff(np.asarray(self._starts, dtype=np.int64))

    def generation_slice(self, g: int) -> slice:
        """Global index range of generation ``g``; negative ``g`` counts from the latest."""
        n_gen = self.n_generations
        g = operator.index(g)
        if not -n_gen <= g < n_gen:
            raise IndexError(f"generation {g} does not exist; there are {n_gen} generations")
        g %= n_gen
        return slice(self._starts[g], self._starts[g + 1])

    # --- growth --------------------------------------------------------------------------------

    def append(self, *, sex, mother, father, union, deme, attrs=None) -> slice:
        """Append one generation and return its global index range.

        Parameters
        ----------
        sex : (n,) int array of 0 (female) / 1 (male)
        mother, father : (n,) int arrays of global indices; -1 (all) for founders
        union : (n,) int array of :class:`Unions` rows; -1 for founders
        deme : (n,) int array, or a scalar for all
        attrs : dict of name -> (n,) array, optional
            Extra columns. A new name is filled with NaN (float) or -1 (signed int) for earlier
            rows; an existing name left out is filled the same way for the new rows.

        Raises
        ------
        PedigreeError
            If a parent does not exist or has the wrong sex, founders have parents, or the
            columns are inconsistent. Nothing is appended in that case.
        """
        g = self.n_generations
        where = f"generation {g}"
        try:
            s = _ints("sex", sex, dtype=np.int8)
            n = s.shape[0]
            cols = {"generation": np.full(n, g, np.int32), "sex": s, "mother": _ints("mother", mother, n),
                    "father": _ints("father", father, n), "union": _ints("union", union, n),
                    "deme": _ints("deme", deme, n, np.int32)}
        except (TypeError, ValueError) as e:
            raise PedigreeError(f"{where}: {e}") from None
        if n == 0:
            raise PedigreeError(f"{where}: a generation needs at least one individual")
        if not np.isin(s, (0, 1)).all():
            raise PedigreeError(f"{where}: sex must be 0 (female) or 1 (male)")
        if (cols["deme"] < 0).any():
            raise PedigreeError(f"{where}: deme must be >= 0")
        if g == 0:
            for name in ("mother", "father", "union"):
                if (cols[name] != -1).any():
                    raise PedigreeError(f"founders (generation 0) must have {name} = -1")
        else:
            sexes = self._t.raw("sex")
            for name, want, label in (("mother", 0, "female"), ("father", 1, "male")):
                p = cols[name]
                bad = int(((p < 0) | (p >= self.n)).sum())
                if bad:
                    raise PedigreeError(f"{where}: {bad} {name} indices are not existing individuals "
                                        f"(0..{self.n - 1}); after the founders both parents are required")
                wrong = int((sexes[p] != want).sum())
                if wrong:
                    raise PedigreeError(f"{where}: every {name} must be {label} (sex {want}); {wrong} are not")
            if (cols["union"] < 0).any():
                raise PedigreeError(f"{where}: union must be >= 0 after the founders")
        extra, new = self._attr_columns(attrs or {}, n, where)
        for name in new:
            self._t.add_column(name, extra[name].dtype, missing_value(extra[name].dtype))
            self._attrs.append(name)
        rows = self._t.append({**cols, **extra}, n)
        self._starts.append(rows.stop)
        return rows

    def _attr_columns(self, attrs: dict, n: int, where: str):
        out, new = {}, []
        for name, values in attrs.items():
            a = self._attr_values(name, values, n, where)
            if name not in self._attrs:
                if self.n and missing_value(a.dtype) is None:
                    raise PedigreeError(f"{where}: new attribute {name!r} has dtype {a.dtype}, which "
                                        "cannot mark earlier rows as missing; use float or signed int")
                new.append(name)
            out[name] = a
        for name in self._attrs:
            if name not in out:
                fill = missing_value(self._t.raw(name).dtype)
                if fill is None:
                    raise PedigreeError(f"{where}: attribute {name!r} has no missing value for its "
                                        "dtype, so it must be given in every append")
                out[name] = fill
        return out, new

    def _attr_values(self, name, values, n, where) -> np.ndarray:
        if name in _INDIVIDUAL_COLUMNS:
            raise PedigreeError(f"attribute {name!r} would shadow a core column")
        a = np.asarray(values)
        a = np.full(n, a) if a.ndim == 0 else a
        if a.shape != (n,) or a.dtype.kind not in "biuf":
            raise PedigreeError(f"{where}: attribute {name!r} must be a numeric array of shape ({n},), "
                                f"got {a.dtype} {a.shape}")
        if name in self._attrs:
            dtype = self._t.raw(name).dtype
            if not np.can_cast(a.dtype, dtype, "same_kind"):
                raise PedigreeError(f"{where}: attribute {name!r} is {dtype}; cannot store {a.dtype}")
        return a

    def add_attr(self, name: str, values, generation: int | None = None) -> None:
        """Set an extra column for all individuals or for one generation.

        A new column is filled with its missing value (NaN or -1) outside ``generation``; an
        existing column is overwritten on those rows only.
        """
        rows = slice(0, self.n) if generation is None else self.generation_slice(generation)
        where = "all generations" if generation is None else f"generation {generation}"
        a = self._attr_values(name, values, rows.stop - rows.start, where)
        if name not in self._attrs:
            fill = missing_value(a.dtype)
            if fill is None and rows != slice(0, self.n):
                raise PedigreeError(f"new attribute {name!r} has dtype {a.dtype}, which cannot mark "
                                    "other rows as missing; use float or signed int")
            self._t.add_column(name, a.dtype, fill)
            self._attrs.append(name)
        self._t.raw(name)[rows] = a

    # --- derived accessors ---------------------------------------------------------------------

    def parents_of(self, individuals) -> np.ndarray:
        """(k, 2) int64 array of [mother, father] global indices (-1 for founders)."""
        idx = _as_index(individuals, self.n)
        out = np.empty((idx.shape[0], 2), np.int64)
        out[:, 0] = self._t.raw("mother")[idx]
        out[:, 1] = self._t.raw("father")[idx]
        return out

    def maternal_ids(self, generation: int) -> np.ndarray:
        """(n_g,) int64 maternal-sibship label per individual of a generation (equal iff same mother).

        Labels are dense, 0..k-1, ordered by the mother's global index. Founders each get their
        own label.
        """
        return self._labels(generation, "mother")

    def paternal_ids(self, generation: int) -> np.ndarray:
        """(n_g,) int64 paternal-sibship label per individual (equal iff same father)."""
        return self._labels(generation, "father")

    def sibship_ids(self, generation: int) -> np.ndarray:
        """(n_g,) int64 full-sib family label per individual (equal iff same mother and father).

        Labels are dense, 0..k-1, ordered by (mother, father). Founders each get their own label.
        """
        return self._labels(generation, "both")

    def _labels(self, generation: int, which: str) -> np.ndarray:
        rows = self.generation_slice(generation)
        m, f = self._t.raw("mother")[rows], self._t.raw("father")[rows]
        if m[0] < 0:  # founders: no parents, every individual is its own family
            return np.arange(m.shape[0], dtype=np.int64)
        key = {"mother": m, "father": f, "both": m * self.n + f}[which]
        return np.unique(key, return_inverse=True)[1].astype(np.int64).reshape(-1)

    def offspring_counts(self) -> np.ndarray:
        """(n,) int64 number of offspring of each individual (as mother or as father)."""
        m, f = self._t.raw("mother"), self._t.raw("father")
        return np.bincount(m[m >= 0], minlength=self.n) + np.bincount(f[f >= 0], minlength=self.n)

    def __repr__(self) -> str:
        return f"Individuals(n={self.n}, n_generations={self.n_generations}, attrs={self._attrs})"


class Unions:
    """One row per mating: a mother, a father, the generation of their offspring.

    Columns (read-only views, length ``u``): ``mother``, ``father`` (int64 global indices),
    ``generation`` (int32 generation index of the offspring), ``n_offspring`` (int32; unions with
    no offspring keep their row) and ``round`` (int32 matching round that formed the union, 0 for
    the first; 0 everywhere under monogamy).
    """

    def __init__(self) -> None:
        self._t = Table(_UNION_COLUMNS)

    @property
    def n(self) -> int:
        return self._t.n

    def __len__(self) -> int:
        return self._t.n

    mother = property(lambda self: self._t.column("mother"))
    father = property(lambda self: self._t.column("father"))
    generation = property(lambda self: self._t.column("generation"))
    n_offspring = property(lambda self: self._t.column("n_offspring"))
    round = property(lambda self: self._t.column("round"))

    def append(self, *, mother, father, generation, n_offspring, round=None) -> slice:
        """Append unions and return their row range.

        ``generation`` and ``round`` may be scalars; ``round`` defaults to 0. Consistency with
        the individual table is checked by :meth:`validate`.
        """
        try:
            m = _ints("mother", mother)
            u = m.shape[0]
            cols = {"mother": m, "father": _ints("father", father, u),
                    "generation": _ints("generation", generation, u, np.int32),
                    "n_offspring": _ints("n_offspring", n_offspring, u, np.int32),
                    "round": _ints("round", 0 if round is None else round, u, np.int32)}
        except (TypeError, ValueError) as e:
            raise PedigreeError(f"unions: {e}") from None
        for name, low in (("mother", 0), ("father", 0), ("generation", 1), ("n_offspring", 0), ("round", 0)):
            if (cols[name] < low).any():
                raise PedigreeError(f"unions: {name} must be >= {low}")
        return self._t.append(cols, u)

    def validate(self, individuals: Individuals) -> None:
        """Check unions against the individual table; raise :class:`PedigreeError` if inconsistent.

        Checks that union parents exist, have the right sex and precede the offspring generation;
        that every individual's union exists and has the same parents and generation; and that
        ``n_offspring`` equals the number of individuals pointing at each union.
        """
        ind, n = individuals, individuals.n
        m, f, g = self.mother, self.father, self.generation
        if ((m >= n) | (f >= n)).any():
            raise PedigreeError("unions refer to parents that are not in the individual table")
        if (ind.sex[m] != 0).any() or (ind.sex[f] != 1).any():
            raise PedigreeError("every union needs a female mother (sex 0) and a male father (sex 1)")
        if (ind.generation[m] >= g).any() or (ind.generation[f] >= g).any():
            raise PedigreeError("union parents must belong to a generation before their offspring's")
        has = ind.union >= 0
        u = ind.union[has]
        if (u >= self.n).any():
            raise PedigreeError("individuals refer to unions that do not exist")
        if (m[u] != ind.mother[has]).any() or (f[u] != ind.father[has]).any():
            raise PedigreeError("some individuals have parents that differ from their union's")
        if (g[u] != ind.generation[has]).any():
            raise PedigreeError("some individuals are in a generation that differs from their union's")
        wrong = int((np.bincount(u, minlength=self.n) != self.n_offspring).sum())
        if wrong:
            raise PedigreeError(f"{wrong} unions record n_offspring different from the number of "
                                "individuals that point at them")

    def __repr__(self) -> str:
        return f"Unions(n={self.n})"
