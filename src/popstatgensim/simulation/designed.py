"""Designed pedigrees: the reader of a ``psgs.pedigree/1`` spec (inventory gap G15).

A pedigree spec lists the individuals of a hand-built pedigree and, optionally, matings without
offspring::

    {"schema": "psgs.pedigree/1",
     "individuals": [{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
                     {"id": "C", "generation": 1, "mother": "A", "father": "B"}, ...],
     "matings": [["B", "D"]]}

`read_pedigree` parses it with `population.Pedigree.from_spec` (the one parser of the schema),
adds what a population needs, and returns a `DesignedPedigree`: the individuals in the order of a
population's global indices (every founder first, then each later generation in the order the spec
lists it), with sexes and parent indices. `Population.from_pedigree` builds a population on it.

Rules:

* An individual with no parents is a founder; every other individual has both parents. Founders
  form generation 0 of the population whatever ``generation`` the spec gives them (a married-in
  spouse is drawn in a later generation in a figure but is a founder here); every other
  individual's population generation is one more than its latest parent's. The spec's
  ``generation`` is kept as given (it must exceed both parents' ``generation``).
* A mother is female and a father is male. An optional ``sex`` (``"F"``/``"M"``, or 0/1) is
  checked against the roles; individuals who are neither a parent nor in a mating and give no
  sex alternate female, male in the order of the population's indices.
* ``copies: n`` (default 1) repeats the whole design as ``n`` disjoint families in one population,
  so that statistics over individuals have a sample. The individuals are ordered generation by
  generation, and within a generation family by family (the design's order inside a family); a
  copy's ids are ``<id>@<k>`` (``k`` from 0; the plain id when there is one copy). ``role`` is the
  position of an individual's id in the design (the spec's own order), the same in every copy;
  ``role_ids`` lists the ids, and ``family`` is the copy.
* ``matings`` entries are ``[id, id]`` pairs (a childless mating; one of the two is the mother
  and the other the father, decided by their sexes, and the first is the mother when neither is
  known). Matings with offspring are implied by the parents.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

import numpy as np

from ..core.errors import SpecError
from ..population.pedigree import PEDIGREE_SCHEMA, Pedigree

__all__ = ["PEDIGREE_SCHEMA", "DesignedPedigree", "read_pedigree"]



@dataclass(frozen=True)
class DesignedPedigree:
    """A validated designed pedigree, in the order of a population's global indices.

    Attributes
    ----------
    ids : tuple of str
    sex : (n,) int8, 0 female, 1 male
    generation : (n,) int, the population generation (0 for founders)
    mother, father : (n,) int64, global indices (-1 for founders)
    matings : (u, 2) int64, ``(mother, father)`` of each childless mating
    spec : dict, the normalized spec (`to_dict`)
    pedigree : `population.Pedigree`, the one design (a single copy) in the spec's own order
    copies : int, the number of disjoint replicas of the design
    role : (n,) int64, the position of each individual's id in ``role_ids``
    role_ids : tuple of str, the design's ids in the spec's own order
    family : (n,) int64, the copy (0 to ``copies - 1``) of each individual
    """

    ids: tuple[str, ...]
    sex: np.ndarray
    generation: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    matings: np.ndarray
    spec: dict
    pedigree: Pedigree | None = None
    copies: int = 1
    role: np.ndarray | None = None
    role_ids: tuple[str, ...] = ()
    family: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def n_founders(self) -> int:
        return int((self.generation == 0).sum())

    @property
    def n_generations(self) -> int:
        return int(self.generation.max()) + 1

    def rows(self, g: int) -> slice:
        """Global index range of population generation ``g``."""
        idx = np.flatnonzero(self.generation == g)
        return slice(int(idx[0]), int(idx[-1]) + 1)

    def index(self, name: str, copy: int = 0) -> int:
        """Global index of the individual with spec id ``name`` in copy ``copy``."""
        if not 0 <= copy < self.copies:
            raise ValueError(f"copy must be in 0..{self.copies - 1}, got {copy}")
        r = self.role_ids.index(str(name))
        return int(np.flatnonzero((self.role == r) & (self.family == copy))[0])

    def to_dict(self) -> dict:
        return self.spec


def read_pedigree(spec: Mapping | DesignedPedigree) -> DesignedPedigree:
    """Parse a ``psgs.pedigree/1`` spec (`Pedigree.from_spec`) and return it as a `DesignedPedigree`."""
    if isinstance(spec, DesignedPedigree):
        return spec
    try:
        if not isinstance(spec, Mapping):
            raise TypeError("a pedigree spec is a mapping (parsed JSON)")
        copies = spec.get("copies", 1)
        if isinstance(copies, bool) or not isinstance(copies, (int, np.integer)) or copies < 1:
            raise SpecError(f"pedigree: copies must be an integer >= 1, got {copies!r}")
        base = {k: v for k, v in spec.items() if k != "copies"}
        ped = Pedigree.from_spec(base)
        return _replicated(_designed(ped, base), int(copies))
    except SpecError:
        raise
    except (ValueError, TypeError) as e:
        raise SpecError(f"pedigree: {e}") from None


def _designed(ped: Pedigree, raw: Mapping) -> DesignedPedigree:
    ids = ped.labels
    n = ped.n
    if np.any((ped.mother >= 0) != (ped.father >= 0)):
        raise SpecError("pedigree: give both parents or neither")
    sexes = [None if s < 0 else int(s) for s in ped.sex]
    pairs: list[tuple[int, int]] = []
    for k, (a_id, b_id) in enumerate(ped.to_spec().get("matings", [])):
        a, b = ped.index(a_id), ped.index(b_id)
        sa, sb = sexes[a], sexes[b]
        if sa is None and sb is None:
            sa, sb = 0, 1
        elif sa is None:
            sa = 1 - sb
        elif sb is None:
            sb = 1 - sa
        if sa == sb:
            raise SpecError(f"pedigree: matings[{k}]: {a_id!r} and {b_id!r} have the same sex")
        sexes[a], sexes[b] = sa, sb
        pairs.append((a, b) if sa == 0 else (b, a))
    # population generations: founders 0, every other individual one past its latest parent
    pgen = [0] * n
    for i in sorted(range(n), key=lambda i: ped.generation[i]):
        if ped.mother[i] >= 0:
            pgen[i] = 1 + max(pgen[ped.mother[i]], pgen[ped.father[i]])
    # global order: founders (spec order), then each generation (spec order)
    glob = sorted(range(n), key=lambda i: (pgen[i], i))
    new = {old: j for j, old in enumerate(glob)}
    s_out = np.zeros(n, np.int8)
    toggle = 0
    for j, old in enumerate(glob):
        s = sexes[old]
        if s is None:
            s = toggle
            toggle = 1 - toggle
        s_out[j] = s
    mo = np.full(n, -1, np.int64)
    fa = np.full(n, -1, np.int64)
    for old in range(n):
        if ped.mother[old] >= 0:
            mo[new[old]], fa[new[old]] = new[int(ped.mother[old])], new[int(ped.father[old])]
    mt = np.array([(new[m], new[f]) for m, f in pairs], np.int64).reshape(-1, 2)
    norm = ped.to_spec()
    for row, src in zip(norm["individuals"], raw["individuals"]):
        if src.get("sex") is not None:
            row["sex"] = "F" if ped.sex[ped.index(row["id"])] == 0 else "M"
    return DesignedPedigree(ids=tuple(ids[o] for o in glob), sex=s_out,
                            generation=np.array([pgen[o] for o in glob], np.int64),
                            mother=mo, father=fa, matings=mt, spec=norm, pedigree=ped,
                            role=np.array(glob, np.int64),
                            role_ids=tuple(ids), family=np.zeros(n, np.int64))


def _replicated(d: DesignedPedigree, copies: int) -> DesignedPedigree:
    """``copies`` disjoint replicas of the single design ``d``, generation by generation and,
    within a generation, family by family. The spec is the design's with ``copies``."""
    spec = {**d.spec, "copies": copies}
    if copies == 1:
        return replace(d, spec=spec)
    n = d.n
    # new index of base individual i in copy c: (rows of earlier generations) * copies
    # + c * (size of i's generation) + (i's position inside its generation)
    start = {g: int(np.flatnonzero(d.generation == g)[0]) for g in range(d.n_generations)}
    size = {g: int((d.generation == g).sum()) for g in start}
    base = np.array([start[g] * copies + (i - start[g]) for i, g in enumerate(d.generation)])
    width = np.array([size[g] for g in d.generation])

    def new(i, c):
        return base[i] + c * width[i]

    order = np.empty(n * copies, np.int64)                    # new index -> base individual
    fam = np.empty(n * copies, np.int64)
    for c in range(copies):
        for i in range(n):
            order[new(i, c)] = i
            fam[new(i, c)] = c
    mo = np.array([new(d.mother[i], fam[k]) if d.mother[i] >= 0 else -1
                   for k, i in enumerate(order)], np.int64)
    fa = np.array([new(d.father[i], fam[k]) if d.father[i] >= 0 else -1
                   for k, i in enumerate(order)], np.int64)
    mt = np.array([(new(m, c), new(f, c)) for c in range(copies) for m, f in d.matings.tolist()],
                  np.int64).reshape(-1, 2)
    return replace(d, ids=tuple(f"{d.ids[i]}@{fam[k]}" for k, i in enumerate(order)),
                   sex=d.sex[order], generation=d.generation[order], mother=mo, father=fa,
                   matings=mt, spec=spec, copies=copies, role=d.role[order], family=fam)
