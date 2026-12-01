"""Designed pedigrees: the reader of a ``psgs.pedigree/1`` spec (inventory gap G15).

A pedigree spec lists the individuals of a hand-built pedigree and, optionally, matings without
offspring::

    {"schema": "psgs.pedigree/1",
     "individuals": [{"id": "A", "generation": 0}, {"id": "B", "generation": 0},
                     {"id": "C", "generation": 1, "mother": "A", "father": "B"}, ...],
     "matings": [["B", "D"]]}

`read_pedigree` validates it and returns a `DesignedPedigree`: the individuals in the order of a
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
* ``matings`` entries are ``[id, id]`` pairs (a childless mating; one of the two is the mother
  and the other the father, decided by their sexes, and the first is the mother when neither is
  known). Matings with offspring are implied by the parents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..core.errors import SpecError

__all__ = ["PEDIGREE_SCHEMA", "DesignedPedigree", "read_pedigree"]

PEDIGREE_SCHEMA = "psgs.pedigree/1"
_SEX = {"F": 0, "f": 0, 0: 0, "M": 1, "m": 1, 1: 1}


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
    """

    ids: tuple[str, ...]
    sex: np.ndarray
    generation: np.ndarray
    mother: np.ndarray
    father: np.ndarray
    matings: np.ndarray
    spec: dict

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

    def index(self, name: str) -> int:
        """Global index of the individual with spec id ``name``."""
        return self.ids.index(str(name))

    def to_dict(self) -> dict:
        return self.spec


def _fail(msg: str):
    raise SpecError(f"pedigree: {msg}")


def read_pedigree(spec: Mapping | DesignedPedigree) -> DesignedPedigree:
    """Validate a ``psgs.pedigree/1`` spec and return it as a `DesignedPedigree`."""
    if isinstance(spec, DesignedPedigree):
        return spec
    if not isinstance(spec, Mapping):
        _fail(f"expected a mapping, got {type(spec).__name__}")
    if spec.get("schema", PEDIGREE_SCHEMA) != PEDIGREE_SCHEMA:
        _fail(f"schema {spec['schema']!r} is not {PEDIGREE_SCHEMA!r}")
    rows = spec.get("individuals")
    if not isinstance(rows, (list, tuple)) or not rows:
        _fail("'individuals' must be a non-empty list")
    ids: list[str] = []
    gen: list[int] = []
    par: list[tuple[str | None, str | None]] = []
    sex: list[int | None] = []
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping) or "id" not in r:
            _fail(f"individuals[{i}] needs an 'id'")
        name = str(r["id"])
        if name in ids:
            _fail(f"individuals[{i}]: the id {name!r} is used twice")
        g = r.get("generation")
        if isinstance(g, bool) or not isinstance(g, (int, np.integer)) or g < 0:
            _fail(f"individuals[{i}] ({name!r}): 'generation' must be an int >= 0, got {g!r}")
        m, f = r.get("mother"), r.get("father")
        if (m is None) != (f is None):
            _fail(f"individuals[{i}] ({name!r}): give both parents or neither")
        s = r.get("sex")
        if s is not None and s not in _SEX:
            _fail(f"individuals[{i}] ({name!r}): sex must be 'F', 'M', 0 or 1, got {s!r}")
        ids.append(name)
        gen.append(int(g))
        par.append((None if m is None else str(m), None if f is None else str(f)))
        sex.append(None if s is None else _SEX[s])
    pos = {n: i for i, n in enumerate(ids)}
    for i, (m, f) in enumerate(par):
        for role, p in (("mother", m), ("father", f)):
            if p is None:
                continue
            if p not in pos:
                _fail(f"{ids[i]!r}: {role} {p!r} is not an individual")
            if gen[pos[p]] >= gen[i]:
                _fail(f"{ids[i]!r}: {role} {p!r} must be in an earlier generation")
    # roles fix sexes
    sexes = list(sex)

    def assign(name: str, s: int, what: str) -> None:
        j = pos[name]
        if sexes[j] is not None and sexes[j] != s:
            _fail(f"{name!r} is {what} but has the other sex")
        sexes[j] = s

    for m, f in par:
        if m is not None:
            assign(m, 0, "a mother")
            assign(f, 1, "a father")
    mat = spec.get("matings") or []
    pairs: list[tuple[str, str]] = []
    for k, e in enumerate(mat):
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            _fail(f"matings[{k}] must be a pair of ids")
        a, b = str(e[0]), str(e[1])
        for x in (a, b):
            if x not in pos:
                _fail(f"matings[{k}]: {x!r} is not an individual")
        if a == b:
            _fail(f"matings[{k}]: an individual cannot mate with itself")
        sa, sb = sexes[pos[a]], sexes[pos[b]]
        if sa is None and sb is None:
            sa, sb = 0, 1
        elif sa is None:
            sa = 1 - sb
        elif sb is None:
            sb = 1 - sa
        if sa == sb:
            _fail(f"matings[{k}]: {a!r} and {b!r} have the same sex")
        assign(a, sa, "in a mating")
        assign(b, sb, "in a mating")
        pairs.append((a, b) if sa == 0 else (b, a))
    # population generations
    pgen = [0] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: gen[i])
    for i in order:
        m, f = par[i]
        if m is not None:
            pgen[i] = 1 + max(pgen[pos[m]], pgen[pos[f]])
    # global order: founders (spec order), then each generation (spec order)
    glob = sorted(range(len(ids)), key=lambda i: (pgen[i], i))
    new = {old: j for j, old in enumerate(glob)}
    n = len(ids)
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
    for old, (m, f) in enumerate(par):
        if m is not None:
            mo[new[old]], fa[new[old]] = new[pos[m]], new[pos[f]]
    g_out = np.array([pgen[o] for o in glob], np.int64)
    mt = np.array([(new[pos[m]], new[pos[f]]) for m, f in pairs], np.int64).reshape(-1, 2)
    names = tuple(ids[o] for o in glob)
    norm = {"schema": PEDIGREE_SCHEMA,
            "individuals": [_row(ids[i], gen[i], par[i], sex[i]) for i in range(n)],
            "matings": [[str(a), str(b)] for a, b in (map(str, e) for e in mat)]}
    return DesignedPedigree(ids=names, sex=s_out, generation=g_out, mother=mo, father=fa,
                            matings=mt, spec=norm)


def _row(name: str, g: int, parents: tuple, sex: Any) -> dict:
    out: dict[str, Any] = {"id": name, "generation": g}
    if parents[0] is not None:
        out["mother"], out["father"] = parents
    if sex is not None:
        out["sex"] = "F" if sex == 0 else "M"
    return out
