"""Target sets of a mating fit: statistics, values, tolerances and sources, as data.

A target set (schema ``psgs.mating_targets/1``) is a YAML or JSON file::

    schema: psgs.mating_targets/1
    name: sweden_parents_1985
    description: Swedish parents of the 1985 birth cohort (women born about 1955-60)
    source: SCB 2011                      # default source of the entries
    entries:
      - id: childless
        quantity: offspring_distribution(; sex=female)    # any registered quantity, with options
        component: "0"                                    # the output used (None: the only one)
        value: 0.141
        tolerance: 0.02                                   # the residual's scale
        source: SCB 2011 Table 3.3
      - id: age_first_birth
        quantity: parent_age(; sex=female, which=first)
        component: mean
        value: 26.0
        tolerance: 0.4
        generations: [5, 6]                               # optional: which generations (mean)
      - id: childless_trend
        quantity: offspring_distribution(; sex=female)
        component: "0"
        kind: trend                                       # stability: slope per generation
        tolerance: 0.002

An entry's statistic is ``quantity`` read at ``component``, averaged over ``generations`` (a
generation, a list, or omitted for the default window: the last ``window`` generations where the
statistic is complete, `valid_generations`), or measured on a named ``cohort`` of the
population (a recruited cohort; no generations then). ``kind: trend`` is a stability term: the
least-squares slope of the statistic over the trend generations (default: the valid generations
in the second half of the run), target ``value`` (default 0), scale ``tolerance`` per
generation. ``use: check`` entries are evaluated and reported but not fitted. Only aggregates
are stored, never individual-level data.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, Mapping, Sequence

__all__ = ["FitTarget", "FitTargetSet", "TARGETS_SCHEMA", "valid_generations",
           "PARENT_QUANTITIES", "OFFSPRING_QUANTITIES", "KIN_DEPTH"]

TARGETS_SCHEMA = "psgs.mating_targets/1"

#: Statistics of parents: generation t is the parents', complete for t <= G - 1.
PARENT_QUANTITIES = {"offspring_distribution", "parent_age", "mate_age_gap",
                     "multi_mate_parents", "remating", "birth_interval"}
#: Statistics of offspring: generation t holds generation t - 1's mating (t >= 1).
OFFSPRING_QUANTITIES = {"sibship", "parental_separation", "sibling_gap"}
#: Generations of ancestors (up) and descendants (down) a kin class needs.
KIN_DEPTH = {
    "parents": (1, 0), "offspring": (0, 1), "full_siblings": (1, 0),
    "maternal_half_siblings": (1, 0), "paternal_half_siblings": (1, 0), "half_siblings": (1, 0),
    "siblings": (1, 0), "grandparents": (2, 0), "grandchildren": (0, 2), "aunts_uncles": (2, 0),
    "half_aunts_uncles": (2, 0), "aunts_uncles_any": (2, 0), "nieces_nephews": (1, 1),
    "first_cousins": (2, 0), "half_first_cousins": (2, 0), "cousins_any": (2, 0),
    "degree_1": (1, 1), "degree_2": (2, 2), "degree_3": (3, 3), "degree_1to3": (3, 3),
}


def valid_generations(quantity: str, n_generations: int) -> tuple[int, int]:
    """``(first, last)`` generation in which ``quantity`` is complete, for a run of
    ``n_generations`` generations after the founders (generations ``0 .. n_generations``).

    Statistics of parents need their offspring born (``last = G - 1``); statistics of offspring
    need parents (``first = 1``); ``kin_counts`` needs as many generations above and below as
    its deepest class (`KIN_DEPTH`; all classes when none are named). Other quantities: ``1 ..
    G``."""
    from ...quantities import parse

    G = int(n_generations)
    q = parse(quantity)
    stat = q.get("stat")
    if stat in PARENT_QUANTITIES:
        return 0, G - 1
    if stat in OFFSPRING_QUANTITIES:
        return 1, G
    if stat == "kin_counts":
        classes = q.get("classes")
        if classes is None:
            classes = list(KIN_DEPTH)
        if isinstance(classes, str):
            classes = [classes]
        up = max(KIN_DEPTH.get(c, (3, 3))[0] for c in classes)
        down = max(KIN_DEPTH.get(c, (3, 3))[1] for c in classes)
        return up, G - down
    return 1, G


@dataclass(frozen=True)
class FitTarget:
    """One entry of a target set (module notes)."""

    id: str
    quantity: str
    value: float = 0.0
    tolerance: float = 1.0
    component: str | None = None
    generations: Any = None
    cohort: str | None = None
    kind: Literal["value", "trend"] = "value"
    use: Literal["fit", "check"] = "fit"
    source: str = ""
    note: str = ""

    def __post_init__(self):
        from ...quantities import parse

        if self.kind not in ("value", "trend"):
            raise ValueError(f"target {self.id}: kind is value or trend, got {self.kind!r}")
        if self.use not in ("fit", "check"):
            raise ValueError(f"target {self.id}: use is fit or check, got {self.use!r}")
        if not (isinstance(self.tolerance, (int, float)) and self.tolerance > 0):
            raise ValueError(f"target {self.id}: tolerance must be > 0")
        if not math.isfinite(float(self.value)):
            raise ValueError(f"target {self.id}: value must be a finite number")
        if self.cohort is not None and self.generations is not None:
            raise ValueError(f"target {self.id}: a cohort target has no generations")
        if self.cohort is not None and self.kind == "trend":
            raise ValueError(f"target {self.id}: a trend is over generations, not a cohort")
        parse(self.quantity)          # a malformed request fails here, not inside a fit
        if self.component is not None:
            object.__setattr__(self, "component", str(self.component))
        g = self.generations
        if isinstance(g, (list, tuple)):
            object.__setattr__(self, "generations", tuple(int(x) for x in g))
        elif g is not None:
            object.__setattr__(self, "generations", int(g))

    def resolved_generations(self, n_generations: int, window: int = 3) -> tuple[int, ...]:
        """The absolute generations the entry is read at (module notes)."""
        G = int(n_generations)
        g = self.generations
        lo, hi = valid_generations(self.quantity, G)
        if g is None:
            if self.kind == "trend":
                first = max(lo, (G + 1) // 2)
                gens = tuple(range(first, hi + 1))
                if len(gens) < 3:
                    gens = tuple(range(max(lo, hi - 2), hi + 1))
            else:
                gens = tuple(range(max(lo, hi - int(window) + 1), hi + 1))
        else:
            gens = tuple((x + G + 1 if x < 0 else x) for x in (g if isinstance(g, tuple) else (g,)))
        if not gens or min(gens) < 0 or max(gens) > G:
            raise ValueError(f"target {self.id}: no generations to read in a run of {G} "
                             f"generations (got {gens})")
        if self.kind == "trend" and len(gens) < 2:
            raise ValueError(f"target {self.id}: a trend needs at least two generations")
        return gens

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["generations"], tuple):
            d["generations"] = list(d["generations"])
        defaults = {"component": None, "generations": None, "cohort": None, "kind": "value",
                    "use": "fit", "source": "", "note": ""}
        return {k: v for k, v in d.items() if not (k in defaults and v == defaults[k])}

    @classmethod
    def from_dict(cls, d: Mapping) -> "FitTarget":
        return cls(**dict(d))


class FitTargetSet:
    """A list of `FitTarget` with a name, a description and a default source."""

    def __init__(self, entries: Sequence[FitTarget | Mapping], *, name: str = "",
                 description: str = "", source: str = ""):
        es = []
        for e in entries:
            if isinstance(e, Mapping):
                e = FitTarget.from_dict({"source": source, **e} if source else e)
            es.append(e)
        ids = [e.id for e in es]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"target ids repeat: {dup}")
        self.entries = tuple(es)
        self.name, self.description, self.source = name, description, source

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, id_: str) -> FitTarget:
        for e in self.entries:
            if e.id == id_:
                return e
        raise KeyError(id_)

    def ids(self) -> list[str]:
        return [e.id for e in self.entries]

    def subset(self, ids: Sequence[str]) -> "FitTargetSet":
        """Only the named entries (any subset of statistics)."""
        return FitTargetSet([self[i] for i in ids], name=self.name,
                            description=self.description, source=self.source)

    def without_trends(self) -> "FitTargetSet":
        return FitTargetSet([e for e in self.entries if e.kind != "trend"], name=self.name,
                            description=self.description, source=self.source)

    def with_trends(self, ids: Sequence[str] | None = None, *, tolerance: float | Mapping = None,
                    generations=None) -> "FitTargetSet":
        """Add a stability term (``kind: trend``) for each named value entry (default: every
        fitted value entry not on a cohort). ``tolerance``: per-generation slope scale, one number
        or ``{id: number}``; default a fifth of the entry's own tolerance."""
        chosen = [e for e in self.entries if e.kind == "value" and e.cohort is None
                  and e.use == "fit" and (ids is None or e.id in ids)]
        new = []
        for e in chosen:
            tol = tolerance.get(e.id) if isinstance(tolerance, Mapping) else tolerance
            new.append(replace(e, id=f"{e.id}_trend", kind="trend", value=0.0,
                               tolerance=float(tol) if tol is not None else e.tolerance / 5,
                               generations=generations, source="stability at constant size",
                               note=""))
        return FitTargetSet(list(self.entries) + new, name=self.name,
                            description=self.description, source=self.source)

    def to_dict(self) -> dict:
        return {"schema": TARGETS_SCHEMA, "name": self.name, "description": self.description,
                "source": self.source, "entries": [e.to_dict() for e in self.entries]}

    @classmethod
    def from_dict(cls, d: Mapping) -> "FitTargetSet":
        d = dict(d)
        schema = d.get("schema", TARGETS_SCHEMA)
        if schema != TARGETS_SCHEMA:
            raise ValueError(f"not a mating target set (schema {schema!r})")
        extra = set(d) - {"schema", "name", "description", "source", "entries"}
        if extra:
            raise ValueError(f"unknown keys in a target set: {sorted(extra)}")
        src = d.get("source", "") or ""
        entries = [{**({"source": src} if src else {}), **e} for e in d.get("entries") or ()]
        return cls(entries, name=d.get("name", ""), description=d.get("description", ""),
                   source=src)

    @classmethod
    def read(cls, path: str) -> "FitTargetSet":
        """Read a YAML (``.yaml``, ``.yml``) or JSON file."""
        with open(path) as f:
            if path.endswith((".yaml", ".yml")):
                import yaml

                return cls.from_dict(yaml.safe_load(f))
            return cls.from_dict(json.load(f))

    def write(self, path: str) -> str:
        with open(path, "w") as f:
            if path.endswith((".yaml", ".yml")):
                import yaml

                yaml.safe_dump(self.to_dict(), f, sort_keys=False)
            else:
                json.dump(self.to_dict(), f, indent=1)
        return path

    def __repr__(self) -> str:
        return f"FitTargetSet({self.name!r}, {len(self.entries)} entries)"
