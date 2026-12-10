"""Target sets: named, versioned aggregates a profile is fitted to or checked against.

A target set (reference ``targets:<name>@<version>``) is a YAML file
``data/targets/<name>/<version>.yaml``::

    profile: {kind: targets, name: ukb_family_counts, version: 1, status: released}
    description: Relatives per participant in UK Biobank (KING kinship classes)
    level: cohort            # default level of the entries
    source: Bycroft et al. 2018, Nature 562:203   # default citation of the entries
    entries:
      - name: first_degree_pairs_per_10k
        statistic: cohort_stats          # a registered statistic (`register_statistic`)
        key: first_degree                # the entry of its result, when it returns several
        value: 123.4
        use: fit                         # fit or check
        correction: {king_to_pedigree: 0.97}   # optional, recorded as is

Only aggregates are stored, never individual-level data. A **statistic** is a registered function
``f(subject, **options) -> float | dict[str, float]`` of a cohort (level ``cohort``) or a
population (level ``population``); `TargetSet.evaluate` calls each statistic once and
`TargetSet.compare` tabulates achieved against target.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

from ..core.spec import Spec, field
from .refs import ProfileError, Ref

__all__ = ["Target", "TargetSet", "register_statistic", "statistic", "STATISTICS"]

#: Registered statistics: name -> (level, function).
STATISTICS: dict[str, tuple[str, Callable]] = {}


def register_statistic(name: str, level: Literal["cohort", "population"]):
    """Decorator: register ``f(subject, **options)`` as statistic ``name`` of a cohort or a
    population. Re-registering a name replaces it."""
    if level not in ("cohort", "population"):
        raise ValueError(f"level must be 'cohort' or 'population', got {level!r}")

    def deco(f: Callable) -> Callable:
        STATISTICS[name] = (level, f)
        return f
    return deco


def statistic(name: str) -> Callable:
    """The function of a registered statistic."""
    if name not in STATISTICS:
        raise ProfileError(f"unknown statistic {name!r}; registered: "
                           f"{', '.join(sorted(STATISTICS)) or 'none'}")
    return STATISTICS[name][1]


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _aggregate(v, loc):
    """A target value: a number, a list of numbers or a dict of numbers (an aggregate)."""
    if _number(v):
        return float(v)
    if isinstance(v, (list, tuple)) and v and all(_number(x) for x in v):
        return tuple(float(x) for x in v)
    if isinstance(v, dict) and v and all(isinstance(k, str) and _number(x) for k, x in v.items()):
        return {k: float(x) for k, x in v.items()}
    raise ProfileError(f"{loc}: a target value is a number, a list of numbers or a dict of "
                       f"numbers, got {v!r}")


class Target(Spec):
    """One target: the statistic it is a value of, the value, its source, level and use."""

    name: str
    statistic: str
    key: str | None = None
    value: Any
    source: str = ""
    level: Literal["cohort", "population"] = "cohort"
    use: Literal["fit", "check"] = "fit"
    correction: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def validate(self):
        object.__setattr__(self, "value", _aggregate(self.value, f"target {self.name!r}"))


class TargetSet:
    """A named, versioned set of targets (see the module notes)."""

    def __init__(self, ref: Ref, entries: tuple[Target, ...], *, status: str = "draft",
                 description: str = "", document: dict | None = None):
        names = [t.name for t in entries]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ProfileError(f"{ref}: target names repeat: {', '.join(dup)}")
        self.ref, self.entries, self.status, self.description = ref, tuple(entries), status, description
        self.document = document or {}

    @classmethod
    def from_document(cls, doc: dict, *, where: str = "target set") -> "TargetSet":
        """Read the YAML document of a target set (see the module notes)."""
        from .base import read_header

        head = read_header(doc, where, kind="targets")
        extra = set(doc) - {"profile", "description", "level", "source", "entries", "digest",
                            "provenance"}
        if extra:
            raise ProfileError(f"{where}: unknown keys {sorted(extra)}")
        level, source = doc.get("level", "cohort"), doc.get("source", "")
        entries = []
        for i, e in enumerate(doc.get("entries") or ()):
            if not isinstance(e, dict):
                raise ProfileError(f"{where}: entries[{i}] must be a mapping")
            try:
                entries.append(Target.from_dict({"level": level, "source": source, **e}))
            except (ValueError, TypeError) as err:
                raise ProfileError(f"{where}: entries[{i}]: {err}") from None
        return cls(head.ref, tuple(entries), status=head.status, description=head.description,
                   document=doc)

    @property
    def digest(self) -> str:
        """sha256 of the canonical content (entries, with their defaults written)."""
        from ..study.canonical import digest

        return digest({"ref": str(self.ref), "entries": [t.to_dict() for t in self.entries]})

    def __iter__(self):
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, name: str) -> Target:
        for t in self.entries:
            if t.name == name:
                return t
        raise KeyError(f"{self.ref} has no target {name!r}")

    def unknown_statistics(self) -> list[str]:
        """Statistics named by the entries that are not registered."""
        return sorted({t.statistic for t in self.entries} - set(STATISTICS))

    def evaluate(self, subject, *, options: dict[str, dict] | None = None,
                 use: str | None = None) -> dict[str, Any]:
        """Achieved value of each target (``use``: only ``fit`` or ``check`` targets) on
        ``subject`` (a cohort or a population, per the targets' level). Each statistic is
        computed once, with ``options[statistic]`` as keyword arguments."""
        options = options or {}
        chosen = [t for t in self.entries if use is None or t.use == use]
        cache: dict[str, Any] = {}
        out = {}
        for t in chosen:
            if t.statistic not in cache:
                cache[t.statistic] = statistic(t.statistic)(subject, **options.get(t.statistic, {}))
            r = cache[t.statistic]
            if t.key is not None:
                try:
                    r = r[t.key]
                except (KeyError, IndexError, TypeError):
                    raise ProfileError(f"{self.ref}: statistic {t.statistic!r} has no entry "
                                       f"{t.key!r}") from None
            out[t.name] = r
        return out

    def compare(self, achieved: dict[str, Any]) -> list[dict]:
        """Rows ``{target, statistic, level, use, value, achieved, ratio}`` for the targets in
        ``achieved``; ``ratio`` is achieved / value for scalar targets (None otherwise)."""
        rows = []
        for t in self.entries:
            if t.name not in achieved:
                continue
            a = achieved[t.name]
            ratio = (float(a) / t.value if isinstance(t.value, float) and _number(a) and t.value
                     else None)
            rows.append({"target": t.name, "statistic": t.statistic, "level": t.level,
                         "use": t.use, "value": t.value, "achieved": a, "ratio": ratio})
        return rows

    def __repr__(self) -> str:
        return f"TargetSet({str(self.ref)!r}, {len(self.entries)} targets, {self.status})"

