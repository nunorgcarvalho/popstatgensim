"""What a population provides, what an ascertainment requires, and the matcher between them.

A population profile lists what it **provides** and an ascertainment profile what it
**requires**, both in one vocabulary of named features:

==================  ==========================================  ==========================================
feature             provides                                    requires
==================  ==========================================  ==========================================
``birth_years``     ``{range: [first, last]}`` (or ``true``,     ``{covering: [first, last]}`` (or ``true``)
                    range unknown)
``sex``             ``true``                                    ``true``
``twins``           ``true`` / ``false``                        ``true``
``positions``       ``{frame: <name>, at: [birth, home, ...]}`` ``{frame: <name>, at: <where>}`` (``at`` a
                                                                name or a list)
``pedigree_depth``  generations above the youngest people       the depth needed (an integer)
==================  ==========================================  ==========================================

Any requirement may instead be ``optional``: the feature is used when present and its absence is
only noted. More features can be added with `register_feature`.

`match` compares requirements with what is provided, from a population profile's ``provides`` or
read off a built population (`observe`; an ad hoc population, built without a profile). Each
feature gives findings of three levels:

* ``hard``: the design cannot be drawn as meant (no positions, a different map frame, no
  eligible birth years); `AscertainmentProfile.sample` refuses;
* ``soft``: drawn, and named in the build record (an optional feature missing, birth years that
  cover only part of the window, a pedigree shallower than asked, a frame that cannot be read off
  a built population);
* ``ok``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

from .refs import IncompatibleError, ProfileError

__all__ = ["Finding", "Compatibility", "FEATURES", "register_feature", "match", "observe",
           "validate_provides", "validate_requires"]

OPTIONAL = "optional"
LEVELS = ("ok", "soft", "hard")


@dataclass(frozen=True)
class Finding:
    """One feature's verdict: ``level`` (``ok``, ``soft`` or ``hard``) and the ``reason``."""

    feature: str
    level: str
    reason: str

    def to_dict(self) -> dict:
        return {"feature": self.feature, "level": self.level, "reason": self.reason}


@dataclass(frozen=True)
class Compatibility:
    """The report of `match`: every finding, and against what (``against``: a population
    profile's reference, or ``"observed"`` for a built population without one)."""

    findings: tuple[Finding, ...]
    against: str = "observed"

    @property
    def ok(self) -> bool:
        """True when nothing is hard (soft findings allowed)."""
        return not self.hard

    @property
    def hard(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == "hard")

    @property
    def soft(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == "soft")

    def raise_if_hard(self, what: str = "the ascertainment profile") -> "Compatibility":
        """Raise `IncompatibleError` (with this report) when a finding is hard; else return self."""
        if self.hard:
            why = "; ".join(f"{f.feature}: {f.reason}" for f in self.hard)
            raise IncompatibleError(f"{what} cannot be drawn from this population ({self.against}): "
                                    f"{why}", self)
        return self

    def to_dict(self) -> dict:
        return {"against": self.against, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings]}

    def __str__(self) -> str:
        head = f"compatibility against {self.against}: {'ok' if self.ok else 'REFUSED'}"
        return "\n".join([head] + [f"  [{f.level}] {f.feature}: {f.reason}"
                                   for f in self.findings])


@dataclass(frozen=True)
class Feature:
    """A feature of the vocabulary: how to check a provided and a required value
    (``check_provides``, ``check_requires``: raise ValueError), how to compare them (``compare``:
    ``(required, provided or None) -> [(level, reason)]``) and how to read the feature off a built
    population (``observe``: ``pop -> value or None``)."""

    name: str
    compare: Callable[[Any, Any], list]
    observe: Callable[[Any], Any]
    check_provides: Callable[[Any], None] = field(default=lambda v: None)
    check_requires: Callable[[Any], None] = field(default=lambda v: None)


#: The vocabulary: feature name -> `Feature`.
FEATURES: dict[str, Feature] = {}


def register_feature(feature: Feature) -> Feature:
    """Add a feature to the vocabulary (replacing one of the same name)."""
    FEATURES[feature.name] = feature
    return feature


def _years(v, what):
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            or v[0] > v[1]):
        raise ValueError(f"{what} must be [first, last] years, got {v!r}")
    return float(v[0]), float(v[1])


# -- birth_years ----------------------------------------------------------------------------------

def _by_provides(v):
    if v is True:
        return
    if not isinstance(v, Mapping) or set(v) != {"range"}:
        raise ValueError(f"birth_years provides {{range: [first, last]}} or true, got {v!r}")
    _years(v["range"], "birth_years.range")


def _by_requires(v):
    if v is True:
        return
    if not isinstance(v, Mapping) or set(v) != {"covering"}:
        raise ValueError(f"birth_years requires {{covering: [first, last]}} or true, got {v!r}")
    _years(v["covering"], "birth_years.covering")


def _by_compare(req, prov):
    if not prov:
        return [("hard", "the population has no birth years")]
    if req is True:
        return [("ok", "birth years present")]
    a, b = _years(req["covering"], "covering")
    if prov is True:
        return [("soft", f"birth years present, range unknown; the window {a:.0f}-{b:.0f} is "
                         "assumed covered")]
    c, d = _years(prov["range"], "range")
    if d < a or c > b:
        return [("hard", f"birth years {c:.0f}-{d:.0f} do not reach the window {a:.0f}-{b:.0f}")]
    if c > a or d < b:
        return [("soft", f"birth years {c:.0f}-{d:.0f} cover only part of the window "
                         f"{a:.0f}-{b:.0f}")]
    return [("ok", f"birth years {c:.0f}-{d:.0f} cover {a:.0f}-{b:.0f}")]


def _by_observe(pop):
    attrs = pop.individuals.attrs
    if "birth_year" not in attrs:
        return None
    y = np.asarray(attrs["birth_year"], dtype=np.float64)
    y = y[np.isfinite(y)]
    return True if y.size == 0 else {"range": [float(y.min()), float(y.max())]}


# -- sex ------------------------------------------------------------------------------------------

def _bool(name):
    def check(v):
        if not isinstance(v, bool):
            raise ValueError(f"{name} must be true or false, got {v!r}")
    return check


def _sex_compare(req, prov):
    return [("ok", "sexes recorded")] if prov else [("hard", "the population records no sexes")]


# -- twins ----------------------------------------------------------------------------------------

def _twins_compare(req, prov):
    return [("ok", "the population makes twins")] if prov else [
        ("hard", "the population makes no twins")]


def _twins_observe(pop):
    from ..mating.twins import twin_columns

    return twin_columns(pop.individuals) is not None


# -- positions ------------------------------------------------------------------------------------

def _at_list(v, what):
    at = [v] if isinstance(v, str) else v
    if not isinstance(at, (list, tuple)) or not at or not all(isinstance(a, str) for a in at):
        raise ValueError(f"{what} must be a name or a list of names, got {v!r}")
    return list(at)


def _pos_check(v, what, need_frame):
    if not isinstance(v, Mapping) or not set(v) <= {"frame", "at"} or "at" not in v:
        raise ValueError(f"{what} must be {{frame: <name>, at: ...}}, got {v!r}")
    f = v.get("frame")
    if (need_frame or f is not None) and not isinstance(f, str):
        raise ValueError(f"{what}.frame must be a name, got {f!r}")
    _at_list(v["at"], f"{what}.at")


def _pos_compare(req, prov):
    if not prov:
        return [("hard", "the population has no positions (no map structure)")]
    out = []
    rf, pf = req.get("frame"), prov.get("frame")
    if rf is not None and pf is not None and rf != pf:
        return [("hard", f"positions are in frame {pf!r}, the design needs {rf!r}")]
    if rf is not None and pf is None:
        out.append(("soft", f"the frame of the positions is not recorded; {rf!r} is assumed"))
    have = _at_list(prov["at"], "at")
    missing = [a for a in _at_list(req["at"], "at") if a not in have]
    if missing:
        return out + [("hard", f"positions at {', '.join(missing)} are not provided (provided: "
                               f"{', '.join(have)})")]
    return out or [("ok", f"positions in frame {pf!r} at {', '.join(have)}")]


def _pos_observe(pop):
    coords = getattr(pop, "_coords", None) or []
    if not any(c is not None for c in coords):
        return None
    at = []
    for a in ("birth", "home", "residence"):
        try:
            pop.positions(np.zeros(0, dtype=np.int64), at=a)
        except (ValueError, TypeError):
            continue
        at.append(a)
    return {"frame": None, "at": at}


# -- pedigree_depth -------------------------------------------------------------------------------

def _depth_check(v):
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"pedigree_depth must be an integer >= 0, got {v!r}")


def _depth_compare(req, prov):
    if prov is None:
        return [("soft", f"pedigree depth not known; {req} generations assumed")]
    if prov < req:
        return [("soft", f"the pedigree is {prov} generations deep, the design reads {req}; "
                         "relatives beyond it are missing")]
    return [("ok", f"pedigree depth {prov} >= {req}")]


def _depth_observe(pop):
    return max(int(pop.n_generations) - 1, 0)


for _f in (
    Feature("birth_years", _by_compare, _by_observe, _by_provides, _by_requires),
    Feature("sex", _sex_compare, lambda pop: True, _bool("sex"), _bool("sex")),
    Feature("twins", _twins_compare, _twins_observe, _bool("twins"), _bool("twins")),
    Feature("positions", _pos_compare, _pos_observe,
            lambda v: _pos_check(v, "positions", False),
            lambda v: _pos_check(v, "positions", False)),
    Feature("pedigree_depth", _depth_compare, _depth_observe, _depth_check, _depth_check),
):
    register_feature(_f)


def _feature(name: str, what: str) -> Feature:
    if name not in FEATURES:
        raise ProfileError(f"{what}: unknown feature {name!r}; known: {', '.join(sorted(FEATURES))}")
    return FEATURES[name]


def validate_provides(provides: Mapping, what: str = "provides") -> None:
    """Check a ``provides`` block against the vocabulary (raises `ProfileError`)."""
    for name, v in provides.items():
        try:
            _feature(name, what).check_provides(v)
        except ValueError as e:
            raise ProfileError(f"{what}.{name}: {e}") from None


def validate_requires(requires: Mapping, what: str = "requires") -> None:
    """Check a ``requires`` block against the vocabulary (raises `ProfileError`)."""
    for name, v in requires.items():
        if v == OPTIONAL:
            _feature(name, what)
            continue
        try:
            _feature(name, what).check_requires(v)
        except ValueError as e:
            raise ProfileError(f"{what}.{name}: {e}") from None


def observe(pop) -> dict:
    """What a built population provides, read off it: every feature of the vocabulary it has.
    The map frame cannot be read off a population, so ``positions.frame`` is None."""
    out = {}
    for name, f in FEATURES.items():
        v = f.observe(pop)
        if v is not None and v is not False:
            out[name] = v
    return out


def match(requires: Mapping, provides: Mapping, *, against: str = "observed") -> Compatibility:
    """Compare ``requires`` with ``provides``: one or more findings per required feature."""
    findings = []
    for name, req in requires.items():
        f = _feature(name, "requires")
        prov = provides.get(name)
        if req == OPTIONAL:
            ok = prov is not None and prov is not False
            findings.append(Finding(name, "ok" if ok else "soft",
                                    f"{name} present" if ok else
                                    f"optional {name} is absent; the parts of the design that read "
                                    "it are inert"))
            continue
        for level, reason in f.compare(req, prov):
            findings.append(Finding(name, level, reason))
    return Compatibility(tuple(findings), against)
