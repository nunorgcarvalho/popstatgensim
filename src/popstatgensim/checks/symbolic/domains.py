"""Domains of variables, read from the document's LaTeX set notation.

The psgw markup states a variable's domain where it is introduced (the ``domain`` key of a
``\\definition``) or on the box that restricts it (Biallelic). A domain is written in LaTeX:
``\\{0, 1\\}``, ``\\{-1, 1\\}``, ``(0, 1)``, ``\\mathbb{R}``, ``\\mathbb{R}_{>0}``,
``\\mathbb{Z}_{>0}``. For the checker a domain does two things:

- a **finite** domain reduces powers of the variable modulo the set's polynomial
  (``\\{0, 1\\}``: :math:`G^2 = G`; ``\\{-1, 1\\}``: :math:`\\delta^2 = 1`);
- any domain tells the numeric spot check where to draw synthetic values.

Intervals and the reals are not used symbolically (section 4 of the design note: side
conditions are not tracked). A domain the parser does not recognize is kept with kind
``unknown`` and does nothing.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

import sympy as sp

__all__ = ["Domain", "parse_domain", "split_membership", "DOMAIN_KINDS"]

DOMAIN_KINDS = ("finite", "interval", "integer", "real", "unknown")

_SIZING = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)(?![A-Za-z])")
_SPACING = re.compile(r"\\[,;:!]|\\(?:quad|qquad)(?![A-Za-z])|~")
_REALS = re.compile(r"^(?:\\mathbb\{R\}|\\mathbbR|\\R)(?P<sub>.*)$")
_INTEGERS = re.compile(r"^(?:\\mathbb\{(?P<set>[ZN])\}|\\mathbb(?P<set2>[ZN])|\\(?P<set3>[ZN]))"
                       r"(?P<sub>.*)$")
_INTERVAL = re.compile(r"^(?P<open>[(\[])(?P<lo>[^,]+),(?P<hi>[^,]+)(?P<close>[)\]])$")
_LOWER = {"_{>0}": (0.0, True), "_{+}": (0.0, False), "^{+}": (0.0, False), "_+": (0.0, False),
          "^+": (0.0, False), "_{\\geq0}": (0.0, False), "_{\\ge0}": (0.0, False),
          "_{\\geq 0}": (0.0, False), "_{>0}^{}": (0.0, True)}


def _clean(tex: str) -> str:
    t = _SPACING.sub("", _SIZING.sub("", tex)).strip()
    while t.startswith("{") and t.endswith("}") and _balanced(t[1:-1]):
        t = t[1:-1].strip()
    return t


def _balanced(t: str) -> bool:
    depth = 0
    for n, ch in enumerate(t):
        if ch == "{" and (n == 0 or t[n - 1] != "\\"):
            depth += 1
        elif ch == "}" and (n == 0 or t[n - 1] != "\\"):
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _number(t: str) -> sp.Rational | None:
    t = t.strip().replace(" ", "")
    neg = t.startswith("-")
    t = t[1:] if neg else t
    m = re.fullmatch(r"\\[td]?frac\{?(\d+)\}?\{?(\d+)\}?", t)
    if m:
        v = sp.Rational(int(m.group(1)), int(m.group(2)))
    elif re.fullmatch(r"\d+(?:\.\d+)?", t):
        v = sp.Rational(t)
    elif re.fullmatch(r"\d+/\d+", t):
        v = sp.Rational(t)
    else:
        return None
    return -v if neg else v


def _bound(t: str) -> float | None:
    t = t.strip().replace(" ", "")
    if t in ("\\infty", "+\\infty"):
        return math.inf
    if t == "-\\infty":
        return -math.inf
    v = _number(t)
    return None if v is None else float(v)


def parse_domain(tex: str) -> dict:
    """The parts of a LaTeX domain: ``kind`` and, as they apply, ``values``, ``lo``, ``hi``,
    ``lo_open``, ``hi_open``."""
    t = _clean(tex)
    compact = t.replace(" ", "")
    if compact.startswith("\\{") and compact.endswith("\\}"):
        items = [x for x in compact[2:-2].split(",") if x]
        values = [_number(x) for x in items]
        if items and all(v is not None for v in values):
            return {"kind": "finite", "values": tuple(sorted(set(values)))}
        return {"kind": "unknown"}
    m = _REALS.match(compact)
    if m:
        sub = m.group("sub")
        if not sub:
            return {"kind": "real", "lo": -math.inf, "hi": math.inf}
        if sub in _LOWER:
            lo, lo_open = _LOWER[sub]
            return {"kind": "interval", "lo": lo, "hi": math.inf, "lo_open": lo_open,
                    "hi_open": True}
        return {"kind": "unknown"}
    m = _INTEGERS.match(compact)
    if m:
        which = m.group("set") or m.group("set2") or m.group("set3")
        sub = m.group("sub")
        if sub in ("_{>0}", "^{+}", "_{+}", "_+", "^+"):
            lo = 1
        elif sub in ("_{\\geq0}", "_{\\ge0}", "_{\\geq 0}") or (which == "N" and not sub):
            lo = 0
        elif not sub and which == "Z":
            lo = -math.inf
        else:
            return {"kind": "unknown"}
        return {"kind": "integer", "lo": lo, "hi": math.inf}
    m = _INTERVAL.match(compact)
    if m:
        lo, hi = _bound(m.group("lo")), _bound(m.group("hi"))
        if lo is None or hi is None or not lo < hi:
            return {"kind": "unknown"}
        return {"kind": "interval", "lo": lo, "hi": hi, "lo_open": m.group("open") == "(",
                "hi_open": m.group("close") == ")"}
    return {"kind": "unknown"}


def split_membership(tex: str) -> tuple[str | None, str]:
    """``X \\in S`` as ``(X, S)``; a bare set as ``(None, S)``."""
    t = _clean(tex)
    m = re.search(r"\\in(?![A-Za-z])", t)
    if m is None:
        return None, t
    return t[:m.start()].strip(), t[m.end():].strip()


@dataclass(frozen=True)
class Domain:
    """The values the family ``family`` takes, as the document writes them (``tex``)."""
    family: str
    tex: str
    kind: str = field(init=False)
    values: tuple = field(init=False)
    lo: float = field(init=False)
    hi: float = field(init=False)

    def __post_init__(self):
        parts = parse_domain(self.tex)
        object.__setattr__(self, "kind", parts["kind"])
        object.__setattr__(self, "values", tuple(parts.get("values", ())))
        object.__setattr__(self, "lo", parts.get("lo", -math.inf))
        object.__setattr__(self, "hi", parts.get("hi", math.inf))

    @classmethod
    def of_values(cls, family: str, values) -> "Domain":
        return cls(family, "\\{" + ", ".join(str(v) for v in values) + "\\}")

    @property
    def finite(self) -> bool:
        return self.kind == "finite"

    def reduce_power(self, base: sp.Basic, n: int) -> sp.Basic | None:
        """``base**n`` reduced modulo the polynomial of a finite domain, or None when the
        domain is not finite or the power is already minimal."""
        if not self.finite or n < len(self.values):
            return None
        t = sp.Dummy("t")
        poly = sp.Mul(*[t - v for v in self.values])
        return sp.rem(t ** n, poly, t).subs(t, base)

    def sample(self, rng: random.Random) -> float | None:
        """A synthetic value inside the domain, or None for an unknown domain."""
        if self.kind == "finite":
            return float(rng.choice(self.values))
        if self.kind == "real":
            return rng.uniform(-2.0, 2.0)
        if self.kind == "integer":
            lo = 0 if math.isinf(self.lo) else int(self.lo)
            return float(rng.randint(lo, lo + 5))
        if self.kind == "interval":
            lo, hi = self.lo, self.hi
            if math.isinf(lo) and math.isinf(hi):
                return rng.uniform(-2.0, 2.0)
            if math.isinf(hi):
                return rng.uniform(lo + 0.1, lo + 3.0)
            if math.isinf(lo):
                return rng.uniform(hi - 3.0, hi - 0.1)
            pad = 0.05 * (hi - lo)
            return rng.uniform(lo + pad, hi - pad)
        return None
