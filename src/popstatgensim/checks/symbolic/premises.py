"""Premises: what each document item contributes to an algebraic check, keyed by its id.

A step cites document items (the ids in its ``\\via{...}`` or its claim's ``\\dependson{...}``).
The :class:`Registry` maps each id to a :class:`Premise`, which contributes any of

- **rewrite rules** (:class:`Rule`): an equation oriented left to right, holding for every
  value of its generic indices. Definitions (``x^{(u)}_{ik} := G^{(u)}_{ik} - p_k``), structural
  equations (Linearity: ``f^{(k)}_g(G^{(m)}_{ik}, G^{(p)}_{ik}) = \\beta_k G_{ik}``) and moment
  facts (``\\E[G^{(u)}_{ik}] = p_k``) all take this form; a moment fact is a rule whose left side
  is a moment node.
- **domains** (:class:`.Domain`, the ``domain`` key of the psgw markup, in LaTeX set notation):
  a family takes values in a set; a finite set makes its powers reduce
  (Biallelic, ``\\{0, 1\\}``: ``(G^{(u)}_{ik})^2 = G^{(u)}_{ik}``; the sign's definition,
  ``\\{-1, 1\\}``: ``\\delta_k^2 = 1``).
- **independences** (:class:`Independence`): groups of families mutually independent in an
  averaging context, so an expectation of a product of functions of different groups factors
  (``\\delta_k`` independent of ``\\Binfo_k`` over variants).

A premise has a ``kind``. ``definition`` premises (a symbol's definition, or a definition's
domain such as ``\\delta_k \\in \\{-1, 1\\}``) are always available, cited or not, because every
item uses the definitions of its symbols (the user's ruling of 2026-12-07: ``\\dependson`` need
not list definitions);
a check reports which ones it used without a citation. Every other kind (``structural``,
``assumption``, ``result``) is used only when cited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import sympy as sp
from sympy.core.function import AppliedUndef

from .domains import Domain
from .operators import MOMENTS, OVERS
from .vocabulary import Parent, Vocabulary

__all__ = ["Rule", "Domain", "Independence", "Premise", "Registry", "KINDS", "head_of"]

KINDS = ("definition", "structural", "assumption", "result")


def head_of(expr: sp.Basic) -> tuple:
    """The key rules are filed under: what kind of node their left side is."""
    if isinstance(expr, MOMENTS):
        return ("moment", type(expr).__name__)
    if isinstance(expr, sp.Indexed):
        return ("indexed", expr.base.label.name, len(expr.indices))
    if isinstance(expr, AppliedUndef):
        return ("function", expr.func.__name__)
    if isinstance(expr, sp.Symbol) and not isinstance(expr, sp.Wild):
        return ("symbol", expr.name)
    if isinstance(expr, sp.Pow) and head_of(expr.base) != ("other",):
        return ("pow",) + head_of(expr.base)
    return ("other",)


def introduces_parent(lhs: sp.Basic, rhs: sp.Basic) -> bool:
    """Whether ``rhs`` holds a parent index that ``lhs`` does not: the equation expresses an
    individual's quantity through its parents' (``x^{(u)}_{ik} := T^{(u)}_{ik}
    \\breve{x}^{(m)}_{u(i),k} + ...``, ``x_{ik} = \\tfrac12 x_{m(i),k} + ...``)."""
    return bool(rhs.atoms(Parent) - lhs.atoms(Parent))


@dataclass(frozen=True)
class Rule:
    """``lhs -> rhs`` for every value of the wildcards; ``lhs`` is one node, not a sum or
    product (an indexed symbol, a scalar, a function application, a moment node, or a power
    of one of these)."""
    lhs: sp.Basic
    rhs: sp.Basic
    text: str = ""

    def __post_init__(self):
        if head_of(self.lhs) == ("other",):
            raise ValueError(f"a rule's left side must be a symbol, an indexed symbol, a "
                             f"function application, a moment node or a power of one, "
                             f"not {self.lhs}")
        missing = self.rhs.atoms(sp.Wild) - self.lhs.atoms(sp.Wild)
        if missing:
            raise ValueError(f"rule {self.lhs} -> {self.rhs}: the right side uses wildcards "
                             f"the left side does not bind: {sorted(map(str, missing))}")

    @property
    def head(self) -> tuple:
        return head_of(self.lhs)

    def apply(self, expr: sp.Basic) -> sp.Basic | None:
        """The rewritten node if ``expr`` matches the left side, else ``None``."""
        if head_of(expr) != self.head:
            return None
        m = expr.match(self.lhs)
        if m is None:
            return None
        return self.rhs.xreplace(m)


@dataclass(frozen=True)
class Independence:
    """The families in different ``groups`` are mutually independent over ``over``."""
    groups: tuple[frozenset[str], ...]
    over: str

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(frozenset(g) for g in self.groups))
        if self.over not in OVERS:
            raise ValueError(f"unknown averaging context {self.over!r}")

    def group_of(self, family: str) -> int | None:
        for n, g in enumerate(self.groups):
            if family in g:
                return n
        return None


@dataclass(frozen=True)
class Premise:
    """What one document item (box, equation label, inline claim, definition) contributes."""
    id: str
    kind: str
    rules: tuple[Rule, ...] = ()
    domains: tuple[Domain, ...] = ()
    independences: tuple[Independence, ...] = ()
    statement: str = ""
    note: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.id}: kind {self.kind!r} is not one of {KINDS}")

    @property
    def implicit(self) -> bool:
        """Available without a citation (definitions only)."""
        return self.kind == "definition"


class Registry:
    """Premises of one document keyed by id, with aliases (a box id and its equation label,
    or a ``subequations`` label standing for its parts)."""

    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab
        self.premises: dict[str, Premise] = {}
        self.aliases: dict[str, tuple[str, ...]] = {}
        #: id -> premises that come with it when it is cited (an identity that also defines
        #: its symbol, ``f_i := \pi_{ii} - 1 = ... = \frac1M \sum_k \Theta^{(mp)}_{iik}``: the
        #: definition is the premise, its established result a companion). A companion is
        #: tried before the premise it accompanies.
        self.companions: dict[str, tuple[str, ...]] = {}

    # -- building -----------------------------------------------------------------------------

    def add(self, premise: Premise) -> Premise:
        if premise.id in self.premises or premise.id in self.aliases:
            raise ValueError(f"premise {premise.id!r} registered twice")
        self.premises[premise.id] = premise
        return premise

    def alias(self, id: str, targets: str | Sequence[str]) -> None:
        """Make ``id`` stand for the premises ``targets``."""
        if id in self.premises or id in self.aliases:
            raise ValueError(f"id {id!r} registered twice")
        self.aliases[id] = (targets,) if isinstance(targets, str) else tuple(targets)

    def generic_symbols(self, *exprs: sp.Basic) -> list[sp.Symbol]:
        """The index letters free in ``exprs``: plain symbols that are not index literals, not
        family symbols and not averaging contexts."""
        out: set[sp.Symbol] = set()
        for e in exprs:
            for s in e.free_symbols:
                if isinstance(s, sp.Symbol) and not isinstance(s, (sp.Dummy, sp.Wild)) and \
                        self.vocab.is_index_letter(s):
                    out.add(s)
        return sorted(out, key=lambda s: s.name)

    def rule(self, lhs: sp.Basic, rhs: sp.Basic, generic: Iterable[sp.Symbol] | None = None,
             text: str = "") -> Rule:
        """A rule from the equation ``lhs = rhs`` with the index letters ``generic`` (default:
        every index letter free in ``lhs``) turned into wildcards."""
        lhs, rhs = sp.sympify(lhs), sp.sympify(rhs)
        if generic is None:
            generic = self.generic_symbols(lhs)
        # A sum in the right side gets a fresh bound index, so that applying the rule inside
        # another sum over the same letter cannot capture it.
        rhs = rhs.replace(lambda e: isinstance(e, sp.Sum),
                          lambda e: e.xreplace({lim[0]: sp.Dummy(lim[0].name)
                                                for lim in e.limits}))
        # A rule that expresses an individual through its parents (x_{ik} = x_{m(i),k}/2 + ...)
        # would rewrite the parents' terms it produces, then the grandparents', without end (or
        # trade a parent's own variable for its ancestors'): its wildcards match only plain
        # index values, so it expands the individuals a step names by one generation and never
        # reaches into a parent index.
        props = [lambda e: not e.has(Parent)] if introduces_parent(lhs, rhs) else []
        wilds = {s: sp.Wild(f"{s.name}_", properties=props) for s in generic}
        return Rule(lhs.xreplace(wilds), rhs.xreplace(wilds), text or f"{lhs} = {rhs}")

    def premise(self, id: str, kind: str, *,
                equations: Sequence[tuple[sp.Basic, sp.Basic]] = (),
                domains: Mapping[str, str | Sequence] | None = None,
                independent: Sequence[tuple[Sequence[Sequence[str]], str]] = (),
                statement: str = "", note: str = "") -> Premise:
        """Register a premise from equations (oriented left to right), domains (family ->
        LaTeX, ``{"G_allele": r"\\{0, 1\\}"}``, or a sequence of values) and independences
        (``[([["delta"], ["B_info"]], "variants")]``)."""
        doms = []
        for fam, d in (domains or {}).items():
            self.vocab[fam]
            doms.append(Domain(fam, d) if isinstance(d, str) else Domain.of_values(fam, d))
        return self.add(Premise(
            id=id, kind=kind,
            rules=tuple(self.rule(l, r) for l, r in equations),
            domains=tuple(doms),
            independences=tuple(Independence(tuple(map(frozenset, g)), o)
                                for g, o in independent),
            statement=statement, note=note))

    def add_result(self, id: str, lhs: sp.Basic, rhs: sp.Basic, statement: str = "",
                   note: str = "") -> Premise:
        """Register an established result (an identity) as a premise later steps can cite."""
        return self.premise(id, "result", equations=[(lhs, rhs)], statement=statement,
                            note=note)

    # -- reading ------------------------------------------------------------------------------

    def __contains__(self, id: str) -> bool:
        return id in self.premises or id in self.aliases

    def resolve(self, ids: Iterable[str]) -> tuple[list[Premise], list[str]]:
        """The premises the ids stand for (aliases expanded), and the ids not registered."""
        found: dict[str, Premise] = {}
        missing: list[str] = []

        def visit(i: str, seen: frozenset) -> None:
            if i in seen:
                raise ValueError(f"alias cycle through {i!r}")
            if i in self.premises:
                for c in self.companions.get(i, ()):
                    found.setdefault(c, self.premises[c])
                found.setdefault(i, self.premises[i])
            elif i in self.aliases:
                for t in self.aliases[i]:
                    visit(t, seen | {i})
            elif i not in missing:
                missing.append(i)

        for i in ids:
            visit(i, frozenset())
        return list(found.values()), missing

    def canonical(self, ids: Iterable[str]) -> set[str]:
        """The premise ids (aliases expanded) that ``ids`` stand for."""
        return {p.id for p in self.resolve(ids)[0]}

    def definitions(self) -> list[Premise]:
        return [p for p in self.premises.values() if p.implicit]

    def domains(self) -> dict[str, Domain]:
        """Every family's domain from the registry (definitions first), for sampling."""
        out: dict[str, Domain] = {}
        for p in sorted(self.premises.values(), key=lambda p: not p.implicit):
            for d in p.domains:
                out.setdefault(d.family, d)
        return out
