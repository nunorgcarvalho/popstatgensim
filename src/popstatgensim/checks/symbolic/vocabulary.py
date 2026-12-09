"""The symbols a document's identities are written in: indexed families, indices and functions.

A :class:`Family` is one symbol of the document's notation with its index slots
(``G^{(u)}_{ik}`` is the family ``G_allele`` with slots ``u`` origin, ``i`` individual, ``k``
site). Names follow the ids of the shared symbol vocabulary (the ``id`` of each entry of the
LaTeX front end's symbol table, ``tests/checks/fixtures/psgw_symbols.yaml``), so a tree parsed
from the document's LaTeX maps onto the same SymPy objects as the hand-encoded steps.

A family records only what is needed to *write* expressions and to know which quantities are
random in which averaging context: genotypes are random over individuals, effect sizes over
variants. Facts about a family (its domain, its moments, its independence from others) are not
declared here but come from the premises a step cites (:mod:`.premises`), so that a check
shows which document items it rests on; a variable's domain comes from the document's
``domain`` keys. ``sample`` is only a fallback for the numeric spot check, used for a family
whose domain the document does not state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.printing.latex import LatexPrinter

from .operators import MOMENTS, OVERS, base_of, given_of

__all__ = ["Family", "Vocabulary", "Parent", "SAMPLES"]

SAMPLES = ("real", "unit", "positive", "binary", "sign")

_PARENT = re.compile(r"^([A-Za-z])\((.+)\)$")


class Parent(sp.Function):
    """The parent of an individual on one side: ``Parent(u, i)`` is the document's ``u(i)``.

    An index value, not a family: it fills an individual slot (``x_{u(i),k}`` is
    ``x[Parent(u, i), k]``), so a symbol indexed by a parent is that parent's variable. Its
    first argument is an origin (an index letter ``u`` or a literal ``m``, ``p``), its second an
    individual, possibly a parent itself (``m(p(i))``, the paternal grandmother). A rule over
    ``u`` and ``i`` reaches inside it, so ``x^{(u)}_{ik} = \tfrac12 x_{u(i),k} + ...`` applies
    at ``u = m``.
    """
    nargs = 2

    @classmethod
    def eval(cls, origin, individual):  # noqa: D102 - SymPy hook; None keeps it unevaluated
        return None

    def _sympystr(self, printer) -> str:
        return f"{printer._print(self.args[0])}({printer._print(self.args[1])})"

    def _latex(self, printer, exp=None) -> str:
        out = f"{printer._print(self.args[0])}({printer._print(self.args[1])})"
        return out if exp is None else f"{out}^{{{exp}}}"


def _sorted_arguments(cls, *args):
    """SymPy ``eval`` hook of a symmetric function: its arguments in canonical order."""
    ordered = sorted(args, key=sp.default_sort_key)
    if list(args) != ordered:
        return cls(*ordered)
    return None


@dataclass(frozen=True)
class Family:
    """One symbol of the notation.

    Parameters
    ----------
    name : str
        Its id in the shared vocabulary (``G_allele``, ``x_std``, ``beta``).
    slots : tuple of (letter, index type)
        Index placeholders in order (``(("u", "origin"), ("i", "individual"), ("k", "site"))``);
        empty for a scalar.
    random_over : frozenset of str
        Averaging contexts in which it is a random quantity (``"individuals"``,
        ``"variants"``); elsewhere a moment operator treats it as a constant.
    sample : str
        Fallback values for the numeric spot check when the document states no domain:
        ``real``, ``unit`` (the open interval (0, 1)), ``positive``, ``binary`` ({0, 1}) or
        ``sign`` ({-1, 1}). Not a premise.
    latex : str, optional
        A ``%``-template over the slot letters for printing, ``r"G^{(%(u)s)}_{%(i)s%(k)s}"``;
        for a function, over the argument positions, ``r"f_g(%(0)s)"``.
    function : bool
        An unknown function of the document (``f_g``, ``f_\\beta``). Its slots, if any, are
        leading index arguments (``f^{(k)}_g(\\cdot, \\cdot)`` is ``f_g_site(k, ., .)``). Its
        randomness is that of its arguments.
    heads : tuple of str
        For a function: how the document writes its name before ``(``, in LaTeX, with the
        slot letters as placeholders and the document's macros allowed (``f_g``,
        ``f_g^{(k)}``, ``\\fbeta``). The adapter parses such applications.
    symmetric : bool
        For a function of a pair (``\\IBS``, ``\\IBD``): an indicator of an unordered pair,
        so its arguments are put in a canonical order and ``IBD(a, b)`` is ``IBD(b, a)``.
        Part of what the function is, not a premise.
    information : bool
        An information set (``\\Tinfo``, ``\\Pinfo``): it appears only after the bar of a
        conditional moment, never as a value.
    determined_by : frozenset of str
        The information sets (family names) that determine it: given any of them, or any
        finer one, it is a constant (the transmission indicators given ``\\Tinfo``). What the
        symbol *is*, from its definition, not a premise.
    """

    name: str
    slots: tuple[tuple[str, str], ...] = ()
    random_over: frozenset[str] = frozenset()
    sample: str = "real"
    latex: str | None = None
    function: bool = False
    heads: tuple[str, ...] = ()
    symmetric: bool = False
    information: bool = False
    determined_by: frozenset[str] = frozenset()

    def __post_init__(self):
        if self.sample not in SAMPLES:
            raise ValueError(f"{self.name}: sample {self.sample!r} is not one of {SAMPLES}")
        object.__setattr__(self, "random_over", frozenset(self.random_over))
        object.__setattr__(self, "determined_by", frozenset(self.determined_by))
        if self.information and (self.slots or self.function or self.random_over):
            raise ValueError(f"{self.name}: an information set is a plain, non-random symbol")
        object.__setattr__(self, "heads", tuple(self.heads))
        if self.heads and not self.function:
            raise ValueError(f"{self.name}: only a function has heads")
        if self.symmetric and not self.function:
            raise ValueError(f"{self.name}: only a function is symmetric")

    @property
    def letters(self) -> tuple[str, ...]:
        return tuple(letter for letter, _ in self.slots)


@dataclass
class Vocabulary:
    """The families of one document, with its index letters, index literals and set sizes.

    Parameters
    ----------
    families : iterable of Family
    literals : mapping, index type -> iterable of literal values
        Index values that name a fixed member (``{"origin": ["m", "p"]}``).
    sizes : mapping, index type -> family name
        The scalar that counts an index set (``{"site": "M"}``), for sums over the whole set.
    refines : mapping, information set -> information sets
        Which information sets each one refines (``{"T_info": ["P_info"]}``: conditioning on
        the transmissions conditions on the pedigree). Used transitively.
    """

    families: Iterable[Family]
    literals: Mapping[str, Iterable[str]] = field(default_factory=dict)
    sizes: Mapping[str, str] = field(default_factory=dict)
    refines: Mapping[str, Iterable[str]] = field(default_factory=dict)

    def __post_init__(self):
        self.by_name: dict[str, Family] = {}
        for fam in self.families:
            if fam.name in self.by_name:
                raise ValueError(f"family {fam.name!r} declared twice")
            self.by_name[fam.name] = fam
        self.families = tuple(self.by_name.values())
        # Every family symbol is real, so that the label of the parameter p (real) is a different
        # SymPy symbol from the origin literal p (no assumptions), although both print as "p".
        self._objects: dict[str, sp.Basic] = {}
        for fam in self.families:
            if fam.function:
                self._objects[fam.name] = sp.Function(fam.name, real=True)
                if fam.symmetric:
                    self._objects[fam.name].eval = classmethod(_sorted_arguments)
            elif fam.slots:
                self._objects[fam.name] = sp.IndexedBase(fam.name, real=True)
            else:
                self._objects[fam.name] = sp.Symbol(fam.name, real=True)
        self._literals: dict[tuple[str, str], sp.Symbol] = {}
        for kind, values in self.literals.items():
            for v in values:
                self._literals[(kind, v)] = sp.Symbol(v)
        self._reserved = set(self._literals.values()) | set(OVERS.values()) | {
            obj.label for obj in self._objects.values() if isinstance(obj, sp.IndexedBase)}
        self._labels = {obj.label.name if isinstance(obj, sp.IndexedBase) else obj.name: name
                        for name, obj in self._objects.items()
                        if not self.by_name[name].function}
        infos = {f.name for f in self.families if f.information}
        for fam in self.families:
            if fam.determined_by - infos:
                raise ValueError(f"{fam.name}: determined by {sorted(fam.determined_by - infos)}, "
                                 "which are not information sets")
        self.refines = {k: tuple(v) for k, v in self.refines.items()}
        for k, v in self.refines.items():
            if k not in infos or set(v) - infos:
                raise ValueError(f"refines: {k} -> {v} names a non-information family")

    # -- information sets -------------------------------------------------------------------

    def implied(self, infos: Iterable[str]) -> frozenset[str]:
        """The information sets known when ``infos`` are: themselves and every set they
        refine, transitively."""
        out, todo = set(), list(infos)
        while todo:
            i = todo.pop()
            if i not in out:
                out.add(i)
                todo += self.refines.get(i, ())
        return frozenset(out)

    def information_of(self, over: sp.Basic) -> frozenset[str]:
        """The information sets a context conditions on, with what they imply."""
        return self.implied(str(g) for g in given_of(over))

    def finer(self, a: sp.Basic, b: sp.Basic) -> bool:
        """Whether the context ``a`` conditions on at least what ``b`` does (same base)."""
        return base_of(a) == base_of(b) and self.information_of(b) <= self.information_of(a)

    # -- building expressions ---------------------------------------------------------------

    def __contains__(self, name: str) -> bool:
        return name in self.by_name

    def __getitem__(self, name: str) -> Family:
        try:
            return self.by_name[name]
        except KeyError:
            raise KeyError(f"no family {name!r} in the vocabulary") from None

    def obj(self, name: str) -> sp.Basic:
        """The SymPy object of a family: an ``IndexedBase``, a ``Symbol`` or a ``Function``."""
        self[name]
        return self._objects[name]

    def __call__(self, name: str, *indices) -> sp.Expr:
        """The family ``name`` at the given indices: ``V("G_allele", "u", "i", "k")``.

        An index is a SymPy expression or a string; a string is a literal of the slot's index
        type when declared as one (``"m"`` in an origin slot), else an index letter.
        """
        fam = self[name]
        if fam.function:
            n = len(fam.slots)
            idx = [self.index_value(kind, v) for (_, kind), v in zip(fam.slots, indices[:n])]
            return self._objects[name](*idx, *indices[n:])
        if len(indices) != len(fam.slots):
            raise ValueError(f"{name} takes {len(fam.slots)} indices {fam.letters}, "
                             f"got {len(indices)}")
        if not fam.slots:
            return self._objects[name]
        idx = [self.index_value(kind, v) for (_, kind), v in zip(fam.slots, indices)]
        return self._objects[name][tuple(idx)]

    def index_value(self, kind: str, value) -> sp.Basic:
        """A slot value: a literal of type ``kind``, an index letter, or, for an individual, a
        parent of one (``"u(i)"``, ``"m(p(i))"``; see :meth:`parent`), as a SymPy object."""
        if isinstance(value, sp.Basic):
            return value
        if (kind, value) in self._literals:
            return self._literals[(kind, value)]
        if kind == "individual" and "(" in value:
            return self.parent(value)
        return self.index(value)

    def parent(self, value: str) -> sp.Basic:
        """The individual index expression ``value`` as a SymPy object: ``"u(i)"`` is
        ``Parent(u, i)``, ``"m(p(i))"`` is ``Parent(m, Parent(p, i))``; a bare letter is that
        index letter. The origin is a literal when declared as one (``m``), else an index
        letter. Anything else raises ``ValueError``."""
        value = value.replace(" ", "")
        if re.fullmatch(r"[A-Za-z]'*", value):
            return self.index(value)
        m = _PARENT.match(value)
        if m is None:
            raise ValueError(f"{value!r} is not an individual index expression")
        side, inner = m.groups()
        origins = {l for fam in self.families for l, kind in fam.slots if kind == "origin"}
        if ("origin", side) not in self._literals and side not in origins:
            raise ValueError(f"{side!r} in {value!r} is not an origin letter or literal")
        return Parent(self.index_value("origin", side), self.parent(inner))

    def is_parent_expression(self, value: str) -> bool:
        """Whether ``value`` is a (possibly nested) parent of an individual letter."""
        try:
            return isinstance(self.parent(value), Parent)
        except ValueError:
            return False

    @staticmethod
    def index(letter: str) -> sp.Symbol:
        """The SymPy symbol of an index letter (no assumptions; distinct from family symbols)."""
        return sp.Symbol(letter)

    def is_index_letter(self, s: sp.Symbol) -> bool:
        """Whether ``s`` is an index letter: not a family symbol, an ``IndexedBase`` label, an
        index literal or an averaging context."""
        if s in self._reserved:
            return False
        return self.family_of(s) is None

    def literal(self, kind: str, value: str) -> sp.Symbol:
        return self._literals[(kind, value)]

    def size(self, kind: str) -> sp.Expr:
        """The scalar that counts the index set ``kind`` (``M`` for sites)."""
        try:
            return self(self.sizes[kind])
        except KeyError:
            raise KeyError(f"no size declared for index type {kind!r}") from None

    def symbol_entries(self) -> list[dict]:
        """Entries for the LaTeX front end's symbol table (``tex``, ``id``, ``indices``), one per
        family with a ``latex`` template (functions excluded: the adapter reads applications
        itself), written with the family's own slot letters, plus the index literals."""
        out: list[dict] = []
        for fam in self.families:
            if fam.function or not fam.latex:
                continue
            entry = {"tex": fam.latex % {letter: letter for letter in fam.letters},
                     "id": fam.name, "indices": dict(fam.slots)}
            counts = [kind for kind, name in self.sizes.items() if name == fam.name]
            if counts:
                entry["size_of"] = counts[0]
            out.append(entry)
        return out

    def literal_values(self) -> dict[str, list[str]]:
        """The index literals by index type (``{"origin": ["m", "p"]}``)."""
        return {kind: list(values) for kind, values in self.literals.items()}

    # -- reading expressions ----------------------------------------------------------------

    def latex(self, expr: sp.Basic) -> str:
        """``expr`` in the document's notation, using the families' ``latex`` templates."""
        return _DocumentPrinter(self).doprint(expr)

    def family_of(self, atom: sp.Basic) -> Family | None:
        """The family of an ``Indexed``, a family ``Symbol`` or a function application."""
        if isinstance(atom, sp.Indexed):
            name = self._labels.get(atom.base.label.name)
            if name is not None and self._objects[name] == atom.base:
                return self.by_name[name]
            return None
        if isinstance(atom, AppliedUndef):
            fam = self.by_name.get(atom.func.__name__)
            return fam if fam is not None and fam.function else None
        if isinstance(atom, sp.Symbol):
            name = self._labels.get(atom.name)
            if name is not None and self._objects[name] == atom:
                return self.by_name[name]
        return None

    def random_atoms(self, expr: sp.Basic, over: sp.Basic) -> set[sp.Basic]:
        """The leaves of ``expr`` that are random in the context ``over``.

        Leaves are ``Indexed`` objects and family scalars. An undeclared ``Indexed`` counts as
        random (the conservative choice: it is never pulled out of an expectation). In a
        conditional context (:class:`.Given`) a family determined by what is conditioned on is
        a constant. A moment node is a number, unless it is itself conditional on information
        the context does not hold (``\\Cov[x, y \\mid \\Tinfo]`` inside an expectation given
        ``\\Pinfo``): then the node is a random leaf.
        """
        name = str(base_of(over))
        known = self.information_of(over)
        out: set[sp.Basic] = set()

        def random(fam: Family) -> bool:
            return name in fam.random_over and not (fam.determined_by & known)

        def walk(e: sp.Basic) -> None:
            if isinstance(e, MOMENTS):
                inner = self.information_of(e.over)
                if inner and str(base_of(e.over)) == name and not inner <= known:
                    out.add(e)
                return
            if isinstance(e, sp.Indexed):
                fam = self.family_of(e)
                if fam is None or random(fam):
                    out.add(e)
                return
            if isinstance(e, sp.Symbol):
                fam = self.family_of(e)
                if fam is not None and random(fam):
                    out.add(e)
                return
            for a in e.args:
                walk(a)

        walk(expr)
        return out

    def is_random(self, expr: sp.Basic, over: sp.Basic) -> bool:
        return bool(self.random_atoms(expr, over))

    def families_in(self, expr: sp.Basic) -> set[str]:
        """Names of the families whose leaves appear in ``expr`` (outside moment nodes)."""
        out: set[str] = set()

        def walk(e: sp.Basic) -> None:
            if isinstance(e, MOMENTS):
                return
            if isinstance(e, (sp.Indexed, sp.Symbol)):
                fam = self.family_of(e)
                out.add(fam.name if fam is not None else str(e))
                return
            for a in e.args:
                walk(a)

        walk(expr)
        return out


class _DocumentPrinter(LatexPrinter):
    """SymPy's LaTeX printer with the families' templates for indexed symbols and functions."""

    def __init__(self, vocab: Vocabulary):
        super().__init__()
        self.vocab = vocab

    def _print_Indexed(self, expr):
        fam = self.vocab.family_of(expr)
        if fam is None or fam.latex is None:
            return super()._print_Indexed(expr)
        return fam.latex % {letter: self._print(v) for letter, v in zip(fam.letters,
                                                                       expr.indices)}

    def _print_Symbol(self, expr, style="plain"):
        fam = self.vocab.family_of(expr)
        if fam is not None and fam.latex is not None:
            return fam.latex
        return super()._print_Symbol(expr, style)

    def _print_Function(self, expr, exp=None):
        fam = self.vocab.family_of(expr)
        if fam is None or fam.latex is None:
            return super()._print_Function(expr, exp)
        out = fam.latex % {str(n): self._print(a) for n, a in enumerate(expr.args)}
        return out if exp is None else r"\left(%s\right)^{%s}" % (out, exp)
