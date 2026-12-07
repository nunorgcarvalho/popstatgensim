"""The input layer: from psgs expression trees and extractor items to steps.

Kept thin on purpose, because the psgw markup and its extractor's JSON are still being designed
(task-20261202-163704). Two pieces:

:class:`ExprReader`
    Converts a :mod:`popstatgensim.checks.core.expr` tree to SymPy over a :class:`.Vocabulary`
    whose family names are the tree's symbol ids. Trees come from the existing LaTeX front end
    (:mod:`popstatgensim.checks.core.latex`), so the checker reads the document's own LaTeX
    through the same symbol table the measured checks use. Anything outside what the checker
    understands raises :class:`AdapterError` with a reason, and the step becomes
    ``not_checkable`` with that reason.

:func:`items_from_extractor`
    Turns extractor items (provisional shape, below) into :class:`.Step` and :class:`.Display`
    objects. Only this function knows the JSON's key names; when the extractor settles, only it
    changes.

Provisional item shape (one item of the extractor's JSON)::

    {"id": "genotype-mean", "follows": "identity",
     "dependson": ["eq:genotype", "eq:allele-freq"],
     "over": "individuals",                       # optional; the hidden `over` key
     "tex": "\\\\E[G_{ik}] = 2 p_k"}                 # an inline claim, or ...
    {"id": "eq:genetic-value", "follows": "identity",
     "lines": [{"tex": "g_i = ... = ...", "via": ["eq:additive-pheno-g", "Additivity"]},
               {"tex": "= \\\\sum_{k=1}^{M} \\\\beta_k x_{ik}", "via": ["eq:centered-genotype"]}]}

A display line after the first starts with its relation (the ``&=`` of an ``aligned`` block).
Items whose ``follows`` is not ``identity`` are skipped: only identities are algebraic steps.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Sequence

import sympy as sp

from ..core import expr as X
from .operators import Cov, E, Var, over_symbol
from .steps import Display, Line, Step
from .vocabulary import Vocabulary

__all__ = ["AdapterError", "ExprReader", "latex_reader", "items_from_extractor", "strip_markup"]

_LETTER = re.compile(r"^[A-Za-z]'*$")
_VIA = re.compile(r"\\via\s*\{[^{}]*\}")
_LABEL = re.compile(r"\\label\s*\{[^{}]*\}")


class AdapterError(ValueError):
    """A tree or an item uses something the symbolic checker does not read."""


class ExprReader:
    """Expression trees to SymPy, over ``vocab``; moments average over ``over``."""

    def __init__(self, vocab: Vocabulary, over: str = "individuals"):
        self.vocab = vocab
        self.over = over_symbol(over)

    def __call__(self, node: X.Node) -> sp.Basic:
        return self.read(node)

    def read(self, node: X.Node) -> sp.Basic:
        if isinstance(node, X.Num):
            v = node.value
            return sp.Integer(v) if isinstance(v, int) else sp.nsimplify(v, rational=True)
        if isinstance(node, X.Sym):
            return self._sym(node)
        if isinstance(node, X.Op):
            return self._op(node)
        if isinstance(node, X.Sum):
            return self._sum(node)
        if isinstance(node, X.Stat):
            return self._stat(node)
        raise AdapterError(f"{type(node).__name__} nodes are not read by the symbolic checker")

    def _sym(self, node: X.Sym) -> sp.Basic:
        if node.role or node.trait:
            raise AdapterError(f"{node.name}: roles and trait qualifiers are not supported")
        if node.name not in self.vocab:
            raise AdapterError(f"symbol {node.name!r} has no family in the vocabulary")
        fam = self.vocab[node.name]
        given = node.index_map
        values = []
        for letter, kind in fam.slots:
            if letter not in given:
                raise AdapterError(f"{node.name}: index {letter} is not bound")
            value = given[letter]
            if (kind, value) not in self.vocab._literals and not _LETTER.match(value):
                raise AdapterError(f"{node.name}: index value {value!r} (an index expression) "
                                   "is not supported")
            values.append(value)
        return self.vocab(node.name, *values)

    def _op(self, node: X.Op) -> sp.Basic:
        a = [self.read(x) for x in node.args]
        op = node.op
        if op == "add":
            return sp.Add(*a)
        if op == "mul":
            return sp.Mul(*a)
        if op == "div":
            return a[0] / a[1]
        if op == "pow":
            return a[0] ** a[1]
        if op == "neg":
            return -a[0]
        if op in ("sqrt", "log", "exp"):
            return getattr(sp, op)(a[0])
        if op == "log2":
            return sp.log(a[0], 2)
        if op == "abs":
            return sp.Abs(a[0])
        raise AdapterError(f"operator {op!r} is not an algebraic term")

    def _sum(self, node: X.Sum) -> sp.Basic:
        if node.excluding:
            raise AdapterError(f"sums excluding a term (sum over {node.index} != "
                               f"{node.excluding}) are not supported yet")
        kind = node.over or "site"
        k = self.vocab.index(node.index)
        if node.lower is None and node.upper is None:
            try:
                lo, hi = sp.S.One, self.vocab.size(kind)
            except KeyError:
                raise AdapterError(f"no size declared for a sum over {kind}s") from None
        else:
            lo = self.read(node.lower) if node.lower is not None else sp.S.One
            hi = self.read(node.upper) if node.upper is not None else self.vocab.size(kind)
        return sp.Sum(self.read(node.body), (k, lo, hi))

    def _stat(self, node: X.Stat) -> sp.Basic:
        if node.given:
            raise AdapterError("conditional moments are outside the first version")
        options = node.option_map
        over = over_symbol(options.pop("over")) if "over" in options else self.over
        if options:
            raise AdapterError(f"{node.stat}: options {sorted(options)} are not supported")
        args = [self.read(a) for a in node.args]
        if node.stat == "mean" and len(args) == 1:
            return E(args[0], over)
        if node.stat == "var" and len(args) == 1:
            return Var(args[0], over)
        if node.stat == "cov" and len(args) == 2:
            return Cov(args[0], args[1], over)
        raise AdapterError(f"statistic {node.stat!r} with {len(args)} arguments is not "
                           "supported")


def strip_markup(tex: str) -> str:
    """The line's mathematics: ``\\via{...}``, ``\\label{...}`` and alignment ``&`` removed."""
    return _VIA.sub("", _LABEL.sub("", tex)).replace("&", " ")


Side = tuple[sp.Basic | None, str]
Parse = Callable[[str, str], tuple[list[Side], list[str]]]


def latex_reader(table, vocab: Vocabulary) -> Parse:
    """A ``parse(tex, over)`` over the LaTeX front end's ``SymbolTable``: returns the sides
    (each ``(expr, "")`` or ``(None, reason)``; an empty side is ``(None, "")``) and the
    relations of a chain."""
    from ..core.latex import parse_sides

    def parse(tex: str, over: str = "individuals") -> tuple[list[Side], list[str]]:
        reader = ExprReader(vocab, over)
        results, relations, _qualifier = parse_sides(strip_markup(tex), table)
        sides: list[Side] = []
        for r in results:
            if r.tree is None:
                empty = not r.tex.strip()
                sides.append((None, "" if empty else f"{r.error}"))
                continue
            try:
                sides.append((reader(r.tree), ""))
            except AdapterError as err:
                sides.append((None, str(err)))
        return sides, relations

    return parse


def items_from_extractor(items: Iterable[Mapping[str, Any]], parse: Parse,
                         only_identities: bool = True) -> list[Step | Display]:
    """Steps and displays from extractor items (shape in the module docstring)."""
    out: list[Step | Display] = []
    for item in items:
        if only_identities and item.get("follows") != "identity":
            continue
        over = item.get("over", "individuals")
        deps = tuple(item.get("dependson", ()))
        if "lines" in item:
            out.append(_display(item["id"], item["lines"], deps, over, parse))
        elif "tex" in item:
            out.append(_display(item["id"], [{"tex": item["tex"], "via": deps}], deps, over,
                                parse, inline=True))
        else:
            raise AdapterError(f"{item.get('id')}: an item needs 'tex' or 'lines'")
    return out


def _display(id: str, lines: Sequence[Mapping[str, Any]], deps: tuple[str, ...], over: str,
             parse: Parse, inline: bool = False) -> Step | Display:
    start: sp.Basic | None = None
    start_problem = ""
    out_lines = []
    for n, line in enumerate(lines):
        sides, relations = parse(line["tex"], over)
        via = tuple(line.get("via", ())) or (deps if n == 0 and inline else ())
        first, problem = sides[0]
        if n == 0:
            if first is None and not problem:
                raise AdapterError(f"{id}: the first line has no left side")
            start, start_problem = first, problem
        elif first is not None or problem:
            raise AdapterError(f"{id}: line {n + 1} does not start with a relation")
        rights = sides[1:]
        out_lines.append(Line(tuple(zip(relations, [s for s, _ in rights])), via, line["tex"],
                              tuple(p for _, p in rights)))
    display = Display(id, start, tuple(out_lines), deps, start_problem)
    if inline:
        steps, definitions = display.steps()
        if len(steps) == 1 and not definitions:
            s = steps[0]
            return Step(id, s.lhs, s.rhs, s.relation, s.cites, lines[0]["tex"], s.problem)
    return display
