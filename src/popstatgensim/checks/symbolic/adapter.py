"""The input layer: the psgw markup (through the extractor's items) to steps and premises.

Kept thin on purpose: only this module knows the extractor's JSON key names (psgw
``scripts/extract_items.py``, schema_version 1 or 2), and only it changes when they do. The
markup names were settled with the user on 2026-12-07 (psgw ``tex/config.sty``):

- ``\\definition{<id>}{def, symbol, forms, kind, domain, aliases, related}``: a defined term;
- ``\\claim{<id or label>}{category, dependson, follows, approximate, over, pairs, domain,
  independent, restates, note}``: one per typed item;
- ``\\stmt{<id>}{$...$}``: an inline typed formula; ``\\via{...}`` closes each display line.

Pieces:

:class:`ExprReader`
    A :mod:`popstatgensim.checks.core.expr` tree to SymPy over a :class:`.Vocabulary` whose
    family names are the tree's symbol ids.
:class:`LatexReader`
    The document's LaTeX to SymPy: the existing LaTeX front end
    (:mod:`popstatgensim.checks.core.latex`) for everything but **function applications**
    (``f_g(\\Ginfo_i)``, ``f^{(k)}_g(G^{(m)}_{ik}, G^{(p)}_{ik})``, ``\\fbeta(\\Binfo_k)``), which
    the front end's subset does not include. This reader finds each application of a function
    family (by the family's ``heads``, macros expanded), parses its arguments, and hands the
    front end a placeholder symbol in its place.
:func:`items_from_extractor`
    Claims to :class:`.Step` and :class:`.Display` objects to check.
:func:`premises_from_extractor`
    Definitions and claims to premises in a :class:`.Registry`: equations become rewrite rules,
    ``domain`` keys become domains, ``independent`` keys become independences, and a
    distribution statement (``X \\sim \\mathrm{Bernoulli}(p)``, a law of :data:`LAWS`) its
    mean and variance rules and its support as a domain.

Anything the checker does not read raises :class:`AdapterError` with a reason; for a step, the
step becomes ``not_checkable`` with that reason.

The JSON (schema 1 and 2; they differ only in ``categories``): a top-level object with
``schema_version``, ``source``, ``categories`` (code -> family, or code -> {family, label}),
``labels``, ``items``, ``definitions``, ``terms``, ``revokes``, ``edges`` and ``warnings``.

- ``items``: ``id``, ``type`` (box, display, subequations, inline, hidden), ``category`` (null
  when untyped), ``line``, the ``\\claim`` keys (``dependson``, ``follows``, ``approximate``,
  ``over``, ``pairs``, ``domain`` as ``X \\in S``, ``independent`` as a list of statements each
  listing mutually independent members, ``restates``), ``tex`` (a string or a list),
  ``lines`` (``[{tex, via}]``, one per aligned row); a box adds ``kind``, ``restated``,
  ``aliases``, ``contains``; a display adds ``box`` and ``statement_of``; subequations
  ``parts``.
- ``definitions``: ``id``, ``symbol``, ``forms``, ``kind``, ``domain`` (a bare set),
  ``label`` (the display that defines it), ``symbols_yaml`` (the shared vocabulary ids).

The checker reads ``items``, ``definitions`` and ``categories``. Round 2's provisional shape
(a plain list of items, with ``type: definition`` entries and ``independent`` as a string,
groups separated by ``;``) is still accepted by the readers.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import sympy as sp

from ..core import expr as X
from .domains import Domain, split_membership
from .operators import MOMENTS, Corr, Cov, E, Given, Var, over_symbol
from .premises import Independence, Premise, Registry, head_of, introduces_parent
from .steps import Display, Line, Step
from .vocabulary import Vocabulary

__all__ = ["AdapterError", "ExprReader", "LatexReader", "latex_reader", "items_from_extractor",
           "premises_from_extractor", "strip_markup", "equations_of", "CATEGORY_KINDS",
           "SCHEMA_VERSION", "SCHEMA_VERSIONS", "ITEM_TYPES", "FAMILY_KINDS", "Extracted", "read_extracted",
           "is_typed", "symbol_table", "distribution_of", "LAWS"]

_LETTER = re.compile(r"^[A-Za-z]'*$")
_VIA = re.compile(r"\\via\s*\{[^{}]*\}")
_LABEL = re.compile(r"\\label\s*\{[^{}]*\}")

#: Premise kind by category family (the first letter of a psgw category).
CATEGORY_KINDS = {"S": "structural", "P": "assumption", "R": "result"}


class AdapterError(ValueError):
    """A tree, a line or an item uses something the symbolic checker does not read."""


# -- expression trees -------------------------------------------------------------------------

class ExprReader:
    """Expression trees to SymPy, over ``vocab``; moments average over ``over``.

    ``extra`` maps placeholder symbol names to SymPy expressions (function applications that
    :class:`LatexReader` parsed itself).
    """

    def __init__(self, vocab: Vocabulary, over: str = "individuals",
                 extra: Mapping[str, sp.Basic] | None = None):
        self.vocab = vocab
        self.over = over_symbol(over)
        self.extra = dict(extra or {})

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
        base = node.name.split(":")[0]
        if base in self.extra:
            return self.extra[base]
        if node.role or node.trait:
            raise AdapterError(f"{node.name}: roles and trait qualifiers are not supported")
        if node.name not in self.vocab:
            raise AdapterError(f"symbol {node.name!r} has no family in the vocabulary")
        fam = self.vocab[node.name]
        given = node.index_map
        if not given:           # the document's shorthand (E[g] for E[g_i]): generic indices
            given = {letter: letter for letter in fam.letters}
        values = []
        for letter, kind in fam.slots:
            if letter not in given:
                raise AdapterError(f"{node.name}: index {letter} is not bound")
            value = given[letter]
            if (kind, value) not in self.vocab._literals and not _LETTER.match(value):
                if kind == "individual" and self.vocab.is_parent_expression(value):
                    value = self.vocab.parent(value)        # u(i): that parent's variable
                else:
                    raise AdapterError(f"{node.name}: index value {value!r} (an index "
                                       "expression) is not supported")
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
        literals = self.vocab.literal_values().get(kind)
        if node.lower is None and node.upper is None and literals and kind not in self.vocab.sizes:
            # a whole-set sum over a set of literals (\sum_{u \in \{m,p\}}): written out
            body = self.read(node.body)
            return sp.Add(*[body.xreplace({k: self.vocab.literal(kind, v)}) for v in literals])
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
        options = node.option_map
        over = over_symbol(options.pop("over")) if "over" in options else self.over
        if options:
            raise AdapterError(f"{node.stat}: options {sorted(options)} are not supported")
        if node.given:
            over = Given(over, *[self._information(g) for g in node.given])
        args = [self.read(a) for a in node.args]
        if node.stat == "corr" and len(args) == 2:
            return Corr(args[0], args[1], over)
        if node.stat == "mean" and len(args) == 1:
            return E(args[0], over)
        if node.stat == "var" and len(args) == 1:
            return Var(args[0], over)
        if node.stat == "cov" and len(args) == 2:
            return Cov(args[0], args[1], over)
        raise AdapterError(f"statistic {node.stat!r} with {len(args)} arguments is not "
                           "supported")


    def _information(self, node: X.Node) -> sp.Basic:
        """What a conditional moment conditions on: an information set (``\\Tinfo``)."""
        if isinstance(node, X.Sym) and node.name in self.vocab and \
                self.vocab[node.name].information:
            return self.vocab(node.name)
        raise AdapterError("conditional moments given a variable (not an information set "
                           "such as \\Tinfo or \\Pinfo) are not supported yet")


# -- LaTeX, with function applications ----------------------------------------------------------

_CASES = re.compile(r"\\begin\s*\{cases\}(?P<body>.*?)\\end\s*\{cases\}", re.S)


def strip_markup(tex: str) -> str:
    """The line's mathematics: ``\\via{...}``, ``\\label{...}`` and alignment ``&`` removed
    (a ``cases`` environment keeps its ``&``, which separates a value from its condition)."""
    text = _VIA.sub("", _LABEL.sub("", tex))
    out, start = [], 0
    for m in _CASES.finditer(text):
        out += [text[start:m.start()].replace("&", " "), m.group()]
        start = m.end()
    return "".join(out + [text[start:].replace("&", " ")])


_SPACER = re.compile(r"\\q?quad(?![A-Za-z])")
_RELATION = re.compile(r"=|\\approx|\\le(?:q)?(?![A-Za-z])|\\ge(?:q)?(?![A-Za-z])|<|>")
_SIM = re.compile(r"\\sim(?![A-Za-z])")      # a distribution statement (X \sim Law(...))
_QUALIFIER = re.compile(r"^\\(?:text|textrm|mbox|mathrm|quad|qquad)(?![A-Za-z])")


def equations_of(tex: str) -> list[str]:
    """The equations of a line that holds several side by side, separated by ``\\qquad`` (or
    ``\\quad``) at the top level (``a := b , \\qquad c := d``). A part after a spacer that
    starts with text or holds no relation is a qualifier (``\\qquad \\text{for } u \\in
    \\{m, p\\}``) and stays with the equation before it (the chain reader drops it). A
    distribution statement (``\\Delta \\sim \\mathrm{Bernoulli}(\\nu)``) counts as an equation."""
    text = strip_markup(tex)
    cuts, depth = [], 0
    for n, ch in enumerate(text):
        if ch in "{([" and (n == 0 or text[n - 1] != "\\"):
            depth += 1
        elif ch in "})]" and (n == 0 or text[n - 1] != "\\"):
            depth -= 1
        elif ch == "\\" and depth == 0:
            m = _SPACER.match(text, n)
            if m:
                cuts.append((m.start(), m.end()))
    parts, start = [], 0
    for a, b in cuts:
        parts.append((text[start:a], text[a:b]))
        start = b
    parts.append((text[start:], ""))
    out: list[str] = []
    for n, (body, spacer) in enumerate(parts):
        piece = body.strip()
        lead = piece.lstrip(",;. ")
        if n and (not (_RELATION.search(lead) or _SIM.search(lead)) or _QUALIFIER.match(lead)):
            out[-1] = out[-1] + " " + parts[n - 1][1] + " " + body
            continue
        out.append(lead if n else piece)
    return [re.sub(r"\s*[,;.]\s*$", "", o.strip()) for o in out if o.strip()]


Side = tuple[sp.Basic | None, str]
Parse = Callable[[str, str], tuple[list[Side], list[str]]]


def _placeholder_name(n: int) -> str:
    letters = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        letters = chr(ord("A") + r) + letters
    return letters


def _script_parts(text: str) -> tuple[str, list[tuple[str, str]]]:
    """A head's canonical text as its base and its scripts ``[("_", arg), ("^", arg)]``; an
    argument is a brace group's inside, or one token."""
    m = re.match(r"\\(?:mathrm|operatorname|mathit|text|textrm)\{[^{}]*\}|\\[A-Za-z]+|.", text)
    if m is None:
        raise AdapterError(f"empty function head {text!r}")
    base, rest = m.group(), text[m.end():]
    scripts = []
    while rest:
        mark, rest = rest[0], rest[1:]
        if mark not in "_^":
            raise AdapterError(f"function head {text!r}: only a base with sub- and "
                               "superscripts is supported")
        if rest.startswith("{"):
            depth = 0
            for n, ch in enumerate(rest):
                depth += ch == "{"
                depth -= ch == "}"
                if depth == 0:
                    break
            arg, rest = rest[1:n], rest[n + 1:]
        else:
            m = re.match(r"\\[A-Za-z]+|.", rest)
            arg, rest = m.group(), rest[m.end():]
        scripts.append((mark, arg))
    return base, scripts


def _arg_pattern(arg: str, letters: Sequence[str], counter: list) -> str:
    """A regex for a script argument: a slot letter captures an index (group ``<letter>__<n>``,
    unique per occurrence), the rest is literal; a one-token argument may be braced or not."""
    out = []
    tokens = re.findall(r"\\[A-Za-z]+|.", arg)
    for tok in tokens:
        if tok in letters:
            counter[0] += 1
            out.append(f"(?P<{tok}__{counter[0]}>[A-Za-z]'*)")
        else:
            out.append(re.escape(tok))
    inner = "".join(out)
    if len(tokens) == 1:
        return f"(?:\\{{{inner}\\}}|{inner})" if tokens[0] not in letters else \
            f"\\{{?{inner}\\}}?"
    return f"\\{{{inner}\\}}"


def _index_of(m: re.Match, letter: str) -> str:
    for name, value in m.groupdict().items():
        if value is not None and name.split("__")[0] == letter:
            return value
    raise AdapterError(f"index {letter} not found in {m.group()!r}")


class LatexReader:
    """``parse(tex, over)``: the sides of a chain as SymPy, and its relations.

    Parameters
    ----------
    table : popstatgensim.checks.core.latex.SymbolTable
        The front end's symbol table (its ids must be the vocabulary's family names).
    vocab : Vocabulary
        Its function families' ``heads`` say how applications are written.
    max_applications : int
        Placeholders available per line.
    """

    #: Index types a placeholder's subscript can carry, in order, with the template letters.
    _SLOT_TYPES = (("u", "origin"), ("i", "individual"), ("k", "site"))

    def __init__(self, table, vocab: Vocabulary, max_applications: int = 32):
        from ..core.latex import (LatexError, SymbolTable, _parse_side, canon, parse_sides,
                                  split_chain, tokens_of)
        self._canon, self._parse_sides, self._tokens_of = canon, parse_sides, tokens_of
        self._split_chain, self._parse_side, self._LatexError = split_chain, _parse_side, LatexError
        self.vocab = vocab
        self.macros = table.macros
        seen, entries = set(), []
        for t in table.templates:
            if id(t.entry) not in seen:
                seen.add(id(t.entry))
                entries.append(t.entry)
        # A placeholder carries, as a subscript, one free index letter per index type of the
        # application it stands for, so that a sum around it can tell its index's type.
        self.placeholders = [(f"\\pgwfn{_placeholder_name(n)}", f"__fn{n}")
                             for n in range(max_applications)]
        for tex, name in self.placeholders:
            for mask in range(2 ** len(self._SLOT_TYPES)):
                slots = [st for b, st in enumerate(self._SLOT_TYPES) if mask >> b & 1]
                sub = "".join(letter for letter, _ in slots)
                entries.append({"tex": f"{tex}m{chr(97 + mask)}" + (f"_{{{sub}}}" if sub else ""),
                                "id": f"{name}:{mask}", "indices": dict(slots)})
        self.table = SymbolTable(entries, table.macros, table.literals)
        self.heads = []
        for fam in vocab.families:
            for head in fam.heads:
                text = self._text(head)
                base, scripts = _script_parts(text)
                orders = [scripts] if len(scripts) < 2 else [scripts, scripts[::-1]]
                counter = [0]
                pats = ["".join(r"\s*" + re.escape(mk) + r"\s*" +
                                _arg_pattern(a, fam.letters, counter) for mk, a in order)
                        for order in orders]
                body = re.escape(base) + "(?:" + "|".join(pats) + ")" if pats else re.escape(base)
                self.heads.append((fam, re.compile(r"(?<![A-Za-z\\])" + body + r"\s*\(")))

    def _text(self, tex: str) -> str:
        return self._canon(self._tokens_of(tex, self.macros))      # heads: no spaces

    def __call__(self, tex: str, over: str = "individuals") -> tuple[list[Side], list[str]]:
        """The sides of the chain ``tex`` (each read on its own, so one unreadable side does
        not stop the others) and its relations; a qualifier (``\\qquad ...``) is dropped."""
        apps: dict[str, sp.Basic] = {}
        try:
            tex = self._cases(strip_markup(tex), apps, over)
            side_items, relations, _qualifier = self._split_chain(tex, self.table)
        except (self._LatexError, AdapterError) as err:
            return [(None, str(err))], []
        sides: list[Side] = []
        for number, items in enumerate(side_items, 1):
            text = self._canon(items, True)
            if not text.strip():
                sides.append((None, ""))
                continue
            if not any(pat.search(text) for _, pat in self.heads):
                sides.append(self._read_items(items, number, over, apps))
                continue
            try:
                one, rels = self._sides(_space_scripts(self._extract(text, apps, over)), apps,
                                        over)
            except AdapterError as err:
                sides.append((None, str(err)))
                continue
            sides.append(one[0] if len(one) == 1 and not rels else
                         (None, f"not one expression: {text!r}"))
        return sides, relations

    def _cases(self, tex: str, apps: dict, over: str) -> str:
        """Each ``cases`` environment of ``tex`` read as a piecewise expression and replaced
        by a placeholder (``apps`` receives it). A row is ``value & condition``; a condition is
        an equation or inequation (``a = b``, ``a \\neq b``), or ``\\text{otherwise}``."""
        def piecewise(m: re.Match) -> str:
            rows = [r for r in re.split(r"\\\\(?:\s*\[[^\]]*\])?", m.group("body")) if r.strip()]
            pieces = []
            for row in rows:
                parts = row.split("&")
                if len(parts) != 2:
                    raise AdapterError(f"a cases row is not 'value & condition': {row.strip()!r}")
                value = self.expression(parts[0], over)
                pieces.append((value, self._condition(parts[1], over)))
            if len(apps) >= len(self.placeholders):
                raise AdapterError("too many function applications in one line")
            tex_, name = self.placeholders[len(apps)]
            pw = sp.Piecewise(*pieces)
            apps[name] = pw
            return " " + self._placeholder(tex_, pw) + " "
        return _CASES.sub(piecewise, tex)

    def _condition(self, tex: str, over: str) -> sp.Basic:
        """A condition of a ``cases`` row as a SymPy relational."""
        text = re.sub(r"[\s,.;]+$", "", tex.strip())
        if re.fullmatch(r"\\(?:text|mathrm|textrm)\{\s*(?:otherwise|else)\s*\}", text):
            return sp.true
        sides, relations = self(text, over)
        if len(relations) != 1 or relations[0] not in ("=", "!=") or \
                any(v is None for v, _ in sides):
            why = "; ".join(p for _, p in sides if p) or text
            raise AdapterError(f"a cases condition is not 'a = b' or 'a \\neq b': {why}")
        a, b = sides[0][0], sides[1][0]
        return sp.Eq(a, b) if relations[0] == "=" else sp.Ne(a, b)

    def _read_items(self, items, number: int, over: str,
                    apps: Mapping[str, sp.Basic] | None = None) -> Side:
        try:
            tree = self._parse_side(items, self.table, number)
            return ExprReader(self.vocab, over, apps)(tree), ""
        except (self._LatexError, AdapterError) as err:
            return None, str(err)

    def expression(self, tex: str, over: str = "individuals") -> sp.Basic:
        """One expression (no relation), or :class:`AdapterError`."""
        sides, relations = self(tex, over)
        if relations or len(sides) != 1:
            raise AdapterError(f"expected one expression, got {tex!r}")
        value, problem = sides[0]
        if value is None:
            raise AdapterError(problem or f"cannot read {tex!r}")
        return value

    def _sides(self, text: str, apps: Mapping[str, sp.Basic], over: str):
        reader = ExprReader(self.vocab, over, apps)
        results, relations, _qualifier = self._parse_sides(text, self.table)
        sides: list[Side] = []
        for r in results:
            if r.tree is None:
                sides.append((None, "" if not r.tex.strip() else f"{r.error}"))
                continue
            try:
                sides.append((reader(r.tree), ""))
            except AdapterError as err:
                sides.append((None, str(err)))
        return sides, relations

    def _extract(self, text: str, apps: dict, over: str) -> str:
        """Replace every function application in ``text`` by a placeholder, innermost
        arguments first; ``apps`` receives the placeholder -> application map."""
        while True:
            found = None
            for fam, pat in self.heads:
                m = pat.search(text)
                if m and (found is None or m.start() < found[1].start() or
                          (m.start() == found[1].start() and m.end() > found[1].end())):
                    found = (fam, m)
            if found is None:
                return text
            fam, m = found
            close, args = self._arguments(text, m.end() - 1)
            values = []
            for a in args:
                inner = _space_scripts(self._extract(a, apps, over))
                sides, relations = self._sides(inner, apps, over)
                if relations or len(sides) != 1 or sides[0][0] is None:
                    why = sides[0][1] if sides and sides[0][1] else "not one expression"
                    raise AdapterError(f"argument {a!r} of {fam.name}: {why}")
                values.append(sides[0][0])
            idx = [_index_of(m, letter) for letter in fam.letters]
            if len(apps) >= len(self.placeholders):
                raise AdapterError("too many function applications in one line")
            tex, name = self.placeholders[len(apps)]
            app = self.vocab(fam.name, *idx, *values)
            apps[name] = app
            text = text[:m.start()] + self._placeholder(tex, app) + " " + text[close + 1:]

    def _placeholder(self, tex: str, app: sp.Basic) -> str:
        """The placeholder's text: its control sequence names which index types its
        subscript carries (``m`` and a mask letter), then ``_{...}``, one free index letter of
        each type in ``app`` (the first by name)."""
        found: dict[str, set[str]] = {}
        for atom in app.atoms(sp.Indexed, sp.core.function.AppliedUndef):
            fam = self.vocab.family_of(atom)
            if fam is None:
                continue
            values = atom.indices if isinstance(atom, sp.Indexed) else atom.args
            for (_, kind), v in zip(fam.slots, values):
                if isinstance(v, sp.Symbol) and self.vocab.is_index_letter(v):
                    found.setdefault(kind, set()).add(v.name)
        mask = sum(1 << b for b, (_, kind) in enumerate(self._SLOT_TYPES) if kind in found)
        letters = [sorted(found[kind])[0] for _, kind in self._SLOT_TYPES if kind in found]
        return f"{tex}m{chr(97 + mask)}" + (f"_{{{''.join(letters)}}}" if letters else "")

    @staticmethod
    def _arguments(text: str, open_at: int) -> tuple[int, list[str]]:
        depth, start, args = 0, open_at + 1, []
        braces = 0
        for n in range(open_at, len(text)):
            ch = text[n]
            if ch == "{" and text[n - 1] != "\\":
                braces += 1
            elif ch == "}" and text[n - 1] != "\\":
                braces -= 1
            elif ch in "([" and braces == 0:
                depth += 1
            elif ch in ")]" and braces == 0:
                depth -= 1
                if depth == 0:
                    args.append(text[start:n])
                    return n, [a for a in args if a.strip()]
            elif ch == "," and depth == 1 and braces == 0:
                args.append(text[start:n])
                start = n + 1
        raise AdapterError("unbalanced parentheses in a function application")


_SCRIPT_PAREN = re.compile(r"([_^](?:\{[^{}]*\}|\\[A-Za-z]+|[A-Za-z0-9]))\(")


def _space_scripts(text: str) -> str:
    """A space between a script and ``(``: once function applications are replaced, a symbol
    against a parenthesis is a product (``\\beta_k(G_{ik} - 2p_k)``, written ``\\beta_k
    \\big(...``, whose sizing command the canonical text drops)."""
    return _SCRIPT_PAREN.sub(r"\1 (", text)


def latex_reader(table, vocab: Vocabulary) -> LatexReader:
    """A :class:`LatexReader` over the front end's ``SymbolTable``."""
    return LatexReader(table, vocab)


_SCRIPTS_AT_END = re.compile(r"(?:\s*[_^](?:\{(?:[^{}]|\{[^{}]*\})*\}|[A-Za-z0-9]))+\s*$")


def symbol_table(vocab: Vocabulary, macros=None, definitions: Iterable[Mapping] = (),
                 extra: Iterable[Mapping] = ()):
    """The front end's symbol table for a document: one entry per family of ``vocab`` (its
    ``latex`` template), the ``extra`` entries, and the **bare forms** the definitions list
    (``forms: [g]`` for ``g_i``): a family's template without its scripts, when a definition
    whose ``symbols_yaml`` names the family gives it as its symbol or a form. A bare form reads
    as the family at its generic indices (``\\E[g]`` is ``\\E[g_i]``)."""
    from ..core.latex import SymbolTable, canon, tokens_of
    entries = vocab.symbol_entries() + [dict(e) for e in extra]

    def text(t: str) -> str:
        return canon(tokens_of(t, macros)).replace(" ", "")

    bases = {}
    for fam in vocab.families:
        if fam.function or not fam.latex or not fam.slots:
            continue
        tex = fam.latex % {letter: letter for letter in fam.letters}
        base = _SCRIPTS_AT_END.sub("", tex)
        if base and base != tex:
            bases[fam.name] = base
    added = set()
    for d in definitions:
        names = [n for n in (d.get("symbols_yaml") or []) if n in bases]
        written = [d.get("symbol")] + list(d.get("forms") or [])
        for name in names:
            if name in added:
                continue
            base = text(bases[name])
            if any(w and text(w) == base for w in written):
                entries.append({"tex": bases[name], "id": name})
                added.add(name)
    return SymbolTable(entries, macros, vocab.literal_values())


# -- the extractor's JSON -------------------------------------------------------------------------

#: The extractor's schemas this module reads (psgw ``scripts/extract_items.py``). Version 2
#: differs from 1 only in ``categories``: ``{code: {family, label}}`` instead of
#: ``{code: family}``.
SCHEMA_VERSIONS = (1, 2)
SCHEMA_VERSION = SCHEMA_VERSIONS[-1]
#: Item types of schemas 1 and 2 (``claim`` and ``definition`` are the provisional shapes of round 2).
ITEM_TYPES = ("box", "display", "subequations", "inline", "hidden")
#: Premise kind by the category family the JSON's ``categories`` gives.
FAMILY_KINDS = {"structural": "structural", "parameter": "assumption", "result": "result",
                "other": "assumption"}
#: The keys of a ``\claim``: an item carrying any of them is typed.
CLAIM_KEYS = ("category", "dependson", "follows", "approximate", "over", "pairs", "domain",
              "independent", "restates")
_TOP_KEYS = ("schema_version", "items", "definitions", "categories", "edges")


@dataclass
class Extracted:
    """The extractor's output, as far as the checker reads it."""
    items: list[dict]
    definitions: list[dict] = field(default_factory=list)
    categories: dict[str, str] = field(default_factory=dict)
    edges: list[dict] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    source: str = ""
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def kind_of_category(self, category: str | None) -> str | None:
        """The premise kind of a category: from its family, else from its first letter."""
        if not category:
            return None
        family = self.categories.get(category)
        if family in FAMILY_KINDS:
            return FAMILY_KINDS[family]
        return CATEGORY_KINDS.get(category[:1])

    @property
    def typed(self) -> list[dict]:
        """The items the rewrite has typed (any ``\\claim`` key)."""
        return [i for i in self.items if is_typed(i)]


def read_extracted(source: Any) -> Extracted:
    """The extractor's JSON (a path, its parsed dict, or round 2's provisional list of items)
    as :class:`Extracted`; :class:`AdapterError` when its shape is not schema 1 or 2."""
    import json
    from pathlib import Path
    data = source
    if isinstance(source, (str, Path)):
        data = json.loads(Path(source).read_text())
    if isinstance(data, Extracted):
        return data
    if isinstance(data, list):                      # round 2's provisional list of items
        items = [i for i in data if i.get("type") != "definition"]
        defs = [i for i in data if i.get("type") == "definition"]
        return Extracted(items, defs)
    if not isinstance(data, Mapping):
        raise AdapterError("the extractor's output is neither a JSON object nor a list")
    missing = [k for k in _TOP_KEYS if k not in data]
    if missing:
        raise AdapterError(f"the extractor's JSON lacks {', '.join(missing)}")
    if data["schema_version"] not in SCHEMA_VERSIONS:
        raise AdapterError(f"schema_version {data['schema_version']!r}: this checker reads "
                           f"versions {', '.join(map(str, SCHEMA_VERSIONS))}")
    unknown = sorted({i.get("type") for i in data["items"]} - set(ITEM_TYPES))
    if unknown:
        raise AdapterError(f"item types {unknown} are not in schema {data['schema_version']}")
    categories = {code: (v.get("family") if isinstance(v, Mapping) else v)
                  for code, v in dict(data["categories"]).items()}
    return Extracted(list(data["items"]), list(data["definitions"]), categories,
                     list(data["edges"]), list(data.get("labels") or []),
                     str(data.get("source") or ""), list(data.get("warnings") or []),
                     data["schema_version"])


def is_typed(item: Mapping[str, Any]) -> bool:
    """Whether the rewrite typed the item (a ``\\claim`` key is set)."""
    return any(item.get(k) not in (None, "", [], False) for k in CLAIM_KEYS)


def _ids(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("{") and value.endswith("}"):
            value = value[1:-1]
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return tuple(value)


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _is_claim(item: Mapping[str, Any]) -> bool:
    return item.get("type", "claim") in ITEM_TYPES + ("claim",)


def _checkable(item: Mapping[str, Any]) -> bool:
    """An identity, or a restated item (it follows from what it restates)."""
    return item.get("follows") == "identity" or bool(_ids(item.get("restates")))


def _texts(item: Mapping[str, Any]) -> list[str]:
    """The equations of an item's ``tex`` (a string or a list), side-by-side ones split."""
    tex = item.get("tex")
    if not tex:
        return []
    out = []
    for t in [tex] if isinstance(tex, str) else tex:
        out += equations_of(t)
    return out


_LEAD_SPACING = re.compile(r"^(?:\s|&|\\[,;:!]|\\q?quad(?![A-Za-z])|\\hspace\s*\{[^{}]*\})*")
_LEAD_OPERATOR = re.compile(r"^(?:[-+]|\\(?:cdot|times)(?![A-Za-z]))")
_LEAD_RELATION = re.compile(r"^(?::=|=|<|>|\\(?:approx|le|leq|ge|geq|neq|ne|equiv|to)(?![A-Za-z]))")


def _open(tex: str) -> bool:
    """Whether ``tex`` leaves a parenthesis or bracket open (a long side broken across rows)."""
    text = re.sub(r"\\(?:left|right|[bB]igg?[lr]?)(?![A-Za-z])\s*", "", tex)
    text = text.replace("\\{", "").replace("\\}", "")
    return text.count("(") + text.count("[") > text.count(")") + text.count("]")


def join_continuations(lines: Sequence[Mapping[str, Any]]) -> list[dict]:
    """A display's rows with each **continuation** row joined to the row before it: a row that
    does not start with a relation, and either starts with an operator (``\\qquad -\\;
    \\Cov[...]``) or follows a row that leaves a parenthesis open (the rest of a long right
    side). The joined row cites the ``\\via`` ids of both. Any other row without a relation is
    left alone (it is an error the display reader reports)."""
    out: list[dict] = []
    for n, line in enumerate(lines):
        tex = line.get("tex") or ""
        body = _LEAD_SPACING.sub("", strip_markup(tex))
        if n and out and body.strip() and not _LEAD_RELATION.match(body) and \
                (_LEAD_OPERATOR.match(body) or _open(strip_markup(out[-1]["tex"]))):
            prev = out[-1]
            prev["tex"] = prev["tex"].rstrip() + " " + body
            prev["via"] = list(dict.fromkeys(list(_ids(prev.get("via"))) +
                                             list(_ids(line.get("via")))))
            continue
        out.append(dict(line))
    return out


def items_from_extractor(items: Any, parse: Parse,
                         only_identities: bool = True) -> list[Step | Display]:
    """Steps and displays to check, from claims marked ``follows = identity`` or with
    ``restates`` (all claims with math when ``only_identities`` is false). A claim marked
    ``approximate`` yields steps that are not checkable. ``items`` is an :class:`Extracted`,
    the extractor's JSON, or a list of items."""
    if isinstance(items, (Extracted, Mapping)):
        items = read_extracted(items).items
    out: list[Step | Display] = []
    for item in items:
        if not _is_claim(item) or item.get("type") == "subequations":
            continue
        if only_identities and not _checkable(item):
            continue
        over = item.get("over") or "individuals"
        deps = _ids(item.get("dependson"))
        extra = dict(approximate=_flag(item.get("approximate")),
                     restates=_ids(item.get("restates")))
        lines = join_continuations(item.get("lines") or [])
        if not lines and not item.get("tex"):
            if only_identities:     # e.g. a restated box whose statement is not a formula
                out.append(Step(item["id"], None, None, cites=deps, problem="no formula to "
                                "check (the item states no equation)", **extra))
            continue
        if len(lines) > 1:
            out.append(_display(item["id"], lines, deps, over, parse, **extra))
            continue
        line = lines[0] if lines else {"tex": item["tex"], "via": []}
        texs = _texts({"tex": line["tex"]})
        via = _ids(line.get("via")) or deps
        for n, t in enumerate(texs):
            iid = item["id"] if len(texs) == 1 else f"{item['id']}#{n + 1}"
            out.append(_display(iid, [{"tex": t, "via": via}], deps, over, parse,
                                inline=True, **extra))
    return out


def _display(id: str, lines: Sequence[Mapping[str, Any]], deps: tuple[str, ...], over: str,
             parse: Parse, inline: bool = False, approximate: bool = False,
             restates: tuple[str, ...] = ()) -> Step | Display:
    start: sp.Basic | None = None
    start_problem = ""
    out_lines = []
    for n, line in enumerate(lines):
        sides, relations = parse(line["tex"], over)
        via = _ids(line.get("via")) or (deps if n == 0 and inline else ())
        first, problem = sides[0]
        if n == 0:
            if first is None and not problem:
                raise AdapterError(f"{id}: the first line has no left side")
            start, start_problem = first, problem
        elif first is not None or (problem and relations):
            raise AdapterError(f"{id}: line {n + 1} does not start with a relation")
        rights = sides[1:]
        if not relations and problem:       # the whole line could not be read
            rights, relations = [(None, problem)], ["="]
        out_lines.append(Line(tuple(zip(relations, [s for s, _ in rights])), via, line["tex"],
                              tuple(p for _, p in rights)))
    display = Display(id, start, tuple(out_lines), deps, start_problem, approximate, restates)
    if inline:
        steps, definitions = display.steps()
        if len(steps) == 1 and not definitions:
            s = steps[0]
            return Step(id, s.lhs, s.rhs, s.relation, s.cites, lines[0]["tex"], s.problem, 0,
                        approximate, restates)
    return display


# -- extractor items: premises --------------------------------------------------------------------

def _valid_head(e: sp.Basic) -> bool:
    return head_of(e) != ("other",)


def _orient(lhs: sp.Basic, rhs: sp.Basic, relation: str) -> tuple[sp.Basic, sp.Basic] | None:
    """The direction a premise equation rewrites in: a definition from its defined side,
    except one that names a moment (``p_k := E[G^{(u)}_{ik}]``), which rewrites the moment to
    its name; a moment fact from its moment; otherwise from the side that is a single node,
    left first."""
    if relation == ":=":
        if isinstance(rhs, MOMENTS):
            return rhs, lhs
        return (lhs, rhs) if _valid_head(lhs) else None
    if isinstance(lhs, MOMENTS):
        return lhs, rhs
    if isinstance(rhs, MOMENTS):
        return rhs, lhs
    if _valid_head(lhs):
        return lhs, rhs
    if _valid_head(rhs):
        return rhs, lhs
    return None


def _chains(item: Mapping[str, Any], parse: Parse, over: str):
    """``(sides, relations)`` of each chain of an item; a display's rows are joined into one
    chain, side-by-side equations of one row are separate chains."""
    lines = join_continuations(item.get("lines") or [])
    if len(lines) > 1:
        sides, relations = [], []
        for n, line in enumerate(lines):
            s, r = parse(line["tex"], over)
            if n:
                if s and s[0][0] is None and not s[0][1]:
                    s = s[1:]
            sides += s
            relations += r
        yield sides, relations
        texs = []
    else:
        texs = _texts({"tex": lines[0]["tex"]}) if lines else _texts(item)
    # A claim's tex key may state more than its display (a box whose \claim adds
    # \breve{x} := \breve{G} - p_k beside the displayed \breve{G} := ...): the union is read.
    if lines:
        seen = {_compact(t) for line in list(lines) + list(item.get("lines") or [])
                for t in _texts({"tex": line["tex"]})}
        texs = texs + [t for t in _texts(item) if _compact(t) not in seen]
    for t in texs:
        # \Pr(X = a) = c is read by _probability_rules, X \sim Law(...) by _distribution_premise
        if not _PROBABILITY.match(_bare(t)) and distribution_of(t) is None:
            yield parse(t, over)


def _compact(tex: str) -> str:
    """A formula with no spacing, for comparing two writings of one equation."""
    return _bare(tex).replace(" ", "")


_PROBABILITY = re.compile(r"^\\Pr\s*\(\s*(?P<var>.+?)\s*=\s*(?P<value>[^()=]+?)\s*\)\s*=\s*"
                          r"(?P<prob>.+?)$")
_SIZING_SPACING = re.compile(r"\\(?:left|right|[bB]igg?[lr]?)(?![A-Za-z])|\\[,;:!]|~")


def _bare(tex: str) -> str:
    """A formula without sizing and spacing commands, for pattern matching."""
    return re.sub(r"\s+", " ", _SIZING_SPACING.sub(" ", strip_markup(tex))).strip(" .,")


def _probability_rules(item: Mapping[str, Any], parse: LatexReader, registry: Registry,
                       over: str) -> tuple[list, list[str]]:
    """Rules from ``\\Pr(X = a) = c`` for a variable with a two-point domain ``{a, b}``:
    ``E[X] -> a c + b (1 - c)`` in the item's ``over`` context (powers of X reduce through
    the domain itself). Returns the rules and warnings."""
    lines = item.get("lines") or []
    texs = _texts({"tex": lines[0]["tex"]}) if len(lines) == 1 else (
        [] if lines else _texts(item))
    rules, warnings = [], []
    domains = registry.domains()
    for t in texs:
        m = _PROBABILITY.match(_bare(t))
        if not m:
            continue
        try:
            var = parse.expression(m.group("var"), over)
            value = parse.expression(m.group("value"), over)
            prob = parse.expression(m.group("prob"), over)
        except AdapterError as err:
            warnings.append(f"{item['id']}: cannot read {t!r} ({err})")
            continue
        fam = registry.vocab.family_of(var)
        dom = domains.get(fam.name) if fam else None
        if dom is None or not dom.finite or len(dom.values) != 2 or value not in dom.values:
            warnings.append(f"{item['id']}: {t!r} needs a two-point domain of its variable "
                            "containing the value (a \\definition's domain)")
            continue
        other = next(v for v in dom.values if v != value)
        rules.append(registry.rule(E(var, over_symbol(over)),
                                   sp.expand(value * prob + other * (1 - prob))))
    return rules, warnings


_DISTRIBUTION = re.compile(r"^(?P<var>.+?)\s*\\sim(?![A-Za-z])\s*(?P<law>\\mathrm\s*\{\s*[A-Za-z]+\s*\}|"
                           r"\\mathcal\s*\{\s*N\s*\}|\\operatorname\s*\{\s*[A-Za-z]+\s*\}|"
                           r"[A-Za-z]+)\s*\((?P<rest>.*)$", re.S)
_LAW_NAME = re.compile(r"[A-Za-z]+")

#: The families of laws a ``X \sim \mathrm{Law}(...)`` statement may name: law -> (number of
#: parameters, (mean, variance, support) as functions of the parameters; support is a LaTeX set
#: or None when it depends on a parameter that is not an integer).
LAWS: dict[str, tuple[int, Callable]] = {
    "Bernoulli": (1, lambda p: (p, p * (1 - p), r"\{0, 1\}")),
    "Binomial": (2, lambda n, p: (n * p, n * p * (1 - p),
                                  "\\{" + ", ".join(str(v) for v in range(int(n) + 1)) + "\\}"
                                  if n.is_Integer and n >= 1 else None)),
    "Poisson": (1, lambda lam: (lam, lam, r"\mathbb{Z}_{\geq 0}")),
    "Normal": (2, lambda mu, s2: (mu, s2, r"\R")),
}
_LAW_ALIASES = {"Bern": "Bernoulli", "Bin": "Binomial", "Binom": "Binomial", "Pois": "Poisson",
                "N": "Normal", "Gaussian": "Normal"}
#: A qualifier that only restates the generic indices (``for all u, k``), as opposed to one that
#: restricts them (``for every founder i``).
_GENERIC_QUALIFIER = re.compile(r"^(?:(?:for|and)\s+)?(?:(?:all|every|each|any)\s+)?"
                                r"(?:[A-Za-z]'*(?:\s*(?:,|and)\s*[A-Za-z]'*)*)?$")


def _balanced(text: str) -> tuple[str, str] | None:
    """``text`` after an opening ``(``: the argument list up to its matching ``)``, and the
    rest; None when it does not close."""
    depth = 1
    for n, ch in enumerate(text):
        if ch in "({[" and (n == 0 or text[n - 1] != "\\"):
            depth += 1
        elif ch in ")}]" and (n == 0 or text[n - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[:n], text[n + 1:]
    return None


def distribution_of(tex: str) -> tuple[str, str, list[str], str] | None:
    """``X \\sim \\mathrm{Law}(a, b) <qualifier>`` as ``(X, Law, [a, b], qualifier)``, the law's
    name normalized (``\\mathcal{N}`` is ``Normal``); None when ``tex`` is not a distribution
    statement. The law may be any name; :data:`LAWS` says which are read."""
    m = _DISTRIBUTION.match(_bare(tex))
    if m is None:
        return None
    found = _balanced(m.group("rest"))
    if found is None:
        return None
    args, qualifier = found
    law = "N" if "mathcal" in m.group("law") else _LAW_NAME.findall(m.group("law"))[-1]
    law = _LAW_ALIASES.get(law, law)
    return m.group("var").strip(), law, _split_top(args, ","), qualifier.strip(" ,.;")


def _qualifier_restricts(qualifier: str) -> bool:
    """Whether a statement's qualifier restricts its indices (``\\qquad \\text{for every founder }
    i``) rather than only naming them (``\\text{for all } u, k``)."""
    words = re.sub(r"\\(?:text|textrm|mbox|mathrm)\s*\{([^{}]*)\}", r" \1 ", qualifier)
    words = re.sub(r"\\q?quad(?![A-Za-z])|[{}$]", " ", words)
    words = re.sub(r"\s+", " ", words).strip(" ,.;")
    return bool(words) and not _GENERIC_QUALIFIER.match(words)


def _distribution_premise(item: Mapping[str, Any], parse: LatexReader, registry: Registry,
                          over: str) -> tuple[list, list, list[str], list[str]]:
    """What the distribution statements of an item (``X \\sim \\mathrm{Bernoulli}(p)``) state,
    as premises: ``E[X] -> mean`` and ``Var[X] -> variance`` in the item's ``over`` context, and
    the law's support as X's domain. Returns ``(rules, domains, warnings, conditional)``;
    ``conditional`` holds a note per statement whose qualifier restricts its indices (``for
    every founder i``): a rule holds for every index value, so such a statement is read but not
    encoded. Independence is not part of a law: it comes from the item's ``independent`` key."""
    rules, domains, warnings, conditional = [], [], [], []
    iid = item["id"]
    texs = [t for line in item.get("lines") or [] for t in equations_of(line["tex"])]
    texs += [t for t in _texts(item) if _compact(t) not in {_compact(x) for x in texs}]
    for t in texs:
        found = distribution_of(t)
        if found is None:
            continue
        var_tex, law, args, qualifier = found
        if law not in LAWS:
            warnings.append(f"{iid}: the law {law!r} is not read (known: {', '.join(LAWS)})")
            continue
        nparams, moments = LAWS[law]
        if len(args) != nparams:
            warnings.append(f"{iid}: {law} takes {nparams} parameter(s), got {len(args)}")
            continue
        try:
            var = parse.expression(var_tex, over)
            params = [parse.expression(a, over) for a in args]
        except AdapterError as err:
            warnings.append(f"{iid}: cannot read {t!r} ({err})")
            continue
        fam = registry.vocab.family_of(var)
        if fam is None or fam.function:
            warnings.append(f"{iid}: {var_tex!r} is not a variable of the vocabulary")
            continue
        if _qualifier_restricts(qualifier):
            conditional.append(f"{iid}: its law holds only {qualifier!r}; a rule would hold for "
                               "every index value, so it is not encoded")
            continue
        mean, variance, support = moments(*params)
        ctx = over_symbol(over)
        rules += [registry.rule(E(var, ctx), sp.expand(mean)),
                  registry.rule(Var(var, ctx), sp.expand(variance))]
        if support is not None:
            domains.append(Domain(fam.name, support))
    return rules, domains, warnings, conditional


def _family_names(expr: sp.Basic, vocab: Vocabulary) -> list[str]:
    fam = vocab.family_of(expr)
    if fam is None:
        raise AdapterError(f"{expr} is not a symbol of the vocabulary")
    return [fam.name]


def premises_from_extractor(items: Any, parse: LatexReader, registry: Registry) -> list[str]:
    """Register the premises the extractor's items state; return warnings (what could not be
    read), each starting with the item's id.

    ``items`` is an :class:`Extracted`, the extractor's JSON, or a list of items.

    - A definition with a ``domain`` (a bare set) gives a definition premise with that domain,
      for the family of its ``symbol``. A definition whose symbol no item defines gets its
      defining rule from its ``def`` text (``S := ...``) or by solving the one-line display its
      ``label`` names (:func:`_defining_rules`); that label becomes an alias of it.
    - A typed item gives a premise of the kind its category's family implies (structural;
      parameter: an assumption; result); an identity is a result. An item with ``:=`` is a
      definition (always available) when it is untyped or when a ``\\definition`` names it as
      its ``label``. An untyped item without ``:=`` gives nothing (not yet rewritten).
    - Its equations become rewrite rules (a chain with a ``:=`` contributes its definitions
      only; an identity's sides each rewrite to its last side), its ``domain`` (``X \\in S``,
      several separated by ``;``) domains, and its ``independent`` (a list of statements, each
      a list of mutually independent members) independences in its ``over`` context. An
      ``approximate`` claim contributes no equations. A statement written with ``\\perp`` is
      read from ``independent``, not from its LaTeX.
    - A display that is the statement of a box (``statement_of``) is read through the box.
    - ``aliases`` and ``parts`` register aliases.
    """
    doc = read_extracted(items)
    warnings: list[str] = []
    for d in doc.definitions:
        try:
            _definition_premise(d, parse, registry)
        except (AdapterError, ValueError, KeyError) as err:
            warnings.append(f"{d.get('id')}: {err}")
    for item in doc.items:
        iid = item.get("id")
        if not _is_claim(item) or item.get("statement_of"):
            continue
        try:
            warnings += _claim_premise(item, parse, registry, doc)
        except (AdapterError, ValueError, KeyError) as err:
            warnings.append(f"{iid}: {err}")
            continue
        for alias in _ids(item.get("aliases")):
            if alias in registry:
                warnings.append(f"{iid}: alias {alias} already registered")
            elif iid in registry:
                registry.alias(alias, iid)
        if item.get("parts"):
            registry.alias(iid, _ids(item["parts"]))
    warnings += _definition_texts(doc, parse, registry)
    warnings += _refinements(doc, registry)
    _domains_through_dependson(doc, parse, registry)
    return warnings


def _domains_through_dependson(doc: Extracted, parse: LatexReader, registry: Registry) -> None:
    """A ``\\definition`` that states no domain and defines nothing itself, but depends on an
    item that states its symbol's domain (allele-count, ``G^{(u)}_{ik}``, on Biallelic,
    ``G^{(u)}_{ik} \\in \\{0,1\\}``), becomes an alias of those items: citing the definition
    cites the domain it rests on. It stays used only when cited (the items keep their kind)."""
    for d in doc.definitions:
        did = d.get("id")
        if not did or did in registry or d.get("domain") or not d.get("symbol"):
            continue
        try:
            fam = registry.vocab.family_of(parse.expression(d["symbol"]))
        except AdapterError:
            continue
        if fam is None:
            continue
        targets = []
        for c in _ids(d.get("dependson")):
            premises, _ = registry.resolve([c]) if c in registry else ([], [])
            if any(dom.family == fam.name for p in premises for dom in p.domains):
                targets.append(c)
        if targets:
            registry.alias(did, targets)


def _dependency_graph(doc: Extracted, registry: Registry) -> dict[str, set[str]]:
    """Item id -> the premise ids it depends on directly (``dependson``, ``via``, ``restates``;
    aliases resolved to premise ids)."""
    graph: dict[str, set[str]] = {}
    for item in list(doc.items) + list(doc.definitions):
        cited = list(_ids(item.get("dependson"))) + list(_ids(item.get("restates")))
        for line in item.get("lines") or []:
            cited += list(_ids(line.get("via")))
        targets = set()
        for c in cited:
            targets |= registry.canonical([c]) or {c}
        for iid in registry.canonical([item["id"]]) or {item["id"]}:
            graph.setdefault(iid, set()).update(targets)
    return graph


def _reaches(graph: Mapping[str, set[str]], start: str, goal: str) -> bool:
    seen, todo = set(), [start]
    while todo:
        n = todo.pop()
        if n == goal:
            return True
        if n not in seen:
            seen.add(n)
            todo += graph.get(n, ())
    return False


def _refinements(doc: Extracted, registry: Registry) -> list[str]:
    """Several definitions of one symbol: a later one that depends (through ``dependson``,
    ``via`` or ``restates``, transitively) on an earlier one **refines** it (``y_i := g_i +
    e_i`` refines ``y_i := f_y(...) - E[f_y(...)]``). The refined definition stops being
    implicit: it keeps its rules, used when cited, under its category's kind. Definitions of
    one symbol not linked this way conflict, and are warned about."""
    by_head: dict[tuple, list[str]] = {}
    for p in registry.premises.values():
        if not p.implicit:
            continue
        for r in p.rules:
            if not isinstance(r.lhs, MOMENTS):
                by_head.setdefault(head_of(r.lhs), []).append(p.id)
    graph = _dependency_graph(doc, registry)
    category = {i["id"]: i.get("category") for i in doc.items}
    warnings = []
    for head, ids in by_head.items():
        ids = list(dict.fromkeys(ids))
        if len(ids) < 2:
            continue
        refined = {a for a in ids for b in ids if a != b and _reaches(graph, b, a)}
        for a in refined:
            kind = doc.kind_of_category(category.get(a)) or "structural"
            registry.premises[a] = dataclasses.replace(
                registry.premises[a], kind=kind,
                note=(registry.premises[a].note + " " if registry.premises[a].note else "") +
                f"refined by {', '.join(b for b in ids if b != a and _reaches(graph, b, a))}")
        rest = [i for i in ids if i not in refined]
        if len(rest) > 1:
            name = head[2] if head[0] == "pow" else head[1]
            warnings.append(f"{rest[0]}: conflicting definitions of {name} "
                            f"({', '.join(rest)}): none depends on another")
    return warnings


_INLINE_MATH = re.compile(r"\$([^$]+)\$")


def _definition_premise(item: Mapping[str, Any], parse: LatexReader, registry: Registry):
    if not item.get("domain"):
        return
    var, dom = split_membership(item["domain"])
    var = var or item.get("symbol")
    if not var:
        raise AdapterError("a domain needs the definition's symbol or X \\in S")
    (fam,) = _family_names(parse.expression(var), registry.vocab)
    registry.add(Premise(item["id"], "definition", domains=(Domain(fam, dom),),
                         statement=f"{var} \\in {dom}"))


def _definition_texts(doc: Extracted, parse: LatexReader, registry: Registry) -> list[str]:
    """Definitions stated only in a ``\\definition``'s ``def`` text: for each definition whose
    symbol no implicit (definition) rule rewrites yet, the formula of its ``def`` that defines
    the symbol (see :func:`_defining_rules`) becomes a definition premise under the
    definition's id (merged with its domain premise, if any), and the display it names as its
    ``label``, when that is not registered itself, an alias of it."""
    warnings: list[str] = []
    defined = {head_of(r.lhs) for p in registry.premises.values() if p.implicit for r in p.rules}
    displays = {i.get("id"): i for i in doc.items}
    for d in doc.definitions:
        try:
            found = _defining_rules(d, parse, registry, displays)
        except (AdapterError, ValueError, KeyError) as err:
            warnings.append(f"{d.get('id')}: {err}")
            continue
        if not found:
            continue
        rules, text = found
        if any(r.head in defined for r in rules):
            continue
        did = d["id"]
        old = registry.premises.get(did)
        if old is not None:
            registry.premises[did] = dataclasses.replace(
                old, rules=old.rules + tuple(rules), statement=f"{old.statement}; {text}")
        elif did in registry:
            continue                # an alias of another premise
        else:
            registry.add(Premise(did, "definition", tuple(rules), statement=text))
        defined.update(r.head for r in rules)
        label = d.get("label")
        if label and label not in registry:
            registry.alias(label, did)
    return warnings


def _defining_rules(item: Mapping[str, Any], parse: LatexReader, registry: Registry,
                    displays: Mapping[str, Mapping[str, Any]] = {}):
    """``([rule], text)``: how a ``\\definition`` defines its ``symbol``, or ``None``.

    - A formula ``S := rhs`` of its ``def`` text, with ``S`` the symbol (``x^{\\perp}_{ik} :=
      x^{\\perp(m)}_{ik} + x^{\\perp(p)}_{ik}``, stated in the prose after the display).
    - Otherwise, the equation ``a = b`` of the one-line display its ``label`` names, when the
      symbol occurs in it linearly, with a numeric coefficient: the definition is that equation
      solved for the symbol (``x^{(u)}_{ik} = \\tfrac12 x_{u(i),k} + x^{\\perp(u)}_{ik}``
      defines the residual as ``x^{(u)}_{ik} - \\tfrac12 x_{u(i),k}``). A ``def`` text's ``=``
      is never solved: it may state a property (``\\E[G^{(u)}_{ik}] = p_k``), not the definition.
    A solved form that holds a moment is not taken."""
    symbol_tex = item.get("symbol")
    if not symbol_tex:
        return None
    try:
        target = parse.expression(symbol_tex)
    except AdapterError:
        return None
    if registry.vocab.family_of(target) is None:
        return None
    for formula in _INLINE_MATH.findall(item.get("def") or ""):
        sides, rels = parse(formula)
        if rels == [":="] and all(v is not None for v, _ in sides) and sides[0][0] == target:
            return [registry.rule(target, sides[1][0])], formula
    display = displays.get(item.get("label") or "")
    lines = (display or {}).get("lines") or []
    if len(lines) != 1:
        return None
    eqs = equations_of(lines[0]["tex"])
    if len(eqs) != 1:
        return None
    sides, rels = parse(eqs[0])
    if rels != ["="] or any(v is None for v, _ in sides):
        return None
    solved = _solve_for(sides[0][0] - sides[1][0], target)
    if solved is None or solved.atoms(*MOMENTS):
        return None
    return [registry.rule(target, solved)], eqs[0]


def _solve_for(expr: sp.Basic, target: sp.Basic) -> sp.Basic | None:
    """``target`` from ``expr = 0`` when ``expr`` is linear in it with a nonzero numeric
    coefficient, else ``None``."""
    expr = sp.expand(expr)
    if not expr.has(target):
        return None
    coeff = expr.coeff(target)
    rest = sp.expand(expr - coeff * target)
    if not coeff.is_number or coeff == 0 or rest.has(target):
        return None
    return sp.expand(-rest / coeff)


def _independent(value: Any) -> list[list[str]]:
    """Schemas 1 and 2: a list of statements, each a list of mutually independent members; round 2's
    string: one statement, groups separated by ``;``, members of a group by ``,``."""
    if not value:
        return []
    if isinstance(value, str):
        return [[g for g in _split_top(value, ";")]]
    return [[m for m in stmt] if not isinstance(stmt, str) else [stmt] for stmt in value]


def _claim_premise(item: Mapping[str, Any], parse: LatexReader, registry: Registry,
                   doc: Extracted) -> list[str]:
    iid = item["id"]
    warnings: list[str] = []
    over = item.get("over") or "individuals"
    category = item.get("category") or ""
    identity = item.get("follows") == "identity"
    typed = is_typed(item)
    independent = _independent(item.get("independent"))
    chains = [] if _flag(item.get("approximate")) else list(_chains(item, parse, over))
    if independent:     # the statement is the independence; its \perp LaTeX is not an equation
        chains = [(s, r) for s, r in chains
                  if not any(p and "independence statement" in p for _, p in s)]
    defining = any(":=" in rels for _, rels in chains)
    condition = _condition_of(item)
    if condition and chains:
        # (i \neq j): the equation holds only where the condition does, and a rewrite rule
        # holds for every value of its indices, so it is not encoded
        chains = []
        conditional = [f"{iid}: its equation holds only under {condition}; a rule would hold "
                       "for every index value, so it is not encoded"]
    else:
        conditional = []
    if defining and _through_parents(chains) and doc.kind_of_category(category):
        # x^{(u)}_{ik} := T^{(u)}_{ik} \breve{x}^{(m)}_{u(i),k} + ... (Segregation) holds for an
        # individual whose parents are in the pedigree, not for every individual: it is used
        # when cited, under its category's kind, and the definition it refines stays implicit
        kind = doc.kind_of_category(category)
    elif defining:          # any item whose math is lhs := rhs defines lhs (psgw, round 3)
        kind = "definition"
    elif identity:
        kind = "result"
    elif doc.kind_of_category(category):
        kind = doc.kind_of_category(category)
    elif not typed:
        return warnings     # not yet rewritten: no premise
    elif chains or item.get("domain") or independent:
        kind = "assumption"
    else:
        return warnings
    rules, results = [], []
    for sides, rels in chains:
        values = [v for v, _ in sides]
        problems = [p for _, p in sides if p]
        if problems or any(v is None for v in values) or len(values) != len(rels) + 1:
            warnings.append(f"{iid}: cannot read its math ({'; '.join(problems) or 'empty'})")
            continue
        if identity and defining and len(values) > 2 and \
                all(r in ("=", "≡", ":=") for r in rels):
            # what the identity establishes: the defined symbol equals the chain's last side
            results += [registry.rule(v, values[-1]) for v in values[:-1]
                        if _valid_head(v) and v != values[-1]]
        if identity and not defining:
            if all(r in ("=", "≡") for r in rels):
                rules += [registry.rule(v, values[-1]) for v in values[:-1] if _valid_head(v)]
            continue
        for (a, b), rel in zip(zip(values, values[1:]), rels):
            if defining and rel != ":=":
                continue            # what follows a definition in its chain is an identity
            if rel not in ("=", ":=", "≡"):
                warnings.append(f"{iid}: relation {rel!r} is not an equation premise")
                continue
            pair = _orient(a, b, rel)
            if pair is None:
                warnings.append(f"{iid}: cannot orient {a} {rel} {b} as a rewrite rule "
                                "(neither side is a single symbol, function or moment)")
                continue
            rules.append(registry.rule(*pair))
    domains = []
    if not identity:
        more, why = _probability_rules(item, parse, registry, over)
        rules += more
        warnings += why
        more, laws, why, restricted = _distribution_premise(item, parse, registry, over)
        rules += more
        domains += laws
        warnings += why
        conditional += restricted
    for part in _split_top(item.get("domain") or "", ";"):
        var, dom = split_membership(part)
        if var is None:
            warnings.append(f"{iid}: a claim's domain must name its variable (X \\in S): "
                            f"{part!r}")
            continue
        (fam,) = _family_names(parse.expression(var, over), registry.vocab)
        domains.append(Domain(fam, dom))
    independences = []
    for stmt in independent:
        groups = []
        for g in stmt:
            names = set()
            for member in _split_top(g, ","):
                names.update(_family_names(parse.expression(member, over), registry.vocab))
            groups.append(frozenset(names))
        if len(groups) < 2:
            warnings.append(f"{iid}: an independence needs at least two members")
        elif len(set(groups)) < len(groups):
            warnings.append(f"{iid}: independence between values of one family "
                            f"({', '.join(stmt)}) is index-aware; not encoded")
        else:
            independences.append(Independence(tuple(groups), over))
    if not (rules or domains or independences) and warnings:
        return warnings          # everything it states was unreadable: warned above
    warnings += conditional
    statement = item.get("tex") if isinstance(item.get("tex"), str) else ""
    registry.add(Premise(iid, kind, tuple(rules), tuple(domains), tuple(independences),
                         statement or "", item.get("note", "")))
    if results:
        companion = f"{iid}#result"
        registry.add(Premise(companion, "result", tuple(results),
                             note=f"what the identity {iid} establishes; used when {iid} is cited"))
        registry.companions[iid] = (companion,)
    return warnings


_CONDITION = re.compile(r"\\q?quad(?![A-Za-z])\s*(?P<cond>\(?[^()]*\\(?:neq|ne)(?![A-Za-z])[^()]*\)?)")


def _condition_of(item: Mapping[str, Any]) -> str | None:
    """The index condition a qualifier puts on an item's equation (``\\qquad (i \\neq j)``),
    or None."""
    texs = [line.get("tex") or "" for line in item.get("lines") or []]
    tex = item.get("tex")
    texs += [tex] if isinstance(tex, str) else list(tex or [])
    for t in texs:
        m = _CONDITION.search(strip_markup(t))
        if m:
            return m.group("cond").strip()
    return None


def _through_parents(chains) -> bool:
    """Whether every readable ``:=`` of ``chains`` expresses its left side through parents."""
    found = False
    for sides, rels in chains:
        values = [v for v, _ in sides]
        for (a, b), rel in zip(zip(values, values[1:]), rels):
            if rel != ":=" or a is None or b is None:
                continue
            if not introduces_parent(a, b):
                return False
            found = True
    return found


def _split_top(text: str, sep: str) -> list[str]:
    """Split at ``sep`` outside braces and brackets."""
    text = text.strip()
    out, depth, start = [], 0, 0
    for n, ch in enumerate(text):
        if ch in "{([" and (n == 0 or text[n - 1] != "\\"):
            depth += 1
        elif ch in "})]" and (n == 0 or text[n - 1] != "\\"):
            depth -= 1
        elif ch == sep and depth == 0:
            out.append(text[start:n])
            start = n + 1
    out.append(text[start:])
    return [p.strip() for p in out if p.strip()]
