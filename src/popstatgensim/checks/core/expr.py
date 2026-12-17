"""Expression trees: the node types, their JSON form, a safe text parser, and evaluation.

An expression is what both sides of a claim become, whichever route they took: the LaTeX
front end (:mod:`.latex`) or the plain quantity text form (``var(x_m / sqrt(2*p*q); by=site)``,
section 3.1 of ``docs/architecture/integration_design.md``). The compiled plan stores the tree
as JSON; psgs evaluates it on labeled arrays from measurement records; pathMgr converts the
same JSON to sympy without importing psgs. This module imports only the standard library and
numpy.

JSON form (the binding contract; readers are strict on the keys below and lenient on unknown
extra keys)
-----------------------------------------------------------------------------------------------
Every node is a JSON object with a ``"type"``.

``num``
    ``{"type": "num", "value": 0.5}``. ``value`` is a JSON number (int or float).
``sym``
    ``{"type": "sym", "name": "V_A", "indices": {"t": "t"}}``. ``indices`` is optional and maps
    an index letter of the symbol's template to the value it is bound to: an index letter
    (``{"k": "l"}`` for ``\\beta_l`` against the template ``\\beta_{k}``), a literal (``"0"``,
    ``"m"``), or an index expression kept as text (``"m(i)"``, ``"t+1"``). Extensions, both
    optional: ``"role"`` (the member of a pair or a parent, ``"i"``, ``"j"``, ``"mother"``,
    ``"father"``; written ``y[j]`` in the text form, section 3.2) and ``"trait"`` (a trait
    qualifier, ``edu.g``).
``op``
    ``{"type": "op", "op": <name>, "args": [expr, ...]}`` with ``op`` one of ``add`` (n-ary),
    ``mul`` (n-ary), ``div`` (2), ``pow`` (2), ``neg`` (1), ``sqrt``, ``log``, ``log2``,
    ``exp`` (1), and the extensions ``abs`` (1) and the comparisons ``eq``, ``ne``, ``lt``,
    ``le``, ``gt``, ``ge`` (2; used in ``where=`` options). There is no ``sub``:
    ``a - b`` is ``add(a, neg(b))``.
``sum``
    ``{"type": "sum", "index": "l", "over": "site", "lower": expr|null, "upper": expr|null,
    "excluding": "k"|null, "body": expr}``: the sum over the index letter ``index`` (primes
    allowed, ``"k'"``).

    - Binding is by name: an index value in the body equal to ``index`` is bound by the
      nearest enclosing sum with that index. An index value is a variable if and only if an
      enclosing sum binds it or it is a key of the claim's ``for``; anything else is a literal
      (``"0"``, ``"m"``, ``"p"``, a role). Inside a text index expression (``"t+1"``,
      ``"u(i)"``) letters are found as identifier tokens (a letter plus trailing primes); for a
      sum index the only arithmetic allowed is a generation offset (``"t+1"``).
    - ``over`` (optional; readers use it when present) is the index type of the bound letter:
      ``site``, ``generation``, ``individual``, ``origin`` or ``relation``. The LaTeX front end
      fills it from the template slot the letter occupies (``\\beta_l`` against the template
      ``\\beta_{k}``, whose ``k`` is a site, makes ``l`` a site).
    - ``lower`` and ``upper`` both null mean the whole index set of that type
      (``\\sum_{k=1}^{M}`` is normalized to nulls). Non-null bounds are only for generation
      sums (integers or a ``for`` letter) and are inclusive.
    - ``excluding`` names a letter free in the sum (bound outside it, or by ``for``), of the
      same index type; the terms where the bound letter equals it are dropped
      (``\\sum_{l \\neq k}`` has ``index: "l"``, ``excluding: "k"``).
``stat``
    ``{"type": "stat", "stat": <name>, "args": [expr, ...], "options": {...}}`` with ``stat``
    one of ``mean`` (also the expectation ``\\E``), ``var``, ``cov``, ``corr``, and the
    extensions ``sd``, ``sum``, ``count``, ``fraction``, ``quantile``, ``slope`` (section 3.4;
    for ``slope`` the first argument is the response and the rest the regressors).
    ``options`` is optional (default ``{}``); a value is a string, a number, a boolean, an
    expression node (``where``), or a list of these. Extension: an optional ``"given": [expr,
    ...]`` holds the conditioning of ``\\E[a \\mid b, c]``.
``call`` (extension)
    ``{"type": "call", "name": "rank_one_fit", "args": [expr, ...], "options": {...}}``: a
    registered function (section 3.7) that is neither an operator nor a statistic.

Text form (the safe parser; nothing is ever passed to ``eval``)
---------------------------------------------------------------
::

    expr      := additive [("==" | "!=" | "<" | "<=" | ">" | ">=") additive]
    additive  := term (("+" | "-") term)*
    term      := unary (("*" | "/") unary)*
    unary     := "-" unary | power
    power     := primary ["**" unary]
    primary   := NUMBER | "(" expr ")" | name [ "[" selector "]" ] | NAME "(" arguments ")"
    name      := NAME ["." NAME]                    # trait-qualified: edu.g
    selector  := ROLE | NAME "=" INDEX ("," NAME "=" INDEX)*
    arguments := [items] ["|" expr ("," expr)*] [";" options]
    items     := item ("," item)*                   # item: expr, or NAME "=" value
    options   := NAME "=" value ("," NAME "=" value)*

``log``, ``log2``, ``sqrt``, ``abs`` and ``exp`` are operators; the statistics above are
statistics (``slope(y ~ x1 + x2)``); ``sum_over(l, body; over=site, excluding=k)`` (and
``lower=``, ``upper=`` for generation sums) is an index sum; any other ``NAME(...)`` is a ``call``. An option value is parsed as an
expression for ``where``, as a list for ``[a, b]``, as a number or boolean when it is one,
and is otherwise kept as its source text (``pairs=close_family+unrelated``, ``sites=sample(500)``).

Evaluation
----------
:func:`evaluate` computes a tree on :class:`Labeled` arrays (numpy values whose axes are
named, with labels). Dimensions are named by index letters, so products broadcast as outer
products, an index repeated on a symbol takes the diagonal, and a ``sum`` reduces its
index's dimension. Symbols, statistics and calls are leaves supplied by the caller.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

import numpy as np

__all__ = [
    "ExprError", "Node", "Num", "Sym", "Op", "Sum", "Stat", "Call",
    "OPS", "STATS", "to_json", "from_json", "dumps", "loads", "parse", "to_text",
    "symbols", "Labeled", "evaluate", "add", "mul", "neg", "div", "power",
]


class ExprError(ValueError):
    """An expression is malformed, cannot be parsed, or cannot be evaluated."""


# ------------------------------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------------------------------

OPS: dict[str, int | None] = {          # name -> arity (None: n-ary, at least 2)
    "add": None, "mul": None, "div": 2, "pow": 2, "neg": 1,
    "sqrt": 1, "log": 1, "log2": 1, "exp": 1, "abs": 1,
    "eq": 2, "ne": 2, "lt": 2, "le": 2, "gt": 2, "ge": 2,
}
UNARY_FUNCTIONS = ("sqrt", "log", "log2", "exp", "abs")
COMPARISONS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
INDEX_TYPES = ("site", "generation", "individual", "origin", "relation")
STATS = ("mean", "var", "cov", "corr", "sd", "sum", "count", "fraction", "quantile", "slope")

_INDEX_LETTER = re.compile(r"^[A-Za-z][A-Za-z0-9]*'*$")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _freeze(mapping: Mapping[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    if not mapping:
        return ()
    return tuple((str(k), _freeze_value(v)) for k, v in mapping.items())


def _freeze_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v) for v in value)
    return value


@dataclass(frozen=True)
class Num:
    """A number."""
    value: float | int


@dataclass(frozen=True)
class Sym:
    """A leaf: a declared symbol, with its index bindings, role and trait."""
    name: str
    indices: tuple[tuple[str, str], ...] = ()
    role: str | None = None
    trait: str | None = None

    @property
    def index_map(self) -> dict[str, str]:
        return dict(self.indices)


@dataclass(frozen=True)
class Op:
    """An arithmetic operation, a function of one argument, or a comparison."""
    op: str
    args: tuple["Node", ...]


@dataclass(frozen=True)
class Sum:
    """A sum over an index letter."""
    index: str
    body: "Node"
    lower: "Node | None" = None
    upper: "Node | None" = None
    excluding: str | None = None
    over: str | None = None


@dataclass(frozen=True)
class Stat:
    """A statistic (moment operator) of expressions, with options and conditioning."""
    stat: str
    args: tuple["Node", ...]
    options: tuple[tuple[str, Any], ...] = ()
    given: tuple["Node", ...] = ()

    @property
    def option_map(self) -> dict[str, Any]:
        return dict(self.options)


@dataclass(frozen=True)
class Call:
    """A registered function that is neither an operator nor a statistic."""
    name: str
    args: tuple["Node", ...] = ()
    options: tuple[tuple[str, Any], ...] = ()

    @property
    def option_map(self) -> dict[str, Any]:
        return dict(self.options)


Node = Union[Num, Sym, Op, Sum, Stat, Call]
_NODE_TYPES = (Num, Sym, Op, Sum, Stat, Call)


def _check(node: Node) -> Node:
    """Validate a node's own fields (not its children); return it."""
    if isinstance(node, Num):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExprError(f"num: value must be a number, got {node.value!r}")
        if not math.isfinite(node.value):
            raise ExprError(f"num: value must be finite, got {node.value!r}")
    elif isinstance(node, Sym):
        if not isinstance(node.name, str) or not node.name:
            raise ExprError(f"sym: name must be a non-empty string, got {node.name!r}")
        for k, v in node.indices:
            if not isinstance(v, str) or not v:
                raise ExprError(f"sym {node.name}: index {k!r} must be bound to a non-empty string")
    elif isinstance(node, Op):
        if node.op not in OPS:
            raise ExprError(f"op: unknown operation {node.op!r}; known: {sorted(OPS)}")
        arity = OPS[node.op]
        if arity is None and len(node.args) < 2:
            raise ExprError(f"op {node.op}: needs at least 2 arguments, got {len(node.args)}")
        if arity is not None and len(node.args) != arity:
            raise ExprError(f"op {node.op}: needs {arity} argument(s), got {len(node.args)}")
    elif isinstance(node, Sum):
        if not isinstance(node.index, str) or not _INDEX_LETTER.match(node.index):
            raise ExprError(f"sum: index must be an index letter, got {node.index!r}")
        if node.excluding is not None and not _INDEX_LETTER.match(str(node.excluding)):
            raise ExprError(f"sum: excluding must be an index letter, got {node.excluding!r}")
        if node.excluding is not None and node.excluding == node.index:
            raise ExprError(f"sum over {node.index}: cannot exclude its own index")
        if node.over is not None and node.over not in INDEX_TYPES:
            raise ExprError(f"sum: over must be one of {INDEX_TYPES}, got {node.over!r}")
        if node.over not in (None, "generation") and (node.lower is not None
                                                       or node.upper is not None):
            raise ExprError(f"sum over {node.index} ({node.over}): bounds are only allowed on "
                            f"generation sums; null bounds mean the whole index set")
    elif isinstance(node, Stat):
        if node.stat not in STATS:
            raise ExprError(f"stat: unknown statistic {node.stat!r}; known: {list(STATS)}")
        if not node.args and node.stat != "count":
            raise ExprError(f"stat {node.stat}: needs at least one argument")
    elif isinstance(node, Call):
        if not isinstance(node.name, str) or not _IDENT.match(node.name.replace(".", "_")):
            raise ExprError(f"call: name must be an identifier, got {node.name!r}")
    else:
        raise ExprError(f"not an expression node: {node!r}")
    return node


# Convenience constructors that keep trees flat and canonical.

def add(*args: Node) -> Node:
    flat: list[Node] = []
    for a in args:
        flat.extend(a.args if isinstance(a, Op) and a.op == "add" else (a,))
    return flat[0] if len(flat) == 1 else Op("add", tuple(flat))


def mul(*args: Node) -> Node:
    flat: list[Node] = []
    for a in args:
        flat.extend(a.args if isinstance(a, Op) and a.op == "mul" else (a,))
    return flat[0] if len(flat) == 1 else Op("mul", tuple(flat))


def neg(a: Node) -> Node:
    return Op("neg", (a,))


def div(a: Node, b: Node) -> Node:
    return Op("div", (a, b))


def power(a: Node, b: Node) -> Node:
    return Op("pow", (a, b))


def children(node: Node) -> tuple[Node, ...]:
    """The direct sub-expressions of a node (including expression-valued options)."""
    if isinstance(node, Op):
        return node.args
    if isinstance(node, Sum):
        return tuple(n for n in (node.lower, node.upper, node.body) if n is not None)
    if isinstance(node, (Stat, Call)):
        out = list(node.args) + list(getattr(node, "given", ()))
        for _, v in node.options:
            out.extend(_option_nodes(v))
        return tuple(out)
    return ()


def _option_nodes(value: Any) -> list[Node]:
    if isinstance(value, _NODE_TYPES):
        return [value]
    if isinstance(value, tuple):
        return [n for v in value for n in _option_nodes(v)]
    return []


def walk(node: Node) -> Iterable[Node]:
    """Every node of a tree, parents before children."""
    yield node
    for c in children(node):
        yield from walk(c)


def symbols(node: Node) -> list[str]:
    """The names of the symbols a tree uses, in first-use order, without repeats."""
    seen: dict[str, None] = {}
    for n in walk(node):
        if isinstance(n, Sym):
            seen.setdefault(n.name, None)
    return list(seen)


# ------------------------------------------------------------------------------------------
# JSON
# ------------------------------------------------------------------------------------------

def to_json(node: Node) -> dict[str, Any]:
    """The JSON-ready dict of a tree (the form documented at the top of this module)."""
    _check(node)
    if isinstance(node, Num):
        return {"type": "num", "value": node.value}
    if isinstance(node, Sym):
        out: dict[str, Any] = {"type": "sym", "name": node.name}
        if node.indices:
            out["indices"] = dict(node.indices)
        if node.role is not None:
            out["role"] = node.role
        if node.trait is not None:
            out["trait"] = node.trait
        return out
    if isinstance(node, Op):
        return {"type": "op", "op": node.op, "args": [to_json(a) for a in node.args]}
    if isinstance(node, Sum):
        return {"type": "sum", "index": node.index,
                "lower": None if node.lower is None else to_json(node.lower),
                "upper": None if node.upper is None else to_json(node.upper),
                "excluding": node.excluding, "body": to_json(node.body),
                **({} if node.over is None else {"over": node.over})}
    if isinstance(node, Stat):
        out = {"type": "stat", "stat": node.stat, "args": [to_json(a) for a in node.args],
               "options": {k: _option_to_json(v) for k, v in node.options}}
        if node.given:
            out["given"] = [to_json(g) for g in node.given]
        return out
    if isinstance(node, Call):
        return {"type": "call", "name": node.name, "args": [to_json(a) for a in node.args],
                "options": {k: _option_to_json(v) for k, v in node.options}}
    raise ExprError(f"not an expression node: {node!r}")


def _option_to_json(value: Any) -> Any:
    if isinstance(value, _NODE_TYPES):
        return to_json(value)
    if isinstance(value, tuple):
        return [_option_to_json(v) for v in value]
    return value


def _req(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ExprError(f"{where}: missing key {key!r}")
    return d[key]


def _args_from_json(d: Mapping[str, Any], where: str) -> tuple[Node, ...]:
    args = _req(d, "args", where)
    if not isinstance(args, list):
        raise ExprError(f"{where}: 'args' must be a list")
    return tuple(from_json(a) for a in args)


def _options_from_json(d: Mapping[str, Any], where: str) -> tuple[tuple[str, Any], ...]:
    options = d.get("options") or {}
    if not isinstance(options, dict):
        raise ExprError(f"{where}: 'options' must be an object")
    return tuple((str(k), _option_from_json(v, f"{where}.options.{k}")) for k, v in options.items())


def _option_from_json(value: Any, where: str) -> Any:
    if isinstance(value, dict):
        return from_json(value)
    if isinstance(value, list):
        return tuple(_option_from_json(v, where) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ExprError(f"{where}: unsupported option value {value!r}")


def from_json(d: Mapping[str, Any]) -> Node:
    """Read a tree from its JSON dict; strict on the documented keys, lenient on extra ones."""
    if not isinstance(d, Mapping):
        raise ExprError(f"expression node must be an object, got {type(d).__name__}")
    kind = _req(d, "type", "node")
    if kind == "num":
        return _check(Num(_req(d, "value", "num")))
    if kind == "sym":
        indices = d.get("indices") or {}
        if not isinstance(indices, dict):
            raise ExprError("sym: 'indices' must be an object")
        return _check(Sym(_req(d, "name", "sym"), _freeze(indices), d.get("role"), d.get("trait")))
    if kind == "op":
        return _check(Op(_req(d, "op", "op"), _args_from_json(d, "op")))
    if kind == "sum":
        lower, upper = d.get("lower"), d.get("upper")
        return _check(Sum(_req(d, "index", "sum"), from_json(_req(d, "body", "sum")),
                          None if lower is None else from_json(lower),
                          None if upper is None else from_json(upper),
                          d.get("excluding"), d.get("over")))
    if kind == "stat":
        stat = _req(d, "stat", "stat")
        given = d.get("given") or []
        if not isinstance(given, list):
            raise ExprError("stat: 'given' must be a list")
        return _check(Stat(stat, _args_from_json(d, f"stat {stat}"),
                           _options_from_json(d, f"stat {stat}"),
                           tuple(from_json(g) for g in given)))
    if kind == "call":
        name = _req(d, "name", "call")
        return _check(Call(name, _args_from_json(d, f"call {name}"),
                           _options_from_json(d, f"call {name}")))
    raise ExprError(f"unknown node type {kind!r}")


def dumps(node: Node, **kwargs: Any) -> str:
    """The JSON text of a tree."""
    return json.dumps(to_json(node), **kwargs)


def loads(text: str) -> Node:
    """A tree from JSON text."""
    return from_json(json.loads(text))


# ------------------------------------------------------------------------------------------
# Text form: tokenizer and recursive-descent parser
# ------------------------------------------------------------------------------------------

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*'*)
  | (?P<op>\*\*|==|!=|<=|>=|[-+*/()\[\],;=<>|~.])
""", re.VERBOSE)

_MAX_TEXT = 20_000
_MAX_DEPTH = 200


@dataclass
class _Tok:
    kind: str
    text: str
    pos: int


def _tokenize(text: str) -> list[_Tok]:
    if len(text) > _MAX_TEXT:
        raise ExprError(f"expression longer than {_MAX_TEXT} characters")
    out: list[_Tok] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise ExprError(f"unexpected character {text[pos]!r} at {pos} in {text!r}")
        if m.lastgroup != "ws":
            out.append(_Tok(m.lastgroup, m.group(), pos))
        pos = m.end()
    out.append(_Tok("end", "", len(text)))
    return out


class _TextParser:
    def __init__(self, text: str):
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.depth = 0

    # -- helpers
    @property
    def tok(self) -> _Tok:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> _Tok:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, *texts: str) -> bool:
        return self.tok.kind == "op" and self.tok.text in texts

    def take(self, text: str | None = None, kind: str | None = None) -> _Tok:
        t = self.tok
        if (text is not None and not (t.kind == "op" and t.text == text)) or \
           (kind is not None and t.kind != kind):
            want = repr(text) if text is not None else kind
            got = repr(t.text) if t.kind != "end" else "end of input"
            raise ExprError(f"expected {want} at {t.pos}, got {got} in {self.text!r}")
        self.i += 1
        return t

    def error(self, msg: str) -> ExprError:
        return ExprError(f"{msg} at {self.tok.pos} in {self.text!r}")

    # -- grammar
    def parse(self) -> Node:
        node = self.expr()
        if self.tok.kind != "end":
            raise self.error(f"unexpected {self.tok.text!r}")
        return node

    def expr(self) -> Node:
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise self.error("expression nested too deeply")
        left = self.additive()
        if self.tok.kind == "op" and self.tok.text in COMPARISONS:
            op = COMPARISONS[self.take().text]
            left = Op(op, (left, self.additive()))
        self.depth -= 1
        return left

    def additive(self) -> Node:
        terms = [self.term()]
        while self.at("+", "-"):
            sign = self.take().text
            t = self.term()
            terms.append(neg(t) if sign == "-" else t)
        return add(*terms)

    def term(self) -> Node:
        node = self.unary()
        while self.at("*", "/"):
            op = self.take().text
            rhs = self.unary()
            node = mul(node, rhs) if op == "*" else div(node, rhs)
        return node

    def unary(self) -> Node:
        if self.at("-"):
            self.take()
            inner = self.unary()
            if isinstance(inner, Num):
                return Num(-inner.value)
            return neg(inner)
        if self.at("+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Node:
        base = self.primary()
        if self.at("**"):
            self.take()
            return power(base, self.unary())
        return base

    def primary(self) -> Node:
        t = self.tok
        if t.kind == "num":
            self.take()
            return Num(_number(t.text))
        if self.at("("):
            self.take("(")
            node = self.expr()
            self.take(")")
            return node
        if t.kind == "name":
            self.take()
            if self.at("("):
                return self.application(t.text)
            return self.symbol(t.text)
        raise self.error(f"unexpected {t.text or 'end of input'!r}")

    def symbol(self, name: str) -> Node:
        trait = None
        if self.at(".") and self.peek().kind == "name":
            self.take(".")
            trait, name = name, self.take(kind="name").text
        indices: tuple[tuple[str, str], ...] = ()
        role = None
        if self.at("["):
            self.take("[")
            if self.peek().kind == "op" and self.peek().text == "=":
                pairs = []
                while True:
                    letter = self.take(kind="name").text
                    self.take("=")
                    pairs.append((letter, self.raw_until(",", "]")))
                    if not self.at(","):
                        break
                    self.take(",")
                indices = tuple(pairs)
            else:
                role = self.take(kind="name").text
            self.take("]")
        return _check(Sym(name, indices, role, trait))

    def raw_until(self, *stops: str) -> str:
        """The source text of the tokens up to a top-level stop token (not consumed)."""
        start = self.tok.pos
        depth = 0
        while True:
            t = self.tok
            if t.kind == "end":
                raise self.error("unterminated argument")
            if t.kind == "op" and depth == 0 and t.text in stops:
                break
            if t.kind == "op" and t.text in "([":
                depth += 1
            elif t.kind == "op" and t.text in ")]":
                depth -= 1
            self.i += 1
        raw = self.text[start:self.tok.pos].strip()
        if not raw:
            raise self.error("empty value")
        return raw

    def application(self, name: str) -> Node:
        self.take("(")
        if name in UNARY_FUNCTIONS:
            arg = self.expr()
            self.take(")")
            return Op(name, (arg,))
        if name == "sum_over":
            return self.sum_over()
        args: list[Node] = []
        given: list[Node] = []
        options: list[tuple[str, Any]] = []
        if not self.at(")", ";", "|"):
            while True:
                if self.tok.kind == "name" and self.peek().kind == "op" and self.peek().text == "=":
                    key = self.take().text
                    self.take("=")
                    options.append((key, self.option_value(key)))
                elif name == "slope" and not args:
                    args.extend(self.regression())
                else:
                    args.append(self.expr())
                if not self.at(","):
                    break
                self.take(",")
        if self.at("|"):
            self.take("|")
            given.append(self.expr())
            while self.at(","):
                self.take(",")
                given.append(self.expr())
        if self.at(";"):
            self.take(";")
            options.extend(self.options())
        self.take(")")
        if name in STATS:
            return _check(Stat(name, tuple(args), tuple(options), tuple(given)))
        if given:
            raise self.error(f"conditioning '|' is only allowed in a statistic, not in {name}()")
        return _check(Call(name, tuple(args), tuple(options)))

    def regression(self) -> list[Node]:
        response = self.expr()
        if not self.at("~"):
            return [response]
        self.take("~")
        terms = [self.term()]
        while self.at("+"):
            self.take("+")
            terms.append(self.term())
        return [response, *terms]

    def sum_over(self) -> Node:
        index = self.take(kind="name").text
        self.take(",")
        body = self.expr()
        lower = upper = None
        excluding = over = None
        if self.at(";"):
            self.take(";")
            for key, value in self.options(expr_keys=("lower", "upper")):
                if key == "lower":
                    lower = value
                elif key == "upper":
                    upper = value
                elif key == "excluding":
                    excluding = str(value)
                elif key == "over":
                    over = str(value)
                else:
                    raise self.error(f"sum_over: unknown option {key!r}")
        self.take(")")
        return _check(Sum(index, body, lower, upper, excluding, over))

    def options(self, expr_keys: Sequence[str] = ("where",)) -> list[tuple[str, Any]]:
        out = []
        while True:
            key = self.take(kind="name").text
            self.take("=")
            out.append((key, self.option_value(key, expr_keys)))
            if not self.at(","):
                break
            self.take(",")
        return out

    def option_value(self, key: str, expr_keys: Sequence[str] = ("where",)) -> Any:
        if key in expr_keys:
            return self.expr()
        if self.at("["):
            self.take("[")
            items = [self.expr()]
            while self.at(","):
                self.take(",")
                items.append(self.expr())
            self.take("]")
            return tuple(items)
        raw = self.raw_until(",", ")", ";")
        return _scalar(raw)


def _number(text: str) -> int | float:
    try:
        return int(text)
    except ValueError:
        return float(text)


def _scalar(raw: str) -> Any:
    if raw in ("true", "false"):
        return raw == "true"
    try:
        return _number(raw)
    except ValueError:
        return raw


def parse(text: str) -> Node:
    """Parse the text form of an expression into a tree (safe: no ``eval``)."""
    if not isinstance(text, str):
        raise ExprError(f"expression text must be a string, got {type(text).__name__}")
    return _TextParser(text).parse()


# ------------------------------------------------------------------------------------------
# Text form: formatting (round trips through parse)
# ------------------------------------------------------------------------------------------

_PREC = {"cmp": 1, "add": 2, "mul": 3, "neg": 4, "pow": 5, "atom": 6}
_CMP_TEXT = {v: k for k, v in COMPARISONS.items()}


def _prec(node: Node) -> int:
    if isinstance(node, Op):
        if node.op in _CMP_TEXT:
            return _PREC["cmp"]
        if node.op == "add":
            return _PREC["add"]
        if node.op in ("mul", "div"):
            return _PREC["mul"]
        if node.op == "neg":
            return _PREC["neg"]
        if node.op == "pow":
            return _PREC["pow"]
    if isinstance(node, Num) and node.value < 0:
        return _PREC["neg"]
    return _PREC["atom"]


def _wrap(node: Node, min_prec: int) -> str:
    s = to_text(node)
    return f"({s})" if _prec(node) < min_prec else s


def _fmt_num(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


def _fmt_option(value: Any) -> str:
    if isinstance(value, _NODE_TYPES):
        return to_text(value)
    if isinstance(value, tuple):
        return "[" + ", ".join(_fmt_option(v) for v in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def to_text(node: Node) -> str:
    """The canonical text form of a tree; ``parse(to_text(t)) == t``."""
    if isinstance(node, Num):
        return _fmt_num(node.value)
    if isinstance(node, Sym):
        s = node.name if node.trait is None else f"{node.trait}.{node.name}"
        if node.indices:
            s += "[" + ", ".join(f"{k}={v}" for k, v in node.indices) + "]"
        elif node.role is not None:
            s += f"[{node.role}]"
        return s
    if isinstance(node, Op):
        if node.op == "add":
            parts = [_wrap(node.args[0], _PREC["add"])]
            for a in node.args[1:]:
                if isinstance(a, Op) and a.op == "neg":
                    parts.append("- " + _wrap(a.args[0], _PREC["mul"]))
                else:
                    parts.append("+ " + _wrap(a, _PREC["add"] + 1))
            return " ".join(parts)
        if node.op == "mul":
            # a factor that is itself a product or quotient is parenthesized to keep the tree
            return "*".join(_wrap(a, _PREC["mul"] + 1) for a in node.args)
        if node.op == "div":
            return f"{_wrap(node.args[0], _PREC['mul'] + 1)}/{_wrap(node.args[1], _PREC['mul'] + 1)}"
        if node.op == "neg":
            return "-" + _wrap(node.args[0], _PREC["pow"])
        if node.op == "pow":
            return f"{_wrap(node.args[0], _PREC['atom'])}**{_wrap(node.args[1], _PREC['neg'])}"
        if node.op in _CMP_TEXT:
            return (f"{_wrap(node.args[0], _PREC['add'])} {_CMP_TEXT[node.op]} "
                    f"{_wrap(node.args[1], _PREC['add'])}")
        return f"{node.op}({to_text(node.args[0])})"
    if isinstance(node, Sum):
        opts = [] if node.over is None else [f"over={node.over}"]
        if node.lower is not None:
            opts.append(f"lower={to_text(node.lower)}")
        if node.upper is not None:
            opts.append(f"upper={to_text(node.upper)}")
        if node.excluding is not None:
            opts.append(f"excluding={node.excluding}")
        tail = ("; " + ", ".join(opts)) if opts else ""
        return f"sum_over({node.index}, {to_text(node.body)}{tail})"
    if isinstance(node, (Stat, Call)):
        name = node.stat if isinstance(node, Stat) else node.name
        if isinstance(node, Stat) and node.stat == "slope" and len(node.args) > 1:
            inner = (to_text(node.args[0]) + " ~ "
                     + " + ".join(_wrap(a, _PREC["mul"]) for a in node.args[1:]))
        else:
            inner = ", ".join(to_text(a) for a in node.args)
        given = getattr(node, "given", ())
        if given:
            inner += " | " + ", ".join(to_text(g) for g in given)
        if node.options:
            opts = ", ".join(f"{k}={_fmt_option(v)}" for k, v in node.options)
            inner = f"{inner}; {opts}" if inner else opts
        return f"{name}({inner})"
    raise ExprError(f"not an expression node: {node!r}")


# ------------------------------------------------------------------------------------------
# Labeled arrays and evaluation
# ------------------------------------------------------------------------------------------

class Labeled:
    """A numpy array with named dimensions and a label vector per dimension.

    Binary operations align operands by dimension name: shared dimensions are matched by
    label (on the intersection of labels, in the left operand's order), other dimensions
    broadcast, so ``x_{ik} x_{jk}`` is an outer product over ``i`` and ``j``.
    """

    __slots__ = ("values", "dims", "labels")

    def __init__(self, values: Any, dims: Sequence[str] = (),
                 labels: Mapping[str, Sequence[Any]] | None = None):
        values = np.asarray(values)
        dims = tuple(dims)
        if values.ndim != len(dims):
            raise ExprError(f"Labeled: {values.ndim}-d values with dims {dims}")
        if len(set(dims)) != len(dims):
            raise ExprError(f"Labeled: repeated dimension in {dims}")
        lab: dict[str, np.ndarray] = {}
        for axis, d in enumerate(dims):
            given = None if labels is None else labels.get(d)
            arr = np.arange(values.shape[axis]) if given is None else np.asarray(given)
            if arr.shape != (values.shape[axis],):
                raise ExprError(f"Labeled: labels of {d!r} have shape {arr.shape}, "
                                f"dimension has length {values.shape[axis]}")
            lab[d] = arr
        self.values, self.dims, self.labels = values, dims, lab

    # -- construction and inspection
    @classmethod
    def of(cls, value: Any) -> "Labeled":
        return value if isinstance(value, Labeled) else cls(np.asarray(value), ())

    def item(self) -> float:
        if self.dims:
            raise ExprError(f"not a scalar: dims {self.dims}")
        return float(self.values)

    def __repr__(self) -> str:
        return f"Labeled(dims={self.dims}, shape={self.values.shape})"

    def transpose(self, dims: Sequence[str]) -> "Labeled":
        order = [self.dims.index(d) for d in dims]
        return Labeled(self.values.transpose(order), dims, self.labels)

    def rename(self, mapping: Mapping[str, str]) -> "Labeled":
        """Rename dimensions; two dimensions renamed to one name take their diagonal."""
        out = self
        for old, new in mapping.items():
            if old not in out.dims or old == new:
                continue
            if new in out.dims:
                out = out._diagonal(old, new)
            else:
                dims = tuple(new if d == old else d for d in out.dims)
                labels = {(new if d == old else d): out.labels[d] for d in out.dims}
                out = Labeled(out.values, dims, labels)
        return out

    def _diagonal(self, a: str, b: str) -> "Labeled":
        la, lb = self.labels[a], self.labels[b]
        if la.shape != lb.shape or not np.array_equal(la, lb):
            raise ExprError(f"cannot take the diagonal of {a!r} and {b!r}: labels differ")
        ia, ib = self.dims.index(a), self.dims.index(b)
        values = np.diagonal(self.values, axis1=ia, axis2=ib)       # diagonal goes last
        rest = [d for d in self.dims if d not in (a, b)]
        labels = {d: self.labels[d] for d in rest}
        labels[b] = lb
        out = Labeled(values, (*rest, b), labels)
        return out.transpose([d if d != a else b for d in self.dims if d != a])

    def sel(self, dim: str, label: Any) -> "Labeled":
        """The slice at one label of a dimension (the dimension is dropped)."""
        idx = np.flatnonzero(self.labels[dim] == label)
        if idx.size != 1:
            raise ExprError(f"label {label!r} found {idx.size} times in dimension {dim!r}")
        axis = self.dims.index(dim)
        rest = tuple(d for d in self.dims if d != dim)
        return Labeled(np.take(self.values, idx[0], axis=axis), rest,
                       {d: self.labels[d] for d in rest})

    def reduce_sum(self, dim: str, mask: np.ndarray | None = None) -> "Labeled":
        axis = self.dims.index(dim)
        values = self.values if mask is None else np.where(mask, self.values, 0)
        rest = tuple(d for d in self.dims if d != dim)
        return Labeled(values.sum(axis=axis), rest, {d: self.labels[d] for d in rest})

    # -- alignment
    @staticmethod
    def align(a: "Labeled", b: "Labeled") -> tuple[np.ndarray, np.ndarray, tuple[str, ...],
                                                       dict[str, np.ndarray]]:
        dims = a.dims + tuple(d for d in b.dims if d not in a.dims)
        labels: dict[str, np.ndarray] = {}
        for d in dims:
            if d in a.dims and d in b.dims:
                la, lb = a.labels[d], b.labels[d]
                if la.shape == lb.shape and np.array_equal(la, lb):
                    labels[d] = la
                else:
                    lb_set = set(lb.tolist())
                    common = np.array([x for x in la.tolist() if x in lb_set])
                    if common.size == 0:
                        raise ExprError(f"dimension {d!r}: the operands share no labels")
                    labels[d] = common
            else:
                labels[d] = (a.labels if d in a.dims else b.labels)[d]
        return a._expand(dims, labels), b._expand(dims, labels), dims, labels

    def _expand(self, dims: tuple[str, ...], labels: Mapping[str, np.ndarray]) -> np.ndarray:
        values = self.values
        for axis, d in enumerate(self.dims):
            if not np.array_equal(self.labels[d], labels[d]):
                pos = {lab: i for i, lab in enumerate(self.labels[d].tolist())}
                values = np.take(values, [pos[x] for x in labels[d].tolist()], axis=axis)
        values = np.transpose(values, [self.dims.index(d) for d in dims if d in self.dims])
        return values.reshape([len(labels[d]) if d in self.dims else 1 for d in dims])

    def binary(self, other: "Labeled", fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> "Labeled":
        x, y, dims, labels = Labeled.align(self, other)
        return Labeled(fn(x, y), dims, labels)

    def unary(self, fn: Callable[[np.ndarray], np.ndarray]) -> "Labeled":
        return Labeled(fn(self.values), self.dims, self.labels)


Resolver = Union[Mapping[str, Any], Callable[[Node], Any]]

_BINARY = {
    "div": np.divide, "pow": np.power,
    "eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
    "gt": np.greater, "ge": np.greater_equal,
}
_UNARY = {"neg": np.negative, "sqrt": np.sqrt, "log": np.log, "log2": np.log2,
          "exp": np.exp, "abs": np.abs}


def evaluate(node: Node, env: Resolver) -> Labeled:
    """Evaluate a tree on labeled arrays.

    ``env`` supplies the leaves. As a callable it receives each ``Sym``, ``Stat`` and ``Call``
    node and returns a number, an array or a :class:`Labeled` whose dimensions are named by the
    index values the node binds (``x_{jk'}`` has dimensions ``j`` and ``k'``). As a mapping it
    is looked up first by the node's text form (``to_text``), then, for a symbol, by its name;
    a value found by name is taken to have dimensions named by the template's index letters,
    which are renamed to the bound values (an index bound twice to one letter takes the
    diagonal, an index bound to a number selects that label). A literal such as the role
    ``m`` in ``y[i=m]`` is not a variable (section on ``sum`` above), so its value should be
    supplied under the node's text form. Statistics and calls must be in the mapping under
    their text form.
    """
    return _Evaluator(env).eval(node)


class _Evaluator:
    def __init__(self, env: Resolver):
        self.env = env

    def leaf(self, node: Node) -> Labeled:
        if callable(self.env) and not isinstance(self.env, Mapping):
            value = self.env(node)
            if value is None:
                raise ExprError(f"no value for {to_text(node)}")
            return Labeled.of(value)
        key = to_text(node)
        if key in self.env:
            return Labeled.of(self.env[key])
        if isinstance(node, Sym):
            for k in ((f"{node.trait}.{node.name}",) if node.trait else ()) + (node.name,):
                if k in self.env:
                    return self.bind(node, Labeled.of(self.env[k]))
        raise ExprError(f"no value for {key}")

    @staticmethod
    def bind(node: Sym, value: Labeled) -> Labeled:
        renames: dict[str, str] = {}
        for letter, bound in node.indices:
            if letter not in value.dims:
                continue
            if _INDEX_LETTER.match(bound):
                renames[letter] = bound
            else:
                try:
                    label = _number(bound)
                except ValueError:
                    raise ExprError(
                        f"{to_text(node)}: index {letter}={bound} is not a letter or a label; "
                        f"supply this value under the key {to_text(node)!r}") from None
                value = value.sel(letter, label)
        # rename one at a time, through temporary names, so swaps (i->j, j->i) work
        tmp = {old: f"\0{old}" for old in renames}
        value = value.rename(tmp)
        return value.rename({tmp[old]: new for old, new in renames.items()})

    def eval(self, node: Node) -> Labeled:
        if isinstance(node, Num):
            return Labeled(np.asarray(node.value, dtype=float), ())
        if isinstance(node, (Sym, Stat, Call)):
            return self.leaf(node)
        if isinstance(node, Op):
            args = [self.eval(a) for a in node.args]
            if node.op == "add":
                out = args[0]
                for a in args[1:]:
                    out = out.binary(a, np.add)
                return out
            if node.op == "mul":
                out = args[0]
                for a in args[1:]:
                    out = out.binary(a, np.multiply)
                return out
            if node.op in _UNARY:
                return args[0].unary(_UNARY[node.op])
            return args[0].binary(args[1], _BINARY[node.op])
        if isinstance(node, Sum):
            return self.eval_sum(node)
        raise ExprError(f"not an expression node: {node!r}")

    def eval_sum(self, node: Sum) -> Labeled:
        """Null bounds: every label of the index's dimension. Bounds (generation sums): the
        labels from ``lower`` to ``upper`` inclusive."""
        body = self.eval(node.body)
        bounds = [None if b is None else self.eval(b).item() for b in (node.lower, node.upper)]
        if node.index not in body.dims:
            if None in bounds or node.excluding is not None:
                raise ExprError(f"{to_text(node)}: the body does not vary with {node.index}, "
                                f"so the number of terms is unknown")
            return body.binary(Labeled(np.asarray(bounds[1] - bounds[0] + 1.0)), np.multiply)
        if bounds != [None, None]:
            labels = body.labels[node.index]
            if not np.issubdtype(labels.dtype, np.number):
                raise ExprError(f"{to_text(node)}: bounds need numeric labels on {node.index!r}")
            keep = np.ones(labels.shape, dtype=bool)
            if bounds[0] is not None:
                keep &= labels >= bounds[0]
            if bounds[1] is not None:
                keep &= labels <= bounds[1]
            axis = body.dims.index(node.index)
            body = Labeled(np.compress(keep, body.values, axis=axis), body.dims,
                           {**body.labels, node.index: labels[keep]})
        mask = None
        if node.excluding is not None:
            if node.excluding not in body.dims:
                raise ExprError(f"{to_text(node)}: excluded index {node.excluding!r} is not a "
                                f"dimension of the body")
            li = body.labels[node.index]
            le = body.labels[node.excluding]
            shape = [1] * len(body.dims)
            shape_i, shape_e = list(shape), list(shape)
            shape_i[body.dims.index(node.index)] = li.size
            shape_e[body.dims.index(node.excluding)] = le.size
            mask = li.reshape(shape_i) != le.reshape(shape_e)
            mask = np.broadcast_to(mask, body.values.shape)
        return body.reduce_sum(node.index, mask)
