"""The request grammar: the text form of a quantity and its canonical dict form.

A request is ``statistic(arguments; options)`` (integration design, section 3.1)::

    corr(y[i], y[j]; pairs=mates)
    var(g - 0.5*g[mother] - 0.5*g[father])
    slope(g[j] ~ g[i] + e[i]; pairs=parent_offspring)
    cov(g[i], e[j]; pairs=nuclear_family+unrelated, by=generation)
    mean(Theta_hat; pairs=path(4, 2, [[1, 2]], sink, sink))
    M_e(; trait=y)

Grammar
-------
::

    request    := name | name "(" [arguments] [";" options] ")"
    name       := identifier ("." identifier)*          statistic or registered function
    arguments  := expr ("," expr)*  |  expr "~" term ("+" term)*      (the second for slope)
    options    := key "=" value ("," key "=" value)*
    expr       := numbers, variables, + - * / **, unary -, log log2 exp sqrt abs,
                  sum_sites(expr), mean_sites(expr),
                  comparisons (< <= > >= == !=), and / or / not, parentheses
    variable   := [trait "."] name ["[" role "]"]
    role       := i | j                                  (pair statistics)
                | mother | father                         (individual statistics)
                | u | v                                   (the parent on an origin side)
                | path | path "," path                    (see below)
    path       := role | (mother | father) "(" path ")"  mother(father), mother(i), father(u)

Nested accessors are function applications, as in the design (section 3.2): ``y[mother(mother)]``
is the mother's mother's value and ``g[mother(father)]`` the father's mother's (the paternal
grandmother): ``mother(father)`` is the mother *of* the father. An individual statistic keeps
the individuals with every ancestor on the path recorded. The dotted spelling is accepted and
means the same walk read from the individual outward: ``y[father.mother]`` is ``y[mother(father)]``
(first the father, then his mother), so ``mother.father`` is ``father(mother)``. `parse` and
`format` write only the function form. A pair variable read for two named relatives of each
individual takes two paths: ``Theta_hat[mother, father]`` is, per individual, the kinship of its
mother and its father. ``f_hat[mother]`` reads an individual variable at one path. In a pair
statistic a path starts at a member: ``f_hat[mother(i)]``, ``Theta_hat[mother(i), father(i)]``.
Paths from ``mother`` and ``father`` need individual units (not ``pairs=``).

``sum_sites(e)`` and ``mean_sites(e)`` reduce an individual-and-site expression ``e`` over the
``sites`` of the request to one value per individual (or pair); they are evaluated by streaming
blocks of sites and cannot be nested (`quantities.site`). ``u`` and ``v`` are origin letters:
a variable named with them (``x_u``, ``Theta_uv``) or a role ``[u]`` makes the request
enumerate the letters over the parents of origin ``m`` and ``p`` (`quantities.origins`).

A ``term`` of ``slope`` is one regressor: ``slope(y ~ a + b)`` has two, ``slope(y ~ (a + b))``
one. Option values are a number, ``true`` / ``false``, a name, a quoted string, a list
``[a, b]``, ``sample(n)`` (for ``sites``), or an expression for ``where`` and ``by``. ``pairs`` takes relation names and
relation sets joined by ``+`` and ``path(sum_N_lin, sum_N_o, [[N_mu, N_o], ...], case_i,
case_j)`` for any path signature.

Dict form
---------
``{"stat": "corr", "args": ["y[i]", "y[j]"], "pairs": "mates"}``: ``stat``, ``args`` (each
expression in its canonical text; for ``slope`` the response first, then the regressors) and
one key per option. ``where`` and ``by`` hold canonical expression text, ``pairs`` a canonical
string. :func:`parse` returns this form, :func:`format` writes the text form, and
``parse(format(d)) == d`` for every canonical ``d``.

Expressions are parsed with Python's own parser and then checked node by node against the
whitelist above; nothing is ever evaluated by Python (`compile_expr` builds a numpy closure).
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["parse", "format", "canonical", "Expr", "VarRef", "parse_expr", "parse_pairs",
           "PAIR_ROLES", "PARENT_ROLES", "ORIGIN_ROLES", "FUNCTIONS", "SITE_REDUCTIONS",
           "OPTIONS"]

#: Roles of the two members of a pair, and of an individual's parents.
PAIR_ROLES = ("i", "j")
PARENT_ROLES = ("mother", "father")
#: Origin letters used as a role: ``x_m[u]`` reads the parent on side ``u`` (the mother for
#: ``u = m``, the father for ``u = p``) once the request is expanded over the origins.
ORIGIN_ROLES = ("u", "v")

#: Elementwise functions allowed in expressions.
FUNCTIONS = {"log": np.log, "log2": np.log2, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs}

#: Expression functions that reduce an individual-and-site expression over the sites (evaluated
#: by the frame that serves the expression, in streaming blocks; see `quantities.site`).
SITE_REDUCTIONS = ("sum_sites", "mean_sites")

#: Options of the algebra's statistics (registered functions take their own keywords, plus
#: ``component``, which selects one output of a function with several; the value of
#: ``component`` is a label as text, e.g. ``h2[snp]``). The value says how the option is
#: canonicalized. ``base_generation`` is an integer generation or ``latest-k``, ``k``
#: generations above the latest generation of the population measured (written unquoted:
#: ``base_generation=latest-3``; `population.pedigree.canonical_base_generation`).
OPTIONS = {
    "pairs": "pairs", "pool": "bool", "members": "name", "symmetrize": "bool", "by": "expr", "where": "expr",
    "trait": "name", "se": "name", "p": "number", "base_generation": "base",
    "n_pairs": "int", "depth": "int", "seed_key": "int", "over": "name", "sites": "any",
    "max_sites": "int", "component": "label",
}
_OPTION_ORDER = list(OPTIONS)

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SAMPLE = re.compile(r"^sample\([0-9]+\)$")


# -- splitting at the top level ----------------------------------------------------------------

def _split_top(text: str, sep: str) -> list[str]:
    """Split ``text`` at ``sep`` (one character) outside brackets and quotes."""
    out, depth, quote, start = [], 0, None, 0
    for k, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced ')' in {text!r}")
        elif ch == sep and depth == 0:
            out.append(text[start:k])
            start = k + 1
    if depth != 0 or quote:
        raise ValueError(f"unbalanced brackets or quotes in {text!r}")
    out.append(text[start:])
    return out


def _outer_call(text: str) -> tuple[str, str | None]:
    """``"name(inner)"`` -> ``(name, inner)``; ``"name"`` -> ``(name, None)``."""
    text = text.strip()
    k = text.find("(")
    if k < 0:
        name, inner = text, None
    else:
        if not text.endswith(")"):
            raise ValueError(f"a request is name(arguments; options); got {text!r}")
        name, inner = text[:k].strip(), text[k + 1:-1]
        if _split_top(inner, "\0") != [inner]:       # balanced inside
            raise ValueError(f"unbalanced brackets in {text!r}")
    if not _NAME.match(name):
        raise ValueError(f"bad statistic or function name {name!r} in {text!r}")
    return name, inner


# -- expressions -------------------------------------------------------------------------------

@dataclass(frozen=True)
class VarRef:
    """One variable reference in an expression: ``[trait.]name[role]``."""

    name: str
    trait: str | None = None
    role: str | None = None

    def text(self) -> str:
        base = self.name if self.trait is None else f"{self.trait}.{self.name}"
        return base if self.role is None else f"{base}[{role_text(self.role)}]"


_BINOPS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_CMPOPS = {ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
           ast.Gt: np.greater, ast.GtE: np.greater_equal}


_ROLE_HEADS = PAIR_ROLES + PARENT_ROLES + ORIGIN_ROLES


def _role_steps(node: ast.AST, text: str) -> list[str]:
    """The walk of one role path, from the unit outward: ``mother(father)`` and ``father.mother``
    are both ``["father", "mother"]`` (the father, then his mother); ``i`` is ``["i"]``."""
    steps: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):          # dotted: the walk, left to right
            if node.attr not in PARENT_ROLES:
                break
            steps.append(node.attr)
            node = node.value
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in PARENT_ROLES and len(node.args) == 1 and not node.keywords):
            steps.append(node.func.id)               # mother(x): the mother of x
            node = node.args[0]
        else:
            break
    if isinstance(node, ast.Name) and node.id in _ROLE_HEADS:
        # attribute steps were collected outermost first; so were call steps, and both read the
        # same way once reversed (the innermost accessor is applied first)
        return [node.id, *reversed(steps)]
    raise ValueError(f"a role is one of {_ROLE_HEADS}, or an accessor of one: mother(i), "
                     f"father(mother), mother(u) (mother(father) is the father's mother); in {text!r}")


def _one_role(node: ast.AST, text: str) -> str:
    """One role path as its internal dotted walk: ``mother(mother)`` and ``mother.mother`` give
    ``"mother.mother"``, ``mother(father)`` gives ``"father.mother"``."""
    return ".".join(_role_steps(node, text))


def role_text(role: str) -> str:
    """The canonical text of a role (one path, or two joined by ``", "``): accessors as
    function applications, ``"father.mother"`` -> ``"mother(father)"``."""
    out = []
    for path in role_paths(role):
        t = path[0]
        for step in path[1:]:
            t = f"{step}({t})"
        out.append(t)
    return ", ".join(out)


def role_paths(role: str | None) -> list[tuple[str, ...]]:
    """The role paths of a reference's role text, each as the walk from the unit outward: ``None``
    gives ``[]``, ``"mother.father"`` (the mother, then her father) ``[("mother", "father")]``,
    ``"mother, father"`` two paths. The text is the internal dotted form of `VarRef.role`."""
    if role is None:
        return []
    return [tuple(p.strip().split(".")) for p in role.split(",")]


def _varref(node: ast.AST, text: str) -> VarRef:
    role = None
    if isinstance(node, ast.Subscript):
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            if len(sl.elts) != 2:
                raise ValueError(f"a pair variable of two named relatives is v[a, b]; in {text!r}")
            role = ", ".join(_one_role(x, text) for x in sl.elts)
        else:
            role = _one_role(sl, text)
        node = node.value
    if isinstance(node, ast.Name):
        return VarRef(node.id, None, role)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return VarRef(node.attr, node.value.id, role)
    raise ValueError(f"a variable is [trait.]name[role]; in {text!r}")


def _check(node: ast.AST, text: str, refs: list[VarRef], outer: list[VarRef] | None) -> None:
    """Walk an expression tree, rejecting anything outside the whitelist. ``refs`` collects every
    variable reference; ``outer`` (None inside a site reduction) those outside any
    ``sum_sites`` / ``mean_sites``."""
    if isinstance(node, ast.Expression):
        return _check(node.body, text, refs, outer)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"only numeric constants are allowed in {text!r}")
        return None
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        ref = _varref(node, text)
        refs.append(ref)
        if outer is not None:
            outer.append(ref)
        return None
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        _check(node.left, text, refs, outer)
        return _check(node.right, text, refs, outer)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        return _check(node.operand, text, refs, outer)
    if isinstance(node, ast.Compare) and all(type(o) in _CMPOPS for o in node.ops):
        for x in (node.left, *node.comparators):
            _check(x, text, refs, outer)
        return None
    if isinstance(node, ast.BoolOp):
        for x in node.values:
            _check(x, text, refs, outer)
        return None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords
            and len(node.args) == 1):
        if node.func.id in FUNCTIONS:
            return _check(node.args[0], text, refs, outer)
        if node.func.id in SITE_REDUCTIONS:
            if outer is None:
                raise ValueError(f"{node.func.id} cannot be nested inside a site reduction "
                                 f"(in {text!r})")
            return _check(node.args[0], text, refs, None)
    raise ValueError(f"not allowed in an expression: {ast.unparse(node)!r} (in {text!r})")


class _Canon(ast.NodeTransformer):
    """Writes an expression in its canonical text before it is checked: roles as function
    applications (``y[mother.mother]`` -> ``y[mother(mother)]``), and a design person given as a
    string next to ``role`` as the bare name (``role == 'E'`` -> ``role == E``)."""

    def visit_Subscript(self, node):
        sl = node.slice
        elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        if isinstance(sl, ast.Tuple) and len(elts) != 2:
            return node                                  # refused by `_varref` with its message
        text = ast.unparse(node)
        roles = ", ".join(role_text(_one_role(x, text)) for x in elts)
        node.slice = ast.parse(roles, mode="eval").body
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        operands = [node.left, *node.comparators]
        if any(isinstance(x, ast.Name) and x.id == "role" for x in operands):
            operands = [ast.copy_location(ast.Name(id=x.value, ctx=ast.Load()), x)
                        if isinstance(x, ast.Constant) and isinstance(x.value, str)
                        and x.value.isidentifier() else x for x in operands]
            node.left, node.comparators = operands[0], operands[1:]
        return node


class _RoleNames(ast.NodeTransformer):
    """``role == E`` compares the ``role`` attribute with the design's person ``E``: a bare name
    next to ``role`` in a comparison is rewritten to ``role.E`` (the role namespace), so that it
    cannot be mistaken for a variable or component of that name (see `variables.role_constant`)."""

    @staticmethod
    def _is_role(node) -> bool:
        return isinstance(node, ast.Name) and node.id == "role"

    def visit_Compare(self, node):
        self.generic_visit(node)
        operands = [node.left, *node.comparators]
        if any(self._is_role(x) for x in operands):
            operands = [ast.copy_location(ast.Attribute(value=ast.Name(id="role", ctx=ast.Load()),
                                                        attr=x.id, ctx=ast.Load()), x)
                        if isinstance(x, ast.Name) and not self._is_role(x) else x
                        for x in operands]
            node.left, node.comparators = operands[0], operands[1:]
        return node


class Expr:
    """A parsed, checked expression: its canonical ``text``, its variable ``refs``, and
    :meth:`evaluate` over a resolver of variable references."""

    def __init__(self, text: str) -> None:
        src = str(text).strip()
        if not src:
            raise ValueError("empty expression")
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError as e:
            raise ValueError(f"cannot parse expression {src!r}: {e.msg}") from None
        tree = _Canon().visit(tree)
        self.text = ast.unparse(tree)
        tree = _RoleNames().visit(tree)
        refs: list[VarRef] = []
        outer: list[VarRef] = []
        _check(tree, src, refs, outer)
        self.tree = tree
        #: every variable reference, and those outside any ``sum_sites`` / ``mean_sites``
        self.refs = tuple(dict.fromkeys(refs))
        self.outer_refs = tuple(dict.fromkeys(outer))

    def __repr__(self) -> str:
        return f"Expr({self.text!r})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Expr) and other.text == self.text

    def __hash__(self) -> int:
        return hash(self.text)

    def evaluate(self, resolve, reduce=None) -> np.ndarray:
        """Evaluate with ``resolve(VarRef) -> array`` (all arrays of the same length).

        ``reduce(kind, expr) -> array`` serves ``sum_sites`` / ``mean_sites`` (``kind`` is
        ``"sum"`` or ``"mean"``, ``expr`` the `Expr` inside); without it they are refused."""
        return np.asarray(self._eval(self.tree.body, resolve, reduce), dtype=np.float64)

    def _eval(self, node, resolve, reduce=None):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            return resolve(_varref(node, self.text))
        if isinstance(node, ast.BinOp):
            with np.errstate(divide="ignore", invalid="ignore"):
                return _BINOPS[type(node.op)](self._eval(node.left, resolve, reduce),
                                              self._eval(node.right, resolve, reduce))
        if isinstance(node, ast.UnaryOp):
            v = self._eval(node.operand, resolve, reduce)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Not):
                return (np.asarray(v) == 0).astype(np.float64)
            return v
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, resolve, reduce)
            out = True
            for op, right_node in zip(node.ops, node.comparators):
                right = self._eval(right_node, resolve, reduce)
                out = np.logical_and(out, _CMPOPS[type(op)](left, right))
                left = right
            return np.asarray(out, dtype=np.float64)
        if isinstance(node, ast.BoolOp):
            vals = [np.asarray(self._eval(x, resolve, reduce)) != 0 for x in node.values]
            f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = vals[0]
            for v in vals[1:]:
                out = f(out, v)
            return out.astype(np.float64)
        if isinstance(node, ast.Call):
            if node.func.id in SITE_REDUCTIONS:
                if reduce is None:
                    raise ValueError(f"{node.func.id} needs individuals or pairs as the units "
                                     "(it reduces over the sites of each); it cannot be used "
                                     "with over=sites")
                inner = Expr(ast.unparse(node.args[0]))
                return reduce("sum" if node.func.id == "sum_sites" else "mean", inner)
            with np.errstate(divide="ignore", invalid="ignore"):
                return FUNCTIONS[node.func.id](self._eval(node.args[0], resolve, reduce))
        raise AssertionError(node)                         # unreachable after _check


def parse_expr(text: str) -> Expr:
    """Parse and check one expression."""
    return Expr(text)


# -- option values -----------------------------------------------------------------------------

def _literal(node: ast.AST, text: str) -> Any:
    """A plain option value: number, true/false, name, string, list of those."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
        return -node.operand.value
    if isinstance(node, ast.Name):
        return {"true": True, "false": False, "True": True, "False": False}.get(node.id, node.id)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(x, text) for x in node.elts]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sample"
            and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, int) and node.args[0].value > 0):
        return f"sample({node.args[0].value})"            # sites=sample(n): kept as its text
    raise ValueError(f"bad option value {ast.unparse(node)!r} in {text!r}")


_CASES = ("sink", "source", "terminal_mating")


def _path_item(node: ast.Call, text: str) -> dict:
    args = [_literal(a, text) for a in node.args]
    if node.keywords or not 3 <= len(args) <= 5:
        raise ValueError(f"path(sum_N_lin, sum_N_o, [[N_mu, N_o], ...], case_i, case_j); in {text!r}")
    lin, n_o, chains = args[:3]
    cases = list(args[3:]) + ["sink"] * (5 - len(args))
    if not all(c in _CASES for c in cases):
        raise ValueError(f"path cases are {_CASES}; in {text!r}")
    chains = [[int(m), int(o)] for m, o in (chains or [])]
    return {"path": [int(lin), int(n_o), chains, cases[0], cases[1]]}


def parse_pairs(value: Any) -> list:
    """A ``pairs`` value -> list of items, each a relation (or relation set) name or
    ``{"path": [sum_N_lin, sum_N_o, chains, case_i, case_j]}``."""
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(parse_pairs(v))
        return out
    if isinstance(value, Mapping):
        if set(value) != {"path"}:
            raise ValueError(f"a pairs item is a name or {{'path': [...]}}, got {value!r}")
        return [_path_item(ast.parse(_format_path(value), mode="eval").body, str(value))]
    text = str(value).strip()
    out = []
    for part in _split_top(text, "+"):
        part = part.strip()
        if _NAME.match(part) and "." not in part:
            out.append(part.lower())
            continue
        try:
            node = ast.parse(part, mode="eval").body
        except SyntaxError:
            node = None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "path":
            out.append(_path_item(node, text))
        else:
            raise ValueError(f"pairs takes relation names, relation sets and path(...); got {part!r}")
    return out


def _format_path(item: Mapping) -> str:
    lin, n_o, chains, ci, cj = item["path"]
    ch = ", ".join(f"[{int(m)}, {int(o)}]" for m, o in chains)
    return f"path({int(lin)}, {int(n_o)}, [{ch}], {ci}, {cj})"


def _format_pairs(items: list) -> str:
    return "+".join(i if isinstance(i, str) else _format_path(i) for i in items)


def _canonical_option(key: str, value: Any, *, algebra: bool) -> Any:
    kind = OPTIONS.get(key) if (algebra or key in ("component", "base_generation")) else None
    if kind == "label":
        return str(value).strip()
    if kind == "pairs":
        return _format_pairs(parse_pairs(value))
    if kind == "expr":
        return Expr(value).text
    if kind == "base":
        from ..population.pedigree import canonical_base_generation

        return canonical_base_generation(value)
    if kind == "bool":
        if isinstance(value, str):
            low = value.strip().lower()
            if low not in ("true", "false"):
                raise ValueError(f"{key} takes true or false, got {value!r}")
            return low == "true"
        return bool(value)
    if kind == "int":
        if isinstance(value, bool) or float(value) != int(value):
            raise ValueError(f"{key} takes an integer, got {value!r}")
        return int(value)
    if kind == "number":
        return float(value)
    if kind == "name":
        return str(value)
    return value


# -- requests ----------------------------------------------------------------------------------

#: Statistics of the algebra; any other name is a registered function.
STATISTICS = ("mean", "var", "sd", "rms", "max", "min", "cov", "corr", "sum", "count", "fraction",
              "quantile", "slope", "each")


def _parse_options(text: str, full: str, *, algebra: bool) -> dict:
    out: dict[str, Any] = {}
    for part in _split_top(text, ","):
        if not part.strip():
            continue
        key, eq, val = part.partition("=")
        key, val = key.strip(), val.strip()
        if not eq or not _NAME.match(key) or "." in key:
            raise ValueError(f"options are key=value; got {part.strip()!r} in {full!r}")
        if key in out:
            raise ValueError(f"option {key!r} given twice in {full!r}")
        if algebra and key not in OPTIONS:
            raise ValueError(f"unknown option {key!r} in {full!r}; options are {sorted(OPTIONS)}")
        kind = OPTIONS.get(key) if (algebra or key in ("component", "base_generation")) else None
        if kind == "base" and val.replace(" ", "").startswith("latest"):
            out[key] = val                                   # latest-k: canonicalized below
        elif kind in ("expr", "pairs", "label"):
            if kind == "label" and len(val) > 1 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1]                              # a quoted label
            out[key] = val                                   # canonicalized below
        else:
            try:
                node = ast.parse(val, mode="eval").body
            except SyntaxError:
                raise ValueError(f"bad value for {key!r} in {full!r}") from None
            out[key] = _literal(node, full)
    return out


def parse(text: str | Mapping) -> dict:
    """Text form (or a dict form) -> canonical dict form."""
    if isinstance(text, Mapping):
        return _canonical_dict(text)
    full = str(text).strip()
    name, inner = _outer_call(full)
    algebra = name in STATISTICS
    args: list[str] = []
    opts: dict[str, Any] = {}
    if inner is not None:
        parts = _split_top(inner, ";")
        if len(parts) > 2:
            raise ValueError(f"one ';' separates arguments from options; in {full!r}")
        arg_text = parts[0].strip()
        if arg_text:
            sides = _split_top(arg_text, "~")
            if len(sides) == 2:
                if name != "slope":
                    raise ValueError(f"'~' is only for slope; in {full!r}")
                args = [sides[0]] + _split_top(sides[1], "+")
            elif len(sides) > 2:
                raise ValueError(f"one '~' per slope; in {full!r}")
            else:
                args = _split_top(arg_text, ",")
        if len(parts) == 2:
            opts = _parse_options(parts[1], full, algebra=algebra)
    return _canonical_dict({"stat": name, "args": args, **opts})


def canonical(quantity: str | Mapping) -> str | dict:
    """The canonical form of a request, in the form it was given: text in, canonical text out;
    dict in, canonical dict out. Two requests mean the same thing exactly when their canonical
    forms are equal (``canonical("var( g )") == canonical("var(g)") == "var(g)"``)."""
    if isinstance(quantity, str):
        return format(quantity)
    return _canonical_dict(quantity)


def _canonical_dict(d: Mapping) -> dict:
    """The canonical dict form of a request given as a dict (validates it)."""
    d = dict(d)
    if "stat" not in d:
        raise ValueError(f"a request dict needs 'stat'; got {sorted(d)}")
    name = str(d.pop("stat")).strip()
    if not _NAME.match(name):
        raise ValueError(f"bad statistic or function name {name!r}")
    algebra = name in STATISTICS
    raw = d.pop("args", []) or []
    if isinstance(raw, str):
        raw = [raw]
    args = [Expr(a).text for a in raw] if algebra else [str(a).strip() for a in raw]
    if name == "slope" and len(args) < 2:
        raise ValueError("slope needs a response and at least one regressor: slope(y ~ x)")
    out: dict[str, Any] = {"stat": name, "args": args}
    keys = sorted(d, key=lambda k: (_OPTION_ORDER.index(k) if k in OPTIONS else len(OPTIONS), k))
    for k in keys:
        if algebra and k not in OPTIONS:
            raise ValueError(f"unknown option {k!r} of {name}; options are {sorted(OPTIONS)}")
        out[k] = _canonical_option(k, d[k], algebra=algebra)
    return out


def _format_value(key: str, v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v) if not (isinstance(v, float) and math.isnan(v)) else "nan"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_format_value(key, x) for x in v) + "]"
    if isinstance(v, str):
        if OPTIONS.get(key) in ("expr", "pairs", "label", "base") or _NAME.match(v) or _SAMPLE.match(v):
            return v
        return repr(v)
    raise ValueError(f"option {key!r}: cannot write {v!r} in the text form")


def format(d: Mapping | str) -> str:                     # noqa: A001 (the design's name)
    """Canonical dict form (or text) -> canonical text form."""
    d = parse(d) if isinstance(d, str) else _canonical_dict(d)
    name, args = d["stat"], d["args"]
    if name == "slope":
        arg_text = f"{args[0]} ~ " + " + ".join(
            a if _split_top(a, "+") == [a] and _split_top(a, "-") == [a] else f"({a})"
            for a in args[1:])
    else:
        arg_text = ", ".join(args)
    opts = [f"{k}={_format_value(k, v)}" for k, v in d.items() if k not in ("stat", "args")]
    if not args and not opts:
        return name
    return f"{name}({arg_text}" + (f"; {', '.join(opts)}" if opts else "") + ")"
