"""Origin letters: requests that enumerate ``u`` (and ``v``) over the parents of origin ``m`` and ``p``.

Integration design, sections 3.2 and 5.8. In psgw an allele is ``x^{(u)}_{ik}`` with ``u`` the
side it came from, ``m`` (maternal, haplotype 0) or ``p`` (paternal). A request writes the
letters in a variable's name, and the evaluator enumerates them::

    mean(mean_sites(x_u); pairs=...)                       origin           m, p
    mean(x_u[i] * x_v[j]; pairs=mates, by=site)            origin_u, origin_v      m x p
    slope(x_u[i]*x_v[j] ~ Theta_uv; pairs=full_siblings, by=site)

The letters are

- a **name token**: ``x_u`` is ``x_m`` and ``x_p``; ``x_perp_u``, ``G_u``, ``T_u``... likewise
  (the name is a template when its token ``u`` or ``v`` (or ``uv``, as in ``Theta_uv``) becomes a
  registered variable). A registered variable that declares ``origin=("u", "v")``
  (``Theta_uv``, ``IBS_uv``) is a template of itself: it reads the letters from the request.
- a **role**: ``x_m[u]`` reads the parent on side ``u`` (the mother for ``m``, the father for
  ``p``).

A request with letters is evaluated once per assignment and the rows are joined under an extra
index level (outermost after ``generation``): ``origin`` when one letter occurs, ``origin_u`` and
``origin_v`` when both do; the labels are ``"m"`` and ``"p"``. A request without letters is
untouched. `reserved_name` (module `quantities.names`) counts the templates as reserved.
"""

from __future__ import annotations

import ast
import itertools
import re

from .grammar import ORIGIN_ROLES, Expr, role_paths
from .variables import VARIABLES, Variable

__all__ = ["ORIGINS", "name_letters", "concrete_name", "lookup", "request_letters", "expand",
           "origin_levels"]

#: The two parents of origin.
ORIGINS = ("m", "p")
_LETTER_TOKENS = {"u": ("u",), "v": ("v",), "uv": ("u", "v")}


def concrete_name(name: str, assign: dict[str, str]) -> str:
    """``name`` with its letter tokens replaced (``x_u`` with ``{"u": "p"}`` is ``x_p``)."""
    out = []
    for t in name.split("_"):
        out.append("".join(assign[c] for c in _LETTER_TOKENS[t]) if t in _LETTER_TOKENS else t)
    return "_".join(out)


def name_letters(name: str) -> tuple[str, ...]:
    """The origin letters a variable name carries, in order (``()`` for an ordinary name): those a
    registered variable declares, else those of a name that is a template of registered ones."""
    v = VARIABLES.get(name)
    if v is not None:
        return v.origin
    letters: list[str] = []
    for t in name.split("_"):
        letters.extend(_LETTER_TOKENS.get(t, ()))
    letters = list(dict.fromkeys(letters))
    if letters and concrete_name(name, {c: "m" for c in letters}) in VARIABLES:
        return tuple(letters)
    return ()


def lookup(name: str) -> Variable | None:
    """The registered variable called ``name``, or the one an origin template stands for (its
    ``m`` instance); None when ``name`` is neither."""
    v = VARIABLES.get(name)
    if v is not None:
        return v
    letters = name_letters(name)
    return VARIABLES[concrete_name(name, {c: "m" for c in letters})] if letters else None


def _expr_letters(e: Expr) -> set[str]:
    out: set[str] = set()
    for r in e.refs:
        out.update(name_letters(r.name))
        for path in role_paths(r.role):
            out.update(c for c in path if c in ORIGIN_ROLES)
    return out


def request_letters(q: dict) -> tuple[str, ...]:
    """The origin letters an algebra request (canonical dict) uses, in the order ``u``, ``v``."""
    out: set[str] = set()
    for text in [*q.get("args", []), *(q[k] for k in ("where", "by") if k in q)]:
        out |= _expr_letters(Expr(text))
    return tuple(c for c in ORIGIN_ROLES if c in out)


class _Bind(ast.NodeTransformer):
    """Replace template names and origin-letter roles by their instances."""

    def __init__(self, assign: dict[str, str]) -> None:
        self.assign = assign

    def _rename(self, name: str) -> str:
        if name in VARIABLES or not name_letters(name):
            return name
        return concrete_name(name, self.assign)

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id=self._rename(node.id), ctx=node.ctx), node)

    def visit_Attribute(self, node):
        value = self.generic_visit(node).value
        return ast.copy_location(ast.Attribute(value=value, attr=self._rename(node.attr),
                                               ctx=node.ctx), node)

    def visit_Subscript(self, node):
        value = self.visit(node.value)
        sl = node.slice
        if any(isinstance(x, ast.Name) and x.id in ORIGIN_ROLES for x in ast.walk(sl)):
            sl = ast.parse(re.sub(r"\b([uv])\b", lambda m: "mother" if self.assign[m.group(1)] == "m"
                                  else "father", ast.unparse(sl)), mode="eval").body
        return ast.copy_location(ast.Subscript(value=value, slice=sl, ctx=node.ctx), node)


def bind(text: str, assign: dict[str, str]) -> str:
    """Canonical text of expression ``text`` with the letters of ``assign`` instantiated."""
    e = Expr(text)
    return ast.unparse(ast.fix_missing_locations(_Bind(assign).visit(e.tree.body)))


def origin_levels(letters: tuple[str, ...]) -> list[str]:
    """Index level names: ``origin`` for one letter, ``origin_u`` and ``origin_v`` for two."""
    return ["origin"] if len(letters) == 1 else [f"origin_{c}" for c in letters]


def expand(q: dict, letters: tuple[str, ...]):
    """Yield ``(labels, assign, q')`` for every assignment of ``letters`` over ``m`` and ``p``:
    ``labels`` the tuple of origins (the row labels), ``assign`` the letter binding (read by
    origin-aware variables through the ``_origin`` option) and ``q'`` the request with the names
    and roles instantiated."""
    for combo in itertools.product(ORIGINS, repeat=len(letters)):
        assign = dict(zip(letters, combo))
        q2 = dict(q)
        q2["args"] = [bind(a, assign) for a in q["args"]]
        for k in ("where", "by"):
            if k in q:
                q2[k] = bind(q[k], assign)
        yield combo, assign, q2
