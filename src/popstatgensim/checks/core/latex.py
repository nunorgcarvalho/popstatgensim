"""LaTeX-subset front end: a document's own LaTeX, over a symbol table, to expression trees.

Section 5.4 of ``docs/architecture/integration_design.md``. A claim quotes the document's
LaTeX; this module turns each side into an :mod:`.expr` tree. Imports only the standard
library, numpy (through :mod:`.expr`) and :mod:`.expr`.

Pipeline
--------
1. **Lex and expand macros.** The source is split into control sequences, characters and
   brace groups, and the document's macros are expanded from a :class:`MacroTable`, which is
   data (``MacroTable.from_sty`` reads ``\\newcommand`` and ``\\DeclareMathOperator`` lines of a
   ``.sty`` or preamble). The symbol templates are expanded with the same table, so ``\\VAt``
   in a template and ``V_A^{(t)}`` in the text are the same symbol. Display markup (``$``,
   ``&``, ``\\\\``, ``\\label``, ``\\begin``/``\\end``, ``\\nonumber``) is dropped, spacing
   commands are dropped, and sizing commands (``\\big``, ``\\Big``, ``\\left``, ...) are
   dropped from the delimiter they size.
2. **Atoms.** Each level of braces becomes a sequence of atoms: a base (a letter, a control
   sequence, an accented or font-styled base such as ``\\tilde{x}`` or ``\\mathbf{X}``, a
   number, a punctuation mark, or a brace group) with its subscript and superscript in either
   order. Subscripts and superscripts are compared as item lists: ``_{ik}``, ``_{i,k}`` and
   ``_{ik}`` are the same; ``_{u(i),k}`` has the items ``u(i)`` and ``k``.
3. **Symbols** (:class:`SymbolTable`). At each position the longest template that matches in
   full wins; ties go to the template with fewer placeholders (``\\VAo`` over ``\\VAt`` at
   ``t = 0``), and a remaining tie is an error. A placeholder (a letter named in the entry's
   ``indices``, with its index type) binds one item or a generation offset, and only a value
   of its type (:meth:`SymbolTable.accepts`): a placeholder letter of the same type, possibly
   primed (``k'``); ``t+1`` for a generation; a literal declared for the type (``m`` and ``p``
   for origins); digits; or, for an individual, a parent of one (``m(i)``, ``u(i)``). So
   ``x^{\\perp(u)}_{ik}`` cannot be read as ``x^{\\perp(t)}_{ik}`` with ``t = u``. A superscript
   that the template does not have is an exponent (``\\beta_k^2``), unless it is a
   parenthesized label (``\\beta_k^{(t)}``), which is then an undeclared symbol. A letter or
   control sequence no template matches is an error that names it: every leaf is a declared
   symbol.
4. **Algebra** (the grammar below), with relations splitting a chain into sides.

Grammar, as implemented
-----------------------
::

    chain    := side (REL side)* [QUALIFIER]
    side     := ["+" | "-"] term (("+" | "-") term)*
    term     := factor ((\\cdot | \\times | "*" | "/" | <juxtaposition>) factor)*
    factor   := "-" factor | primary [^exponent]
    primary  := number | symbol | "{" side "}" | "(" side ")" | "[" side "]"
              | "|" side "|" | "\\|" side "\\|"                       absolute value
              | \\frac{side}{side} | \\tfrac.. | \\dfrac..               (one-token arguments allowed)
              | \\sqrt{side} | \\sqrt[n]{side}
              | \\log factor | \\ln factor | \\log_2 factor | \\exp factor
              | \\sum_{IDX} term | \\sum_{IDX=side}^{side} term | \\sum_{IDX \\neq IDX} term
              | \\sum_{IDX,IDX} term                                   nested sums
              | \\sum_{IDX,IDX \\in \\{LIT,LIT\\}} term                 whole set of literals
              | MOMENT "[" args ["\\mid" args] "]"                     also "(" ")"; bars | \\| \\vert
    MOMENT   := \\E | \\Var | \\Cov | \\Corr, or \\mathrm{E}, \\operatorname{Var}, \\mathbb{E}, ...
    REL      := = | \\approx | \\neq | \\ne | < | > | \\le(q) | \\ge(q) | := | \\coloneqq | \\equiv

- ``\\E`` becomes the statistic ``mean``, ``\\Var`` ``var``, ``\\Cov`` ``cov``, ``\\Corr`` ``corr``;
  the conditioning (after ``\\mid``, ``|`` or ``\\|``) goes to the statistic's ``given``.
- A sum's body is the rest of its product (``\\sum_k a_k b_k + c`` is ``(sum a b) + c``); a sum
  index must be a placeholder letter of the symbol table, possibly primed. Its type (the
  ``over`` of the tree) is the type of the template slots it fills in the body (``\\beta_l``
  against ``\\beta_{k}``, a site slot, makes ``l`` a site); a letter filling slots of two types,
  or none, is an error. ``\\sum_{k=1}^{M}`` is the whole index set (null bounds) when ``M`` is
  declared with ``size_of: site``; other ranges are kept only for generation sums.
- ``\\underbrace{x}_{label}`` and ``\\overbrace{x}^{label}`` are ``x``: the label is dropped.
- ``a / b c`` is rejected as ambiguous (write ``\\frac`` or brackets); a declared symbol written
  directly against ``(`` with no space, ``f(x)``, is rejected as a probable function
  application unless a template covers it (``\\IBD(x^{(u)}_{ik}, x^{(v)}_{jk})``).
- Everything after a top-level ``\\quad`` or ``\\qquad`` is a qualifier (``\\qquad (i \\neq j)``,
  ``\\qquad \\text{for all } t``): it is returned as text, not parsed, and the caller decides
  what it means. ``\\text`` anywhere else, elisions (``\\cdots``), set notation (``\\in``,
  except in a sum over every literal of an index type, ``\\sum_{u \\in \\{m,p\\}}``), a
  top-level ``\\perp`` (``A \\perp B``, an independence statement), transposes and matrices
  are errors that say so. A ``\\perp`` inside a superscript (``x^{\\perp(u)}_{ik}``, ``g^\\perp_i``) is
  part of the symbol's name, never an independence operator or a power: the symbol must be
  declared in the table, else it is ``undeclared-symbol``.

Nothing here guesses: what is outside the subset raises :class:`LatexError` with a reason, so a
side either parses to the tree its LaTeX means or is reported (and can then be given in the
plain text form, the design's escape hatch).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

from .expr import (INDEX_TYPES, ExprError, Node, Num, Op, Stat, Sum, Sym, add, children, div, mul, neg,
                   power)

__all__ = [
    "LatexError", "MacroTable", "SymbolTable", "Chain", "SideResult", "parse_latex",
    "parse_chain", "parse_sides", "split_chain",
    "RELATIONS", "MOMENTS",
]


class LatexError(ExprError):
    """A LaTeX fragment is outside the supported subset; ``reason`` is a short category."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# ------------------------------------------------------------------------------------------
# Tokens and macros
# ------------------------------------------------------------------------------------------

@dataclass
class Tok:
    kind: str                 # "cs" (control sequence), "ch" (character), "{" or "}"
    text: str
    space: bool = False       # whitespace or a spacing command came before it
    sized: bool = False       # a sizing command (\big, \left, ...) came before it


def lex(src: str) -> list[Tok]:
    """Split LaTeX source into tokens; comments are removed, whitespace is recorded."""
    toks: list[Tok] = []
    i, n, space = 0, len(src), False
    while i < n:
        c = src[i]
        if c == "%":
            j = src.find("\n", i)
            i = n if j < 0 else j + 1
            space = True
            continue
        if c.isspace():
            space = True
            i += 1
            continue
        if c == "\\":
            if i + 1 >= n:
                raise LatexError("syntax", "a lone backslash at the end")
            if src[i + 1].isalpha():
                j = i + 1
                while j < n and src[j].isalpha():
                    j += 1
                name = src[i:j]
                i = j
            else:
                name = src[i:i + 2]
                i += 2
            toks.append(Tok("cs", name, space))
        elif c in "{}":
            toks.append(Tok(c, c, space))
            i += 1
        else:
            toks.append(Tok("ch", c, space))
            i += 1
        space = False
    return toks


@dataclass
class Macro:
    name: str
    nargs: int
    body: list[Tok]
    default: list[Tok] | None = None     # default of an optional first argument


_DEF = re.compile(r"\\(?:re)?newcommand\*?|\\providecommand\*?|\\DeclareMathOperator\*?")


def _brace_span(text: str, i: int) -> tuple[str, int]:
    """The contents of the brace group opening at ``text[i]`` and the index after it."""
    if i >= len(text) or text[i] != "{":
        raise LatexError("syntax", f"expected '{{' at {i}")
    depth, j = 0, i
    while j < len(text):
        if text[j] == "\\":
            j += 2
            continue
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j], j + 1
        j += 1
    raise LatexError("syntax", "unbalanced braces in a macro definition")


class MacroTable:
    """The document's macros, as data: name -> (number of arguments, body)."""

    def __init__(self, macros: Mapping[str, str | tuple[int, str]] | None = None):
        self.macros: dict[str, Macro] = {}
        for name, value in (macros or {}).items():
            nargs, body = (0, value) if isinstance(value, str) else value
            self.define(name, nargs, body)

    def define(self, name: str, nargs: int, body: str, default: str | None = None) -> None:
        if not name.startswith("\\"):
            name = "\\" + name
        self.macros[name] = Macro(name, nargs, lex(body),
                                  None if default is None else lex(default))

    def __contains__(self, name: str) -> bool:
        return name in self.macros

    def __len__(self) -> int:
        return len(self.macros)

    @classmethod
    def from_sty(cls, text: str) -> "MacroTable":
        """Read ``\\newcommand``, ``\\renewcommand``, ``\\providecommand`` and
        ``\\DeclareMathOperator`` definitions; other lines are ignored."""
        table = cls()
        text = "\n".join(line.split("%")[0] if not re.search(r"\\%", line) else line
                         for line in text.splitlines())
        for m in _DEF.finditer(text):
            i = m.end()
            while i < len(text) and text[i].isspace():
                i += 1
            if i < len(text) and text[i] == "{":
                name, i = _brace_span(text, i)
                name = name.strip()
            else:
                nm = re.match(r"\\[A-Za-z]+", text[i:])
                if not nm:
                    continue
                name, i = nm.group(), i + nm.end()
            nargs, default = 0, None
            om = re.match(r"\s*\[(\d)\]", text[i:])
            if om:
                nargs, i = int(om.group(1)), i + om.end()
                dm = re.match(r"\s*\[([^\]]*)\]", text[i:])
                if dm:
                    default, i = dm.group(1), i + dm.end()
            while i < len(text) and text[i].isspace():
                i += 1
            if i >= len(text) or text[i] != "{":
                continue
            body, i = _brace_span(text, i)
            if m.group().startswith("\\DeclareMathOperator"):
                body = "\\operatorname{" + body + "}"
            try:
                table.define(name, nargs, body, default)
            except LatexError:
                continue
        return table

    def expand(self, toks: Sequence[Tok], limit: int = 20_000) -> list[Tok]:
        """Expand every macro of the table, recursively."""
        out: list[Tok] = []
        stack = list(reversed(toks))
        count = 0
        while stack:
            t = stack.pop()
            if t.kind != "cs" or t.text not in self.macros:
                out.append(t)
                continue
            count += 1
            if count > limit:
                raise LatexError("syntax", "macro expansion does not terminate")
            m = self.macros[t.text]
            args: list[list[Tok]] = []
            for k in range(m.nargs):
                if k == 0 and m.default is not None:
                    if stack and stack[-1].kind == "ch" and stack[-1].text == "[":
                        stack.pop()
                        arg = []
                        while stack and not (stack[-1].kind == "ch" and stack[-1].text == "]"):
                            arg.append(stack.pop())
                        if not stack:
                            raise LatexError("syntax", f"unterminated optional argument of {m.name}")
                        stack.pop()
                        args.append(arg)
                    else:
                        args.append(list(m.default))
                    continue
                args.append(_read_arg(stack, m.name))
            body = _substitute(m.body, args, m.name)
            if body:
                body[0] = Tok(body[0].kind, body[0].text, t.space or body[0].space,
                              t.sized or body[0].sized)
            stack.extend(reversed(body))
        return out


def _read_arg(stack: list[Tok], name: str) -> list[Tok]:
    if not stack:
        raise LatexError("syntax", f"missing argument of {name}")
    t = stack.pop()
    if t.kind != "{":
        return [t]
    arg, depth = [], 1
    while stack:
        u = stack.pop()
        if u.kind == "{":
            depth += 1
        elif u.kind == "}":
            depth -= 1
            if depth == 0:
                return arg
        arg.append(u)
    raise LatexError("syntax", f"unbalanced braces in the argument of {name}")


def _substitute(body: list[Tok], args: list[list[Tok]], name: str) -> list[Tok]:
    out: list[Tok] = []
    i = 0
    while i < len(body):
        t = body[i]
        if t.kind == "ch" and t.text == "#" and i + 1 < len(body) and body[i + 1].text.isdigit():
            k = int(body[i + 1].text) - 1
            if not 0 <= k < len(args):
                raise LatexError("syntax", f"{name} uses #{k + 1} but takes {len(args)} argument(s)")
            out.extend(Tok(a.kind, a.text, a.space, a.sized) for a in args[k])
            i += 2
            continue
        out.append(Tok(t.kind, t.text, t.space, t.sized))
        i += 1
    return out


# ------------------------------------------------------------------------------------------
# Normalization and groups
# ------------------------------------------------------------------------------------------

SPACING = {"\\,", "\\;", "\\:", "\\!", "\\ ", "\\>", "\\enspace", "\\thinspace", "\\medspace",
           "\\thickspace", "\\negthinspace", "\\negmedspace", "\\negthickspace"}
SIZING = {"\\left", "\\right", "\\middle", "\\big", "\\Big", "\\bigg", "\\Bigg",
          "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr",
          "\\bigm", "\\Bigm", "\\biggm", "\\Biggm"}
DROP = {"\\nonumber", "\\notag", "\\displaystyle", "\\textstyle", "\\limits", "\\nolimits"}
DROP_WITH_ARG = {"\\label", "\\tag", "\\hspace", "\\vspace", "\\phantom", "\\hphantom",
                 "\\vphantom"}
DISPLAY_ENVS = {"aligned", "align", "align*", "alignat", "alignat*", "equation", "equation*",
                "split", "gather", "gather*", "gathered", "subequations", "multline",
                "multline*", "displaymath", "math"}


def _skip_group(toks: Sequence[Tok], i: int) -> tuple[str, int]:
    """Skip the brace group at ``toks[i]`` (if any); return its text and the index after it."""
    if i >= len(toks) or toks[i].kind != "{":
        return "", i
    depth, j, text = 0, i, []
    while j < len(toks):
        depth += {"{": 1, "}": -1}.get(toks[j].kind, 0)
        if j > i and depth > 0:
            text.append(toks[j].text)
        j += 1
        if depth == 0:
            break
    return "".join(text), j


def normalize(toks: Sequence[Tok]) -> list[Tok]:
    """Drop display markup and spacing; fold sizing commands into the next token.

    Display markup: ``$``, ``&``, ``\\\\`` (with its optional ``[4pt]``), ``\\label``,
    ``\\nonumber``, and ``\\begin``/``\\end`` of display environments (``aligned``,
    ``equation``, ...). Other environments (``cases``, matrices) are errors. A ``\\quad`` at the
    start of a display line is indentation and is dropped.
    """
    out: list[Tok] = []
    space = sized = False
    line_start = True
    i = 0
    while i < len(toks):
        t = toks[i]
        i += 1
        if t.kind == "ch" and t.text in "$&":
            line_start = True
            continue
        if t.kind == "ch" and t.text == "~":
            space = True
            continue
        if t.kind == "cs":
            if t.text in SPACING:
                space = True
                continue
            if t.text in DROP:
                continue
            if t.text == "\\\\":
                line_start = True
                if i < len(toks) and toks[i].kind == "ch" and toks[i].text == "[":
                    while i < len(toks) and not (toks[i].kind == "ch" and toks[i].text == "]"):
                        i += 1
                    i += 1
                continue
            if t.text in ("\\quad", "\\qquad") and line_start:
                continue
            if t.text in ("\\begin", "\\end"):
                name, i = _skip_group(toks, i)
                if name not in DISPLAY_ENVS:
                    raise LatexError("unsupported", f"the environment {name or '?'} "
                                     f"({t.text}{{{name}}})")
                line_start = True
                continue
            if t.text in DROP_WITH_ARG:
                if i < len(toks) and toks[i].kind == "ch" and toks[i].text == "*":
                    i += 1
                _, i = _skip_group(toks, i)
                continue
            if t.text in SIZING:
                sized = True
                if i < len(toks) and toks[i].kind == "ch" and toks[i].text == ".":
                    i += 1               # \\left. and \\right. are invisible
                    sized = False
                continue
        out.append(Tok(t.kind, t.text, t.space or space, t.sized or sized))
        space = sized = False
        line_start = False
    return out


@dataclass
class Group:
    items: list            # list[Tok | Group]
    space: bool = False


def group(toks: Sequence[Tok]) -> list:
    """Nest tokens by braces."""
    stack: list[list] = [[]]
    spaces: list[bool] = []
    for t in toks:
        if t.kind == "{":
            stack.append([])
            spaces.append(t.space)
        elif t.kind == "}":
            if len(stack) == 1:
                raise LatexError("syntax", "unbalanced '}'")
            items = stack.pop()
            stack[-1].append(Group(items, spaces.pop()))
        else:
            stack[-1].append(t)
    if len(stack) != 1:
        raise LatexError("syntax", "unbalanced '{'")
    return stack[0]


def canon(items: Sequence, spaces: bool = False) -> str:
    """A canonical text of a token list (for keys and messages); ``spaces`` keeps the
    source's spacing, for text shown to a reader."""
    parts: list[str] = []
    for k, it in enumerate(items):
        if spaces and k and it.space:
            parts.append(" ")
        if isinstance(it, Group):
            parts.append("{" + canon(it.items, spaces) + "}")
        else:
            parts.append(it.text)
            nxt = items[k + 1] if k + 1 < len(items) else None
            if (it.kind == "cs" and it.text[1:].isalpha() and isinstance(nxt, Tok)
                    and nxt.kind == "ch" and nxt.text.isalpha() and not (spaces and nxt.space)):
                parts.append(" ")
    return "".join(parts)


def tokens_of(src: str, macros: MacroTable | None) -> list:
    toks = lex(src)
    if macros is not None:
        toks = macros.expand(toks)
    return group(normalize(toks))


# ------------------------------------------------------------------------------------------
# Atoms
# ------------------------------------------------------------------------------------------

ACCENTS = {"\\tilde", "\\hat", "\\widehat", "\\widetilde", "\\bar", "\\overline", "\\mathring",
           "\\dot", "\\ddot", "\\vec", "\\check", "\\breve", "\\mathbf", "\\mathcal", "\\mathrm",
           "\\mathbb", "\\mathsf", "\\mathit", "\\mathfrak", "\\boldsymbol", "\\pmb", "\\bm",
           "\\overleftrightarrow", "\\overrightarrow", "\\overleftarrow", "\\operatorname",
           "\\underline"}
TEXT = {"\\text", "\\textrm", "\\textit", "\\textbf", "\\mbox", "\\emph", "\\textup"}
CMDS = {"\\frac", "\\tfrac", "\\dfrac", "\\sqrt", "\\sum", "\\log", "\\ln", "\\exp"}
MOMENTS = {"E": "mean", "Var": "var", "Cov": "cov", "Corr": "corr"}
_MOMENT_KEYS = {f"\\{k}" for k in MOMENTS} | {
    f"{font}{{{k}}}" for k in MOMENTS for font in ("\\mathrm", "\\operatorname", "\\mathbb")}
RELATIONS = {"=": "=", "\\approx": "≈", "\\neq": "!=", "\\ne": "!=", "<": "<", ">": ">",
             "\\le": "<=", "\\leq": "<=", "\\ge": ">=", "\\geq": ">=", ":=": ":=",
             "\\coloneqq": ":=", "\\equiv": "≡"}
PUNCT_CS = {"\\cdot", "\\times", "\\mid", "\\|", "\\vert", "\\Vert", "\\{", "\\}", "\\langle",
            "\\rangle", "\\lbrack", "\\rbrack", "\\quad", "\\qquad"} | set(RELATIONS)
UNSUPPORTED = {
    "\\cdots": "an elision (\\cdots) stands for omitted terms",
    "\\ldots": "an elision (\\ldots) stands for omitted terms",
    "\\dots": "an elision (\\dots) stands for omitted terms",
    "\\vdots": "an elision", "\\ddots": "an elision",
    "\\in": "set membership (\\in) is not part of the subset",
    "\\notin": "set membership is not part of the subset",
    "\\subset": "set relations are not part of the subset",
    "\\perp": "an independence statement (\\perp) is not an expression",
    "\\intercal": "transposes (matrices) are not part of the subset",
    "\\top": "transposes (matrices) are not part of the subset",
    "\\infty": "infinity is not a number the subset evaluates",
    "\\propto": "proportionality is not a checkable relation",
    "\\sim": "'distributed as' is not part of the subset",
    "\\to": "limits and maps are not part of the subset",
    "\\prod": "products over an index are not part of the subset",
    "\\int": "integrals are not part of the subset",
    "\\max": "max is not part of the subset", "\\min": "min is not part of the subset",
}
OPEN = {"(": ")", "[": "]", "\\{": "\\}", "\\langle": "\\rangle", "\\lbrack": "\\rbrack"}
CLOSE = {v: k for k, v in OPEN.items()}
BARS = {"|", "\\|", "\\vert", "\\Vert"}
COND = {"\\mid"} | BARS


@dataclass
class Atom:
    kind: str                       # sym, num, punct, cmd, moment, group, text
    key: str                        # canonical base
    sub: list | None = None         # raw items of the subscript
    sup: list | None = None         # raw items of the superscript
    args: list = field(default_factory=list)    # \frac, \sqrt arguments (raw item lists)
    opt: list | None = None         # \sqrt[n]
    items: list | None = None       # brace group contents
    value: float | int | None = None
    space: bool = False
    sized: bool = False
    annotated: bool = False         # \underbrace / \overbrace: the script is a label

    def text(self) -> str:
        s = self.key
        if self.sub is not None:
            s += "_{" + canon(self.sub) + "}"
        if self.sup is not None:
            s += "^{" + canon(self.sup) + "}"
        return s


def _take_arg(items: list, i: int, what: str) -> tuple[list, int]:
    """One macro-style argument at ``items[i]``: a brace group's items or a single token."""
    if i >= len(items):
        raise LatexError("syntax", f"missing argument of {what}")
    it = items[i]
    if isinstance(it, Group):
        return it.items, i + 1
    if it.kind == "cs" and it.text in ACCENTS:      # \tilde\beta, \sqrt\tfrac..., keep the pair
        arg, j = _take_arg(items, i + 1, it.text)
        return [it, Group(arg)], j
    return [it], i + 1


def atomize(items: Sequence) -> list[Atom]:
    """The atoms of one brace level."""
    out: list[Atom] = []
    i, n = 0, len(items)
    while i < n:
        it = items[i]
        sp = it.space if isinstance(it, (Tok, Group)) else False
        sz = it.sized if isinstance(it, Tok) else False
        if isinstance(it, Group):
            atom = Atom("group", "{" + canon(it.items) + "}", items=it.items, space=sp)
            i += 1
        elif it.kind == "ch" and (it.text.isdigit() or (it.text == "." and i + 1 < n
                                  and isinstance(items[i + 1], Tok) and items[i + 1].text.isdigit())):
            j = i
            digits = ""
            while j < n and isinstance(items[j], Tok) and items[j].kind == "ch" and (
                    items[j].text.isdigit() or (items[j].text == "." and "." not in digits
                                                and j + 1 < n and isinstance(items[j + 1], Tok)
                                                and items[j + 1].text.isdigit())):
                if j > i and items[j].space:
                    break
                digits += items[j].text
                j += 1
            value: float | int = float(digits) if "." in digits else int(digits)
            atom = Atom("num", digits, value=value, space=sp)
            i = j
        elif it.kind == "ch" and it.text.isalpha():
            atom = Atom("sym", it.text, space=sp, sized=sz)
            i += 1
        elif it.kind == "ch":
            if it.text in "^_":
                raise LatexError("syntax", f"'{it.text}' with nothing before it")
            if it.text == ":" and i + 1 < n and isinstance(items[i + 1], Tok) and items[i + 1].text == "=":
                atom = Atom("punct", ":=", space=sp)
                i += 2
            else:
                atom = Atom("punct", it.text, space=sp, sized=sz)
                i += 1
        else:                                   # control sequence
            name = it.text
            i += 1
            if name in ("\\underbrace", "\\overbrace"):
                arg, i = _take_arg(items, i, name)
                atom = Atom("group", "{" + canon(arg) + "}", items=arg, space=sp, annotated=True)
            elif name in TEXT:
                arg, i = _take_arg(items, i, name)
                atom = Atom("text", f"{name}{{{canon(arg)}}}", space=sp)
            elif name in ACCENTS:
                arg, i = _take_arg(items, i, name)
                key = f"{name}{{{canon(arg)}}}"
                atom = Atom("moment" if key in _MOMENT_KEYS else "sym", key, space=sp)
            elif name in _MOMENT_KEYS:
                atom = Atom("moment", name, space=sp)
            elif name in CMDS:
                atom = Atom("cmd", name, space=sp)
                if name in ("\\frac", "\\tfrac", "\\dfrac"):
                    a, i = _take_arg(items, i, name)
                    b, i = _take_arg(items, i, name)
                    atom.args = [a, b]
                elif name == "\\sqrt":
                    if i < n and isinstance(items[i], Tok) and items[i].text == "[":
                        j = i + 1
                        while j < n and not (isinstance(items[j], Tok) and items[j].text == "]"):
                            j += 1
                        if j >= n:
                            raise LatexError("syntax", "unterminated \\sqrt[...]")
                        atom.opt = list(items[i + 1:j])
                        i = j + 1
                    a, i = _take_arg(items, i, name)
                    atom.args = [a]
            elif name in PUNCT_CS:
                atom = Atom("punct", name, space=sp, sized=sz)
            elif name in UNSUPPORTED:
                raise LatexError("unsupported", f"{UNSUPPORTED[name]} ({name})")
            elif len(name) == 2 and not name[1].isalpha():
                raise LatexError("unsupported", f"the control symbol {name}")
            else:
                atom = Atom("sym", name, space=sp, sized=sz)
        # primes and scripts
        while i < n and isinstance(items[i], Tok) and items[i].kind == "ch" and items[i].text == "'":
            atom.key += "'"
            i += 1
        while i < n and isinstance(items[i], Tok) and items[i].kind == "ch" and items[i].text in "^_":
            which = items[i].text
            arg, i = _take_arg(items, i + 1, which)
            if which == "_":
                if atom.sub is not None:
                    raise LatexError("syntax", f"double subscript on {atom.text()}")
                atom.sub = arg
            else:
                if atom.sup is not None:
                    raise LatexError("syntax", f"double superscript on {atom.text()}")
                atom.sup = arg
        if atom.annotated:
            atom.sub = atom.sup = None
        out.append(atom)
    return out


def script_items(raw: Sequence | None) -> list[str]:
    """The items of a subscript or superscript: ``{u(i),k}`` -> ``['u(i)', 'k']``."""
    if raw is None:
        return []
    flat: list = []

    def flatten(xs: Sequence) -> None:
        k = 0
        while k < len(xs):
            x = xs[k]
            if isinstance(x, Group):
                flatten(x.items)
            elif x.kind == "cs" and x.text in ACCENTS and k + 1 < len(xs):
                arg, k2 = _take_arg(list(xs), k + 1, x.text)
                flat.append(Tok("ch", f"{x.text}{{{canon(arg)}}}"))
                k = k2
                continue
            else:
                flat.append(x)
            k += 1
    flatten(raw)
    out: list[str] = []
    i = 0
    while i < len(flat):
        t = flat[i]
        if t.text == ",":
            i += 1
            continue
        if t.kind == "ch" and t.text.isalpha():
            s = t.text
            i += 1
            while i < len(flat) and flat[i].text == "'":
                s += "'"
                i += 1
            if i < len(flat) and flat[i].text == "(" and not flat[i].space:
                depth, j = 0, i
                while j < len(flat):
                    depth += {"(": 1, ")": -1}.get(flat[j].text, 0)
                    j += 1
                    if depth == 0:
                        break
                s += "".join(x.text for x in flat[i:j])
                i = j
            out.append(s)
        elif t.kind == "ch" and t.text.isdigit():
            s = ""
            while i < len(flat) and flat[i].kind == "ch" and flat[i].text.isdigit():
                s += flat[i].text
                i += 1
            out.append(s)
        else:
            out.append(t.text)
            i += 1
    return out


_BINDABLE = re.compile(r"^(?:[A-Za-z]'*(?:\(.*\))?|\d+)$")


# ------------------------------------------------------------------------------------------
# Symbol table
# ------------------------------------------------------------------------------------------

@dataclass
class _Template:
    id: str
    tex: str
    atoms: list[Atom]
    placeholders: tuple[str, ...]
    entry: Mapping[str, Any]
    types: Mapping[str, str]


@dataclass
class SymItem:
    """A matched symbol in the atom stream."""
    node: Sym
    exponent: list | None
    text: str
    last: Atom


class SymbolTable:
    """Symbol templates in the document's LaTeX, matched in full against a side.

    ``entries`` are mappings with ``tex`` (a template, or a list of alternative templates),
    ``id`` (the tree's symbol name) and optional ``indices`` (placeholder letter -> index
    type). Other keys (tool bindings) are kept on the entry and ignored here.
    """

    def __init__(self, entries: Iterable[Mapping[str, Any]], macros: MacroTable | None = None,
                 literals: Mapping[str, Iterable[str]] | None = None):
        self.macros = macros
        self.templates: list[_Template] = []
        self.by_key: dict[str, list[_Template]] = {}
        self.index_letters: set[str] = set()
        self.letters_by_type: dict[str, set[str]] = {}
        self.literals = {k: set(v) for k, v in (literals or {}).items()}
        self.entries: dict[str, Mapping[str, Any]] = {}
        self.slot_types: dict[str, dict[str, str]] = {}
        for kind in self.literals:
            if kind not in INDEX_TYPES:
                raise LatexError("symbol-table", f"literals: unknown index type {kind!r}")
        for entry in entries:
            if "tex" not in entry or "id" not in entry:
                raise LatexError("symbol-table", f"an entry needs 'tex' and 'id': {dict(entry)}")
            indices = dict(entry.get("indices") or {})
            slots = self.slot_types.setdefault(entry["id"], {})
            for letter, kind in indices.items():
                if not re.fullmatch(r"[A-Za-z]", letter):
                    raise LatexError("symbol-table",
                                     f"{entry['id']}: placeholder {letter!r} is not one letter")
                if kind not in INDEX_TYPES:
                    raise LatexError("symbol-table", f"{entry['id']}: index type {kind!r} of "
                                     f"{letter} is not one of {INDEX_TYPES}")
                if slots.setdefault(letter, kind) != kind:
                    raise LatexError("symbol-table", f"{entry['id']}: placeholder {letter} is a "
                                     f"{slots[letter]} in one template and a {kind} in another")
                self.letters_by_type.setdefault(kind, set()).add(letter)
            self.index_letters.update(indices)
            self.entries.setdefault(entry["id"], entry)
            texs = entry["tex"] if isinstance(entry["tex"], (list, tuple)) else [entry["tex"]]
            for tex in texs:
                atoms = atomize(tokens_of(tex, macros))
                if not atoms:
                    raise LatexError("symbol-table", f"{entry['id']}: empty template {tex!r}")
                t = _Template(entry["id"], tex, atoms, tuple(indices), entry, indices)
                self.templates.append(t)
                self.by_key.setdefault(atoms[0].key, []).append(t)

    @classmethod
    def from_entries(cls, entries: Iterable[Mapping[str, Any]],
                     macros: MacroTable | None = None,
                     literals: Mapping[str, Iterable[str]] | None = None) -> "SymbolTable":
        return cls(entries, macros, literals)

    def accepts(self, kind: str | None, value: str) -> bool:
        """Whether a placeholder of index type ``kind`` may be bound to ``value``.

        Accepted: a placeholder letter of the same type (primes allowed: ``k'``); for a
        generation, that letter with an integer offset (``t+1``); a literal declared for the
        type (``literals={"origin": ["m", "p"]}``); for a site, any single letter (slot-typed: its
        meaning is the slot's type); for an individual, any single letter that is not a placeholder
        letter of another type (whether it is bound is the compiler's check); digits for
        sites, generations and individuals; and, for an individual, a parent of one (``m(i)``, ``u(i)``: an origin
        letter or literal applied to an individual letter, or to a parent of one: ``m(p(i))``).
        """
        if kind is None:
            return True
        if value.isdigit():
            return kind in ("site", "generation", "individual")
        m = re.fullmatch(r"([A-Za-z])('*)(?:([+-])(\d+))?", value)
        if m:
            letter, primes, sign, _ = m.groups()
            if sign and kind != "generation":
                return False
            if letter in self.letters_by_type.get(kind, ()):
                return True
            if kind == "site" and not sign:
                # A letter in a site slot is a site, whatever it means elsewhere (design 5.8: a
                # letter's meaning is the type of the slot it fills; `\sum_j 2 p_j q_j` with `j` an
                # individual letter of other templates): the compiler checks that it is bound and that
                # its binding is a site.
                return True
            if kind == "individual" and not sign:
                # Any other single letter may name an individual (a relative the claim declares in
                # `individuals`, or an index `for` binds): whether it is bound is the compiler's
                # check (design 5.8, "letters are bound, never implied"), so that the error says so.
                return not any(letter in ls for k, ls in self.letters_by_type.items() if k != kind)
            return not primes and not sign and letter in self.literals.get(kind, ())
        m = re.fullmatch(r"([A-Za-z])\((.+)\)", value)
        if m and kind == "individual":
            # a parent of an individual, nesting allowed (m(p(i)), a paternal grandmother)
            f, arg = m.groups()
            if not (f in self.letters_by_type.get("origin", ())
                    or f in self.literals.get("origin", ())):
                return False
            if re.fullmatch(r"[A-Za-z]'*", arg):
                return arg.rstrip("'") in self.letters_by_type.get("individual", ())
            return self.accepts(kind, arg)
        return False

    # -- matching
    def match(self, atoms: list[Atom], pos: int) -> tuple[SymItem, int] | None:
        """The symbol that starts at ``atoms[pos]``, and the position after it."""
        best: list[tuple[tuple, _Template, dict, list | None, int]] = []
        for t in self.by_key.get(atoms[pos].key, ()):
            m = self._match_template(t, atoms, pos)
            if m is None:
                continue
            binds, exponent = m
            n = len(t.atoms)
            rank = (-n, exponent is not None, len(t.placeholders))
            best.append((rank, t, binds, exponent, pos + n))
        if not best:
            return None
        best.sort(key=lambda b: b[0])
        top = [b for b in best if b[0] == best[0][0]]
        ids = {b[1].id for b in top}
        if len(ids) > 1:
            text = "".join(a.text() for a in atoms[pos:top[0][4]])
            raise LatexError("ambiguous", f"{text} matches the templates of "
                             + ", ".join(sorted(ids)))
        _, t, binds, exponent, end = top[0]
        node = Sym(t.id, tuple((p, binds[p]) for p in t.placeholders if p in binds))
        text = "".join(a.text() for a in atoms[pos:end])
        return SymItem(node, exponent, text, atoms[end - 1]), end

    def _match_template(self, t: _Template, atoms: list[Atom], pos: int):
        if pos + len(t.atoms) > len(atoms):
            return None
        ph = dict(t.types)

        def rec(k: int, binds: dict) -> Iterator[tuple[dict, list | None]]:
            if k == len(t.atoms):
                yield binds, None
                return
            ta, a = t.atoms[k], atoms[pos + k]
            if ta.kind != a.kind or ta.key != a.key:
                return
            if ta.kind == "cmd" and (ta.key != "\\sum" or ta.args or a.args):
                return                    # a command matches only as a sum of a whole-term template
            last = k == len(t.atoms) - 1
            for b1 in _match_items(script_items(ta.sub) if ta.sub is not None else None,
                                   script_items(a.sub) if a.sub is not None else None, ph, binds,
                                   self.accepts):
                if ta.sup is None and a.sup is not None:
                    if last and a.kind == "sym" and _is_exponent(a.sup):
                        for b2, _ in rec(k + 1, b1):
                            yield b2, a.sup
                    continue
                for b2 in _match_items(script_items(ta.sup) if ta.sup is not None else None,
                                       script_items(a.sup) if a.sup is not None else None, ph, b1,
                                       self.accepts):
                    yield from rec(k + 1, b2)

        full = None
        for binds, exponent in rec(0, {}):
            if exponent is None:
                return binds, None
            if full is None:
                full = (binds, exponent)
        return full


def has_perp_script(raw: Sequence | None) -> bool:
    """Whether a superscript contains ``\\perp`` (``^\\perp``, ``^{\\perp}``, ``^{\\perp(u)}``)."""
    return raw is not None and "\\perp" in script_items(raw)


def _is_exponent(raw: Sequence) -> bool:
    """A superscript is read as a power unless it is a parenthesized label (``^{(t)}``,
    ``^{(u)}``), which in the document's notation is part of a symbol's name, or contains
    ``\\perp`` (user rule: a ``\\perp`` inside a superscript names a residual, ``x^{\\perp(u)}_{ik}``,
    and is never a power or an independence statement)."""
    if has_perp_script(raw):
        return False
    items = script_items(raw)
    return not (len(items) >= 2 and items[0] == "(" and items[-1] == ")")


def _match_items(t: list[str] | None, a: list[str] | None, ph: Mapping[str, str],
                 binds: dict, accepts) -> Iterator[dict]:
    if t is None or a is None:
        if t is None and a is None:
            yield binds
        return

    def rec(ti: int, ai: int, b: dict) -> Iterator[dict]:
        if ti == len(t):
            if ai == len(a):
                yield b
            return
        item = t[ti]
        if item in ph:
            for n in range(1, len(a) - ai + 1):
                chunk = a[ai:ai + n]
                if n == 1 and not _BINDABLE.match(chunk[0]):
                    break
                if n > 1 and not (any(c in ("+", "-") for c in chunk)
                                  and all(_BINDABLE.match(c) or c in ("+", "-") for c in chunk)):
                    continue
                value = "".join(chunk)
                if item in b and b[item] != value:
                    continue
                if not accepts(ph[item], value):
                    continue
                yield from rec(ti + 1, ai + n, {**b, item: value})
        elif ai < len(a) and a[ai] == item:
            yield from rec(ti + 1, ai + 1, b)

    yield from rec(0, 0, binds)


# ------------------------------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------------------------------

def _is(item: Any, *keys: str) -> bool:
    return isinstance(item, Atom) and item.kind == "punct" and item.key in keys


class _Parser:
    def __init__(self, items: list, table: SymbolTable, depth: int = 0):
        self.items = items
        self.table = table
        self.i = 0
        self.depth = depth
        if depth > 100:
            raise LatexError("syntax", "nested too deeply")

    # -- construction from raw items
    @classmethod
    def of(cls, raw: Sequence, table: SymbolTable, depth: int) -> "_Parser":
        return cls(resolve_symbols(atomize(raw), table), table, depth)

    def sub(self, raw: Sequence) -> Node:
        p = _Parser.of(raw, self.table, self.depth + 1)
        return p.whole()

    def slice(self, a: int, b: int) -> Node:
        p = _Parser(self.items[a:b], self.table, self.depth + 1)
        return p.whole()

    # -- helpers
    @property
    def cur(self) -> Any:
        return self.items[self.i] if self.i < len(self.items) else None

    def describe(self, item: Any) -> str:
        if item is None:
            return "the end"
        if isinstance(item, SymItem):
            return item.text
        return item.text()

    def whole(self) -> Node:
        if not self.items:
            raise LatexError("syntax", "an empty expression")
        node = self.side()
        if self.cur is not None:
            item = self.cur
            if isinstance(item, Atom) and item.kind == "punct" and item.key in RELATIONS:
                raise LatexError("unsupported", f"a relation ({item.key}) inside brackets")
            raise LatexError("syntax", f"unexpected {self.describe(item)}")
        return node

    def find_close(self, start: int) -> int:
        """Index of the delimiter closing the one at ``start``."""
        stack = [OPEN[self.items[start].key]]
        k = start + 1
        while k < len(self.items):
            it = self.items[k]
            if isinstance(it, Atom) and it.kind == "punct":
                if it.key in OPEN:
                    stack.append(OPEN[it.key])
                elif it.key in CLOSE:
                    if it.key != stack[-1]:
                        raise LatexError("syntax", f"mismatched delimiters: expected "
                                         f"{stack[-1]}, found {it.key}")
                    stack.pop()
                    if not stack:
                        return k
            k += 1
        raise LatexError("syntax", f"unclosed {self.items[start].key}")

    def find_bar(self, start: int, key: str) -> int:
        k = start + 1
        depth = 0
        while k < len(self.items):
            it = self.items[k]
            if isinstance(it, Atom) and it.kind == "punct":
                if it.key in OPEN:
                    depth += 1
                elif it.key in CLOSE:
                    depth -= 1
                elif it.key == key and depth == 0:
                    return k
            k += 1
        raise LatexError("syntax", f"unclosed {key}")

    # -- grammar
    def side(self) -> Node:
        sign = None
        if _is(self.cur, "+", "-"):
            sign = self.cur.key
            self.i += 1
        first = self.term()
        terms = [_negate(first) if sign == "-" else first]
        while _is(self.cur, "+", "-"):
            op = self.cur.key
            self.i += 1
            t = self.term()
            terms.append(_negate(t) if op == "-" else t)
        return add(*terms)

    def starts_factor(self) -> bool:
        it = self.cur
        if isinstance(it, SymItem):
            return True
        if not isinstance(it, Atom):
            return False
        if it.kind in ("num", "group", "cmd", "moment", "sym", "text"):
            return True
        return it.kind == "punct" and (it.key in OPEN or it.key in BARS)

    def term(self) -> Node:
        node = self.factor()
        after_div = False
        while True:
            if _is(self.cur, "\\cdot", "\\times", "*"):
                self.i += 1
                node = mul(node, self.factor())
                after_div = False
            elif _is(self.cur, "/"):
                self.i += 1
                node = div(node, self.factor())
                after_div = True
            elif self.starts_factor():
                if after_div:
                    raise LatexError("ambiguous", "a factor juxtaposed after '/' "
                                     f"({self.describe(self.cur)}); write \\frac or brackets")
                node = mul(node, self.factor())
            else:
                return node

    def factor(self) -> Node:
        if _is(self.cur, "-"):
            self.i += 1
            return _negate(self.factor())
        node, carrier = self.primary()
        if carrier is not None:
            if isinstance(carrier, SymItem):
                if carrier.exponent is not None:
                    node = power(node, self.sub(carrier.exponent))
            else:
                if carrier.sub is not None:
                    raise LatexError("unsupported", f"a subscript on {carrier.text()}")
                if carrier.sup is not None:
                    node = power(node, self.sub(carrier.sup))
        return node

    def primary(self) -> tuple[Node, Any]:
        it = self.cur
        if it is None:
            raise LatexError("syntax", "an operand is missing at the end")
        if isinstance(it, SymItem):
            self.i += 1
            nxt = self.cur
            if (_is(nxt, "(") and not nxt.space and not nxt.sized):
                raise LatexError("ambiguous", f"{it.text}(...) looks like a function application; "
                                 "declare the application as a template or leave a space "
                                 "before '(' to mean multiplication")
            return it.node, it
        if it.kind == "sym":
            raise LatexError("undeclared-symbol", f"{it.text()} is not in the symbol table")
        if it.kind == "text":
            raise LatexError("unsupported", f"prose ({it.key}) inside a side")
        if it.kind == "num":
            self.i += 1
            return Num(it.value), it
        if it.kind == "group":
            self.i += 1
            return self.sub(it.items), it
        if it.kind == "punct" and it.key in OPEN:
            end = self.find_close(self.i)
            node = self.slice(self.i + 1, end)
            self.i = end + 1
            return node, self.items[end]
        if it.kind == "punct" and it.key in BARS:
            end = self.find_bar(self.i, it.key)
            node = self.slice(self.i + 1, end)
            self.i = end + 1
            return Op("abs", (node,)), self.items[end]
        if it.kind == "cmd":
            return self.command(it), None
        if it.kind == "moment":
            return self.moment(it)
        raise LatexError("syntax", f"unexpected {self.describe(it)}")

    def command(self, it: Atom) -> Node:
        self.i += 1
        name = it.key
        if name in ("\\frac", "\\tfrac", "\\dfrac"):
            if it.sub is not None or it.sup is not None:
                raise LatexError("unsupported", f"scripts on {name}")
            return div(self.sub(it.args[0]), self.sub(it.args[1]))
        if name == "\\sqrt":
            if it.sub is not None or it.sup is not None:
                raise LatexError("unsupported", "scripts on \\sqrt")
            arg = self.sub(it.args[0])
            if it.opt is None:
                return Op("sqrt", (arg,))
            return power(arg, div(Num(1), self.sub(it.opt)))
        if name in ("\\log", "\\ln", "\\exp"):
            if it.sup is not None:
                raise LatexError("unsupported", f"a superscript on {name}")
            if name == "\\log" and it.sub is not None:
                base = script_items(it.sub)
                if base != ["2"]:
                    raise LatexError("unsupported", f"logarithm base {canon(it.sub)}")
                op = "log2"
            elif it.sub is not None:
                raise LatexError("unsupported", f"a subscript on {name}")
            else:
                op = {"\\log": "log", "\\ln": "log", "\\exp": "exp"}[name]
            if not self.starts_factor():
                raise LatexError("syntax", f"{name} without an argument")
            return Op(op, (self.factor(),))
        if name == "\\sum":
            return self.summation(it)
        raise LatexError("unsupported", name)

    def summation(self, it: Atom) -> Node:
        if it.sub is None:
            raise LatexError("unsupported", "a sum without an index (\\sum with no subscript)")
        flat = raw = list(it.sub)
        members = None
        for k, x in enumerate(flat):
            if isinstance(x, Tok) and x.kind == "cs" and x.text == "\\in":
                flat, members = flat[:k], self.index_set(flat[k + 1:], canon(raw))
                break
        # split the subscript at '=' or \neq
        cut, kind = None, None
        for k, x in enumerate(flat):
            if isinstance(x, Tok) and x.kind == "ch" and x.text == "=":
                cut, kind = k, "="
                break
            if isinstance(x, Tok) and x.kind == "cs" and x.text in ("\\neq", "\\ne"):
                cut, kind = k, "!="
                break
            if isinstance(x, Tok) and x.kind == "cs" and x.text in UNSUPPORTED:
                what = ("a sum over a set" if x.text == "\\in"
                        else f"{UNSUPPORTED[x.text]} in a sum's index")
                raise LatexError("unsupported", f"{what} ({canon(raw)})")
        head = script_items(flat if cut is None else flat[:cut])
        for idx in head:
            if not re.fullmatch(r"[A-Za-z]'*", idx) or idx.rstrip("'") not in self.table.index_letters:
                raise LatexError("unsupported", f"sum index {idx!r} in \\sum_{{{canon(raw)}}} is "
                                 "not a declared index letter")
        if not head:
            raise LatexError("syntax", f"no index in \\sum_{{{canon(raw)}}}")
        lower = excluding = None
        if kind == "=":
            if len(head) != 1:
                raise LatexError("unsupported", f"bounds on several indices in \\sum_{{{canon(raw)}}}")
            lower = self.sub(flat[cut + 1:])
        elif kind == "!=":
            other = script_items(flat[cut + 1:])
            if len(head) != 1 or len(other) != 1 or not re.fullmatch(r"[A-Za-z]'*", other[0]):
                raise LatexError("unsupported", f"\\sum_{{{canon(raw)}}}")
            excluding = other[0]
        upper = None
        if it.sup is not None:
            if len(head) != 1:
                raise LatexError("unsupported", "an upper bound on several indices")
            upper = self.sub(it.sup)
        if not self.starts_factor() and not _is(self.cur, "-"):
            raise LatexError("syntax", f"\\sum_{{{canon(raw)}}} without a body")
        body = self.term()
        if members is not None:
            # \sum_{u,v \in \{m,p\}}: whole-set sums over the type of the set's literals (a
            # whole-set sum over origins is written out over m and p by its readers)
            if cut is not None or upper is not None:
                raise LatexError("unsupported", f"bounds on a sum over a set (\\sum_{{{canon(raw)}}})")
            for idx in reversed(head):
                found = self.index_type(body, idx, required=False)
                if found is not None and found != members:
                    raise LatexError("syntax", f"\\sum_{{{canon(raw)}}}: {idx} fills {found} "
                                     f"slots but the set holds {members} literals")
                body = Sum(idx, body, over=members)
            return body
        for idx in reversed(head[1:]):
            body = Sum(idx, body, over=self.index_type(body, idx))
        over = self.index_type(body, head[0])
        if excluding is not None:
            if excluding == head[0]:
                raise LatexError("syntax", f"\\sum_{{{canon(raw)}}} excludes its own index")
            other = self.index_type(body, excluding, required=False)
            if other is not None and over is not None and other != over:
                raise LatexError("syntax", f"\\sum_{{{canon(raw)}}}: {head[0]} is a {over} "
                                 f"index but {excluding} is a {other} index")
        lower, upper = self.normalize_bounds(lower, upper, over, canon(raw))
        return Sum(head[0], body, lower, upper, excluding, over)

    def index_set(self, items: list, raw: str) -> str:
        """The index type of the set after ``\\in`` in a sum's subscript: it must list every
        literal of one index type (``\\{m,p\\}``, the origins), so the sum is over the whole
        set. Returns that type."""
        values = script_items(items)
        if len(values) < 3 or values[0] != "\\{" or values[-1] != "\\}":
            raise LatexError("unsupported", f"a sum over a set that is not a list of index "
                             f"literals (\\sum_{{{raw}}})")
        values = values[1:-1]
        for kind, literals in self.table.literals.items():
            if set(values) == set(literals) and len(values) == len(literals):
                return kind
        raise LatexError("unsupported", f"a sum over a set that is not every literal of one "
                         f"index type (\\sum_{{{raw}}}; partial sets are not read)")

    def index_type(self, body: Node, letter: str, required: bool = True) -> str | None:
        """The index type of the template slots ``letter`` occupies in ``body``."""
        types: set[str] = set()
        for sym in _free_syms(body, letter):
            slots = self.table.slot_types.get(sym.name, {})
            for placeholder, value in sym.indices:
                if letter not in re.findall(r"[A-Za-z]'*", value):
                    continue
                kind = slots.get(placeholder)
                if value != letter and not (kind == "generation"
                                            and re.fullmatch(re.escape(letter) + r"[+-]\d+", value)):
                    raise LatexError("unsupported", f"the summed index {letter} appears inside "
                                     f"the index expression {value!r} of {sym.name}; only a "
                                     f"generation offset (t+1) is allowed")
                if kind is not None:
                    types.add(kind)
        if len(types) > 1:
            raise LatexError("syntax", f"the index {letter} fills slots of different types "
                             f"({', '.join(sorted(types))})")
        if not types:
            if required:
                raise LatexError("unsupported", f"the summed index {letter} does not occur in "
                                 "the sum's body, so its index type is unknown")
            return None
        return types.pop()

    def normalize_bounds(self, lower: Node | None, upper: Node | None, over: str | None,
                         raw: str) -> tuple[Node | None, Node | None]:
        """``\\sum_{k=1}^{M}`` over a whole index set becomes null bounds; generation sums
        keep theirs; any other range is an error."""
        if over == "generation" or (lower is None and upper is None):
            return lower, upper
        size = None
        if isinstance(upper, Sym) and not upper.indices:
            size = (self.table.entries.get(upper.name) or {}).get("size_of")
        if lower == Num(1) and size == over:
            return None, None
        raise LatexError("unsupported", f"\\sum_{{{raw}}}: a partial range over a {over} index "
                         "(only the whole set, 1 to a symbol declared with size_of: "
                         f"{over}, or a generation range)")

    def moment(self, it: Atom) -> tuple[Node, Any]:
        stat_name = MOMENTS[re.search(r"([A-Za-z]+)\}?$", it.key).group(1)]
        if it.sub is not None or it.sup is not None:
            raise LatexError("unsupported", f"scripts on {it.key}")
        self.i += 1
        if not (_is(self.cur, "[", "(")):
            raise LatexError("syntax", f"{it.key} must be followed by [ or (")
        start = self.i
        end = self.find_close(start)
        # split at the top-level conditioning bar, then at commas
        parts: list[list[int]] = [[start + 1]]
        bar_at = None
        depth = 0
        k = start + 1
        while k < end:
            x = self.items[k]
            if isinstance(x, Atom) and x.kind == "punct":
                if x.key in OPEN:
                    depth += 1
                elif x.key in CLOSE:
                    depth -= 1
                elif depth == 0 and x.key in COND:
                    if bar_at is not None:
                        raise LatexError("unsupported", f"two conditioning bars in {it.key}[...]")
                    bar_at = k
                elif depth == 0 and x.key in RELATIONS:
                    raise LatexError("unsupported", f"a relation inside {it.key}[...]")
            k += 1
        main_end = end if bar_at is None else bar_at
        args = self.split_commas(start + 1, main_end)
        given = [] if bar_at is None else self.split_commas(bar_at + 1, end)
        arity = 2 if stat_name in ("cov", "corr") else 1
        if len(args) != arity:
            raise LatexError("syntax", f"{it.key} takes {arity} argument(s), got {len(args)}")
        self.i = end + 1
        return Stat(stat_name, tuple(args), (), tuple(given)), self.items[end]

    def split_commas(self, a: int, b: int) -> list[Node]:
        out: list[Node] = []
        depth = 0
        s = a
        for k in range(a, b):
            x = self.items[k]
            if isinstance(x, Atom) and x.kind == "punct":
                if x.key in OPEN:
                    depth += 1
                elif x.key in CLOSE:
                    depth -= 1
                elif x.key == "," and depth == 0:
                    out.append(self.slice(s, k))
                    s = k + 1
        out.append(self.slice(s, b))
        return out


def _free_syms(node: Node, letter: str) -> Iterator[Sym]:
    """The symbols of ``node``, not descending into sums that rebind ``letter``."""
    if isinstance(node, Sym):
        yield node
        return
    if isinstance(node, Sum) and node.index == letter:
        return
    for child in children(node):
        yield from _free_syms(child, letter)


def _negate(node: Node) -> Node:
    if isinstance(node, Num):
        return Num(-node.value)
    return neg(node)


def resolve_symbols(atoms: list[Atom], table: SymbolTable) -> list:
    """Replace every run of atoms that a template matches by a :class:`SymItem`."""
    out: list = []
    pos = 0
    while pos < len(atoms):
        m = table.match(atoms, pos)
        if m is not None:
            item, pos = m
            out.append(item)
        else:
            out.append(atoms[pos])
            pos += 1
    return out


# ------------------------------------------------------------------------------------------
# Public entry points
# ------------------------------------------------------------------------------------------

@dataclass
class Chain:
    """A parsed chain ``a = b ≈ c``: its sides, the relations between them, and a qualifier."""
    sides: list[Node]
    relations: list[str]
    qualifier: str | None = None


def _split_qualifier(items: list) -> tuple[list, str | None]:
    for k, it in enumerate(items):
        if isinstance(it, Tok) and it.kind == "cs" and it.text in ("\\quad", "\\qquad"):
            head, tail = items[:k], items[k + 1:]
            while tail and isinstance(tail[0], Tok) and tail[0].kind == "cs" and \
                    tail[0].text in ("\\quad", "\\qquad"):
                tail = tail[1:]
            return head, (canon(tail, spaces=True).strip() or None)
    return items, None


def _strip_trailing_punct(items: list) -> list:
    while items and isinstance(items[-1], Tok) and items[-1].kind == "ch" and items[-1].text in ".,;":
        items = items[:-1]
    return items


_TOK_OPEN = {"(", "[", "\\{", "\\langle", "\\lbrack"}
_TOK_CLOSE = {")", "]", "\\}", "\\rangle", "\\rbrack"}


def split_chain(src: str, table: SymbolTable) -> tuple[list[list], list[str], str | None]:
    """Split a chain at its top-level relations, before atoms are built, so that a side
    outside the subset does not stop the others from parsing."""
    items = tokens_of(src, table.macros)
    items, qualifier = _split_qualifier(_strip_trailing_punct(items))
    items = _strip_trailing_punct(items)
    sides: list[list] = [[]]
    relations: list[str] = []
    depth = 0
    k = 0
    while k < len(items):
        x = items[k]
        if isinstance(x, Tok):
            if x.text in _TOK_OPEN:
                depth += 1
            elif x.text in _TOK_CLOSE:
                depth -= 1
            elif depth == 0:
                rel = None
                if x.kind == "ch" and x.text == ":" and k + 1 < len(items) and \
                        isinstance(items[k + 1], Tok) and items[k + 1].text == "=":
                    rel, k = ":=", k + 1
                elif x.text in RELATIONS and x.kind in ("ch", "cs"):
                    rel = RELATIONS[x.text]
                if rel is not None:
                    relations.append(rel)
                    sides.append([])
                    k += 1
                    continue
        sides[-1].append(x)
        k += 1
    return sides, relations, qualifier


def _parse_side(items: list, table: SymbolTable, number: int) -> Node:
    if not items:
        raise LatexError("syntax", f"side {number} is empty")
    return _Parser.of(items, table, 0).whole()


@dataclass
class SideResult:
    """One side of a chain: its LaTeX, and its tree or the error that stopped it."""
    tex: str
    tree: Node | None
    error: LatexError | None


def parse_sides(src: str, table: SymbolTable) -> tuple[list[SideResult], list[str], str | None]:
    """Parse every side of a chain independently; failures are reported per side."""
    sides, relations, qualifier = split_chain(src, table)
    out = []
    for number, items in enumerate(sides, 1):
        try:
            out.append(SideResult(canon(items, True), _parse_side(items, table, number), None))
        except LatexError as err:
            out.append(SideResult(canon(items, True), None, err))
    return out, relations, qualifier


def parse_chain(src: str, table: SymbolTable) -> Chain:
    """Parse ``lhs REL rhs [REL ...]`` into its sides; a lone expression is a one-side chain.
    The first side outside the subset raises :class:`LatexError`."""
    sides, relations, qualifier = split_chain(src, table)
    trees = [_parse_side(items, table, number) for number, items in enumerate(sides, 1)]
    return Chain(trees, relations, qualifier)


def parse_latex(src: str, table: SymbolTable) -> Node:
    """Parse one side (an expression with no top-level relation)."""
    chain = parse_chain(src, table)
    if chain.relations:
        raise LatexError("syntax", f"expected one side, found the relations {chain.relations}")
    if chain.qualifier is not None:
        raise LatexError("syntax", f"expected one side, found the qualifier {chain.qualifier!r}")
    return chain.sides[0]
