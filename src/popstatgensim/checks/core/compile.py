"""Translation files plus the ``.tex`` in, a sync report and the compiled plan out.

Integration design sections 5.3 to 5.7. This module reads no files and imports only the standard
library and its siblings (:mod:`.texdoc`, :mod:`.latex`, :mod:`.expr`, :mod:`.plan`): the
translation arrives as already-loaded plain data (:class:`Translation`), and the four things
that need the rest of psgs arrive as **functions passed in**:

``complete(sheet) -> complete spec``
    completes a simulation scenario's study sheet (``popstatgensim.study.complete``);
``structural(predicate, spec) -> {"verdict", "because"}``
    evaluates a structural predicate on a complete spec (``popstatgensim.checks.predicates``);
``path_model(predicate, spec) -> {"verdict", "because"}``
    the same for a path-model spec;
``lower(plan, claim, spec)``
    the engine's claim lowering (``popstatgensim.checks.lowering.lower_claim``, design 5.8), which
    raises a refusal with a ``verdict``; optional.

The thin layer that reads the YAML files and wires those four is
:mod:`popstatgensim.checks.translation`; nothing under ``checks/core`` imports it.

The translation (:class:`Translation`)
--------------------------------------
Plain data, one key per file of section 5.1::

    document:    {tex, macros?, conventions?, tolerance?, relation_sets?}
    symbols:     [entry, ...]  or  {symbols: [...], literals: {origin: [m, p], individual: [m, p, o]}}
    assumptions: [entry, ...]
    claims:      [entry, ...]  or  {claims: [...], definitions: [label | {label, reason}, ...]}
    scenarios:   {name: scenario}

*Symbol entries* (section 5.2) have ``tex`` (a template, or a list of alternatives), ``id``,
``indices`` (letter to index type) and the bindings ``psgs``, ``pathmgr`` and ``spec``, ``on``,
and ``size_of: <index type>`` for a symbol that is the size of an index set (``M: size_of
site``, so ``\\sum_{k=1}^{M}`` is the whole set of sites). The ``literals`` block names the
letters that stand for a fixed value of an index type (the origins ``m`` and ``p``) and is
passed to ``SymbolTable(literals=...)``; an ``individual`` list there no longer licenses a letter
(design 5.8: an individual letter is bound by ``for``, declared in the claim's ``individuals`` or
an accessor). ``centered: true`` says the document's definitions make the symbol mean zero (``x``,
``g``, ``e``, ``y``); ``on: {generation: t}`` (an integer, or the claim's generation letter with
an offset ``t``, ``t+1``, ``t-1``) says where it is measured. Documentary keys: ``kind``
(free text) and ``ref`` (inventory ids), copied into the plan for the report's table of notation.
``status: todo`` with a ``reason`` marks a symbol that cannot be evaluated yet (the engine reports
a claim using it ``not_run``; the coverage counts it). ``define`` is the document's LaTeX
(``'\\frac{V_A}{V_Y}'``) or ``{expr: 'rho_y / V_Y'}`` over symbol ids: the compiler substitutes
its tree wherever the symbol occurs in a claim or a derived check (the placeholders of the
symbol's template replaced by what the occurrence binds them to; the defined symbol's own ``on``
is not used, the symbols inside carry theirs); a cycle is an error, and a symbol has bindings or
``define``, not both. A tool binding may be a definition for that tool alone: ``pathmgr: {define:
'...'}`` (the document's LaTeX or ``{expr: ...}``) while ``psgs`` keeps its own binding. The plan
records it as ``{"define": {"tree", "source"}}``, the tree over symbol ids with the global
definitions substituted, and a reader applies it with ``Plan.substitute_for(tool, tree)``. The
plan has one entry per id: ``tex`` lists the templates of every entry of the id, and one letter
has one index type across them.

*Assumption entries* (section 5.5) are anchored by ``box: <id>`` (kind, id and statement come
from the document), or by ``implicit: <id>`` with an anchor of ``quote``/``label``/``section``
(optionally ``near``), or by ``id`` with such an anchor. Fields: ``kind``, ``statement``,
``status`` (``active``, ``todo``, ``skip``) with ``reason``, ``ends`` (one of ``revoked_at``,
``until`` with an anchor, ``replaced_by`` with an id), ``conditional_ends`` (``when`` on the
conventions, ``ends``, which may be ``never``), ``partial_ends`` (a list of ``{revoked_at |
until: <anchor>, pairs: [relation or relation-set, ...], when?: {convention: value}}``: the
assumption stays in force but no longer for pairs of those relations; see :mod:`.plan`),
``provisional`` (a reason: the entry stands only until the user rules or writes more),
``decided_by`` (``structural`` or ``measured``: which evidence decides the status; ``structural``
when the entry has a ``structural`` or ``path_model`` check, else ``measured``), ``scope_as_of``, ``justifies``, ``expect``, and ``checks`` with ``structural`` (a predicate over
a simulation spec, or a list of clauses ``{pairs: all | [relations], predicate: ...}``),
``path_model`` (the same over a path model; a predicate may be the string ``assumed``),
``equilibrium: true`` (the entry declares equilibrium: the no-trend checks of a scenario's equilibrium
window, design 4.5, are its derived checks, so its status follows them), ``derived`` and ``sensitivity`` (passed through; the ``{expr: ...}`` sides of a derived check are
parsed to trees). A partial end is refused unless a derived check is indexed by relation
(``pairs=<set>`` in an expression, or a ``pairs`` key on the check) and the checks together cover
every relation the partial ends name. A clause is dropped at a position when its pairs lie
entirely inside that position's ``except_pairs``.

*Claim entries* (section 5.4) are anchored by ``label`` (the display), ``quote`` (a fragment,
optionally ``near`` a label), ``box`` or ``section``. ``lhs`` and ``rhs`` are the document's LaTeX
(a string) or ``{expr: <quantity text>}``; ``latex`` instead gives a whole chain ``a = b`` (with
``sides: [i, j]`` choosing two sides of a longer chain); ``relation``, ``for`` (index letters to
what they range over: ``generations``, ``sites``, ``individuals``, ``origins``, a relation set
of ``relation_sets`` for a single letter, a relation for a pair ``(i, j)``), ``scenarios``,
``rests_on``, ``methods``, ``kind`` (``quantitative`` or ``qualitative``), ``tolerance``,
``options`` (and the shortcuts ``aggregate``, ``mode``, ``where``, ``also``, ``given``,
``replicates``, ``replicate_level``, ``individuals``, ``on``, ``on_symbol``), ``regressor``, ``status``,
``reason``, ``scope_as_of``, ``id``. The keys of design 5.8, all kept in the plan's ``options``:
``replicate_level`` (``traits``, ``founders`` or ``population``, the default) says the outermost
moments average over effect or founder redraws: the compiler then refuses an ensemble ``\\Var`` or
``\\Cov`` of unit-level arguments that are not ``centered``, and a regressor (the unit-level factors of
the side without the operator, or a conditional claim's ``regressor``) that a symbol with a ``psgs``
binding makes depend on what is redrawn (effect sizes and what is built on them at level ``traits``,
the alleles and what is built on them at ``founders``); the scenarios the claim runs in must give a
``replicates`` count for the level (``replicates: {population: 3, traits: 100}``). ``individuals:
{m: 'm(i)', p: 'p(i)'}`` declares relatives of the unit (an accessor, an origin letter or the
literals ``m``, ``p``, applied to a ``for`` letter of an individual or an earlier relative).
A claim over pairs or individuals passes its ``where``, ``members`` and ``base_generation`` options (and ``symmetrize``,
``n_pairs``, ``depth``, ``seed_key``) to every request of its lowering, as the quantity API's index options (text of
the quantity API, e.g. ``where: 'max_mrcas_violated + unrelated_mates_violated == 0'``).
``on: {generation: 't+1'}`` and ``on_symbol: {V_A: {generation: t}}`` (symbol ids) say where leaves
are measured; the generation letter is one ``for`` binds to generations. The precedence, ``on_symbol``,
the symbol's ``on``, the claim's ``on``, is :func:`.plan.resolve_on`. A claim with ``status: skip``
and a ``reason`` is kept in the plan with no sides and is not parsed: it is the form for a
derivation line whose only content is the linearity of an expectation (name, in the reason, the
lines before and after that carry the checkable content).
A conditional claim (a left side ``E[a | b]``) is judged by regressing ``a`` on the unit-level
factors of its right side, which the engine's lowering decides (design 5.8: one implementation;
compile stores nothing the engine would recompute). An entry's own ``regressor:`` (the document's
LaTeX or ``{expr: ...}``) is the stated escape: it is bound here, written to
``options.regressor`` and honored by the lowering. A predicted-zero check (one side the number 0, in a claim or in a
derived check) takes ``tolerance.zero.abs`` directly only when the other side is a ``corr`` or a
``fraction`` (or a function named in ``dimensionless``); any other gives ``tolerance: {of: <expr>}``,
the scale the band is measured in; compile refuses one with neither.

*Scenarios* are as in section 4.5. A path-model scenario may be a template over a relation:
``pedigree: {relation: $R}`` with a claim's ``for: {R: <relation set>}`` (or, for a claim about
pairs, ``for: {'(i, j)': <relation set>}``) becomes one concrete scenario per relation, named
``<template>@<relation>``; each relation's instance of the claim is evaluated on its own scenario.

The sync report (:func:`sync`)
------------------------------
Seven findings of section 5.3, as ``Finding.kind`` (three more follow a changing document, below):

1. ``stale_anchor``: an anchor that is missing or ambiguous in the document (error);
2. ``untranslated_box``: a box with no entry (warning);
3. ``unclassified_display``: a labeled display or float that is neither a claim, nor a
   definition, nor skipped, nor inside a box that has an entry, nor in a do-not-edit block
   (warning);
4. ``changed_equation``: a claim's quoted LaTeX no longer occurs in its anchored display, after
   removing whitespace, spacing commands, alignment marks and sizing commands (error);
5. ``unknown_symbol``: a symbol of a claim that the table does not have (error);
6. ``missing_rests_on``: an ``\\assumptionid`` cited in the text leading into a claim, after the
   previous display, heading or box, and absent from its ``rests_on`` (a suggestion);
7. ``do_not_edit``: an entry anchored inside a do-not-edit block, treated as not in force (a note).

Following a document that changes (:mod:`.synclock`): ``changed_statement`` (a box, or a display
listed as a definition, whose normalized text differs from the committed ``sync.lock``: a warning
until the lock is accepted again), ``reordered`` (an anchored item moved relative to the others
since the lock: a note) and ``possible_scope_event`` (a sentence citing an assumption id next to
"revoke", "replace", "no longer", "break" or "relax" that no ``ends`` or ``partial_ends`` anchors
to: a note; it needs no lock). The first two need the lock, which only ``check sync --accept``
writes. After a large revision, ``untranslated_box``, ``unclassified_display``, ``stale_anchor``,
``changed_equation``, ``changed_statement`` and ``possible_scope_event`` together are the work list.

Three further errors are reported because the plan could not be compiled with them:
``unparsable_equation`` (a side outside the LaTeX subset, or an index that breaks the binding
rules of section 5.7), ``bad_entry`` (a malformed entry: an unknown key, a missing field, a
reference to an unknown assumption or scenario, a failing ``complete``) and, when ``lower`` is
passed, ``unlowerable_claim`` (an active quantitative claim that psgs runs and its lowering
refuses with ``error``, with the lowering's message: sides that mix a unit-level expression with
a population quantity, a pedigree-constant regressor in one relation, ...).

The compiled plan (:func:`compile_plan`)
----------------------------------------
Compilation refuses to proceed while the report has an error. Then: simulation scenarios are
completed profile by profile; relation templates are expanded; every claim side becomes an
expression tree with the sum nodes checked against the binding rules of section 5.7 and their
``over`` filled in; and every assumption item gets ``"structural": {scenario: {"verdict",
"because"}}`` for every scenario of every kind: ``structural`` predicates on simulation
scenarios, ``path_model`` predicates (or ``assumed``) on path models, ``not_evaluated`` where the
assumption has no predicate for that kind. The result is :meth:`Plan.to_dict` (the JSON reference
is in :mod:`.plan`) with these additions to ``document``: ``tex``, ``digest``, ``commit``,
``coverage`` (how much of the document is translated), ``sync`` (counts of findings), ``notes`` (what
``document.yaml`` says about items, for the report to print: ``{item id: text}``) and
``scenario_templates`` (template to expanded names); and, among ``items``, one
``{"kind": "definition", ...}`` item per listed definition (readers of the plan ignore them).
"""

from __future__ import annotations

import copy
import itertools
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import expr as ex
from .expr import ExprError, Node
from .latex import LatexError, MacroTable, SymbolTable, parse_sides
from .plan import (CLAIM_METHODS, REPLICATE_LEVELS, is_equilibrium, parse_generation, DEFAULT_TOLERANCE, RELATIONS, STATUSES, STRUCTURAL_VERDICTS, Anchor, Assumption,
                   Claim, ConditionalEnd, End, Plan, Scenario, Symbol)
from .records import jsonable
from .synclock import LockedAnchor, anchor_key, build_lock, digest_of, moved_items, ordered_keys
from .texdoc import (ANCHOR_KINDS, AnchorError, Finding, Located, SyncReport, TexDoc, TexError,
                     normalize_space, parse_anchor, squash_contains)

__all__ = [
    "CompileError", "Translation", "Analysis", "analyze", "sync", "compile_plan", "bind_tree",
    "expand_templates", "RELATION_SETS_TYPES", "lock_anchors", "make_lock",
]

#: What a single letter of a claim's ``for`` may range over, besides a named relation set.
RELATION_SETS_TYPES = {"generations": "generation", "sites": "site", "individuals": "individual",
                       "origins": "origin"}

_ASSUMPTION_KEYS = {"box", "implicit", "id", "label", "quote", "near", "section", "kind", "statement",
                    "status", "reason", "ends", "conditional_ends", "scope_as_of", "justifies",
                    "checks", "expect", "note", "provisional", "partial_ends", "decided_by"}
_OPTION_KEYS = ("aggregate", "mode", "where", "also", "given", "replicates", "replicate_level",
                "individuals", "on", "on_symbol")
_CLAIM_KEYS = {"regressor", "label", "quote", "near", "box", "section", "id", "relation", "lhs", "rhs", "latex",
               "sides", "for", "scenarios", "rests_on", "methods", "kind", "tolerance", "options",
               "status", "reason", "scope_as_of", "note", "statement"} | set(_OPTION_KEYS)
_SYMBOL_KEYS = {"tex", "id", "indices", "psgs", "pathmgr", "spec", "on", "size_of", "note", "comment",
                "kind", "ref", "status", "reason", "define", "centered"}
_SYMBOL_STATUSES = ("active", "todo")
_BINDING_KEYS = ("psgs", "pathmgr", "spec")
_END_KEYS = ("revoked_at", "until", "replaced_by")
_PARTIAL_KEYS = ("revoked_at", "until")
_PLAIN_ANCHOR_KEYS = ("label", "quote", "section", "box")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*'*")


class CompileError(ValueError):
    """The translation cannot be compiled; ``report`` lists every problem found."""

    def __init__(self, message: str, report: SyncReport | None = None):
        super().__init__(message)
        self.report = report


# ------------------------------------------------------------------------------------------
# The translation as data
# ------------------------------------------------------------------------------------------

@dataclass
class Translation:
    """The translation files as plain data (see the module docstring)."""

    document: dict[str, Any] = field(default_factory=dict)
    symbols: list[dict[str, Any]] = field(default_factory=list)
    literals: dict[str, list[str]] = field(default_factory=dict)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    definitions: list[dict[str, Any]] = field(default_factory=list)
    scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)
    macros: str = ""

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Translation":
        """Accept the file contents under the keys ``document``, ``symbols``, ``assumptions``,
        ``claims``, ``scenarios`` and an optional ``macros`` (the text of the ``.sty``)."""
        extra = set(d) - {"document", "symbols", "assumptions", "claims", "scenarios", "macros"}
        if extra:
            raise CompileError(f"unknown translation section(s) {sorted(extra)}")
        doc = dict(d.get("document") or {})
        syms = d.get("symbols") or []
        literals: dict[str, list[str]] = {}
        if isinstance(syms, Mapping):
            literals = {k: list(v) for k, v in (syms.get("literals") or {}).items()}
            syms = syms.get("symbols") or []
        entries = []
        for e in syms:                       # a bare list may carry the literals as an entry
            if isinstance(e, Mapping) and set(e) == {"literals"}:
                literals.update({k: list(v) for k, v in e["literals"].items()})
            else:
                entries.append(dict(e))
        claims = d.get("claims") or []
        definitions: list[Any] = []
        if isinstance(claims, Mapping):
            definitions = list(claims.get("definitions") or [])
            claims = claims.get("claims") or []
        defs = [dict(x) if isinstance(x, Mapping) else {"label": str(x)} for x in definitions]
        macros = d.get("macros") or ""
        if isinstance(macros, (list, tuple)):
            macros = "\n".join(macros)
        return cls(doc, entries, literals, [dict(a) for a in d.get("assumptions") or []],
                   [dict(c) for c in claims], defs, {k: dict(v) for k, v in (d.get("scenarios") or {}).items()},
                   macros)

    @property
    def conventions(self) -> dict[str, Any]:
        return dict(self.document.get("conventions") or {})

    @property
    def relation_sets(self) -> dict[str, Any]:
        return {k: list(v) for k, v in (self.document.get("relation_sets") or {}).items()}


# ------------------------------------------------------------------------------------------
# Index binding (design 5.7, rules 1 to 7)
# ------------------------------------------------------------------------------------------

def bind_tree(tree: Node, free: Mapping[str, str | None], literals: Iterable[str] | Mapping[str, Iterable[str]],
              slot_types: Mapping[str, Mapping[str, str]]) -> tuple[Node, list[str]]:
    """Check an expression tree against the index-binding rules and fill in every sum's ``over``.

    ``free`` maps the letters of the claim's ``for`` to their index type (or ``None`` when it is
    not known); ``literals`` are the letters that stand for fixed values, either a map from index type to
    letters (a letter is then a fixed value only in a slot of that type: the origin literals ``m`` and
    ``p`` are not individuals) or a flat collection (a fixed value in any slot); ``slot_types`` maps a
    symbol id to ``{placeholder: index type}`` (``SymbolTable.slot_types``). Returns the tree
    with ``over`` written on every sum, and the list of rule violations (empty when the tree is
    well formed). The rules, in the order of section 5.7: an index value equal to a sum's index
    is bound by the nearest enclosing sum (1); a value is a variable only if bound or a key of
    ``for``, a literal otherwise, and a single letter that is none of these is an error (2);
    no shadowing (3); ``excluding`` is free in the sum with the same type (4); a bound letter in
    an index expression is an identifier token, with only a generation offset allowed for a sum
    index (5); ``over`` is the type of the slot the letter fills (6); bounds are null together
    except on generation sums, which have both or neither (7).
    """
    errors: list[str] = []
    lits: Any = {k: set(v) for k, v in literals.items()} if isinstance(literals, Mapping) else set(literals)
    out = _bind(tree, {}, dict(free), lits, slot_types, errors)
    return out, errors


_TOKEN_OR_ACCESSOR = re.compile(r"([A-Za-z][A-Za-z0-9_]*'*)(\()?")


def _value_tokens(value: str) -> list[str]:
    """The index letters (and role words) of an index value; an accessor's name (``m`` in ``m(i)``)
    is not one."""
    return [tok for tok, call in _TOKEN_OR_ACCESSOR.findall(value) if not call]


def _bind(node: Node, bound: dict[str, str | None], free: dict[str, str | None],
          literals: set[str], slots: Mapping[str, Mapping[str, str]], errors: list[str]) -> Node:
    def rec(n: Node, b: dict[str, str | None] = bound) -> Node:
        return _bind(n, b, free, literals, slots, errors)

    if isinstance(node, ex.Sym):
        _check_sym(node, bound, free, literals, slots, errors)
        return node
    if isinstance(node, ex.Op):
        return replace(node, args=tuple(rec(a) for a in node.args))
    if isinstance(node, ex.Stat):
        return replace(node, args=tuple(rec(a) for a in node.args),
                       given=tuple(rec(a) for a in node.given))
    if isinstance(node, ex.Call):
        return replace(node, args=tuple(rec(a) for a in node.args))
    if isinstance(node, ex.Sum):
        idx = node.index
        if idx in bound:
            errors.append(f"the sum over {idx} is nested in another sum over {idx} (shadowing)")
        if idx in free:
            errors.append(f"the sum index {idx} is also a letter of `for`")
        over = _infer_over(node.body, idx, slots, errors)
        if node.over is not None and over is not None and node.over != over:
            errors.append(f"the sum over {idx} is declared a {node.over} sum, but {idx} fills "
                          f"{over} slots")
        over = node.over or over
        if over is None:
            errors.append(f"the index type of the sum over {idx} cannot be determined")
        if node.excluding is not None:
            ex_letter = node.excluding
            if ex_letter not in bound and ex_letter not in free:
                errors.append(f"the sum over {idx} excludes {ex_letter}, which is neither bound "
                              "outside the sum nor a letter of `for`")
            else:
                other = bound[ex_letter] if ex_letter in bound else free[ex_letter]
                if other is not None and over is not None and other != over:
                    errors.append(f"the sum over {idx} ({over}) excludes {ex_letter}, a {other} "
                                  "index")
        if over not in (None, "generation") and (node.lower is not None or node.upper is not None):
            errors.append(f"the sum over {idx} is a {over} sum and has bounds; only generation sums "
                          "have bounds (null bounds mean the whole set)")
        if over == "generation" and (node.lower is None) != (node.upper is None):
            errors.append(f"the sum over the generation index {idx} has one bound; give both or none")
        inner = {**bound, idx: over}
        return replace(node, over=over, body=rec(node.body, inner),
                       lower=None if node.lower is None else rec(node.lower),
                       upper=None if node.upper is None else rec(node.upper))
    return node


def _is_literal(tok: str, slot_type: str | None, literals) -> bool:
    if isinstance(literals, Mapping):
        return tok in literals.get(slot_type, ())
    return tok in literals


def _check_sym(node: ex.Sym, bound, free, literals, slots, errors) -> None:
    slot = slots.get(node.name, {})
    for placeholder, value in node.indices:
        for tok in _value_tokens(value):
            if tok in bound:
                if value != tok and not (bound[tok] == "generation"
                                         and re.fullmatch(re.escape(tok) + r"[+-]\d+", value)):
                    errors.append(f"{node.name}: the summed index {tok} appears in the index "
                                  f"expression {value!r}; only a generation offset (t+1) is allowed")
            elif tok in free:
                pass
            elif _is_literal(tok, slot.get(placeholder), literals) or len(tok.rstrip("'")) > 1:
                continue                                  # a fixed value or a role
            else:
                hint = ("; an individual letter is a key of `for`, a relative declared in the claim's "
                        "`individuals`, or an accessor such as m(i)" if slot.get(placeholder) == "individual"
                        else "")
                errors.append(f"{node.name}: the index letter {tok!r} (in {placeholder}={value!r}) is "
                              f"neither bound by a sum nor a key of `for`{hint}")
                continue
            if tok == value:
                want = slot.get(placeholder)
                have = bound[tok] if tok in bound else free.get(tok)
                if _is_literal(tok, want, literals) and not isinstance(literals, set):
                    continue          # a letter's meaning is the type of the slot it fills (5.8)
                if want is not None and have is not None and want != have:
                    errors.append(f"{node.name}: {tok} is a {have} index but fills the {want} slot "
                                  f"{placeholder}")


def _infer_over(body: Node, letter: str, slots, errors: list[str]) -> str | None:
    types: set[str] = set()
    for sym in _free_syms(body, letter):
        s = slots.get(sym.name, {})
        for placeholder, value in sym.indices:
            if letter in _value_tokens(value) and placeholder in s:
                types.add(s[placeholder])
    if len(types) > 1:
        errors.append(f"the index {letter} fills slots of different types ({', '.join(sorted(types))})")
        return None
    return types.pop() if types else None


def _free_syms(node: Node, letter: str) -> Iterable[ex.Sym]:
    if isinstance(node, ex.Sym):
        yield node
        return
    if isinstance(node, ex.Sum) and node.index == letter:
        return
    for c in ex.children(node):
        yield from _free_syms(c, letter)


# ------------------------------------------------------------------------------------------
# Scenario templates
# ------------------------------------------------------------------------------------------

def _placeholders(value: Any) -> list[str]:
    """The ``$X`` placeholders of a spec, in order of first appearance."""
    found: list[str] = []

    def walk(v: Any) -> None:
        if isinstance(v, str):
            for m in re.finditer(r"\$([A-Za-z][A-Za-z0-9_]*)", v):
                if m.group(1) not in found:
                    found.append(m.group(1))
        elif isinstance(v, Mapping):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(value)
    return found


def _substitute(value: Any, binding: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return re.sub(r"\$([A-Za-z][A-Za-z0-9_]*)", lambda m: binding.get(m.group(1), m.group(0)), value)
    if isinstance(value, Mapping):
        return {k: _substitute(v, binding) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_substitute(v, binding) for v in value]
    return value


def _is_pair_key(key: Any) -> bool:
    """A `for` key naming two letters, ``'(i, j)'``."""
    return len([t for t in re.split(r"[\s,()]+", str(key)) if t]) == 2


def expand_templates(scenarios: Mapping[str, Mapping[str, Any]],
                     claims: Sequence[tuple[str, Mapping[str, Any], Sequence[str]]],
                     relation_sets: Mapping[str, Sequence[str]]
                     ) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], dict[str, list[str]], list[str]]:
    """Expand relation templates.

    ``claims`` is a list of ``(claim id, for, scenario names)``. A scenario whose spec holds a
    placeholder ``$R`` is a template over the relation set that each using claim names under
    ``for: {R: <set>}`` or, for a claim about pairs, ``for: {'(i, j)': <set or one relation>}``.
    Returns ``(scenarios, expansions, claim_scenarios, errors)``: the
    scenarios with every used template replaced by one concrete scenario per relation
    (``<template>@<relation>``; unused templates are dropped), ``{template: [names]}``, the new
    scenario list of each claim (by id) and the problems found.
    """
    errors: list[str] = []
    templates = {n: _placeholders(s.get("spec", s)) for n, s in scenarios.items()}
    templates = {n: ph for n, ph in templates.items() if ph}
    out = {n: dict(s) for n, s in scenarios.items() if n not in templates}
    expansions: dict[str, list[str]] = {}
    new_lists: dict[str, list[str]] = {}
    for cid, for_, names in claims:
        resolved: list[str] = []
        for name in names:
            if name not in templates:
                resolved.append(name)
                continue
            letters = templates[name]
            sets = []
            pair_keys = [k for k in for_ if _is_pair_key(k)]
            for letter in letters:
                key = next((k for k in for_ if k.strip() == letter), None)
                value = for_.get(key) if key is not None else None
                if value is None and len(pair_keys) == 1:
                    # the pair form binds the relation: `'(i, j)': <set or one relation>`
                    value = for_[pair_keys[0]]
                    if value not in relation_sets:
                        sets.append([value])
                        continue
                if value is None:
                    errors.append(f"claim {cid}: scenario template {name} needs `for: {{{letter}: "
                                  "<relation set>}` or a pair `for: {'(i, j)': <relation set>}`")
                    break
                if value not in relation_sets:
                    errors.append(f"claim {cid}: `for: {{{letter}: {value}}}` is not one of the "
                                  f"relation sets {sorted(relation_sets)}")
                    break
                sets.append(list(relation_sets[value]))
            else:
                for combo in itertools.product(*sets):
                    cname = name + "".join("@" + r for r in combo)
                    if cname not in out:
                        spec = _substitute(scenarios[name], dict(zip(letters, combo)))
                        out[cname] = spec
                    expansions.setdefault(name, [])
                    if cname not in expansions[name]:
                        expansions[name].append(cname)
                    resolved.append(cname)
        new_lists[cid] = resolved
    return out, expansions, new_lists, errors


# ------------------------------------------------------------------------------------------
# Analysis: anchors, parsing, findings
# ------------------------------------------------------------------------------------------

@dataclass
class Analysis:
    """Everything read from the translation against the document, before scenarios are built."""

    translation: Translation
    tex: TexDoc
    findings: list[Finding]
    table: SymbolTable | None
    assumptions: list[Assumption]
    claims: list[Claim]
    definitions: list[dict[str, Any]]
    coverage: dict[str, Any]
    claim_for: dict[str, dict[str, str]]
    tool_defs: dict[str, dict[str, "_Definition"]] = field(default_factory=dict)

    def report(self) -> SyncReport:
        return SyncReport(_in_document_order(self.findings), dict(self.coverage))


def _in_document_order(findings: Iterable[Finding]) -> list[Finding]:
    """Findings grouped as in section 5.3 (by kind), each group in the order of the document."""
    from .texdoc import ALL_KINDS

    return sorted(findings, key=lambda f: (ALL_KINDS.index(f.kind), f.pos is None, f.pos or 0))


class _Collector:
    def __init__(self, tex: TexDoc, dimensionless: Iterable[str] = ()):
        self.tex = tex
        self.findings: list[Finding] = []
        self.dimensionless = frozenset(dimensionless)
        self.policy: Mapping[str, Any] = {}       # the document's tolerance policy overrides
        self.defs: dict[str, "_Definition"] = {}  # defined symbol id -> its expanded definition
        # tool -> symbol id -> the definition of a tool binding `{define: ...}`
        self.tool_defs: dict[str, dict[str, "_Definition"]] = {}

    def add(self, kind: str, subject: str, message: str, pos: int | None = None) -> None:
        line = self.tex.line_of(pos) if pos is not None else None
        self.findings.append(Finding(kind, subject, message, pos, line))

    def bad(self, subject: str, message: str) -> None:
        self.add("bad_entry", subject, message)


def _make_anchor(spec: Mapping[str, Any]) -> Anchor:
    d = parse_anchor(spec)
    return Anchor(d["kind"], d["value"], d.get("near"))


def _locate(tex: TexDoc, anchor: Anchor, subject: str, c: _Collector) -> Located | None:
    try:
        loc = tex.locate(anchor)
    except AnchorError as e:
        c.add("stale_anchor", subject, f"{anchor.kind} anchor {anchor.value!r}: {e}")
        return None
    anchor.pos = loc.pos
    return loc


def _entry_anchor(entry: Mapping[str, Any], subject: str, c: _Collector) -> Anchor | None:
    keys = [k for k in _PLAIN_ANCHOR_KEYS if k in entry]
    if len(keys) != 1:
        c.bad(subject, f"needs exactly one anchor key of {list(_PLAIN_ANCHOR_KEYS)}, found {keys}")
        return None
    spec = {keys[0]: entry[keys[0]]}
    if "near" in entry:
        spec["near"] = entry["near"]
    try:
        return _make_anchor(spec)
    except TexError as e:
        c.bad(subject, str(e))
        return None


def _make_end(spec: Any, subject: str, tex: TexDoc, c: _Collector) -> End:
    if spec in (None, "never"):
        return End()
    if not isinstance(spec, Mapping) or len(spec) != 1 or next(iter(spec)) not in _END_KEYS:
        c.bad(subject, f"`ends` takes exactly one of {list(_END_KEYS)}, got {spec!r}")
        return End()
    kind = next(iter(spec))
    if kind == "replaced_by":
        return End("replaced_by", None, str(spec[kind]))
    try:
        anchor = _make_anchor(spec[kind])
    except (TexError, TypeError, AttributeError) as e:
        c.bad(subject, f"ends.{kind}: {e}")
        return End()
    _locate(tex, anchor, f"{subject} ends.{kind}", c)
    return End(kind, anchor)


def _make_partial_end(spec: Any, subject: str, tex: TexDoc, c: _Collector) -> End | None:
    """``{revoked_at | until: <anchor>, pairs: [...], when?: {...}}`` as a partial :class:`End`."""
    kinds = [k for k in _PARTIAL_KEYS if isinstance(spec, Mapping) and k in spec]
    if len(kinds) != 1 or set(spec) - {kinds[0], "pairs", "when"}:
        c.bad(subject, f"a partial end is one of {list(_PARTIAL_KEYS)} with `pairs` (and optionally "
              f"`when`), got {spec!r}")
        return None
    pairs = spec.get("pairs")
    if isinstance(pairs, str) or not pairs:
        c.bad(subject, "`pairs` of a partial end is a non-empty list of relation or relation-set names")
        return None
    when = spec.get("when")
    if when is not None and (not isinstance(when, Mapping) or not when):
        c.bad(subject, "`when` of a partial end is a non-empty mapping on the conventions")
        return None
    try:
        anchor = _make_anchor(spec[kinds[0]])
    except (TexError, TypeError, AttributeError) as e:
        c.bad(subject, f"partial_ends.{kinds[0]}: {e}")
        return None
    _locate(tex, anchor, f"{subject} partial_ends.{kinds[0]}", c)
    return End(kinds[0], anchor, None, [str(x) for x in pairs], dict(when) if when else None)


def _expand_names(names: Iterable[str], relation_sets: Mapping[str, Sequence[str]]) -> list[str]:
    out: list[str] = []
    for n in names:
        for r in relation_sets.get(n, [n]):
            if r not in out:
                out.append(r)
    return out


def _pairs_in_tree(x: Any) -> list[str]:
    """Relation names in the ``pairs=`` options of statistics in a JSON expression tree."""
    found: list[str] = []
    if isinstance(x, Mapping):
        opts = x.get("options")
        if x.get("type") in ("stat", "call") and isinstance(opts, Mapping) and isinstance(opts.get("pairs"), str):
            found.extend(t.strip() for t in opts["pairs"].split("+") if t.strip())
        for v in x.values():
            found.extend(_pairs_in_tree(v))
    elif isinstance(x, (list, tuple)):
        for v in x:
            found.extend(_pairs_in_tree(v))
    return found


def _check_partial_coverage(a: Assumption, relation_sets: Mapping[str, Sequence[str]], c: _Collector) -> None:
    """A partial end needs a derived check indexed by relation that covers the relations named."""
    if not a.partial_ends:
        return
    subject = f"assumption {a.id}"
    covered: set[str] = set()
    indexed = wildcard = False
    derived = a.checks.get("derived") or []
    if isinstance(derived, Mapping):
        derived = [derived]
    for d in derived:
        if not isinstance(d, Mapping):
            continue
        names = _pairs_in_tree([d.get("lhs"), d.get("rhs")])
        own = d.get("pairs")
        if own is not None:
            names.extend([own] if isinstance(own, str) else [str(x) for x in own])
        if names:
            indexed = True
        if "all" in names:
            wildcard = True
        covered.update(_expand_names(names, relation_sets))
    need = _expand_names([p for e in a.partial_ends for p in e.pairs], relation_sets)
    if not indexed:
        c.bad(subject, "a partial end needs a derived check indexed by relation (`pairs=<set>` in an "
              "expression, or a `pairs` key on the check), and none is")
    elif not wildcard and set(need) - covered:
        c.bad(subject, f"no derived check covers the relations {sorted(set(need) - covered)} named by "
              f"its partial ends (covered: {sorted(covered)})")


def _parse_for(for_: Any, relation_sets: Mapping[str, Any], subject: str, c: _Collector) -> tuple[dict, dict]:
    """``(for as written with string keys, letter -> index type or None)``."""
    if for_ in (None, {}):
        return {}, {}
    if not isinstance(for_, Mapping):
        c.bad(subject, f"`for` is a mapping from index letters to what they range over, got {for_!r}")
        return {}, {}
    out: dict[str, str] = {}
    types: dict[str, str | None] = {}
    for key, value in for_.items():
        key, value = str(key), str(value)
        letters = [t for t in re.split(r"[\s,()]+", key) if t]
        if not letters or any(not re.fullmatch(r"[A-Za-z]'*", t) for t in letters):
            c.bad(subject, f"`for` key {key!r} is not an index letter or a pair of them")
            continue
        out[key] = value
        if len(letters) == 1:
            if value in RELATION_SETS_TYPES:
                types[letters[0]] = RELATION_SETS_TYPES[value]
            elif value in relation_sets:
                types[letters[0]] = "relation"
            else:
                c.bad(subject, f"`for` {key}: {value!r} is not an index set "
                      f"({sorted(RELATION_SETS_TYPES)}) or a relation set ({sorted(relation_sets)})")
        else:
            for t in letters:
                types[t] = "individual"
    return out, types


def _is_zero(j: Any) -> bool:
    return isinstance(j, Mapping) and j.get("type") == "num" and j.get("value") == 0


def _zero_problem(lhs: Any, rhs: Any, tolerance: Any, dimensionless: frozenset[str]) -> str | None:
    """The problem with a predicted-zero check (one side the number 0), or None. ``zero.abs`` applies
    directly only when the other side's top-level statistic is ``corr`` or ``fraction`` (or a
    function declared dimensionless); anything else needs a scale, ``tolerance: {of: <expr>}``."""
    if _is_zero(lhs) and not _is_zero(rhs):
        lhs, rhs = rhs, lhs
    if not _is_zero(rhs) or not isinstance(lhs, Mapping):
        return None
    if lhs.get("type") == "stat" and lhs.get("stat") in ("corr", "fraction"):
        return None
    if lhs.get("type") == "call" and lhs.get("name") in dimensionless:
        return None
    of = (tolerance or {}).get("of") if isinstance(tolerance, Mapping) else None
    if not of:
        return ("a predicted-zero check needs a dimensionless left side (a `corr` or `fraction`, or a "
                "function declared dimensionless) or a scale, `tolerance: {of: <expr>}`")
    try:
        ex.parse(str(of))
    except ExprError as err:
        return f"tolerance.of is not an expression: {err}"
    return None


def _zero_width(c: "_Collector") -> float:
    """The policy's ``zero`` band width (the plan's own override over the default)."""
    zero = dict(DEFAULT_TOLERANCE["zero"])
    zero.update((c.policy.get("zero") or {}) if isinstance(c.policy.get("zero"), Mapping) else {})
    return float(zero["abs"] if "abs" in zero else zero.get("rel", 0.0))


def _normalized_tolerance(lhs: Any, rhs: Any, tolerance: Any, c: "_Collector") -> tuple[dict, str | None]:
    """The tolerance as the judge sees it, and the problem with the entry's own, if any.

    ``of`` always scales a relative tolerance. ``{abs: a, of: x}`` without ``rel`` is refused (write
    ``{rel: a, of: x}``). ``{of: x}`` alone is allowed only on a predicted-zero check (one side the
    number 0) and is written as ``{rel: <policy zero.abs>, of: x}``, so the judge never sees ``of``
    without ``rel``."""
    tol = dict(tolerance) if isinstance(tolerance, Mapping) else {}
    if "of" not in tol or "rel" in tol:
        return tol, None
    if "abs" in tol:
        return tol, (f"tolerance {{abs: {tol['abs']}, of: ...}} has no `rel`; `of` scales a relative "
                     f"tolerance, so write {{rel: {tol['abs']}, of: {tol['of']}}}")
    if lhs is None or rhs is None:
        return tol, None                       # sides not parsed (inactive or qualitative entry)
    if not (_is_zero(lhs) or _is_zero(rhs)):
        return tol, ("tolerance {of: <expr>} alone is allowed only on a predicted-zero check; "
                     "give {rel: r, of: <expr>} for any other")
    tol["rel"] = _zero_width(c)
    return tol, None


def _convert_expr_sides(checks: Any, subject: str, c: _Collector) -> Any:
    """Parse ``{expr: text}`` sides of derived checks into trees; leave the rest as written."""
    if not isinstance(checks, Mapping):
        return checks
    out = dict(checks)
    derived = out.get("derived")
    if isinstance(derived, Mapping):
        derived = [derived]
    if isinstance(derived, list):
        new = []
        for k, item in enumerate(derived):
            item = dict(item) if isinstance(item, Mapping) else item
            if isinstance(item, dict):
                for side in ("lhs", "rhs"):
                    v = item.get(side)
                    if isinstance(v, Mapping) and set(v) == {"expr"}:
                        try:
                            item[side] = ex.to_json(ex.parse(str(v["expr"])))
                        except ExprError as e:
                            c.bad(subject, f"checks.derived[{k}].{side}: {e}")
                    if side in item:
                        item[side] = _expand_json(item[side], c)
                if item.get("lhs") is not None and item.get("rhs") is not None:
                    problem = _zero_problem(item["lhs"], item["rhs"], item.get("tolerance"), c.dimensionless)
                    if problem:
                        c.bad(subject, f"checks.derived[{k}]: {problem}")
                    if "tolerance" in item:
                        item["tolerance"], problem = _normalized_tolerance(
                            item["lhs"], item["rhs"], item["tolerance"], c)
                        if problem:
                            c.bad(subject, f"checks.derived[{k}]: {problem}")
            new.append(item)
        out["derived"] = new
    return out


def analyze(translation: Translation | Mapping[str, Any], tex: TexDoc | str,
            dimensionless: Iterable[str] = (), lock: Mapping[str, Any] | None = None) -> Analysis:
    """Read the translation against the document: locate every anchor, parse every claim, and
    collect the findings of the sync report (no scenarios are built here). ``dimensionless``
    names the registered functions declared dimensionless (see the predicted-zero rule). ``lock``
    is the loaded sync lock (:mod:`.synclock`), if there is one: with it the report also has
    ``changed_statement`` and ``reordered``."""
    if not isinstance(translation, Translation):
        translation = Translation.from_dict(translation)
    if not isinstance(tex, TexDoc):
        tex = TexDoc.from_text(tex)
    c = _Collector(tex, dimensionless)
    c.policy = translation.document.get("tolerance") or {}
    macros = MacroTable.from_sty(translation.macros) if translation.macros else MacroTable()
    table = _build_table(translation, macros, c)
    _build_definitions(translation, table, c)
    relation_sets = translation.relation_sets

    assumptions, entry_locs = _analyze_assumptions(translation, tex, c)
    claims, claim_locs, claim_for = _analyze_claims(translation, tex, table, relation_sets, c)
    definitions = _analyze_definitions(translation, tex, c)
    coverage = _coverage(tex, translation, entry_locs, claim_locs, claims, definitions, c)

    for a in assumptions:
        if a.excluded:
            c.add("do_not_edit", a.id, "anchored inside a do-not-edit block: treated as not in force",
                  a.anchor.pos)
    for cl in claims:
        if cl.reason and cl.reason.startswith("inside a do-not-edit block"):
            c.add("do_not_edit", cl.id, "anchored inside a do-not-edit block: not checked",
                  cl.anchor.pos)
    for f in scope_event_findings(translation, tex):
        c.findings.append(f)
    if lock is not None:
        c.findings.extend(lock_findings(translation, tex, lock))
        coverage["lock_anchors"] = len(lock["anchors"])
    return Analysis(translation, tex, c.findings, table, assumptions, claims, definitions, coverage,
                    claim_for, c.tool_defs)


# ------------------------------------------------------------------------------------------
# Following a document that changes: the sync lock and the scope-event note (section 5.3)
# ------------------------------------------------------------------------------------------

def _anchor_specs(t: Translation) -> list[tuple[dict[str, Any], str]]:
    """Every anchor the translation writes, as ``(spec, role)``; a malformed one is skipped (the
    sync report already says so)."""
    out: list[tuple[dict[str, Any], str]] = []

    def plain(e: Mapping[str, Any]) -> dict[str, Any] | None:
        keys = [k for k in _PLAIN_ANCHOR_KEYS if k in e]
        if len(keys) != 1:
            return None
        spec = {keys[0]: e[keys[0]]}
        if "near" in e and keys[0] == "quote":
            spec["near"] = e["near"]
        return spec

    def end_spec(spec: Any) -> None:
        if isinstance(spec, Mapping):
            for k in ("revoked_at", "until"):
                if isinstance(spec.get(k), Mapping):
                    out.append((dict(spec[k]), "end"))

    for e in t.assumptions:
        spec = {"box": e["box"]} if "box" in e else plain(e) if (e.get("implicit") or e.get("id")) else None
        if spec:
            out.append((spec, "assumption"))
        end_spec(e.get("ends"))
        for cond in e.get("conditional_ends") or []:
            end_spec(cond.get("ends") if isinstance(cond, Mapping) else None)
        for pe in e.get("partial_ends") or []:
            end_spec(pe)
        if isinstance(e.get("scope_as_of"), Mapping):
            out.append((dict(e["scope_as_of"]), "scope_as_of"))
    for e in t.claims:
        spec = plain(e)
        if spec:
            out.append((spec, "claim"))
        if isinstance(e.get("scope_as_of"), Mapping):
            out.append((dict(e["scope_as_of"]), "scope_as_of"))
    for d in t.definitions:
        if isinstance(d, Mapping) and d.get("label"):
            out.append(({"label": str(d["label"])}, "definition"))
    return out


def lock_anchors(translation: Translation | Mapping[str, Any], tex: TexDoc) -> dict[str, LockedAnchor]:
    """Every anchor of the translation that resolves in the document, by its lock key, with its
    position, the digest of its normalized source and the roles it plays. One that does not
    resolve (stale or ambiguous) is left out."""
    if not isinstance(translation, Translation):
        translation = Translation.from_dict(translation)
    found: dict[str, tuple[Located, set[str]]] = {}
    for spec, role in _anchor_specs(translation):
        try:
            d = parse_anchor(spec)
            loc = tex.locate(spec)
        except (TexError, TypeError, AttributeError):
            continue
        key = anchor_key(d["kind"], d["value"], d.get("near"))
        found.setdefault(key, (loc, set()))[1].add(role)
    return {k: LockedAnchor(k, loc.kind, loc.pos, digest_of(loc.text), tuple(sorted(roles)))
            for k, (loc, roles) in found.items()}


def make_lock(translation: Translation | Mapping[str, Any], tex: TexDoc) -> dict[str, Any]:
    """The sync lock (a plain dict, see :mod:`.synclock`) of a translation against a document."""
    return build_lock(lock_anchors(translation, tex))


def lock_findings(translation: Translation | Mapping[str, Any], tex: TexDoc,
                  lock: Mapping[str, Any]) -> list[Finding]:
    """``changed_statement`` (a box, or a display listed as a definition, whose digest differs from
    the lock: a warning) and ``reordered`` (an anchored item that changed its relative order
    among the anchors the lock and the document share: a note)."""
    now = lock_anchors(translation, tex)
    out: list[Finding] = []

    def add(kind: str, subject: str, message: str, pos: int) -> None:
        out.append(Finding(kind, subject, message, pos, tex.line_of(pos)))

    for key, a in sorted(now.items(), key=lambda kv: (kv[1].pos, kv[0])):
        old = lock["anchors"].get(key)
        if old is None or old.get("digest") == a.digest:
            continue
        if a.kind == "box":
            what = "the statement of the box"
        elif "definition" in a.roles:
            what = "the display listed as a definition"
        else:
            continue
        add("changed_statement", key.split(":", 1)[1].split(" near:")[0],
            f"{what} differs from the sync lock: review the entry, then `check sync --accept`", a.pos)
    for key, op, on, np_, nn in moved_items([str(k) for k in lock["order"]], ordered_keys(now)):
        def where(p: str | None, n: str | None) -> str:
            return (f"after {p}" if p else "first") + (f" and before {n}" if n else ", last")
        add("reordered", key, f"changed its position relative to the other anchors: the lock has it "
            f"{where(op, on)}, the document now {where(np_, nn)}", now[key].pos)
    return out


def scope_event_findings(translation: Translation | Mapping[str, Any], tex: TexDoc) -> list[Finding]:
    """``possible_scope_event`` (a note): a sentence that cites an assumption id next to "revoke",
    "replace", "no longer", "break" or "relax" and that no entry's ``ends`` or ``partial_ends``
    anchors to. An assumption that has an end ``replaced_by: Y`` already records its replacement
    (that end has no anchor), so a sentence citing it is not flagged."""
    if not isinstance(translation, Translation):
        translation = Translation.from_dict(translation)
    spans: list[tuple[int, int]] = []
    replaced: set[str] = set()
    for e in translation.assumptions:
        ident = str(e.get("box") or e.get("implicit") or e.get("id") or "")
        ends = [e.get("ends")] + [c.get("ends") for c in e.get("conditional_ends") or []
                                  if isinstance(c, Mapping)]
        ends += list(e.get("partial_ends") or [])
        for spec in ends:
            if not isinstance(spec, Mapping):
                continue
            if "replaced_by" in spec:
                replaced.add(ident)
            for k in ("revoked_at", "until"):
                if isinstance(spec.get(k), Mapping):
                    try:
                        loc = tex.locate(spec[k])
                    except (TexError, TypeError, AttributeError):
                        continue
                    spans.append((loc.pos, max(loc.end, loc.pos + 1)))
    out = []
    for a, b, ids, text in tex.scope_event_sentences():
        if any(a < y and x < b for x, y in spans):
            continue
        if any(i in replaced for i in ids):
            continue
        short = text if len(text) <= 110 else text[:107] + "..."
        out.append(Finding("possible_scope_event", ", ".join(ids),
                           f"cites {', '.join(ids)} next to a word of revoking or weakening, but no "
                           f"`ends` or `partial_ends` is anchored to it: {short!r}", a, tex.line_of(a)))
    return out


def _build_table(t: Translation, macros: MacroTable, c: _Collector) -> SymbolTable | None:
    entries = []
    for k, e in enumerate(t.symbols):
        subject = f"symbol {e.get('id', k)}"
        extra = set(e) - _SYMBOL_KEYS
        if extra:
            c.bad(subject, f"unknown key(s) {sorted(extra)}")
        if "tex" not in e or "id" not in e:
            c.bad(subject, "needs `tex` and `id`")
            continue
        _check_symbol_documentary(e, subject, c)
        entries.append(e)
    entries = list(_merged_symbols(t, c).values())      # one entry per id
    try:
        return SymbolTable(entries, macros, t.literals)
    except (LatexError, ExprError) as e:
        c.bad("symbols", str(e))
        return None


def _check_symbol_on(on: Any, subject: str, c: "_Collector") -> None:
    """A symbol's own `on`: ``{generation: <integer | letter | letter+1 | letter-1 | eq>}``, the letter
    standing for the generation letter of the claim that uses it, ``eq`` for the equilibrium window
    of the scenario (its `equilibrium` field, design 4.5)."""
    if not isinstance(on, Mapping) or set(on) - {"generation"}:
        c.bad(subject, f"`on` is {{generation: ...}}, got {on!r}")
        return
    if "generation" in on and not is_equilibrium(on["generation"]):
        try:
            parse_generation(on["generation"])
        except ValueError as err:
            c.bad(subject, f"on: {err}")


def _check_symbol_documentary(e: Mapping[str, Any], subject: str, c: _Collector) -> None:
    """The keys of a symbol entry that are not bindings: ``kind``, ``ref``, ``status``, ``reason``
    and the exclusivity of ``define`` and the tool bindings."""
    status = e.get("status", "active")
    if status not in _SYMBOL_STATUSES:
        c.bad(subject, f"status {status!r} is not one of {_SYMBOL_STATUSES}")
    if status == "todo" and not e.get("reason"):
        c.bad(subject, "a `status: todo` symbol needs a `reason`")
    if "centered" in e and not isinstance(e["centered"], bool):
        c.bad(subject, f"`centered` is true or false, got {e['centered']!r}")
    if "on" in e:
        _check_symbol_on(e["on"], subject, c)
    if "kind" in e and not isinstance(e["kind"], str):
        c.bad(subject, f"`kind` is free text, got {e['kind']!r}")
    ref = e.get("ref")
    if "ref" in e and not (isinstance(ref, (list, tuple)) and all(isinstance(r, str) for r in ref)):
        c.bad(subject, f"`ref` is a list of inventory ids, got {ref!r}")
    for tool in _BINDING_KEYS:
        d = _tool_define(e.get(tool))
        if d is None:
            if isinstance(e.get(tool), Mapping) and "define" in e[tool]:
                c.bad(subject, f"`{tool}: {{define: ...}}` needs the document's LaTeX or {{expr: ...}}")
            continue
        if tool == "spec":
            c.bad(subject, "`spec` is a path in the spec and takes no `define`")
        elif set(e[tool]) != {"define"}:
            c.bad(subject, f"`{tool}: {{define: ...}}` takes no other key, got {sorted(e[tool])}")
        if not (isinstance(d, str) or (isinstance(d, Mapping) and set(d) == {"expr"})):
            c.bad(subject, f"`{tool}: {{define: ...}}` is the document's LaTeX or {{expr: ...}}")
    if "define" in e:
        d = e["define"]
        if not (isinstance(d, str) or (isinstance(d, Mapping) and set(d) == {"expr"})):
            c.bad(subject, "`define` is the document's LaTeX or {expr: ...}")
        have = [k for k in _BINDING_KEYS if k in e]
        if have:
            c.bad(subject, f"has `define` and also the binding(s) {have}: a symbol has bindings or "
                  "`define`, not both")
        if status == "todo":
            c.bad(subject, "a defined symbol cannot be `status: todo` (mark the symbols it is defined "
                  "through instead)")


# ------------------------------------------------------------------------------------------
# Defined symbols (`define:`)
# ------------------------------------------------------------------------------------------

@dataclass
class _Definition:
    placeholders: tuple[str, ...]       # the defined symbol's index placeholders
    tree: Node                          # over symbol ids, no defined symbol left in it


def _subst_option(v: Any, fn: Callable[[Node], Node]) -> Any:
    if isinstance(v, tuple):
        return tuple(_subst_option(x, fn) for x in v)
    if isinstance(v, ex._NODE_TYPES):
        return fn(v)
    return v


def _map_children(node: Node, fn: Callable[[Node], Node]) -> Node:
    if isinstance(node, ex.Op):
        return replace(node, args=tuple(fn(a) for a in node.args))
    if isinstance(node, ex.Sum):
        return replace(node, lower=None if node.lower is None else fn(node.lower),
                       upper=None if node.upper is None else fn(node.upper), body=fn(node.body))
    if isinstance(node, (ex.Stat, ex.Call)):
        out = replace(node, args=tuple(fn(a) for a in node.args),
                      options=tuple((k, _subst_option(v, fn)) for k, v in node.options))
        if isinstance(node, ex.Stat):
            out = replace(out, given=tuple(fn(a) for a in node.given))
        return out
    return node


def _instantiate(d: _Definition, occurrence: ex.Sym) -> Node:
    """A definition's tree at one occurrence of the defined symbol: the placeholders of the defined
    symbol's template are replaced by what the occurrence binds them to, and its trait, if any,
    goes to the symbols of the definition."""
    mapping = dict(occurrence.indices)

    def rec(n: Node) -> Node:
        if isinstance(n, ex.Sym):
            idx = tuple((k, mapping.get(v, v) if v in d.placeholders else v) for k, v in n.indices)
            trait = n.trait if n.trait is not None else occurrence.trait
            return replace(n, indices=idx, trait=trait)
        return _map_children(n, rec)

    return rec(d.tree)


def substitute_definitions(node: Node, defs: Mapping[str, _Definition]) -> Node:
    """Replace every occurrence of a defined symbol by its definition's tree."""
    if not defs:
        return node

    def rec(n: Node) -> Node:
        if isinstance(n, ex.Sym) and n.name in defs:
            return _instantiate(defs[n.name], n)
        return _map_children(n, rec)

    return rec(node)


def _expand_json(side: Any, c: _Collector) -> Any:
    """``side`` (an expression tree as JSON) with the defined symbols substituted."""
    if not c.defs or not isinstance(side, Mapping) or "type" not in side:
        return side
    try:
        return ex.to_json(substitute_definitions(ex.from_json(side), c.defs))
    except ExprError:
        return side


def _tool_define(value: Any) -> Any:
    """The ``define`` of a tool binding (``pathmgr: {define: ...}``), or None when the binding is
    not a definition."""
    if isinstance(value, Mapping) and "define" in value:
        return value["define"]
    return None


def _merged_symbols(t: Translation, c: "_Collector | None" = None) -> dict[str, dict[str, Any]]:
    """One entry per symbol id: the ``tex`` templates of every entry of the id (a list), the
    ``indices`` of all of them (one index type per letter), and the other keys. Entries of one id
    that disagree on a key, or on the index type of a letter, are an error (reported to ``c``); the
    documentary ``ref`` lists are united and ``kind``, ``note`` and ``comment`` keep the first entry's."""
    out: dict[str, dict[str, Any]] = {}
    for e in t.symbols:
        if "tex" not in e or "id" not in e:
            continue
        sid = e["id"]
        m = out.setdefault(sid, {"id": sid, "tex": [], "indices": {}})
        for tx in e["tex"] if isinstance(e["tex"], (list, tuple)) else [e["tex"]]:
            if tx not in m["tex"]:
                m["tex"].append(tx)
        for letter, kind in (e.get("indices") or {}).items():
            if m["indices"].setdefault(letter, kind) != kind and c is not None:
                c.bad(f"symbol {sid}", f"index letter {letter} is a {m['indices'][letter]} in one "
                      f"entry and a {kind} in another")
        for k, v in e.items():
            if k in ("tex", "id", "indices"):
                continue
            if k == "ref" and k in m:                       # documentary: the entries' refs, united
                m[k] = list(m[k]) + [r for r in v if r not in m[k]]
            elif k in ("kind", "note", "comment") and k in m:
                continue                                    # documentary: the first entry's text
            elif k in m and m[k] != v:
                if c is not None:
                    c.bad(f"symbol {sid}", f"entries of one id disagree on `{k}`: {m[k]!r} and {v!r}")
            else:
                m.setdefault(k, v)
    return out


def _parse_definition(d: Any, table: SymbolTable | None, ids: set[str], subject: str,
                      c: _Collector) -> Node | None:
    """The tree of one ``define`` (the document's LaTeX or ``{expr: ...}``), or None after an error."""
    try:
        if isinstance(d, Mapping) and set(d) == {"expr"}:
            tree = ex.parse(str(d["expr"]))
            unknown = sorted(n for n in ex.symbols(tree) if n not in ids)
            if unknown:
                c.bad(subject, f"define: unknown symbol id(s) {unknown}")
                return None
            return tree
        if isinstance(d, str) and table is not None:
            results, relations, _ = parse_sides(d, table)
            if relations or len(results) != 1:
                c.bad(subject, "define: give one expression, without a relation")
                return None
            if results[0].error is not None:
                c.bad(subject, f"define: {results[0].error}")
                return None
            return results[0].tree
    except (ExprError, LatexError) as err:
        c.bad(subject, f"define: {err}")
    return None


def _resolve_definitions(raw: Mapping[str, Node], place: Mapping[str, tuple[str, ...]], c: _Collector,
                         label: str = "") -> dict[str, Node]:
    """Substitute definitions into one another; a cycle is an error naming it (once)."""
    done: dict[str, Node] = {}
    state: dict[str, int] = {}                       # 1 = in progress, 2 = done

    def expand(sid: str, path: list[str]) -> Node | None:
        if state.get(sid) == 2:
            return done.get(sid)
        if state.get(sid) == 1:
            cycle = path[path.index(sid):] + [sid]
            msg = "the definitions of symbols form a cycle: " + " -> ".join(cycle)
            if not any(f.subject == f"symbol {sid}" and f.message == msg for f in c.findings):
                c.bad(f"symbol {sid}", msg)
            return None
        state[sid] = 1
        ok = True
        deps = {n for n in ex.symbols(raw[sid]) if n in raw}
        local: dict[str, _Definition] = {}
        for dep in sorted(deps):
            sub = expand(dep, path + [sid])
            if sub is None:
                ok = False
            else:
                local[dep] = _Definition(place[dep], sub)
        state[sid] = 2
        if not ok:
            return None
        done[sid] = substitute_definitions(raw[sid], local)
        return done[sid]

    for sid in raw:
        expand(sid, [])
    return done


def _build_definitions(t: Translation, table: SymbolTable | None, c: _Collector) -> None:
    """Parse every ``define:`` and substitute definitions into one another (``c.defs``). A symbol's
    ``define`` is for every tool; a tool binding ``{define: ...}`` (``pathmgr: {define: ...}``) is
    for that tool only and goes to ``c.tool_defs[tool]``, with the global definitions substituted
    into it. A cycle is an error that names it."""
    merged = _merged_symbols(t)
    ids = set(merged)
    raw: dict[str, Node] = {}
    place: dict[str, tuple[str, ...]] = {}
    per_tool: dict[str, dict[str, Node]] = {}
    for sid, e in merged.items():
        subject = f"symbol {sid}"
        place[sid] = tuple(e["indices"])
        if "define" in e:
            tree = _parse_definition(e["define"], table, ids, subject, c)
            if tree is not None:
                raw[sid] = tree
        for tool in _BINDING_KEYS:
            d = _tool_define(e.get(tool))
            if d is not None:
                tree = _parse_definition(d, table, ids, f"{subject} ({tool})", c)
                if tree is not None:
                    per_tool.setdefault(tool, {})[sid] = tree
    done = _resolve_definitions(raw, place, c)
    c.defs = {sid: _Definition(place[sid], tree) for sid, tree in done.items()}
    for tool, mine in per_tool.items():
        both = _resolve_definitions({**raw, **mine}, place, c)
        c.tool_defs[tool] = {sid: _Definition(place[sid], both[sid]) for sid in mine if sid in both}


def _analyze_assumptions(t: Translation, tex: TexDoc, c: _Collector):
    out: list[Assumption] = []
    locs: dict[str, Located] = {}
    seen: set[str] = set()
    for k, e in enumerate(t.assumptions):
        ident = e.get("box") or e.get("implicit") or e.get("id") or f"#{k}"
        subject = f"assumption {ident}"
        extra = set(e) - _ASSUMPTION_KEYS
        if extra:
            c.bad(subject, f"unknown key(s) {sorted(extra)}")
        if ident in seen:
            c.bad(subject, "listed twice")
        seen.add(ident)
        box = None
        if "box" in e:
            anchor = Anchor("box", str(e["box"]))
        else:
            if not (e.get("implicit") or e.get("id")):
                c.bad(subject, "needs `box`, or `implicit`/`id` with an anchor")
                continue
            anchor = _entry_anchor({kk: v for kk, v in e.items() if kk in (*_PLAIN_ANCHOR_KEYS, "near")},
                                   subject, c)
            if anchor is None:
                continue
        loc = _locate(tex, anchor, subject, c)
        status = e.get("status", "active")
        if status not in STATUSES:
            c.bad(subject, f"status {status!r} is not one of {STATUSES}")
            status = "active"
        if loc is not None:
            locs[str(ident)] = loc
            box = tex.box_by_id.get(str(ident)) if anchor.kind == "box" else None
        kind = e.get("kind") or ("implicit" if "implicit" in e else box.kind if box else "assumption")
        if box is not None and kind != box.kind:
            c.bad(subject, f"kind {kind!r} disagrees with the document, which has an {box.kind}")
            kind = box.kind
        statement = e.get("statement") or (loc.text if loc is not None else "")
        ends = _make_end(e.get("ends"), subject, tex, c)
        conds = []
        for cond in e.get("conditional_ends") or []:
            try:
                conds.append(ConditionalEnd(dict(cond["when"]), _make_end(cond["ends"], subject, tex, c)))
            except (KeyError, ValueError, TypeError) as err:
                c.bad(subject, f"conditional_ends: {err}")
        partial = [pe for pe in (_make_partial_end(x, subject, tex, c)
                                 for x in e.get("partial_ends") or []) if pe is not None]
        scope_as_of = None
        if e.get("scope_as_of") is not None:
            try:
                scope_as_of = _make_anchor(e["scope_as_of"])
                _locate(tex, scope_as_of, f"{subject} scope_as_of", c)
            except (TexError, TypeError, AttributeError) as err:
                c.bad(subject, f"scope_as_of: {err}")
        checks = _convert_expr_sides(copy.deepcopy(e.get("checks") or {}), subject, c)
        for key in ("structural", "path_model"):
            try:
                _clauses(checks.get(key))
            except ValueError as err:
                c.bad(subject, f"checks.{key}: {err}")
        if "equilibrium" in checks and checks["equilibrium"] is not True:
            c.bad(subject, "checks.equilibrium is `true` (the scenario's no-trend checks are its derived check)")
        excluded = loc is not None and tex.in_do_not_edit(loc.pos)
        try:
            a = Assumption(
                id=str(ident), anchor=anchor, kind=kind, statement=statement, ends=ends,
                conditional_ends=conds, partial_ends=partial, checks=checks, justifies=list(e.get("justifies") or []),
                expect=dict(e.get("expect") or {}), scope_as_of=scope_as_of,
                section=tex.section_name(loc.pos) if loc is not None else None,
                quote=loc.text if loc is not None else None, status=status, reason=e.get("reason"),
                excluded=excluded, provisional=e.get("provisional"),
                decided_by=e.get("decided_by"))
        except ValueError as err:
            c.bad(subject, str(err))
            continue
        out.append(a)
        if status == "active":
            _check_partial_coverage(a, t.relation_sets, c)
    return out, locs


def _analyze_claims(t: Translation, tex: TexDoc, table: SymbolTable | None, relation_sets, c: _Collector):
    out: list[Claim] = []
    locs: dict[str, Located] = {}
    claim_for: dict[str, dict[str, str]] = {}
    # An individual letter is bound by `for`, declared in `individuals` or an accessor, never a
    # literal (design 5.8): the `individual` literals of a table no longer license a letter.
    literals = {kind: set(vs) for kind, vs in t.literals.items() if kind != "individual"}
    seen: set[str] = set()
    for k, e in enumerate(t.claims):
        ident = str(e.get("id") or e.get("label") or e.get("box") or f"#{k}")
        subject = f"claim {ident}"
        extra = set(e) - _CLAIM_KEYS
        if extra:
            c.bad(subject, f"unknown key(s) {sorted(extra)}")
        if ident in seen:
            c.bad(subject, "listed twice (give distinct `id`s)")
        seen.add(ident)
        anchor = _entry_anchor({kk: v for kk, v in e.items() if kk in (*_PLAIN_ANCHOR_KEYS, "near")},
                               subject, c)
        if anchor is None:
            continue
        loc = _locate(tex, anchor, subject, c)
        status, reason = e.get("status", "active"), e.get("reason")
        if status not in STATUSES:
            c.bad(subject, f"status {status!r} is not one of {STATUSES}")
            status = "active"
        if loc is not None:
            locs[ident] = loc
            if tex.in_do_not_edit(loc.pos):
                status, reason = "skip", "inside a do-not-edit block (not necessarily accurate)"
        for_, types = _parse_for(e.get("for"), relation_sets, subject, c)
        claim_for[ident] = for_
        kind = e.get("kind", "quantitative")
        lhs = rhs = None
        relation = e.get("relation", "=")
        options = dict(e.get("options") or {})
        options.update({k2: e[k2] for k2 in _OPTION_KEYS if k2 in e})
        _check_claim_options(options, types, literals, table, subject, c)
        if status == "active" and kind == "quantitative" and loc is not None:
            relatives = {k2: "individual" for k2 in (options.get("individuals") or {})
                         if isinstance(options.get("individuals"), Mapping)}
            lhs, rhs, relation, qualifier = _claim_sides(e, subject, loc, tex, table, {**types, **relatives},
                                                         literals, c, options)
            if qualifier:
                options["qualifier"] = qualifier
        scope_as_of = None
        if e.get("scope_as_of") is not None:
            try:
                scope_as_of = _make_anchor(e["scope_as_of"])
                _locate(tex, scope_as_of, f"{subject} scope_as_of", c)
            except (TexError, TypeError, AttributeError) as err:
                c.bad(subject, f"scope_as_of: {err}")
        if status == "active" and loc is not None:
            cited = [ci.id for ci in tex.lead_in_citations(loc.pos)]
            for cid in dict.fromkeys(cited):
                if cid not in (e.get("rests_on") or []):
                    c.add("missing_rests_on", ident, f"{cid} is cited just before this claim but is "
                          "not in its rests_on", loc.pos)
        claim_tol, problem = _normalized_tolerance(lhs, rhs, e.get("tolerance"), c)
        if problem:
            c.bad(subject, problem)
        try:
            cl = Claim(id=ident, anchor=anchor, relation=relation, lhs=lhs, rhs=rhs, for_=for_,
                       scenarios=list(e.get("scenarios") or []), rests_on=list(e.get("rests_on") or []),
                       methods=list(e.get("methods") or []), kind=kind,
                       tolerance=claim_tol, options=options,
                       scope_as_of=scope_as_of,
                       section=tex.section_name(loc.pos) if loc is not None else None,
                       quote=loc.text if loc is not None else None, status=status, reason=reason)
        except ValueError as err:
            c.bad(subject, str(err))
            continue
        out.append(cl)
    return out, locs, claim_for


def _claim_sides(e, subject, loc, tex, table, types, literals, c, options):
    """Parse the sides of an active quantitative claim: ``(lhs, rhs, relation, qualifier)``. A
    conditional claim also writes its ``regressor`` and ``scale`` into ``options``."""
    relation = e.get("relation", "=")
    qualifier = None
    sides: list[tuple[str, Any]] = []               # (kind, str | SideResult | tree)
    if "latex" in e:
        src = str(e["latex"])
        if not squash_contains(loc.text, src):
            c.add("changed_equation", subject, f"the quoted LaTeX {_short(src)!r} no longer occurs "
                  "in its anchored display", loc.pos)
        if table is None:
            return None, None, relation, None
        try:
            results, relations, qualifier = parse_sides(src, table)
        except LatexError as err:
            _latex_finding(c, subject, loc.pos, err)
            return None, None, relation, None
        pick = e.get("sides")
        if pick is None:
            if len(results) != 2:
                c.bad(subject, f"`latex` has {len(results)} sides; give `sides: [i, j]`")
                return None, None, relation, None
            pick = [0, 1]
        try:
            a, b = results[pick[0]], results[pick[1]]
            rel = relations[min(pick[0], pick[1])] if "relation" not in e else relation
        except (IndexError, TypeError):
            c.bad(subject, f"`sides` {pick!r} does not select two of the {len(results)} sides")
            return None, None, relation, None
        relation = rel
        trees = []
        for r in (a, b):
            if r.error is not None:
                _latex_finding(c, subject, loc.pos, r.error)
                trees.append(None)
            else:
                trees.append(r.tree)
    else:
        trees = []
        for side in ("lhs", "rhs"):
            if side not in e:
                c.bad(subject, f"an active quantitative claim needs `{side}` (or `latex`)")
                trees.append(None)
                continue
            v = e[side]
            if isinstance(v, Mapping) and set(v) == {"expr"}:
                try:
                    trees.append(ex.parse(str(v["expr"])))
                except ExprError as err:
                    c.add("unparsable_equation", subject, f"{side}: {err}", loc.pos)
                    trees.append(None)
            elif isinstance(v, str):
                if not squash_contains(loc.text, v):
                    c.add("changed_equation", subject, f"the quoted LaTeX of {side} {_short(v)!r} "
                          "no longer occurs in its anchored display", loc.pos)
                if table is None:
                    trees.append(None)
                    continue
                try:
                    results, relations, qual = parse_sides(v, table)
                except LatexError as err:
                    _latex_finding(c, subject, loc.pos, err)
                    trees.append(None)
                    continue
                if relations or len(results) != 1:
                    c.bad(subject, f"{side} contains a relation; give each side separately")
                    trees.append(None)
                    continue
                qualifier = qualifier or qual
                if results[0].error is not None:
                    _latex_finding(c, subject, loc.pos, results[0].error)
                    trees.append(None)
                else:
                    trees.append(results[0].tree)
            else:
                c.bad(subject, f"{side} is the document's LaTeX or {{expr: ...}}, got {v!r}")
                trees.append(None)
    if relation not in RELATIONS:
        c.bad(subject, f"relation {relation!r} is not one of {RELATIONS}")
        relation = "="
    if any(tr is None for tr in trees):
        return None, None, relation, qualifier
    slots = table.slot_types if table is not None else {}
    free = dict(types)
    bound_trees = []
    failed = False
    for name, tr in zip(("lhs", "rhs"), trees):
        new, errs = bind_tree(substitute_definitions(tr, c.defs), free, literals, slots)
        for msg in errs:
            c.add("unparsable_equation", subject, f"{name}: {msg}", loc.pos)
        failed = failed or bool(errs)
        bound_trees.append(new)
    if failed:
        return None, None, relation, qualifier
    try:
        lhs_j, rhs_j = ex.to_json(bound_trees[0]), ex.to_json(bound_trees[1])
    except ExprError as err:
        c.add("unparsable_equation", subject, str(err), loc.pos)
        return None, None, relation, qualifier
    if relation in ("=", "≈"):
        problem = _zero_problem(lhs_j, rhs_j, e.get("tolerance"), c.dimensionless)
        if problem:
            c.bad(subject, problem)
    lhs_t = bound_trees[0]
    if isinstance(lhs_t, ex.Stat) and lhs_t.stat == "mean" and lhs_t.given:
        _conditional_options(e, subject, loc, bound_trees[1], free, literals, slots, table, c, options)
    _ensemble_checks(subject, bound_trees, options, slots, table, c)
    return lhs_j, rhs_j, relation, qualifier


_ACCESSOR_CALL = re.compile(r"^([A-Za-z])\(\s*(.+?)\s*\)$")
_MOMENTS = ("var", "cov", "corr", "sd")             # the operators that need centered arguments
#: What a replicate level redraws, as the variables (by the stem of their psgs name) that depend on it.
_REDRAWN = {
    "traits": ("effect sizes", ("beta", "g", "e", "y", "h")),
    "founders": ("founder alleles", ("G", "x", "h", "g", "e", "y", "f_hat", "Theta_hat", "pi_hat", "A",
                                     "IBS", "p_now")),
}


def _check_claim_options(options: dict, types: Mapping[str, str | None], literals, table, subject: str,
                         c: "_Collector") -> None:
    """Validate the keys of design 5.8 that a claim carries in its options: ``replicate_level``,
    ``individuals``, ``on`` and ``on_symbol``."""
    level = options.get("replicate_level")
    if level is not None and level not in REPLICATE_LEVELS:
        c.bad(subject, f"replicate_level {level!r} is not one of {list(REPLICATE_LEVELS)}")
    individuals = options.get("individuals")
    if individuals is not None:
        _check_individuals(individuals, types, literals, subject, c)
    generation_letters = {k for k, v in types.items() if v == "generation"}
    for key in ("on", "on_symbol"):
        if key in options and not isinstance(options[key], Mapping):
            c.bad(subject, f"`{key}` is a mapping, got {options[key]!r}")
            return
    if "on" in options:
        _check_on(options["on"], generation_letters, f"{subject}: on", c)
    if "on_symbol" in options:
        ids = set(table.entries) if table is not None else None
        for sid, on in options["on_symbol"].items():
            if ids is not None and sid not in ids:
                c.bad(subject, f"on_symbol names {sid!r}, which is not a symbol of the table")
            if not isinstance(on, Mapping):
                c.bad(subject, f"on_symbol {sid}: a mapping like {{generation: t}}, got {on!r}")
            else:
                _check_on(on, generation_letters, f"{subject}: on_symbol {sid}", c)


def _check_on(on: Any, generation_letters: set[str], where: str, c: "_Collector") -> None:
    """``{generation: <integer | letter | letter+1 | letter-1>}``; the letter is one `for` binds to
    generations."""
    if not isinstance(on, Mapping):
        c.bad(where, f"`on` is a mapping like {{generation: t}}, got {on!r}")
        return
    extra = set(on) - {"generation"}
    if extra:
        c.bad(where, f"unknown key(s) {sorted(extra)} of `on` (only `generation`)")
    if "generation" in on and is_equilibrium(on["generation"]):
        return
    if "generation" in on:
        try:
            letter, _ = parse_generation(on["generation"])
        except ValueError as err:
            c.bad(where, str(err))
            return
        if letter is not None and letter not in generation_letters:
            c.bad(where, f"the generation letter {letter!r} is not bound by `for` to generations "
                  f"(it binds {sorted(generation_letters) or 'none'})")


def _check_individuals(individuals: Any, types: Mapping[str, str | None], literals, subject: str,
                       c: "_Collector") -> None:
    """``individuals: {m: 'm(i)', p: 'p(i)'}``: each letter is a relative of a unit, written as an
    accessor (an origin letter or literal) applied to a unit letter bound by `for` or to a relative
    declared before it."""
    if not isinstance(individuals, Mapping):
        c.bad(subject, f"`individuals` maps a letter to a relative of the unit, like {{m: 'm(i)'}}, "
              f"got {individuals!r}")
        return
    origins = set(literals.get("origin", ())) | {k for k, v in types.items() if v == "origin"}
    known = {k for k, v in types.items() if v == "individual"}
    for letter, expr in individuals.items():
        where = f"`individuals` {letter}"
        if not re.fullmatch(r"[A-Za-z]'*", str(letter)):
            c.bad(subject, f"{where}: the key is one index letter")
            continue
        if letter in types:
            c.bad(subject, f"{where}: the letter is already bound by `for`")
            continue
        node = str(expr).strip()
        depth = []
        while True:
            m = _ACCESSOR_CALL.match(node)
            if not m:
                break
            depth.append(m.group(1))
            node = m.group(2)
        if not depth or not re.fullmatch(r"[A-Za-z]'*", node):
            c.bad(subject, f"{where}: {expr!r} is not a relative of a unit letter (an accessor applied "
                  "to a letter, like 'm(i)' or 'p(m(i))')")
            continue
        if node not in known:
            c.bad(subject, f"{where}: {expr!r} applies an accessor to {node!r}, which is neither an "
                  f"individual letter of `for` nor a relative declared before it (letters: "
                  f"{sorted(known) or 'none'})")
            continue
        bad = [a for a in depth if a not in origins]
        if bad:
            c.bad(subject, f"{where}: {bad[0]!r} is not an accessor (an origin letter of `for` or the "
                  "literals m, p)")
            continue
        known.add(letter)


def _outer_stats(node: Node) -> Iterable[ex.Stat]:
    """The moment operators of an expression that no other operator contains."""
    if isinstance(node, ex.Stat):
        yield node
        return
    for ch in ex.children(node):
        yield from _outer_stats(ch)


def _leaf_symbols(node: Node) -> Iterable[ex.Sym]:
    """The symbols of an expression outside any moment operator (an operator is a scalar)."""
    if isinstance(node, ex.Sym):
        yield node
        return
    if isinstance(node, ex.Stat):
        return
    for ch in ex.children(node):
        yield from _leaf_symbols(ch)


def _centered(node: Node, entries: Mapping[str, Mapping[str, Any]], slots) -> bool:
    """Whether an expression has mean zero by the symbol table's word: a symbol declared
    ``centered: true``; a sum, a negation or a sum of such; a product of one with factors that are
    not unit-level (scalars, site-level quantities); a quotient of one by a scalar."""
    def unit(n: Node) -> bool:
        return _unit_level(n, frozenset(), set(), slots)

    if isinstance(node, ex.Sym):
        return bool(entries.get(node.name, {}).get("centered"))
    if isinstance(node, ex.Sum):
        return _centered(node.body, entries, slots)
    if isinstance(node, ex.Op):
        if node.op == "neg":
            return _centered(node.args[0], entries, slots)
        if node.op == "add":
            return all(_centered(a, entries, slots) for a in node.args)
        if node.op == "mul":
            cen = [a for a in node.args if _centered(a, entries, slots)]
            return len(cen) >= 1 and all(not unit(a) for a in node.args if a not in cen[:1])
        if node.op == "div":
            return _centered(node.args[0], entries, slots) and not unit(node.args[1])
    return False


def _redrawn_by(sym_id: str, level: str, entries: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether a symbol's value changes with the draws of a replicate level (by its psgs binding)."""
    binding = entries.get(sym_id, {}).get("psgs")
    if not isinstance(binding, str):
        return False
    stems = _REDRAWN[level][1]
    cleaned = re.sub(r"_?\{[^}]*\}", "", binding)
    return any(ident == st or ident.startswith(st + "_")
               for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned) for st in stems)


def _ensemble_checks(subject: str, trees: Sequence[Node], options: dict, slots, table, c: "_Collector"
                     ) -> None:
    """A claim at a replicate level other than ``population`` (design 5.8): an ensemble variance or
    covariance of unit-level arguments needs centered arguments, and the regressor of the within-draw
    fit does not depend on what is redrawn."""
    level = options.get("replicate_level") or "population"
    if level == "population" or level not in _REDRAWN or table is None:
        return
    entries = table.entries
    what = _REDRAWN[level][0]
    regressors: list[Node] = []
    for k, tree in enumerate(trees):
        unit_ops = [st for st in _outer_stats(tree)
                    if any(_unit_level(a, frozenset(), set(), slots) for a in st.args)]
        for st in unit_ops:
            if st.stat in _MOMENTS:
                bad = [a for a in st.args if _unit_level(a, frozenset(), set(), slots)
                       and not _centered(a, entries, slots)]
                if bad:
                    c.bad(subject, f"an ensemble {st.stat} (replicate_level {level}) of unit-level "
                          f"arguments is the ensemble mean of their product, which needs centered "
                          f"arguments, but {', '.join(ex.to_text(a) for a in bad)} is not declared "
                          "`centered: true` in the symbol table")
        if unit_ops:                          # the other side's unit-level factors are the regressor
            regressors += [f for f in _factors(trees[1 - k])
                           if _unit_level(f, frozenset(), set(), slots)]
    if options.get("regressor") is not None:
        regressors = [ex.from_json(options["regressor"])]
    names = sorted({sym.name for r in regressors for sym in _leaf_symbols(r)
                    if _redrawn_by(sym.name, level, entries)})
    if names:
        c.bad(subject, f"replicate_level {level} redraws the {what}, but the regressor depends on them "
              f"({', '.join(names)}); a conditional claim's regressor must be fixed across the draws")


def _unit_level(node: Node, bound: frozenset[str], literals: set[str], slots) -> bool:
    """Whether an expression depends on an individual (or pair) index that nothing inside it
    binds: a symbol that fills an individual slot with a free letter. Statistics reduce their
    arguments, so a statistic is a scalar."""
    if isinstance(node, ex.Sym):
        slot = slots.get(node.name, {})
        for placeholder, value in node.indices:
            if slot.get(placeholder) == "individual":
                for tok in _value_tokens(value):
                    if tok not in bound and tok not in literals and len(tok.rstrip("'")) == 1:
                        return True
        return False
    if isinstance(node, ex.Sum):
        return _unit_level(node.body, bound | {node.index}, literals, slots)
    if isinstance(node, (ex.Op, ex.Call)):
        return any(_unit_level(a, bound, literals, slots) for a in node.args)
    return False


def _factors(node: Node) -> list[Node]:
    """The factors of a product (through ``mul``, ``neg`` and a ``div`` by a quantity); any other
    node, a sum included, is one factor."""
    if isinstance(node, ex.Op) and node.op == "mul":
        return [f for a in node.args for f in _factors(a)]
    if isinstance(node, ex.Op) and node.op == "neg":
        return [ex.Num(-1), *_factors(node.args[0])]
    if isinstance(node, ex.Op) and node.op == "div":
        return [*_factors(node.args[0]), ex.div(ex.Num(1), node.args[1])]
    return [node]


def _conditional_options(e, subject, loc, rhs: Node, free, literals, slots, table, c, options) -> None:
    """A conditional claim ``E[a | b] = c`` is judged by regressing ``a`` on the unit-level factors
    of ``c``; the engine's lowering decides them (design 5.8: one implementation, and the compile
    step stores nothing the engine would recompute). An entry's own ``regressor:`` is the stated
    escape for a right side the rule does not read as meant: it is parsed and bound here and
    written to ``options.regressor``, which the lowering honors."""
    given = e.get("regressor")
    if given is None:
        return
    try:
        if isinstance(given, Mapping) and set(given) == {"expr"}:
            tree = ex.parse(str(given["expr"]))
        elif isinstance(given, str) and table is not None:
            results, relations, _ = parse_sides(given, table)
            if relations or len(results) != 1 or results[0].error is not None:
                raise ExprError(str(results[0].error) if results and results[0].error else
                                "give one expression")
            tree = results[0].tree
        else:
            raise ExprError("`regressor` is the document's LaTeX or {expr: ...}")
    except ExprError as err:
        c.add("unparsable_equation", subject, f"regressor: {err}", loc.pos)
        return
    tree, errs = bind_tree(substitute_definitions(tree, c.defs), free, literals, slots)
    for msg in errs:
        c.add("unparsable_equation", subject, f"regressor: {msg}", loc.pos)
    if not errs:
        options["regressor"] = ex.to_json(tree)


def _validate_lowering(plan: Plan, scenarios: Mapping[str, Scenario], lower: Callable, c: "_Collector"
                       ) -> None:
    """Every active quantitative claim that psgs runs (methods ``simulation``, ``self``,
    ``pedigree``) is lowered by the engine's own lowering (passed in as ``lower(plan, claim,
    spec)``, design 5.8): a claim it refuses with ``error`` is an ``unlowerable_claim``. A claim it
    reports ``not_applicable`` or ``not_run`` (a symbol with no psgs binding, or waiting on a
    quantity) compiles. ``spec`` is the toy profile of the first simulation scenario the claim
    lists, for spec values inlined into unit-level expressions."""
    for cl in plan.claims:
        if cl.status != "active" or cl.kind != "quantitative" or cl.lhs is None or cl.rhs is None:
            continue
        if not set(cl.methods) & {"simulation", "self", "pedigree"}:
            continue
        spec = None
        for name in cl.scenarios:
            sc = scenarios.get(name)
            if sc is not None and sc.kind == "simulation" and sc.profiles:
                spec = sc.profiles.get("toy") or next(iter(sc.profiles.values()))
                break
        try:
            lower(plan, cl, spec)
        except Exception as err:                       # the lowering's Refusal, or a bug it hit
            verdict = getattr(err, "verdict", "error")
            if verdict == "error":
                c.add("unlowerable_claim", f"claim {cl.id}", str(getattr(err, "reason", err)),
                      cl.anchor.pos)


def _short(s: str, n: int = 70) -> str:
    s = normalize_space(s)
    return s if len(s) <= n else s[:n - 3] + "..."


def _latex_finding(c: _Collector, subject: str, pos: int, err: LatexError) -> None:
    if err.reason == "undeclared-symbol":
        c.add("unknown_symbol", subject, err.detail, pos)
    else:
        c.add("unparsable_equation", subject, str(err), pos)


def _analyze_definitions(t: Translation, tex: TexDoc, c: _Collector) -> list[dict[str, Any]]:
    out = []
    for d in t.definitions:
        label = d.get("label")
        if not label:
            c.bad("definitions", f"an entry needs a label, got {d!r}")
            continue
        anchor = Anchor("label", str(label))
        loc = _locate(tex, anchor, f"definition {label}", c)
        if loc is None:
            continue
        out.append({"label": str(label), "position": loc.pos, "section": tex.section_name(loc.pos),
                    "anchor": anchor.to_dict(), "quote": loc.text, "reason": d.get("reason")})
    return out


def _coverage(tex: TexDoc, t: Translation, assumption_locs, claim_locs, claims: list[Claim],
              definitions, c: _Collector) -> dict[str, Any]:
    entry_ids = {a.get("box") for a in t.assumptions if "box" in a}
    status_of = {a.get("box"): a.get("status", "active") for a in t.assumptions if "box" in a}
    boxes = tex.boxes
    for b in boxes:
        if b.id not in entry_ids and not tex.in_do_not_edit(b.pos):
            c.add("untranslated_box", b.id, "a box of the document with no entry in the translation",
                  b.pos)
    translated_boxes = {b.id for b in boxes if b.id in entry_ids}
    cov: dict[str, Any] = {
        "boxes": len(boxes),
        "boxes_translated": sum(1 for b in boxes if status_of.get(b.id) == "active"),
        "boxes_todo": sum(1 for b in boxes if status_of.get(b.id) == "todo"),
        "boxes_skip": sum(1 for b in boxes if status_of.get(b.id) == "skip"),
        "boxes_untranslated": sum(1 for b in boxes if b.id not in entry_ids and not tex.in_do_not_edit(b.pos)),
    }
    claim_status = {cl.id: cl.status for cl in claims}
    by_label = {cl.anchor.value: cl for cl in claims if cl.anchor.kind == "label"}
    quote_spans = [(claim_locs[cl.id].pos, claim_locs[cl.id].end) for cl in claims
                   if cl.anchor.kind == "quote" and cl.id in claim_locs]
    def_labels = {d["label"] for d in definitions}
    counts = dict.fromkeys(("displays", "displays_claims", "displays_definitions", "displays_skipped",
                            "displays_in_boxes", "displays_unclassified"), 0)
    for lab in tex.label_displays():
        if tex.in_do_not_edit(lab.pos):
            continue
        counts["displays"] += 1
        d = lab.display
        covered_by_claim = lab.name in by_label or any(d.pos <= a < d.end for a, _ in quote_spans)
        if lab.name in by_label and by_label[lab.name].status == "skip":
            counts["displays_skipped"] += 1
        elif covered_by_claim:
            counts["displays_claims"] += 1
        elif lab.name in def_labels:
            counts["displays_definitions"] += 1
        else:
            box = tex.box_containing(lab.pos)
            if box is not None and box.id in translated_boxes:
                counts["displays_in_boxes"] += 1
            else:
                counts["displays_unclassified"] += 1
                c.add("unclassified_display", lab.name,
                      "a labeled display that is not a claim, a definition, or skipped", lab.pos)
    cov.update(counts)
    todo = [e["id"] for e in t.symbols if e.get("status") == "todo" and "id" in e]
    cov["symbols"] = len([e for e in t.symbols if "id" in e])
    cov["symbols_todo"] = len(todo)
    cov["symbols_todo_ids"] = todo
    cov["claims"] = len(claims)
    cov["claims_active"] = sum(1 for cl in claims if cl.status == "active")
    return cov


def sync(translation: Translation | Mapping[str, Any], tex: TexDoc | str,
         dimensionless: Iterable[str] = (), lock: Mapping[str, Any] | None = None) -> SyncReport:
    """The sync report of a translation against a document (section 5.3). With ``lock`` (the
    loaded ``sync.lock``) it also reports what changed since the lock was accepted."""
    return analyze(translation, tex, dimensionless, lock).report()


# ------------------------------------------------------------------------------------------
# Scenarios and structural verdicts
# ------------------------------------------------------------------------------------------

Evaluator = Callable[[Any, Any], Any]
_ORDER = {"violated": 0, "holds": 1, "by_construction": 2, "assumed": 3, "not_evaluated": 4}


def _evaluate(fn: Evaluator, predicate: Any, spec: Any, where: str) -> dict[str, Any]:
    try:
        res = fn(predicate, spec)
    except CompileError:
        raise
    except Exception as err:                                  # the evaluator's own error types
        raise CompileError(f"{where}: the predicate could not be evaluated: "
                           f"{type(err).__name__}: {err}") from err
    return _normalize_outcome(res, where)


def _normalize_outcome(res: Any, where: str) -> dict[str, Any]:
    d = res if isinstance(res, Mapping) else res.to_dict()
    verdict = d["verdict"]
    verdict = getattr(verdict, "value", verdict)
    if verdict == "not_applicable":
        verdict = "not_evaluated"
    if verdict not in STRUCTURAL_VERDICTS:
        raise CompileError(f"{where}: an evaluator returned the verdict {verdict!r}; expected one of "
                           f"{STRUCTURAL_VERDICTS}")
    return {"verdict": verdict, "because": jsonable(list(d.get("because") or []))}


def _clauses(check: Any) -> list[tuple[Any, Any]]:
    """``(pairs, predicate)`` clauses of a structural or path-model check. A list of ``{pairs:
    all | [relations], predicate}`` is the clauses; anything else is one clause with ``pairs:
    all``."""
    if check is None:
        return []
    if isinstance(check, Mapping) and "predicate" in check:
        check = [check]
    if not isinstance(check, list):
        return [("all", check)]
    out = []
    for cl in check:
        if not isinstance(cl, Mapping) or "predicate" not in cl or set(cl) - {"pairs", "predicate"}:
            raise ValueError(f"a clause is {{pairs: all | [relations], predicate: ...}}, got {cl!r}")
        pairs = cl.get("pairs", "all")
        if pairs != "all" and (isinstance(pairs, str) or not pairs):
            raise ValueError(f"clause pairs is 'all' or a non-empty list of relations, got {pairs!r}")
        out.append((pairs if pairs == "all" else [str(x) for x in pairs], cl["predicate"]))
    return out


def _combine(verdicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One verdict from several: the worst, with the reasons of the clauses that gave it."""
    if len(verdicts) == 1:
        return verdicts[0]
    worst = min((v["verdict"] for v in verdicts), key=_ORDER.__getitem__)
    return {"verdict": worst, "because": [b for v in verdicts if v["verdict"] == worst for b in v["because"]]}


def _merge_profiles(results: Mapping[str, dict[str, Any]], where: str) -> dict[str, Any]:
    """The verdict of a simulation scenario from its profiles. A profile may change sizes, never
    structure, so the verdict must be the same in every profile; otherwise compilation fails."""
    verdicts = {p: r["verdict"] for p, r in results.items()}
    if len(set(verdicts.values())) > 1:
        raise CompileError(f"{where}: the structural verdict differs between profiles {verdicts}; a "
                           "profile may change sizes, not structure")
    return next(iter(results.values()))


_NOT_EVALUATED = {"verdict": "not_evaluated", "because": []}


def _structural_tables(a: Assumption, scenarios: Mapping[str, Scenario], plan: Plan,
                       structural: Evaluator | None, path_model: Evaluator | None):
    """``(full, clauses)`` for an assumption: its verdict over the full domain per scenario, and
    per scenario the evaluated clauses ``[(pairs, verdict)]`` (pairs expanded to relation names,
    or ``"all"``) from which the verdict at a position is rebuilt."""
    full: dict[str, dict[str, Any]] = {}
    tables: dict[str, list[tuple[Any, dict[str, Any]]]] = {}
    for name, sc in scenarios.items():
        where = f"assumption {a.id}, scenario {name}"
        key = {"simulation": "structural", "path_model": "path_model"}.get(sc.kind)
        clauses = _clauses(a.checks.get(key)) if key and a.status == "active" else []
        evaluated = []
        for pairs, pred in clauses:
            if sc.kind == "path_model" and pred == "assumed":
                v = {"verdict": "assumed", "because": []}
            elif sc.kind == "simulation":
                if structural is None:
                    raise CompileError(f"{where}: no `structural` evaluator was passed")
                v = _merge_profiles({p: _evaluate(structural, pred, spec, where)
                                     for p, spec in sc.profiles.items()}, where)
            else:
                if path_model is None:
                    raise CompileError(f"{where}: no `path_model` evaluator was passed")
                v = _evaluate(path_model, pred, sc.spec, where)
            if pairs != "all":
                v = {**v, "because": [{**b, "pairs": list(pairs)} for b in v["because"]]}
            evaluated.append((pairs if pairs == "all" else plan.expand_pairs(pairs), v))
        tables[name] = evaluated
        full[name] = _combine([v for _, v in evaluated]) if evaluated else dict(_NOT_EVALUATED)
    return full, tables


def _verdict_at(evaluated: Sequence[tuple[Any, dict[str, Any]]], except_pairs: Sequence[str],
                full: dict[str, Any]) -> dict[str, Any]:
    """The verdict of an assumption at a position: clauses whose pairs lie entirely inside
    ``except_pairs`` are dropped."""
    keep = [v for pairs, v in evaluated if pairs == "all" or not set(pairs) <= set(except_pairs)]
    if len(keep) == len(evaluated):
        return full
    if not keep:
        return {"verdict": "not_evaluated", "because": [
            {"reason": "every clause of the check is revoked for these pairs", "pairs": list(except_pairs)}]}
    return _combine(keep)


# ------------------------------------------------------------------------------------------
# The compiled plan
# ------------------------------------------------------------------------------------------

def compile_plan(translation: Translation | Mapping[str, Any], tex: TexDoc | str, *,
                 complete: Callable[[dict], dict] | None = None,
                 structural: Evaluator | None = None, path_model: Evaluator | None = None,
                 lower: Callable[[Plan, Claim, Any], Any] | None = None,
                 claim_traits: Callable[[Plan, Claim, Any], Iterable[str]] | None = None,
                 commit: str | None = None, dimensionless: Iterable[str] = ()) -> dict[str, Any]:
    """Compile a translation and its document into the plan JSON (``psgs.plan/1``).

    ``complete``, ``structural`` and ``path_model`` are the functions of the module docstring;
    ``claim_traits(plan, claim, spec)`` names the traits a claim reads in a complete spec (for the
    check of a claim at replicate level ``traits``); ``commit`` is the document's commit, recorded
    in ``document``. Raises :class:`CompileError`
    (with the sync report in ``.report``) when the report has an error.
    """
    an = analyze(translation, tex, dimensionless)
    translation, tex = an.translation, an.tex
    c = _Collector(tex)
    c.findings = an.findings
    if complete is None:
        raise CompileError("compile_plan needs `complete` (popstatgensim.study.complete)")

    relation_sets = translation.relation_sets
    scenarios_raw = copy.deepcopy(translation.scenarios)
    for name, s in scenarios_raw.items():
        if "@" in name:
            c.bad(f"scenario {name}", "'@' is reserved for expanded relation templates")
    uses = [(cl.id, an.claim_for.get(cl.id, {}), cl.scenarios) for cl in an.claims if cl.status == "active"]
    expanded, expansions, new_lists, errs = expand_templates(scenarios_raw, uses, relation_sets)
    for msg in errs:
        c.bad("scenarios", msg)
    for cl in an.claims:
        if cl.id in new_lists:
            cl.scenarios = new_lists[cl.id]

    scenarios: dict[str, Scenario] = {}
    for name, s in expanded.items():
        built = _build_scenario(name, s, complete, c)
        if built is not None:
            scenarios[name] = built

    plan = Plan(assumptions=an.assumptions, claims=an.claims, scenarios=scenarios,
                symbols=_plan_symbols(translation, an.tool_defs), conventions=translation.conventions,
                tolerance=dict(translation.document.get("tolerance") or {}),
                relation_sets=relation_sets)
    _check_redraw_scenarios(plan, expanded, complete, claim_traits, c)
    _check_equilibrium_claims(plan, c)
    if lower is not None:
        _validate_lowering(plan, scenarios, lower, c)
    report = SyncReport(_in_document_order(c.findings), an.coverage)
    if report.errors:
        raise CompileError("the translation has errors:\n" + report.format(), report)
    positions_ok = all(a.anchor.pos is not None for a in plan.assumptions) and \
        all(cl.anchor.pos is not None for cl in plan.claims)
    problems = plan.validate() if positions_ok else ["unresolved anchors"]
    if problems:
        for p in problems:
            c.bad("plan", p)
        inconsistent = SyncReport(_in_document_order(c.findings), an.coverage)
        raise CompileError("the translation is inconsistent:\n" + inconsistent.format(), inconsistent)
    tables = {}
    for a in plan.assumptions:
        a.structural, tables[a.id] = _structural_tables(a, scenarios, plan, structural, path_model)

    d = plan.to_dict()
    for it in d["items"]:
        if it["kind"] != "claim":
            continue
        for entry in it["in_force"]:
            a = plan.assumption(entry["id"])
            entry["structural"] = {sc: _verdict_at(tables[a.id][sc], entry["except_pairs"], a.structural[sc])
                                   for sc in it["scenarios"] if sc in scenarios}
    d["document"] = {
        "notes": jsonable(translation.document.get("notes") or {}),
        "tex": translation.document.get("tex"), "digest": tex.digest, "commit": commit,
        "coverage": jsonable(an.coverage),
        "sync": {"errors": len(report.errors), "warnings": len(report.warnings),
                 "notes": len(report.findings) - len(report.errors) - len(report.warnings)},
        "scenario_templates": jsonable(expansions),
    }
    d["items"].extend({
        "position": df["position"], "section": df["section"], "kind": "definition", "label": df["label"],
        "anchor": df["anchor"], "quote": df["quote"], "status": "active", "reason": df["reason"],
        "scope_as_of": None, "in_force": []} for df in an.definitions)
    d["items"].sort(key=lambda it: it["position"])
    return d


def _check_redraw_scenarios(plan: Plan, raw: Mapping[str, Mapping[str, Any]],
                            complete: Callable[[dict], dict],
                            claim_traits: Callable[[Plan, Claim, Any], Iterable[str]] | None,
                            c: "_Collector") -> None:
    """A claim whose ``replicate_level`` is ``traits`` redraws the effects on fixed genomes, which
    the engine asks of the tool as ``redraw: [traits]`` (design 2.3). The tool redraws the traits
    that can leave the population node and leaves the others (a trait that drives mating or
    fertility, or is correlated with one that does). Two refusals follow, here instead of when the
    claim runs: a scenario in which no trait can be redrawn (the tool's own explanation), and a
    claim that reads, in one of its scenarios, a trait the redraw leaves fixed (it names the trait:
    the ensemble over its draws would have no spread, or measure the wrong thing)."""
    scenarios = plan.scenarios
    for cl in plan.claims:
        if cl.status != "active" or cl.replicate_level != "traits":
            continue
        for sc in cl.scenarios:
            if sc not in scenarios or scenarios[sc].kind != "simulation":
                continue
            for profile, sheet in (raw[sc].get("profiles") or {}).items():
                try:
                    done = complete({**copy.deepcopy(dict(sheet)), "redraw": ["traits"]})
                except Exception as err:                      # the callable's own error types
                    c.bad(f"claim {cl.id}", f"replicate_level traits cannot be used on scenario {sc} "
                          f"(profile {profile}): {err}")
                    break
                if claim_traits is None:
                    continue
                covered = set(done.get("redraw_traits") or ())
                fixed = sorted(set(claim_traits(plan, cl, done)) - covered)
                if fixed:
                    c.bad(f"claim {cl.id}", f"replicate_level traits reads {', '.join(fixed)} in scenario "
                          f"{sc} (profile {profile}), which the redraw does not cover: a trait that "
                          "stays in the population node (it drives mating or fertility, or its effects "
                          "are correlated with those of a trait that does) or has no random effects is "
                          "the same in every draw, so a claim about it needs replicate populations "
                          "(replicate_level: population) instead")
                    break


def _build_scenario(name: str, s: Mapping[str, Any], complete: Callable[[dict], dict],
                    c: _Collector) -> Scenario | None:
    subject = f"scenario {name}"
    kind = s.get("kind", "simulation")
    extra = set(s) - {"kind", "profiles", "replicates", "spec", "description", "title", "generation_origin",
                      "equilibrium"}
    if extra:
        c.bad(subject, f"unknown key(s) {sorted(extra)}")
    try:
        if kind == "simulation":
            profiles = s.get("profiles") or {}
            missing = [p for p in ("toy", "full") if p not in profiles]
            if missing:
                c.bad(subject, f"every simulation scenario has a toy and a full profile; missing {missing}")
                return None
            done = {}
            for p, sheet in profiles.items():
                try:
                    done[p] = complete(copy.deepcopy(dict(sheet)))
                except Exception as err:                      # the callable's own error types
                    c.bad(subject, f"profile {p}: complete failed: {type(err).__name__}: {err}")
                    return None
            sc = Scenario(name, kind, done, s.get("replicates", 1), s.get("description", ""),
                          generation_origin=s.get("generation_origin"), equilibrium=s.get("equilibrium"),
                          title=s.get("title", ""))
            _check_equilibrium_window(sc, done, subject, c)
            phase = sc.generation_origin.get("phase")
            if phase is not None:
                for p, spec in done.items():
                    n = len((spec.get("population") or {}).get("schedule") or [])
                    if phase >= n and n:
                        c.bad(subject, f"generation_origin phase {phase} is not a phase of the {n}-phase "
                              f"schedule of profile {p}")
            return sc
        return Scenario.from_dict(name, {**s, "kind": kind})
    except ValueError as err:
        c.bad(subject, str(err))
        return None


def _check_equilibrium_window(sc: Scenario, profiles: Mapping[str, Mapping[str, Any]], subject: str,
                              c: "_Collector") -> None:
    """The equilibrium window ``t >= from`` must hold at least two generations in every profile (a
    trend needs two), so that the no-trend check can be judged; a scenario built on a pedigree has
    its generation count from the pedigree and is checked when it runs."""
    if sc.equilibrium is None:
        return
    for p, spec in profiles.items():
        pop = spec.get("population") or {}
        if pop.get("pedigree") is not None:
            continue
        schedule = pop.get("schedule") or []
        last = sum(int(ph.get("generations", 0)) for ph in schedule)       # the last absolute generation
        go = sc.generation_origin or {"generation": 0}
        t0 = int(go["generation"]) if "generation" in go else \
            sum(int(ph.get("generations", 0)) for ph in schedule[:int(go["phase"])])
        first = sc.equilibrium_from(p)
        n = (last - t0) - first + 1
        if n < 2:
            c.bad(subject, f"equilibrium from {first}: the window holds {max(n, 0)} "
                  f"generation(s) in profile {p} (the last generation is t = {last - t0}); a no-trend "
                  "check needs at least two")


def _check_equilibrium_claims(plan: Plan, c: "_Collector") -> None:
    """A claim that reads a symbol bound with ``on: {generation: eq}`` (its own, the claim's ``on`` or
    ``on_symbol``) runs only in scenarios that define the equilibrium window."""
    eq_syms = {s.id for s in plan.symbols if is_equilibrium((s.on or {}).get("generation"))}
    for cl in plan.claims:
        if cl.status != "active":
            continue
        trees = [ex.from_json(t) if isinstance(t, Mapping) and "type" in t else t for t in (cl.lhs, cl.rhs)]
        used = {n.name for t in trees if isinstance(t, ex.Node) for n in ex.walk(t) if isinstance(n, ex.Sym)}
        on_sym = cl.options.get("on_symbol") or {}
        by_symbol = {k for k, v in on_sym.items() if isinstance(v, Mapping) and is_equilibrium(v.get("generation"))}
        whole = is_equilibrium((cl.options.get("on") or {}).get("generation"))
        if not (whole or by_symbol or (used & eq_syms)):
            continue
        for sc in cl.scenarios:
            s = plan.scenarios.get(sc)
            if s is not None and s.kind == "simulation" and s.equilibrium is None:
                c.bad(f"claim {cl.id}", f"reads a quantity at equilibrium (on: {{generation: eq}}) but "
                      f"scenario {sc} has no `equilibrium: {{from: t}}`")


def _plan_symbols(t: Translation, tool_defs: Mapping[str, Mapping[str, "_Definition"]] | None = None
                  ) -> list[Symbol]:
    """The plan's symbol table, one entry per id (section 5.7): ``tex`` lists the templates of the
    id, ``indices`` types every letter they use. A tool binding ``{define: ...}`` is written as
    ``{"define": {"tree": <expression tree over symbol ids>, "source": <as written>}}``, the tree
    with the other definitions already substituted in (see :meth:`Plan.substitute_for`)."""
    out = []
    for sid, e in _merged_symbols(t).items():
        bindings: dict[str, Any] = {}
        for k in _BINDING_KEYS:
            if k not in e:
                continue
            d = _tool_define(e[k])
            if d is None:
                bindings[k] = e[k]
            elif sid in (tool_defs or {}).get(k, {}):
                bindings[k] = {"define": {"tree": ex.to_json((tool_defs or {})[k][sid].tree),
                                          "source": jsonable(d)}}
        out.append(Symbol(sid, list(e["tex"]), dict(e["indices"]), bindings, dict(e.get("on") or {}),
                          e.get("size_of"), e.get("kind"), list(e.get("ref") or []),
                          e.get("status", "active"), e.get("reason"), e.get("define"),
                          bool(e.get("centered", False))))
    return out
