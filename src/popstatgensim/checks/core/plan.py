"""The plan model: Assumption, Claim, Scenario, Symbol, Plan, and the scope computation.

Integration design sections 4.5 (scope), 5.5, 5.6 and 5.7. Standard library only (plus the sibling
`records` module for JSON helpers).

Scope
-----
Positions are numbers (a line, or an index in the order of the document); the compile step
resolves every anchor to one (`Plan.resolve_positions`). An assumption is in force at position
`p` when `start < p < end`, where `end` is infinite for `never`, the anchor's position for
`revoked_at` and `until`, and the replacement's own start for `replaced_by`. An item may set
`scope_as_of` to be judged at another position. Nothing in this module decides the user's open
rulings: an assumption may list `conditional_ends`, each a `when` mapping on the plan's
conventions (section 5.6) and an alternative `ends`; the first one whose `when` matches replaces
the default `ends`. "Breaks means revokes" is `when: {breaks: revokes}` with `revoked_at` at the
sentence that says so; "scoped to the section" is `when: {well_behaved_scope: section}` with
`until` at the section's end. With no match the assumption stays in force by the plain rule.

Compiled plan JSON (`schema: psgs.plan/1`, binding for pathMgr and the report)
-------------------------------------------------------------------------------
    {"schema": "psgs.plan/1",
     "document": {...}, "conventions": {...}, "tolerance": {...}, "relation_sets": {...},
     "symbols": [{"id", "tex": [templates], "indices": {}, "bindings": {"psgs": ..., "pathmgr": {...},
                  "spec": ...}, "on": {}, "size_of"?: <index type>}],
     "scenarios": {name: <scenario>},
     "items": [...]}        # in document order

Every item has "position", "section", "kind" ("claim" | "assumption"), "label" (its id), "anchor"
({"kind", "value", "near"?}), "quote", "status" (active | todo | skip), "reason",
"scope_as_of" (a position or null), and "in_force": [{"id", "status"}], the assumptions in force
at the item (computed; readers need not recompute it).

Claim items add "claim_kind" (quantitative | qualitative), "relation", "lhs", "rhs" (expression
trees in the JSON form of `expr.py`, stored opaque), "for", "scenarios", "rests_on", "methods",
"tolerance", "options" (aggregate, mode, ... as the translation gives them, and the keys of design
5.8: `replicate_level` (`population` when absent), `individuals` ({letter: accessor expression of a unit
letter}), `on` and `on_symbol`; see `resolve_on`). A symbol entry also carries "centered" when true.

Assumption items add "assumption_kind" (assumption | approximation | implicit), "statement",
"start" (position), "ends" ({"kind": never | revoked_at | replaced_by | until, "anchor"?, "id"?,
"position"} where "position" is the resolved end, null for never), "conditional_ends",
"checks", "justifies", "expect" ({scenario: holds | violated}), "excluded".

Scenarios have one of three kinds (`SCENARIO_KINDS`):
    simulation   {"kind": "simulation", "profiles": {"toy": spec, "full": spec}, "replicates": n | {level: n},
                  "generation_origin": {"phase": k} | {"generation": g}, "description"?, "title"?}
                                                        # sized: a spec per profile. The document's
                                                        # t = 0 is the generation that first mates under
                                                        # schedule phase k (0-based), or generation g;
                                                        # default {"generation": 0}. A profile may
                                                        # change sizes, never structure.
                  "equilibrium"?: {"from": t | {profile: t}, "tolerance"?: {"rel": r, "abs": a}}
                                                        # the equilibrium window, t >= from in document
                                                        # time (design 4.5): a symbol bound with
                                                        # `on: {generation: eq}` is averaged over it,
                                                        # and a no-trend check is added per quantity
                                                        # (`tolerance`: the drift across the
                                                        # window as a fraction of the quantity).
                                                        # `replicates` is a count of populations or a
                                                        # map per level ({population: 3, traits: 100};
                                                        # levels `population`, `traits`, `founders`;
                                                        # population defaults to 1), or one of
                                                        # these per profile ({toy: {...}, full:
                                                        # {...}}): see `Scenario.counts`.
    pedigree     {"kind": "pedigree", "spec": {...}, "description"?}
    path_model   {"kind": "path_model", "spec": {...}, "description"?}
The two exact kinds have no sizes: validation rejects "profiles" and "replicates" on them.
`Scenario.spec_for(profile)` returns the profile's spec for a simulation and `spec` for an exact kind.
Both exact specs are stored opaque by this model. Their shapes:
    pedigree spec   {"schema": "psgs.pedigree/1",
                     "individuals": [{"id", "generation", "mother"?, "father"?}],
                     "matings"?: [[id, id]]}
    path_model spec {"schema": "pathmgr.path_model/1", "family": g_level | allele_motif | text,
                     "stage": unrolled | equilibrium,
                     "pedigree": {"relation": name} | {"scenario": name},
                     "individuals", "generations_before",
                     "mating": {"copath": {"on", "correlation", "hold"}} | {"copath": null},
                     "n_variants", "n_children", "parameters", "basis", "text"}

Partial revocation. An assumption keeps its single `ends` (the whole domain) and may also have
`partial_ends`, a list of ends each restricted to pairs: `{"kind": "revoked_at" | "until",
"anchor": {...}, "pairs": ["mates"], "position": <where it takes effect>, "when"?: {convention:
value}}`, where `pairs` names relations of the psgs registry or relation sets of `relation_sets`.
Several at different anchors are allowed; the domain only shrinks. An end with `when` applies only
when the plan's conventions match, and `partial_ends` in the compiled plan lists the ones that
apply. In-force stays a function of position: every `in_force` entry is `{"id", "status",
"except_pairs": [...]}`, the union, with set names expanded to relation names, of the partial ends
located before the item (`Plan.except_pairs`); empty means in force for all pairs, and a claim
about pairs of a listed relation does not rest on that assumption. The compiler adds to the
`in_force` entries of a claim item `"structural": {scenario: {"verdict", "because"}}` for the
scenarios the item lists: the assumption's verdict at that position, with the clauses of its
structural check dropped whose pairs lie entirely inside `except_pairs` (see `compile`); the
assumption item's own `structural` stays the verdict over the full domain. An assumption item may
also carry `"provisional": <reason>` (null when settled): the entry stands only until the user
rules or writes more. `"ends"` shows the end that applies under the plan's conventions. Items of
kind `definition` (a labeled display that only defines something) may follow the others; this
reader ignores them. `tolerance` is written with the defaults of `DEFAULT_TOLERANCE` filled in.

An assumption item may also carry "structural": {scenario_name: {"verdict": holds | violated |
by_construction | assumed | not_evaluated, "because": [...]}}, written by the compiler and carried
and round-tripped by this model. Its "checks" may include "path_model": a predicate or the string
"assumed".

Readers are lenient on unknown keys and strict on the ones above.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .records import jsonable

PLAN_SCHEMA = "psgs.plan/1"

ASSUMPTION_KINDS = ("assumption", "approximation", "implicit")
END_KINDS = ("never", "revoked_at", "replaced_by", "until")
RELATIONS = ("=", "≈", "!=", "<", ">")
CLAIM_METHODS = ("simulation", "pedigree", "self", "symbolic")
STATUSES = ("active", "todo", "skip")
SCENARIO_KINDS = ("simulation", "pedigree", "path_model")
EXACT_SCENARIO_KINDS = ("pedigree", "path_model")      # no sizes: one `spec`, no profiles or replicates
STRUCTURAL_VERDICTS = ("holds", "violated", "by_construction", "assumed", "not_evaluated")
#: What a claim's moments may average over (design 5.8): the ordinary replicates (populations), the
#: effect-size draws on fixed genomes (`traits`), or the founder-allele draws on fixed transmissions.
REPLICATE_LEVELS = ("population", "traits", "founders")

# Section 5.6. A plan's `conventions` override these key by key. The user's rulings of 2026-11-30
# (D-0032 to D-0036): "breaks" is a revocation, and Unrelated-mates and Max-MRCAs apply to the
# whole document.
#: Default tolerances (user ruling D-0032, design U3): decisions at `z` standard errors; exact
#: claims within 2% of the predicted value; approximations 5%; quantities predicted to be zero
#: 0.01 in absolute terms, which applies directly only to a dimensionless left side (a `corr` or
#: `fraction`, or a registered function declared dimensionless); any other predicted-zero check
#: gives a scale, `tolerance: {of: <expr>}`, and its band is `zero.abs` times that scale.
#: A plan's `tolerance` overrides these key by key.
DEFAULT_TOLERANCE: dict[str, Any] = {
    "z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05}, "zero": {"abs": 0.01}}

DEFAULT_CONVENTIONS: dict[str, str] = {
    "p_k": "reference_frequency",
    "constant_freq": "realized",
    "V_A0": "genic",
    "expectation": "within_population",
    "M": "all_sites",
    "breaks": "revokes",
    "well_behaved_scope": "document",
    "independence": "first_moments",
    "rho_y": "measured",
}


def _req(d: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in d:
        raise ValueError(f"{what}: missing required field {key!r}")
    return d[key]


@dataclass
class Anchor:
    """A place in the document: `box`, `label`, `quote` or `section`, never a line number.

    `pos` is filled in by the compile step (or by hand in tests) from the located order.
    """

    kind: str
    value: str
    near: str | None = None
    pos: float | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.value}"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "value": self.value}
        if self.near is not None:
            d["near"] = self.near
        if self.pos is not None:
            d["pos"] = self.pos
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Anchor":
        return cls(_req(d, "kind", "anchor"), _req(d, "value", "anchor"), d.get("near"), d.get("pos"))


@dataclass
class End:
    """How an assumption's scope ends. `revoked_at` and `until` carry an anchor, `replaced_by` an id."""

    kind: str = "never"
    anchor: Anchor | None = None
    id: str | None = None
    pairs: list[str] | None = None       # a partial end: only for pairs of these relations or sets
    when: dict[str, str] | None = None   # a partial end that applies only under these conventions

    def __post_init__(self) -> None:
        if self.pairs is not None:
            if self.kind not in ("revoked_at", "until"):
                raise ValueError(f"pairs only goes with revoked_at or until, not {self.kind}")
            if not self.pairs or not all(isinstance(r, str) and r for r in self.pairs):
                raise ValueError("pairs must be a non-empty list of relation or relation-set names")
            self.pairs = list(self.pairs)
        if self.when is not None and self.pairs is None:
            raise ValueError("`when` on an end is only for a partial end (one with pairs)")
        if self.kind not in END_KINDS:
            raise ValueError(f"end kind {self.kind!r} is not one of {END_KINDS}")
        if self.kind in ("revoked_at", "until") and self.anchor is None:
            raise ValueError(f"end {self.kind} needs an anchor")
        if self.kind == "replaced_by" and not self.id:
            raise ValueError("end replaced_by needs an assumption id")

    def to_dict(self, position: float | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        if self.anchor is not None:
            d["anchor"] = self.anchor.to_dict()
        if self.id is not None:
            d["id"] = self.id
        if self.pairs is not None:
            d["pairs"] = list(self.pairs)
        if self.when is not None:
            d["when"] = dict(self.when)
        if position is not None:
            d["position"] = position
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "End":
        a = d.get("anchor")
        fp = d.get("pairs")
        return cls(d.get("kind", "never"), Anchor.from_dict(a) if a else None, d.get("id"),
                   list(fp) if fp is not None else None, d.get("when"))


@dataclass
class ConditionalEnd:
    """An end that applies only when the plan's conventions match `when` (an open ruling as data)."""

    when: dict[str, str]
    ends: End

    def to_dict(self) -> dict[str, Any]:
        return {"when": dict(self.when), "ends": self.ends.to_dict()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ConditionalEnd":
        when = _req(d, "when", "conditional_ends")
        if not when:
            raise ValueError("conditional_ends: `when` must name at least one convention")
        return cls(dict(when), End.from_dict(_req(d, "ends", "conditional_ends")))


_GENERATION = re.compile(r"^\s*(?:(\d+)|([A-Za-z]'*)\s*(?:([+-])\s*(\d+))?)\s*$")


#: The generation selector of a symbol or claim measured over the equilibrium window (design 4.5).
EQUILIBRIUM = "eq"


def is_equilibrium(value: Any) -> bool:
    """Whether an ``on.generation`` is the equilibrium window (``eq``), not a generation."""
    return isinstance(value, str) and value.strip() == EQUILIBRIUM


def parse_generation(value: Any) -> tuple[str | None, int]:
    """A generation of an `on`: an integer (document time) or the claim's generation letter with an
    offset (`t`, `t+1`, `t-1`). Returns ``(letter or None, number)``: ``(None, 3)`` for the generation 3,
    ``("t", 1)`` for `t+1`. Anything else (a word such as `eq`, a float) is a ``ValueError``."""
    if isinstance(value, bool):
        raise ValueError(f"not a generation: {value!r}")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"a generation is not negative, got {value}")
        return None, value
    m = _GENERATION.match(str(value)) if isinstance(value, str) else None
    if not m:
        raise ValueError(f"a generation is an integer, or a generation letter with an offset (t, t+1, "
                         f"t-1), got {value!r}")
    num, letter, sign, off = m.groups()
    if num is not None:
        return None, int(num)
    return letter, (-int(off) if sign == "-" else int(off or 0))


def resolve_on(options: Mapping[str, Any], symbol_id: str | None, symbol_on: Mapping[str, Any] | None
               ) -> dict[str, Any]:
    """Where a leaf is measured (design 5.8), in order of precedence: the claim's `on_symbol` entry
    for the symbol, the symbol's own `on`, the claim's `on`. ``options`` is the claim's options and
    ``symbol_on`` the symbol table entry's `on` (empty or None when it has none). An operator or a leaf
    with no symbol takes the claim's `on`. Generations may still be expressions in the claim's
    generation letter (see :func:`parse_generation`), or ``eq``, the equilibrium window."""
    own = (options.get("on_symbol") or {}).get(symbol_id) if symbol_id is not None else None
    if own:
        return dict(own)
    if symbol_on:
        return dict(symbol_on)
    return dict(options.get("on") or {})


def _common_to_dict(item: Any, kind: str, label: str, anchor: Anchor) -> dict[str, Any]:
    return {
        "position": anchor.pos,
        "section": item.section,
        "kind": kind,
        "label": label,
        "anchor": anchor.to_dict(),
        "quote": item.quote,
        "status": item.status,
        "reason": item.reason,
        "scope_as_of": item.scope_as_of.pos if item.scope_as_of is not None else None,
    }


@dataclass
class Assumption:
    id: str
    anchor: Anchor                                  # where it starts
    kind: str = "assumption"
    statement: str = ""
    ends: End = field(default_factory=End)
    conditional_ends: list[ConditionalEnd] = field(default_factory=list)
    partial_ends: list[End] = field(default_factory=list)    # revocations for some pairs only
    checks: dict[str, Any] = field(default_factory=dict)     # structural / derived / sensitivity
    justifies: list[str] = field(default_factory=list)
    expect: dict[str, str] = field(default_factory=dict)     # scenario -> holds | violated
    structural: dict[str, Any] = field(default_factory=dict)  # scenario -> {"verdict", "because"}
    scope_as_of: Anchor | None = None
    section: str | None = None
    quote: str | None = None
    status: str = "active"
    reason: str | None = None
    excluded: bool = False       # never in force (for example inside a do-not-edit block)
    provisional: str | None = None   # why this entry stands only until the user rules or writes more
    decided_by: str | None = None    # "structural" | "measured": which evidence decides the status
                                     # (None: structural when the entry has a predicate, else measured)

    def __post_init__(self) -> None:
        if self.kind not in ASSUMPTION_KINDS:
            raise ValueError(f"assumption {self.id}: kind {self.kind!r} not in {ASSUMPTION_KINDS}")
        if self.status not in STATUSES:
            raise ValueError(f"assumption {self.id}: status {self.status!r} not in {STATUSES}")
        if self.decided_by is None:
            self.decided_by = "structural" if (
                self.checks.get("structural") or self.checks.get("path_model")) else "measured"
        if self.decided_by not in ("structural", "measured"):
            raise ValueError(f"assumption {self.id}: decided_by {self.decided_by!r} is not "
                             "structural or measured")
        if self.ends.pairs is not None:
            raise ValueError(f"assumption {self.id}: `ends` is for the whole domain; use partial_ends "
                             "for an end restricted to pairs")
        for pe in self.partial_ends:
            if pe.pairs is None or pe.kind not in ("revoked_at", "until"):
                raise ValueError(f"assumption {self.id}: a partial end is revoked_at or until with `pairs`")
        for sc, v in self.expect.items():
            if v not in ("holds", "violated"):
                raise ValueError(f"assumption {self.id}: expect[{sc}] must be holds or violated")
        for sc, v in self.structural.items():
            verdict = v.get("verdict") if isinstance(v, Mapping) else None
            if verdict not in STRUCTURAL_VERDICTS:
                raise ValueError(f"assumption {self.id}: structural[{sc}] verdict must be one of "
                                 f"{STRUCTURAL_VERDICTS}")

    @property
    def start(self) -> float | None:
        return self.anchor.pos

    def _item_dict(self, plan: "Plan") -> dict[str, Any]:
        d = _common_to_dict(self, "assumption", self.id, self.anchor)
        d.update({
            "assumption_kind": self.kind,
            "statement": self.statement,
            "start": self.anchor.pos,
            "ends": plan.effective_end(self).to_dict(_finite(plan.end_position(self))),
            "conditional_ends": [c.to_dict() for c in self.conditional_ends],
            "partial_ends": [e.to_dict(e.anchor.pos) for e in plan.active_partial_ends(self)],
            "checks": jsonable(self.checks),
            "justifies": list(self.justifies),
            "expect": dict(self.expect),
            "structural": jsonable(self.structural),
            "excluded": self.excluded,
            "provisional": self.provisional,
            "decided_by": self.decided_by,
        })
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Assumption":
        sa = d.get("scope_as_of")
        return cls(
            id=_req(d, "label", "assumption item"),
            anchor=_anchor_with_pos(d),
            kind=d.get("assumption_kind", "assumption"),
            statement=d.get("statement", "") or "",
            ends=End.from_dict(d["ends"]) if d.get("ends") else End(),
            conditional_ends=[ConditionalEnd.from_dict(c) for c in d.get("conditional_ends", [])],
            partial_ends=[End.from_dict(e) for e in d.get("partial_ends", [])],
            checks=dict(d.get("checks") or {}),
            justifies=list(d.get("justifies") or []),
            expect=dict(d.get("expect") or {}),
            structural=dict(d.get("structural") or {}),
            scope_as_of=_pos_anchor(sa),
            section=d.get("section"),
            quote=d.get("quote"),
            status=d.get("status", "active"),
            reason=d.get("reason"),
            excluded=bool(d.get("excluded", False)),
            provisional=d.get("provisional"),
            decided_by=d.get("decided_by"),
        )


def _finite(x: float | None) -> float | None:
    return None if x is None or math.isinf(x) else x


def _pos_anchor(pos: Any) -> Anchor | None:
    """`scope_as_of` is stored in the compiled plan as a bare position."""
    return None if pos is None else Anchor("position", str(pos), pos=pos)


def _anchor_with_pos(d: Mapping[str, Any]) -> Anchor:
    a = Anchor.from_dict(_req(d, "anchor", f"item {d.get('label')}"))
    if a.pos is None:
        a.pos = d.get("position")
    return a


@dataclass
class Claim:
    id: str
    anchor: Anchor
    relation: str = "="
    lhs: Any = None                  # expression tree (expr.py JSON), opaque here
    rhs: Any = None
    for_: dict[str, Any] = field(default_factory=dict)       # {"t": "generations", ...}
    scenarios: list[str] = field(default_factory=list)
    rests_on: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)
    kind: str = "quantitative"       # or "qualitative": listed as not checkable
    tolerance: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)    # aggregate, mode, also, ...
    scope_as_of: Anchor | None = None
    section: str | None = None
    quote: str | None = None
    status: str = "active"
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.relation not in RELATIONS:
            raise ValueError(f"claim {self.id}: relation {self.relation!r} not in {RELATIONS}")
        bad = [m for m in self.methods if m not in CLAIM_METHODS]
        if bad:
            raise ValueError(f"claim {self.id}: unknown method(s) {bad}")
        if self.kind not in ("quantitative", "qualitative"):
            raise ValueError(f"claim {self.id}: kind must be quantitative or qualitative")
        if self.status not in STATUSES:
            raise ValueError(f"claim {self.id}: status {self.status!r} not in {STATUSES}")

    @property
    def replicate_level(self) -> str:
        """What the claim's outermost moments average over (`population` unless it says otherwise)."""
        return self.options.get("replicate_level") or "population"

    def _item_dict(self, plan: "Plan") -> dict[str, Any]:
        d = _common_to_dict(self, "claim", self.id, self.anchor)
        d.update({
            "claim_kind": self.kind,
            "relation": self.relation,
            "lhs": jsonable(self.lhs),
            "rhs": jsonable(self.rhs),
            "for": jsonable(self.for_),
            "scenarios": list(self.scenarios),
            "rests_on": list(self.rests_on),
            "methods": list(self.methods),
            "tolerance": jsonable(self.tolerance),
            "options": jsonable(self.options),
        })
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Claim":
        return cls(
            id=_req(d, "label", "claim item"),
            anchor=_anchor_with_pos(d),
            relation=d.get("relation", "="),
            lhs=d.get("lhs"),
            rhs=d.get("rhs"),
            for_=dict(d.get("for") or {}),
            scenarios=list(d.get("scenarios") or []),
            rests_on=list(d.get("rests_on") or []),
            methods=list(d.get("methods") or []),
            kind=d.get("claim_kind", "quantitative"),
            tolerance=dict(d.get("tolerance") or {}),
            options=dict(d.get("options") or {}),
            scope_as_of=_pos_anchor(d.get("scope_as_of")),
            section=d.get("section"),
            quote=d.get("quote"),
            status=d.get("status", "active"),
            reason=d.get("reason"),
        )


@dataclass
class Scenario:
    """A named scenario: a sized simulation (profiles), or an exact pedigree or path model (one spec)."""

    name: str
    kind: str = "simulation"
    profiles: dict[str, Any] = field(default_factory=dict)   # simulation only: {"toy": spec, "full": spec}
    replicates: int | dict[str, int] | None = None           # simulation only (defaults to 1): populations,
                                                             # or a count per replicate level
    description: str = ""
    spec: dict[str, Any] | None = None                       # pedigree and path_model only
    generation_origin: dict[str, int] | None = None          # simulation only (defaults to generation 0)
    equilibrium: dict[str, Any] | None = None                # simulation only: {from: t, tolerance?: {rel, abs}}
    title: str = ""                                          # a short human name ("Random mating"); optional

    def __post_init__(self) -> None:
        if self.kind not in SCENARIO_KINDS:
            raise ValueError(f"scenario {self.name}: kind {self.kind!r} not in {SCENARIO_KINDS}")
        if self.kind in EXACT_SCENARIO_KINDS:
            if self.profiles or self.replicates is not None or self.generation_origin is not None \
                    or self.equilibrium is not None:
                raise ValueError(f"scenario {self.name}: kind {self.kind!r} is exact and takes no "
                                 "profiles, replicates, generation_origin or equilibrium")
            if self.spec is None:
                raise ValueError(f"scenario {self.name}: kind {self.kind!r} needs a spec")
        else:
            if self.spec is not None:
                raise ValueError(f"scenario {self.name}: kind {self.kind!r} takes profiles, not a spec")
            if self.replicates is None:
                self.replicates = 1
            self._check_replicates()
            go = self.generation_origin if self.generation_origin is not None else {"generation": 0}
            if not isinstance(go, Mapping) or len(go) != 1 or next(iter(go)) not in ("phase", "generation") \
                    or isinstance(next(iter(go.values())), bool) \
                    or not isinstance(next(iter(go.values())), int) or next(iter(go.values())) < 0:
                raise ValueError(f"scenario {self.name}: generation_origin is {{phase: k}} or "
                                 f"{{generation: g}} with a non-negative integer, got {go!r}")
            self.generation_origin = dict(go)
            if self.equilibrium is not None:
                self.equilibrium = self._checked_equilibrium(self.equilibrium)

    def _checked_equilibrium(self, eq: Any) -> dict[str, Any]:
        """``{from: t}`` (document time, an integer, or one per profile) with an optional ``tolerance``."""
        if not isinstance(eq, Mapping) or "from" not in eq or set(eq) - {"from", "tolerance"}:
            raise ValueError(f"scenario {self.name}: equilibrium is {{from: t}} (with an optional "
                             f"tolerance: {{rel: r}}), got {eq!r}")
        t = eq["from"]
        if isinstance(t, Mapping):                  # one start per profile, naming every profile
            missing = [p for p in self.profiles if p not in t]
            extra = [p for p in t if self.profiles and p not in self.profiles]
            if not t or missing or extra:
                raise ValueError(f"scenario {self.name}: equilibrium.from per profile must name every "
                                 f"profile and no other (missing {missing}, unknown {extra})")
            bad = [v for v in t.values() if isinstance(v, bool) or not isinstance(v, int)]
        else:
            bad = [t] if isinstance(t, bool) or not isinstance(t, int) else []
        if bad:
            raise ValueError(f"scenario {self.name}: equilibrium.from is an integer generation in "
                             f"document time (or one per profile), got {t!r}")
        out: dict[str, Any] = {"from": {p: int(v) for p, v in t.items()} if isinstance(t, Mapping) else int(t)}
        if eq.get("tolerance") is not None:
            tol = eq["tolerance"]
            if not isinstance(tol, Mapping) or not tol or set(tol) - {"rel", "abs"} or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0 for v in tol.values()):
                raise ValueError(f"scenario {self.name}: equilibrium.tolerance is {{rel: r}} and/or "
                                 f"{{abs: a}} with positive numbers (the drift across the window as a "
                                 f"fraction of the quantity, or in its units), got {tol!r}")
            out["tolerance"] = {k: float(v) for k, v in tol.items()}
        return out

    def equilibrium_from(self, profile: str) -> int:
        """The first generation (document time) of the equilibrium window at a profile."""
        t = self.equilibrium["from"]
        return int(t[profile] if isinstance(t, Mapping) else t)

    @property
    def per_profile(self) -> bool:
        """Whether ``replicates`` gives the counts per profile (``{toy: {...}, full: {...}}``)."""
        r = self.replicates
        return isinstance(r, Mapping) and any(k in (self.profiles or {}) for k in r)

    def _check_replicates(self) -> None:
        if self.per_profile:
            missing = [p for p in self.profiles if p not in self.replicates]
            extra = [p for p in self.replicates if self.profiles and p not in self.profiles]
            if missing or extra:
                raise ValueError(f"scenario {self.name}: replicates per profile must name every profile "
                                 f"and no other (missing {missing}, unknown {extra})")
            self.replicates = {p: self._checked_counts(r, f" of profile {p}")
                               for p, r in self.replicates.items()}
            return
        self.replicates = self._checked_counts(self.replicates, "")

    def _checked_counts(self, r: Any, where: str) -> int | dict[str, int]:
        if isinstance(r, Mapping):
            bad = [k for k in r if k not in REPLICATE_LEVELS]
            if bad:
                raise ValueError(f"scenario {self.name}: replicates{where} has the level(s) {bad}; the "
                                 f"levels are {list(REPLICATE_LEVELS)}")
            r = dict(r)
        counts = list(r.values()) if isinstance(r, Mapping) else [r]
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in counts):
            raise ValueError(f"scenario {self.name}: replicates{where} is a positive integer, or a map "
                             f"from level to a positive integer, got {r!r}")
        return r

    def counts(self, profile: str | None = None) -> dict[str, int]:
        """The count at each level that has one, at a profile (`population` is 1 when the scenario
        does not say); exact scenarios have none. ``replicates`` may be one map for every profile or
        one per profile (design 5.8: ``{toy: {population: 2, traits: 10}, full: {population: 6,
        traits: 100}}``). Per profile with no profile given: the levels every profile counts, each
        at its smallest count."""
        if self.exact:
            return {}
        r = self.replicates
        if self.per_profile:
            if profile is not None:
                if profile not in r:
                    raise KeyError(f"scenario {self.name}: no replicates for profile {profile!r}")
                return self._level_counts(r[profile])
            each = [self._level_counts(v) for v in r.values()]
            common = set.intersection(*(set(c) for c in each))
            return {k: min(c[k] for c in each) for k in common}
        return self._level_counts(r)

    @staticmethod
    def _level_counts(r: Any) -> dict[str, int]:
        if isinstance(r, Mapping):
            return {"population": 1, **{k: int(v) for k, v in r.items()}}
        return {"population": int(r or 1)}

    @property
    def replicate_counts(self) -> dict[str, int]:
        """`counts` with no profile."""
        return self.counts()

    @property
    def population_replicates(self) -> int:
        """The number of populations (no profile): the replicates of the ordinary kind."""
        return self.counts().get("population", 1)

    def studies(self, levels: Sequence[str] = ("population",), profile: str | None = None
                ) -> list[dict[str, Any]]:
        """The studies a scenario's replicates expand into, for claims at the given replicate levels.

        Each is ``{"replicate": r, "draws": {...}}``: ``r`` the population replicate, and ``draws``
        the study spec's ``draws`` entries that differ from the default 0 (``{"traits": d}`` or
        ``{"founders": d}``). A level other than ``population`` multiplies the populations by that
        level's count; a claim at level ``population`` needs only the populations. Studies of different
        levels are the union (the draw 0 of every level is the same study). A level with no count
        in the scenario is a ``ValueError`` (the plan validation reports it before this is reached).
        The counts are the profile's (`counts`).
        """
        counts = self.counts(profile)
        out: list[dict[str, Any]] = []
        for level in (*dict.fromkeys(levels), "population"):
            if level not in REPLICATE_LEVELS:
                raise ValueError(f"unknown replicate level {level!r}")
            if level != "population" and level not in counts:
                raise ValueError(f"scenario {self.name} has no replicate count for level {level!r}")
            n = 1 if level == "population" else counts[level]
            for r in range(counts.get("population", 1)):
                for d in range(n):
                    study = {"replicate": r, "draws": {} if level == "population" or d == 0 else {level: d}}
                    if study not in out:
                        out.append(study)
        return sorted(out, key=lambda st: (st["replicate"], sorted(st["draws"].items())))

    @property
    def exact(self) -> bool:
        return self.kind in EXACT_SCENARIO_KINDS

    def spec_for(self, profile: str) -> Any:
        """The spec to run: the profile's for a simulation, `spec` for an exact kind."""
        if self.exact:
            return self.spec
        if profile not in self.profiles:
            raise KeyError(f"scenario {self.name}: no profile {profile!r}")
        return self.profiles[profile]

    def to_dict(self) -> dict[str, Any]:
        if self.exact:
            d: dict[str, Any] = {"kind": self.kind, "spec": jsonable(self.spec)}
        else:
            d = {"kind": self.kind, "profiles": jsonable(self.profiles), "replicates": self.replicates,
                 "generation_origin": dict(self.generation_origin)}
            if self.equilibrium is not None:
                d["equilibrium"] = jsonable(self.equilibrium)
        if self.description:
            d["description"] = self.description
        if self.title:
            d["title"] = self.title
        return d

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> "Scenario":
        kind = d.get("kind", "simulation")
        if kind in EXACT_SCENARIO_KINDS:
            bad = [k for k in ("profiles", "replicates", "generation_origin", "equilibrium") if k in d]
            if bad:
                raise ValueError(f"scenario {name}: kind {kind!r} must not have {bad}")
            return cls(name, kind, description=d.get("description", ""), title=d.get("title", ""),
                       spec=dict(_req(d, "spec", f"scenario {name}")))
        if "spec" in d:
            raise ValueError(f"scenario {name}: kind {kind!r} must not have 'spec'")
        return cls(name, kind, dict(d.get("profiles") or {}), d.get("replicates", 1),
                   d.get("description", ""), generation_origin=d.get("generation_origin"),
                   equilibrium=d.get("equilibrium"), title=d.get("title", ""))


@dataclass
class Symbol:
    """One entry of the symbol table (section 5.2). Bindings are per tool: psgs, pathmgr, spec."""

    id: str
    tex: list[str]                   # the id's LaTeX templates (an older plan has one string)
    indices: dict[str, str] = field(default_factory=dict)   # the type of every letter the templates use
    bindings: dict[str, Any] = field(default_factory=dict)
    on: dict[str, Any] = field(default_factory=dict)
    size_of: str | None = None       # an index type, for a symbol that is the size of that index set
    kind: str | None = None          # documentary: free text for the report's table of notation
    ref: list[str] = field(default_factory=list)   # documentary: ids in the psgw inventory
    status: str = "active"           # "active" | "todo" (cannot be evaluated yet; see reason)
    reason: str | None = None        # why a todo symbol waits
    define: Any = None               # documentary: the definition as written (already substituted)
    centered: bool = False           # the document's definitions make it mean zero (design 5.8)

    def __post_init__(self) -> None:
        if isinstance(self.tex, str):
            self.tex = [self.tex]
        else:
            self.tex = list(self.tex)

    def tool_define(self, tool: str) -> dict[str, Any] | None:
        """The compiled definition of this symbol for one tool, ``{"tree", "source"}``, or None."""
        b = self.bindings.get(tool)
        if isinstance(b, Mapping) and isinstance(b.get("define"), Mapping) and "tree" in b["define"]:
            return dict(b["define"])
        return None

    def to_dict(self) -> dict[str, Any]:
        d = {"id": self.id, "tex": list(self.tex), "indices": dict(self.indices),
             "bindings": jsonable(self.bindings), "on": jsonable(self.on)}
        if self.size_of is not None:
            d["size_of"] = self.size_of
        if self.kind is not None:
            d["kind"] = self.kind
        if self.ref:
            d["ref"] = list(self.ref)
        if self.status != "active":
            d["status"] = self.status
        if self.reason is not None:
            d["reason"] = self.reason
        if self.define is not None:
            d["define"] = jsonable(self.define)
        if self.centered:
            d["centered"] = True
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Symbol":
        return cls(_req(d, "id", "symbol"), _req(d, "tex", "symbol"), dict(d.get("indices") or {}),
                   dict(d.get("bindings") or {}), dict(d.get("on") or {}), d.get("size_of"),
                   d.get("kind"), list(d.get("ref") or []), d.get("status", "active"), d.get("reason"),
                   d.get("define"), bool(d.get("centered", False)))


def merge_symbols(symbols: Any) -> list[Symbol]:
    """One entry per id: entries of one id (an older plan has one per template) are merged, their
    templates joined and their index types united. Entries that disagree on a binding or on the
    type of a letter are an error."""
    out: dict[str, Symbol] = {}
    for sym in symbols:
        have = out.get(sym.id)
        if have is None:
            out[sym.id] = sym
            continue
        if have.bindings != sym.bindings or have.on != sym.on:
            raise ValueError(f"symbol {sym.id!r} appears twice with different bindings")
        for letter, kind in sym.indices.items():
            if have.indices.setdefault(letter, kind) != kind:
                raise ValueError(f"symbol {sym.id!r}: index letter {letter!r} is {have.indices[letter]!r} "
                                 f"in one entry and {kind!r} in another")
        have.tex.extend(t for t in sym.tex if t not in have.tex)
    return list(out.values())


@dataclass
class Plan:
    """Assumptions, claims, scenarios and symbols, with scope computed from positions."""

    assumptions: list[Assumption] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    symbols: list[Symbol] = field(default_factory=list)
    document: dict[str, Any] = field(default_factory=dict)
    conventions: dict[str, Any] = field(default_factory=dict)
    tolerance: dict[str, Any] = field(default_factory=dict)
    relation_sets: dict[str, Any] = field(default_factory=dict)

    # ---- lookup -------------------------------------------------------------------------

    def assumption(self, id: str) -> Assumption:
        for a in self.assumptions:
            if a.id == id:
                return a
        raise KeyError(f"no assumption {id!r}")

    def claim(self, id: str) -> Claim:
        for c in self.claims:
            if c.id == id:
                return c
        raise KeyError(f"no claim {id!r}")

    def convention(self, name: str) -> Any:
        return self.conventions.get(name, DEFAULT_CONVENTIONS.get(name))

    # ---- positions ----------------------------------------------------------------------

    def substitute_for(self, tool: str, node: Any) -> Any:
        """``node`` (an expression tree) with the symbols that define themselves for ``tool``
        (a binding ``{define: ...}``, section 5.2) replaced by their definitions. Trees in the plan
        are shared by every tool; a tool that has such a symbol reads them through this method."""
        from .compile import _Definition, substitute_definitions
        from . import expr as ex

        defs = {s.id: _Definition(tuple(s.indices), ex.from_json(d["tree"]))
                for s in self.symbols if (d := s.tool_define(tool)) is not None}
        return substitute_definitions(node, defs) if defs else node

    def on_for(self, claim: "Claim", symbol_id: str | None) -> dict[str, Any]:
        """Where the claim measures the leaf ``symbol_id`` (see :func:`resolve_on`)."""
        sym = next((x for x in self.symbols if x.id == symbol_id), None) if symbol_id else None
        return resolve_on(claim.options, symbol_id, sym.on if sym is not None else None)

    def _anchors(self):
        for it in [*self.assumptions, *self.claims]:
            yield it.anchor
            if it.scope_as_of is not None:
                yield it.scope_as_of
        for a in self.assumptions:
            for e in [a.ends, *(c.ends for c in a.conditional_ends), *a.partial_ends]:
                if e.anchor is not None:
                    yield e.anchor

    def resolve_positions(self, positions: Mapping[str, float]) -> None:
        """Set `pos` on every anchor from a map of `Anchor.key` to position (the located order)."""
        for a in self._anchors():
            if a.pos is None:
                if a.key not in positions:
                    raise KeyError(f"anchor {a.key} has no position")
                a.pos = positions[a.key]

    def position_of(self, item: Assumption | Claim) -> float | None:
        """The position an item is judged at: `scope_as_of` if set, else its own."""
        if item.scope_as_of is not None:
            return item.scope_as_of.pos
        return item.anchor.pos

    # ---- scope --------------------------------------------------------------------------

    def effective_end(self, a: Assumption) -> End:
        """The end that applies under this plan's conventions (first matching conditional, else default)."""
        for c in a.conditional_ends:
            if all(self.convention(k) == v for k, v in c.when.items()):
                return c.ends
        return a.ends

    def end_position(self, a: Assumption) -> float:
        """Where `a` stops being in force (infinity for never)."""
        e = self.effective_end(a)
        if e.kind == "never":
            return math.inf
        if e.kind == "replaced_by":
            pos = self.assumption(e.id).start
        else:
            pos = e.anchor.pos
        if pos is None:
            raise ValueError(f"assumption {a.id}: end position is unresolved")
        return pos

    def active_partial_ends(self, a: Assumption) -> list[End]:
        """The partial ends of `a` that apply under this plan's conventions."""
        return [e for e in a.partial_ends
                if all(self.convention(k) == v for k, v in (e.when or {}).items())]

    def expand_pairs(self, names: Sequence[str]) -> list[str]:
        """Relation names for a list of relation or relation-set names (sets are expanded from
        `relation_sets`), without repeats, in order."""
        out: list[str] = []
        for n in names:
            for r in self.relation_sets.get(n, [n]):
                if r not in out:
                    out.append(r)
        return out

    def except_pairs(self, a: Assumption, pos: float) -> list[str]:
        """The relations for which `a`, in force at `pos`, has been revoked by partial ends located
        before `pos`: their union, set names expanded. Empty means in force for all pairs; a claim
        about pairs of a listed relation does not rest on `a`. The domain only shrinks."""
        names: list[str] = []
        for e in self.active_partial_ends(a):
            if e.anchor is not None and e.anchor.pos is not None and pos > e.anchor.pos:
                names.extend(e.pairs)
        return self.expand_pairs(names)

    def interval(self, a: Assumption) -> tuple[float, float]:
        if a.start is None:
            raise ValueError(f"assumption {a.id}: start position is unresolved")
        return a.start, self.end_position(a)

    def in_force_at(self, pos: float) -> list[Assumption]:
        """Assumptions in force at `pos`, in document order: `start < pos < end`, not excluded."""
        out = []
        for a in self.assumptions:
            if a.excluded:
                continue
            lo, hi = self.interval(a)
            if lo < pos < hi:
                out.append(a)
        return sorted(out, key=lambda a: (a.start, a.id))

    def in_force_for(self, item: Assumption | Claim | str) -> list[Assumption]:
        """The set in force at an item, honoring its `scope_as_of`."""
        if isinstance(item, str):
            try:
                item = self.claim(item)
            except KeyError:
                item = self.assumption(item)
        pos = self.position_of(item)
        if pos is None:
            raise ValueError(f"item {item.id}: position is unresolved")
        return self.in_force_at(pos)

    def timeline(self) -> list[dict[str, Any]]:
        """The in-force timeline: one row per assumption with its interval, in document order."""
        rows = []
        for a in sorted(self.assumptions, key=lambda a: (a.start, a.id)):
            lo, hi = self.interval(a)
            e = self.effective_end(a)
            rows.append({"id": a.id, "kind": a.kind, "start": lo, "end": _finite(hi),
                         "end_kind": e.kind, "excluded": a.excluded,
                         "partial_ends": [{"pairs": self.expand_pairs(pe.pairs), "from": pe.anchor.pos}
                                          for pe in self.active_partial_ends(a)]})
        return rows

    # ---- validation ---------------------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of problems (empty when consistent). Needs resolved positions for the scope checks."""
        errs: list[str] = []
        ids = [a.id for a in self.assumptions] + [c.id for c in self.claims]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            errs.append(f"duplicate ids: {sorted(dup)}")
        aids = {a.id for a in self.assumptions}
        for a in self.assumptions:
            for e in [a.ends, *(c.ends for c in a.conditional_ends)]:
                if e.kind == "replaced_by" and e.id not in aids:
                    errs.append(f"{a.id}: replaced_by unknown assumption {e.id!r}")
            for j in a.justifies:
                if j not in aids:
                    errs.append(f"{a.id}: justifies unknown assumption {j!r}")
            for sc in a.expect:
                if sc not in self.scenarios:
                    errs.append(f"{a.id}: expect names unknown scenario {sc!r}")
            for sc in a.structural:
                if sc not in self.scenarios:
                    errs.append(f"{a.id}: structural names unknown scenario {sc!r}")
        for c in self.claims:
            for r in c.rests_on:
                if r not in aids:
                    errs.append(f"{c.id}: rests_on unknown assumption {r!r}")
            for sc in c.scenarios:
                if sc not in self.scenarios:
                    errs.append(f"{c.id}: unknown scenario {sc!r}")
            if c.status == "active" and c.replicate_level != "population":
                for sc in c.scenarios:
                    if sc in self.scenarios and c.replicate_level not in self.scenarios[sc].replicate_counts:
                        errs.append(f"{c.id}: replicate_level {c.replicate_level!r}, but scenario {sc!r} "
                                    f"has no replicate count for that level (`replicates: "
                                    f"{{{c.replicate_level}: n}}`)")
        if not errs:
            try:
                for a in self.assumptions:
                    lo, hi = self.interval(a)
                    if hi <= lo:
                        errs.append(f"{a.id}: ends at {hi} which is not after its start {lo}")
                    for pe in a.partial_ends:
                        if pe.anchor.pos <= lo:
                            errs.append(f"{a.id}: its partial end is at {pe.anchor.pos}, not after its "
                                        f"start {lo}")
            except (ValueError, KeyError) as e:  # unresolved positions
                errs.append(str(e))
        return errs

    # ---- JSON ---------------------------------------------------------------------------

    def items(self) -> list[dict[str, Any]]:
        """All items as compiled-plan dicts, in document order, each with its `in_force`."""
        rows = []
        for it in [*self.assumptions, *self.claims]:
            d = it._item_dict(self)
            pos = self.position_of(it)
            d["in_force"] = [{"id": a.id, "status": a.status, "except_pairs": self.except_pairs(a, pos)}
                             for a in self.in_force_for(it)]
            rows.append(d)
        order = {id(r): i for i, r in enumerate(rows)}
        return sorted(rows, key=lambda r: (r["position"], order[id(r)]))

    def to_dict(self) -> dict[str, Any]:
        problems = self.validate()
        if problems:
            raise ValueError("plan is inconsistent: " + "; ".join(problems))
        return {
            "schema": PLAN_SCHEMA,
            "document": jsonable(self.document),
            "conventions": {**DEFAULT_CONVENTIONS, **jsonable(self.conventions)},
            "tolerance": {**DEFAULT_TOLERANCE, **jsonable(self.tolerance)},
            "relation_sets": jsonable(self.relation_sets),
            "symbols": [s.to_dict() for s in self.symbols],
            "scenarios": {n: s.to_dict() for n, s in self.scenarios.items()},
            "items": self.items(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        if d.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"unsupported plan schema {d.get('schema')!r}")
        assumptions, claims = [], []
        for it in d.get("items", []):
            k = it.get("kind")
            if k == "assumption":
                assumptions.append(Assumption.from_dict(it))
            elif k == "claim":
                claims.append(Claim.from_dict(it))
            # other item kinds (definitions, notes) are ignored by this reader
        return cls(
            assumptions=assumptions, claims=claims,
            scenarios={n: Scenario.from_dict(n, s) for n, s in (d.get("scenarios") or {}).items()},
            symbols=merge_symbols(Symbol.from_dict(s) for s in d.get("symbols", [])),
            document=dict(d.get("document") or {}),
            conventions=dict(d.get("conventions") or {}),
            tolerance=dict(d.get("tolerance") or {}),
            relation_sets=dict(d.get("relation_sets") or {}),
        )

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, **kwargs)

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        return cls.from_dict(json.loads(text))
