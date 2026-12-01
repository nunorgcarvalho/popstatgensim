"""The check engine: compiled plan -> requirements -> executor -> judged result records.

Integration design sections 4.1 to 4.6. A check never simulates: the engine turns a compiled plan
(``psgs.plan/1``, see `checks.core.plan`) into **requirements** (one study spec per simulation
scenario and replicate, holding every quantity any check there needs, plus one per sweep value
and replicate), hands them to an **executor** (`checks.executors`), and **judges** the
measurement records with the pure rules of `checks.core.judge`.

::

    from popstatgensim.checks import engine
    run = engine.Engine(plan_dict, profile="toy")
    studies = run.requirements()                     # what to simulate (check plan)
    records = LocalExecutor().run([s.spec for s in studies])
    results = run.judge(records)                     # result records (check judge)
    results = engine.Engine(plan_dict).run()         # all three, with the local executor

What is judged, per simulation scenario ``S`` of the plan
---------------------------------------------------------
- **Structural** (``check: structural``, ``method: spec``): every assumption *relevant* in ``S``
  with a structural predicate. The verdict is the compiled plan's (``structural[S]``) or, for a
  hand-written plan without one, the predicate evaluated on ``S``'s complete spec.
- **Derived** (``check: derived``, ``method: simulation``): every derived check of a relevant
  assumption, and every target of a sweep run in ``S``.
- **Claims** (``check: derived``): every active quantitative claim with method ``simulation`` or
  ``self`` that lists ``S``. A claim with method ``pedigree`` is ``not_run`` on its pedigree
  scenarios until exact pedigree mode can build a figure pedigree (task Q4); ``symbolic`` is
  pathMgr's; a qualitative claim is ``not_applicable``.
- **Sensitivity** (``check: sensitivity``): every sensitivity block of a relevant assumption
  (or of the scenarios the block names).

An assumption is *relevant* in ``S`` when ``S`` is in its ``expect``, or when it is in force at
(or rested on by) a claim judged in ``S``, or when its check block names ``S`` in
``scenarios``.

Expressions and quantities
--------------------------
A claim's sides are expression trees (`checks.core.expr`). Their leaves become quantity
requests (`quantities`):

- a ``sym`` is looked up in the symbol table by id. Its ``psgs`` binding is a request (text);
  its ``on`` says where it is measured, and a generation given as a letter of the claim's
  ``for`` (``on: {generation: t}``) is measured at every generation, the dimension named by
  that letter. A ``spec`` binding (and no ``psgs`` one) reads the complete spec of each study.
  A symbol with neither binding makes the check ``not_applicable``. The symbol's index
  bindings are applied to its dimensions: a letter renames (``t`` to ``s``), a number selects
  (``t = 0``), ``t+1`` / ``t-1`` shift.
- a bare name that is not in the symbol table is a registered function with no options
  (``N_e``) when one is registered, and a variable of individuals or pairs otherwise.
- a ``stat`` or ``call`` (the plain text route, ``{expr: 'mean(Theta_hat; pairs=mates)'}``) is
  sent as written, measured ``on`` the check's ``on`` option (default `DEFAULT_ON`, the latest
  generation; a study's measurement must name a generation or a cohort). Its
  option ``select=<label>`` is the engine's: it keeps one label of a record indexed by a
  function's components (``hw_departure``'s ``mean_a_kk``) and is not sent.

Leaves are evaluated per replicate on labeled arrays (`expr.evaluate`); labels a record has as
NaN (a generation with no mate pairs) are dropped, and the two sides are judged on the labels
they share in every replicate. With one replicate the within-run standard errors of the leaves
are propagated to first order (independent leaves, no index sums); otherwise the judge uses the
spread across replicates (D-0015).

Options of a check (claims: ``options``; assumption derived checks: the entry's keys):
``aggregate`` (``each`` | ``mean`` | ``rms`` | ``regression``; default ``each``), ``on`` (a
measurement's ``on``, for statistic leaves), ``min`` (sign and inequality claims),
``error_scale`` (an expression measured and reported beside the deviation), ``replicates``
(raises the scenario's count), ``generations`` (a list, or ``{from, to}``: the generation
labels a claim over ``for: {t: generations}`` is judged at; labels are the population's
absolute generations), ``mode: conditional`` with ``also`` and the index set options
(``pairs`` and so on) for conditional claims.

Conditional claims (``mode: conditional``, or a left side ``E[a | b]``): the left side ``a`` is a
unit-level expression and the right side a product ``C * U`` of scalar quantities ``C`` and a
unit-level expression ``U`` (leaves bound to variables). The engine requests
``slope(a ~ U + also...; <index set>)`` and ``sd(...)`` of each regressor, and judges per
replicate the coefficient of ``U`` divided by ``C`` against 1, and the intercept and each
``also`` coefficient, standardized by ``C * sd(U)`` (times ``sd`` of the regressor), against 0.

Scope per relation (D-0034)
---------------------------
A compiled claim's ``in_force`` entries are ``{"id", "status", "except_pairs": [relations],
"structural": {scenario: verdict}}``. An assumption with ``except_pairs`` ``E`` applies to a
result unless every relation the result refers to is in ``E`` (relation sets expanded). "Refers
to" is the relation label of a row when the claim is indexed by relation, otherwise the
``pairs`` of every leaf request of its two sides; a claim about individuals refers to no
relation, so every assumption applies. The diagnosis (`judge.diagnose`) uses only the applicable
assumptions, per row. An assumption's own relation-indexed derived check judges the rows of
relations for which it is out of force at every claim judged in the scenario as information
(flag ``not_in_force``), never as a violation; its status for one claim uses only the rows that
claim's ``except_pairs`` leaves in force. The structural verdict used for a claim is its
``in_force`` entry's (position dependent), else the assumption item's, else the predicate's.

Records
-------
Every result is a `CheckResult` (section 4.6). Its ``tolerance`` is the tolerance used plus
``band``, the half-width it came to (a list over labels when indexed); ``table`` holds one row
per label (or coefficient, or sweep point) with the deviation, its standard error, interval,
verdict and, for claims indexed by relation, the row's ``rests_on`` and ``diagnosis``; an
inconclusive result says in ``messages`` and in each row's ``replicates_needed`` roughly how many
replicates would resolve it. A sensitivity record's ``figure`` (``kind: sweep``) holds, per
target, the curve and ``trips_between``, ``trips_at``, ``margin``, ``own`` and ``own_verdict``.
``provenance.studies`` lists the digests of the studies judged.

Statuses (`judge.assumption_status`) and diagnoses (`judge.diagnose`) are the judge's rules.
`exit_status` is the exit code of ``check run`` and ``check judge`` (section 4.6).
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import executors as _executors
from .core import expr as ex
from .core import judge as J
from .core.plan import Plan
from .core.records import CheckResult, Measurement

__all__ = ["Engine", "EngineError", "Study", "REQUIREMENTS_SCHEMA", "exit_status",
           "requirements_to_dict", "requirements_from_dict", "set_path", "get_path"]

REQUIREMENTS_SCHEMA = "psgs.requirements/1"
#: Where a leaf with no ``on`` (neither the symbol's nor the check's) is measured: the latest
#: generation, the population as it stands at the end of the run.
DEFAULT_ON = {"generation": -1}
_LETTER = re.compile(r"^[A-Za-z][A-Za-z0-9]*'*$")
_OFFSET = re.compile(r"^([A-Za-z][A-Za-z0-9]*'*)\s*([+-])\s*(\d+)$")
_GEN_TYPES = ("generation", "generations")


class EngineError(ValueError):
    """A plan the engine cannot run (malformed, not a verdict)."""


class _Verdict(Exception):
    """Internal: a check cannot be judged; carries the verdict (error, not_applicable) and why."""

    def __init__(self, verdict: str, reason: str) -> None:
        super().__init__(reason)
        self.verdict = verdict
        self.reason = reason


# ------------------------------------------------------------------------------------------
# Spec paths (design section 2.3: dotted, [i], [name=A])
# ------------------------------------------------------------------------------------------

_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(-?\d+)\]|\[([A-Za-z_]\w*)=([^\]]+)\]")


def _tokens(path: str) -> list:
    out, pos = [], 0
    while pos < len(path):
        if path[pos] == ".":
            pos += 1
            continue
        m = _PATH_TOKEN.match(path, pos)
        if not m:
            raise EngineError(f"bad spec path {path!r} at {pos}")
        if m.group(1) is not None:
            out.append(m.group(1))
        elif m.group(2) is not None:
            out.append(int(m.group(2)))
        else:
            out.append((m.group(3), m.group(4)))
        pos = m.end()
    return out


def _step(node: Any, tok: Any, path: str) -> Any:
    if isinstance(tok, str):
        if not isinstance(node, Mapping) or tok not in node:
            raise EngineError(f"spec path {path!r}: no field {tok!r}")
        return node[tok]
    if isinstance(tok, int):
        if not isinstance(node, list) or not -len(node) <= tok < len(node):
            raise EngineError(f"spec path {path!r}: no item [{tok}]")
        return node[tok]
    key, val = tok
    hits = [x for x in (node if isinstance(node, list) else []) if isinstance(x, Mapping)
            and str(x.get(key)) == val]
    if len(hits) != 1:
        raise EngineError(f"spec path {path!r}: [{key}={val}] matches {len(hits)} items")
    return hits[0]


def get_path(spec: Mapping[str, Any], path: str) -> Any:
    """The value at a path of a spec (``population.schedule[-1].mating.assortment.r``)."""
    node: Any = spec
    for tok in _tokens(path):
        node = _step(node, tok, path)
    return node


def set_path(spec: dict, path: str, value: Any) -> dict:
    """Set a path that exists in ``spec`` (a complete spec); a missing path is an error, so
    a typo cannot pass silently. Returns ``spec``."""
    toks = _tokens(path)
    node: Any = spec
    for tok in toks[:-1]:
        node = _step(node, tok, path)
    last = toks[-1]
    _step(node, last, path)                    # must exist
    if isinstance(last, str):
        node[last] = value
    elif isinstance(last, int):
        node[last] = value
    else:
        raise EngineError(f"spec path {path!r}: cannot assign to a selected item")
    return spec


# ------------------------------------------------------------------------------------------
# Checks and leaves
# ------------------------------------------------------------------------------------------

@dataclass
class Leaf:
    """One leaf of a check's trees, resolved to what produces its value."""

    kind: str                                  # measured | spec | unit
    rid: str = ""                              # request id (measured)
    request: dict | None = None                # canonical quantity dict (measured)
    on: dict = field(default_factory=dict)
    dims: dict = field(default_factory=dict)   # record index level -> dimension name
    select: dict = field(default_factory=dict) # record index level -> label kept
    path: str | None = None                    # spec binding
    text: str | None = None                    # unit: variable text for a request
    relations: tuple[str, ...] = ()            # pairs the request ranges over


@dataclass
class Check:
    """A derived check to judge: a claim, or an assumption's derived check, in a scenario."""

    key: str
    subject: dict
    relation: str
    lhs: Any
    rhs: Any
    tolerance: dict | None
    options: dict
    for_: dict
    method: str = "simulation"
    problem: _Verdict | None = None
    leaves: dict = field(default_factory=dict)     # leaf key -> Leaf
    extra: dict = field(default_factory=dict)      # conditional: request ids
    predicted_zero: bool = False

    @property
    def replicates(self) -> int | None:
        r = self.options.get("replicates")
        return int(r) if r is not None else None

    def requests(self) -> list[tuple[str, dict, dict]]:
        out = [(lf.rid, lf.request, lf.on) for lf in self.leaves.values() if lf.kind == "measured"]
        out += list(self.extra.get("requests", []))
        return out


@dataclass
class Study:
    """One study to run: a complete spec, its digest, and what it is for."""

    id: str
    scenario: str
    replicate: int
    spec: dict
    sweep: dict | None = None                  # {"assumption", "index", "value"}

    def to_dict(self) -> dict:
        return {"id": self.id, "scenario": self.scenario, "replicate": self.replicate,
                "sweep": self.sweep, "spec": self.spec}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Study":
        return cls(d["id"], d["scenario"], int(d["replicate"]), dict(d["spec"]), d.get("sweep"))


def requirements_to_dict(studies: Sequence[Study], profile: str) -> dict:
    return {"schema": REQUIREMENTS_SCHEMA, "profile": profile,
            "studies": [s.to_dict() for s in studies]}


def requirements_from_dict(d: Mapping) -> tuple[list[Study], str]:
    if d.get("schema") != REQUIREMENTS_SCHEMA:
        raise EngineError(f"unsupported requirements schema {d.get('schema')!r}")
    return [Study.from_dict(s) for s in d.get("studies", [])], d.get("profile", "toy")


def _tree(side: Any, where: str) -> ex.Node:
    if isinstance(side, (int, float)) and not isinstance(side, bool):
        return ex.Num(side)
    if isinstance(side, str):
        return ex.parse(side)
    if isinstance(side, Mapping):
        if "type" in side:
            return ex.from_json(side)
        if set(side) == {"expr"}:
            return ex.parse(str(side["expr"]))
    raise EngineError(f"{where}: a side is an expression tree, {{expr: text}}, text or a number")


def _stat_leaves(node: ex.Node) -> Iterable[ex.Node]:
    """Leaves of a tree as the engine sees them: symbols, statistics and calls (a statistic's
    own arguments are part of its request, not leaves)."""
    if isinstance(node, (ex.Sym, ex.Stat, ex.Call)):
        yield node
        return
    for c in ex.children(node):
        yield from _stat_leaves(c)


def _option_value(v: Any) -> Any:
    if isinstance(v, (ex.Num, ex.Sym, ex.Op, ex.Sum, ex.Stat, ex.Call)):
        return ex.to_text(v)
    if isinstance(v, tuple):
        return [_option_value(x) for x in v]
    return v


def _canonical_on(on: Mapping) -> str:
    from ..study import canonical_json

    return canonical_json(dict(on)) if on else ""


def _rid(request: dict, on: Mapping) -> str:
    from ..quantities import format as qformat

    text = qformat(request)
    return text + (f" @ {_canonical_on(on)}" if on else "")


# ------------------------------------------------------------------------------------------
# The engine
# ------------------------------------------------------------------------------------------

class Engine:
    """Plan, execute and judge one compiled plan at one profile (see the module notes)."""

    def __init__(self, plan: Mapping[str, Any] | Plan, profile: str = "toy") -> None:
        if isinstance(plan, Plan):
            plan = plan.to_dict()
        self.raw = dict(plan)
        self.plan = Plan.from_dict(self.raw)
        self.profile = profile
        self.policy = J.tolerance_policy(self.plan.tolerance)
        self.z = float(self.policy["z"])
        self.symbols = {s.id: s for s in self.plan.symbols}
        self.items = {it.get("label"): it for it in self.raw.get("items", [])}
        self.relation_sets = self._relation_sets()
        self.sim = {n for n, s in self.plan.scenarios.items() if s.kind == "simulation"}
        self._specs: dict[str, dict] = {}
        self._structural_cache: dict = {}
        self._build()

    # -- plan reading ------------------------------------------------------------------------

    def _relation_sets(self) -> dict[str, tuple[str, ...]]:
        from ..population.relations import RELATION_SETS

        out = {k: tuple(v) for k, v in RELATION_SETS.items()}
        for k, v in (self.plan.relation_sets or {}).items():
            out[k] = tuple(v)
        return out

    def expand(self, names: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for n in names:
            n = str(n).strip()
            if n in self.relation_sets:
                out |= self.expand(self.relation_sets[n])
            elif n:
                out.add(n)
        return out

    def scenario_spec(self, name: str) -> dict:
        """The complete spec of a simulation scenario at this profile (cached)."""
        if name not in self._specs:
            from ..study import complete

            self._specs[name] = complete(self.plan.scenarios[name].spec_for(self.profile))
        return self._specs[name]

    def in_force(self, claim_id: str) -> list[dict]:
        """A claim's in-force entries, normalized to ``{"id", "status", "except_pairs",
        "structural"}`` (computed from positions for a hand-written plan without them)."""
        item = self.items.get(claim_id) or {}
        entries = item.get("in_force")
        if entries is None:
            try:
                entries = [{"id": a.id, "status": a.status} for a in self.plan.in_force_for(claim_id)]
            except (ValueError, KeyError):
                entries = []
        out = []
        for e in entries:
            if isinstance(e, str):
                e = {"id": e}
            out.append({"id": e["id"], "status": e.get("status", "active"),
                        "except_pairs": sorted(self.expand(e.get("except_pairs") or [])),
                        "structural": dict(e.get("structural") or {})})
        return out

    # -- building the checks -----------------------------------------------------------------

    def _build(self) -> None:
        self.claim_runs: list[tuple[Check, str]] = []        # (check, scenario)
        self.records_fixed: list[CheckResult] = []           # verdicts known without running
        self.relevant: dict[str, set[str]] = {a.id: set() for a in self.plan.assumptions}
        for c in self.plan.claims:
            if c.status != "active":
                continue
            if c.kind == "qualitative":
                self.records_fixed.append(CheckResult(
                    {"type": "claim", "id": c.id}, "derived", "simulation", "not_applicable",
                    reason="a qualitative claim is not checkable until it is given an operational form"))
                continue
            methods = [m for m in c.methods if m in ("simulation", "self")]
            if methods:
                sims = [s for s in c.scenarios if s in self.sim]
                if not sims:
                    self.records_fixed.append(CheckResult(
                        {"type": "claim", "id": c.id}, "derived", methods[0], "not_applicable",
                        reason="the claim lists no simulation scenario"))
                for s in sims:
                    chk = self._claim_check(c, "self" if "self" in methods else "simulation")
                    self.claim_runs.append((chk, s))
                    for e in self.in_force(c.id):
                        if e["id"] in self.relevant:
                            self.relevant[e["id"]].add(s)
                    for r in c.rests_on:
                        if r in self.relevant:
                            self.relevant[r].add(s)
            if "pedigree" in c.methods:
                for s in c.scenarios:
                    if self.plan.scenarios.get(s) is not None and self.plan.scenarios[s].kind == "pedigree":
                        self.records_fixed.append(CheckResult(
                            {"type": "claim", "id": c.id}, "derived", "pedigree", "not_run",
                            scenario=s, messages=["exact evaluation on a figure pedigree waits for "
                                                  "quantities to build a pedigree from its spec (Q4)"]))
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            for s in a.expect:
                if s in self.sim:
                    self.relevant[a.id].add(s)
            for kind in ("structural", "derived", "sensitivity"):
                block = a.checks.get(kind)
                blocks = block if isinstance(block, list) else [block]
                for b in blocks:
                    if isinstance(b, Mapping):
                        self.relevant[a.id] |= {s for s in b.get("scenarios", []) if s in self.sim}
        # derived checks of assumptions, per relevant scenario
        self.assumption_runs: list[tuple[Check, str]] = []
        self.sweeps: list[tuple[str, dict, str]] = []          # (assumption, block, scenario)
        targets_needed: dict[str, set[str]] = {}
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            sens = a.checks.get("sensitivity")
            for block in (sens if isinstance(sens, list) else [sens] if sens else []):
                scen = [s for s in block.get("scenarios", sorted(self.relevant[a.id])) if s in self.sim]
                for s in scen:
                    self.sweeps.append((a.id, dict(block), s))
                    for t in block.get("targets", []):
                        targets_needed.setdefault(s, set()).add(t)
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            scen = set(self.relevant[a.id])
            scen |= {s for s, ts in targets_needed.items() if any(self._target_assumption(t) == a.id for t in ts)}
            for k, entry in enumerate(self._derived_entries(a)):
                for s in sorted(scen):
                    self.assumption_runs.append((self._assumption_check(a, k, entry), s))
        self.target_claims = {(t, s) for s, ts in targets_needed.items() for t in ts
                              if self._target_assumption(t) is None}
        for t, s in sorted(self.target_claims):
            if not any(c.subject["id"] == t and sc == s for c, sc in self.claim_runs):
                try:
                    claim = self.plan.claim(t)
                except KeyError:
                    raise EngineError(f"sweep target {t!r} is neither an assumption's derived "
                                      "check nor a claim") from None
                self.claim_runs.append((self._claim_check(claim, "simulation"), s))

    def _target_assumption(self, target: str) -> str | None:
        m = re.match(r"^(.+)\.derived(\[\d+\])?$", target)
        if m and m.group(1) in self.relevant:
            return m.group(1)
        return None

    @staticmethod
    def _derived_entries(a) -> list[dict]:
        d = a.checks.get("derived")
        if d is None:
            return []
        return [dict(x) for x in (d if isinstance(d, list) else [d])]

    def _claim_check(self, c, method: str) -> Check:
        opts = dict(c.options)
        chk = Check(f"claim {c.id}", {"type": "claim", "id": c.id}, c.relation, None, None,
                    dict(c.tolerance) or None, opts, dict(c.for_), method)
        self._prepare(chk, c.lhs, c.rhs)
        return chk

    def _assumption_check(self, a, k: int, entry: dict) -> Check:
        opts = {kk: v for kk, v in entry.items()
                if kk not in ("lhs", "rhs", "relation", "tolerance", "scenarios", "for")}
        chk = Check(f"{a.id}.derived[{k}]", {"type": "assumption", "id": a.id},
                    entry.get("relation", "≈" if a.kind == "approximation" else "="), None, None,
                    entry.get("tolerance"), opts, dict(entry.get("for") or {}))
        self._prepare(chk, entry.get("lhs"), entry.get("rhs"))
        return chk

    def _prepare(self, chk: Check, lhs: Any, rhs: Any) -> None:
        try:
            chk.lhs = _tree(lhs, f"{chk.key}.lhs")
            chk.rhs = _tree(rhs, f"{chk.key}.rhs")
        except (ex.ExprError, EngineError) as e:
            chk.problem = _Verdict("error", f"cannot read the sides: {e}")
            return
        chk.predicted_zero = isinstance(chk.rhs, ex.Num) and chk.rhs.value == 0
        if chk.relation not in ("=", "≈", "!=", "<", ">"):
            chk.problem = _Verdict("error", f"unknown relation {chk.relation!r}")
            return
        try:
            tol = chk.tolerance or J.default_tolerance(self.policy, chk.relation, chk.predicted_zero,
                                                       chk.method)
            if chk.options.get("aggregate") != "regression" and chk.options.get("mode") != "conditional":
                J.band(tol, 1.0, 1.0)
            chk.tolerance = tol
            if self._conditional(chk):
                self._prepare_conditional(chk)
                return
            for node in [*_stat_leaves(chk.lhs), *_stat_leaves(chk.rhs)]:
                key = ex.to_text(node)
                if key not in chk.leaves:
                    lf = self._leaf(node, chk)
                    if lf.kind == "unit":
                        raise _Verdict("error", f"{key} is a variable of individuals or pairs, not "
                                       "a quantity; use it inside a statistic or a conditional claim")
                    chk.leaves[key] = lf
            for name in ("error_scale",):
                if chk.options.get(name):
                    t = _tree(chk.options[name], f"{chk.key}.{name}")
                    for node in _stat_leaves(t):
                        key = ex.to_text(node)
                        if key not in chk.leaves:
                            chk.leaves[key] = self._leaf(node, chk)
                    chk.extra[name] = t
            of = (chk.tolerance or {}).get("of")
            if of:
                t = _tree(of, f"{chk.key}.tolerance.of")
                for node in _stat_leaves(t):
                    key = ex.to_text(node)
                    if key not in chk.leaves:
                        chk.leaves[key] = self._leaf(node, chk)
                chk.extra["of"] = t
        except _Verdict as v:
            chk.problem = v
        except (J.JudgeError, EngineError, ex.ExprError, ValueError) as e:
            chk.problem = _Verdict("error", str(e))

    # -- leaves ------------------------------------------------------------------------------

    def _for_letter(self, chk: Check, types: Sequence[str]) -> str | None:
        hits = [k for k, v in chk.for_.items() if isinstance(v, str) and v in types]
        return hits[0] if len(hits) == 1 else None

    def _relation_letter(self, chk: Check) -> str | None:
        hits = [k for k, v in chk.for_.items() if isinstance(v, str)
                and (v in self.relation_sets or v == "relations")]
        return hits[0] if len(hits) == 1 else None

    def _request(self, request: dict, on: dict, chk: Check, dims: dict, select: dict) -> Leaf:
        from ..quantities import FUNCTIONS, STATISTICS
        from ..quantities import canonical as qcanonical
        from ..quantities.grammar import parse_pairs

        q = qcanonical(request)
        if q["stat"] not in STATISTICS and q["stat"] not in FUNCTIONS:
            raise _Verdict("error", f"psgs has no statistic or registered function {q['stat']!r}")
        rels: tuple[str, ...] = ()
        if "pairs" in q:
            names = [p for p in parse_pairs(q["pairs"]) if isinstance(p, str)]
            rels = tuple(sorted(self.expand(names)))
            if len(names) > 1 or any(n in self.relation_sets for n in names):
                letter = self._relation_letter(chk)
                dims.setdefault("relation", letter or "relation")
        if not on:
            on = dict(DEFAULT_ON)
        if on.get("generation") == "each":
            dims.setdefault("generation", self._for_letter(chk, _GEN_TYPES) or "generation")
        return Leaf("measured", _rid(q, on), q, dict(on), dims, select, relations=rels)

    def _leaf(self, node: ex.Node, chk: Check) -> Leaf:
        if isinstance(node, (ex.Stat, ex.Call)):
            name = node.stat if isinstance(node, ex.Stat) else node.name
            if isinstance(node, ex.Stat) and node.given:
                raise _Verdict("error", f"{ex.to_text(node)}: a conditional expectation is judged "
                               "with mode: conditional")
            opts = {k: _option_value(v) for k, v in node.options}
            select = {}
            if "select" in opts:
                select = {"*": opts.pop("select")}
            request = {"stat": name, "args": [ex.to_text(a) for a in node.args], **opts}
            on = dict(chk.options.get("on") or {})
            return self._request(request, on, chk, {}, select)
        if not isinstance(node, ex.Sym):
            raise EngineError(f"not a leaf: {node!r}")
        sym = self.symbols.get(node.name)
        if sym is None:
            from ..quantities import FUNCTIONS, VARIABLES

            if node.name in VARIABLES:
                return Leaf("unit", text=ex.to_text(node))
            if node.name in FUNCTIONS and not node.indices and node.role is None:
                request = {"stat": node.name, "args": []}
                if node.trait is not None:
                    request["trait"] = node.trait
                return self._request(request, dict(chk.options.get("on") or {}), chk, {}, {})
            raise _Verdict("not_applicable", f"symbol {node.name!r} is not in the symbol table")
        psgs = sym.bindings.get("psgs")
        spec = sym.bindings.get("spec")
        if psgs is None:
            if spec is None:
                raise _Verdict("not_applicable", f"symbol {sym.id!r} has no psgs binding")
            return Leaf("spec", path=str(spec))
        text = str(psgs).strip()
        from ..quantities import FUNCTIONS, STATISTICS, VARIABLES

        if "(" not in text and text not in STATISTICS and text not in FUNCTIONS:
            if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", text):
                return Leaf("unit", text=text)
            raise _Verdict("not_applicable", f"symbol {sym.id!r}: the binding {text!r} is a "
                           "template psgs cannot evaluate yet")
        from ..quantities import parse as qparse

        try:
            request = qparse(text)
        except ValueError as e:
            raise _Verdict("error", f"symbol {sym.id!r}: {e}") from None
        if node.trait is not None:
            request["trait"] = node.trait
        on: dict = {}
        dims: dict = {}
        for k, v in (sym.on or {}).items():
            if k == "generation" and isinstance(v, str) and _LETTER.match(v):
                on["generation"] = "each"
                dims["generation"] = v
            else:
                on[k] = v
        for k, v in (chk.options.get("on") or {}).items():
            on.setdefault(k, v)
        return self._request(request, on, chk, dims, {})

    # -- conditional claims ------------------------------------------------------------------

    def _conditional(self, chk: Check) -> bool:
        return chk.options.get("mode") == "conditional" or (
            isinstance(chk.lhs, ex.Stat) and bool(chk.lhs.given))

    def _unit_text(self, node: ex.Node) -> str:
        """The quantity-grammar text of a unit-level expression (symbols to their variables)."""
        if isinstance(node, ex.Sym):
            sym = self.symbols.get(node.name)
            name = node.name
            if sym is not None:
                b = sym.bindings.get("psgs")
                if not isinstance(b, str) or "(" in b:
                    raise _Verdict("error", f"{node.name}: not bound to a variable")
                name = b
            role = node.role
            if role is None:
                for _, v in node.indices:
                    if v in ("i", "j", "mother", "father"):
                        role = v
            base = name if node.trait is None else f"{node.trait}.{name}"
            return base if role is None else f"{base}[{role}]"
        if isinstance(node, ex.Num):
            return ex.to_text(node)
        if isinstance(node, ex.Op):
            args = [f"({self._unit_text(a)})" for a in node.args]
            sym = {"add": " + ", "mul": " * "}
            if node.op in sym:
                return sym[node.op].join(args)
            if node.op == "div":
                return f"{args[0]} / {args[1]}"
            if node.op == "pow":
                return f"{args[0]} ** {args[1]}"
            if node.op == "neg":
                return f"-{args[0]}"
            return f"{node.op}({self._unit_text(node.args[0])})"
        raise _Verdict("error", f"{ex.to_text(node)} cannot appear in a unit-level expression")

    def _is_unit(self, node: ex.Node) -> bool:
        for n in ex.walk(node):
            if isinstance(n, (ex.Stat, ex.Call, ex.Sum)):
                return False
        syms = [n for n in ex.walk(node) if isinstance(n, ex.Sym)]
        if not syms:
            return False
        return all(self._leaf(s, Check("", {}, "=", None, None, None, {}, {})).kind == "unit"
                   for s in syms)

    def _prepare_conditional(self, chk: Check) -> None:
        lhs = chk.lhs
        index_opts = {}
        if isinstance(lhs, ex.Stat):
            index_opts = {k: _option_value(v) for k, v in lhs.options}
            lhs = lhs.args[0]
        for k in ("pairs", "members", "symmetrize", "where", "by", "trait", "n_pairs", "depth",
                  "seed_key"):
            if k in chk.options:
                index_opts[k] = chk.options[k]
        factors = list(chk.rhs.args) if isinstance(chk.rhs, ex.Op) and chk.rhs.op == "mul" else [chk.rhs]
        unit = [f for f in factors if self._is_unit(f)]
        scalar = [f for f in factors if not self._is_unit(f)]
        if not unit:
            raise _Verdict("error", "a conditional claim needs a unit-level factor on the right side")
        if not self._is_unit(lhs):
            raise _Verdict("error", "the left side of a conditional claim must be unit level")
        u_text = self._unit_text(unit[0] if len(unit) == 1 else ex.mul(*unit))
        also = [self._unit_text(_tree(a, f"{chk.key}.also")) for a in
                (chk.options.get("also") or [])]
        on = dict(chk.options.get("on") or {})
        regressors = [u_text, *also]
        slope = {"stat": "slope", "args": [self._unit_text(lhs), *regressors], **index_opts}
        reqs = []
        sl = self._request(slope, on, chk, {}, {})
        reqs.append((sl.rid, sl.request, sl.on))
        sds = []
        for r in regressors:
            sd = self._request({"stat": "sd", "args": [r], **index_opts}, on, chk, {}, {})
            reqs.append((sd.rid, sd.request, sd.on))
            sds.append(sd.rid)
        c_tree = ex.mul(*scalar) if scalar else ex.Num(1)
        for node in _stat_leaves(c_tree):
            key = ex.to_text(node)
            chk.leaves.setdefault(key, self._leaf(node, chk))
        chk.extra.update(conditional=True, slope=sl.rid, sds=sds, scale=c_tree,
                         regressors=regressors, requests=reqs, relations=sl.relations)

    # -- requirements ------------------------------------------------------------------------

    def checks_in(self, scenario: str) -> list[Check]:
        return [c for c, s in [*self.claim_runs, *self.assumption_runs] if s == scenario
                and c.problem is None]

    def _replicates(self, scenario: str) -> int:
        base = int(self.plan.scenarios[scenario].replicates or 1)
        extra = [c.replicates for c in self.checks_in(scenario) if c.replicates]
        return max([base, *extra])

    @staticmethod
    def _seeded(spec: dict, replicate: int) -> dict:
        seed = spec["population"].get("seed")
        project = seed.get("project", 0) if isinstance(seed, Mapping) else int(seed or 0)
        spec["population"]["seed"] = {"project": int(project), "replicate": int(replicate)}
        return spec

    def _study(self, base: dict, requests: Iterable[tuple[str, dict, dict]], replicate: int,
               scenario: str, sweep: dict | None = None) -> Study:
        from ..study import complete, digest

        spec = self._seeded(copy.deepcopy(base), replicate)
        spec.pop("tool", None)
        seen: dict[str, dict] = {}
        for rid, q, on in requests:
            seen.setdefault(rid, {"id": rid, "quantity": q, "on": dict(on)})
        spec["measurements"] = list(seen.values())
        spec = complete(spec)
        return Study(digest(spec), scenario, replicate, spec, sweep)

    def requirements(self) -> list[Study]:
        """Every study to run: per simulation scenario with checks, its replicates; per sweep,
        its values times its replicates."""
        studies: list[Study] = []
        for s in sorted(self.sim):
            checks = self.checks_in(s)
            if not checks:
                continue
            reqs = [r for c in checks for r in c.requests()]
            base = self.scenario_spec(s)
            for r in range(self._replicates(s)):
                studies.append(self._study(base, reqs, r, s))
        for aid, block, s in self.sweeps:
            try:
                values, paths = self._sweep_values(block)
            except EngineError:
                continue                       # reported when judged
            targets = self._targets(block, s)
            reqs = [r for c in targets for r in c.requests()]
            drv = self._driver(block, s)
            if drv is not None:
                reqs += drv.requests()
            base = self.scenario_spec(s)
            R = int(block.get("replicates") or self._replicates(s))
            for k in range(len(values)):
                spec = copy.deepcopy(base)
                for p in paths:
                    set_path(spec, p, block["parameter"][p][k])
                for r in range(R):
                    studies.append(self._study(spec, reqs, r, s,
                                               {"assumption": aid, "index": k, "value": values[k]}))
        return studies

    def _sweep_values(self, block: Mapping) -> tuple[list, list[str]]:
        param = block.get("parameter")
        if not isinstance(param, Mapping) or not param:
            raise EngineError("a sensitivity block needs parameter: {path: [values]}")
        paths = list(param)
        lens = {len(param[p]) for p in paths}
        if len(lens) != 1:
            raise EngineError("the parameter's paths must have value lists of the same length (zip)")
        return list(param[paths[0]]), paths

    def _targets(self, block: Mapping, scenario: str) -> list[Check]:
        out = []
        for t in block.get("targets", []):
            aid = self._target_assumption(t)
            pool = self.assumption_runs if aid else self.claim_runs
            for c, s in pool:
                if s != scenario:
                    continue
                if aid and c.subject["id"] == aid and (t.endswith(".derived") or c.key == t):
                    out.append(c)
                elif not aid and c.subject["id"] == t:
                    out.append(c)
        return out

    def _driver(self, block: Mapping, scenario: str) -> Check | None:
        if not block.get("driver"):
            return None
        chk = Check(f"driver", {"type": "assumption", "id": "driver"}, "=", None, None,
                    {"abs": 0.0}, {}, {})
        self._prepare(chk, block["driver"], 0)
        return chk if chk.problem is None else None

    # -- execution ---------------------------------------------------------------------------

    def run(self, executor: Any = None) -> list[CheckResult]:
        """Requirements, executor (default: `LocalExecutor`), judge."""
        executor = executor if executor is not None else _executors.LocalExecutor()
        studies = self.requirements()
        records = executor.run([s.spec for s in studies])
        self.measurements = records
        return self.judge(records, studies, getattr(executor, "errors", []))

    # -- judging -----------------------------------------------------------------------------

    def judge(self, records: Iterable[Measurement | Mapping], studies: Sequence[Study] | None = None,
              errors: Sequence[Mapping] = ()) -> list[CheckResult]:
        """Result records from measurement records (pure given the records)."""
        studies = list(studies) if studies is not None else self.requirements()
        by_study: dict[str, dict[str, Measurement]] = {}
        for m in records:
            m = m if isinstance(m, Measurement) else Measurement.from_dict(m)
            sid = (m.provenance or {}).get("study")
            by_study.setdefault(sid, {})[m.id] = m
        self._errors = {(e.get("study"), e.get("id")): e.get("error") for e in errors}
        self._study_index = {s.id: s for s in studies}
        main: dict[str, list[Study]] = {}
        swept: dict[tuple[str, str], dict[int, list[Study]]] = {}
        for s in studies:
            if s.sweep is None:
                main.setdefault(s.scenario, []).append(s)
            else:
                swept.setdefault((s.sweep["assumption"], s.scenario), {}).setdefault(
                    s.sweep["index"], []).append(s)
        self._by_study = by_study
        results: list[CheckResult] = list(self.records_fixed)

        # assumption derived checks first (claims' diagnoses read them)
        self._derived: dict[tuple[str, str], list[dict]] = {}
        derived_records: list[CheckResult] = []
        excluded_by = self._excluded_relations()
        for chk, s in self.assumption_runs:
            res = self._judge_check(chk, s, main.get(s, []),
                                    excluded=excluded_by.get((chk.subject["id"], s), set()))
            self._derived.setdefault((chk.subject["id"], s), []).append(res)
            derived_records.append(self._record(chk, s, res, kind="derived"))
        # sensitivity
        self._sensitivity: dict[tuple[str, str], str] = {}
        sens_records = []
        for aid, block, s in self.sweeps:
            rec = self._judge_sweep(aid, block, s, main.get(s, []), swept.get((aid, s), {}))
            self._sensitivity[(aid, s)] = rec.verdict.value
            sens_records.append(rec)
        # structural
        struct_records = []
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded or a.checks.get("structural") is None and not a.structural:
                continue
            for s in sorted(self.relevant[a.id]):
                rec = self._structural_record(a, s)
                if rec is not None:
                    struct_records.append(rec)
        # assumption expectations on derived and sensitivity records
        for rec in [*derived_records, *sens_records]:
            self._expectation_flags(rec)
        # claims
        claim_records = []
        for chk, s in self.claim_runs:
            res = self._judge_check(chk, s, main.get(s, []))
            claim_records.append(self._claim_record(chk, s, res))
        return results + struct_records + derived_records + sens_records + claim_records

    def _expectation_flags(self, rec: CheckResult) -> None:
        if rec.subject.get("type") != "assumption" or rec.scenario is None:
            return
        try:
            a = self.plan.assumption(rec.subject["id"])
        except KeyError:
            return
        exp = a.expect.get(rec.scenario, "holds")
        v = rec.verdict.value
        if v == "violated":
            rec.flags.append("expected_violation" if exp == "violated" else "unexpected_violation")
        elif v in ("holds", "by_construction") and exp == "violated":
            rec.flags.append("expected_violation_not_seen")

    # -- structural --------------------------------------------------------------------------

    def structural_verdict(self, aid: str, scenario: str, entry: Mapping | None = None) -> dict | None:
        """``{"verdict", "because"}`` of an assumption in a scenario: the in-force entry's, the
        item's, or the predicate evaluated on the scenario's complete spec; None if it has none."""
        def norm(v):
            if v is None:
                return None
            if isinstance(v, str):
                return {"verdict": v, "because": []}
            return {"verdict": v.get("verdict"), "because": list(v.get("because") or [])}

        if entry is not None and scenario in (entry.get("structural") or {}):
            return norm(entry["structural"][scenario])
        a = self.plan.assumption(aid)
        if scenario in a.structural:
            return norm(a.structural[scenario])
        pred = a.checks.get("structural")
        if pred is None:
            return None
        key = (aid, scenario)
        if key not in self._structural_cache:
            self._structural_cache[key] = self._evaluate_predicate(pred, scenario)
        return self._structural_cache[key]

    def _evaluate_predicate(self, pred: Any, scenario: str) -> dict:
        from . import predicates

        clauses = pred if isinstance(pred, list) else [{"predicate": pred}]
        verdicts, because = [], []
        try:
            spec = self.scenario_spec(scenario)
            for cl in clauses:
                p = cl.get("predicate", cl) if isinstance(cl, Mapping) and "predicate" in cl else cl
                out = predicates.evaluate(p, spec)
                verdicts.append(out.verdict.value)
                because.extend(out.because)
        except Exception as e:  # noqa: BLE001 - a malformed predicate is an error verdict
            return {"verdict": "error", "because": [{"reason": f"{type(e).__name__}: {e}"}]}
        order = ["violated", "not_applicable", "holds", "by_construction"]
        v = next((o for o in order if o in verdicts), "holds")
        if v == "holds" and verdicts and all(x == "by_construction" for x in verdicts):
            v = "by_construction"
        return {"verdict": v, "because": because}

    def _structural_record(self, a, scenario: str) -> CheckResult | None:
        sv = self.structural_verdict(a.id, scenario)
        if sv is None or sv["verdict"] in (None, "not_evaluated"):
            return None
        v = sv["verdict"]
        if v == "assumed":
            return None
        reason = None
        if v == "not_applicable":
            reason = "; ".join(str(b.get("reason", b)) for b in sv["because"]) or "no reason given"
        rec = CheckResult({"type": "assumption", "id": a.id}, "structural", "spec", v,
                          scenario=scenario, profile=self.profile, table=list(sv["because"]),
                          reason=reason,
                          messages=[f"{b.get('path', '')}: {b.get('reason', '')}".strip(": ")
                                    for b in sv["because"] if isinstance(b, Mapping)],
                          figure=None)
        self._expectation_flags(rec)
        return rec

    # -- relations ---------------------------------------------------------------------------

    def _excluded_relations(self) -> dict[tuple[str, str], set[str]]:
        """Per (assumption, scenario): relations out of force at every claim judged there."""
        acc: dict[tuple[str, str], set[str] | None] = {}
        for chk, s in self.claim_runs:
            for e in self.in_force(chk.subject["id"]):
                k = (e["id"], s)
                ex_ = set(e["except_pairs"])
                acc[k] = ex_ if acc.get(k) is None else acc[k] & ex_
        return {k: v for k, v in acc.items() if v}

    def _check_relations(self, chk: Check) -> set[str]:
        rels = set(chk.extra.get("relations") or ())
        for lf in chk.leaves.values():
            rels |= set(lf.relations)
        return rels

    # -- one check ---------------------------------------------------------------------------

    def _values(self, chk: Check, studies: Sequence[Study]) -> tuple[list, list]:
        """Per replicate: (env mapping leaf key -> (Labeled value, Labeled se or None), study)."""
        envs, used = [], []
        for st in studies:
            ms = self._by_study.get(st.id, {})
            env = {}
            for key, lf in chk.leaves.items():
                env[key] = self._leaf_value(lf, ms, st)
            envs.append(env)
            used.append(st)
        return envs, used

    def _missing(self, rid: str, st: Study) -> _Verdict:
        err = self._errors.get((st.id, rid))
        if err:
            return _Verdict("error", f"{rid}: {err}")
        return _Verdict("error", f"no measurement record for {rid} (replicate {st.replicate})")

    def _leaf_value(self, lf: Leaf, ms: Mapping[str, Measurement], st: Study):
        if lf.kind == "spec":
            try:
                v = get_path(st.spec, lf.path)
            except EngineError as e:
                raise _Verdict("error", str(e)) from None
            return ex.Labeled.of(float(v)), ex.Labeled.of(0.0)
        m = ms.get(lf.rid)
        if m is None:
            raise self._missing(lf.rid, st)
        return _labeled(m, lf)

    def _bind(self, node: ex.Sym, val: ex.Labeled) -> ex.Labeled:
        for letter, bound in node.indices:
            if letter not in val.dims:
                continue
            if _LETTER.match(bound):
                if bound != letter:
                    val = _rename(val, letter, bound)
                continue
            m = _OFFSET.match(bound)
            if m:
                target, sign, k = m.group(1), m.group(2), int(m.group(3))
                shift = k if sign == "+" else -k
                labels = val.labels[letter] - shift
                val = ex.Labeled(val.values, val.dims, {**val.labels, letter: labels})
                if target != letter:
                    val = _rename(val, letter, target)
                continue
            try:
                label = int(bound)
            except ValueError:
                raise _Verdict("error", f"{ex.to_text(node)}: cannot bind {letter}={bound}") from None
            val = val.sel(letter, label)
        return val

    def _evaluate(self, tree: ex.Node, env: Mapping, perturb: tuple[str, float] | None = None):
        def resolve(node):
            key = ex.to_text(node)
            if key not in env:
                raise _Verdict("error", f"no value for {key}")
            v, se = env[key]
            if perturb is not None and perturb[0] == key and se is not None:
                v = v.binary(se, lambda a, b: a + perturb[1] * b)
            return self._bind(node, v) if isinstance(node, ex.Sym) else v

        with np.errstate(divide="ignore", invalid="ignore"):
            return ex.evaluate(tree, resolve)

    def _propagated_se(self, tree: ex.Node, env: Mapping, base: ex.Labeled) -> ex.Labeled | None:
        """First-order within-run standard error of a tree (one replicate)."""
        if any(isinstance(n, ex.Sum) for n in ex.walk(tree)):
            return None
        total = None
        for node in {ex.to_text(n): n for n in _stat_leaves(tree)}.values():
            key = ex.to_text(node)
            v, se = env[key]
            if se is None:
                return None
            if not np.any(se.values):
                continue
            h = 1e-6
            up = self._evaluate(tree, env, (key, h))
            term = up.binary(base, lambda a, b: ((a - b) / h) ** 2)
            total = term if total is None else total.binary(term, np.add)
        if total is None:
            return base.unary(lambda a: np.zeros_like(a, dtype=float))
        return total.unary(np.sqrt)

    def _judge_check(self, chk: Check, scenario: str, studies: Sequence[Study],
                     excluded: set[str] = frozenset()) -> dict:
        """Judge one check on a scenario's replicate studies. Returns a result dict."""
        if chk.problem is not None:
            return {"verdict": chk.problem.verdict, "reason": chk.problem.reason, "messages": []}
        if not studies:
            return {"verdict": "not_run", "reason": None,
                    "messages": [f"no study was run for scenario {scenario!r}"]}
        try:
            if chk.extra.get("conditional"):
                return self._judge_conditional(chk, studies)
            envs, used = self._values(chk, studies)
            lhs = [self._evaluate(chk.lhs, e) for e in envs]
            rhs = [self._evaluate(chk.rhs, e) for e in envs]
            wse = None
            if len(envs) == 1:
                sl = self._propagated_se(chk.lhs, envs[0], lhs[0])
                sr = self._propagated_se(chk.rhs, envs[0], rhs[0])
                if sl is not None and sr is not None:
                    wse = sl.binary(sr, lambda a, b: np.sqrt(a ** 2 + b ** 2))
            scale = None
            if "of" in chk.extra:
                scale = [self._evaluate(chk.extra["of"], e) for e in envs]
            err_scale = None
            if "error_scale" in chk.extra:
                err_scale = [self._evaluate(chk.extra["error_scale"], e) for e in envs]
            return self._judge_arrays(chk, lhs, rhs, scale, wse, err_scale, excluded, used)
        except _Verdict as v:
            return {"verdict": v.verdict, "reason": v.reason, "messages": []}
        except (J.JudgeError, ex.ExprError) as e:
            return {"verdict": "error", "reason": str(e), "messages": [str(e)]}

    def _judge_arrays(self, chk, lhs, rhs, scale, wse, err_scale, excluded, used) -> dict:
        keep = chk.options.get("generations")
        if keep is not None:
            gdim = self._for_letter(chk, _GEN_TYPES) or "generation"
            lhs = [_restrict(v, gdim, keep) for v in lhs]
            rhs = [_restrict(v, gdim, keep) for v in rhs]
            scale = None if scale is None else [_restrict(v, gdim, keep) for v in scale]
            wse = None if wse is None else _restrict(wse, gdim, keep)
        dims, labels, L, R, S = _stack(lhs, rhs, scale)
        W = None
        if wse is not None:
            W = _flatten(wse, dims, labels)
        rel_dims = [d for d in dims if d == "relation" or d == self._relation_letter(chk)]
        res: dict[str, Any] = {"dims": dims, "studies": [s.id for s in used], "messages": []}
        if not dims:
            d, s, Rn = J.deviation(L[:, 0], R[:, 0], None if W is None else float(W[0]))
            tol = float(J.band(chk.tolerance, R[:, 0].mean(), None if S is None else S[:, 0].mean()))
            j = J.judge_interval(d, s, tol, self.z, chk.relation,
                                 minimum=float(chk.options.get("min", 0.0)), replicates=Rn)
            res.update(verdict=j.verdict, flags=list(j.flags), deviation=d, se=s,
                       z=j.z_score, band=tol, confidence_z=self.z, lhs=float(L[:, 0].mean()),
                       rhs=float(R[:, 0].mean()), replicates=Rn, messages=list(j.messages),
                       replicates_needed=j.replicates_needed,
                       rows=[{"label": None, "lhs": float(L[:, 0].mean()),
                              "rhs": float(R[:, 0].mean()), **j.row()}],
                       figure={"kind": "interval", "data": {"deviation": d, "se": s, "band": tol,
                                                             "confidence_z": self.z}})
        else:
            agg = chk.options.get("aggregate") or "each"
            excl = None
            if rel_dims and excluded:
                pos = dims.index(rel_dims[0])
                excl = [(_as_tuple(lab)[pos] in excluded) for lab in labels]
            out = J.judge_indexed(L, R, labels, relation=chk.relation, tolerance=chk.tolerance,
                                  z=self.z, aggregate=agg, scale=S, within_se=W,
                                  minimum=float(chk.options.get("min", 0.0)), excluded=excl)
            for row in out["rows"]:
                row["label"] = _plain_label(row["label"])
            res.update(verdict=out["verdict"], flags=list(out["flags"]), deviation=out["deviation"],
                       se=out["se"], band=out["tolerance"], confidence_z=out["z"],
                       lhs=out["lhs"], rhs=out["rhs"], replicates=L.shape[0],
                       replicates_needed=out["replicates_needed"], rows=out["rows"],
                       messages=list(out["messages"]))
            if isinstance(out["deviation"], (int, float)) and out.get("se"):
                res["z"] = out["deviation"] / out["se"]
            kind = "scatter" if agg == "regression" else (
                "series" if dims and dims[0] in ("generation", self._for_letter(chk, _GEN_TYPES))
                and len(dims) == 1 else "forest")
            res["figure"] = {"kind": kind, "data": {
                "dims": dims, "labels": [_plain_label(x) for x in labels],
                "lhs": L.mean(axis=0).tolist(), "rhs": R.mean(axis=0).tolist(),
                "rows": [{k: r.get(k) for k in ("label", "deviation", "se", "tolerance", "verdict")}
                         for r in out["rows"]]}}
        res["rel_dims"] = rel_dims
        if res.get("verdict") == "inconclusive" and res.get("replicates_needed"):
            res["messages"].append(f"about {res['replicates_needed']} replicates would resolve it "
                                   f"(now {L.shape[0]})")
        if L.shape[0] == 1 and W is not None:
            res["messages"].append("one replicate: within-run standard errors propagated to first "
                                   "order, the two sides taken as independent")
        if err_scale is not None:
            vals = [float(np.nanmean(np.asarray(e.values, dtype=float))) for e in err_scale]
            res["error_scale"] = float(np.mean(vals))
            res["messages"].append(f"expected error scale {chk.options['error_scale']}: "
                                   f"{res['error_scale']:.4g}")
        return res

    def _judge_conditional(self, chk: Check, studies: Sequence[Study]) -> dict:
        values: dict[str, list] = {"slope": [], "intercept": []}
        regs = chk.extra["regressors"]
        for a in regs[1:]:
            values[f"also {a}"] = []
        ses: dict[str, float] = {}
        used = []
        for st in studies:
            ms = self._by_study.get(st.id, {})
            sl = ms.get(chk.extra["slope"])
            if sl is None:
                raise self._missing(chk.extra["slope"], st)
            sds = []
            for rid in chk.extra["sds"]:
                m = ms.get(rid)
                if m is None:
                    raise self._missing(rid, st)
                sds.append(float(np.asarray(m.value, dtype=float).ravel()[0]))
            env = {k: self._leaf_value(lf, ms, st) for k, lf in chk.leaves.items()}
            c = self._evaluate(chk.extra["scale"], env)
            if c.dims:
                raise _Verdict("error", "the scalar factor of a conditional claim must be a scalar")
            c = c.item()
            coef = np.asarray(sl.value, dtype=float).ravel()
            cse = np.asarray(sl.se if sl.se is not None else [np.nan] * coef.size, dtype=float).ravel()
            values["slope"].append(coef[1] / c)
            values["intercept"].append(coef[0] / (c * sds[0]))
            ses = {"slope": cse[1] / abs(c), "intercept": cse[0] / abs(c * sds[0])}
            for k, a in enumerate(regs[1:], start=2):
                values[f"also {a}"].append(coef[k] * sds[k - 1] / (c * sds[0]))
                ses[f"also {a}"] = cse[k] * sds[k - 1] / abs(c * sds[0])
            used.append(st)
        tol = chk.tolerance or {}
        width = float(tol.get("rel", tol.get("abs", 0.05)))
        targets = {k: (1.0 if k == "slope" else 0.0) for k in values}
        verdict, rows = J.judge_coefficients(values, targets, {k: width for k in values}, self.z,
                                             ses if len(used) == 1 else None)
        needs = [r["replicates_needed"] for r in rows if r["replicates_needed"]]
        return {"verdict": verdict, "flags": [], "deviation": rows[0]["deviation"],
                "se": rows[0]["se"], "z": rows[0]["z_score"], "band": width,
                "confidence_z": rows[0]["confidence_z"], "lhs": rows[0]["value"], "rhs": 1.0,
                "replicates": len(used), "rows": rows, "dims": [], "rel_dims": [],
                "replicates_needed": max(needs) if verdict == "inconclusive" and needs else None,
                "studies": [s.id for s in used],
                "messages": [f"conditional: slope of {regs[0]} over the scalar factor against 1; "
                             "intercept and extra regressors, standardized, against 0"],
                "figure": {"kind": "forest", "data": {"rows": rows}}}

    # -- records -----------------------------------------------------------------------------

    def _record(self, chk: Check, scenario: str, res: Mapping, kind: str = "derived") -> CheckResult:
        v = res["verdict"]
        reason = res.get("reason") if v == "not_applicable" else None
        msgs = list(res.get("messages") or [])
        if v == "error" and res.get("reason"):
            msgs.insert(0, res["reason"])
        tol = dict(chk.tolerance) if chk.tolerance else None
        if tol is not None and res.get("band") is not None:
            tol["band"] = res["band"]
        table = [dict(r) for r in res.get("rows") or []]
        if res.get("error_scale") is not None:
            for r in table:
                r["error_scale"] = res["error_scale"]
        return CheckResult(
            dict(chk.subject), kind, chk.method, v, scenario=scenario, profile=self.profile,
            flags=list(res.get("flags") or []), lhs=res.get("lhs"), rhs=res.get("rhs"),
            deviation=res.get("deviation"), se=res.get("se"), z=res.get("z"), tolerance=tol,
            confidence_z=res.get("confidence_z"), replicates=res.get("replicates"),
            table=table, figure=res.get("figure"), messages=msgs, reason=reason,
            provenance={"studies": list(res.get("studies") or []), "tool": _tool(),
                        "check": chk.key})

    def _status(self, aid: str, scenario: str, entry: Mapping | None, except_pairs: set[str]) -> str:
        sv = self.structural_verdict(aid, scenario, entry)
        derived = []
        for res in self._derived.get((aid, scenario), []):
            derived.append(_verdict_without(res, except_pairs))
        return J.assumption_status(None if sv is None else sv["verdict"], derived,
                                   self._sensitivity.get((aid, scenario)))

    def _claim_record(self, chk: Check, scenario: str, res: dict) -> CheckResult:
        rec = self._record(chk, scenario, res)
        if chk.subject["type"] != "claim":
            return rec
        claim = self.plan.claim(chk.subject["id"])
        entries = {e["id"]: e for e in self.in_force(claim.id) if e["status"] == "active"}
        refs_all = self._check_relations(chk)
        rel_dims = res.get("rel_dims") or []
        dims = res.get("dims") or []
        rows = rec.table

        def refs_of(row) -> set[str]:
            if rel_dims and row.get("label") is not None:
                lab = _as_tuple(row["label"])
                return self.expand([lab[dims.index(rel_dims[0])]])
            return refs_all

        def applies(aid: str, refs: set[str]) -> bool:
            e = entries.get(aid)
            if e is None:
                return True
            E = set(e["except_pairs"])
            return not (refs and refs <= E)

        def statuses(refs: set[str]) -> dict[str, str]:
            out = {}
            for aid in claim.rests_on:
                if not applies(aid, refs):
                    continue
                e = entries.get(aid)
                out[aid] = self._status(aid, scenario, e, set(e["except_pairs"]) if e else set())
            return out

        expected = {aid: self.plan.assumption(aid).expect.get(scenario, "holds")
                    for aid in claim.rests_on if aid in self.relevant}
        record_refs = set().union(*(refs_of(r) for r in rows)) if (rel_dims and rows) else refs_all
        rec.in_force = [aid for aid in entries if applies(aid, record_refs)]
        rec.rests_on = statuses(record_refs)
        # admissibility: an applicable in-force assumption violated structurally
        broken = []
        for aid in rec.in_force:
            sv = self.structural_verdict(aid, scenario, entries[aid])
            if sv is not None and sv["verdict"] == "violated":
                broken.append(aid)
        if broken:
            rec.flags.append("violation_study")
            rec.messages.append("not admissible: structurally violated in this scenario: "
                                + ", ".join(broken))
        excluded_somewhere = sorted(aid for aid in entries if not applies(aid, record_refs)
                                    or entries[aid]["except_pairs"])
        for aid in excluded_somewhere:
            ep = entries[aid]["except_pairs"]
            if ep:
                rec.messages.append(f"{aid} is not in force for the pairs {', '.join(ep)} here")
        # diagnosis, per row when indexed by relation
        if rel_dims and len(rows) > 1:
            diags = []
            for row in rows:
                st = statuses(refs_of(row))
                d, f = J.diagnose(row.get("verdict"), st, expected)
                row["diagnosis"] = d
                row["rests_on"] = st
                if f:
                    row["flags"] = list(row.get("flags") or []) + f
                diags.append((row.get("verdict"), d, f))
            rec.diagnosis, flags = _record_diagnosis(rec.verdict.value, diags)
        else:
            d, flags = J.diagnose(rec.verdict.value, rec.rests_on, expected)
            rec.diagnosis = d
        rec.flags.extend(f for f in flags if f not in rec.flags)
        if rec.diagnosis is not None:
            from .core.records import Diagnosis

            rec.diagnosis = Diagnosis(rec.diagnosis)
        return rec

    # -- sweeps ------------------------------------------------------------------------------

    def _judge_sweep(self, aid: str, block: Mapping, scenario: str, main: Sequence[Study],
                     swept: Mapping[int, list[Study]]) -> CheckResult:
        subject = {"type": "assumption", "id": aid}
        try:
            values, paths = self._sweep_values(block)
        except EngineError as e:
            return CheckResult(subject, "sensitivity", "simulation", "error", scenario=scenario,
                               profile=self.profile, messages=[str(e)])
        targets = self._targets(block, scenario)
        if not targets:
            return CheckResult(subject, "sensitivity", "simulation", "error", scenario=scenario,
                               profile=self.profile,
                               messages=[f"no target of {block.get('targets')} runs in {scenario}"])
        try:
            own = get_path(self.scenario_spec(scenario), paths[0])
        except EngineError:
            own = None
        driver = self._driver(block, scenario)
        table, curves, own_verdicts, msgs = [], {}, [], []
        for t in targets:
            pts = []
            for k, val in enumerate(values):
                res = self._judge_check(t, scenario, swept.get(k, []))
                dev = res.get("deviation")
                tol = res.get("band")
                if isinstance(dev, list):            # an indexed target: its worst label
                    dev, tol = _worst_excess(dev, tol)
                drv = None
                if driver is not None and swept.get(k):
                    try:
                        dres = [self._evaluate(driver.lhs, self._values(driver, [s])[0][0]).item()
                                for s in swept[k]]
                        drv = float(np.mean(dres))
                    except (_Verdict, ex.ExprError):
                        drv = None
                row = {"target": t.key, "value": val, "driver": drv, "verdict": res["verdict"],
                       "deviation": dev, "se": res.get("se") if not isinstance(res.get("se"), list) else None,
                       "tolerance": tol, "replicates": res.get("replicates")}
                pts.append(row)
                table.append(row)
            trip = J.tripping_point(values, pts, own if isinstance(own, (int, float)) else None)
            own_res = self._judge_check(t, scenario, main)
            own_verdicts.append(own_res["verdict"])
            curves[t.key] = {**trip, "own": own, "own_verdict": own_res["verdict"],
                             "points": [{k: p[k] for k in ("value", "driver", "deviation",
                                                           "tolerance", "verdict")} for p in pts]}
            margin = trip.get("margin")
            msgs.append(f"{t.key}: {trip['message']}"
                        + (f"; this scenario uses {own} (margin {margin:.3g})" if margin else ""))
        verdict = J.worst(own_verdicts) if own_verdicts else "not_run"
        if verdict not in ("holds", "violated", "inconclusive", "error", "not_run"):
            verdict = "inconclusive"
        return CheckResult(subject, "sensitivity", "simulation", verdict, scenario=scenario,
                           profile=self.profile, replicates=int(block.get("replicates") or 0) or None,
                           table=table, messages=msgs,
                           figure={"kind": "sweep", "data": {"parameter": paths, "values": values,
                                                             "driver": block.get("driver"),
                                                             "targets": curves}},
                           provenance={"studies": sorted({s.id for ss in swept.values() for s in ss}),
                                       "tool": _tool()})


# ------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------

def _tool() -> str:
    from .. import __version__

    return f"popstatgensim {__version__}"


def _rename(val: ex.Labeled, old: str, new: str) -> ex.Labeled:
    tmp = val.rename({old: "\0tmp"})
    return tmp.rename({"\0tmp": new})


def _restrict(v: ex.Labeled, dim: str, keep: Any) -> ex.Labeled:
    """Keep the labels of one dimension listed in ``keep`` (a list, or ``{from, to}``)."""
    if dim not in v.dims:
        return v
    lab = v.labels[dim]
    if isinstance(keep, Mapping):
        mask = np.ones(lab.shape, dtype=bool)
        if keep.get("from") is not None:
            mask &= lab >= keep["from"]
        if keep.get("to") is not None:
            mask &= lab <= keep["to"]
    else:
        mask = np.isin(lab, list(keep))
    axis = v.dims.index(dim)
    return ex.Labeled(np.compress(mask, v.values, axis=axis), v.dims, {**v.labels, dim: lab[mask]})


def _as_tuple(label: Any) -> tuple:
    return tuple(label) if isinstance(label, (list, tuple)) else (label,)


def _plain_label(label: Any) -> Any:
    if isinstance(label, tuple):
        return [_plain_label(x) for x in label] if len(label) > 1 else _plain_label(label[0])
    if isinstance(label, np.generic):
        return label.item()
    return label


def _labeled(m: Measurement, lf: Leaf) -> tuple[ex.Labeled, ex.Labeled | None]:
    """A record's value (and standard error) as labeled arrays, dimensions named per the leaf."""
    se_none = m.se_method in (None, "none") or m.se is None
    if m.index is None:
        v = float(m.value)
        if not math.isfinite(v):
            raise _Verdict("error", f"{m.id}: the value is not finite")
        se = None if se_none else ex.Labeled.of(float(m.se))
        return ex.Labeled.of(v), se
    names = m.index["name"]
    labels = m.index["labels"]
    values = np.asarray(m.value, dtype=float)
    ses = np.asarray(m.se if not se_none else [np.nan] * values.size, dtype=float)
    if isinstance(names, str):
        names, labels = [names], [[x] for x in labels]
    levels = list(names)
    keep = np.isfinite(values)
    labels = [tuple(l) for l, k in zip(labels, keep) if k]
    values, ses = values[keep], ses[keep]
    if not len(values):
        raise _Verdict("error", f"{m.id}: no finite value")
    sel = dict(lf.select)
    if "*" in sel:
        if len(levels) != 1:
            raise _Verdict("error", f"{m.id}: select= needs a record with one index level")
        sel = {levels[0]: sel["*"]}
    for lev, lab in sel.items():
        pos = levels.index(lev)
        mask = [str(l[pos]) == str(lab) for l in labels]
        if not any(mask):
            raise _Verdict("error", f"{m.id}: no label {lab!r} in {lev}")
        labels = [tuple(x for i, x in enumerate(l) if i != pos) for l, k in zip(labels, mask) if k]
        values, ses = values[np.asarray(mask)], ses[np.asarray(mask)]
        levels.pop(pos)
    if not levels:
        se = None if se_none else ex.Labeled.of(float(ses[0]))
        return ex.Labeled.of(float(values[0])), se
    dims = [lf.dims.get(lev, lev) for lev in levels]
    uniq = [sorted({l[i] for l in labels}, key=lambda x: (str(type(x)), x)) for i in range(len(levels))]
    shape = [len(u) for u in uniq]
    arr = np.full(shape, np.nan)
    sarr = np.full(shape, np.nan)
    pos = [{x: k for k, x in enumerate(u)} for u in uniq]
    for l, v, s in zip(labels, values, ses):
        ix = tuple(pos[i][l[i]] for i in range(len(levels)))
        arr[ix], sarr[ix] = v, s
    lab = {d: np.asarray(u) for d, u in zip(dims, uniq)}
    val = ex.Labeled(arr, dims, lab)
    return val, (None if se_none else ex.Labeled(sarr, dims, lab))


def _stack(lhs: list, rhs: list, scale: list | None):
    """Align per-replicate sides on their shared labels: (dims, labels, L, R, S) with arrays of
    shape (replicates, labels)."""
    dims: tuple = ()
    allv = [*lhs, *rhs, *(scale or [])]
    for v in allv:
        for d in v.dims:
            if d not in dims:
                dims += (d,)
    if not dims:
        L = np.array([[v.item()] for v in lhs])
        R = np.array([[v.item()] for v in rhs])
        S = None if scale is None else np.array([[v.item()] for v in scale])
        return [], [None], L, R, S
    common = {}
    for d in dims:
        sets = [set(v.labels[d].tolist()) for v in allv if d in v.dims]
        common[d] = sorted(set.intersection(*sets), key=lambda x: (str(type(x)), x))
        if not common[d]:
            raise _Verdict("error", f"the two sides share no label of {d!r} in every replicate")
    import itertools

    grid = list(itertools.product(*(common[d] for d in dims)))

    def flat(v: ex.Labeled) -> np.ndarray:
        out = []
        for lab in grid:
            x = v
            for d, l in zip(dims, lab):
                if d in x.dims:
                    x = x.sel(d, l)
            out.append(x.item())
        return np.asarray(out)

    L = np.array([flat(v) for v in lhs])
    R = np.array([flat(v) for v in rhs])
    S = None if scale is None else np.array([flat(v) for v in scale])
    ok = np.isfinite(L).all(axis=0) & np.isfinite(R).all(axis=0)
    if S is not None:
        ok &= np.isfinite(S).all(axis=0)
    if not ok.any():
        raise _Verdict("error", "no label has finite values on both sides in every replicate")
    labels = [lab if len(lab) > 1 else lab[0] for lab, k in zip(grid, ok) if k]
    return list(dims), labels, L[:, ok], R[:, ok], (None if S is None else S[:, ok])


def _flatten(v: ex.Labeled, dims: Sequence[str], labels: Sequence[Any]) -> np.ndarray:
    out = []
    for lab in labels:
        x = v
        for d, l in zip(dims, _as_tuple(lab)):
            if d in x.dims:
                x = x.sel(d, l)
        out.append(x.item())
    return np.asarray(out)


def _verdict_without(res: Mapping, except_pairs: set[str]) -> str:
    """An assumption's derived verdict over the rows of relations still in force."""
    rel_dims, dims, rows = res.get("rel_dims") or [], res.get("dims") or [], res.get("rows") or []
    if not except_pairs or not rel_dims or not rows:
        return res["verdict"]
    pos = dims.index(rel_dims[0])
    keep = [r["verdict"] for r in rows if r.get("verdict") is not None
            and _as_tuple(r["label"])[pos] not in except_pairs]
    return J.worst(keep) if keep else "not_applicable"


def _worst_excess(dev: list, tol: Any) -> tuple[float | None, float | None]:
    tols = tol if isinstance(tol, list) else [tol] * len(dev)
    best = None
    for d, t in zip(dev, tols):
        if d is None or t is None:
            continue
        if best is None or abs(d) - t > abs(best[0]) - best[1]:
            best = (d, t)
    return best if best else (None, None)


_DIAG_ORDER = {"discrepancy": 3, "explained": 2, "holds_despite": 1, "confirmed": 0}


def _record_diagnosis(verdict: str, rows: list[tuple[str, str | None, list]]):
    """A record's diagnosis from its rows': the worst among the rows sharing its verdict."""
    if verdict not in ("holds", "violated"):
        return None, []
    cands = [(d, f) for v, d, f in rows if v == verdict and d is not None]
    if not cands:
        return None, []
    d, f = max(cands, key=lambda x: _DIAG_ORDER[x[0]])
    if d == "explained":
        f = ["expected"] if all("expected" in ff for dd, ff in cands if dd == "explained") else []
    return d, f


def exit_status(results: Sequence[CheckResult], strict: bool = False) -> int:
    """1 when any result is an error, any diagnosis a discrepancy, any assumption violated where
    the plan expected it to hold, or (strict) any result inconclusive; else 0 (section 4.6)."""
    for r in results:
        v = r.verdict.value
        if v == "error":
            return 1
        if r.diagnosis is not None and r.diagnosis.value == "discrepancy":
            return 1
        if "unexpected_violation" in r.flags:
            return 1
        if strict and v == "inconclusive":
            return 1
    return 0
