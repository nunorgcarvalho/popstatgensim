"""The check engine: compiled plan -> requirements -> executor -> judged result records.

Integration design sections 4.1 to 4.6. A check never simulates: the engine turns a compiled plan
(``psgs.plan/1``, see `checks.core.plan`) into **requirements** (one study spec per simulation
scenario and replicate, holding every quantity any check there needs, plus one per sweep value
and replicate; a study that serves several of these is listed once, with its **roles**), hands
them to an **executor** (`checks.executors`), and **judges** the measurement records with the
pure rules of `checks.core.judge`. The requirements file (``psgs.requirements/1``) names the
plan's digest and, per study, its digest (the full sha256 of its canonical complete spec, which is
``provenance["study"]`` of its records), its spec and its roles ``{scenario, replicate, sweep:
{check, value} | null}``. A measurement's id is a short digest of its canonical request and its
``on``, not of the check that asked, so checks and tools share measurements.

::

    from popstatgensim.checks import engine
    run = engine.Engine(plan_dict, profile="toy")
    studies = run.requirements()                     # what to simulate (check plan)
    out = LocalExecutor().run([s.spec for s in studies])     # .records and .errors
    results = run.judge(out, studies)                # result records (check judge)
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
  A symbol with neither binding makes the check ``not_applicable``; a ``status: todo`` symbol
  makes it ``not_run`` ("waiting for symbol <id>: <reason>"). A ``psgs`` binding that is arithmetic
  over statistics (``var(g) / var(y)``) is requested leaf by leaf, with the symbol's ``on``, and
  the arithmetic is done on each replicate's values (error propagated to first order). The symbol's index
  bindings are applied to its dimensions: a letter renames (``t`` to ``s``), a number selects
  (``t = 0``), ``t+1`` / ``t-1`` shift.
- a bare name that is not in the symbol table is a registered function with no options
  (``N_e``) when one is registered, and a variable of individuals or pairs otherwise.
- a ``stat`` or ``call`` (the plain text route, ``{expr: 'mean(Theta_hat; pairs=mates)'}``) is
  sent as written, measured ``on`` the check's ``on`` option (default `DEFAULT_ON`, the latest
  generation; a study's measurement must name a generation or a cohort). The generation of a
  pair statistic is its members' (of ``j``, the younger, when they differ), which is the
  quantity API's rule.
- a symbol bound to both ``psgs`` and ``spec`` uses ``psgs``; the spec's value is reported as
  ``nominal`` in the rows. Its
  option ``select=<label>`` is the engine's: it keeps one label of a record indexed by a
  function's components (``hw_departure``'s ``mean_a_kk``) and is not sent.

**Document time.** Everything on the translation side (a symbol's ``on: {generation: 0}``, index
bindings ``t = 0`` and ``t+1``, the ``generations`` option, the labels of a table) is document
time ``t``. A scenario's ``generation_origin`` gives ``t0`` (`Engine.origin`: ``{generation: g}`` is
``g``, ``{phase: k}`` is the number of generations of the phases before ``k``), the engine asks
the executor for generation ``t + t0``, and converts the labels of a record back (``t = g - t0``).
Records keep the absolute labels; a table row shows ``t`` and keeps ``generation`` (absolute).

Leaves are evaluated per replicate on labeled arrays (`expr.evaluate`). Labels a record gives
no units (value null, or ``n_units`` 0: a generation with no mate pairs) are dropped from the
judging with one message listing them; a check all of whose labels have no units is an ``error``
naming the request and the generation. The two sides are judged on the labels they share in
every replicate. With one replicate the within-run standard errors of the leaves
are propagated to first order (independent leaves, no index sums); otherwise the judge uses the
spread across replicates (D-0015).

Options of a check (claims: ``options``; assumption derived checks: the entry's keys):
``aggregate`` (``each`` | ``mean`` | ``rms`` | ``regression``; default ``each``), ``on`` (a
measurement's ``on``, for statistic leaves), ``min`` (sign and inequality claims),
``error_scale`` (an expression measured and reported beside the deviation), ``replicates``
(raises the scenario's count), ``generations`` (a list, or ``{from, to}``: the generation
labels a claim over ``for: {t: generations}`` is judged at; labels are document time),
``mode: conditional`` with ``also`` and the index set options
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
Every result is a `CheckResult` (section 4.6). Its ``tolerance`` is only the rule applied
(`judge.resolve_tolerance`); ``band`` is the half-width it came to (a list over labels when
indexed); ``error_scale`` the measured expected error of an approximation; ``table`` holds one
row per label (or coefficient, or sweep point) with the deviation, its standard error, interval,
band, verdict, ``replicates_needed`` and, for claims indexed by relation, the row's ``rests_on``
and ``diagnosis`` (a row of a generation-indexed claim also has ``generation``, and ``nominal``
when a symbol is bound to the spec too); an inconclusive result gives ``replicates_needed``, the
largest of its rows'. A structural result lists its reasons in ``because``. A sensitivity record's
``sweep`` holds the parameter, driver, own value and, per target, ``own_verdict``,
``trips_between``, ``trips_at``, ``trips_at_driver``, ``margin`` and the ``curve``; its
``figure`` (``kind: sweep``) holds only the points to draw. An executor's missing answer is
``error`` (an error line for the request) or ``not_run`` (neither a record nor an error line).
``provenance.studies`` lists the digests of the studies judged.

Statuses (`judge.assumption_status`) and diagnoses (`judge.diagnose`) are the judge's rules. When
the spec guarantees an assumption and a measured check of it is violated, the records carry the
flag ``structural_measured_conflict`` (the report lists it with the discrepancies).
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
from . import lowering as _lowering
from .core import expr as ex
from .core import judge as J
from .core.plan import DEFAULT_CONVENTIONS, Plan
from .core.records import MEASUREMENT_ERROR_SCHEMA, CheckResult, Measurement, MeasurementError

__all__ = ["Engine", "EngineError", "Study", "Role", "REQUIREMENTS_SCHEMA", "exit_status",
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

    kind: str                                  # measured | spec | unit | expr
    rid: str = ""                              # request id (measured)
    request: dict | None = None                # canonical quantity dict (measured)
    on: dict = field(default_factory=dict)
    dims: dict = field(default_factory=dict)   # record index level -> dimension name
    select: dict = field(default_factory=dict) # record index level -> label kept
    path: str | None = None                    # spec binding
    text: str | None = None                    # unit: variable text for a request
    relations: tuple[str, ...] = ()            # pairs the request ranges over
    shown: str = ""                            # the request as people read it (messages)
    nominal: str | None = None                 # spec path of the symbol's nominal value (row)
    symbol: str | None = None                  # the symbol's id, if the leaf is one
    tree: Any = None                           # expr: the binding's expression tree
    parts: dict = field(default_factory=dict)  # expr: statistic leaf key -> Leaf, the tree's leaves
    shift: dict = field(default_factory=dict)  # dimension -> offset of the record's labels (t+1)
    stat: str | None = None                    # ensemble: mean | var | sd over the draws


def _measured(lf: "Leaf") -> Iterable["Leaf"]:
    """The leaves of a request that a quantity measures: the leaf itself, or the statistic leaves
    of an expression binding."""
    if lf.kind == "measured":
        yield lf
    elif lf.kind in ("expr", "ensemble"):
        for part in lf.parts.values():
            yield from _measured(part)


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
    scenario: str = ""
    problem: _Verdict | None = None
    leaves: dict = field(default_factory=dict)     # leaf key -> Leaf
    extra: dict = field(default_factory=dict)      # conditional: request ids
    predicted_zero: bool = False
    dimensionless: bool = False                    # the left side's statistic has no units
    level: str = "population"                      # replicate level of its outermost moments
    form: str | None = None                        # design 5.8: population | identity | conditional

    @property
    def target_id(self) -> str:
        """How a sweep names this check as a target."""
        return self.subject["id"] if self.subject["type"] == "claim" else self.key

    @property
    def replicates(self) -> int | None:
        r = self.options.get("replicates")
        return int(r) if r is not None else None

    def requests(self) -> list[tuple[str, dict, dict]]:
        out = [(m.rid, m.request, m.on) for lf in self.leaves.values() for m in _measured(lf)]
        out += list(self.extra.get("requests", []))
        return out


@dataclass
class Role:
    """What one run of a study is for: a replicate of a scenario, or of one value of a sweep
    (``sweep = {"check": <sensitivity check name>, "value": <value of the first parameter>}``)."""

    scenario: str
    replicate: int
    sweep: dict | None = None
    draws: dict | None = None       # {level: d} for a draw below the population (design 5.8)

    def to_dict(self) -> dict:
        d = {"scenario": self.scenario, "replicate": self.replicate, "sweep": self.sweep}
        if self.draws:
            d["draws"] = dict(self.draws)
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "Role":
        return cls(d["scenario"], int(d["replicate"]), d.get("sweep"), dict(d.get("draws") or {}) or None)


@dataclass
class Sweep:
    """A sensitivity block run in one scenario; ``name`` is how a requirements role names it."""

    aid: str
    block: dict
    scenario: str
    name: str


@dataclass
class Study:
    """One study to run: a complete spec, its digest (the full sha256 of its canonical text, which
    is ``provenance["study"]`` of every record it yields), and the roles it serves. A study that
    serves several roles (two scenarios or sweep values that need the same population and the
    same quantities) is run once."""

    digest: str
    spec: dict
    roles: list[Role] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"digest": self.digest, "spec": self.spec, "roles": [r.to_dict() for r in self.roles]}

    @classmethod
    def from_dict(cls, d: Mapping) -> "Study":
        return cls(d["digest"], dict(d["spec"]), [Role.from_dict(r) for r in d.get("roles", [])])


@dataclass
class _Run:
    """One replicate of a scenario (or sweep value) as the judge sees it: a study in a role."""

    digest: str
    spec: dict
    replicate: int
    draws: dict = field(default_factory=dict)


def requirements_to_dict(studies: Sequence[Study], profile: str, plan_digest: str | None = None) -> dict:
    """The requirements file (``psgs.requirements/1``): the studies to run and what each is for."""
    return {"schema": REQUIREMENTS_SCHEMA, "plan": plan_digest, "profile": profile,
            "studies": [s.to_dict() for s in studies]}


def requirements_from_dict(d: Mapping) -> tuple[list[Study], str]:
    """``(studies, profile)`` of a requirements file (its ``plan`` digest is ``d["plan"]``)."""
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


def _request_text(request: dict, on: Mapping) -> str:
    """A request as people read it: the quantity text, and where it is measured."""
    from ..quantities import format as qformat

    return qformat(request) + (f" @ {_canonical_on(on)}" if on else "")


def _rid(request: dict, on: Mapping) -> str:
    """The id of a measurement: a short digest of the canonical request and its ``on``, so it is
    the same whichever check asks for it and simmgr can share the measure node."""
    from ..study import digest

    return digest({"quantity": request, "on": dict(on)})[:16]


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
        self.conventions = {**DEFAULT_CONVENTIONS, **(self.plan.conventions or {})}
        self.symbols = {s.id: s for s in self.plan.symbols}
        self.items = {it.get("label"): it for it in self.raw.get("items", [])}
        self.relation_sets = self._relation_sets()
        self.sim = {n for n, s in self.plan.scenarios.items() if s.kind == "simulation"}
        self._specs: dict[str, dict] = {}
        self._structural_cache: dict = {}
        self._shown: dict[str, str] = {}            # measurement id -> the request as read
        self._drops: dict[str, dict] = {}           # labels without units, noted while judging
        self._origins: dict[str, int] = {}
        self._build()

    @property
    def plan_digest(self) -> str:
        """The full sha256 of the canonical compiled plan (what a requirements file names)."""
        from ..study import digest

        return digest(self.raw)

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

    def origin(self, scenario: str) -> int:
        """``t0`` of a scenario: the generation of the document's ``t = 0`` (so the generation of
        document time ``t`` is ``t + t0``). From ``generation_origin``: ``{generation: g}`` is
        ``g``; ``{phase: k}`` is the generation that first mates under schedule phase ``k``,
        the number of generations of the phases before it."""
        if scenario not in self._origins:
            go = self.plan.scenarios[scenario].generation_origin or {"generation": 0}
            if "generation" in go:
                t0 = int(go["generation"])
            else:
                k = int(go["phase"])
                schedule = (self.scenario_spec(scenario)["population"].get("schedule") or [])
                if k > len(schedule):
                    raise EngineError(f"scenario {scenario}: generation_origin phase {k} is not a "
                                      f"phase of its {len(schedule)}-phase schedule")
                t0 = sum(int(ph.get("generations", 0)) for ph in schedule[:k])
            self._origins[scenario] = t0
        return self._origins[scenario]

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
                    chk = self._claim_check(c, "self" if "self" in methods else "simulation", s)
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
        self.sweeps: list[Sweep] = []
        targets_needed: dict[str, set[str]] = {}
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            sens = a.checks.get("sensitivity")
            blocks = sens if isinstance(sens, list) else [sens] if sens else []
            for n, block in enumerate(blocks):
                name = f"{a.id}.sensitivity" + (f"[{n}]" if len(blocks) > 1 else "")
                scen = [s for s in block.get("scenarios", sorted(self.relevant[a.id])) if s in self.sim]
                for s in scen:
                    self.sweeps.append(Sweep(a.id, dict(block), s, name))
                    for t in block.get("targets", []):
                        targets_needed.setdefault(s, set()).add(t)
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            scen = set(self.relevant[a.id])
            scen |= {s for s, ts in targets_needed.items() if any(self._target_assumption(t) == a.id for t in ts)}
            for k, entry in enumerate(self._derived_entries(a)):
                for s in sorted(scen):
                    self.assumption_runs.append((self._assumption_check(a, k, entry, s), s))
        self.target_claims = {(t, s) for s, ts in targets_needed.items() for t in ts
                              if self._target_assumption(t) is None}
        for t, s in sorted(self.target_claims):
            if not any(c.subject["id"] == t and sc == s for c, sc in self.claim_runs):
                try:
                    claim = self.plan.claim(t)
                except KeyError:
                    raise EngineError(f"sweep target {t!r} is neither an assumption's derived "
                                      "check nor a claim") from None
                self.claim_runs.append((self._claim_check(claim, "simulation", s), s))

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

    def _claim_check(self, c, method: str, scenario: str) -> Check:
        opts = dict(c.options)
        chk = Check(f"claim {c.id}", {"type": "claim", "id": c.id}, c.relation, None, None,
                    dict(c.tolerance) or None, opts, dict(c.for_), method, scenario)
        self._prepare(chk, c.lhs, c.rhs)
        return chk

    def _assumption_check(self, a, k: int, entry: dict, scenario: str) -> Check:
        opts = {kk: v for kk, v in entry.items()
                if kk not in ("lhs", "rhs", "relation", "tolerance", "scenarios", "for")}
        chk = Check(f"{a.id}.derived[{k}]", {"type": "assumption", "id": a.id},
                    entry.get("relation", "≈" if a.kind == "approximation" else "="), None, None,
                    entry.get("tolerance"), opts, dict(entry.get("for") or {}), scenario=scenario)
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
            chk.dimensionless = self._dimensionless(chk.lhs)
            if self._lowered_route(chk):
                self._prepare_lowered(chk)
                return
            if self._conditional(chk):
                self._set_tolerance(chk)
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
            self._set_tolerance(chk)               # after the leaves: an unbound symbol comes first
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
        except _lowering.Refusal as r:
            chk.problem = _Verdict(r.verdict, r.reason)
        except (J.JudgeError, EngineError, ex.ExprError, ValueError) as e:
            chk.problem = _Verdict("error", str(e))

    # -- design 5.8: claims lowered from their letters -----------------------------------------

    _UNIT_FOR = ("individuals", "sites", "site", "origins", "origin")

    def _lowered_route(self, chk: Check) -> bool:
        """Whether a check is lowered by `checks.lowering` (design 5.8): its trees index a symbol by
        letters, its ``for`` names units, sites or origins, or it has a replicate level. Checks in the
        plain text route (statistics as written, ``mode: conditional`` with ``pairs``) keep the
        engine's own reading."""
        if (chk.options.get("replicate_level") or "population") != "population":
            return True
        if any(str(k).startswith("(") or str(v) in self._UNIT_FOR for k, v in chk.for_.items()):
            return True
        return any(isinstance(n, ex.Sym) and n.indices for side in (chk.lhs, chk.rhs)
                   for n in ex.walk(side))

    def _spec_value(self, chk: Check):
        def value(path: str) -> Any:
            if not chk.scenario:
                raise KeyError(path)
            try:
                return get_path(self.scenario_spec(chk.scenario), path)
            except EngineError as e:
                raise KeyError(str(e)) from None
        return value

    def _lowered_leaf(self, req: "_lowering.Request", chk: Check) -> Leaf:
        lf = self._request(dict(req.request), dict(req.on), chk, dict(req.dims), {})
        lf.shift = dict(req.shift)
        return lf

    def _prepare_lowered(self, chk: Check) -> None:
        low = _lowering.lower(chk.lhs, chk.rhs, relation=chk.relation, for_=chk.for_,
                              options=chk.options, symbols=self.symbols,
                              relation_sets=self.relation_sets, spec_value=self._spec_value(chk))
        chk.form = low.form
        chk.level = low.level
        if chk.level != "population" and chk.scenario:
            counts = self.plan.scenarios[chk.scenario].replicate_counts
            if chk.level not in counts:
                raise _Verdict("error", f"replicate_level {chk.level}, but scenario {chk.scenario!r} "
                               f"gives no count for it (`replicates: {{{chk.level}: n}}`)")
        if low.form == "conditional":
            self._set_tolerance(chk)
            for key, req in low.leaves.items():           # placeholders of the scale
                chk.leaves[key] = self._lowered_leaf(req, chk)
            sl = self._lowered_leaf(low.slope, chk)
            sds = [self._lowered_leaf(r, chk) for r in low.sds]
            for node in _stat_leaves(low.scale):
                key = ex.to_text(node)
                if key not in chk.leaves:
                    chk.leaves[key] = self._leaf(node, chk)
            reqs = [(lf.rid, lf.request, lf.on) for lf in (sl, *sds)]
            chk.extra.update(conditional=True, slope=sl.rid, sds=[lf.rid for lf in sds],
                             slope_leaf=sl, sd_leaves=sds, scale=low.scale, regressors=low.regressors,
                             requests=reqs, relations=sl.relations, pooled=low.pooled)
            return
        if low.form == "identity":
            self._set_tolerance(chk)
            ids = {k: self._lowered_leaf(r, chk) for k, r in low.identity.items()}
            chk.extra.update(identity=ids, requests=[(lf.rid, lf.request, lf.on) for lf in ids.values()],
                             relations=ids["diff"].relations)
            return
        chk.lhs, chk.rhs = low.lhs, low.rhs
        for node in [*_stat_leaves(chk.lhs), *_stat_leaves(chk.rhs)]:
            key = ex.to_text(node)
            if key in chk.leaves:
                continue
            if key in low.leaves:
                chk.leaves[key] = self._lowered_leaf(low.leaves[key], chk)
            elif key in low.ensemble:
                stat, tree = low.ensemble[key]
                parts = {}
                for n in _stat_leaves(tree):
                    k2 = ex.to_text(n)
                    if k2 in parts:
                        continue
                    parts[k2] = (self._lowered_leaf(low.leaves[k2], chk) if k2 in low.leaves
                                 else self._leaf(n, chk))
                chk.leaves[key] = Leaf("ensemble", tree=tree, parts=parts, stat=stat,
                                       shown=f"{stat} over the {chk.level} draws of {ex.to_text(tree)}",
                                       relations=tuple(sorted({r for p in parts.values()
                                                               for r in p.relations})))
            else:
                lf = self._leaf(node, chk)
                if lf.kind == "unit":
                    raise _Verdict("error", f"{key} is a variable of individuals or pairs, not a "
                                   "quantity; use it inside a moment operator")
                chk.leaves[key] = lf
        self._set_tolerance(chk)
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

    def _set_tolerance(self, chk: Check) -> None:
        """The tolerance the check is judged with (`judge.resolve_tolerance`): the entry's own, or
        the plan's policy; a regression's ``{slope, intercept}`` and a conditional claim's width
        are used as written."""
        special = chk.options.get("aggregate") == "regression" or self._conditional(chk)
        if chk.tolerance and special:
            return
        chk.tolerance = J.resolve_tolerance(self.policy, chk.tolerance, chk.relation,
                                            chk.predicted_zero, chk.dimensionless, chk.method)
        if not special:
            J.band(chk.tolerance, 1.0, 1.0)

    def _dimensionless(self, node: ex.Node) -> bool:
        """Whether a left side's top-level statistic has no units: a ``corr`` or ``fraction``, or
        a registered function declared dimensionless (the symbol it is bound to counts too)."""
        from ..quantities import FUNCTIONS
        from ..quantities import parse as qparse

        def stat_of(name: str) -> bool:
            if name in ("corr", "fraction"):
                return True
            return bool(getattr(FUNCTIONS.get(name), "dimensionless", False))

        if isinstance(node, ex.Stat):
            return stat_of(node.stat)
        if isinstance(node, ex.Call):
            return stat_of(node.name)
        if isinstance(node, ex.Sym):
            sym = self.symbols.get(node.name)
            text = None if sym is None else sym.bindings.get("psgs")
            if sym is None:
                return stat_of(node.name)
            if not isinstance(text, str):
                return False
            try:
                return stat_of(qparse(text.strip())["stat"] if "(" in text else text.strip())
            except ValueError:
                return False
        return False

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
        on = dict(on) if on else dict(DEFAULT_ON)
        g = on.get("generation")
        if isinstance(g, int) and not isinstance(g, bool) and g >= 0 and chk.scenario:
            on["generation"] = g + self.origin(chk.scenario)    # document time to generation
        if on.get("generation") == "each":
            dims.setdefault("generation", self._for_letter(chk, _GEN_TYPES) or "generation")
        rid = _rid(q, on)
        shown = self._shown.setdefault(rid, _request_text(q, on))
        return Leaf("measured", rid, q, dict(on), dims, select, relations=rels, shown=shown)

    def _stat_leaf(self, node: ex.Node, chk: Check, on: dict, dims: dict, trait: str | None = None) -> Leaf:
        """The request of a statistic or call written in the text route (``mean(Theta_hat; ...)``)."""
        name = node.stat if isinstance(node, ex.Stat) else node.name
        if isinstance(node, ex.Stat) and node.given:
            raise _Verdict("error", f"{ex.to_text(node)}: a conditional expectation is judged "
                           "with mode: conditional")
        opts = {k: _option_value(v) for k, v in node.options}
        select = {}
        if "select" in opts:
            select = {"*": opts.pop("select")}
        request = {"stat": name, "args": [ex.to_text(a) for a in node.args], **opts}
        if trait is not None:
            request.setdefault("trait", trait)
        return self._request(request, dict(on), chk, dict(dims), select)

    def _registry_leaf(self, node: ex.Sym, chk: Check, on: dict, dims: dict) -> Leaf:
        """A bare name that is not in the symbol table: a registered function, or a variable."""
        from ..quantities import FUNCTIONS, VARIABLES

        if node.name in VARIABLES:
            return Leaf("unit", text=ex.to_text(node))
        if node.name in FUNCTIONS and not node.indices and node.role is None:
            request = {"stat": node.name, "args": []}
            if node.trait is not None:
                request["trait"] = node.trait
            return self._request(request, dict(on), chk, dict(dims), {})
        raise _Verdict("not_applicable", f"symbol {node.name!r} is not in the symbol table")

    def _symbol_on(self, sym: Symbol, chk: Check) -> tuple[dict, dict]:
        """Where a symbol is measured: its ``on`` (a generation letter measured at every
        generation, as the dimension that letter names) completed by the check's ``on``."""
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
        return on, dims

    def _leaf(self, node: ex.Node, chk: Check) -> Leaf:
        if isinstance(node, (ex.Stat, ex.Call)):
            return self._stat_leaf(node, chk, dict(chk.options.get("on") or {}), {})
        if not isinstance(node, ex.Sym):
            raise EngineError(f"not a leaf: {node!r}")
        sym = self.symbols.get(node.name)
        if sym is None:
            return self._registry_leaf(node, chk, dict(chk.options.get("on") or {}), {})
        if sym.status == "todo":
            raise _Verdict("not_run", f"waiting for symbol {sym.id}: {sym.reason or 'no reason given'}")
        psgs = sym.bindings.get("psgs")
        spec = sym.bindings.get("spec")
        if psgs is None:
            if spec is None:
                raise _Verdict("not_applicable", f"symbol {sym.id!r} has no psgs binding")
            return Leaf("spec", path=str(spec), symbol=sym.id)
        text = str(psgs).strip()
        tree = self._binding_expression(text)
        if tree is not None:
            lf = self._expression_leaf(sym, tree, node, chk)
        else:
            lf = self._binding_leaf(sym, text, node, chk)
        if lf.kind != "unit":
            lf.symbol = sym.id
            if spec is not None:               # bound to both: psgs measures it, the spec's value
                lf.nominal = str(spec)         # is reported beside it as `nominal`
        return lf

    @staticmethod
    def _binding_expression(text: str) -> ex.Node | None:
        """The tree of a psgs binding that is arithmetic over statistics (``var(g) / var(y)``), or
        ``None`` when the binding is a single request or variable."""
        try:
            tree = ex.parse(text)
        except ex.ExprError:
            return None
        return tree if isinstance(tree, (ex.Op, ex.Sum)) else None

    def _expression_leaf(self, sym: Symbol, tree: ex.Node, node: ex.Sym, chk: Check) -> Leaf:
        """A symbol bound to a quantity expression: each statistic leaf is requested (where the
        symbol is measured) and the arithmetic is done on the replicate's values (`_leaf_value`)."""
        on, dims = self._symbol_on(sym, chk)
        parts: dict[str, Leaf] = {}
        for n in _stat_leaves(tree):
            key = ex.to_text(n)
            if key in parts:
                continue
            if isinstance(n, ex.Sym):
                part = self._registry_leaf(n, chk, on, dims)
            else:
                part = self._stat_leaf(n, chk, on, dims, node.trait)
            if part.kind == "unit":
                raise _Verdict("error", f"symbol {sym.id!r}: {key} in the binding is a variable of "
                               "individuals or pairs, not a quantity; use it inside a statistic")
            parts[key] = part
        rels = tuple(sorted({r for part in parts.values() for r in part.relations}))
        shown = ex.to_text(tree)
        return Leaf("expr", tree=tree, parts=parts, relations=rels, shown=shown)

    def _binding_leaf(self, sym: Symbol, text: str, node: ex.Sym, chk: Check) -> Leaf:
        from ..quantities import FUNCTIONS, STATISTICS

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
        on, dims = self._symbol_on(sym, chk)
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
        base = self.plan.scenarios[scenario].population_replicates
        extra = [c.replicates for c in self.checks_in(scenario) if c.replicates]
        return max([base, *extra])

    @staticmethod
    def _seeded(spec: dict, replicate: int) -> dict:
        seed = spec["population"].get("seed")
        project = seed.get("project", 0) if isinstance(seed, Mapping) else int(seed or 0)
        spec["population"]["seed"] = {"project": int(project), "replicate": int(replicate)}
        return spec

    def _study(self, base: dict, requests: Iterable[tuple[str, dict, dict]], replicate: int
               ) -> tuple[str, dict]:
        """``(digest, complete spec)`` of ``base`` at a replicate, measuring ``requests`` (sorted by
        id, so the same needs give the same study)."""
        from ..study import complete, digest

        spec = self._seeded(copy.deepcopy(base), replicate)
        spec.pop("tool", None)
        seen: dict[str, dict] = {}
        for rid, q, on in requests:
            seen.setdefault(rid, {"id": rid, "quantity": q, "on": dict(on)})
        spec["measurements"] = [seen[k] for k in sorted(seen)]
        spec = complete(spec)
        return digest(spec), spec

    def requirements(self) -> list[Study]:
        """Every study to run: per simulation scenario with checks, its replicates; per sweep,
        its values times its replicates. A study that serves several roles appears once."""
        studies: dict[str, Study] = {}

        def add(base: dict, reqs, replicate: int, role: Role) -> None:
            sid, spec = self._study(base, reqs, replicate)
            st = studies.setdefault(sid, Study(sid, spec))
            if role not in st.roles:
                st.roles.append(role)

        for s in sorted(self.sim):
            checks = self.checks_in(s)
            if not checks:
                continue
            reqs = [r for c in checks for r in c.requests()]
            base = self.scenario_spec(s)
            for r in range(self._replicates(s)):
                add(base, reqs, r, Role(s, r))
        for sw in self.sweeps:
            try:
                values, paths = self._sweep_values(sw.block)
            except EngineError:
                continue                       # reported when judged
            targets = self._targets(sw.block, sw.scenario)
            reqs = [r for c in targets for r in c.requests()]
            drv = self._driver(sw.block, sw.scenario)
            if drv is not None:
                reqs += drv.requests()
            base = self.scenario_spec(sw.scenario)
            R = int(sw.block.get("replicates") or self._replicates(sw.scenario))
            for k in range(len(values)):
                spec = copy.deepcopy(base)
                for p in paths:
                    set_path(spec, p, sw.block["parameter"][p][k])
                for r in range(R):
                    add(spec, reqs, r, Role(sw.scenario, r, {"check": sw.name, "value": values[k]}))
        return list(studies.values())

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
        chk = Check("driver", {"type": "assumption", "id": "driver"}, "=", None, None,
                    {"abs": 0.0}, {}, {}, scenario=scenario)
        self._prepare(chk, block["driver"], 0)
        return chk if chk.problem is None else None

    # -- execution ---------------------------------------------------------------------------

    def run(self, executor: Any = None) -> list[CheckResult]:
        """Requirements, executor (default: `LocalExecutor`), judge."""
        executor = executor if executor is not None else _executors.LocalExecutor()
        studies = self.requirements()
        out = executor.run([s.spec for s in studies])
        self.measurements = out.records
        return self.judge(out, studies)

    # -- judging -----------------------------------------------------------------------------

    def judge(self, records: Any, studies: Sequence[Study] | None = None,
              errors: Iterable[Mapping | MeasurementError] = ()) -> list[CheckResult]:
        """Result records from what the executor returned (pure given it).

        ``records`` is an executor's `RunResult`, or an iterable of measurement records and
        ``psgs.measurement_error/1`` lines (as dicts or objects: the contents of a measurements
        file); ``errors`` adds error lines given separately. For each requested measurement a
        record is judged, an error line makes the check an ``error``, and neither makes it
        ``not_run``."""
        studies = list(studies) if studies is not None else self.requirements()
        if hasattr(records, "records") and hasattr(records, "errors"):
            errors = [*records.errors, *errors]
            records = records.records
        by_study: dict[str, dict[str, Measurement]] = {}
        errs = list(errors)
        for m in records:
            if isinstance(m, MeasurementError) or (isinstance(m, Mapping) and m.get("schema") ==
                                                   MEASUREMENT_ERROR_SCHEMA):
                errs.append(m)
                continue
            m = m if isinstance(m, Measurement) else Measurement.from_dict(m)
            sid = (m.provenance or {}).get("study")
            by_study.setdefault(sid, {})[m.id] = m
        self._errors = {}
        for e in errs:
            e = e.to_dict() if isinstance(e, MeasurementError) else e
            self._errors[(e.get("study"), e.get("id"))] = e.get("error")
        sweeps = {(sw.name, sw.scenario): sw for sw in self.sweeps}
        main: dict[str, list[_Run]] = {}
        swept: dict[tuple[str, str], dict[int, list[_Run]]] = {}
        for st in studies:
            for role in st.roles:
                run = _Run(st.digest, st.spec, role.replicate)
                if role.sweep is None:
                    main.setdefault(role.scenario, []).append(run)
                    continue
                sw = sweeps.get((role.sweep["check"], role.scenario))
                if sw is None:
                    continue
                try:
                    k = self._sweep_values(sw.block)[0].index(role.sweep["value"])
                except (EngineError, ValueError):
                    continue
                swept.setdefault((sw.name, sw.scenario), {}).setdefault(k, []).append(run)
        for runs in [*main.values(), *(r for d in swept.values() for r in d.values())]:
            runs.sort(key=lambda r: r.replicate)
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
        for sw in self.sweeps:
            rec = self._judge_sweep(sw, main.get(sw.scenario, []), swept.get((sw.name, sw.scenario), {}))
            self._sensitivity[(sw.aid, sw.scenario)] = rec.verdict.value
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
        # the spec guarantees an assumption and a measured check of it is violated
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            for s in sorted(self.relevant[a.id]):
                sv = self.structural_verdict(a.id, s)
                if sv is None or not J.structural_measured_conflict(
                        sv["verdict"], [r["verdict"] for r in self._derived.get((a.id, s), [])],
                        self._sensitivity.get((a.id, s))):
                    continue
                for rec in [*struct_records, *derived_records, *sens_records]:
                    if (rec.subject["id"], rec.scenario) == (a.id, s) and (
                            rec.check.value == "structural" or rec.verdict.value == "violated"):
                        rec.flags.append("structural_measured_conflict")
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
                          scenario=scenario, profile=self.profile, because=list(sv["because"]),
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

    def _values(self, chk: Check, studies: Sequence[_Run]) -> tuple[list, list]:
        """Per replicate: (env mapping leaf key -> (Labeled value, Labeled se or None), study)."""
        envs, used = [], []
        for st in studies:
            ms = self._by_study.get(st.digest, {})
            env = {}
            for key, lf in chk.leaves.items():
                env[key] = self._leaf_value(lf, ms, st, chk)
            envs.append(env)
            used.append(st)
        return envs, used

    def _missing(self, rid: str, st: _Run) -> _Verdict:
        """A requested measurement with no record: an error line says why (``error``); with none
        either the check was not run (``not_run``)."""
        shown = self._shown.get(rid, rid)
        err = self._errors.get((st.digest, rid))
        if err:
            return _Verdict("error", f"{shown}: {err}")
        return _Verdict("not_run", f"neither a measurement nor an error was returned for {shown} "
                                   f"(replicate {st.replicate})")

    def _leaf_value(self, lf: Leaf, ms: Mapping[str, Measurement], st: _Run, chk: Check):
        if lf.kind == "spec":
            try:
                v = get_path(st.spec, lf.path)
            except EngineError as e:
                raise _Verdict("error", str(e)) from None
            return ex.Labeled.of(float(v)), ex.Labeled.of(0.0)
        if lf.kind == "expr":                  # the arithmetic of a binding, on this replicate's values
            env = {k: self._leaf_value(part, ms, st, chk) for k, part in lf.parts.items()}
            val = self._evaluate(lf.tree, env)
            return val, self._propagated_se(lf.tree, env, val)
        m = ms.get(lf.rid)
        if m is None:
            raise self._missing(lf.rid, st)
        return _labeled(m, lf, self.origin(chk.scenario) if chk.scenario else 0, self._drops,
                        lf.shown)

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

    def _judge_check(self, chk: Check, scenario: str, studies: Sequence[_Run],
                     excluded: set[str] = frozenset()) -> dict:
        """Judge one check on a scenario's replicate studies. Returns a result dict."""
        self._drops: dict[str, dict] = {}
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
            # The within-run SE of each replicate (None where a leaf has none). With one replicate
            # it is the standard error; with more it is only a diagnostic (design 4.3), pooled
            # over the replicates as the SE of their mean.
            wses = []
            for env, lv, rv in zip(envs, lhs, rhs):
                sl = self._propagated_se(chk.lhs, env, lv)
                sr = self._propagated_se(chk.rhs, env, rv)
                wses.append(None if sl is None or sr is None
                            else sl.binary(sr, lambda a, b: np.sqrt(a ** 2 + b ** 2)))
            wse = None
            if wses and all(w is not None for w in wses):
                wse = wses[0] if len(wses) == 1 else _pool_within(wses)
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
        Rn_all = L.shape[0]
        rel_dims = [d for d in dims if d == "relation" or d == self._relation_letter(chk)]
        res: dict[str, Any] = {"dims": dims, "studies": [s.digest for s in used], "messages": []}
        if not dims:
            d, s, Rn = J.deviation(L[:, 0], R[:, 0], None if W is None else float(W[0]))
            tol = float(J.band(chk.tolerance, R[:, 0].mean(), None if S is None else S[:, 0].mean()))
            j = J.judge_interval(d, s, tol, self.z, chk.relation,
                                 minimum=float(chk.options.get("min", 0.0)), replicates=Rn,
                                 se_within=None if W is None else float(W[0]))
            res.update(verdict=j.verdict, flags=list(j.flags), deviation=d, se=s,
                       z=j.z_score, band=tol, confidence_z=self.z, quantile=j.q, df=j.df,
                       se_within=j.se_within, lhs=float(L[:, 0].mean()),
                       rhs=float(R[:, 0].mean()), replicates=Rn, messages=list(j.messages),
                       replicates_needed=j.replicates_needed,
                       rows=[{"label": None, "lhs": float(L[:, 0].mean()),
                              "rhs": float(R[:, 0].mean()), **j.row()}],
                       figure={"kind": "interval", "data": {"deviation": d, "se": s, "band": tol,
                                                             "confidence_z": self.z,
                                                             "quantile": j.q}})
        else:
            agg = chk.options.get("aggregate") or "each"
            excl = None
            if rel_dims and excluded:
                pos = dims.index(rel_dims[0])
                excl = [(_as_tuple(lab)[pos] in excluded) for lab in labels]
            out = J.judge_indexed(L, R, labels, relation=chk.relation, tolerance=chk.tolerance,
                                  z=self.z, aggregate=agg, scale=S,
                                  within_se=W if Rn_all == 1 else None,
                                  se_within=W if Rn_all > 1 else None,
                                  minimum=float(chk.options.get("min", 0.0)), excluded=excl)
            gen_pos = self._generation_position(chk, dims)
            t0 = self.origin(chk.scenario) if chk.scenario else 0
            for row in out["rows"]:
                if "label" not in row:                 # a coefficient row (regression)
                    continue
                row["label"] = _plain_label(row["label"])
                if gen_pos is not None:                # the table shows document time; the
                    lab = _as_tuple(row["label"])      # absolute generation stays in the row
                    row["generation"] = lab[gen_pos] + t0
            res.update(verdict=out["verdict"], flags=list(out["flags"]), deviation=out["deviation"],
                       se=out["se"], band=out["band"], confidence_z=out["z"],
                       quantile=out["q"], df=L.shape[0] - 1 if L.shape[0] > 1 else None,
                       se_within=out["se_within"], lhs=out["lhs"], rhs=out["rhs"], replicates=L.shape[0],
                       replicates_needed=out["replicates_needed"], rows=out["rows"],
                       messages=list(out["messages"]))
            if isinstance(out["deviation"], (int, float)) and out.get("se"):
                res["z"] = out["deviation"] / out["se"]
            kind = "scatter" if agg == "regression" else (
                "series" if dims and dims[0] in ("generation", self._for_letter(chk, _GEN_TYPES))
                and len(dims) == 1 else "forest")
            data = {"dims": dims, "labels": [_plain_label(x) for x in labels],
                    "lhs": L.mean(axis=0).tolist(), "rhs": R.mean(axis=0).tolist(),
                    "confidence_z": out["z"], "quantile": out["q"]}
            if agg == "each":                          # one interval per label
                data.update({k: [r[k] for r in out["rows"]] for k in ("deviation", "se", "band",
                                                                     "verdict")})
            res["figure"] = {"kind": kind, "data": data}
        nominal = self._nominal(chk, used)
        if nominal:
            res["nominal"] = nominal
            for row in res["rows"]:
                row["nominal"] = dict(nominal)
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
        if self._drops:
            res["messages"].append("not judged, no units: " + "; ".join(
                f"{shown} at {'/'.join(map(str, d['levels']))} "
                + ", ".join(str(l[0] if len(l) == 1 else list(l)) for l in sorted(d["labels"], key=str))
                for shown, d in sorted(self._drops.items())))
        return res

    def _generation_position(self, chk: Check, dims: Sequence[str]) -> int | None:
        """Where the generation dimension of a check's labels is, if it has one."""
        names = {"generation", self._for_letter(chk, _GEN_TYPES)} - {None}
        hits = [k for k, d in enumerate(dims) if d in names]
        return hits[0] if hits else None

    def _nominal(self, chk: Check, used: Sequence[_Run]) -> dict[str, float]:
        """The spec's value of every symbol that is measured and also bound to a spec parameter
        (the measured one is used; the nominal one is reported beside it), mean over replicates."""
        out: dict[str, float] = {}
        for key, lf in chk.leaves.items():
            if lf.nominal is None:
                continue
            try:
                out[lf.symbol or key] = float(np.mean([float(get_path(st.spec, lf.nominal))
                                                       for st in used]))
            except (EngineError, TypeError, ValueError):
                continue
        return out

    def _judge_conditional(self, chk: Check, studies: Sequence[_Run]) -> dict:
        values: dict[str, list] = {"slope": [], "intercept": []}
        regs = chk.extra["regressors"]
        for a in regs[1:]:
            values[f"also {a}"] = []
        ses: dict[str, float] = {}
        all_ses: list[dict[str, float]] = []
        used = []
        for st in studies:
            ms = self._by_study.get(st.digest, {})
            sl = ms.get(chk.extra["slope"])
            if sl is None:
                raise self._missing(chk.extra["slope"], st)
            sds = []
            for rid in chk.extra["sds"]:
                m = ms.get(rid)
                if m is None:
                    raise self._missing(rid, st)
                sds.append(float(np.asarray(m.value, dtype=float).ravel()[0]))
            env = {k: self._leaf_value(lf, ms, st, chk) for k, lf in chk.leaves.items()}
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
            all_ses.append(dict(ses))
            used.append(st)
        tol = chk.tolerance or {}
        width = float(tol.get("rel", tol.get("abs", 0.05)))
        targets = {k: (1.0 if k == "slope" else 0.0) for k in values}
        pooled = None
        if len(used) > 1 and all(np.isfinite(list(a.values())).all() for a in all_ses):
            pooled = {k: float(np.sqrt(sum(a[k] ** 2 for a in all_ses)) / len(all_ses)) for k in values}
        verdict, rows = J.judge_coefficients(values, targets, {k: width for k in values}, self.z,
                                             ses if len(used) == 1 else None, pooled)
        needs = [r["replicates_needed"] for r in rows if r["replicates_needed"]]
        return {"verdict": verdict,
                "flags": ["single_replicate"] if len(used) == 1 else [],
                "deviation": rows[0]["deviation"],
                "se": rows[0]["se"], "z": rows[0]["z_score"], "band": width,
                "confidence_z": rows[0]["confidence_z"], "quantile": rows[0]["quantile"],
                "df": rows[0]["df"], "se_within": rows[0]["se_within"], "lhs": rows[0]["value"], "rhs": 1.0,
                "replicates": len(used), "rows": rows, "dims": [], "rel_dims": [],
                "replicates_needed": max(needs) if verdict == "inconclusive" and needs else None,
                "studies": [s.digest for s in used],
                "messages": [f"conditional: slope of {regs[0]} over the scalar factor against 1; "
                             "intercept and extra regressors, standardized, against 0"],
                "figure": {"kind": "forest", "data": {
                    "dims": ["coefficient"], "labels": [r["coefficient"] for r in rows],
                    "confidence_z": rows[0]["confidence_z"], "quantile": rows[0]["quantile"],
                    **{k: [r[k] for r in rows] for k in ("deviation", "se", "band", "verdict")}}}}

    # -- records -----------------------------------------------------------------------------

    def _record(self, chk: Check, scenario: str, res: Mapping, kind: str = "derived") -> CheckResult:
        v = res["verdict"]
        reason = res.get("reason") if v == "not_applicable" else None
        msgs = list(res.get("messages") or [])
        if v in ("error", "not_run") and res.get("reason"):
            msgs.insert(0, res["reason"])
        return CheckResult(
            dict(chk.subject), kind, chk.method, v, scenario=scenario, profile=self.profile,
            flags=list(res.get("flags") or []), lhs=res.get("lhs"), rhs=res.get("rhs"),
            deviation=res.get("deviation"), se=res.get("se"), z=res.get("z"),
            tolerance=dict(chk.tolerance) if chk.tolerance else None, band=res.get("band"),
            confidence_z=res.get("confidence_z"), quantile=res.get("quantile"), df=res.get("df"),
            se_within=res.get("se_within"), replicates=res.get("replicates"),
            replicates_needed=res.get("replicates_needed"), error_scale=res.get("error_scale"),
            table=[dict(r) for r in res.get("rows") or []], figure=res.get("figure"),
            messages=msgs, reason=reason,
            provenance={"studies": list(res.get("studies") or []), "tool": _tool(),
                        "check": chk.key})

    def _status(self, aid: str, scenario: str, entry: Mapping | None, except_pairs: set[str]) -> str:
        sv = self.structural_verdict(aid, scenario, entry)
        derived = []
        for res in self._derived.get((aid, scenario), []):
            derived.append(_verdict_without(res, except_pairs))
        return J.assumption_status(None if sv is None else sv["verdict"], derived,
                                   self._sensitivity.get((aid, scenario)),
                                   self.plan.assumption(aid).decided_by)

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

    def _judge_sweep(self, sw: Sweep, main: Sequence[_Run],
                     swept: Mapping[int, list[_Run]]) -> CheckResult:
        aid, block, scenario = sw.aid, sw.block, sw.scenario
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
        table, curves, own_verdicts, msgs, needs = [], [], [], [], []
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
                se = res.get("se") if not isinstance(res.get("se"), list) else None
                row = {"target": t.target_id, "value": val, "driver": drv, "verdict": res["verdict"],
                       "deviation": dev, "se": se, "band": tol, "replicates": res.get("replicates")}
                pts.append(row)
                table.append(row)
                if res.get("replicates_needed"):
                    needs.append(res["replicates_needed"])
            trip = J.tripping_point(values, pts, own if isinstance(own, (int, float)) else None)
            own_res = self._judge_check(t, scenario, main)
            own_verdicts.append(own_res["verdict"])
            curves.append({
                "id": t.target_id, "own_verdict": own_res["verdict"],
                "trips_between": trip["trips_between"], "trips_at": trip["trips_at"],
                "trips_at_driver": trip["trips_at_driver"], "margin": trip["margin"],
                "tripped": trip["tripped"], "range": trip["range"],
                "curve": [{k: p[k] for k in ("value", "driver", "deviation", "se", "verdict")}
                          for p in pts],
                "_points": pts})
            margin = trip.get("margin")
            msgs.append(f"{t.target_id}: {trip['message']}"
                        + (f"; this scenario uses {own} (margin {margin:.3g})" if margin else ""))
        verdict = J.worst(own_verdicts) if own_verdicts else "not_run"
        if verdict not in ("holds", "violated", "inconclusive", "error", "not_run"):
            verdict = "inconclusive"
        axis = "driver" if driver is not None and all(
            p["driver"] is not None for c in curves for p in c["_points"]) else "value"
        figure = {"kind": "sweep", "data": {
            "axis": axis, "own": own,
            "targets": [{"id": c["id"], "trips_at": c["trips_at_driver"] if axis == "driver"
                         else c["trips_at"],
                         "points": [{"x": p[axis], "deviation": p["deviation"], "se": p["se"],
                                     "band": p["band"], "verdict": p["verdict"]}
                                    for p in c["_points"]]} for c in curves]}}
        for c in curves:
            del c["_points"]
        return CheckResult(
            subject, "sensitivity", "simulation", verdict, scenario=scenario, profile=self.profile,
            replicates=int(block.get("replicates") or 0) or None,
            replicates_needed=max(needs) if verdict == "inconclusive" and needs else None,
            table=table, messages=msgs, figure=figure,
            sweep={"parameter": {p: list(block["parameter"][p]) for p in paths},
                   "driver": block.get("driver"), "own": own, "targets": curves},
            provenance={"studies": sorted({s.digest for ss in swept.values() for s in ss}),
                        "tool": _tool(), "check": sw.name})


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


def _where(on: Mapping | None) -> str:
    g = (on or {}).get("generation")
    if g is None:
        return "its cohort" if (on or {}).get("cohort") else "the latest generation"
    if g == -1:
        return "the latest generation"
    return "every generation" if g == "each" else f"generation {g}"


def _labeled(m: Measurement, lf: Leaf, t0: int = 0, drops: dict | None = None,
             shown: str | None = None) -> tuple[ex.Labeled, ex.Labeled | None]:
    """A record's value (and standard error) as labeled arrays, dimensions named per the leaf.

    Labels with no units (value null, or ``n_units`` 0) are left out and noted in ``drops`` (request
    text -> labels); a record with none left is an ``error`` naming the request and generation.
    The labels of the generation dimension become document time, ``t = generation - t0``."""
    shown = shown or lf.shown or m.id
    se_none = m.se_method in (None, "none") or m.se is None
    if m.index is None:
        if m.value is None or _units(m.n_units, 1)[0] == 0:
            raise _Verdict("error", f"{shown}: no units at {_where(m.on)}, so it has no value")
        v = float(m.value)
        if not math.isfinite(v):
            raise _Verdict("error", f"{shown}: the value is not finite")
        se = None if se_none else ex.Labeled.of(float(m.se))
        return ex.Labeled.of(v), se
    names = m.index["name"]
    labels = m.index["labels"]
    raw = list(m.value)
    values = np.asarray([np.nan if x is None else x for x in raw], dtype=float)
    ses = np.asarray(m.se if not se_none else [np.nan] * values.size, dtype=float)
    units = _units(m.n_units, values.size)
    if isinstance(names, str):
        names, labels = [names], [[x] for x in labels]
    levels = list(names)
    empty = np.array([x is None for x in raw]) | (units == 0)
    if empty.any() and drops is not None:
        d = drops.setdefault(shown, {"levels": levels, "labels": set()})
        d["labels"].update(tuple(l) for l, e in zip(labels, empty) if e)
    if empty.all():
        where = ", ".join(str(l[0] if len(l) == 1 else list(l)) for l in map(tuple, labels[:6]))
        raise _Verdict("error", f"{shown}: no units at any {'/'.join(levels)} ({where}"
                       f"{', ...' if len(labels) > 6 else ''}), so it has no value")
    keep = ~empty
    labels = [tuple(l) for l, k in zip(labels, keep) if k]
    values, ses = values[keep], ses[keep]
    if not np.isfinite(values).all():
        bad = [l for l, v in zip(labels, values) if not math.isfinite(v)]
        raise _Verdict("error", f"{shown}: the value is not finite at {bad[:3]}")
    sel = dict(lf.select)
    if "*" in sel:
        if len(levels) != 1:
            raise _Verdict("error", f"{m.id}: select= needs a record with one index level")
        sel = {levels[0]: sel["*"]}
    for lev, lab in sel.items():
        pos = levels.index(lev)
        mask = [str(l[pos]) == str(lab) for l in labels]
        if not any(mask):
            raise _Verdict("error", f"{shown}: no label {lab!r} in {lev}")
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
    gen = lf.dims.get("generation")
    lab = {d: np.asarray([x - t0 for x in u] if (d == gen and t0) else u)
           for d, u in zip(dims, uniq)}
    val = ex.Labeled(arr, dims, lab)
    return val, (None if se_none else ex.Labeled(sarr, dims, lab))


def _units(n_units: Any, size: int) -> np.ndarray:
    """A record's ``n_units`` as one count per label (None: unknown, taken as positive)."""
    if n_units is None:
        return np.ones(size)
    return np.broadcast_to(np.asarray([np.nan if x is None else x for x in np.atleast_1d(n_units)],
                                      dtype=float), (size,)) if np.size(n_units) in (1, size) else np.ones(size)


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


def _pool_within(wses: Sequence[ex.Labeled]) -> ex.Labeled:
    """The within-run SE of the mean over replicates: ``sqrt(sum se_r^2) / R``."""
    total = None
    for w in wses:
        sq = w.unary(lambda a: a ** 2)
        total = sq if total is None else total.binary(sq, np.add)
    return total.unary(lambda a: np.sqrt(a) / len(wses))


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
    the plan expected it to hold, any structural-measured conflict, or (strict) any result
    inconclusive; else 0 (section 4.6)."""
    for r in results:
        v = r.verdict.value
        if v == "error":
            return 1
        if r.diagnosis is not None and r.diagnosis.value == "discrepancy":
            return 1
        if "unexpected_violation" in r.flags or "structural_measured_conflict" in r.flags:
            return 1
        if strict and v == "inconclusive":
            return 1
    return 0
