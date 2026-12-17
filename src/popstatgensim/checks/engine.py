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
    run = engine.Engine(plan_dict, scale="toy")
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

An assumption is *relevant* in ``S`` (design 4.5, "where an assumption is judged") when it is in
force at the position of a claim judged in ``S``, or when its entry names ``S`` (``expect``, or a
check block's ``scenarios``); a claim's ``rests_on`` alone does not bring it in. A violation is
``expected_violation`` where ``expect`` says so, ``unexpected_violation`` where the plan needs the
assumption to hold (its entry names ``S``, or an admissible claim brings it in), and
``violation_study`` where the only claims that bring it in run in ``S`` as violation studies.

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

**Equilibrium** (design 4.5). A scenario's ``equilibrium: {from: t}`` is the window ``t >= from``.
A quantity bound with ``on: {generation: eq}`` is requested at the window's generations (one
measurement) and reduced in `_reduce_window` to one number per replicate, the window mean (a
binding that is arithmetic is averaged after the arithmetic); the spread across replicates is
judged as for any quantity. `_equilibrium_checks` adds one derived record per such quantity, the
no-trend check: the drift (least-squares slope times the window's span) against 0 within a
fraction of the window mean, flagged ``equilibrium_trend``. For a claim that pools its labels
(``aggregate`` regression, mean or rms) the check is pooled too (``aggregate: projection``): the
projection of the per-label drifts on the per-label window means, one test instead of one per site.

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

Claims lowered by their letters (design 5.8)
--------------------------------------------
A check whose trees index a symbol by letters (the LaTeX route), whose ``for`` names units, sites
or origins, or that has a ``replicate_level`` is lowered by `checks.lowering`: a **population
claim** is judged as above on its rewritten sides (operators, ``each(...; over=sites)`` and site sums
as requests); an **identity over units** requests ``max(abs(lhs - rhs))`` and ``rms(rhs)`` (and
``rms(lhs - rhs)`` for ``≈``) and holds when, in every replicate and label, the ratio is within
floating-point tolerance (`Engine.IDENTITY_TOLERANCE`) for ``=`` or the approximation's relative
tolerance for ``≈``, with no standard error; a **conditional claim** requests ``slope`` and ``sd``
over its index set (a relation set pooled with ``pool=true`` unless ``pool: false``) and is judged per
label of the fit (origins, generations), the confidence widened over labels and coefficients. Sites
are never labels of the verdict: a fit made per site (``by=site``) is combined within each replicate,
each site weighted by its units times the regressor's variance there (`_combine_sites`), and a
regressor with no spread within a site is fitted once over units and sites (``over=units_and_sites``).
A regressor with no spread in the fitted index set is an ``error`` naming the request.
A claim at ``replicate_level`` ``traits`` or ``founders`` has its requests measured in every draw of
that level as well (`requirements` adds the studies ``{draws: {level: d}}``, ``d >= 1``, with roles
carrying ``draws``; draw 0 is the population's own study; a draw study carries only what changes with
the draw, `Check.draw_requests`): an ensemble moment of a population quantity is the mean or variance
over the draws of each population, and a unit-level one is a conditional fit within each draw,
averaged over the draws. Populations are the replicates; with one population the draws are (an
ensemble variance is then ``inconclusive``). A leaf outside the moments that changes with the draw
(by what its request reads, `REDRAWN_NEEDS`) makes the claim a quantity against its expectation
(``V_A ≈ E[V_A]``), judged by the root mean square over the draws of its relative deviation
(`_judge_against_expectation`). A spec value inlined in a request is read from the study's own spec:
a sweep over it lowers the check again for each value (`_for_spec`). With the ``generations`` option
only the generations judged are requested (`_judged_generations`).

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

A record names the ``relation`` it judged, and a sign or inequality result its ``min`` and no
``band`` (design 4.6). A check that cannot fail is flagged ``vacuous`` (design 4.5, `_vacuous`): its
two sides come down to the same requests, or (an equality, method other than ``self``) the two sides
are equal to rounding in every replicate and label. It gets no ``confirmed`` (nor ``holds_despite``),
and an assumption's vacuous measured check does not count toward its status. An assumption's derived
check may say ``method: self`` (a test of the simulator, judged to floating point).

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
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from . import executors as _executors
from . import lowering as _lowering
from .core import expr as ex
from .core import judge as J
from .core.digest import item_digest, plan_digest
from .core.plan import DEFAULT_CONVENTIONS, EQUILIBRIUM, Plan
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
#: The dimension a request over the equilibrium window is indexed by until it is reduced (`_reduce_window`).
_WINDOW_DIM = "generation"
_SITE_TYPES = ("site", "sites")
#: Aggregates of a claim that pool its labels; its no-trend checks are then pooled too (`aggregate: projection`).
_POOLED_AGGREGATES = ("regression", "mean", "rms")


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
    window: tuple | None = None                # measured at the equilibrium window: its generations (document time)
    reduce: str | None = None                  # what the leaf's value over the window becomes: mean | drift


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
    source: tuple = (None, None)                   # the sides as compiled (for re-lowering)
    spec: dict | None = None                       # the complete spec its requests are built from
    spec_paths: tuple = ()                         # spec values inlined into its requests (5.8)
    per_draw: tuple = ()                           # ensemble: leaves outside the moments read per draw
    source_tolerance: dict | None = None           # the tolerance as written (before resolving)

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

    def draw_requests(self) -> list[tuple[str, dict, dict]]:
        """What a draw study (draw >= 1 of the check's level) measures for it: a conditional claim
        fits in every draw; otherwise the ensemble leaves and the leaves outside the moments that
        change with the draw. A leaf that does not change is read once per population (design
        5.8), on the population's own study."""
        if self.extra.get("conditional"):
            return self.requests()
        keep = [lf for k, lf in self.leaves.items() if lf.kind == "ensemble" or k in self.per_draw]
        return [(m.rid, m.request, m.on) for lf in keep for m in _measured(lf)]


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


def requirements_to_dict(studies: Sequence[Study], scale: str, plan_digest: str | None = None) -> dict:
    """The requirements file (``psgs.requirements/1``): the studies to run and what each is for."""
    return {"schema": REQUIREMENTS_SCHEMA, "plan": plan_digest, "scale": scale,
            "studies": [s.to_dict() for s in studies]}


def requirements_from_dict(d: Mapping) -> tuple[list[Study], str]:
    """``(studies, scale)`` of a requirements file (its ``plan`` digest is ``d["plan"]``)."""
    if d.get("schema") != REQUIREMENTS_SCHEMA:
        raise EngineError(f"unsupported requirements schema {d.get('schema')!r}")
    return [Study.from_dict(s) for s in d.get("studies", [])], d.get("scale", "toy")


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


def _invariant(lf: "Leaf") -> bool:
    """Whether a measured leaf is the same in every generation: a statistic whose arguments are only
    numbers and the founder-fixed site variables (``p``, ``q``, ``beta``, ``beta_std``,
    ``is_causal``, ``delta``, ``site``: registered site variables that are ``exact``, read from the
    spec, never from the cohort), over no pairs. Such a leaf always holds a no-trend check."""
    from ..quantities import VARIABLES

    q = lf.request or {}
    if q.get("pairs") or not q.get("args"):
        return False
    for text in q["args"]:
        try:
            tree = ex.parse(str(text))
        except ex.ExprError:
            return False
        for n in ex.walk(tree):
            if isinstance(n, (ex.Stat, ex.Call)):
                return False
            if isinstance(n, ex.Sym):
                v = VARIABLES.get(n.name)
                if v is None or v.unit != "site" or not v.exact:
                    return False
    return True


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
    """Plan, execute and judge one compiled plan at one scale (see the module notes)."""

    def __init__(self, plan: Mapping[str, Any] | Plan, scale: str = "toy", *,
                 crn_sweeps: bool = False) -> None:
        if isinstance(plan, Plan):
            plan = plan.to_dict()
        self.raw = dict(plan)
        self.plan = Plan.from_dict(self.raw)
        self.scale = scale
        self.crn_sweeps = bool(crn_sweeps)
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
        self._lost_scale: dict[str, str] = {}       # error-scale leaves with no finite value (key -> why)
        self._origins: dict[str, int] = {}
        self._respec: dict[tuple, Check] = {}         # checks lowered again for a study's spec
        self._site_modes: dict[str, set] = {}         # per check: which per-site fit decided (5.8)
        self.sequential_summary: dict[str, Any] | None = None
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

    def _pairs_written_out(self, pairs: Any) -> Any:
        """A ``pairs`` value with the plan's own relation sets replaced by their relations (joined
        by ``+``, which the quantity API reads); the registry's sets and paths are left alone."""
        from ..population.relations import RELATION_SETS
        from ..quantities.grammar import parse_pairs

        items = parse_pairs(pairs)
        if not any(isinstance(i, str) and i in self.relation_sets and i not in RELATION_SETS
                   for i in items):
            return pairs
        if not all(isinstance(i, str) for i in items):
            return pairs                   # a path beside a plan set: left for the quantity API to say

        def written(name: str) -> list[str]:
            if name in RELATION_SETS or name not in self.relation_sets:
                return [name]
            return [r for n in self.relation_sets[name] for r in written(str(n).strip())]

        return "+".join(dict.fromkeys(r for i in items for r in written(i)))

    def scenario_spec(self, name: str) -> dict:
        """The complete spec of a simulation scenario at this scale (cached)."""
        if name not in self._specs:
            from ..study import complete

            self._specs[name] = complete(self.plan.scenarios[name].spec_for(self.scale))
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

    def lowered(self, claim_id: str | None = None) -> list[dict]:
        """How claims lower to quantity requests: for the simulation checks of ``claim_id`` (every
        claim when None), one entry per scenario it runs in,

        ``{"claim", "scenario", "method", "form", "relation", "problem", "requests"}``

        where ``form`` is how the claim was lowered (``population``, ``identity``,
        ``conditional``, or None for a claim read as written), ``problem`` the reason it cannot
        be run (or None), and ``requests`` the quantity requests its checks measure, each
        ``{"id", "text", "request", "on"}`` (``text`` the canonical request, ``request`` its dict
        form, ``on`` where it is measured). Read-only: nothing is run."""
        from ..quantities import format as qformat

        out = []
        for chk, scenario in self.claim_runs:
            if claim_id is not None and chk.subject["id"] != claim_id:
                continue
            reqs = [{"id": rid, "text": qformat(q), "request": q, "on": dict(on)}
                    for rid, q, on in chk.requests()]
            out.append({"claim": chk.subject["id"], "scenario": scenario, "method": chk.method,
                        "form": chk.form, "relation": chk.relation,
                        "problem": None if chk.problem is None else str(chk.problem),
                        "requests": reqs})
        if claim_id is not None and not out:
            known = sorted({c.subject["id"] for c, _ in self.claim_runs})
            raise EngineError(f"no simulation claim {claim_id!r} in this plan at scale "
                              f"{self.scale!r}" + (f" (claims: {', '.join(known[:8])}...)" if known else ""))
        return out

    # -- building the checks -----------------------------------------------------------------

    def _build(self) -> None:
        self.claim_runs: list[tuple[Check, str]] = []        # (check, scenario)
        self.records_fixed: list[CheckResult] = []           # verdicts known without running
        self.relevant: dict[str, set[str]] = {a.id: set() for a in self.plan.assumptions}
        # (assumption, scenario) -> the claims run there at whose position it is in force; and the
        # pairs its own entry names (expect, a check block's scenarios)
        self.brought_in: dict[tuple[str, str], list[str]] = {}
        self.named: set[tuple[str, str]] = set()
        for c in self.plan.claims:
            if c.status != "active":
                continue
            if c.kind == "qualitative":
                self.records_fixed.append(CheckResult(
                    {"type": "claim", "id": c.id}, "derived", "simulation", "not_applicable",
                    relation=c.relation, reason="a qualitative claim is not checkable until it is given an operational form"))
                continue
            methods = [m for m in c.methods if m in ("simulation", "self")]
            if methods:
                sims = [s for s in c.scenarios if s in self.sim]
                if not sims:
                    self.records_fixed.append(CheckResult(
                        {"type": "claim", "id": c.id}, "derived", methods[0], "not_applicable",
                        relation=c.relation, reason="the claim lists no simulation scenario"))
                for s in sims:
                    chk = self._claim_check(c, "self" if "self" in methods else "simulation", s)
                    self.claim_runs.append((chk, s))
                    # design 4.5: an assumption is judged in a scenario for the claims at whose
                    # position it is in force and that run there (not for a claim that only
                    # cites it in rests_on from outside its scope)
                    for e in self.in_force(c.id):
                        if e["id"] in self.relevant and e["status"] == "active":
                            self.relevant[e["id"]].add(s)
                            self.brought_in.setdefault((e["id"], s), []).append(c.id)
            if "pedigree" in c.methods:
                for s in c.scenarios:
                    if self.plan.scenarios.get(s) is not None and self.plan.scenarios[s].kind == "pedigree":
                        self.records_fixed.append(CheckResult(
                            {"type": "claim", "id": c.id}, "derived", "pedigree", "not_run",
                            scenario=s, relation=c.relation, messages=["exact evaluation on a figure pedigree waits for "
                                                  "quantities to build a pedigree from its spec (Q4)"]))
        for a in self.plan.assumptions:
            if a.status != "active" or a.excluded:
                continue
            for s in a.expect:
                if s in self.sim:
                    self.relevant[a.id].add(s)
                    self.named.add((a.id, s))
            for kind in ("structural", "derived", "sensitivity"):
                block = a.checks.get(kind)
                blocks = block if isinstance(block, list) else [block]
                for b in blocks:
                    if isinstance(b, Mapping):
                        named = {s for s in b.get("scenarios", []) if s in self.sim}
                        self.relevant[a.id] |= named
                        self.named |= {(a.id, s) for s in named}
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
            targets = {s for s, ts in targets_needed.items()
                       if f"{a.id}.derived" in ts or any(self._target_assumption(t) == a.id for t in ts)}
            for k, entry in enumerate(self._derived_entries(a)):
                # an entry that names its scenarios (a screening check that needs relatives of
                # unrelated founders) runs there, and where a sweep targets it, only
                own = entry.get("scenarios")
                where = scen if not own else ({s for s in own if s in self.sim} | targets)
                for s in sorted(where):
                    self.assumption_runs.append((self._assumption_check(a, k, entry, s), s))
        self.eq_runs: list[tuple[Check, str]] = []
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
        self._equilibrium_checks()

    def _equilibrium_checks(self) -> None:
        """Design 4.5: a scenario with ``equilibrium`` gets one derived check per quantity that a
        claim reads at equilibrium (``on: {generation: eq}``), that the quantity shows no trend over
        the window. Per replicate the check measures the *drift*, the change of the least-squares
        line over the window (`_reduce_window`), against 0 within a band of a fraction of the
        quantity's window mean (the scenario's ``equilibrium.tolerance``, default the policy's
        zero width as a relative band); the judge then treats it like any derived check, with the
        spread of the drift across replicates (or, with one, its within-run standard error) and
        the three zones, so that "equilibrium was reached" can fail, or be inconclusive when the
        run is too small to say. It is recorded under the claim that first reads the quantity, as a
        derived record with the flag ``equilibrium_trend`` and its own ``provenance.check``."""
        import dataclasses

        seen: set = set()
        for chk, s in list(self.claim_runs):
            eq = self.plan.scenarios[s].equilibrium
            if chk.problem is not None or chk.level != "population" or eq is None:
                continue
            for key, lf in chk.leaves.items():
                if lf.window is None or lf.reduce != "mean":
                    continue
                if all(_invariant(m) for m in _measured(lf)):
                    continue                   # a constant cannot trend: no record to clutter the report
                ident = (s, lf.shown, tuple(sorted(m.rid for m in _measured(lf))))
                if ident in seen:
                    continue
                seen.add(ident)
                tol = dict(eq.get("tolerance") or {})
                if not tol:
                    base = J.default_tolerance(self.policy, "=", True)
                    tol = {"rel": float(base["rel"] if "rel" in base else base["abs"])}
                if "rel" in tol:
                    tol["of"] = "eq_scale"
                name = lf.symbol or key
                # A claim that pools its labels (a regression or a mean over sites) gets a pooled
                # no-trend check: the drift's projection on the window mean, as a fraction of it
                # (`aggregate: projection`). Per site, values over the window are not independent
                # (allele frequencies drift; sampling LD decays over generations), so a per-site
                # test with its error from the residuals of the fit, at thousands of sites, finds
                # "trends" at a few of them; the projection's error comes from the spread across
                # sites (or replicates) instead.
                pooled = chk.options.get("aggregate") in _POOLED_AGGREGATES
                opts = {"aggregate": "projection"} if pooled else {}
                if pooled:
                    tol["of"] = "eq_scale"
                new = Check(f"{chk.key}.equilibrium[{name}]", dict(chk.subject), "=", ex.Sym("eq_trend"),
                            ex.Num(0), tol, opts, {}, "simulation", s)
                new.predicted_zero = True
                new.leaves = {"eq_trend": dataclasses.replace(lf, reduce="drift"), "eq_scale": lf}
                if "rel" in tol or pooled:
                    new.extra["of"] = ex.Sym("eq_scale")
                new.extra["equilibrium"] = {"quantity": lf.shown or key, "window": list(lf.window)}
                self.eq_runs.append((new, s))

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
                if kk not in ("lhs", "rhs", "relation", "tolerance", "scenarios", "for", "method")}
        # `method: self` marks a derived check of something true by construction (a test of the
        # simulator, such as no transmission that mismatches the parents' alleles): judged to
        # floating point, and exempt from the zero-deviation test of a vacuous check (design 4.5)
        method = entry.get("method", "simulation")
        chk = Check(f"{a.id}.derived[{k}]", {"type": "assumption", "id": a.id},
                    entry.get("relation", "≈" if a.kind == "approximation" else "="), None, None,
                    entry.get("tolerance"), opts, dict(entry.get("for") or {}),
                    method if method in ("simulation", "self") else "simulation", scenario=scenario)
        if method not in ("simulation", "self"):
            chk.problem = _Verdict("error", f"a derived check's method is simulation or self, not {method!r}")
            return chk
        self._prepare(chk, entry.get("lhs"), entry.get("rhs"))
        return chk

    def _prepare(self, chk: Check, lhs: Any, rhs: Any) -> None:
        chk.source = (lhs, rhs)
        chk.source_tolerance = copy.deepcopy(chk.tolerance)
        try:
            chk.lhs = _tree(lhs, f"{chk.key}.lhs")
            chk.rhs = _tree(rhs, f"{chk.key}.rhs")
            # a symbol that defines itself for psgs only (`psgs: {define: ...}`) is read as its definition
            chk.lhs = self.plan.substitute_for("psgs", chk.lhs)
            chk.rhs = self.plan.substitute_for("psgs", chk.rhs)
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
                            chk.leaves[key] = self._scale_leaf(node, chk, name)
                    chk.extra[name] = t
            of = (chk.tolerance or {}).get("of")
            if of:
                t = _tree(of, f"{chk.key}.tolerance.of")
                for node in _stat_leaves(t):
                    key = ex.to_text(node)
                    if key not in chk.leaves:
                        chk.leaves[key] = self._scale_leaf(node, chk, "tolerance.of")
                chk.extra["of"] = t
        except _Verdict as v:
            chk.problem = v
        except _lowering.Refusal as r:
            chk.problem = _Verdict(r.verdict, r.reason)
        except (J.JudgeError, EngineError, ex.ExprError, ValueError) as e:
            chk.problem = _Verdict("error", str(e))

    # -- design 5.8: claims lowered from their letters -----------------------------------------

    def _lowered_route(self, chk: Check) -> bool:
        """Whether a check is lowered by `checks.lowering` (`lowering.lowered_route`)."""
        return _lowering.lowered_route(chk.lhs, chk.rhs, chk.for_, chk.options, self.symbols)

    def _spec_value(self, chk: Check):
        """A spec scalar inside a unit-level expression is read from the complete spec the check's
        requests are built for: the scenario's, or a sweep value's (`_for_spec`)."""
        def value(path: str) -> Any:
            if chk.spec is None and not chk.scenario:
                raise KeyError(path)
            try:
                return get_path(chk.spec if chk.spec is not None else self.scenario_spec(chk.scenario),
                                path)
            except EngineError as e:
                raise KeyError(str(e)) from None
        return value

    def _for_spec(self, chk: Check, spec: Mapping | None) -> Check:
        """The check as lowered for a study's own complete spec (design 5.8): a check that inlines
        spec values into its requests is lowered again when the study's values differ (a sweep over
        the parameter changes the request and the measurement); any other is itself."""
        if not chk.spec_paths or spec is None or chk.problem is not None:
            return chk
        try:
            values = tuple(repr(get_path(spec, p)) for p in chk.spec_paths)
            own = tuple(repr(get_path(self.scenario_spec(chk.scenario), p)) for p in chk.spec_paths)
        except EngineError:
            return chk
        if values == own:
            return chk
        key = (chk.key, chk.scenario, values)
        cache = self._respec
        if key not in cache:
            new = Check(chk.key, dict(chk.subject), chk.relation, None, None,
                        copy.deepcopy(chk.source_tolerance), dict(chk.options), dict(chk.for_),
                        chk.method, chk.scenario)
            new.spec = dict(spec)
            self._prepare(new, *chk.source)
            cache[key] = new
        return cache[key]

    def _scale_leaf(self, node: ex.Node, chk: Check, what: str) -> Leaf:
        """A leaf of a tolerance's scale or an error scale: a quantity, never a variable of
        individuals or pairs (which no request would measure: the toy run's R1 centered means
        were ``not_run`` with an empty request for ``p`` in ``of: sqrt(p*q)``)."""
        lf = self._leaf(node, chk)
        if lf.kind == "unit":
            raise _Verdict("error", f"{what}: {ex.to_text(node)} is a variable of individuals, pairs "
                           "or sites, not a quantity; give the scale as a statistic, or index it by "
                           "the claim's letters so that it is lowered with the sides")
        return lf

    def _lowered_leaf(self, req: "_lowering.Request", chk: Check) -> Leaf:
        return self._request(dict(req.request), dict(req.on), chk, dict(req.dims), {}, req.shift)

    def _prepare_lowered(self, chk: Check) -> None:
        # the scale of a relative tolerance and an approximation's error scale are population
        # expressions in the claim's letters too (`sqrt(p*q)` per site): lowered with the sides,
        # so a site parameter in them is a request, not a variable that nothing measures
        extra = {}
        of = (chk.tolerance or {}).get("of")
        if of:
            extra["tolerance.of"] = _tree(of, f"{chk.key}.tolerance.of")
        if chk.options.get("error_scale"):
            extra["error_scale"] = _tree(chk.options["error_scale"], f"{chk.key}.error_scale")
        low = _lowering.lower(chk.lhs, chk.rhs, relation=chk.relation, for_=chk.for_,
                              options=chk.options, symbols=self.symbols,
                              relation_sets=self.relation_sets, spec_value=self._spec_value(chk),
                              extra=extra)
        chk.form = low.form
        chk.level = low.level
        chk.spec_paths = tuple(low.spec_paths)
        if chk.level != "population" and chk.scenario:
            counts = self.plan.scenarios[chk.scenario].counts(self.scale)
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
            means = [self._lowered_leaf(r, chk) for r in low.site_means]
            reqs = [(lf.rid, lf.request, lf.on) for lf in (sl, *sds, *means)]
            chk.extra.update(conditional=True, site_mean_leaves=means, slope=sl.rid, sds=[lf.rid for lf in sds],
                             slope_leaf=sl, sd_leaves=sds, scale=low.scale, regressors=low.regressors,
                             requests=reqs, relations=sl.relations, pooled=low.pooled,
                             site_combine=low.site_combine, pooled_sites=low.pooled_sites)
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
        for name, key_ in (("error_scale", "error_scale"), ("of", "tolerance.of")):
            t = low.extra.get(key_)
            if t is None:
                continue
            for node in _stat_leaves(t):
                key = ex.to_text(node)
                if key in chk.leaves:
                    continue
                if key in low.leaves:
                    chk.leaves[key] = self._lowered_leaf(low.leaves[key], chk)
                else:
                    chk.leaves[key] = self._scale_leaf(node, chk, name)
            chk.extra[name] = t
        if low.ensemble:                           # leaves outside the moments that change per draw
            self._classify_draw_leaves(chk)

    def _classify_draw_leaves(self, chk: Check) -> None:
        """What a leaf outside the ensemble moments that changes with the draw becomes (design 5.8).
        The quantity-against-its-expectation form applies only to a leaf compared with a moment of
        that same quantity (``V_A`` against ``E[V_A]``): it stays read in every draw (`per_draw`).
        Any other such leaf (the ratio of two ensemble moments against a formula in a per-draw
        ``kappa``) is replaced by its mean over the draws, an ensemble ``mean`` leaf, with a
        message, and the claim is an ordinary population claim."""
        moments = {ex.to_text(lf.tree) for lf in chk.leaves.values() if lf.kind == "ensemble"}
        nodes = {ex.to_text(n): n for n in [*_stat_leaves(chk.lhs), *_stat_leaves(chk.rhs)]}
        keep, averaged = [], []
        for k, lf in list(chk.leaves.items()):
            if lf.kind == "ensemble" or not self._redrawn(lf, chk.level):
                continue
            if k in moments:
                keep.append(k)
                continue
            node = nodes.get(k)
            if node is None:
                keep.append(k)                     # not a leaf of the sides (a scale): keep as is
                continue
            chk.leaves[k] = Leaf("ensemble", tree=node, parts={k: lf}, stat="mean",
                                 shown=f"mean over the {chk.level} draws of {lf.shown or k}",
                                 relations=lf.relations)
            averaged.append(k)
        chk.per_draw = tuple(keep)
        if averaged:
            chk.extra["draw_means"] = (
                f"{', '.join(averaged)} changes with the {chk.level} draw but is not compared with "
                f"a moment of itself, so it is replaced by its mean over the draws (design 5.8); "
                "the claim is judged as an ordinary population claim")

    #: What a draw of each level changes, as the needs a request declares (`quantities.needs`):
    #: an effect draw changes the trait values and the effects; a founder draw the alleles and all
    #: that is read from them. The pedigree and the transmissions stay.
    REDRAWN_NEEDS = {"traits": frozenset({"values", "effects"}),
                     "founders": frozenset({"values", "genotypes", "haplotypes"})}

    def _redrawn(self, lf: Leaf, level: str) -> bool:
        """Whether a leaf's value changes from draw to draw at a replicate level (by what its
        requests read); a spec parameter never does."""
        from ..quantities.evaluate import needs

        redrawn = self.REDRAWN_NEEDS.get(level, frozenset())
        for m in _measured(lf):
            try:
                if needs(m.request) & redrawn:
                    return True
            except (ValueError, KeyError):
                return True                        # unknown: read it in every draw
        return False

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

    def _request(self, request: dict, on: dict, chk: Check, dims: dict, select: dict,
                 shift: Mapping | None = None) -> Leaf:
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
        if "pairs" in q:
            q["pairs"] = self._pairs_written_out(q["pairs"])
        on = dict(on) if on else dict(DEFAULT_ON)
        g = on.get("generation")
        if isinstance(g, int) and not isinstance(g, bool) and g >= 0 and chk.scenario:
            on["generation"] = g + self.origin(chk.scenario)    # document time to generation
        window = None
        if on.get("generation") == EQUILIBRIUM:
            window = self._window_times(chk)
            t0 = self.origin(chk.scenario)
            on["generation"] = [t + t0 for t in window]          # document time to generation
            dims["generation"] = _WINDOW_DIM
        elif on.get("generation") == "each":
            dims.setdefault("generation", self._for_letter(chk, _GEN_TYPES) or "generation")
            on["generation"] = self._judged_generations(chk, dims["generation"], shift or {})
        if chk.form is not None and "site" not in dims:
            # a lowered claim with one site letter: every request's sites are that letter, whether
            # its symbol names the slot (gamma_k) or not (p, mean(f_site; by=site)); otherwise
            # the two would be different dimensions and the sides a cross product of them
            site = self._for_letter(chk, _SITE_TYPES)
            if site is not None:
                dims["site"] = site
        rid = _rid(q, on)
        shown = self._shown.setdefault(rid, _request_text(q, on))
        return Leaf("measured", rid, q, dict(on), dims, select, relations=rels, shown=shown,
                    shift=dict(shift or {}), window=window, reduce="mean" if window else None)

    def _window_times(self, chk: Check) -> tuple[int, ...]:
        """The generations (document time) of the scenario's equilibrium window, ``t >= from`` up to
        the last generation of the run (design 4.5)."""
        if not chk.scenario:
            raise _Verdict("error", "a quantity at equilibrium (on: {generation: eq}) needs a scenario")
        eq = self.plan.scenarios[chk.scenario].equilibrium
        if eq is None:
            raise _Verdict("error", f"a quantity is measured at equilibrium (on: {{generation: eq}}) but "
                           f"scenario {chk.scenario!r} has no `equilibrium: {{from: t}}`")
        from ..study.spec import n_generations

        spec = chk.spec if chk.spec is not None else self.scenario_spec(chk.scenario)
        t0 = self.origin(chk.scenario)
        first = self.plan.scenarios[chk.scenario].equilibrium_from(self.scale)
        last = n_generations(spec["population"]) - 1 - t0
        if first + t0 < 0 or last < first:
            raise _Verdict("error", f"scenario {chk.scenario!r}: the equilibrium window t >= {first} is "
                           f"empty (the run's generations are t = {-t0} to {last})")
        return tuple(range(first, last + 1))

    def _judged_generations(self, chk: Check, dim: str, shift: Mapping) -> Any:
        """``on.generation`` of a request measured at every generation of the claim's generation
        letter: with the claim's ``generations`` option, only the generations it judges (document
        time, each moved by the request's shift for ``t+1``, ``t-1``, as absolute generations of the
        scenario); without it, ``each`` (design 5.8)."""
        keep = chk.options.get("generations")
        if keep is None or not chk.scenario or dim != self._for_letter(chk, _GEN_TYPES):
            return "each"
        from ..study.spec import n_generations

        spec = chk.spec if chk.spec is not None else self.scenario_spec(chk.scenario)
        n_gen = n_generations(spec["population"])
        t0 = self.origin(chk.scenario)
        if isinstance(keep, Mapping):
            lo = keep.get("from")
            hi = keep.get("to")
            ts = range(-t0 if lo is None else int(lo), (n_gen - 1 - t0 if hi is None else int(hi)) + 1)
        else:
            ts = [int(t) for t in keep]
        off = int(shift.get(dim, 0))
        gens = sorted({t + off + t0 for t in ts if 0 <= t + off + t0 < n_gen})
        return gens or "each"

    def _stat_leaf(self, node: ex.Node, chk: Check, on: dict, dims: dict, trait: str | None = None,
                   shift: Mapping | None = None) -> Leaf:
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
        return self._request(request, dict(on), chk, dict(dims), select, shift)

    def _registry_leaf(self, node: ex.Sym, chk: Check, on: dict, dims: dict,
                       shift: Mapping | None = None) -> Leaf:
        """A bare name that is not in the symbol table: a registered function, or a variable."""
        from ..quantities import FUNCTIONS, VARIABLES

        if node.name in VARIABLES:
            return Leaf("unit", text=ex.to_text(node))
        if node.name in FUNCTIONS and not node.indices and node.role is None:
            request = {"stat": node.name, "args": []}
            if node.trait is not None:
                request["trait"] = node.trait
            return self._request(request, dict(on), chk, dict(dims), {}, shift)
        raise _Verdict("not_applicable", f"symbol {node.name!r} is not in the symbol table")

    def _symbol_on(self, sym: Symbol, chk: Check) -> tuple[dict, dict, dict]:
        """Where a symbol is measured (design 5.8): the claim's ``on_symbol`` entry for it, else its
        own ``on`` completed by the check's ``on``. A generation letter (``t``, or ``t+1``) is
        measured at every generation, as the dimension that letter names, with the offset as a
        shift of the labels. For a lowered claim, a leaf with no generation of its own is measured
        at every generation when ``for`` has one generation letter. Returns ``(on, dims, shift)``."""
        own = (chk.options.get("on_symbol") or {}).get(sym.id)
        base = dict(own) if own else dict(sym.on or {})
        if not own:
            for k, v in (chk.options.get("on") or {}).items():
                base.setdefault(k, v)
        return self._resolve_on(base, chk)

    def _resolve_on(self, base: Mapping, chk: Check) -> tuple[dict, dict, dict]:
        """``(on, dims, shift)`` of an ``on`` as written: a generation letter (``t``, or ``t+1``) is
        every generation, the dimension that letter names, with the offset as a shift of the
        labels; for a lowered claim, no generation is every generation of its one generation
        letter."""
        on: dict = {}
        dims: dict = {}
        shift: dict = {}
        for k, v in base.items():
            m = _OFFSET.match(v) if isinstance(v, str) else None
            if k == "generation" and v == EQUILIBRIUM:       # the window, not a generation letter
                on[k] = v
            elif k == "generation" and isinstance(v, str) and _LETTER.match(v):
                on["generation"] = "each"
                dims["generation"] = v
            elif k == "generation" and m:
                on["generation"] = "each"
                dims["generation"] = m.group(1)
                shift[m.group(1)] = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
            else:
                on[k] = v
        if chk.form is not None and "generation" not in on:
            letter = self._for_letter(chk, _GEN_TYPES)
            if letter is not None:
                on["generation"] = "each"
                dims["generation"] = letter
        return on, dims, shift

    def _leaf(self, node: ex.Node, chk: Check) -> Leaf:
        if isinstance(node, (ex.Stat, ex.Call)):
            if chk.form is not None:           # a lowered claim reads a generation letter in `on`
                on, dims, shift = self._resolve_on(chk.options.get("on") or {}, chk)
                return self._stat_leaf(node, chk, on, dims, shift=shift)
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
        on, dims, shift = self._symbol_on(sym, chk)
        parts: dict[str, Leaf] = {}
        for n in _stat_leaves(tree):
            key = ex.to_text(n)
            if key in parts:
                continue
            if isinstance(n, ex.Sym):
                part = self._registry_leaf(n, chk, on, dims, shift)
            else:
                part = self._stat_leaf(n, chk, on, dims, node.trait, shift)
            if part.kind == "unit":
                raise _Verdict("error", f"symbol {sym.id!r}: {key} in the binding is a variable of "
                               "individuals or pairs, not a quantity; use it inside a statistic")
            part.shift = dict(shift)
            parts[key] = part
        rels = tuple(sorted({r for part in parts.values() for r in part.relations}))
        shown = ex.to_text(tree)
        window = next((p.window for p in parts.values() if p.window), None)
        if window:                             # the binding's value is averaged, not each statistic
            for part in parts.values():
                part.reduce = None
        return Leaf("expr", tree=tree, parts=parts, relations=rels, shown=shown, window=window,
                    reduce="mean" if window else None)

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
        on, dims, shift = self._symbol_on(sym, chk)
        return self._request(request, on, chk, dims, {}, shift)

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
        for k in ("pairs", "pool", "members", "symmetrize", "where", "by", "trait", "n_pairs", "depth",
                  "seed_key"):
            if k in chk.options:
                index_opts[k] = chk.options[k]
        if "pairs" in index_opts and "pool" not in index_opts and self._relation_set(index_opts["pairs"]):
            index_opts["pool"] = True             # a conditional claim pools a relation set (5.8)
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
        sds, sd_leaves = [], []
        for r in regressors:
            sd = self._request({"stat": "sd", "args": [r], **index_opts}, on, chk, {}, {})
            reqs.append((sd.rid, sd.request, sd.on))
            sds.append(sd.rid)
            sd_leaves.append(sd)
        c_tree = ex.mul(*scalar) if scalar else ex.Num(1)
        for node in _stat_leaves(c_tree):
            key = ex.to_text(node)
            chk.leaves.setdefault(key, self._leaf(node, chk))
        chk.extra.update(conditional=True, slope=sl.rid, sds=sds, scale=c_tree, slope_leaf=sl,
                         sd_leaves=sd_leaves, regressors=regressors, requests=reqs,
                         relations=sl.relations, pooled=bool(index_opts.get("pool")))

    def _relation_set(self, pairs: Any) -> bool:
        """Whether a ``pairs`` value names several relations (a set, or relations joined by +)."""
        names = [p.strip() for p in str(pairs).split("+")]
        return len(names) > 1 or any(n in self.relation_sets for n in names)

    # -- requirements ------------------------------------------------------------------------

    def checks_in(self, scenario: str) -> list[Check]:
        return [c for c, s in [*self.claim_runs, *self.assumption_runs, *self.eq_runs] if s == scenario
                and c.problem is None]

    def _replicates(self, scenario: str) -> int:
        base = self.plan.scenarios[scenario].counts(self.scale).get("population", 1)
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
        spec.pop("tool", None)         # the base is a completion: its retention is resolved, not asked
        seen: dict[str, dict] = {}
        for rid, q, on in requests:
            seen.setdefault(rid, {"id": rid, "quantity": q, "on": dict(on)})
        spec["measurements"] = [seen[k] for k in sorted(seen)]
        spec = complete(spec, completed=True)
        return digest(spec), spec

    def _replicator(self, base: dict, requests: list) -> Callable[[int], tuple[str, dict]]:
        """``r -> _study(base, requests, r)``, completing once: completion depends on the
        replicate only through the seed, so the replicates of one completion are stamped into it
        (`study.complete.with_replicate`)."""
        from ..study import digest
        from ..study.complete import seed_digest, with_replicate

        spec0 = self._study(base, requests, 0)[1]
        pd = seed_digest(spec0["population"])

        def at(replicate: int) -> tuple[str, dict]:
            spec = with_replicate(spec0, replicate, population_digest=pd)
            return digest(spec), spec
        return at

    def requirements(self) -> list[Study]:
        """Every study to run: per simulation scenario with checks, its replicates; per sweep,
        its values times its replicates. A study that serves several roles appears once."""
        return self._requirements()

    def _requirements(self, *, per_replicate: bool = False) -> list[Study]:
        """`requirements`; ``per_replicate`` completes every replicate's sheet on its own instead
        of stamping the replicates of one completion (the same studies, slower; kept to test that)."""
        studies: dict[str, Study] = {}

        def replicator(base: dict, reqs: list) -> Callable[[int], tuple[str, dict]]:
            if per_replicate:
                return lambda r: self._study(base, reqs, r)
            return self._replicator(base, reqs)

        def add(made: tuple[str, dict], role: Role) -> None:
            sid, spec = made
            st = studies.setdefault(sid, Study(sid, spec))
            if role not in st.roles:
                st.roles.append(role)

        for s in sorted(self.sim):
            checks = self.checks_in(s)
            if not checks:
                continue
            reqs = [r for c in checks for r in c.requests()]
            base = self.scenario_spec(s)
            counts = self.plan.scenarios[s].counts(self.scale)
            levels = sorted({c.level for c in checks} - {"population"})
            if levels:                  # one `redraw` for every study of the scenario (design 2.3)
                base = {**base, "redraw": levels}
            # and one retention: what all the scenario's requests need, so that every draw (each
            # asks for some of them) has the same population node
            full = self._study(base, reqs, 0)[1]["population"]["keep_genotypes"]
            base = {**base, "population": {**base["population"], "keep_genotypes": full}}
            R = self._replicates(s)
            if R < 1:
                continue
            # the population's study, then the draws below the population (design 5.8): draw 0
            # is the population's own study
            makers: list[tuple[Callable[[int], tuple[str, dict]], dict | None]] = [
                (replicator(base, reqs), None)]
            for level in levels:
                lreqs = [q for c in checks if c.level == level for q in c.draw_requests()]
                for d in range(1, int(counts.get(level, 1))):
                    spec = copy.deepcopy(base)
                    spec.setdefault("draws", {})[level] = d
                    makers.append((replicator(spec, lreqs), {level: d}))
            for r in range(R):
                for at, draws in makers:
                    add(at(r), Role(s, r) if draws is None else Role(s, r, draws=draws))
        for sw in self.sweeps:
            try:
                values, _ = self._sweep_values(sw.block)
            except EngineError:
                continue                       # reported when judged
            for st in self._sweep_studies_for_indices(sw, range(len(values)),
                                                      per_replicate=per_replicate):
                existing = studies.setdefault(st.digest, Study(st.digest, st.spec))
                for role in st.roles:
                    if role not in existing.roles:
                        existing.roles.append(role)
        return list(studies.values())

    def _crn_replicator(self, spec: dict, reqs: list, base: dict) -> Callable[[int], tuple[str, dict]]:
        """Common Random Numbers (CRN) replicator: pins every sweep value at replicate ``r``
        to the exact integer seed value derived from the base scenario's population digest."""
        from ..study import digest
        from ..study.complete import derive_seed, seed_digest

        spec0 = self._study(spec, reqs, 0)[1]
        base_seed = base["population"].get("seed")
        base_pd = seed_digest(base["population"])
        project = base_seed.get("project", 0) if isinstance(base_seed, Mapping) else int(base_seed or 0)

        def at(replicate: int) -> tuple[str, dict]:
            out = copy.deepcopy(spec0)
            val = derive_seed(int(project), int(replicate), base_pd)
            out["population"]["seed"] = {"project": None, "replicate": None, "value": int(val)}
            return digest(out), out

        return at

    def _sweep_studies_for_indices(self, sw: Sweep, indices: Sequence[int], *,
                                   crn: bool | None = None,
                                   per_replicate: bool = False) -> list[Study]:
        """Build `Study` entries for the given value indices of sweep ``sw``."""
        values, paths = self._sweep_values(sw.block)
        targets = self._targets(sw.block, sw.scenario)
        drv = self._driver(sw.block, sw.scenario)
        base = self.scenario_spec(sw.scenario)
        R = int(sw.block.get("replicates") or self._replicates(sw.scenario))
        use_crn = bool(sw.block.get("crn", self.crn_sweeps)) if crn is None else bool(crn)
        studies: dict[str, Study] = {}
        if R < 1:
            return []
        for k in indices:
            spec = copy.deepcopy(base)
            for p in paths:
                set_path(spec, p, sw.block["parameter"][p][k])
            reqs = [r for c in targets for r in self._for_spec(c, spec).requests()]
            if drv is not None:
                reqs += drv.requests()
            if use_crn:
                at = self._crn_replicator(spec, reqs, base)
            elif per_replicate:
                at = lambda r, _s=spec, _q=reqs: self._study(_s, _q, r)
            else:
                at = self._replicator(spec, reqs)
            for r in range(R):
                sid, sspec = at(r)
                st = studies.setdefault(sid, Study(sid, sspec))
                role = Role(sw.scenario, r, {"check": sw.name, "value": values[k]})
                if role not in st.roles:
                    st.roles.append(role)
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

    def run(self, executor: Any = None, *, sequential: bool = False,
            **sequential_kwargs) -> list[CheckResult]:
        """Requirements, executor (default: `LocalExecutor`), judge.

        Pass ``sequential=True`` to delegate to `run_sequential` (group-sequential replicate
        stopping with alpha spending).
        """
        if sequential:
            return self.run_sequential(executor=executor, **sequential_kwargs)
        executor = executor if executor is not None else _executors.LocalExecutor()
        studies = self.requirements()
        out = executor.run([s.spec for s in studies])
        self.measurements = out.records
        return self.judge(out, studies)

    def run_sequential(self, executor: Any = None, *, batch_size: int | None = None,
                       max_looks: int = 4, spending: str = "obf",
                       min_replicates: int = 2) -> list[CheckResult]:
        """Execute replicates in interim batches with group-sequential alpha-spending stopping.

        Uses O'Brien-Fleming (``spending="obf"``) or Pocock (``spending="pocock"``) boundaries
        from `checks.core.judge.group_sequential_z` so early stopping preserves overall two-sided
        Type I error. Stops early as soon as every simulation check reaches a decisive verdict
        (no ``"inconclusive"`` verdicts remain).
        """
        executor = executor if executor is not None else _executors.LocalExecutor()
        studies = self.requirements()
        main_studies = [st for st in studies if any(r.sweep is None for r in st.roles)]
        sweep_studies = [st for st in studies if all(r.sweep is not None for r in st.roles)]
        reps = sorted({r.replicate for st in main_studies for r in st.roles if r.sweep is None})
        if not reps:
            return self.run(executor=executor)
        R_max = len(reps)
        min_r = max(1, min(int(min_replicates), R_max))
        if batch_size is not None:
            b = max(1, int(batch_size))
            looks = list(range(min_r, R_max, b)) + [R_max]
        else:
            k_looks = max(1, min(int(max_looks), R_max - min_r + 1))
            if k_looks == 1:
                looks = [R_max]
            else:
                pts = np.linspace(min_r, R_max, k_looks)
                looks = sorted({max(min_r, min(R_max, int(round(x)))) for x in pts})
                if looks[-1] != R_max:
                    looks.append(R_max)
        n_looks = len(looks)

        all_records: list = []
        all_errors: list = []
        executed: dict[str, Study] = {}
        prev_r = 0
        base_z = self.z
        final_results: list[CheckResult] = []
        stopped_early = False
        used_look = n_looks
        used_z = base_z
        try:
            for look_idx, r_target in enumerate(looks, start=1):
                batch_reps = set(reps[prev_r:r_target])
                batch_studies = [
                    st for st in main_studies
                    if st.digest not in executed
                    and any(r.sweep is None and r.replicate in batch_reps for r in st.roles)
                ]
                if batch_studies:
                    out = executor.run([s.spec for s in batch_studies])
                    all_records.extend(out.records)
                    all_errors.extend(out.errors)
                    for st in batch_studies:
                        executed[st.digest] = st
                # Also include sweep studies only at the final look (or if already needed)
                if look_idx == n_looks and sweep_studies:
                    rem_sw = [st for st in sweep_studies if st.digest not in executed]
                    if rem_sw:
                        out_sw = executor.run([s.spec for s in rem_sw])
                        all_records.extend(out_sw.records)
                        all_errors.extend(out_sw.errors)
                        for st in rem_sw:
                            executed[st.digest] = st
                z_k = J.group_sequential_z(
                    base_z, look_idx, n_looks,
                    info_fraction=r_target / float(R_max),
                    prev_info_fraction=prev_r / float(R_max),
                    spending=spending,
                )
                self.z = z_k
                cur_results = self.judge(all_records, list(executed.values()), errors=all_errors)
                sim_verdicts = [
                    rec.verdict.value for rec in cur_results
                    if rec.check.value in ("derived",) and rec.method == "simulation"
                ]
                decisive = bool(sim_verdicts) and all(v != "inconclusive" for v in sim_verdicts)
                final_results = cur_results
                used_look = look_idx
                used_z = z_k
                prev_r = r_target
                if decisive and r_target < R_max:
                    stopped_early = True
                    # Run any pending sweeps before returning if plan has sweeps
                    if sweep_studies:
                        rem_sw = [st for st in sweep_studies if st.digest not in executed]
                        if rem_sw:
                            out_sw = executor.run([s.spec for s in rem_sw])
                            all_records.extend(out_sw.records)
                            all_errors.extend(out_sw.errors)
                            for st in rem_sw:
                                executed[st.digest] = st
                            final_results = self.judge(all_records, list(executed.values()),
                                                       errors=all_errors)
                    break
        finally:
            self.z = base_z

        self.measurements = all_records
        summary = {
            "stopped_early": stopped_early,
            "replicates_run": prev_r,
            "replicates_planned": R_max,
            "look": used_look,
            "n_looks": n_looks,
            "spending": spending,
            "z_boundary": used_z,
        }
        self.sequential_summary = summary
        for rec in final_results:
            rec.provenance["sequential"] = dict(summary)
        return final_results

    def run_sweep_bracketed(self, sweep: int | str = 0, executor: Any = None, *,
                            coarse_points: int = 4, refine_points: int | None = None,
                            crn: bool = True) -> tuple[CheckResult, dict[str, Any]]:
        """Run a sensitivity sweep in two stages: (1) a coarse grid across the full range,
        then (2) refinement only inside the bracket(s) where targets trip, using Common Random
        Numbers (``crn=True``) to reduce across-point noise.

        Returns ``(CheckResult, summary_dict)``.
        """
        executor = executor if executor is not None else _executors.LocalExecutor()
        if isinstance(sweep, int):
            sw = self.sweeps[sweep]
        else:
            matches = [s for s in self.sweeps if s.name == sweep or s.aid == sweep]
            if not matches:
                raise EngineError(f"no sweep matching {sweep!r}")
            sw = matches[0]
        values, paths = self._sweep_values(sw.block)
        M = len(values)
        if M == 0:
            raise EngineError(f"sweep {sw.name!r} has no values")

        # Main scenario studies (for own_verdict)
        all_reqs = self.requirements()
        main_studies = [st for st in all_reqs
                        if any(r.sweep is None and r.scenario == sw.scenario for r in st.roles)]
        executed: dict[str, Study] = {}
        all_records: list = []
        all_errors: list = []

        def _exec(study_list: Sequence[Study]) -> None:
            todo = [st for st in study_list if st.digest not in executed]
            if not todo:
                return
            out = executor.run([s.spec for s in todo])
            all_records.extend(out.records)
            all_errors.extend(out.errors)
            for st in todo:
                executed[st.digest] = st

        _exec(main_studies)

        # Stage 1: coarse subset (always includes endpoints 0 and M - 1)
        c_n = max(2, min(int(coarse_points), M))
        coarse_idx = sorted({int(round(x)) for x in np.linspace(0, M - 1, c_n)})
        st1 = self._sweep_studies_for_indices(sw, coarse_idx, crn=crn)
        _exec(st1)

        # Judge Stage 1 on the coarse subset to identify brackets
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
        coarse_block = copy.deepcopy(sw.block)
        coarse_block["parameter"] = {p: [sw.block["parameter"][p][k] for k in coarse_idx]
                                     for p in paths}
        coarse_sw = Sweep(sw.aid, coarse_block, sw.scenario, sw.name)

        def _collect_runs(sw_obj: Sweep, studies_used: Sequence[Study]):
            by_study: dict[str, dict[str, Measurement]] = {}
            for m in all_records:
                m_obj = m if isinstance(m, Measurement) else Measurement.from_dict(m)
                by_study.setdefault((m_obj.provenance or {}).get("study"), {})[m_obj.id] = m_obj
            self._by_study = by_study
            self._errors = {}
            for e in all_errors:
                ed = e.to_dict() if isinstance(e, MeasurementError) else e
                self._errors[(ed.get("study"), ed.get("id"))] = ed.get("error")
            sw_vals = self._sweep_values(sw_obj.block)[0]
            main_r: list[_Run] = []
            swept_r: dict[int, list[_Run]] = {}
            for st in studies_used:
                for role in st.roles:
                    run = _Run(st.digest, st.spec, role.replicate, dict(role.draws or {}))
                    if role.sweep is None and role.scenario == sw_obj.scenario and not role.draws:
                        main_r.append(run)
                    elif role.sweep is not None and role.sweep["check"] == sw_obj.name \
                            and role.scenario == sw_obj.scenario:
                        if role.sweep["value"] in sw_vals:
                            k = sw_vals.index(role.sweep["value"])
                            swept_r.setdefault(k, []).append(run)
            main_r.sort(key=lambda r: r.replicate)
            for lst in swept_r.values():
                lst.sort(key=lambda r: r.replicate)
            return main_r, swept_r

        main_r, swept1 = _collect_runs(coarse_sw, list(executed.values()))
        rec1 = self._judge_sweep(coarse_sw, main_r, swept1)

        # Find brackets from Stage 1
        brackets = [c["trips_between"] for c in (rec1.sweep or {}).get("targets", [])
                    if c.get("trips_between") is not None]
        stage2_idx: list[int] = []
        extra_values: list[dict[str, Any]] = []
        if brackets and numeric:
            coarse_set = set(coarse_idx)
            for a, b in brackets:
                lo, hi = min(float(a), float(b)), max(float(a), float(b))
                inside = [k for k in range(M) if k not in coarse_set and lo < float(values[k]) < hi]
                stage2_idx.extend(inside)
            stage2_idx = sorted(set(stage2_idx))
            # If fine grid had no interior points inside bracket and refine_points > 0, interpolate
            if not stage2_idx and refine_points and len(paths) == 1:
                p0 = paths[0]
                for a, b in brackets:
                    lo, hi = min(float(a), float(b)), max(float(a), float(b))
                    if lo > 0 and hi > 0:
                        pts = np.geomspace(lo, hi, int(refine_points) + 2)[1:-1]
                    else:
                        pts = np.linspace(lo, hi, int(refine_points) + 2)[1:-1]
                    for v in pts:
                        extra_values.append({p0: float(v)})

        if stage2_idx:
            st2 = self._sweep_studies_for_indices(sw, stage2_idx, crn=crn)
            _exec(st2)

        final_idx = sorted(set(coarse_idx) | set(stage2_idx))
        final_block = copy.deepcopy(sw.block)
        final_param = {p: [sw.block["parameter"][p][k] for k in final_idx] for p in paths}
        if extra_values and len(paths) == 1:
            p0 = paths[0]
            for ev in extra_values:
                final_param[p0].append(ev[p0])
            order = sorted(range(len(final_param[p0])), key=lambda i: final_param[p0][i])
            final_param[p0] = [final_param[p0][i] for i in order]
            final_block["parameter"] = final_param
            aug_sw = Sweep(sw.aid, final_block, sw.scenario, sw.name)
            extra_vals_set = {ev[p0] for ev in extra_values}
            aug_idx = [i for i, v in enumerate(final_param[p0]) if v in extra_vals_set]
            _exec(self._sweep_studies_for_indices(aug_sw, aug_idx, crn=crn))
        else:
            final_block["parameter"] = final_param
            aug_sw = Sweep(sw.aid, final_block, sw.scenario, sw.name)

        main_r, swept_all = _collect_runs(aug_sw, list(executed.values()))
        rec_final = self._judge_sweep(aug_sw, main_r, swept_all)
        summary = {
            "sweep": sw.name,
            "crn": bool(crn),
            "full_grid_points": M,
            "stage1_points": len(coarse_idx),
            "stage2_points": len(stage2_idx) + len(extra_values),
            "total_points_run": len(final_idx) + len(extra_values),
            "brackets": brackets,
        }
        rec_final.provenance["bracketed_sweep"] = summary
        self.measurements = all_records
        return rec_final, summary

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
                run = _Run(st.digest, st.spec, role.replicate, dict(role.draws or {}))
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
            runs.sort(key=lambda r: (r.replicate, sorted(r.draws.items())))
        draws = {s: [r for r in runs if r.draws] for s, runs in main.items()}
        main = {s: [r for r in runs if not r.draws] for s, runs in main.items()}
        self._draw_runs = draws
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
        # the no-trend check of each quantity read at equilibrium (design 4.5)
        eq_records = []
        for chk, s in self.eq_runs:
            res = self._judge_check(chk, s, main.get(s, []))
            win = chk.extra["equilibrium"]["window"]
            what = (f"no trend over the equilibrium window t = {win[0]} to {win[-1]} "
                    f"({len(win)} generations) in {chk.extra['equilibrium']['quantity']}: the drift is the "
                    "change of the fitted line over the window")
            if chk.options.get("aggregate") == "projection" and res.get("dims"):
                what += (", pooled over the labels as its projection on their window means (a fraction "
                         "of them)")
            res["messages"] = [what, *(res.get("messages") or [])]
            res["flags"] = ["equilibrium_trend", *(res.get("flags") or [])]
            eq_records.append(self._record(chk, s, res, kind="derived"))
            # the derived check of every assumption that declares `checks.equilibrium` (design 4.5)
            for a in self.plan.assumptions:
                if a.status == "active" and not a.excluded and a.checks.get("equilibrium") is True:
                    self._derived.setdefault((a.id, s), []).append(res)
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
        # claims
        claim_records = []
        for chk, s in self.claim_runs:
            res = self._judge_check(chk, s, main.get(s, []))
            claim_records.append(self._claim_record(chk, s, res))
        # assumption expectations, once it is known which claims run as violation studies
        studies_of = {}
        for rec in claim_records:
            studies_of.setdefault((rec.subject["id"], rec.scenario), []).append(
                "violation_study" in rec.flags)
        self._needed = {}
        for (aid, s), claims in self.brought_in.items():
            self._needed[(aid, s)] = any(not all(studies_of.get((c, s), [True])) for c in claims)
        for rec in [*struct_records, *derived_records, *sens_records]:
            self._expectation_flags(rec)
        out = results + struct_records + derived_records + eq_records + sens_records + claim_records
        self._stamp(out)
        return out

    def _stamp(self, records: Sequence[CheckResult]) -> None:
        """Write ``provenance.item_digest`` (the digest of the compiled item the record judged) and
        ``provenance.plan_digest`` into every record, so that a later reader can tell a record of a
        statement that has since changed from a current one (reader design 8.3)."""
        if getattr(self, "_digests", None) is None:
            self._plan_digest = plan_digest(self.raw)
            self._digests = {(it.get("kind"), it.get("label")): item_digest(it)
                             for it in self.raw.get("items", [])}
        for rec in records:
            key = (rec.subject.get("type"), rec.subject.get("id"))
            if key in self._digests:
                rec.provenance["item_digest"] = self._digests[key]
            rec.provenance["plan_digest"] = self._plan_digest

    def _expectation_flags(self, rec: CheckResult) -> None:
        if rec.subject.get("type") != "assumption" or rec.scenario is None:
            return
        try:
            a = self.plan.assumption(rec.subject["id"])
        except KeyError:
            return
        exp = a.expect.get(rec.scenario)
        v = rec.verdict.value
        if v == "violated":
            if exp == "violated":
                rec.flags.append("expected_violation")
            elif self._needs(a.id, rec.scenario):
                rec.flags.append("unexpected_violation")
            else:
                rec.flags.append("violation_study")
        elif v in ("holds", "by_construction") and exp == "violated":
            rec.flags.append("expected_violation_not_seen")

    def _needs(self, aid: str, scenario: str) -> bool:
        """Whether the plan needs an assumption to hold in a scenario (design 4.5): its entry
        names the scenario (``expect``, a check block's ``scenarios``), or a claim at whose position
        it is in force runs there and is admissible (not a violation study). When the only claims
        that bring it in run there as violation studies, its violation is part of the study."""
        if (aid, scenario) in self.named:
            return True
        return bool(getattr(self, "_needed", {}).get((aid, scenario), False))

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
                          scenario=scenario, scale=self.scale, because=list(sv["because"]),
                          reason=reason,
                          messages=[f"{b.get('path', '')}: {b.get('reason', '')}".strip(": ")
                                    for b in sv["because"] if isinstance(b, Mapping)],
                          figure=None)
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
        optional = self._error_scale_only(chk)
        envs, used = [], []
        for st in studies:
            ms = self._by_study.get(st.digest, {})
            env = {}
            for key, lf in chk.leaves.items():
                try:
                    env[key] = self._leaf_value(lf, ms, st, chk)
                except _Verdict as v:
                    # an approximation's error scale is reported beside the verdict, so a leaf only
                    # it reads (``N_e`` is infinite when no sampled pair shared an allele) that has
                    # no finite value costs the scale, never the verdict
                    if key not in optional or v.verdict != "error":
                        raise
                    self._lost_scale.setdefault(key, v.reason)
            envs.append(env)
            used.append(st)
        return envs, used

    @staticmethod
    def _error_scale_only(chk: Check) -> set[str]:
        """The keys of the leaves that only the check's error scale reads (not a side, not the
        scale of its tolerance)."""
        scale = chk.extra.get("error_scale")
        if scale is None:
            return set()
        used = set()
        for tree in (chk.lhs, chk.rhs, chk.extra.get("of")):
            if tree is not None:
                used.update(ex.to_text(n) for n in _stat_leaves(tree))
        return {ex.to_text(n) for n in _stat_leaves(scale)} - used

    def _missing(self, rid: str, st: _Run) -> _Verdict:
        """A requested measurement with no record: an error line says why (``error``); with none
        either the check was not run (``not_run``)."""
        if not rid:                            # a leaf that asked for nothing: a bug, said plainly
            return _Verdict("error", "a leaf of the check has no request (an internal error of the "
                                     "engine: please report it)")
        shown = self._shown.get(rid, rid)
        err = self._errors.get((st.digest, rid))
        if err:
            return _Verdict("error", f"{shown}: {err}")
        return _Verdict("not_run", f"neither a measurement nor an error was returned for {shown} "
                                   f"(replicate {st.replicate})")

    def _leaf_units(self, lf: Leaf, ms: Mapping[str, Measurement], st: _Run, chk: Check) -> ex.Labeled:
        """A measured leaf's number of units per label, labeled like its value."""
        import dataclasses

        m = ms.get(lf.rid)
        if m is None:
            raise self._missing(lf.rid, st)
        n = m.n_units
        if n is None:
            n = [1] * (len(m.value) if isinstance(m.value, list) else 1)
            n = n if isinstance(m.value, list) else n[0]
        um = dataclasses.replace(m, value=n, se=None, se_method="none")
        val, _ = _labeled(um, lf, self.origin(chk.scenario) if chk.scenario else 0, None, lf.shown,
                          finite=False)
        for dim, off in lf.shift.items():
            if dim in val.dims and off:
                val = ex.Labeled(val.values, val.dims, {**val.labels, dim: val.labels[dim] - off})
        return val

    def _leaf_value(self, lf: Leaf, ms: Mapping[str, Measurement], st: _Run, chk: Check,
                    finite: bool = True):
        if lf.kind == "spec":
            try:
                v = get_path(st.spec, lf.path)
            except EngineError as e:
                raise _Verdict("error", str(e)) from None
            return ex.Labeled.of(float(v)), ex.Labeled.of(0.0)
        if lf.kind == "expr":                  # the arithmetic of a binding, on this replicate's values
            env = {k: self._leaf_value(part, ms, st, chk) for k, part in lf.parts.items()}
            val = self._evaluate(lf.tree, env)
            se = self._propagated_se(lf.tree, env, val)
            return self._reduce_window(lf, val, se) if lf.reduce else (val, se)
        m = ms.get(lf.rid)
        if m is None:
            raise self._missing(lf.rid, st)
        val, se = _labeled(m, lf, self.origin(chk.scenario) if chk.scenario else 0, self._drops,
                           lf.shown, finite=finite)
        for dim, off in lf.shift.items():       # measured at t + off: the labels are t
            if dim in val.dims and off:
                val = ex.Labeled(val.values, val.dims, {**val.labels, dim: val.labels[dim] - off})
                if se is not None:
                    se = ex.Labeled(se.values, se.dims, {**se.labels, dim: se.labels[dim] - off})
        return self._reduce_window(lf, val, se) if lf.reduce else (val, se)

    def _reduce_window(self, lf: Leaf, val: ex.Labeled, se: ex.Labeled | None
                       ) -> tuple[ex.Labeled, ex.Labeled | None]:
        """A replicate's values over the equilibrium window, as one number per label of the other
        dimensions (design 4.5). ``mean``: the average over the generations of the window; its
        within-run standard error is the mean of the per-generation ones, the bound when they are
        perfectly correlated (generations of one run are not independent observations, D-0017),
        and the spread across replicates is what the judge uses. ``drift``: the least-squares slope
        over the window times its span, the change the fitted line makes from the first to the last
        generation; its standard error is the larger of the one propagated from the per-generation
        standard errors and, with three or more generations, the one from the residuals of the fit."""
        dim = _WINDOW_DIM
        if dim not in val.dims:                   # a window of one generation
            if lf.reduce == "drift":
                raise _Verdict("error", f"{lf.shown}: the equilibrium window holds one generation, so "
                               "no trend can be fitted")
            return val, se
        ax = val.dims.index(dim)
        rest = tuple(d for d in val.dims if d != dim)
        labels = {d: val.labels[d] for d in rest}
        t = np.asarray(val.labels[dim], dtype=float)
        y = np.moveaxis(np.asarray(val.values, dtype=float), ax, -1)
        s = None if se is None else np.moveaxis(np.asarray(se.values, dtype=float), ax, -1)
        if lf.reduce == "mean":
            out = y.mean(axis=-1)
            out_se = None if s is None else s.mean(axis=-1)
        else:
            if t.size < 2:
                raise _Verdict("error", f"{lf.shown}: the equilibrium window holds one generation with "
                               "units, so no trend can be fitted")
            tc = t - t.mean()
            sxx = float((tc ** 2).sum())
            span = float(t.max() - t.min())
            w = tc / sxx
            slope = y @ w
            out = slope * span
            ses = []
            if s is not None:
                ses.append(np.sqrt((s ** 2) @ (w ** 2)) * span)
            if t.size >= 3:
                resid = y - (y.mean(axis=-1, keepdims=True) + slope[..., None] * tc)
                ses.append(np.sqrt((resid ** 2).sum(axis=-1) / (t.size - 2) / sxx) * span)
            out_se = None
            for x in ses:
                out_se = x if out_se is None else np.fmax(out_se, x)
        if out_se is not None and not np.isfinite(out_se).any():
            out_se = None
        return (ex.Labeled(out, rest, labels),
                None if out_se is None else ex.Labeled(out_se, rest, labels))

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
        self._lost_scale: dict[str, str] = {}
        if chk.problem is not None:
            return {"verdict": chk.problem.verdict, "reason": chk.problem.reason, "messages": []}
        if not studies:
            return {"verdict": "not_run", "reason": None,
                    "messages": [f"no study was run for scenario {scenario!r}"]}
        try:
            if chk.level != "population":
                return self._judge_ensemble(chk, studies)
            if chk.extra.get("conditional"):
                return self._judge_conditional(chk, studies)
            if chk.extra.get("identity"):
                return self._judge_identity(chk, studies)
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
            if "error_scale" in chk.extra and not self._lost_scale:
                err_scale = [self._evaluate(chk.extra["error_scale"], e) for e in envs]
            out = self._judge_arrays(chk, lhs, rhs, scale, wse, err_scale, excluded, used,
                                     drawn=len(envs) == 1 and self._draw_leaves(chk))
            if "error_scale" in chk.extra and (self._lost_scale or out.get("error_scale") is None):
                why = "; ".join(f"{k}: {r}" for k, r in self._lost_scale.items())
                out["messages"].append("no error scale reported" + (f" ({why})" if why else ""))
            return out
        except _Verdict as v:
            return {"verdict": v.verdict, "reason": v.reason, "messages": []}
        except (J.JudgeError, ex.ExprError) as e:
            return {"verdict": "error", "reason": str(e), "messages": [str(e)]}

    @staticmethod
    def _exact_request(lf: "Leaf") -> bool:
        """Whether a measured leaf carries no sampling noise: ``each(...; over=sites)`` of
        variables that are all parameters (``se`` exact), or with ``se`` stated as exact."""
        from ..quantities import VARIABLES
        from ..quantities.grammar import Expr

        q = lf.request or {}
        if q.get("stat") != "each":
            return False
        if "se" in q:
            return q["se"] == "exact"
        try:
            refs = [r for a in q.get("args", []) for r in Expr(a).refs]
        except Exception:                                 # an argument this cannot read: noisy
            return False
        return bool(refs) and all(r.name in VARIABLES and VARIABLES[r.name].exact for r in refs)

    #: Variables that hold the drawn value of an effect: a statistic over the sites of them is
    #: exact for the realized draw, but the draw is one replicate (`_draw_request`).
    EFFECT_DRAW_VARIABLES = ("beta", "beta_std", "delta")

    @classmethod
    def _draw_request(cls, lf: "Leaf") -> bool:
        """Whether a measured leaf is a statistic of one draw of the effects: ``over=sites`` of
        parameters (all exact), at least one of them a drawn effect (``beta``, ``beta_std``,
        ``delta``), and a statistic that is not a count or an ``each``; or a function of the drawn
        effects (``M_e``, ``kappa_realized``). Its ``se`` of 0 says the
        draw is measured exactly, not that the draw has no noise: a claim about the distribution
        the effects come from (a zero mean, a variance, a slope on the frequency) has the redraw
        as its noise, which a single replicate does not sample (design 4.3, one replicate)."""
        from ..quantities import FUNCTIONS, VARIABLES
        from ..quantities.grammar import Expr

        q = lf.request or {}
        fn = FUNCTIONS.get(q.get("stat"))
        if fn is not None:                                # ``M_e``, ``kappa_realized``: of the draw
            return "effects" in fn.needs
        if q.get("over") != "sites" or q.get("stat") in (None, "each", "count"):
            return False
        try:
            refs = [r for a in q.get("args", []) for r in Expr(a).refs]
        except Exception:                                 # an argument this cannot read: noisy
            return False
        if not refs or not all(r.name in VARIABLES and VARIABLES[r.name].exact for r in refs):
            return False
        return any(r.name in cls.EFFECT_DRAW_VARIABLES for r in refs)

    @staticmethod
    def _reads_effects(lf: "Leaf") -> bool:
        """Whether a measured leaf is computed from the drawn effects: a function that needs them
        (``M_e``, ``kappa_realized``) or a statistic of an expression that reads a variable that
        does (``beta``, ``beta_std``, ``delta``, ``is_causal``)."""
        from ..quantities import FUNCTIONS, VARIABLES
        from ..quantities.grammar import Expr

        q = lf.request or {}
        fn = FUNCTIONS.get(q.get("stat"))
        if fn is not None and "effects" in fn.needs:
            return True
        try:
            refs = [r for a in q.get("args", []) for r in Expr(a).refs]
        except Exception:
            return False
        return any(r.name in VARIABLES and "effects" in VARIABLES[r.name].needs for r in refs)

    def _draw_leaves(self, chk: Check) -> bool:
        """Whether the check is a claim about the distribution the effects are drawn from: one
        side reads a statistic of the draw (`_draw_request`) and the other reads nothing computed
        from the effects (a number, the spec, a frequency, a count). A relation between two
        statistics of the same draw (``max/sum < 1/sqrt(M_e)``) is about the draw and stays exact."""
        def reads(tree, test):
            if tree is None:
                return False
            for node in _stat_leaves(tree):
                lf = chk.leaves.get(ex.to_text(node))
                if lf is not None and any(test(m) for m in _measured(lf)):
                    return True
            return False

        left, right = reads(chk.lhs, self._draw_request), reads(chk.rhs, self._draw_request)
        if left and not reads(chk.rhs, self._reads_effects):
            return True
        return right and not reads(chk.lhs, self._reads_effects)

    @staticmethod
    def _over_labels(lf: "Leaf") -> bool:
        """Whether a measured leaf has one value per label (per site, generation or relation)
        rather than one value for the claim (``N_e``, a correlation, a sum over the sites). The
        leaf's ``dims`` cannot say: a lowered claim adds its site letter to every request."""
        q = lf.request or {}
        gen = (lf.on or {}).get("generation")
        return ("by" in q or q.get("stat") == "each" or isinstance(gen, (list, tuple))
                or any(d != "site" for d in lf.dims))

    def _noise_requests(self, node: ex.Node, chk: Check) -> set[str]:
        """The ids of the requests behind a side that carry sampling noise over the labels: the
        measured leaves indexed over them that are not exact (spec values, numbers, scalar
        quantities such as ``N_e``, and exact ``each`` over site parameters add none)."""
        out: set[str] = set()
        for n in _stat_leaves(node):
            lf = chk.leaves.get(ex.to_text(n))
            if lf is not None:
                out.update(m.rid for m in _measured(lf)
                           if self._over_labels(m) and not self._exact_request(m))
        return out

    def _noisy_sides(self, chk: Check) -> bool:
        """Whether both sides of a regression claim hold statistics with independent sampling
        noise (design 4.3): each side has a noisy request and the two sets of requests (after
        lowering, by canonical request) are not the same. A side of exact quantities only is
        exact."""
        left, right = self._noise_requests(chk.lhs, chk), self._noise_requests(chk.rhs, chk)
        return bool(left) and bool(right) and left != right

    def _judge_arrays(self, chk, lhs, rhs, scale, wse, err_scale, excluded, used,
                      drawn: bool = False) -> dict:
        keep = chk.options.get("generations")
        if keep is not None:
            gdim = self._for_letter(chk, _GEN_TYPES) or "generation"
            lhs = [_restrict(v, gdim, keep) for v in lhs]
            rhs = [_restrict(v, gdim, keep) for v in rhs]
            scale = None if scale is None else [_restrict(v, gdim, keep) for v in scale]
            wse = None if wse is None else _restrict(wse, gdim, keep)
        if chk.options.get("aggregate") == "mean":
            lhs, rhs, scale, wse = _mean_unshared(lhs, rhs, scale, wse)
        dims, labels, L, R, S = _stack(lhs, rhs, scale)
        W = None
        if wse is not None:
            W = _flatten(wse, dims, labels)
        Rn_all = L.shape[0]
        rel_dims = [d for d in dims if d == "relation" or d == self._relation_letter(chk)]
        res: dict[str, Any] = {"dims": dims, "studies": [s.digest for s in used], "messages": []}
        draw_note = None
        if drawn and W is not None and not W.any() and not self._equal_to_rounding(L, R):
            # one replicate, every statistic exact for the one draw of the effects: the zero
            # standard error is the draw measured without sampling error, not an estimate of its
            # redraw noise, so there is none (inconclusive, never violated, on a noise it has not
            # estimated); a deviation of exactly zero (equal by construction) is left to `vacuous`
            W = None
            draw_note = ("one replicate: the statistics are exact for the one draw of the effects, "
                         "which gives no estimate of the noise of a claim about the distribution "
                         "the effects are drawn from; more replicates (redraws) are needed")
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
                                  minimum=float(chk.options.get("min", 0.0)), excluded=excl,
                                  noisy_sides=agg == "regression" and self._noisy_sides(chk))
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
                       messages=list(out["messages"]),
                       reverse_slope=out.get("reverse_slope"), slope_product=out.get("slope_product"))
            if isinstance(out["deviation"], (int, float)) and out.get("se"):
                res["z"] = out["deviation"] / out["se"]
            if out["verdict"] == "not_applicable":       # every row is out of force (D-0034)
                res["reason"] = ("the assumption is not in force for any relation of this check at the "
                                 "claims judged here; its rows are information only")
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
        if draw_note:
            res["messages"].append(draw_note)
        if res.get("verdict") == "inconclusive" and res.get("replicates_needed"):
            res["messages"].append(f"about {res['replicates_needed']} replicates would resolve it "
                                   f"(now {L.shape[0]})")
        if L.shape[0] == 1 and W is not None:
            res["messages"].append("one replicate: within-run standard errors propagated to first "
                                   "order, the two sides taken as independent")
        if err_scale is not None:
            vals = [float(np.nanmean(np.asarray(e.values, dtype=float))) for e in err_scale]
            if np.isfinite(vals).all():
                res["error_scale"] = float(np.mean(vals))
        vacuous = self._vacuous(chk, L, R)
        if vacuous:
            res["flags"].append("vacuous")
            res["messages"].append(vacuous)
        if self._drops:
            res["messages"].append("not judged, no units: " + "; ".join(
                f"{shown} at {'/'.join(map(str, d['levels']))} "
                + ", ".join(str(l[0] if len(l) == 1 else list(l)) for l in sorted(d["labels"], key=str))
                for shown, d in sorted(self._drops.items())))
        return res

    #: Two sides equal to this relative precision in every replicate and label are equal by
    #: construction (rounding apart): the check cannot fail (design 4.5, `vacuous`).
    VACUOUS_RTOL = 1e-12

    def _equal_to_rounding(self, L: np.ndarray, R: np.ndarray) -> bool:
        """Whether the two sides are equal to `VACUOUS_RTOL` in every replicate and label."""
        return bool(L.size and np.isclose(L, R, rtol=self.VACUOUS_RTOL, atol=0.0).all())

    def _side_requests(self, chk: Check, tree: ex.Node) -> set:
        """What a side of a check comes down to: its measured requests (with the labels' shift,
        the selected label and the symbol's index bindings, which make one request two different
        quantities) and its spec values."""
        out = set()
        for node in _stat_leaves(tree):
            lf = chk.leaves.get(ex.to_text(node))
            if lf is None:
                continue
            bind = tuple(node.indices) if isinstance(node, ex.Sym) else ()
            if lf.kind == "spec":
                out.add(("spec", lf.path, bind))
                continue
            for m in _measured(lf):
                out.add((m.rid, lf.stat, tuple(sorted(m.shift.items())),
                         tuple(sorted(m.select.items())), bind))
        return out

    def _vacuous(self, chk: Check, L: np.ndarray, R: np.ndarray) -> str | None:
        """Why a check cannot fail, or None (design 4.5): its two sides come down to the same
        requests (a measured quantity compared with itself; any method and relation), or, for an
        equality judged by a method other than ``self``, the two sides are equal to rounding in every
        replicate and label (a quantity that cannot vary in the scenario, or sides equal by
        construction there). A zero deviation under ``!=``, ``<`` or ``>`` is a failure, not a pass,
        so the second test is for ``=`` and ``≈`` only."""
        if chk.lhs is not None and chk.rhs is not None:
            left, right = self._side_requests(chk, chk.lhs), self._side_requests(chk, chk.rhs)
            if left and left == right:
                return ("vacuous: the two sides come down to the same requests (a measured quantity "
                        "compared with itself), so the check cannot fail")
        if chk.method != "self" and chk.relation in ("=", "≈") and self._equal_to_rounding(L, R):
            return ("vacuous: the two sides are equal to rounding in every replicate and label (the "
                    "deviation is zero with no spread), so in this scenario the check cannot fail")
        return None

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

    # -- conditional claims, identities and ensembles (design 4.3, 5.8) ------------------------

    @staticmethod
    def _cells(val: ex.Labeled) -> dict[tuple, float]:
        """``{((dim, label), ...): value}`` for every cell of a labeled array."""
        out = {}
        arr = np.asarray(val.values, dtype=float)
        if not val.dims:
            return {(): float(arr)}
        for ix in np.ndindex(arr.shape):
            key = tuple((d, _plain_label(val.labels[d][i])) for d, i in zip(val.dims, ix))
            out[key] = float(arr[ix])
        return out

    @staticmethod
    def _at(val: ex.Labeled, key: tuple) -> float:
        """The value of a labeled array at the labels of ``key`` it has (others ignored)."""
        x = val
        for d, lab in key:
            if d in x.dims:
                x = x.sel(d, lab)
        if x.dims:
            raise _Verdict("error", f"a value is still indexed by {list(x.dims)} where one number "
                           "is needed")
        return x.item()

    def _conditional_cells(self, chk: Check, st: _Run) -> tuple[dict, dict]:
        """One study's standardized coefficients of a conditional claim, per label of the fit:
        ``({key: {name: value}}, {key: {name: within-run se}})``. ``slope`` is the coefficient of
        ``U`` over the scale ``C``; the intercept and each ``also`` coefficient (times the spread of
        its regressor) are divided by ``C`` times the spread of ``U`` (design 4.3). A fit made per
        site is first combined over the sites (`_combine_sites`), so sites are never labels of the
        verdict. A regressor with no spread in the fitted index set is an ``error`` naming the
        request (design 5.8)."""
        ms = self._by_study.get(st.digest, {})
        slf = chk.extra["slope_leaf"]
        if ms.get(slf.rid) is None:
            raise self._missing(slf.rid, st)
        sval, sse = self._leaf_value(slf, ms, st, chk, finite=False)
        sds = []
        for lf in chk.extra["sd_leaves"]:
            if ms.get(lf.rid) is None:
                raise self._missing(lf.rid, st)
            sds.append(self._leaf_value(lf, ms, st, chk, finite=False)[0])
        env = {k: self._leaf_value(lf, ms, st, chk) for k, lf in chk.leaves.items()}
        c = self._evaluate(chk.extra["scale"], env)
        names = ["intercept", *slf.request["args"][1:]]
        position = self._coefficient_positions(slf, names)
        regs = chk.extra["regressors"]
        coef = self._cells(sval)
        cse = self._cells(sse) if sse is not None else {}
        groups: dict[tuple, dict[int, tuple[float, float]]] = {}
        for key, v in coef.items():
            lab = dict(key).get("coefficient")
            rest = tuple(kv for kv in key if kv[0] != "coefficient")
            k = position(rest, lab)
            if k is None:
                if not math.isfinite(v):           # a cell of the label grid the record does not have
                    continue                       # (another origin's instance of a regressor)
                raise _Verdict("error", f"the fit has an unexpected coefficient {lab!r}")
            groups.setdefault(rest, {})[k] = (v, cse.get(key, float("nan")))
        groups = {rest: by for rest, by in groups.items() if len(by) == len(names)}
        spreads = {rest: [self._at(sd, rest) for sd in sds] for rest in groups}
        site = chk.extra.get("site_combine")
        if site is not None:
            units = {tuple(kv for kv in k if kv[0] != "coefficient"): u
                     for k, u in self._cells(self._leaf_units(slf, ms, st, chk)).items()}
            means = None
            if len(chk.extra.get("site_mean_leaves") or []) == 2:
                got = []
                for lf in chk.extra["site_mean_leaves"]:
                    if ms.get(lf.rid) is None:
                        raise self._missing(lf.rid, st)
                    got.append({frozenset(k): v for k, v in
                                self._cells(self._leaf_value(lf, ms, st, chk, finite=False)[0]).items()})
                means = {k: (v, got[1].get(k, float("nan"))) for k, v in got[0].items()}
            groups, spreads = self._combine_sites(chk, groups, spreads, units, site, means)
        values: dict[tuple, dict[str, float]] = {}
        ses: dict[tuple, dict[str, float]] = {}
        for rest, by in groups.items():
            s0 = spreads[rest][0]
            if not (math.isfinite(s0) and s0 > 0) or not all(math.isfinite(b[0]) for b in by.values()):
                where = ", ".join(f"{d} {lab}" for d, lab in rest)
                raise _Verdict("error", f"{slf.shown}: the regressor {regs[0]} has no spread in the "
                               f"fitted index set{' at ' + where if where else ''} (replicate "
                               f"{st.replicate}), so the slope is undefined")
            cc = self._at(c, rest)
            out = {"slope": by[1][0] / cc, "intercept": by[0][0] / (cc * s0)}
            se = {"slope": by[1][1] / abs(cc), "intercept": by[0][1] / abs(cc * s0)}
            for j, a in enumerate(regs[1:], start=2):
                sj = spreads[rest][j - 1]
                out[f"also {a}"] = by[j][0] * sj / (cc * s0)
                se[f"also {a}"] = by[j][1] * sj / abs(cc * s0)
            values[rest] = out
            ses[rest] = se
        return values, ses

    @staticmethod
    def _coefficient_positions(slf: Leaf, names: Sequence[str]):
        """``position(labels, coefficient label) -> index in names``: a fit enumerated over origins
        labels its coefficients by the regressors as instantiated for each origin (``x_m[father]``
        for ``x_m[u]`` at ``u = p``), so the request's texts are instantiated the same way."""
        from ..quantities.origins import bind, request_letters

        letters = request_letters(slf.request)
        level_of = {d: lev for lev, d in slf.dims.items()}

        def norm(text: Any) -> str:
            return re.sub(r"\s+", "", str(text))

        exact = {norm(n): k for k, n in enumerate(names)}

        def position(rest: tuple, lab: Any) -> int | None:
            k = exact.get(norm(lab))
            if k is not None or not letters:
                return k
            assign = {}
            for d, value in rest:
                lev = level_of.get(d)
                if lev == "origin" and len(letters) == 1:
                    assign[letters[0]] = value
                elif lev is not None and lev.startswith("origin_"):
                    assign[lev[len("origin_"):]] = value
            if set(assign) != set(letters):
                return None
            for j, n in enumerate(names[1:], start=1):
                try:
                    if norm(bind(str(n), assign)) == norm(lab):
                        return j
                except (ValueError, SyntaxError, KeyError):
                    continue
            return None

        return position

    def _combine_sites(self, chk: Check, groups: dict, spreads: dict, units: dict, site: str,
                       means: dict | None = None) -> tuple[dict, dict]:
        """Per-site coefficients combined within one replicate (design 5.8, until the pooled
        request serves every claim): a coefficient's sites weighted by their number of units times
        the variance of its regressor there (which reproduces the pooled slope up to the per-site
        intercepts), the intercept by the number of units; the spreads pooled the same way. A site
        where the regressor has no spread carries no weight. Labels other than the site (origins,
        generations) stay labels.

        A regressor that reads both people and sites comes with the per-site means of the response
        and of the regressor (``means``, keyed by the labels of a site's cell). Where the regressor
        has spread within the sites, the within-site fits above are used; where it has none (its
        within-site spread is zero or negligible against its values) the across-site fit is: the
        weighted regression, over the sites, of the response's site means on the regressor's, with
        the standard errors of that regression. Which was used is recorded for the verdict's
        message (`_site_fit_note`)."""
        acc: dict[tuple, list] = {}
        for rest, by in groups.items():
            key = tuple(kv for kv in rest if kv[0] != site)
            n = units.get(rest, 1.0)
            n = 1.0 if not math.isfinite(n) else n
            mn = None if means is None else means.get(frozenset(rest))
            acc.setdefault(key, []).append((n, by, spreads[rest], mn))
        modes = self._site_modes.setdefault(chk.key, set())
        out_g, out_s = {}, {}
        for key, sites in acc.items():
            k_coef = len(sites[0][1])
            if means is not None and k_coef == 2:
                across = self._across_site_fit(sites)
                if across is not None:
                    modes.add("across")
                    out_g[key], out_s[key] = across
                    continue
            comb: dict[int, tuple[float, float]] = {}
            spread: list[float] = []
            for j in range(k_coef):
                ws, bs, ss = [], [], []
                for n, by, sp, _ in sites:
                    if j == 0:
                        w = n
                    else:
                        sd = sp[j - 1]
                        w = n * sd ** 2 if math.isfinite(sd) else 0.0
                    b, se = by[j]
                    if w > 0 and math.isfinite(b):
                        ws.append(w)
                        bs.append(b)
                        ss.append(se)
                W = float(np.sum(ws)) if ws else 0.0
                if W <= 0:
                    comb[j] = (float("nan"), float("nan"))
                else:
                    w = np.asarray(ws) / W
                    comb[j] = (float(np.dot(w, bs)), float(np.sqrt(np.sum((w * np.asarray(ss)) ** 2))))
            for j in range(k_coef - 1):
                num = sum(n * sp[j] ** 2 for n, _, sp, _ in sites if math.isfinite(sp[j]))
                den = sum(n for n, _, sp, _ in sites if math.isfinite(sp[j]))
                spread.append(math.sqrt(num / den) if den > 0 else float("nan"))
            if not (spread and spread[0] > 0):
                raise _Verdict("error", f"{chk.extra['slope_leaf'].shown}: the regressor "
                               f"{chk.extra['regressors'][0]} has no spread within any site, so a "
                               "fit per site is undefined; the claim waits for the pooled request "
                               "(over=units_and_sites)")
            modes.add("within")
            out_g[key] = comb
            out_s[key] = spread
        return out_g, out_s

    #: A regressor whose pooled within-site spread is below this fraction of its largest site mean
    #: has no spread within the sites (rounding of an exactly constant one).
    WITHIN_SITE_SPREAD = 1e-9

    @staticmethod
    def _across_site_fit(sites: Sequence) -> tuple[dict, list] | None:
        """The across-site fit of one label's sites when the regressor has no spread within them:
        ``({0: (intercept, se), 1: (slope, se)}, [spread of the regressor across sites])``, or
        ``None`` when the regressor does have spread within the sites (or the fit is undefined)."""
        pts = [(n, mn[0], mn[1], sp[0]) for n, _, sp, mn in sites
               if mn is not None and math.isfinite(mn[0]) and math.isfinite(mn[1])]
        if len(pts) < 2:
            return None
        n = np.array([p[0] for p in pts], dtype=float)
        y = np.array([p[1] for p in pts])
        u = np.array([p[2] for p in pts])
        sd = np.array([p[3] for p in pts])
        ok = np.isfinite(sd)
        within = math.sqrt(float(np.sum(n[ok] * sd[ok] ** 2) / np.sum(n[ok]))) if ok.any() else 0.0
        if within > Engine.WITHIN_SITE_SPREAD * float(np.max(np.abs(u))):
            return None
        W = float(n.sum())
        ub, yb = float(n @ u) / W, float(n @ y) / W
        suu = float(n @ (u - ub) ** 2)
        if suu <= 0:
            return None
        b1 = float(n @ ((u - ub) * (y - yb))) / suu
        b0 = yb - b1 * ub
        if len(pts) < 3:
            raise _Verdict("error", "the regressor has no spread within the sites and fewer than three "
                           "sites remain, so the across-site fit has no standard error")
        s2 = float(n @ (y - b0 - b1 * u) ** 2) / (len(pts) - 2)
        return ({0: (b0, math.sqrt(s2 * (1.0 / W + ub ** 2 / suu))), 1: (b1, math.sqrt(s2 / suu))},
                [math.sqrt(suu / W)])

    def _site_fit_note(self, chk: Check) -> str:
        """Which per-site fit judged a conditional claim whose regressor reads people and sites."""
        modes = self._site_modes.get(chk.key) or set()
        reg = chk.extra["regressors"][0]
        parts = []
        if "within" in modes:
            parts.append(f"the regressor {reg} has spread within the sites: within-site fits combined")
        if "across" in modes:
            parts.append(f"the regressor {reg} has no spread within the sites: the across-site fit of "
                         "the per-site means")
        return "; ".join(parts)

    def _judge_coefficient_cells(self, chk: Check, per_rep: list[dict], ses_rep: list[dict],
                                 used: Sequence[_Run], note: str, df: int | None = None,
                                 drawn: bool = False) -> dict:
        """Judge standardized coefficients given per replicate and label: the slope against 1, the
        intercept and each ``also`` coefficient against 0, all in the claim's relative band
        (design 4.3), the confidence widened over labels and coefficients (Bonferroni)."""
        keys = [k for k in per_rep[0] if all(k in p for p in per_rep)]
        if not keys:
            raise _Verdict("error", "the fit has no label present in every replicate")
        tol = chk.tolerance or {}
        width = float(tol.get("rel", tol.get("abs", 0.05)))
        zz = J.bonferroni_z(self.z, len(keys))
        rows: list[dict] = []
        verdicts = []
        for key in keys:
            values = {n: [p[key][n] for p in per_rep] for n in per_rep[0][key]}
            targets = {n: (1.0 if n == "slope" else 0.0) for n in values}
            single = ses_rep[0].get(key) if len(per_rep) == 1 else None
            if drawn and single is not None and not any(single.values()):
                single = None                  # the fit of one draw of the effects, exact: no noise estimate
                if "one replicate" not in note:
                    note += ("; one replicate: the fit is exact for the one draw of the effects, which "
                             "gives no estimate of the noise of a claim about the distribution the "
                             "effects are drawn from; more replicates (redraws) are needed")
            pooled = None
            if len(per_rep) > 1 and all(key in s and np.isfinite(list(s[key].values())).all() for s in ses_rep):
                pooled = {n: float(np.sqrt(sum(s[key][n] ** 2 for s in ses_rep)) / len(ses_rep))
                          for n in values}
            verdict, rws = J.judge_coefficients(values, targets, {n: width for n in values}, zz,
                                                single, pooled)
            verdicts.append(verdict)
            for r in rws:
                if key:
                    r["label"] = _plain_label(tuple(lab for _, lab in key))
                rows.append(r)
        verdict = J.worst(verdicts)
        lead = next((r for r in rows if r["verdict"] == verdict), rows[0])
        needs = [r["replicates_needed"] for r in rows if r["replicates_needed"]]
        dims = [d for d, _ in keys[0]]
        pbr = None
        if chk.extra.get("pooled") and used:
            m = self._by_study.get(used[0].digest, {}).get(chk.extra["slope"])
            pbr = (getattr(m, "provenance", None) or {}).get("pairs_by_relation") if m else None
            if pbr is not None:
                for r in rows:
                    r["pairs_by_relation"] = pbr
        rel_dims = [d for d in dims if d == "relation" or d == self._relation_letter(chk)]
        res = {"verdict": verdict,
               "flags": ["single_replicate"] if len(per_rep) == 1 else [],
               "deviation": lead["deviation"], "se": lead["se"], "z": lead["z_score"],
               "band": width, "confidence_z": lead["confidence_z"], "quantile": lead.get("quantile"),
               "df": lead.get("df"), "se_within": lead.get("se_within"), "lhs": lead["value"],
               "rhs": lead["target"], "replicates": len(per_rep), "rows": rows, "dims": dims,
               "rel_dims": rel_dims,
               "replicates_needed": max(needs) if verdict == "inconclusive" and needs else None,
               "studies": [s.digest for s in used],
               "messages": [note],
               "figure": {"kind": "forest", "data": {
                   "dims": [*dims, "coefficient"],
                   "labels": [[*(_as_tuple(r["label"]) if "label" in r else ()), r["coefficient"]]
                              if dims else r["coefficient"] for r in rows],
                   "confidence_z": lead["confidence_z"], "quantile": lead.get("quantile"),
                   **{k: [r[k] for r in rows] for k in ("deviation", "se", "band", "verdict")}}}}
        return res

    def _judge_conditional(self, chk: Check, studies: Sequence[_Run]) -> dict:
        self._site_modes.pop(chk.key, None)
        per_rep, ses_rep, used = [], [], []
        for st in studies:
            v, s = self._conditional_cells(chk, st)
            per_rep.append(v)
            ses_rep.append(s)
            used.append(st)
        regs = chk.extra["regressors"]
        note = (f"conditional: slope of {regs[0]} over the scalar factor against 1; intercept and "
                "extra regressors, standardized, against 0"
                + (" (one regression over the pairs of all the set's relations)"
                   if chk.extra.get("pooled") else ""))
        if chk.extra.get("site_mean_leaves") and self._site_modes.get(chk.key):
            note += "; " + self._site_fit_note(chk)
        drawn = len(per_rep) == 1 and self._draw_request(chk.extra["slope_leaf"])
        return self._judge_coefficient_cells(chk, per_rep, ses_rep, used, note, drawn=drawn)

    #: Relative floating-point tolerance of an identity over units claimed with `=` (design 5.8:
    #: an identity holds for every unit or it does not).
    IDENTITY_TOLERANCE = 1e-9

    def _judge_identity(self, chk: Check, studies: Sequence[_Run]) -> dict:
        """An identity over units (design 5.8): per replicate and label, ``max|lhs - rhs|`` (for
        ``≈``, ``rms(lhs - rhs)``) relative to ``rms(rhs)``, against floating-point tolerance for
        ``=`` and the approximation's relative tolerance for ``≈``. No standard error: the worst
        replicate decides."""
        if chk.relation not in ("=", "≈"):
            raise _Verdict("error", f"an identity over units is claimed with = or ≈, not {chk.relation}")
        ids = chk.extra["identity"]
        D, S, A, used = [], [], [], []
        for st in studies:
            ms = self._by_study.get(st.digest, {})
            got = {}
            for name, lf in ids.items():
                if ms.get(lf.rid) is None:
                    raise self._missing(lf.rid, st)
                got[name] = self._leaf_value(lf, ms, st, chk)[0]
            D.append(got["diff"])
            S.append(got["scale"])
            if "approx" in got:
                A.append(got["approx"])
            used.append(st)
        dims, labels, Dm, Sm, Am = _stack(D, S, A or None)
        if chk.relation == "≈":
            tol = float((chk.tolerance or {}).get("rel", self.policy["approx"].get("rel", 0.05)))
            num = Am
            what = "rms(lhs - rhs) / rms(rhs)"
        else:
            tol = self.IDENTITY_TOLERANCE
            num = Dm
            what = "max|lhs - rhs| / rms(rhs)"
        ratio = np.where(Sm > 0, num / np.where(Sm > 0, Sm, 1.0), num)
        worst = ratio.max(axis=0)
        rows = []
        for k, lab in enumerate(labels):
            rows.append({"label": None if lab is None else _plain_label(lab),
                         "deviation": float(worst[k]), "band": tol,
                         "max_abs_difference": float(Dm[:, k].max()), "rms_rhs": float(Sm[:, k].max()),
                         "verdict": "holds" if worst[k] <= tol else "violated"})
        verdict = "violated" if any(r["verdict"] == "violated" for r in rows) else "holds"
        lead = max(range(len(rows)), key=lambda k: rows[k]["deviation"])
        rel_dims = [d for d in dims if d == "relation" or d == self._relation_letter(chk)]
        return {"verdict": verdict, "flags": [], "deviation": rows[lead]["deviation"], "se": None,
                "band": tol, "lhs": None, "rhs": None, "replicates": len(used), "rows": rows,
                "dims": dims, "rel_dims": rel_dims, "studies": [s.digest for s in used],
                "messages": [f"identity over units: {what} against "
                             + ("floating-point tolerance" if chk.relation == "=" else
                                "the approximation's tolerance")
                             + "; the worst replicate and label decide"],
                "figure": {"kind": "forest" if dims else "interval", "data": {
                    "dims": dims, "labels": [r["label"] for r in rows],
                    "deviation": [r["deviation"] for r in rows], "band": tol}}}

    def _draws_of(self, chk: Check, studies: Sequence[_Run]) -> dict[int, list[_Run]]:
        """The runs of an ensemble check per population replicate: its own study (draw 0) first,
        then the draws of the check's level."""
        out: dict[int, list[_Run]] = {r.replicate: [r] for r in studies}
        for run in getattr(self, "_draw_runs", {}).get(chk.scenario, []):
            if set(run.draws) == {chk.level} and run.replicate in out:
                out[run.replicate].append(run)
        return out

    def _judge_ensemble(self, chk: Check, studies: Sequence[_Run]) -> dict:
        """A claim whose outermost moments average over the draws of a level (design 5.8)."""
        groups = self._draws_of(chk, studies)
        n_pop = len(groups)
        if chk.extra.get("conditional"):
            self._site_modes.pop(chk.key, None)
            per_pop, ses_pop, used = [], [], []
            for r, runs in sorted(groups.items()):
                cells = [self._conditional_cells(chk, run)[0] for run in runs]
                keys = [k for k in cells[0] if all(k in c for c in cells)]
                if n_pop == 1:                 # one population: the draws supply the spread
                    for c in cells:
                        per_pop.append({k: c[k] for k in keys})
                        ses_pop.append({})
                    used += runs
                    continue
                per_pop.append({k: {n: float(np.mean([c[k][n] for c in cells])) for n in cells[0][k]}
                                for k in keys})
                ses_pop.append({})
                used.append(runs[0])
            note = (f"ensemble over the {chk.level} draws: the conditional claim is fitted within each "
                    f"draw and the coefficients averaged over the draws of each population ("
                    + (f"one population: its {len(per_pop)} draws are the replicates)" if n_pop == 1
                       else f"{n_pop} populations are the replicates)"))
            if chk.extra.get("site_mean_leaves") and self._site_modes.get(chk.key):
                note += "; " + self._site_fit_note(chk)
            return self._judge_coefficient_cells(chk, per_pop, ses_pop, used, note)
        if chk.per_draw:
            return self._judge_against_expectation(chk, groups)
        ens = {k: lf for k, lf in chk.leaves.items() if lf.kind == "ensemble"}
        if n_pop == 1 and any(lf.stat != "mean" for lf in ens.values()):
            return {"verdict": "inconclusive", "reason": None, "flags": [],
                    "messages": [f"an ensemble {', '.join(sorted({lf.stat for lf in ens.values()}))} "
                                 "from one population has no standard error; the scenario needs "
                                 "several populations"]}
        envs, used = [], []
        for r, runs in sorted(groups.items()):
            base, draws = self._ensemble_reads(chk, runs, ens)
            if n_pop == 1:
                for d in range(len(runs)):
                    envs.append({**base, **{k: (draws[k][d], None) for k in ens}})
                    used.append(runs[d])
                continue
            envs.append({**base, **self._ensemble_moments(ens, draws)})
            used.append(runs[0])
        lhs = [self._evaluate(chk.lhs, e) for e in envs]
        rhs = [self._evaluate(chk.rhs, e) for e in envs]
        scale = [self._evaluate(chk.extra["of"], e) for e in envs] if "of" in chk.extra else None
        res = self._judge_arrays(chk, lhs, rhs, scale, None, None, set(), used)
        res["messages"].insert(0, f"ensemble over the {chk.level} draws: "
                               + (f"one population, its {len(envs)} draws are the replicates"
                                  if n_pop == 1 else f"{n_pop} populations are the replicates")
                               + "; leaves outside the moments are read on each population's own study")
        if chk.extra.get("draw_means"):
            res["messages"].append(chk.extra["draw_means"])
        return res

    def _ensemble_reads(self, chk: Check, runs: Sequence[_Run], ens: Mapping[str, Leaf]
                        ) -> tuple[dict, dict]:
        """One population's reads: the leaves outside the moments on its own study (draw 0), and
        each ensemble leaf's argument in every draw (``{key: [value per draw]}``)."""
        ms0 = self._by_study.get(runs[0].digest, {})
        base = {k: self._leaf_value(lf, ms0, runs[0], chk) for k, lf in chk.leaves.items()
                if lf.kind != "ensemble" and k not in chk.per_draw}
        draws: dict[str, list] = {k: [] for k in ens}
        for run in runs:
            ms = self._by_study.get(run.digest, {})
            for k, lf in ens.items():
                penv = {pk: self._leaf_value(p, ms, run, chk) for pk, p in lf.parts.items()}
                draws[k].append(self._evaluate(lf.tree, penv))
        self._refuse_identical_draws(chk, draws)
        return base, draws

    @staticmethod
    def _refuse_identical_draws(chk: Check, draws: Mapping[str, Sequence]) -> None:
        """Backstop of the ensemble forms (design 2.3): a draw-level leaf whose value is exactly the
        same in every draw of a population has no spread, whatever the cause (a redraw that changed
        nothing the claim reads, a trait that stayed in the population node), and an ensemble over
        it would hold or fail for no reason about the claim; it is an ``error``."""
        for k, vals in draws.items():
            if len(vals) < 2:
                continue
            first = np.asarray(vals[0].values, dtype=float)
            if all(np.array_equal(first, np.asarray(v.values, dtype=float), equal_nan=True)
                   for v in vals[1:]):
                raise _Verdict("error", f"the {len(vals)} {chk.level} draws of {k} are identical (zero "
                               "spread across the draws of a population): the redraw changed nothing "
                               "this claim reads, so an ensemble over it says nothing about the claim")

    @staticmethod
    def _ensemble_moments(ens: Mapping[str, Leaf], draws: Mapping[str, list]) -> dict:
        """The ensemble leaves of one population: the mean or variance (denominator one less than
        the draws) or standard deviation over its draws."""
        env = {}
        for k, lf in ens.items():
            vals = draws[k]
            mean = vals[0]
            for v in vals[1:]:
                mean = mean.binary(v, np.add)
            mean = mean.unary(lambda a, n=len(vals): a / n)
            if lf.stat == "mean":
                env[k] = (mean, None)
                continue
            if len(vals) < 2:
                raise _Verdict("inconclusive", f"an ensemble {lf.stat} needs at least two draws")
            acc = None
            for v in vals:
                sq = v.binary(mean, lambda a, b: (a - b) ** 2)
                acc = sq if acc is None else acc.binary(sq, np.add)
            var = acc.unary(lambda a, n=len(vals): a / (n - 1))
            env[k] = (var if lf.stat == "var" else var.unary(np.sqrt), None)
        return env

    def _judge_against_expectation(self, chk: Check, groups: Mapping[int, list[_Run]]) -> dict:
        """A quantity against its own expectation (``V_A ≈ E[V_A]``, design 5.8): a leaf outside
        the ensemble moments changes with the draw, so it is read in every draw, and the claim says
        that a typical draw is close to the expectation. The mean deviation over draws is zero by
        construction and is not judged. The judged number is the root mean square over the draws of
        the deviation relative to the band's reference (``|rhs|``, or the ``of`` scale): the
        coefficient of variation of the quantity for ``V_A ≈ E[V_A]``. Its standard error is that
        number over ``sqrt(2 df)``, with ``df`` the draws less one, summed over the populations
        (each population's expectation is estimated from its own draws). The interval is the
        number ``± q se``, ``q`` the Student quantile on ``df`` (design 4.3), widened over labels:
        the claim holds when the interval lies below the tolerance and is violated when above."""
        if chk.relation not in ("=", "≈"):
            raise _Verdict("error", f"a quantity against its expectation is claimed with = or ≈, "
                           f"not {chk.relation}")
        ens = {k: lf for k, lf in chk.leaves.items() if lf.kind == "ensemble"}
        varying = {k: chk.leaves[k] for k in chk.per_draw}
        lhs, rhs, scale, used = [], [], [], []
        df = 0
        for r, runs in sorted(groups.items()):
            if len(runs) < 2:
                continue
            base, draws = self._ensemble_reads(chk, runs, ens)
            moments = self._ensemble_moments(ens, draws)
            self._refuse_identical_draws(chk, {k: [self._leaf_value(lf, self._by_study.get(run.digest, {}),
                                                                    run, chk)[0] for run in runs]
                                               for k, lf in varying.items()})
            for run in runs:
                ms = self._by_study.get(run.digest, {})
                env = {**base, **moments,
                       **{k: self._leaf_value(lf, ms, run, chk) for k, lf in varying.items()}}
                lhs.append(self._evaluate(chk.lhs, env))
                rhs.append(self._evaluate(chk.rhs, env))
                if "of" in chk.extra:
                    scale.append(self._evaluate(chk.extra["of"], env))
                used.append(run)
            df += len(runs) - (1 if ens else 0)
        if not lhs or df < 1:
            return {"verdict": "inconclusive", "reason": None, "flags": [],
                    "messages": [f"a quantity against its expectation over the {chk.level} draws needs "
                                 "at least two draws of a population"]}
        dims, labels, L, R, S = _stack(lhs, rhs, scale or None)
        tol = dict(chk.tolerance or {})
        ref = S if "of" in tol else R
        width = float(tol["rel"]) if "rel" in tol else float(tol.get("abs", 0.0))
        rel = (L - R) / np.abs(ref) if "rel" in tol else (L - R)
        band = J.band(tol, R, S) / (np.abs(ref) if "rel" in tol else 1.0)   # per draw, in rel units
        if not np.isfinite(rel).all():
            raise _Verdict("error", "a relative deviation is not finite (the reference is zero)")
        cv = np.sqrt(np.sum(rel ** 2, axis=0) / df)
        se = cv / math.sqrt(2.0 * df)
        width = float(np.min(band)) if band.size else width
        zz = J.bonferroni_z(self.z, len(labels))
        q = J.student_quantile(zz, df)
        rows = []
        for k, lab in enumerate(labels):
            lo, hi = cv[k] - q * se[k], cv[k] + q * se[k]
            verdict = "holds" if hi <= width else "violated" if lo > width else "inconclusive"
            rows.append({"label": None if lab is None else _plain_label(lab), "lhs": float(cv[k]), "rhs": 0.0,
                         "deviation": float(cv[k]),
                         "se": float(se[k]), "band": width, "confidence_z": zz, "quantile": q, "df": df,
                         "interval": [float(lo), float(hi)], "verdict": verdict,
                         "mean_lhs": float(np.mean(L[:, k])), "mean_rhs": float(np.mean(R[:, k]))})
        verdict = J.worst([r["verdict"] for r in rows])
        lead = max(range(len(rows)), key=lambda k: rows[k]["deviation"])
        what = "relative deviation" if "rel" in tol else "deviation"
        n_pop = len([1 for runs in groups.values() if len(runs) >= 2])
        # the record shows what was judged (the toy run's R40 showed the two sides' means, equal by
        # construction, beside a violated verdict): `lhs` is the root mean square relative
        # deviation, against 0 within the band; the sides' means stay in the rows as information
        lead_row = rows[lead]
        return {"verdict": verdict, "flags": [], "deviation": lead_row["deviation"],
                "se": lead_row["se"], "band": width, "confidence_z": zz, "quantile": q, "df": df,
                "lhs": lead_row["deviation"], "rhs": 0.0,
                "replicates": n_pop, "rows": rows, "dims": dims, "rel_dims": [],
                "studies": [s.digest for s in used],
                "messages": [f"a quantity against its expectation over the {chk.level} draws: the "
                             f"root mean square over {len(used)} draws of {n_pop} population(s) of the "
                             f"{what} (for V ≈ E[V], the coefficient of variation of V) against the "
                             f"tolerance, standard error over sqrt(2 x {df}) (design 5.8); the "
                             "leaves that change with the draw are read in every draw",
                             f"judged: {what} {lead_row['deviation']:.4g} (root mean square over the "
                             f"draws) against the band {width:.4g}; the means of the two sides "
                             f"({lead_row['mean_lhs']:.6g} and {lead_row['mean_rhs']:.6g}) agree by "
                             "construction and are not what is judged"],
                "figure": {"kind": "forest" if dims else "interval", "data": {
                    "dims": dims, "labels": [r["label"] for r in rows],
                    "deviation": [r["deviation"] for r in rows], "se": [r["se"] for r in rows],
                    "band": width, "confidence_z": zz, "quantile": q}}}

    # -- records -----------------------------------------------------------------------------

    def _record(self, chk: Check, scenario: str, res: Mapping, kind: str = "derived") -> CheckResult:
        v = res["verdict"]
        reason = res.get("reason") if v == "not_applicable" else None
        msgs = list(res.get("messages") or [])
        if v in ("error", "not_run") and res.get("reason"):
            msgs.insert(0, res["reason"])
        # design 4.6: the relation judged, and for a sign or inequality claim its margin `min` and
        # no band (a deviation of 0.49 under != is not a failed equality); `<` and `>` apply no
        # tolerance at all
        ineq = chk.relation in J.INEQUALITIES
        tolerance = dict(chk.tolerance) if chk.tolerance and chk.relation != "<" \
            and chk.relation != ">" else None
        figure = res.get("figure")
        rows = [dict(r) for r in res.get("rows") or []]
        if ineq:
            if isinstance(figure, Mapping) and isinstance(figure.get("data"), Mapping) \
                    and "band" in figure["data"]:
                figure = {**figure, "data": {**figure["data"], "band": None}}
            for r in rows:
                if "band" in r:
                    r["band"] = None
        return CheckResult(
            dict(chk.subject), kind, chk.method, v, scenario=scenario, scale=self.scale,
            relation=chk.relation, min=float(chk.options.get("min", 0.0)) if ineq else None,
            flags=list(res.get("flags") or []), lhs=res.get("lhs"), rhs=res.get("rhs"),
            deviation=res.get("deviation"), se=res.get("se"), z=res.get("z"),
            tolerance=tolerance, band=None if ineq else res.get("band"),
            confidence_z=res.get("confidence_z"), quantile=res.get("quantile"), df=res.get("df"),
            se_within=res.get("se_within"), replicates=res.get("replicates"),
            replicates_needed=res.get("replicates_needed"), error_scale=res.get("error_scale"),
            reverse_slope=res.get("reverse_slope"), slope_product=res.get("slope_product"),
            table=rows, figure=figure,
            messages=msgs, reason=reason,
            provenance={"studies": list(res.get("studies") or []), "tool": _tool(),
                        "code": _code(), "check": chk.key})

    def _status(self, aid: str, scenario: str, entry: Mapping | None, except_pairs: set[str]) -> str:
        sv = self.structural_verdict(aid, scenario, entry)
        derived = []
        for res in self._derived.get((aid, scenario), []):
            if "vacuous" in (res.get("flags") or []):
                continue                       # a check that cannot fail is no evidence (4.5)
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
        # design 4.5: every assumption in force at the claim's position, partial ends included, as
        # {id, status, except_pairs, applies}; `applies` is false when every relation the result
        # refers to is among the pairs it no longer holds for
        applicable = [aid for aid in entries if applies(aid, record_refs)]
        rec.in_force = [{"id": aid, "status": entries[aid]["status"],
                         "except_pairs": list(entries[aid]["except_pairs"]),
                         "applies": aid in applicable} for aid in entries]
        rec.rests_on = statuses(record_refs)
        # admissibility: an applicable in-force assumption violated structurally
        broken = []
        for aid in applicable:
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
        if "vacuous" in rec.flags:             # a check that cannot fail confirms nothing (4.5)
            if rec.diagnosis in ("confirmed", "holds_despite"):
                rec.diagnosis = None
            for row in rows:
                if row.get("diagnosis") in ("confirmed", "holds_despite"):
                    row["diagnosis"] = None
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
                               scale=self.scale, messages=[str(e)])
        targets = self._targets(block, scenario)
        if not targets:
            return CheckResult(subject, "sensitivity", "simulation", "error", scenario=scenario,
                               scale=self.scale,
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
                runs = swept.get(k, [])
                res = self._judge_check(self._for_spec(t, runs[0].spec if runs else None), scenario, runs)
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
            subject, "sensitivity", "simulation", verdict, scenario=scenario, scale=self.scale,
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


def _code() -> str:
    from .codeversion import code_version

    return code_version()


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
    if isinstance(g, list):
        return f"generations {g[0]} to {g[-1]}" if g else "no generation"
    return "every generation" if g == "each" else f"generation {g}"


def _labeled(m: Measurement, lf: Leaf, t0: int = 0, drops: dict | None = None,
             shown: str | None = None, finite: bool = True) -> tuple[ex.Labeled, ex.Labeled | None]:
    """A record's value (and standard error) as labeled arrays, dimensions named per the leaf.

    Labels with no units (value null, or ``n_units`` 0) are left out and noted in ``drops`` (request
    text -> labels); a record with none left is an ``error`` naming the request and generation.
    The labels of the generation dimension become document time, ``t = generation - t0``."""
    shown = shown or lf.shown or m.id
    se_none = m.se_method in (None, "none") or m.se is None
    if m.index is None:
        if _units(m.n_units, 1)[0] == 0:
            raise _Verdict("error", f"{shown}: no units at {_where(m.on)}, so it has no value")
        n = _known_units(m.n_units, 1)[0]
        if m.value is None or (n > 0 and _is_nan(m.value)):
            raise _Verdict("error", f"{shown}: no value at {_where(m.on)}" + (
                f" although it has {_count(n)} units: {DEGENERATE}" if n > 0 else ""))
        v = float(m.value)
        if finite and not math.isfinite(v):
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
    null = np.array([x is None for x in raw], dtype=bool)
    known = _known_units(m.n_units, values.size)
    degenerate = (null | np.isnan(values)) & (known > 0)      # null, or NaN ("nan" in a file)
    if finite and degenerate.any():
        # a value the quantity could not give although it had units (a slope with a regressor that
        # does not vary, a variance of a response with no finite value): never a label to drop
        bad = [list(l) if len(l) > 1 else l[0] for l, d in zip(map(tuple, labels), degenerate) if d]
        raise _Verdict("error", f"{shown}: no value at {len(bad)} of {values.size} "
                       f"{'/'.join(levels)} labels "
                       f"({', '.join(map(str, bad[:4]))}{', ...' if len(bad) > 4 else ''}) although "
                       f"they have units: {DEGENERATE}")
    empty = (null & finite) | (units == 0)   # finite=False keeps NaN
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
    if finite and not np.isfinite(values).all():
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


#: Why a quantity with units has no value (design 3.5, with the quantities' null for a degenerate
#: statistic): the check is an error naming the request, never a label silently dropped.
DEGENERATE = ("the statistic is undefined there (a regressor or a variable with no spread, or no "
              "finite value to average), so the check cannot be judged")


def _count(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else str(n)


def _is_nan(x: Any) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _known_units(n_units: Any, size: int) -> np.ndarray:
    """A record's ``n_units`` per label where it is stated, NaN where it is not."""
    if n_units is None:
        return np.full(size, np.nan)
    if np.size(n_units) not in (1, size):
        return np.full(size, np.nan)
    return np.broadcast_to(np.asarray([np.nan if x is None else x for x in np.atleast_1d(n_units)],
                                      dtype=float), (size,))


def _units(n_units: Any, size: int) -> np.ndarray:
    """A record's ``n_units`` as one count per label (None: unknown, taken as positive)."""
    if n_units is None:
        return np.ones(size)
    return np.broadcast_to(np.asarray([np.nan if x is None else x for x in np.atleast_1d(n_units)],
                                      dtype=float), (size,)) if np.size(n_units) in (1, size) else np.ones(size)


def _mean_unshared(lhs: list, rhs: list, scale: list | None, wse: "ex.Labeled | None"):
    """For a check that aggregates by the mean: a dimension on which the replicates share no label
    (each replicate sampled its own sites or site pairs) cannot be matched across replicates, so
    every replicate is averaged over it first (over its finite entries) and the per-replicate means
    are judged. The mean of a deviation is the deviation of the means, so the aggregate is the same
    statistic; a side without the dimension (a constant) is left as it is. A dimension the
    replicates do share, wholly or partly, is untouched. The pooled within-run SE is dropped when
    it carries such a dimension (it is a diagnostic and has no per-replicate form here)."""
    allv = [*lhs, *rhs, *(scale or [])]
    if len(lhs) < 2:
        return lhs, rhs, scale, wse
    dropped = []
    for d in dict.fromkeys(d for v in allv for d in v.dims):
        sets = [set(v.labels[d].tolist()) for v in allv if d in v.dims]
        if not set.intersection(*sets):
            dropped.append(d)
    if not dropped:
        return lhs, rhs, scale, wse

    def collapse(v: ex.Labeled) -> ex.Labeled:
        for d in dropped:
            if d in v.dims:
                axis = v.dims.index(d)
                vals = np.asarray(v.values, dtype=float)
                fin = np.isfinite(vals)
                n = fin.sum(axis=axis)
                tot = np.where(fin, vals, 0.0).sum(axis=axis)
                rest = tuple(x for x in v.dims if x != d)
                v = ex.Labeled(np.where(n > 0, tot / np.maximum(n, 1), np.nan), rest,
                               {x: v.labels[x] for x in rest})
        return v

    if wse is not None and any(d in wse.dims for d in dropped):
        wse = None
    return ([collapse(v) for v in lhs], [collapse(v) for v in rhs],
            None if scale is None else [collapse(v) for v in scale], wse)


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
    dl = {d for v in lhs for d in v.dims}
    dr = {d for v in rhs for d in v.dims}
    if dl and dr and not dl & dr:
        raise _Verdict("error", f"the left side is indexed by {sorted(dl)} and the right side by "
                       f"{sorted(dr)}, with no index in common: the sides would be compared over "
                       "every combination of the two, which no claim means")
    common = {}
    for d in dims:
        sets = [set(v.labels[d].tolist()) for v in allv if d in v.dims]
        common[d] = sorted(set.intersection(*sets), key=lambda x: (str(type(x)), x))
        if not common[d]:
            raise _Verdict("error", f"the two sides share no label of {d!r} in every replicate")
    import itertools

    grid = list(itertools.product(*(common[d] for d in dims)))

    def _label_array(items: list) -> np.ndarray:
        if items and isinstance(items[0], tuple):
            a = np.empty(len(items), dtype=object)
            a[:] = items
            return a
        return np.asarray(items)

    common_arr = {d: _label_array(common[d]) for d in dims}
    shape = tuple(len(common[d]) for d in dims)

    def flat(v: ex.Labeled) -> np.ndarray:
        return np.broadcast_to(v._expand(dims, common_arr), shape).ravel()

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
    if not labels:
        return np.asarray([], dtype=v.values.dtype)
    if not v.dims:
        return np.full(len(labels), v.item())
    dim_pos = {d: i for i, d in enumerate(dims)}
    pos_maps = {}
    for d in v.dims:
        labs = v.labels[d].tolist()
        pm = {lab: i for i, lab in enumerate(labs)}
        if len(pm) != len(labs):
            raise ex.ExprError(f"duplicate labels in dimension {d!r}")
        pos_maps[d] = pm
    tups = [_as_tuple(lab) for lab in labels]
    idx = []
    for d in v.dims:
        p = dim_pos[d]
        pm = pos_maps[d]
        try:
            idx.append(np.array([pm[t[p]] for t in tups], dtype=np.intp))
        except KeyError as e:
            raise ex.ExprError(f"label {e.args[0]!r} found 0 times in dimension {d!r}") from None
    return np.asarray(v.values[tuple(idx)])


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
    the plan expected it to hold, any structural-measured conflict, any violated no-trend check of
    an equilibrium window (design 4.5), or (strict) any result
    inconclusive; else 0 (section 4.6)."""
    for r in results:
        v = r.verdict.value
        if v == "error":
            return 1
        if r.diagnosis is not None and r.diagnosis.value == "discrepancy":
            return 1
        if "unexpected_violation" in r.flags or "structural_measured_conflict" in r.flags:
            return 1
        if "equilibrium_trend" in r.flags and v == "violated":     # equilibrium was not reached
            return 1
        if strict and v == "inconclusive":
            return 1
    return 0
