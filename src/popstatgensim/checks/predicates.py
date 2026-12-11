"""Structural predicates over a complete spec (integration design, section 4.2).

A structural check answers, with yes or no and a reason, whether a simulation *as specified*
satisfies an assumption. It reads the spec (a plain dict) and nothing else: it runs no
simulation. A predicate is plain data (JSON/YAML friendly) built from four kinds of leaf and
three combinators::

    {path: population.genome.kind, equals: unlinked}          # also in, is_null, not_null,
                                                              # lt, le, gt, ge; ``default:`` makes
                                                              # a missing path read as that value
    {every: population.traits.y.components,                   # also ``some``; each item is the
     satisfies: {path: kind, in: [additive, noise]}}          # root of ``satisfies``
    {phase: all, path: mating.assortment, is_null: true}      # phase: all | any | first | last | i
    {named: mating.is_random, args: {phase: all}}             # a registered function (below)
    {capability: mutation}                                    # see ``capabilities()``
    {all: [...]}   {any: [...]}   {not: {...}}

``evaluate(predicate, spec)`` returns an :class:`Outcome`: the verdict is ``holds``,
``by_construction`` (the simulator cannot violate it at all), ``violated``, or
``not_applicable`` (a named predicate that cannot be read from a spec, with the reason), and a
violated outcome carries ``because``: the spec paths that broke it, their values and why.

**A structural verdict is about what the spec guarantees.** ``holds`` means the specified
simulation satisfies the assumption by its construction; ``violated`` means it does not
guarantee it (a derived check may still find the statistic within tolerance).

The view of the spec
--------------------
Predicates read the spec in the study form of design section 2.2 (``population.traits`` is a
mapping from trait name to ``{components, link}`` and ``population.schedule`` lists the phases);
a bare population spec (what ``Population.spec()`` writes) is wrapped, and the list form of the
traits and ``added_traits`` are converted to that form first (:func:`study_view`), so paths in
``because`` follow the study form. A phase's view is the
population dict with the ``mating``, ``structure`` and ``deme_map`` in force during it (every
override stays in force, as in ``Population.run``) and the mating fields defaulted.

Component tags
--------------
Trait predicates are written against the tags every component declares
(:class:`~popstatgensim.traits.components.base.Tags`), never against class names. Genetic
information flows through the references a component makes (``Causal``, ``Transmission``,
``Interaction``, ``Group(corr_with=...)``), so each component is resolved, to a fixed point, to
the kinds of information it carries (genetic, environmental) and whether its own-genotype part is
linear. The value label ``g`` is the genetic value of the individual's own genotype (D-0038): the
sum of the components that are functions of the own genotype only (``in_g``: ``Additive``,
``Dominance``, and a ``Causal`` or ``Interaction`` all of whose inputs are in ``g``), and ``e`` is
``y - g``. So ``e`` is a function of environmental information only exactly when no component
outside ``g`` carries genetic information, which is what an indirect genetic effect or a
gene-by-environment interaction breaks (the gene-environment independence boxes), while
``Additive-phenotype`` is broken only by a gene-by-environment interaction or a link.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..core.capability import capabilities
from ..study.spec import effective_phases
from .core.records import Verdict

__all__ = ["Outcome", "PredicateError", "evaluate", "evaluate_plain", "holds", "named", "named_predicates",
           "study_view", "phase_views", "CAPABILITY_RULES"]


class PredicateError(ValueError):
    """A predicate or the spec it is evaluated on is malformed (not a verdict)."""


_SATISFIED = (Verdict.HOLDS, Verdict.BY_CONSTRUCTION)


@dataclass
class Outcome:
    """The result of a structural predicate: a verdict and, unless satisfied, why.

    A predicate with more than two answers also sets ``value`` (for example
    ``ascertainment.relatedness``: ``at_random``, ``enriched``, ``depleted``); the verdict then
    says whether the statement's reference answer holds."""

    verdict: Verdict
    because: list[dict[str, Any]] = field(default_factory=list)
    value: str | None = None

    @property
    def holds(self) -> bool:
        """True for ``holds`` and ``by_construction``."""
        return self.verdict in _SATISFIED

    def to_dict(self) -> dict[str, Any]:
        out = {"verdict": self.verdict.value, "because": [dict(b) for b in self.because]}
        if self.value is not None:
            out["value"] = self.value
        return out


def _ok(by_construction: bool = False) -> Outcome:
    return Outcome(Verdict.BY_CONSTRUCTION if by_construction else Verdict.HOLDS)


def _bad(items: list[dict]) -> Outcome:
    return Outcome(Verdict.VIOLATED, items) if items else Outcome(Verdict.HOLDS)


def _item(path: str, value: Any, reason: str, **extra) -> dict:
    return {"path": path, "value": _plain(value), "reason": reason, **extra}


def _plain(v: Any, depth: int = 0) -> Any:
    """JSON-friendly copy of a value, long lists summarized."""
    if isinstance(v, Mapping):
        return {str(k): _plain(x, depth + 1) for k, x in v.items()} if depth < 3 else "<mapping>"
    if isinstance(v, (list, tuple)):
        if len(v) > 8:
            return f"<list of {len(v)}>"
        return [_plain(x, depth + 1) for x in v]
    if hasattr(v, "tolist"):
        return _plain(v.tolist(), depth)
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


# --------------------------------------------------------------------------------------------
# The view of the spec
# --------------------------------------------------------------------------------------------

_MATING_DEFAULTS = {"assortment": None, "partners": {"q": [1.0]},
                    "offspring": {"kind": "equal", "fertility": None},
                    "avoid_relatives": None, "forbid_cycles": True, "repair_window": 32}


def _complete_mating(m: Mapping | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _MATING_DEFAULTS.items()}
    for k, v in (m or {}).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def study_view(spec: Mapping) -> dict:
    """The spec in the form predicates read (see the module notes); the input is not modified."""
    if not isinstance(spec, Mapping):
        raise PredicateError(f"a spec must be a dict, got {type(spec).__name__}")
    study = dict(spec) if "population" in spec else {"population": spec}
    pop = dict(study["population"])
    traits = pop.get("traits")
    if traits is None:
        tmap = {}
    elif isinstance(traits, Mapping) and isinstance(traits.get("traits"), list):
        tmap = {t["name"]: dict(t) for t in traits["traits"]}
        pop.setdefault("trait_correlations", list(traits.get("correlations", [])))
    elif isinstance(traits, Mapping):
        tmap = {k: dict(v) for k, v in traits.items()}
    else:
        raise PredicateError("population.traits must be a mapping of traits")
    schedule = pop.get("schedule") or []
    for added in pop.get("added_traits") or []:           # P1's form: [{trait, correlations, after}]
        t = dict(added["trait"])
        tmap[t["name"]] = t
    pop["traits"], pop["schedule"] = tmap, [dict(p) for p in schedule]
    study["population"] = pop
    return study


def phase_views(study: Mapping) -> list[dict]:
    """One view per phase with generations (all of them when none has): see the module notes.

    Built on ``popstatgensim.study.effective_phases``; on top of it, phases without generations
    are dropped, the mating is completed and the ``deme_map`` in force is added.

    Each view is the population dict with ``mating`` (completed), ``structure`` and ``deme_map``
    as in force during the phase, plus ``phase`` (its index in the schedule, -1 for the implicit
    phase of a spec without one) and ``generations``.
    """
    pop = study["population"]
    deme_map = pop.get("deme_map")
    views = []
    for i, (entry, ph) in enumerate(zip(pop["schedule"], effective_phases(pop))):
        if entry.get("deme_map") is not None:
            deme_map = entry["deme_map"]
        if ph["generations"] > 0:
            views.append({**pop, "mating": _complete_mating(ph["mating"]),
                          "structure": ph["structure"], "deme_map": deme_map,
                          "phase": i, "generations": ph["generations"]})
    if not views:
        views.append({**pop, "mating": _complete_mating(pop.get("mating")),
                      "structure": pop.get("structure"), "deme_map": pop.get("deme_map"),
                      "phase": -1, "generations": 0})
    return views


# --------------------------------------------------------------------------------------------
# Path leaves
# --------------------------------------------------------------------------------------------

_MISSING = object()


def _tokens(path: str) -> list[str | int]:
    out: list[str | int] = []
    for part in str(path).split("."):
        name, *idx = part.split("[")
        if name:
            out.append(name)
        for i in idx:
            if not i.endswith("]") or not i[:-1].lstrip("-").isdigit():
                raise PredicateError(f"bad index in path {path!r}")
            out.append(int(i[:-1]))
    return out


def _lookup(root: Any, path: str, default: Any = _MISSING) -> Any:
    cur = root
    for t in _tokens(path):
        try:
            cur = cur[t]
        except (KeyError, IndexError, TypeError):
            if default is _MISSING:
                raise PredicateError(f"path {path!r} is not in the spec (at {t!r})") from None
            return default
    return cur


def _same(a: Any, b: Any) -> bool:
    """Equality that keeps booleans apart from numbers."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


_COMPARE = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}
_OPS = ("equals", "in", "is_null", "not_null") + tuple(_COMPARE)


def _leaf_path(pred: Mapping, root: Any, prefix: str, extra: dict) -> Outcome:
    path = pred["path"]
    value = _lookup(root, path, pred.get("default", _MISSING))
    ops = [k for k in pred if k in _OPS]
    if not ops:
        raise PredicateError(f"path predicate on {path!r} has no operator (one of {_OPS})")
    items = []
    for op in ops:
        arg = pred[op]
        if op == "equals":
            ok, want = _same(value, arg), f"equal to {arg!r}"
        elif op == "in":
            ok, want = any(_same(value, a) for a in arg), f"in {list(arg)!r}"
        elif op == "is_null":
            ok, want = (value is None) == bool(arg), "null" if arg else "not null"
        elif op == "not_null":
            ok, want = (value is not None) == bool(arg), "not null" if arg else "null"
        else:
            ok = value is not None and not isinstance(value, bool) and _COMPARE[op](value, arg)
            want = f"{op} {arg!r}"
        if not ok:
            items.append(_item(prefix + path, value, f"expected {want}", **extra))
    return _bad(items)


# --------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------

_NAMED: dict[str, Callable[..., Outcome]] = {}


def named(name: str):
    """Register ``fn(study, **args) -> Outcome`` as the named predicate ``name``."""
    def deco(fn):
        _NAMED[name] = fn
        return fn
    return deco


def named_predicates() -> list[str]:
    """Names of the registered named predicates."""
    return sorted(_NAMED)


def evaluate(predicate: Mapping, spec: Mapping) -> Outcome:
    """Evaluate a predicate (plain data, see the module notes) on a complete spec."""
    return _eval(predicate, study_view(spec), "", {}, top=True)


def evaluate_plain(predicate: Mapping, spec: Mapping) -> Outcome:
    """Evaluate path predicates and combinators on a spec **as it is**, without the study view.

    For a spec that is not a study spec (the path-model spec of design section 7). Only the
    leaf ``path`` and ``every``/``some`` predicates and ``all``/``any``/``not`` make sense here;
    ``phase``, ``capability`` and ``named`` predicates read a study spec and are not available.
    """
    for key in ("phase", "named"):
        if _mentions(predicate, key):
            raise PredicateError(f"a {key!r} predicate reads a study spec; use `evaluate` for one")
    return _eval(predicate, spec, "", {})


def _mentions(pred: Any, key: str) -> bool:
    if isinstance(pred, Mapping):
        return key in pred or any(_mentions(v, key) for v in pred.values())
    if isinstance(pred, (list, tuple)):
        return any(_mentions(v, key) for v in pred)
    return False


def holds(predicate: Mapping, spec: Mapping) -> bool:
    """True when the predicate holds or holds by construction."""
    return evaluate(predicate, spec).holds


def _join(outs: list[Outcome]) -> list[dict]:
    return [b for o in outs for b in o.because]


def _eval(pred: Any, root: Any, prefix: str, extra: dict, top: bool = False) -> Outcome:
    if not isinstance(pred, Mapping):
        raise PredicateError(f"a predicate is a mapping, got {pred!r}")
    if "phase" in pred:
        if not top:
            raise PredicateError("a phase selector can only be applied to the whole spec")
        return _eval_phase(pred, root)
    if "all" in pred:
        outs = [_eval(p, root, prefix, extra) for p in pred["all"]]
        bad = [o for o in outs if o.verdict is Verdict.VIOLATED]
        if bad:
            return Outcome(Verdict.VIOLATED, _join(bad))
        na = [o for o in outs if o.verdict is Verdict.NOT_APPLICABLE]
        if na:
            return Outcome(Verdict.NOT_APPLICABLE, _join(na))
        return _ok(bool(outs) and all(o.verdict is Verdict.BY_CONSTRUCTION for o in outs))
    if "any" in pred:
        outs = [_eval(p, root, prefix, extra) for p in pred["any"]]
        good = [o for o in outs if o.holds]
        if good:
            return _ok(all(o.verdict is Verdict.BY_CONSTRUCTION for o in good))
        if outs and all(o.verdict is Verdict.NOT_APPLICABLE for o in outs):
            return Outcome(Verdict.NOT_APPLICABLE, _join(outs))
        return Outcome(Verdict.VIOLATED, _join(outs))
    if "not" in pred:
        o = _eval(pred["not"], root, prefix, extra)
        if o.verdict is Verdict.NOT_APPLICABLE:
            return o
        if o.holds:
            return Outcome(Verdict.VIOLATED, [_item(prefix.rstrip(".") or "<spec>", None,
                                                    "the negated predicate holds", **extra)])
        return _ok()
    if "every" in pred or "some" in pred:
        key = "every" if "every" in pred else "some"
        if "satisfies" not in pred:
            raise PredicateError(f"{key!r} needs 'satisfies'")
        target = _lookup(root, pred[key])
        entries = list(target.items()) if isinstance(target, Mapping) else \
            [(f"[{i}]", v) for i, v in enumerate(target or [])]
        outs = []
        for label, item in entries:
            sep = "." if not label.startswith("[") else ""
            outs.append(_eval(pred["satisfies"], item, f"{prefix}{pred[key]}{sep}{label}.", extra))
        if key == "every":
            bad = [o for o in outs if o.verdict is Verdict.VIOLATED]
            return Outcome(Verdict.VIOLATED, _join(bad)) if bad else _ok()
        if any(o.holds for o in outs):
            return _ok()
        return Outcome(Verdict.VIOLATED, _join(outs) or
                       [_item(prefix + pred[key], target, "no item to satisfy the predicate")])
    if "named" in pred:
        if prefix or extra:
            raise PredicateError("a named predicate takes the whole spec; give it a phase "
                                 "argument instead of wrapping it")
        name = pred["named"]
        if name not in _NAMED:
            raise PredicateError(f"unknown named predicate {name!r}; known: {named_predicates()}")
        return _NAMED[name](root, **dict(pred.get("args") or {}))
    if "capability" in pred:
        return _eval_capability(pred, root)
    if "path" in pred:
        return _leaf_path(pred, root, prefix, extra)
    raise PredicateError(f"not a predicate (no path, capability, named, every, some, phase, all, "
                         f"any or not): {dict(pred)!r}")


def _select(views: list[dict], which: Any) -> list[dict]:
    if which in ("all", "any"):
        return views
    if which == "first":
        return views[:1]
    if which == "last":
        return views[-1:]
    if isinstance(which, int) and not isinstance(which, bool):
        sel = [v for v in views if v["phase"] == which]
        if not sel:
            raise PredicateError(f"no phase with generations has index {which}")
        return sel
    raise PredicateError(f"phase must be all, any, first, last or an index, got {which!r}")


def _eval_phase(pred: Mapping, study: dict) -> Outcome:
    inner = {k: v for k, v in pred.items() if k != "phase"}
    which = pred["phase"]
    views = _select(phase_views(study), which)
    outs = [_eval(inner, v, f"phase[{v['phase']}].", {"phase": v["phase"]}) for v in views]
    if which == "any":
        good = [o for o in outs if o.holds]
        return _ok() if good else Outcome(Verdict.VIOLATED, _join(outs))
    bad = [o for o in outs if o.verdict is Verdict.VIOLATED]
    return Outcome(Verdict.VIOLATED, _join(bad)) if bad else _ok()


# --------------------------------------------------------------------------------------------
# Capabilities
# --------------------------------------------------------------------------------------------

#: For each capability: the value that guarantees the assumption, and the predicate that reads
#: the spec instead once the capability no longer guarantees it. ``mutation`` is derived from the
#: spec (`capabilities(spec)`: True when ``population.mutation_rate`` is positive), so a run with
#: a positive rate reads ``population.mutation_rate`` and violates No-mutation. The other spec
#: paths are placeholders for fields psgs does not have yet; they are settled when the feature
#: is built.
CAPABILITY_RULES: dict[str, dict[str, Any]] = {
    "mutation": {"required": False,
                 "spec": {"path": "population.mutation_rate", "default": None, "in": [None, 0, 0.0]}},
    "overlapping_generations": {
        "required": False,
        "spec": {"path": "population.overlapping_generations", "default": None, "in": [None, False]}},
    "multiallelic": {"required": False,
                     "spec": {"path": "population.genome.multiallelic", "default": None,
                              "in": [None, False]}},
    "ploidy": {"required": 2, "spec": {"path": "population.ploidy", "default": 2, "equals": 2}},
    "values_change_after_birth": {
        "required": False,
        "spec": {"path": "population.values_change_after_birth", "default": None,
                 "in": [None, False]}},
    "meiotic_drive": {"required": False,
                      "spec": {"path": "population.meiotic_drive", "default": None,
                               "in": [None, False]}},
    "founder_alleles_identical_by_descent": {
        "required": False,
        "spec": {"path": "population.founders.alleles_identical_by_descent", "default": None,
                 "in": [None, False]}},
}


def _eval_capability(pred: Mapping, study: dict) -> Outcome:
    name = pred["capability"]
    if name not in CAPABILITY_RULES:
        raise PredicateError(f"unknown capability {name!r}; known: {sorted(CAPABILITY_RULES)}")
    have = capabilities(study)
    if name not in have:
        raise PredicateError(f"capabilities() has no entry {name!r}")
    rule = CAPABILITY_RULES[name]
    required = pred.get("equals", rule["required"])
    if _same(have[name], required):
        return _ok(by_construction=True)
    out = _eval(rule["spec"], study, "", {})
    if out.verdict is Verdict.VIOLATED:
        for b in out.because:
            b["reason"] = (f"the simulator no longer guarantees {name} = {required!r} "
                           f"(capabilities()[{name!r}] = {have[name]!r}); the spec says: "
                           + b["reason"])
    return out


# --------------------------------------------------------------------------------------------
# Traits: components, information, linearity
# --------------------------------------------------------------------------------------------

_G, _E = "genetic", "environmental"


@dataclass
class _Comp:
    trait: str
    index: int
    path: str
    comp: Any
    tags: Any
    refs: list           # [(resolved keys, when, ref text)]
    info: set = field(default_factory=set)
    genome: set = field(default_factory=set)       # own | parental | group
    nonlinear: bool = False
    in_g: bool = False        # a function of the own genotype only: summed into g

    @property
    def key(self) -> tuple[str, str]:
        return (self.trait, self.comp.name)


class _Traits:
    """Every component of every trait, resolved to the information it carries."""

    def __init__(self, study: Mapping):
        from ..traits.components import Component        # lazy: keeps `checks` import-light
        from ..traits.components.base import LIABILITY, g_components, parse_ref

        self.links = {}
        self.comps: list[_Comp] = []
        for tname, t in study["population"]["traits"].items():
            self.links[tname] = t.get("link")
            for i, cd in enumerate(t.get("components") or []):
                path = f"population.traits.{tname}.components[{i}]"
                try:
                    comp = Component.from_dict(cd)
                except Exception as e:           # SpecError or a malformed entry
                    raise PredicateError(f"{path} is not a valid component: {e}") from e
                self.comps.append(_Comp(tname, i, path, comp, comp.tags(), []))
        self.by_trait: dict[str, list[_Comp]] = {}
        for c in self.comps:
            self.by_trait.setdefault(c.trait, []).append(c)
        for c in self.comps:
            for ref, when in c.comp.references():
                tr, cn = parse_ref(ref)
                if tr not in self.by_trait:
                    raise PredicateError(f"{c.path} reads {ref!r}: no trait {tr!r}")
                if cn is None or cn == LIABILITY:
                    srcs = self.by_trait[tr]
                else:
                    srcs = [s for s in self.by_trait[tr] if s.comp.name == cn]
                    if not srcs:
                        raise PredicateError(f"{c.path} reads {ref!r}: no such component")
                c.refs.append((srcs, when, ref))
        self._resolve()
        in_g = g_components({t: [c.comp for c in cs] for t, cs in self.by_trait.items()}, self.links)
        for c in self.comps:
            c.in_g = c.key in in_g

    def _resolve(self) -> None:
        for c in self.comps:
            if c.tags.role == "genetic":
                c.info.add(_G)
                if "own_genotype" in c.tags.reads:
                    c.genome.add("own")
                if "parental_genotype" in c.tags.reads:
                    c.genome.add("parental")
            elif c.tags.role == "environmental":
                c.info.add(_E)
        changed = True
        while changed:
            changed = False
            for c in self.comps:
                info, genome = set(c.info), set(c.genome)
                for srcs, when, _ in c.refs:
                    for s in srcs:
                        info |= s.info
                        g = {"parental"} if (when == "parents" and s.genome) else set(s.genome)
                        if s.genome and "group" in c.tags.reads:
                            g.add("group")
                        genome |= g
                nl = c.nonlinear or (not c.tags.linear_in_genotype and "own" in genome) or any(
                    s.nonlinear for srcs, _, _ in c.refs for s in srcs)
                if (info, genome, nl) != (c.info, c.genome, c.nonlinear):
                    c.info, c.genome, c.nonlinear = info, genome, nl
                    changed = True

    def select(self, trait: str | None) -> list[_Comp]:
        if trait in (None, "*"):
            return list(self.comps)
        if trait not in self.by_trait:
            if trait in self.links:
                return []
            raise PredicateError(f"no trait {trait!r} in the spec (traits: {sorted(self.links)})")
        return list(self.by_trait[trait])

    def traits(self, trait: str | None) -> list[str]:
        if trait in (None, "*"):
            return list(self.links)
        if trait not in self.links:
            raise PredicateError(f"no trait {trait!r} in the spec (traits: {sorted(self.links)})")
        return [trait]


def _kind(c: _Comp) -> str:
    return c.comp.kind


# --- named predicates on traits ---------------------------------------------------------------

@named("trait.no_link")
def _no_link(study, trait=None):
    """The observed value is the latent value: no ``Threshold`` link (``y`` is a sum)."""
    T = _Traits(study)
    return _bad([_item(f"population.traits.{t}.link", T.links[t],
                       "a link makes y a nonlinear function of the sum of its components")
                 for t in T.traits(trait) if T.links[t] is not None])


@named("trait.e_is_environmental")
def _e_environmental(study, trait=None):
    """``e = y - g`` is a function of environmental information only.

    Violated by every component outside ``g`` that carries genetic information: a
    ``ParentalGenetic`` (an indirect genetic effect), a gene-by-environment ``Interaction`` or a
    ``Causal`` on a value that is not a pure genotype function, a ``Transmission`` of a value with
    a genetic part, a ``Group`` loaded on a genetic value. ``Dominance`` and gene-by-gene
    ``Interaction`` are part of ``g`` and do not violate it.
    """
    T = _Traits(study)
    items = []
    for c in T.select(trait):
        if c.in_g or _G not in c.info:
            continue
        how = ("is a genetic component outside g, so its value is part of e" if c.tags.role == "genetic"
               else "reads a value that carries genetic information, so its value (part of e) does too")
        items.append(_item(c.path, _kind(c), how))
    return _bad(items)


@named("trait.is_additive_phenotype")
def _additive_phenotype(study, trait=None):
    """``y = g + e`` with no link and no gene-by-environment interaction (box A1, D-0038).

    ``g`` is the genetic value of the own genotype, dominance and gene-by-gene interaction
    included, and ``e = y - g`` is everything else, so neither dominance, gene-by-gene
    interaction, nor an indirect genetic effect (which bears on the GE-independence boxes, via
    ``trait.e_is_environmental``) breaks it.
    """
    parts = [_no_link(study, trait), _no_gxe(study, trait)]
    return _bad([b for o in parts for b in o.because])


@named("trait.genetic_value_additive")
def _genetic_additive(study, trait=None):
    """No interaction between genetic values (no epistasis): genetic information enters as a sum."""
    T = _Traits(study)
    items = []
    for c in T.select(trait):
        if c.tags.is_interaction and sum(any(_G in s.info for s in srcs)
                                         for srcs, _, _ in c.refs) >= 2:
            items.append(_item(c.path, _kind(c), "multiplies two inputs that both carry genetic "
                                                 "information (a gene-gene interaction)"))
    return _bad(items)


@named("trait.linear_in_genotype")
def _linear(study, trait=None):
    """Every effect of the own genotype is linear in it (no dominance, no genetic interaction)."""
    T = _Traits(study)
    return _bad([_item(c.path, _kind(c), "is a nonlinear function of the individual's own genotype")
                 for c in T.select(trait) if "own" in c.genome and c.nonlinear])


@named("trait.no_gxe")
def _no_gxe(study, trait=None):
    """No interaction between a genetic and an environmental value (effects constant across e)."""
    T = _Traits(study)
    items = []
    for c in T.select(trait):
        if not c.tags.is_interaction:
            continue
        for i, (a, _, _) in enumerate(c.refs):
            for j, (b, _, _) in enumerate(c.refs):
                if i != j and any(_G in s.info for s in a) and any(_E in s.info for s in b):
                    items.append(_item(c.path, _kind(c), "multiplies a genetic and an "
                                                         "environmental value (GxE)"))
                    break
            else:
                continue
            break
    return _bad(items)


def _deme_structure(study: Mapping) -> bool:
    """Do demes of the population differ genetically, as far as the spec says?"""
    pop = study["population"]
    if _founders_demes_may_differ(pop.get("founders")):
        return True
    return any(not _panmictic(v.get("structure")) for v in phase_views(study))


@named("trait.env_independent_of_genetics")
def _env_indep_genetics(study, trait=None):
    """No environmental value is loaded on the genome (boxes A2 and A24).

    ``e`` carries no genetic information; no component reads the deme while demes differ
    genetically; none reads an attribute column other than sex.
    """
    T = _Traits(study)
    items = list(_e_environmental(study, trait).because)
    structured = _deme_structure(study)
    for c in T.select(trait):
        if c.in_g or c.tags.role == "genetic":
            continue
        if "deme" in c.tags.reads and structured:
            items.append(_item(c.path, _kind(c), "reads the deme and the demes differ in allele "
                                                 "frequency, so its value is correlated with g"))
        odd = [a for a in c.tags.attributes if a != "sex"]
        if odd:
            items.append(_item(c.path, _kind(c), f"reads attribute {odd[0]!r}, which the spec "
                                                 "does not say is independent of the genotype"))
    return _bad(items)


@named("trait.environment_independent")
def _env_independent(study, trait=None):
    """Every value outside ``g`` is a fresh independent draw per individual (box A4).

    Violated by any component outside ``g`` that reads anything but noise: a group or field
    shared between individuals, a value of the parents, an attribute, the deme, a genotype.
    """
    T = _Traits(study)
    items = []
    for c in T.select(trait):
        if c.in_g:
            continue
        other = sorted(c.tags.reads - {"noise"})
        if other:
            items.append(_item(c.path, _kind(c), "is not an independent draw per individual: it "
                                                 f"reads {', '.join(other)}"))
    return _bad(items)


# --- effect sizes -----------------------------------------------------------------------------

def _genetic(T: _Traits, trait):
    return [c for c in T.select(trait) if c.tags.role == "genetic"]


def _effects_rule(study, trait, test: Callable[[Any], str | None], where: str):
    T = _Traits(study)
    items = []
    for c in _genetic(T, trait):
        reason = test(c.comp)
        if reason:
            items.append(_item(f"{c.path}.{where(c.comp)}", _kind(c), reason))
    return _bad(items)


def _where(comp) -> str:
    return "effects" if comp.effects is not None else "dist"


@named("effects.symmetric")
def _symmetric(study, trait=None):
    """Effect sizes have mean zero by declaration: a symmetric distribution (box A9)."""
    def test(comp):
        if comp.effects is not None:
            return "explicit effects are user-supplied, not drawn from a mean-zero distribution"
        if not comp.effect_tags()["symmetric"]:
            return f"the distribution {comp.dist!r} is not symmetric about 0"
    return _effects_rule(study, trait, test, _where)


@named("effects.independent_across_sites")
def _independent_sites(study, trait=None):
    """Effects at different sites are independent draws (box A27)."""
    def test(comp):
        if comp.effects is not None:
            return "explicit effects are user-supplied, not independent draws"
        if not comp.effect_tags()["independent_sites"]:
            return f"the distribution {comp.dist!r} is not drawn independently across sites"
    return _effects_rule(study, trait, test, _where)


@named("effects.from_reference_frequency")
def _from_p0(study, trait=None):
    """Effects are drawn given the reference frequency only, not fixed by hand (box A28)."""
    def test(comp):
        if comp.effects is not None:
            return "explicit effects are not drawn from the model given the allele frequency"
    return _effects_rule(study, trait, test, lambda c: "effects")


@named("effects.frequency_form")
def _frequency_form(study, trait=None, alpha=None):
    """``E[b^2 | p]`` has the form ``sigma^2 [2pq]^alpha`` (boxes A26 and A29 with ``alpha``).

    Violated by explicit effects, by ``maf_min > 0`` and by an explicit ``sites`` set (each makes
    the chance of being causal depend on frequency), and by an ``alpha`` other than the one asked.
    """
    T = _Traits(study)
    items = []
    for c in _genetic(T, trait):
        comp = c.comp
        if comp.effects is not None:
            items.append(_item(f"{c.path}.effects", _kind(c),
                               "explicit effects have no declared frequency dependence"))
            continue
        if comp.maf_min > 0:
            items.append(_item(f"{c.path}.maf_min", comp.maf_min,
                               "causal status depends on frequency (a step in E[b^2 | p])"))
        if comp.sites is not None:
            items.append(_item(f"{c.path}.sites", comp.sites,
                               "an explicit candidate set may select causal sites by frequency"))
        if alpha is not None and not math.isclose(comp.alpha, alpha, rel_tol=0, abs_tol=1e-12):
            items.append(_item(f"{c.path}.alpha", comp.alpha, f"expected alpha = {alpha}"))
    return _bad(items)


@named("effects.function_of_annotation_and_sign")
def _function_of_annotation_and_sign(study, trait=None):
    """Each effect is a deterministic function of the site's annotation (and reference frequency)
    times a sign: ``beta_k = delta_k sqrt(f(B_k))`` (psgw ``eq:effect-size-function``).

    Holds when every genetic component declares an ``annotation`` law, draws its standardized
    effects from a constant-magnitude distribution (``rademacher``, whose sign is an independent
    fair coin) and is not rescaled by the signs (``calibrate`` ``genic`` or ``none``: the genic
    factor reads magnitudes only; ``realized`` reads the signs).
    """
    def test(comp):
        if comp.effects is not None:
            return "explicit effects are user-supplied, not a declared function of annotation"
        if comp.annotation is None:
            return "no annotation is declared (annotation=), so the magnitude is not a function of one"
        if not comp.effect_tags()["deterministic_magnitude"]:
            return (f"the distribution {comp.dist!r} draws the magnitude at random; use "
                    "dist='rademacher' (a random sign, constant magnitude)")
        if comp.dist != "rademacher":
            return f"the sign of dist={comp.dist!r} is not an independent fair coin"
        if comp.var is not None and comp.var != 0 and comp.calibrate == "realized":
            return "calibrate: realized rescales the effects by a function of the signs"
    return _effects_rule(study, trait, test,
                         lambda c: "effects" if c.effects is not None else
                         ("annotation" if c.annotation is None else "dist"))


@named("effects.sign_independent_of_annotation")
def _sign_independent_of_annotation(study, trait=None):
    """The sign of each effect is a fair coin independent of the site's annotation and frequency.

    By construction when effects are drawn from a symmetric distribution whose sign is drawn apart
    from the magnitude law (the annotation law only scales the magnitude), and no rescaling reads
    the signs. Gives ``E[beta | annotation, p] = 0``, the first-moment-zero item, per annotation
    class. Violated by explicit effects, a non-symmetric distribution (``equal``) or an
    ``equal_symmetric`` sign vector (a fixed count of negatives, so negatively correlated across
    sites), and by ``calibrate: realized``.
    """
    def test(comp):
        if comp.effects is not None:
            return "explicit effects are user-supplied; no sign law is declared"
        tags = comp.effect_tags()
        if not (tags["symmetric"] and tags["independent_sites"]):
            return f"the sign of dist={comp.dist!r} is not an independent fair coin"
        if comp.var is not None and comp.var != 0 and comp.calibrate == "realized":
            return "calibrate: realized rescales the effects by a function of the signs"
    out = _effects_rule(study, trait, test, _where)
    return _ok(True) if out.verdict is Verdict.HOLDS else out


@named("effects.not_rescaled")
def _not_rescaled(study, trait=None):
    """Effects are drawn without rescaling by the draw: ``calibrate: none`` (or no target ``var``).

    ``calibrate: genic`` (and ``realized``) multiplies each draw of effects by a factor computed
    from that draw, so that the genic (or realized) variance equals ``var`` in every draw. Then
    ``V_A`` does not vary over effect draws, ``E[b^2 | p]`` is that of the rescaled effects, and a
    statement about the spread of the draws (``Many-variants``, ``Effects-second-moment-var-constant``
    over draws) is false by construction. ``calibrate: none`` scales by a constant fixed before the
    draw, which keeps the drawn distribution's form.
    """
    def test(comp):
        if comp.effects is not None:
            return None                       # explicit effects are not drawn (other predicates)
        if comp.var is not None and comp.var != 0 and comp.calibrate in ("genic", "realized"):
            return (f"calibrate: {comp.calibrate} rescales each draw of the effects to var="
                    f"{comp.var}; effects drawn without rescaling need calibrate: none")
    return _effects_rule(study, trait, test, lambda c: "calibrate")


# --------------------------------------------------------------------------------------------
# Mating, structure, founders, genome
# --------------------------------------------------------------------------------------------

def _over_phases(study, phase, fn: Callable[[dict], list[tuple[str, Any, str]]]) -> Outcome:
    items = []
    for v in _select(phase_views(study), phase):
        for path, value, reason in fn(v):
            items.append(_item(f"phase[{v['phase']}].{path}", value, reason, phase=v["phase"]))
    return _bad(items)


def _random_assortment(a: Mapping | None) -> bool:
    return a is None or float(a.get("r", 0.0) or 0.0) == 0.0


def _panmictic(structure: Mapping | None) -> bool:
    """One deme, or demes with identical migration rows (everyone mixes at random)."""
    if structure is None:
        return True
    sizes = structure.get("sizes") or []
    if len(sizes) <= 1:
        return True
    mig = structure.get("migration")
    if mig is None:
        return False
    rows = [list(map(float, r)) for r in mig]
    return all(abs(x - y) <= 1e-9 for r in rows[1:] for x, y in zip(r, rows[0]))


def _has_migration(structure: Mapping | None) -> bool:
    if structure is None or structure.get("migration") is None:
        return False
    return any(abs(float(x)) > 0 for i, row in enumerate(structure["migration"])
               for j, x in enumerate(row) if i != j)


def _founders_demes_may_differ(founders: Mapping | None) -> bool:
    """Could founder demes have different allele frequencies? (conservative for unknown kinds)"""
    if not founders:
        return False
    kind = founders.get("kind")
    if kind == "independent":
        return False
    if kind == "coalescent":
        return len(founders.get("samples") or {}) > 1
    if kind == "copying":
        return _founders_demes_may_differ(founders.get("base"))
    if kind == "structured":
        def leaves(n):
            ch = n.get("children") or []
            return sum(leaves(c) for c in ch) if ch else 1
        return leaves(founders.get("tree") or {}) > 1
    return True


@named("mating.no_assortment")
def _no_assortment(study, phase="all"):
    """No assortative mating: ``assortment`` is null or has ``r = 0`` in the phase(s)."""
    return _over_phases(study, phase, lambda v: [] if _random_assortment(v["mating"]["assortment"])
                        else [("mating.assortment", v["mating"]["assortment"],
                               "mates are chosen on a trait")])


@named("mating.no_selection")
def _no_selection(study, phase="all"):
    """The number of offspring does not depend on values: no ``fertility`` (boxes A20, A28)."""
    return _over_phases(study, phase, lambda v: [] if v["mating"]["offspring"].get("fertility") is None
                        else [("mating.offspring.fertility", v["mating"]["offspring"]["fertility"],
                               "a pair's offspring number depends on its values")])


@named("structure.panmictic")
def _panmictic_named(study, phase="all"):
    """One deme, or demes that mix at random: no population structure in the phase(s)."""
    return _over_phases(study, phase, lambda v: [] if _panmictic(v["structure"])
                        else [("structure", v["structure"], "mating is structured by deme")])


@named("structure.no_migration_between_differing_demes")
def _no_migration(study, phase="all"):
    """No migration between demes whose allele frequencies can differ (box A12)."""
    differ = _founders_demes_may_differ(study["population"].get("founders"))
    return _over_phases(study, phase, lambda v: [("structure.migration", "<matrix>",
                        "adults migrate between demes that can differ in allele frequency")]
                        if differ and _has_migration(v["structure"]) else [])


@named("mating.is_random")
def _is_random(study, phase="all"):
    """Random mating (box A21): no assortment, one deme, no relative avoidance, equal fertility."""
    def check(v):
        m = v["mating"]
        out = []
        if not _random_assortment(m["assortment"]):
            out.append(("mating.assortment", m["assortment"], "mates are chosen on a trait"))
        if not _panmictic(v["structure"]):
            out.append(("structure", v["structure"], "mating is structured by deme"))
        if m["avoid_relatives"] is not None:
            out.append(("mating.avoid_relatives", m["avoid_relatives"],
                        "some pairs are excluded by relatedness"))
        if m["offspring"].get("fertility") is not None:
            out.append(("mating.offspring.fertility", m["offspring"]["fertility"],
                        "pairs differ in their offspring distribution"))
        return out
    return _over_phases(study, phase, check)


@named("mating.is_primary_am")
def _is_primary_am(study, phase="last", on=None):
    """Primary assortative mating (box A33): mates' phenotypes correlated at mating.

    Assortment on a trait's observed value (a plain trait name: not a component, not a weighted
    index, not sex-specific indices), with ``r != 0``. If ``on`` is given, on that trait.
    """
    traits = study["population"]["traits"]

    def check(v):
        a = v["mating"]["assortment"]
        if a is None or float(a.get("r", 0.0) or 0.0) == 0.0:
            return [("mating.assortment", a, "no assortative mating in this phase")]
        out = []
        src = a.get("on")
        if not isinstance(src, str) or "." in src:
            out.append(("mating.assortment.on", src, "assortment is not on one trait's observed value"))
        elif src not in traits:
            out.append(("mating.assortment.on", src, "names no trait of the spec"))
        elif on is not None and src != on:
            out.append(("mating.assortment.on", src, f"expected assortment on {on!r}"))
        for k in ("female_on", "male_on"):
            if a.get(k) is not None:
                out.append((f"mating.assortment.{k}", a[k], "sex-specific indices are not primary "
                                                           "phenotypic assortment"))
        return out
    return _over_phases(study, phase, check)


@named("mating.assortment_constant")
def _assortment_constant(study):
    """Every phase with assortment uses the same assortment (``rho_y`` fixed; implicit I7)."""
    ams = [(v["phase"], v["mating"]["assortment"]) for v in phase_views(study)
           if not _random_assortment(v["mating"]["assortment"])]
    if not ams:
        return _ok()
    first = ams[0][1]
    return _bad([_item(f"phase[{i}].mating.assortment", a, "differs from the assortment of an "
                       "earlier phase", phase=i) for i, a in ams[1:] if a != first])


@named("mating.no_cycles")
def _no_cycles(study, phase="all"):
    """The mate graph of a generation is a forest: cycles forbidden, or monogamy (box A11)."""
    def check(v):
        m = v["mating"]
        q = list(m["partners"].get("q") or [1.0])
        if m["forbid_cycles"] is True or q == [1.0]:
            return []
        return [("mating.forbid_cycles", m["forbid_cycles"],
                 f"cycles are allowed and individuals can have several mates (q = {q})")]
    return _over_phases(study, phase, check)


@named("founders.in_equilibrium")
def _in_equilibrium(study):
    """Founders in Hardy-Weinberg and linkage equilibrium, in one deme (implicit I2, I3)."""
    f = study["population"].get("founders") or {}
    kind = f.get("kind")
    if kind == "independent":
        return _ok()
    return _bad([_item("population.founders.kind", kind,
                       "only independent founders are in Hardy-Weinberg and linkage equilibrium "
                       "within one deme by construction")])


def _tree_leaves(node, path_fst=()):
    """Leaves of a spec'd `Structured` tree, each with the ``fst`` values on its root path."""
    path_fst = path_fst + (node.get("fst", 0.0) or 0.0,)
    children = node.get("children") or []
    if not children:
        return [path_fst]
    return [leaf for c in children for leaf in _tree_leaves(c, path_fst)]


@named("founders.independent_alleles")
def _independent_alleles(study):
    """Founder alleles are independent Bernoulli(p0_k) draws (box Founder-alleles, S-law).

    Every allele of every founder is drawn independently of every other (same or other founder,
    same or other site) at the site's frequency ``p0_k``. Satisfied by ``Independent``, and by a
    ``Structured`` tree that is one deme with no drift and no admixture (the deme's frequency is
    then ``p0_k``). Violated by structured founders with several demes, drift or admixture (the
    alleles' frequencies differ between founders), by ``Copying`` (founders copy a shared panel:
    linkage disequilibrium and shared haplotypes) and by ``Coalescent`` and ``TreeSequence`` (a
    shared genealogy).
    ``FromArrays`` is given haplotypes: independence is a property of the data, not the spec.
    """
    f = study["population"].get("founders") or {}
    kind = f.get("kind")
    if kind == "independent":
        return _ok()
    if kind == "structured":
        leaves = _tree_leaves(f.get("tree") or {})
        items = []
        if len(leaves) != 1:
            items.append(_item("population.founders.tree", len(leaves),
                               "several demes: founders' allele frequencies differ between demes"))
        elif any(v != 0.0 for v in leaves[0]):
            items.append(_item("population.founders.tree", list(leaves[0]),
                               "drift (fst > 0): the deme's frequency differs from p0_k"))
        if f.get("admixture") is not None:
            items.append(_item("population.founders.admixture", "set",
                               "admixed founders draw alleles at ancestry-weighted frequencies"))
        return _bad(items) if items else _ok()
    if kind == "copying":
        return _bad([_item("population.founders.kind", kind,
                           "founders copy a shared panel: alleles are correlated (linkage "
                           "disequilibrium) and founders share haplotypes")])
    if kind in ("coalescent", "tree_sequence"):
        return _bad([_item("population.founders.kind", kind,
                           "founders share a coalescent genealogy: alleles are correlated")])
    if kind == "from_arrays":
        return Outcome(Verdict.NOT_APPLICABLE, [_item(
            "population.founders.kind", kind,
            "given haplotypes: independence of the alleles is a property of the data, not read "
            "from the spec")])
    return _bad([_item("population.founders.kind", kind, "unknown founder model")])


@named("founders.alleles_not_ibd")
def _alleles_not_ibd(study, t_F=0):
    """No two founder alleles of generation ``t_F`` are IBD (claim founder-alleles-not-ibd).

    A claim that follows from the definition of IBD; the capability
    ``founder_alleles_identical_by_descent`` records that psgs's founders (``t_F = 0``) are
    drawn without shared origin. For a later founding generation it is a property of the
    pedigree that the spec does not determine.
    """
    if t_F == 0:
        return _eval_capability({"capability": "founder_alleles_identical_by_descent"}, study)
    return Outcome(Verdict.NOT_APPLICABLE, [_item(
        "population.schedule", t_F, "for a founding generation after the founders this is a "
        "pedigree property (no two alleles of generation t_F share an origin), measured, not read from the spec")])


@named("genome.is_unlinked")
def _is_unlinked(study):
    """Every site assorts independently: an unlinked map (box A15)."""
    g = study["population"].get("genome") or {}
    kind = g.get("kind")
    if kind in ("unlinked", "unlinked_sites"):
        return _ok()
    if kind == "arrays" and g.get("unlinked") is True:
        return _ok()
    if kind == "uniform" and g.get("n_chrom", 0) >= g.get("n_sites", 1):
        return _ok()
    return _bad([_item("population.genome.kind", kind,
                       "sites on one chromosome recombine with probability below 1/2")])


@named("genome.no_interference")
def _no_interference(study):
    """Meioses are Haldane's: crossovers a Poisson process on each chromosome, no crossover
    interference (`GenomeMap.interference_nu` unset). Results in Haldane's map function (segment
    lengths exponential at rate m per Morgan, Hill & Weir's variance of realized relatedness)
    rest on it."""
    g = study["population"].get("genome") or {}
    nu = g.get("interference_nu")
    if nu is None:
        return _ok()
    return _bad([_item("population.genome.interference_nu", nu,
                       "gamma-renewal crossover interference: crossovers are spread more evenly "
                       "than a Poisson process")])


# The sampling statements (read off an ascertainment design, alone or with its population)
# register themselves as named predicates too.
from . import sampling as _sampling  # noqa: E402,F401
