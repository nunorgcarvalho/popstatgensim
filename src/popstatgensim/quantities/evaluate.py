"""Evaluation of requests into measurement records (integration design, sections 3.5 and 3.6).

``evaluate(pop, cohort, requests) -> list[Measurement]``. A request is any of

- text, ``"corr(y[i], y[j]; pairs=mates)"``;
- a request dict, ``{"stat": "corr", "args": [...], "pairs": "mates"}``;
- a measurement dict as stored in a study spec, ``{"id": ..., "quantity": <text or request
  dict>, "on": {...}, "args": {...}}``; ``args`` are extra options merged into the request
  (``trait``, a registered function's keywords).

``on.generation`` restricts the cohort: an integer (negative counts from the latest generation)
gives that generation; a list, or ``"each"`` (every generation present in the cohort), gives one
value per generation, the outermost index level ``generation``. Every other key of ``on`` (for
example ``cohort``) is the caller's and is copied to the record unchanged.

A relative ``base_generation`` (``latest-k``) is made absolute before evaluation, ``k``
generations above the latest generation of the source (the population or pedigree, not the
cohort), so every variable and function reads an integer; the record keeps the request as
written and gives the generation used as ``provenance["base_generation"]``.

Index levels of a record, outermost first: ``generation`` (from ``on``), ``relation`` (when
``pairs`` names a relation set or several relations), the ``by`` expression, ``coefficient``
(``slope``). One level gives ``index = {"name": <level>, "labels": [...]}``; several give
``name`` as a list and each label as a list. A scalar has no ``index``.

Where a request is measured (design 3.5): with a cohort given, on that cohort; with none
(``cohort=None``), at the latest generation unless ``on.generation`` names one, a list or
``"each"``.

Double entry: a statistic over a symmetric relation uses both orders of every pair, each pair
counting once (``count`` and ``sum`` average the two orders; ``n_units`` counts pairs).

Missing parents: an individual statistic that reads ``v[mother]`` or ``v[father]`` uses only the
individuals with both parents recorded (``n_units`` says how many). A value that is undefined
(NaN) for a unit raises `MissingDataError` rather than being dropped.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..checks.core.records import Estimate, Measurement
from . import site
from .context import QuantityContext
from . import origins
from .grammar import (ORIGIN_ROLES, PAIR_ROLES, PARENT_ROLES, STATISTICS, Expr, canonical, format,
                      parse, role_paths, role_text)
from .registry import FUNCTIONS
from .statistics import check_arity, compute, output_labels
from .units import individual_units, pair_units
from .variables import SITE_UNITS, VARIABLES, is_data_name, resolve_individual

__all__ = ["evaluate", "measure", "needs", "reads", "values"]

_PASS_THROUGH = ("trait", "base_generation")


def _tool() -> str:
    from .. import __version__

    return f"popstatgensim {__version__}"


# -- one request on one context ----------------------------------------------------------------

class _Result:
    """Rows of one evaluated request: labels per level and an Estimate per row."""

    def __init__(self, levels: list[str]) -> None:
        self.levels = levels
        self.rows: list[tuple[tuple, Estimate]] = []
        self.pairs_by_relation: dict | None = None     # pool=true: pairs per relation


def _no_units(e: Estimate) -> Estimate:
    """A label with no units is kept with value null and n_units 0 (design ruling): vectors stay
    aligned across replicates, and "nan" is left to a value undefined with units present.

    Only an undefined (NaN) value becomes null. A count or sum over no units is a defined 0 and
    stays 0 (with n_units 0), which is what consumers such as the drift summary rely on."""
    if e.n_units == 0 and isinstance(e.value, float) and math.isnan(e.value):
        return Estimate(None, None, e.se_method, 0, None)
    return e


def _is_nan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


def _undefined_slope(e: Estimate) -> Estimate:
    """A coefficient of a ``slope`` that is undefined with units present (a regressor without
    variance, collinear regressors, a response with no finite value) is value null, with the unit
    count kept: it is a statement that the units cannot determine it, not a missing label."""
    if isinstance(e.value, float) and math.isnan(e.value):
        return Estimate(None, None, e.se_method, e.n_units, e.n_groups)
    return e


def _label(x: float):
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return int(x)
    return x.item() if isinstance(x, np.generic) else x


class _Frame:
    """Rows of one index set, with role arrays and a cached variable resolver."""

    def __init__(self, ctx, units, options) -> None:
        self.ctx, self.units, self.options = ctx, units, options
        self.cache: dict = {}

    def resolve(self, ref):
        if ref not in self.cache:
            self.cache[ref] = self._resolve(ref)
        return self.cache[ref]

    def _resolve(self, ref):
        ctx, u, opts = self.ctx, self.units, self.options
        trait = ref.trait if ref.trait is not None else opts.get("trait")
        v = VARIABLES.get(ref.name)
        paths = role_paths(ref.role)
        if any(c in ORIGIN_ROLES for p in paths for c in p):
            raise ValueError(f"{ref.text()}: the origin letter needs a request that "
                             "enumerates it (a variable named with it, such as x_u)")
        if u.kind == "pair":
            if ref.role is None and ref.name == "generation" and ref.trait is None \
                    and not is_data_name(ctx, "generation", trait):
                # the pair's date is the generation of its younger member (design 3.5), so
                # by=generation groups a pair statistic as on: {generation: each} selects it
                col = ctx.individual_column("generation").astype(np.float64)
                return np.maximum(col[self.A], col[self.B])
            if ref.role is None:
                if v is None or v.unit != "pair":
                    raise ValueError(f"in a pair statistic an individual variable needs a role: "
                                     f"{ref.text()}[i] or {ref.text()}[j]")
                return np.asarray(v.fn(ctx, self.A, self.B, u.relation, opts), dtype=np.float64)
            if not all(p[0] in PAIR_ROLES for p in paths):
                raise ValueError(f"{ref.text()}: roles of a pair statistic are i and j, with paths "
                                 "from them (mother(i), Theta_hat[mother(i), father(i)]); paths "
                                 "such as mother(mother) and v[a, b] are for individual statistics")
            if len(paths) == 2:                # a pair variable of two relatives of the members
                if v is None or v.unit != "pair" or is_data_name(ctx, ref.name, trait):
                    raise ValueError(f"{ref.text()}: two roles are for a pair variable "
                                     "(Theta_hat[mother(i), father(i)])")
                a, b = (self.roles[".".join(p)] for p in paths)
                return np.asarray(v.fn(ctx, a, b, None, opts), dtype=np.float64)
            return resolve_individual(ctx, ref.name, trait, self.roles[".".join(paths[0])], opts)
        if any(p[0] in PAIR_ROLES for p in paths):
            raise ValueError(f"{ref.text()}: roles i and j need pairs=<relation>")
        if len(paths) == 2:                    # a pair variable of two named relatives
            if v is None or v.unit != "pair" or is_data_name(ctx, ref.name, trait):
                raise ValueError(f"{ref.text()}: two roles are for a pair variable "
                                 "(Theta_hat[mother, father])")
            a, b = (self.roles[".".join(p)] for p in paths)
            return np.asarray(v.fn(ctx, a, b, None, opts), dtype=np.float64)
        if v is not None and v.unit == "pair" and not is_data_name(ctx, ref.name, trait):
            raise ValueError(f"{ref.name!r} is a pair variable: it needs pairs=<relation>, or "
                             "two roles for relatives (Theta_hat[mother, father])")
        ids = self.roles[".".join(paths[0]) if paths else None]
        return resolve_individual(ctx, ref.name, trait, ids, opts)

    def _ancestor(self, ids, path):
        """The relative at ``path`` (``("mother", "father")``: the mother's father) of each id,
        -1 where a link is not recorded."""
        ped = self.ctx.pedigree
        cur = np.asarray(ids, dtype=np.int64)
        for step in path:
            col = ped.mother if step == "mother" else ped.father
            nxt = np.full(cur.shape, -1, dtype=np.int64)
            ok = cur >= 0
            nxt[ok] = col[cur[ok]]
            cur = nxt
        return cur

    def pair_recorded(self, a, b, need) -> np.ndarray:
        """Which pairs have every relative path of ``need`` (member role -> paths) recorded. A
        pair of a symmetric relation under double entry is kept whole, so both of its members
        need every path any member role asks for."""
        if self.doubled:
            allp = sorted({p for ps in need.values() for p in ps})
            need = {"i": allp, "j": allp}
        ok = np.ones(a.size, dtype=bool)
        for ids, role in ((a, "i"), (b, "j")):
            for p in need[role]:
                ok &= self._ancestor(ids, p) >= 0
        return ok

    def reduce_sites(self, kind: str, inner) -> np.ndarray:
        """``sum_sites`` / ``mean_sites`` of ``inner`` for the rows (see `site.reduce_sites`)."""
        key = ("__reduce__", kind, inner.text)
        if key not in self.cache:
            self.cache[key] = site.reduce_sites(self.ctx, self, kind, inner, self.options)
        return self.cache[key]

    def build(self, refs, symmetrize: bool) -> None:
        ctx, u = self.ctx, self.units
        if u.kind == "individual":
            ids = u.ids
            paths = {p for r in refs for p in role_paths(r.role) if p[0] in PARENT_ROLES}
            if any(VARIABLES.get(r.name) is not None and VARIABLES[r.name].parents for r in refs):
                paths |= {("mother",), ("father",)}
            anc = {p: self._ancestor(ids, p) for p in paths}
            ok = np.ones(ids.size, dtype=bool)
            for a in anc.values():
                ok &= a >= 0
            ids = ids[ok]
            self.roles = {None: ids, **{".".join(p): a[ok] for p, a in anc.items()}}
            self.unit_id = np.arange(ids.size)
            self.groups = ctx.birth_group(ids)
            self.n_rows = ids.size
            self.doubled = False
        else:
            self.doubled = bool(u.symmetric and symmetrize)
            paths = {p for r in refs for p in role_paths(r.role) if p[0] in PAIR_ROLES}
            a, b = u.a, u.b
            need = {s: sorted({p[1:] for p in paths if p[0] == s and len(p) > 1}) for s in PAIR_ROLES}
            ok = self.pair_recorded(a, b, need)
            a, b = a[ok], b[ok]
            self.counts = None
            if u.parts is not None:
                self.counts = {lab: int(self.pair_recorded(p[:, 0], p[:, 1], need).sum())
                               for lab, p in u.parts}
            elif u.counts is not None:
                self.counts = u.counts
            g = ctx.birth_group(b)
            k = np.arange(a.size)
            if self.doubled:
                self.A, self.B = np.concatenate([a, b]), np.concatenate([b, a])
                self.unit_id, self.groups = np.concatenate([k, k]), np.concatenate([g, g])
            else:
                self.A, self.B, self.unit_id, self.groups = a, b, k, g
            self.roles = {"i": self.A, "j": self.B}
            for p in paths:
                if len(p) > 1:
                    self.roles[".".join(p)] = self._ancestor(self.A if p[0] == "i" else self.B, p[1:])
            self.n_rows = self.A.size


def _exact(refs, units) -> bool:
    if units.sampled or not refs:
        return False
    return all(VARIABLES.get(r.name) is not None and VARIABLES[r.name].exact for r in refs)


def _algebra(ctx, q: dict, origin: dict | None = None) -> _Result:
    stat = q["stat"]
    if "component" in q:
        raise ValueError(f"component= selects one output of a function with several; {stat} is "
                         "a statistic of the algebra (its coefficients are an index level)")
    args = [Expr(a) for a in q["args"]]
    check_arity(stat, len(args))
    opts = {k: v for k, v in q.items() if k not in ("stat", "args")}
    if origin:
        opts["_origin"] = origin                      # read by Theta_uv and IBS_uv (origins)
    if stat == "each" and "over" not in opts:
        raise ValueError("each returns one value per unit and is allowed only where the units are "
                         "not people: each(expr; over=sites). It is refused over individuals and "
                         "pairs, so that no unit-level value of a person or a pair leaves the "
                         "engine")
    where = Expr(opts["where"]) if "where" in opts else None
    by = Expr(opts["by"]) if "by" in opts else None
    by_site = by is not None and by.text == "site"
    p = float(opts.get("p", 0.5))
    pooled = opts.get("over") == site.POOLED
    if pooled and by is not None:
        raise ValueError("over=units_and_sites gives one value over every (unit, site) cell: by= "
                         "does not apply (by=site is one value per site, without over)")
    if "over" in opts and not pooled:
        if by_site:
            raise ValueError("over=sites and by=site cannot be combined")
        levels, rows = site.over_sites(ctx, stat, args, where, by, opts, output_labels(
            stat, [a.text for a in args]), p)
        res = _Result(levels)
        res.rows = [(lab, _no_units(e)) for lab, e in rows]
        return res
    if "pairs" in opts:
        unit_sets, rel_level = pair_units(ctx, opts["pairs"], opts)
    else:
        pair_only = ("pool", "members", "symmetrize", "n_pairs", "depth")
        if "sites" not in opts and "max_sites" not in opts:
            pair_only = (*pair_only, "seed_key")
        for k in pair_only:
            if k in opts:
                raise ValueError(f"option {k!r} applies to pair statistics (pairs=...)")
        unit_sets, rel_level = [individual_units(ctx)], False
    exprs = args + [x for x in (where, None if by_site else by) if x is not None]
    refs = list(dict.fromkeys(r for e in exprs for r in e.refs))
    out_labels = output_labels(stat, [a.text for a in args])
    levels = (["relation"] if rel_level else []) + ([by.text] if by else []) \
        + (["coefficient"] if out_labels else [])
    res = _Result(levels)
    outer = [r for e in exprs for r in e.outer_refs]
    bad = next((r for r in outer if VARIABLES.get(r.name) is not None
                and VARIABLES[r.name].unit in SITE_UNITS), None)
    if bad is not None and not by_site and not pooled:
        raise ValueError(f"{bad.text()} is a {VARIABLES[bad.name].unit}-level variable: ask for one "
                         "value per site with by=site, or use over=sites")
    for units in unit_sets:
        frame = _Frame(ctx, units, opts)
        frame.build(refs, bool(opts.get("symmetrize", True)))
        if units.kind == "pair" and frame.counts is not None:
            res.pairs_by_relation = frame.counts
        n = frame.n_rows
        if "se" in opts:
            method = opts["se"]
        elif _exact(refs, units):
            method = "exact"
        else:
            method = "jackknife" if units.kind == "pair" else "analytic"
        if pooled:
            res.rows.extend((lab, _no_units(e)) for lab, e in site.pooled_rows(
                ctx, frame, stat, args, where, opts, opts.get("se", "jackknife"),
                out_labels, ((units.label,) if rel_level else ())))
            continue
        if by_site:
            res.rows.extend((lab, _no_units(e)) for lab, e in site.by_site_rows(
                ctx, frame, stat, args, where, refs, opts, method, p, out_labels,
                ((units.label,) if rel_level else ())))
            continue
        red = frame.reduce_sites
        Z = (np.column_stack([np.broadcast_to(a.evaluate(frame.resolve, red), (n,)) for a in args])
             if args else np.zeros((n, 0)))
        keep = np.ones(n, dtype=bool)
        if where is not None:
            keep = np.broadcast_to(where.evaluate(frame.resolve, red), (n,)) != 0
        by_vals = (np.broadcast_to(by.evaluate(frame.resolve, red), (n,)) if by is not None else None)
        if by_vals is not None:
            if np.isnan(by_vals[keep]).any():
                raise ValueError(f"by={by.text} is undefined for some units")
            names = ctx.role_ids() if by.text == "role" else []     # by=role: label by the person's id
            groups_by = [(names[int(v)] if 0 <= v < len(names) else _label(v), keep & (by_vals == v))
                         for v in np.unique(by_vals[keep])]
        else:
            groups_by = [(None, keep)]
        for blabel, sel in groups_by:
            vals, ses, m, G = compute(stat, Z[sel], se_method=method, groups=frame.groups[sel], p=p)
            if frame.doubled and stat in ("count", "sum"):
                vals, ses = vals / 2.0, ses / 2.0          # each pair once, both orders averaged
            n_units = int(np.unique(frame.unit_id[sel]).size)
            prefix = ((units.label,) if rel_level else ()) + ((blabel,) if by is not None else ())
            for k in range(vals.size):
                lab = prefix + ((out_labels[k],) if out_labels else ())
                res.rows.append((lab, _no_units(Estimate(float(vals[k]), float(ses[k]), m, n_units, G))))
    return res


def _function(ctx, q: dict) -> _Result:
    f = FUNCTIONS[q["stat"]]
    opts = {k: v for k, v in q.items() if k not in ("stat", "args", "component")}
    component = q.get("component")
    out = f.fn(ctx, list(q["args"]), **opts)
    if isinstance(out, Estimate):
        if component is not None:
            raise ValueError(f"{q['stat']} has one output; component={component} does not apply")
        res = _Result([])
        res.rows.append(((), _no_units(out)))
        return res
    if component is not None:
        if component not in out:
            raise ValueError(f"{q['stat']} has no component {component!r}; components: {list(out)}")
        res = _Result([])
        res.rows.append(((), _no_units(out[component])))
        return res
    res = _Result([f.index])
    for k, est in out.items():
        res.rows.append(((k,), _no_units(est)))
    return res


def _enumerated(ctx, q: dict, letters: tuple[str, ...]) -> _Result:
    """An algebra request with origin letters: one evaluation per assignment of the letters over
    ``m`` and ``p``, the rows joined under the index levels ``origin`` (one letter) or
    ``origin_u`` and ``origin_v`` (`quantities.origins`)."""
    res = None
    for labels, assign, q2 in origins.expand(q, letters):
        part = _algebra(ctx, q2, assign)
        if res is None:
            res = _Result(origins.origin_levels(letters) + part.levels)
            res.pairs_by_relation = part.pairs_by_relation
        res.rows.extend((labels + lab, e) for lab, e in part.rows)
    return res


def _evaluate_one(ctx, q: dict) -> _Result:
    if q["stat"] in STATISTICS:
        letters = origins.request_letters(q)
        return _enumerated(ctx, q, letters) if letters else _algebra(ctx, q)
    if q["stat"] in FUNCTIONS:
        return _function(ctx, q)
    raise ValueError(f"unknown statistic or function {q['stat']!r}; statistics are "
                     f"{list(STATISTICS)}, functions {sorted(FUNCTIONS)}")


# -- requests -> records -----------------------------------------------------------------------

def _normalize(req) -> tuple[str | None, dict, dict]:
    """(id, canonical request dict, on) of any accepted request form."""
    if isinstance(req, str):
        return None, parse(req), {}
    if isinstance(req, Mapping) and "quantity" in req:
        unknown = set(req) - {"id", "quantity", "on", "args"}
        if unknown:
            raise ValueError(f"a measurement has id, quantity, on, args; got {sorted(unknown)}")
        q = parse(req["quantity"])
        extra = dict(req.get("args") or {})
        clash = set(extra) & (set(q) - {"stat", "args"})
        if clash:
            raise ValueError(f"options {sorted(clash)} given both in the quantity and in args")
        q = canonical({**q, **extra}) if extra else q
        return req.get("id"), q, dict(req.get("on") or {})
    if isinstance(req, Mapping):
        return None, parse(req), {}
    raise TypeError(f"a request is text, a request dict or a measurement dict; got {type(req).__name__}")


def _generations(ctx, spec) -> tuple[list[int] | None, bool]:
    """(generations to evaluate, whether they form an index level)."""
    gen = np.asarray(ctx.individual_column("generation"))[ctx.ids]
    n_gen = int(np.asarray(ctx.individual_column("generation")).max()) + 1 if ctx.n_population else 0

    def norm(g):
        g = int(g)
        g = g + n_gen if g < 0 else g
        if not 0 <= g < n_gen:
            raise IndexError(f"generation {g} out of range for {n_gen} generations")
        return g

    if spec is None:
        return None, False
    if isinstance(spec, str):
        if spec != "each":
            raise ValueError(f"on.generation is 'each', an integer or a list; got {spec!r}")
        return sorted(set(gen.tolist())), True
    if isinstance(spec, (list, tuple)):
        return [norm(g) for g in spec], True
    return [norm(spec)], False


def _absolute_base(ctx, q: dict) -> dict:
    """``q`` with a relative ``base_generation`` (``latest-k``) made absolute: ``k`` generations
    above the latest generation of the source (`population.pedigree.resolve_base_generation`)."""
    base = q.get("base_generation")
    if not isinstance(base, str):
        return q
    from ..population.pedigree import resolve_base_generation

    col = np.asarray(ctx.individual_column("generation"))
    latest = int(col.max()) if col.size else -1
    return {**q, "base_generation": resolve_base_generation(base, latest)}


def _record(id_, q, on, results: list[tuple[Any, _Result]], gen_level: bool,
            base: int | None = None) -> Measurement:
    levels = (["generation"] if gen_level else []) + (results[0][1].levels if results else [])
    rows = [((g,) if gen_level else ()) + lab for g, r in results for lab, _ in r.rows]
    ests = [e for _, r in results for _, e in r.rows]
    # no standard error is null, not NaN: a NaN se would read as a computed but undefined one
    ests = [Estimate(e.value, None, e.se_method, e.n_units, e.n_groups)
            if e.se_method == "none" and e.se is not None and _is_nan(e.se) else e for e in ests]
    if q.get("stat") == "slope":
        ests = [_undefined_slope(e) for e in ests]
    pooled = [r.pairs_by_relation for _, r in results if r.pairs_by_relation is not None]
    prov = {"tool": _tool()}
    if base is not None:
        prov["base_generation"] = base               # a relative base_generation, made absolute
    if pooled:
        prov["pairs_by_relation"] = pooled[0] if len(pooled) == 1 else pooled
    methods = [e.se_method for e in ests]
    method = methods[0] if len(set(methods)) == 1 else methods
    if not levels and len(ests) == 1:
        e = ests[0]
        return Measurement(id=id_, quantity=q, value=e.value, on=on, se=e.se, se_method=method,
                           n_units=e.n_units, n_groups=e.n_groups, provenance=prov)
    labels = [r[0] for r in rows] if len(levels) == 1 else [list(r) for r in rows]
    index = {"name": levels[0] if len(levels) == 1 else levels, "labels": labels}
    return Measurement(id=id_, quantity=q, value=[e.value for e in ests], on=on, index=index,
                       se=[e.se for e in ests], se_method=method,
                       n_units=[e.n_units for e in ests], n_groups=[e.n_groups for e in ests],
                       provenance=prov)


def evaluate(pop, cohort=None, requests: Sequence = (), *,
             context: QuantityContext | None = None) -> list[Measurement]:
    """Evaluate a batch of requests on one cohort, sharing one `QuantityContext`.

    Parameters
    ----------
    pop : Population or Pedigree
        A bare pedigree serves pedigree variables only (exact pedigree mode).
    cohort : Cohort, array of global indices, or None
        The individuals measured, as given. ``None`` (the default) names no cohort: a request
        with no ``on.generation`` is then measured at the latest generation (design 3.5), and one
        with ``on.generation`` is looked up among every individual.
    requests : sequence
        Text, request dicts or measurement dicts (module notes). A single request may be
        passed without a list.
    context : QuantityContext, optional
        Reuse caches across calls (it must be on the same source and cohort).

    Returns
    -------
    list of Measurement
        One per request, in order. ``id`` is the measurement's id, else the canonical text.
    """
    if isinstance(requests, (str, Mapping)):
        requests = [requests]
    ctx = context if context is not None else QuantityContext(pop, cohort)
    out = []
    for req in requests:
        id_, q, on = _normalize(req)
        qe = _absolute_base(ctx, q)                  # evaluated; the record keeps q as written
        base = qe["base_generation"] if qe is not q else None
        if q["stat"] in FUNCTIONS and FUNCTIONS[q["stat"]].rows:      # an estimator: one row per estimate
            from .estimators import measurements

            out.extend(measurements(ctx.latest() if not ctx.explicit and on.get("generation") is None else ctx,
                                    id_ if id_ is not None else format(q), qe, on))
            continue
        if not ctx.explicit and on.get("generation") is None:
            ctx_one = ctx.latest()         # no cohort and no generation: the latest generation (3.5)
        else:
            ctx_one = ctx
        gens, level = _generations(ctx_one, on.get("generation"))
        if gens is None:
            results = [(None, _evaluate_one(ctx_one, qe))]
        else:
            col = np.asarray(ctx_one.individual_column("generation"))[ctx_one.ids]
            results = [(g, _evaluate_one(ctx_one.restrict(ctx_one.ids[col == g]), qe)) for g in gens]
        out.append(_record(id_ if id_ is not None else format(q), q, on, results, level, base))
    return out


def measure(pop, request, cohort=None, *, on: Mapping | None = None, id: str | None = None,
            context: QuantityContext | None = None) -> Measurement:
    """One request -> one `Measurement` (`evaluate` for a single request)."""
    if on is not None or id is not None:
        q = request if isinstance(request, Mapping) and "quantity" in request else {"quantity": request}
        request = {**q, **({"on": dict(on)} if on is not None else {}),
                   **({"id": id} if id is not None else {})}
    return evaluate(pop, cohort, [request], context=context)[0]


def values(source, expr: str, ids=None, *, trait: str | None = None) -> np.ndarray:
    """Per-individual values of an individual-level expression (``"g"``, ``"y - g"``,
    ``"g - 0.5*g[mother] - 0.5*g[father]"``) at global indices ``ids`` (default everyone).

    Raises ValueError if the expression reads a parent that is not recorded.
    """
    ctx = QuantityContext(source, ids)
    e = Expr(expr)
    frame = _Frame(ctx, individual_units(ctx), {"trait": trait} if trait is not None else {})
    for path in {p for r in e.refs for p in role_paths(r.role) if p[0] in PARENT_ROLES}:
        if (frame._ancestor(ctx.ids, path) < 0).any():
            raise ValueError(f"{expr!r} reads the {role_text('.'.join(path))} of individuals without one "
                             "recorded")
    frame.build(e.refs, True)
    return np.broadcast_to(e.evaluate(frame.resolve, frame.reduce_sites), (ctx.ids.size,)).copy()


def needs(request) -> set[str]:
    """What a request reads (``values``, ``pedigree``, ``genotypes``, ...), from the variables'
    and functions' declarations."""
    _, q, _ = _normalize(request)
    if q["stat"] in FUNCTIONS:
        return set(FUNCTIONS[q["stat"]].needs)
    out: set[str] = set()
    exprs = [Expr(a) for a in q["args"]] + [Expr(q[k]) for k in ("where", "by") if k in q]
    for e in exprs:
        for r in e.refs:
            v = origins.lookup(r.name)
            out |= set(v.needs) if v is not None else {"values"}
            if any(c in PARENT_ROLES or c in ORIGIN_ROLES for p in role_paths(r.role) for c in p):
                out.add("pedigree")
    if "pairs" in q:
        out.add("pedigree")
    if q.get("sites") in ("causal", "noncausal"):
        out.add("effects")
    return out


def reads(request) -> dict[str, Any]:
    """What a request reads, for the retention of a dense store (integration design, section 2.3).

    Returns ``{"needs": set, "genomes": bool, "parents": bool, "back": int, "since": int | None,
    "traits": bool}``:

    * ``needs`` is `needs` (the variables' and functions' declarations);
    * ``genomes``: it reads the alleles (``genotypes``, ``haplotypes``), the transmission records
      or the origins of the individuals of its generations, so a dense store has to keep them;
    * ``parents``: it also reads the same of their parents' generation, because a variable
      declares ``parents=True``, a function declares ``parents=True`` or a variable is read at a
      parent or origin role (``x[mother]``);
    * ``back``: how many generations before each evaluated generation it reads the genomes of
      (0 when it reads none): 1 for ``parents``, and for pairs whose other member is older than
      the anchor (``members=anchored``: the longest lag of the relations, such as 2 for
      ``grandparent_grandchild``; ``members=parents``: 1);
    * ``since``: the earliest generation whose records it follows, ``None`` if none: an IBD
      variable (``pi``, ``Theta``) follows the transmission records back to its ``base_generation``
      (default 0), so every generation from there to the evaluated one is needed (0 for a
      relative ``latest-k``, which depends on the population: every generation is kept);
    * ``traits``: it reads trait values or effects.
    """
    _, q, _ = _normalize(request)
    need = needs(request)
    parents = False
    if q["stat"] in FUNCTIONS:
        parents = FUNCTIONS[q["stat"]].parents
    else:
        for text in [*q["args"], *(q[k] for k in ("where", "by") if k in q)]:
            for r in Expr(text).refs:
                v = origins.lookup(r.name)
                if v is not None and v.parents:
                    parents = True
                if any(c in PARENT_ROLES or c in ORIGIN_ROLES for p in role_paths(r.role) for c in p):
                    parents = True
    genomes = bool(need & {"genotypes", "haplotypes", "transmission", "origin"})
    back = int(parents)
    if "pairs" in q:
        from ..population.relations import relation_lag
        from .units import _items, default_members
        members = q.get("members")
        for item in _items(q["pairs"])[0]:
            m = members or default_members(item)
            if m == "parents":
                back = max(back, 1)
            elif m == "anchored":
                back = max(back, relation_lag(item))
    base = q.get("base_generation")
    since = (0 if isinstance(base, str) else int(base or 0)) if "origin" in need else None
    return {"needs": need, "genomes": genomes, "parents": parents and genomes,
            "back": back if genomes else 0, "since": since, "traits": bool(need & {"values", "effects"})}


def trait_reads(request, trait_names: Sequence[str]) -> set[str]:
    """The traits a request reads, among ``trait_names`` (those of the population it is asked of).

    A request names a trait with ``trait=<name>``, by qualifying a variable (``z.g``), or by using
    a trait's own name as the variable (``y``, the trait value); a per-trait variable with none of
    these reads the population's only trait. A request that reads no trait values or effects, or
    whose trait cannot be told (several traits and none named), reads none."""
    _, q, _ = _normalize(request)
    names = set(trait_names)
    out: set[str] = set()
    if q.get("trait") in names:
        out.add(q["trait"])
    per_trait = False
    if q["stat"] not in FUNCTIONS:
        for text in [*q["args"], *(q[k] for k in ("where", "by") if k in q)]:
            for r in Expr(text).refs:
                if r.trait in names:
                    out.add(r.trait)
                elif r.name in names:
                    out.add(r.name)
                else:
                    v = origins.lookup(r.name)
                    per_trait = per_trait or (v is not None and bool(v.needs and {"values", "effects"} & set(v.needs))
                                              and getattr(v, "per_trait", True))
    elif FUNCTIONS[q["stat"]].needs and {"values", "effects"} & set(FUNCTIONS[q["stat"]].needs):
        per_trait = True
    if not out and per_trait and len(names) == 1:
        out = set(names)
    return out
