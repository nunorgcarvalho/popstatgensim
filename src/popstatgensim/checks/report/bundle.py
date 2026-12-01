"""The reader bundle: ``reader.json`` (reader design, sections 7 and 8), the one file the web reader
takes from the verification system.

It is built from the same `Model` as the report, and is a pure function of the plan and the
records: the same inputs give the same bytes, in any order of the input files. It never reads
anything else. With no records it describes a plan that has not been run (every active item
``not_run``).

What psgs decides here, so that the report and the reader cannot describe the same records
differently (design 8.3): the ``rollup`` of every item, its ``expected`` checks, and which records
are *current* (judged the item as it is now). The reader only draws them.

Decisions made where the design is silent:

* A record is *evidence* when the run is evidential, or when it carries no profile (symbolic and
  exact results), or is a structural (``spec``) or ``self`` result (true by construction: a test
  of the simulator, whose truth does not depend on the profile), or is ``by_construction``. A run is
  evidential when every profile in its records is ``full``; a run without profiled records is
  evidential (nothing in it is a toy).
* A record is *current* when its ``provenance.item_digest`` equals the item's ``digest``. A record
  without the field is counted as current and makes the item's ``stale`` ``"unknown"``, unless its
  ``provenance.plan_digest`` equals the bundle's own plan digest (then it is current for sure).
  A mismatching record is stale, is left out of every state and count, and sets ``stale: true``.
* A ``vacuous`` record cannot fail, so it is no evidence (design 4.5): it does not make a claim
  ``inconclusive``, ``partly`` or ``confirmed``, and a claim with nothing but vacuous records is
  ``not_run``.
* An assumption whose plan status is ``todo`` is ``not_checkable`` and one whose status is ``skip``
  is ``skipped``, as for claims. An active assumption with no measured check expected and no
  record at all is ``not_run``, so that a bundle from a plan alone has every active item
  ``not_run``.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable

from ..core import expr as ex
from ..core.digest import canonical, item_digest, sha256
from .figures import MAX_POINTS, figure_svg, fitted_slope, thin
from .model import Model, rank, status_of

BUNDLE_SCHEMA = "psgs.reader_bundle/1"
EVIDENTIAL_PROFILES = frozenset({"full"})
TABLE_ROWS = 60                  # rows kept of a record's table (``rows_total`` says how many there were)
RAN = frozenset({"holds", "by_construction", "violated", "inconclusive", "error"})
MEASURED = frozenset({"derived", "sensitivity"})
CLAIM_STATES = ("skipped", "not_checkable", "discrepancy", "error", "not_run", "inconclusive", "partly",
                "confirmed")
ASSUMPTION_STATES = ("skipped", "not_checkable", "attention", "inconclusive", "not_run", "as_expected")
SCENARIO_KINDS = {"simulation": ("simulation", "self"), "pedigree": ("pedigree",), "path_model": ("symbolic",)}
CLAIM_STATUS_ORDER = ("error", "violated", "inconclusive", "not_run", "holds", "by_construction",
                      "not_applicable")
DROPPED_FROM_RECORDS = ("in_force", "figure")


def item_id(kind: Any, label: Any) -> str:
    """How the bundle names an item: ``<kind>:<label>`` (``claim:eq:leg-rule``)."""
    return f"{kind}:{label}"


def _anchor(a: Any) -> dict | None:
    """An anchor without its offset: the reader locates anchors itself (design 7.1)."""
    if not isinstance(a, dict):
        return None
    return {"kind": a.get("kind"), "value": a.get("value"), "near": a.get("near")}


def _flags(rec: dict) -> list[str]:
    return [f for f in (rec.get("flags") or []) if isinstance(f, str)]


def confirms(rec: dict) -> bool:
    return rec.get("verdict") in ("holds", "by_construction") and "vacuous" not in _flags(rec)


def consistent(rec: dict) -> bool:
    return (confirms(rec) or rec.get("verdict") == "not_applicable"
            or (rec.get("verdict") == "violated" and rec.get("diagnosis") == "explained"))


def is_discrepancy(rec: dict) -> bool:
    if rec.get("diagnosis") == "discrepancy":
        return True
    flags = _flags(rec)
    return (rec.get("verdict") == "violated" and not rec.get("diagnosis")
            and "expected_violation" not in flags and "violation_study" not in flags)


def currency(rec: dict, digest: str, plan_digest: str) -> str:
    """``current``, ``stale`` or ``unknown``: whether a record judged the item as it is now."""
    prov = rec.get("provenance") or {}
    d = prov.get("item_digest")
    if d is not None:
        return "current" if d == digest else "stale"
    if prov.get("plan_digest") is not None and prov["plan_digest"] == plan_digest:
        return "current"
    return "unknown"


# -- the checks a complete run contains ---------------------------------------------------------

def _run_profile(model: Model) -> str:
    profiles = [p for p in model.provenance()["profiles"]]
    avail = {p for sc in (model.plan.get("scenarios") or {}).values()
             for p in ((sc.get("profiles") or {}) if isinstance(sc, dict) else {})}
    for p in ("toy", *profiles):
        if p in avail or not avail:
            return p
    return sorted(avail)[0] if avail else "toy"


def _claim_rule_checks(item: dict, kinds: dict[str, str], methods: Iterable[str] | None = None) -> list[dict]:
    out = []
    for m in methods if methods is not None else item.get("methods") or []:
        for s in item.get("scenarios") or []:
            if kinds.get(s) in SCENARIO_KINDS and m in SCENARIO_KINDS[kinds[s]]:
                out.append({"scenario": s, "method": m, "check": "derived", "key": None})
    return out


def expected_checks(model: Model) -> tuple[dict[tuple[str, str], list[dict]], str]:
    """The checks a complete run holds for each item, ``{(kind, label): [{"scenario", "method",
    "check", "key"}]}``, and where they came from (``engine`` or ``plan``).

    The psgs engine enumerates what it will judge (claims on simulation scenarios, the derived and
    sensitivity checks and structural verdicts of assumptions, the no-trend checks of equilibrium
    claims); the exact (pedigree) and symbolic (pathMgr) checks of a claim follow from its methods
    and the kinds of its scenarios, as the plan states them. If the engine cannot be built from
    the plan (a hand-made plan), claims are enumerated from the plan alone and assumptions have no
    expected checks."""
    plan = model.plan
    kinds = {n: (sc.get("kind", "simulation") if isinstance(sc, dict) else "simulation")
             for n, sc in (plan.get("scenarios") or {}).items()}
    out: dict[tuple[str, str], list[dict]] = {}

    def add(kind: str, label: str, entry: dict) -> None:
        got = out.setdefault((kind, label), [])
        if entry not in got:
            got.append(entry)

    engine = None
    try:
        from ..engine import Engine

        engine = Engine(plan, _run_profile(model))
    except Exception:  # noqa: BLE001 - a plan the engine cannot read still gets a bundle
        engine = None
    for it in model.items:
        if it.get("kind") != "claim" or it.get("status") != "active":
            continue
        if engine is None:
            for e in _claim_rule_checks(it, kinds):
                add("claim", it["label"], e)
        else:
            for e in _claim_rule_checks(it, kinds, [m for m in it.get("methods") or []
                                                    if m in ("pedigree", "symbolic")]):
                add("claim", it["label"], e)
    if engine is None:
        return out, "plan"
    for chk, s in [*engine.claim_runs, *engine.eq_runs]:
        add("claim", chk.subject["id"], {"scenario": s, "method": chk.method, "check": "derived",
                                         "key": chk.key})
    for chk, s in engine.assumption_runs:
        add("assumption", chk.subject["id"], {"scenario": s, "method": chk.method, "check": "derived",
                                              "key": chk.key})
    for sw in engine.sweeps:
        add("assumption", sw.aid, {"scenario": sw.scenario, "method": "simulation", "check": "sensitivity",
                                   "key": sw.name})
    for a in engine.plan.assumptions:
        if a.status != "active" or a.excluded or (a.checks.get("structural") is None and not a.structural):
            continue
        for s in sorted(engine.relevant.get(a.id, ())):
            try:
                sv = engine.structural_verdict(a.id, s)
            except Exception:  # noqa: BLE001
                sv = None
            if sv is not None and sv["verdict"] not in (None, "not_evaluated", "assumed"):
                add("assumption", a.id, {"scenario": s, "method": "spec", "check": "structural", "key": None})
    return out, "engine"


def _matches(e: dict, r: dict) -> bool:
    if (r.get("scenario"), r.get("method"), r.get("check")) != (e["scenario"], e["method"], e["check"]):
        return False
    rk = (r.get("provenance") or {}).get("check")
    return e.get("key") is None or rk is None or rk == e["key"]


# -- the summary state --------------------------------------------------------------------------

def _evidence(rec: dict, evidential: bool) -> bool:
    return (evidential or rec.get("profile") is None or rec.get("method") in ("spec", "self")
            or rec.get("verdict") == "by_construction")


def _claim_state(item: dict, recs: list[dict], expected: list[dict]) -> str:
    if item.get("status") == "skip":
        return "skipped"
    if item.get("status") == "todo" or (recs and all(r.get("verdict") == "not_applicable" for r in recs)):
        return "not_checkable"
    if any(is_discrepancy(r) for r in recs):
        return "discrepancy"
    if any(r.get("verdict") == "error" for r in recs):
        return "error"
    informative = [r for r in recs if r.get("verdict") in RAN and "vacuous" not in _flags(r)]
    if not informative:
        return "not_run"
    if not any(confirms(r) for r in recs):
        return "inconclusive" if any(r.get("verdict") == "inconclusive" for r in recs) else "not_run"
    for e in expected:
        got = [r for r in recs if _matches(e, r)]
        if not got or not all(consistent(r) for r in got):
            return "partly"
    return "confirmed"


def _assumption_state(item: dict, recs: list[dict], expected: list[dict]) -> str:
    if item.get("status") == "skip":
        return "skipped"
    if item.get("status") == "todo":
        return "not_checkable"
    if any("unexpected_violation" in _flags(r) or "structural_measured_conflict" in _flags(r)
           or r.get("verdict") == "error" for r in recs):
        return "attention"
    if any(r.get("verdict") == "inconclusive" for r in recs):
        return "inconclusive"
    ran = [r for r in recs if r.get("verdict") in RAN]
    measured_ran = [r for r in ran if r.get("check") in MEASURED]
    if not measured_ran and (any(e["check"] in MEASURED for e in expected) or not ran):
        return "not_run"
    return "as_expected"


def _claim_by_scenario(recs: list[dict], expected: list[dict]) -> dict[str, str]:
    got: dict[str, list[str]] = {}
    for r in recs:
        if r.get("scenario") is not None:
            got.setdefault(str(r["scenario"]), []).append(str(r.get("verdict")))
    for e in expected:
        got.setdefault(e["scenario"], [])
    out = {}
    for s in sorted(got):
        vs = got[s]
        out[s] = next((v for v in CLAIM_STATUS_ORDER if v in vs), vs[0] if vs else "not_run")
    return out


def _assumption_by_scenario(recs: list[dict], expected: list[dict]) -> dict[str, str]:
    scen = {str(r["scenario"]) for r in recs if r.get("scenario") is not None}
    scen |= {e["scenario"] for e in expected}
    return {s: status_of([r for r in recs if r.get("scenario") == s]) for s in sorted(scen)}


def _design_only(item: dict, by_scenario: dict[str, str]) -> dict[str, str]:
    """The design's own verdicts (the item's ``structural`` map) for scenarios where the assumption is
    not judged in this run, ``{scenario: verdict}``. ``by_scenario`` holds only the scenarios where it
    is judged (design 4.5: those a running claim brings it into, plus those its entry names), so a
    count of ``by_scenario`` and a list of every scenario's design verdict differ by these."""
    st = item.get("structural") or {}
    return {s: str(v["verdict"]) for s, v in sorted(st.items())
            if s not in by_scenario and isinstance(v, dict) and v.get("verdict") in ("holds", "by_construction", "violated")}


def rollup(item: dict, recs: list[dict], expected: list[dict], evidential: bool, digest: str,
           plan_digest: str) -> dict[str, Any]:
    """The summary state of an item (design 8.3). ``recs`` are all of the item's records."""
    kind = item.get("kind")
    cur = [(r, currency(r, digest, plan_digest)) for r in recs]
    current = [r for r, c in cur if c != "stale"]
    stale: Any = True if any(c == "stale" for _, c in cur) else ("unknown" if any(c == "unknown" for _, c in cur)
                                                                 else False)
    if kind == "definition":
        return {"state": "definition", "preview_state": None, "evidence": [], "counts": {}, "flags": [],
                "stale": stale, "by_scenario": {}, "design_only": {}, "checks": {"expected": 0, "consistent": 0}}
    ev = [r for r in current if _evidence(r, evidential)]
    state_of = _claim_state if kind == "claim" else _assumption_state
    state = state_of(item, ev, expected)
    preview = None if evidential else state_of(item, current, expected)
    counts: dict[str, int] = {}
    for r in ev:
        counts[str(r.get("verdict"))] = counts.get(str(r.get("verdict")), 0) + 1
    flags = sorted({f for r in current for f in _flags(r)})
    by_sc = (_claim_by_scenario if kind == "claim" else _assumption_by_scenario)(current, expected)
    n_ok = sum(1 for e in expected if (g := [r for r in ev if _matches(e, r)]) and all(consistent(r) for r in g))
    return {"state": state, "preview_state": preview,
            "evidence": sorted({str(r.get("method")) for r in ev if confirms(r)}),
            "counts": {k: counts[k] for k in sorted(counts, key=lambda v: rank(v, tuple(CLAIM_STATUS_ORDER)))},
            "flags": flags, "stale": stale, "by_scenario": by_sc,
            "design_only": _design_only(item, by_sc) if kind == "assumption" else {},
            "checks": {"expected": len(expected), "consistent": n_ok}}


# -- records and items --------------------------------------------------------------------------

def trim_record(rec: dict) -> dict:
    """A record as the bundle carries it: without ``in_force`` (the item has it), the figure drawn
    to an SVG string (at most `MAX_POINTS` points) and the table cut to `TABLE_ROWS` rows."""
    out = {k: v for k, v in rec.items() if k not in DROPPED_FROM_RECORDS}
    fig = rec.get("figure")
    svg = figure_svg(fig, fitted_slope(rec), MAX_POINTS) if fig else ""
    if svg:
        out["svg"] = svg
        data = fig.get("data") if isinstance(fig, dict) else None
        if isinstance(data, dict) and fig.get("kind") in ("scatter", "series", "forest"):
            _, shown, total = thin(data, MAX_POINTS)
            out["svg_points"] = {"shown": shown, "total": total} if shown < total else None
    table = rec.get("table")
    if isinstance(table, list) and len(table) > TABLE_ROWS:
        out["table"] = table[:TABLE_ROWS]
        out["rows_total"] = len(table)
    return out


def _measured_as(item: dict) -> dict | None:
    out = {}
    for side in ("lhs", "rhs"):
        tree = item.get(side)
        if not isinstance(tree, dict):
            return None
        try:
            out[side] = ex.to_text(ex.from_json(tree))
        except (ex.ExprError, KeyError, TypeError, ValueError):
            return None
    return out


def _ends(e: Any) -> dict:
    e = e if isinstance(e, dict) else {}
    return {"kind": e.get("kind"), "at": _anchor(e.get("anchor")), "by": e.get("id")}


def _scope(item: dict) -> dict:
    return {
        "start": _anchor(item.get("anchor")),
        "ends": _ends(item.get("ends")),
        "partial_ends": [{"kind": p.get("kind"), "at": _anchor(p.get("anchor")), "pairs": list(p.get("pairs") or []),
                          "when": p.get("when")} for p in item.get("partial_ends") or []],
        "conditional_ends": [{"ends": _ends(c.get("ends")), "when": c.get("when")}
                             for c in item.get("conditional_ends") or []],
    }


def _in_force(item: dict) -> list[dict]:
    out = []
    for e in item.get("in_force") or []:
        e = {"id": e} if isinstance(e, str) else e
        out.append({"id": e.get("id"), "status": e.get("status", "active"),
                    "except_pairs": sorted(e.get("except_pairs") or [])})
    return out


def build_items(model: Model, expected: dict[tuple[str, str], list[dict]], evidential: bool,
                plan_digest: str) -> list[dict]:
    notes = model.document.get("notes") or {}
    items = []
    for order, it in enumerate(model.items):
        kind, label = it.get("kind"), str(it.get("label"))
        digest = item_digest(it)
        recs = model.sort_records(model.records_of(str(kind), label))
        exp = expected.get((str(kind), label), []) if it.get("status") == "active" else []
        out: dict[str, Any] = {
            "id": item_id(kind, label), "kind": kind, "label": label, "slug": model.item_ids[(kind, label)],
            "anchor": _anchor(it.get("anchor")), "section": it.get("section"), "order": order,
            "status": it.get("status"), "reason": it.get("reason"),
            "statement": it.get("statement") if kind == "assumption" else it.get("quote"),
            "note": notes.get(label), "provisional": it.get("provisional"), "digest": digest,
        }
        if kind == "claim":
            out.update({"claim_kind": it.get("claim_kind"), "relation": it.get("relation"), "for": it.get("for"),
                        "scenarios": list(it.get("scenarios") or []), "methods": list(it.get("methods") or []),
                        "rests_on": list(it.get("rests_on") or []), "tolerance": it.get("tolerance"),
                        "options": it.get("options"), "in_force": _in_force(it),
                        "measured_as": _measured_as(it)})
        elif kind == "assumption":
            out.update({"assumption_kind": it.get("assumption_kind"), "scope": _scope(it),
                        "justifies": list(it.get("justifies") or []), "expect": it.get("expect") or {},
                        "structural": it.get("structural") or {}, "excluded": bool(it.get("excluded")),
                        "in_force": _in_force(it)})
        out["expected"] = exp
        out["rollup"] = rollup(it, recs, exp, evidential, digest, plan_digest)
        out["records"] = [trim_record(r) for r in recs]
        items.append(out)
    return items


def scenario_title(name: str, sc: dict) -> str:
    """A short human title: the scenario's own ``title`` (``scenarios.yaml``) when it has one, else
    derived from its name: separators become spaces and the first letter is capitalized
    (``am_from_rm`` -> ``Am from rm``)."""
    t = sc.get("title")
    if isinstance(t, str) and t.strip():
        return t.strip()
    s = re.sub(r"[_\-]+", " ", name).strip()
    return s[:1].upper() + s[1:]


def build_scenarios(model: Model, profile: str | None) -> dict[str, dict]:
    sizes = {}
    for row in model.scenario_sizes():
        if row.get("profile") is not None:
            sizes.setdefault(row["scenario"], {})[row["profile"]] = row
    out = {}
    for name in model.scenario_order:
        sc = (model.plan.get("scenarios") or {})[name]
        kind = sc.get("kind", "simulation")
        s = None
        if kind == "simulation":
            by = sizes.get(name) or {}
            row = by.get(profile) or by.get("full") or (by[sorted(by)[0]] if by else None)
            if row is not None:
                s = {"profile": row["profile"], "individuals": row.get("individuals"), "sites": row.get("sites"),
                     "generations": row.get("generations"), "replicates": row.get("replicates")}
        out[name] = {"kind": kind, "title": scenario_title(name, sc), "description": sc.get("description"), "sizes": s,
                     "digest": sha256(canonical(sc)), "diagram": sc.get("diagram")}
    return out


def build_symbols(plan: dict) -> list[dict]:
    out = []
    for s in plan.get("symbols") or []:
        d = {"id": s.get("id"), "tex": list(s.get("tex") or []), "indices": s.get("indices") or {},
             "bindings": s.get("bindings") or {}, "kind": s.get("kind"), "status": s.get("status") or "active"}
        if s.get("reason"):
            d["reason"] = s["reason"]
        out.append(d)
    return out


def build_bundle(model: Model) -> dict[str, Any]:
    """The bundle as plain data."""
    prov = model.provenance()
    plan_dig = prov["plan_digest"]
    profiles = prov["profiles"]
    evidential = all(p in EVIDENTIAL_PROFILES for p in profiles)
    expected, source = expected_checks(model)
    items = build_items(model, expected, evidential, plan_dig)
    states: dict[str, int] = {}
    for it in items:
        states[it["rollup"]["state"]] = states.get(it["rollup"]["state"], 0) + 1
    attention = {name: [{**{k: v for k, v in e.items() if k not in ("type", "id", "anchor")},
                         "id": item_id(e["type"], e["id"])} for e in lst]
                 for name, lst in model.attention().items()}
    doc = model.document
    conv = model.conventions()
    return {
        "schema": BUNDLE_SCHEMA,
        "document": {"tex": doc.get("tex"), "digest": doc.get("digest"), "commit": doc.get("commit"),
                     "coverage": doc.get("coverage") or {}, "sync": doc.get("sync") or {}},
        "run": {"profiles": profiles, "evidential": evidential, "tools": prov["tools"],
                "plan_digest": plan_dig, "record_schemas": prov["record_schemas"],
                "replicates": prov["replicates"], "seeds": prov["seeds"], "expected_from": source,
                "records": len(model.records)},
        "conventions": conv["conventions"], "tolerance": conv["tolerance"], "notes": conv["notes"],
        "scenarios": build_scenarios(model, profiles[0] if len(profiles) == 1 else None),
        "symbols": build_symbols(model.plan),
        "items": items,
        "attention": attention,
        "summary": {"states": {k: states[k] for k in sorted(states)}, "records": model.counts()},
        "outside": [{"type": k[0], "id": k[1], "records": len(model.by_item[k])} for k in model.outside],
    }


def _finite(x: Any) -> Any:
    """Plain JSON: a non-finite float becomes the string ``"nan"``, ``"inf"`` or ``"-inf"``, as in
    the records psgs writes (strict JSON has no literal for them)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else str(x)
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def render_bundle(model: Model) -> str:
    """The bundle as JSON text: compact, keys sorted, so equal inputs give equal bytes."""
    return json.dumps(_finite(build_bundle(model)), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False) + "\n"
