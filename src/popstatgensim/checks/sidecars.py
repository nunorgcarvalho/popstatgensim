"""Sidecar files for a project dashboard: the labels of a plan's studies and the verification panel.

simmgr's dashboard describes a simmgr project from the outside with small JSON files that simmgr
defines and does not interpret (dashboard design, sections 8.3 and 8.4). This module writes two of
them from what the check system already knows:

* ``simmgr.labels/1`` (`label_rows`): one JSON line per study of a requirements file, matched by
  the study's digest (``match.spec_digest``: the digest of a study is the digest simmgr gives its
  spec, so it is the same string in the registry), carrying what the study is for.
* ``simmgr.panel/1`` (`build_panel`): the verification summary, drawn by the dashboard without
  understanding it: tiles, tables and links, built from the same `Model` as the report and the
  reader bundle, so the three never describe the same records differently.

Nothing here imports simmgr: the formats are plain JSON, written to the letter of the design and
checked by this repository's own tests against a schema copy
(``docs/schemas/simmgr.panel.1.schema.json``, ``docs/schemas/simmgr.labels.1.schema.json``).

Decisions made where the design is silent:

* **Labels.** ``scenario``, ``replicate`` and ``sweep`` come from the study's roles, as the design
  names them (``sweep`` is the sensitivity check's name, null for a study that is not a sweep
  value). A study that serves several roles gets a list for each label whose roles differ (the
  dashboard shows it under each value); null entries are left out of such a list. Three more
  labels are written: ``sweep_value`` (the value of the sweep's first parameter, only for sweep
  studies), ``draw`` (``base``, or the level that is redrawn: ``traits``, ``founders``) and
  ``profile`` (the requirements' profile, so a toy run is not mistaken for a full one).
  Given the plan, two more carry readable names beside the ids, which stay what a filter such as
  ``label.scenario=rm`` matches: ``scenario_title`` (the scenario's ``title`` in ``scenarios.yaml``)
  and ``sweep_title`` (the ``title`` of the sweep's sensitivity block); each is left out when the
  plan names none.
* **Panel status.** A tile's or cell's ``status`` only selects a color. A confirmed claim is
  ``done``; one that is partly or not yet confirmed is ``pending``; a discrepancy, an error or an
  unexpected violation is ``attention``; nothing is given for what is simply not run.
* **Panel hrefs.** The panel carries the addresses it is given, verbatim: ``report_href`` is the
  report's directory or URL (the links are ``<it>/index.html`` and ``<it>/reader.json``, and each
  item of the attention table links to ``<it>/index.html#<the item's anchor>``); ``reader_href``
  is the address of the web reader. With neither, the panel has no links.
* **Panel size.** The attention table lists every discrepancy, unexpected violation, conflict and
  error up to `ATTENTION_ROWS`, and the title says how many there are; the replicate-need table
  lists the `NEED_ROWS` inconclusive results that need the most replicates.
"""

from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Iterable, Mapping

from .report.bundle import build_bundle
from .report.model import Model

LABELS_SCHEMA = "simmgr.labels/1"
PANEL_SCHEMA = "simmgr.panel/1"
ATTENTION_ROWS = 100
MESSAGE_CHARS = 160
#: The report's lists (`Model.attention`) that the attention table is made of, and how a row names its list.
ATTENTION_LISTS = {"discrepancy": "discrepancy", "unexpected_violation": "unexpected violation",
                   "structural_measured_conflict": "structure and measurement disagree", "error": "error"}
NEED_ROWS = 20
#: The columns of the verdict table, in the order the report uses (``not_run`` is not a result).
VERDICT_COLUMNS = ("holds", "by_construction", "violated", "inconclusive", "not_applicable", "error")
#: What the dashboard accepts in a ``status`` field (the six status groups, and ``attention``).
PANEL_STATUSES = ("done", "running", "queued", "pending", "blocked", "failed", "attention")


# -- labels --------------------------------------------------------------------------------------

def _one_or_list(values: list) -> Any:
    """A single value as itself, several as a list, none as null."""
    uniq: list = []
    for v in values:
        if v is not None and v not in uniq:
            uniq.append(v)
    return None if not uniq else uniq[0] if len(uniq) == 1 else uniq


def _scalar(v: Any) -> Any:
    """A label value is a string, number or boolean: anything structured is written as JSON text
    (a list would mean several values)."""
    return v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v, sort_keys=True)


def plan_titles(plan: Mapping | None) -> tuple[dict[str, str], dict[str, str]]:
    """``(scenario titles, sweep titles)`` of a compiled plan: scenario name -> title, and a sweep's
    name (as a requirements role gives it, ``<assumption>.sensitivity``) -> title. Only titles the
    translation states are included."""
    scen, sweeps = {}, {}
    if not plan:
        return scen, sweeps
    for name, sc in (plan.get("scenarios") or {}).items():
        t = sc.get("title") if isinstance(sc, Mapping) else None
        if isinstance(t, str) and t.strip():
            scen[name] = t.strip()
    for it in plan.get("items") or []:
        blocks = (it.get("checks") or {}).get("sensitivity")
        blocks = blocks if isinstance(blocks, list) else [blocks]
        for n, b in enumerate(blocks):
            t = b.get("title") if isinstance(b, Mapping) else None
            if isinstance(t, str) and t.strip():
                sweeps[f"{it['label']}.sensitivity" + (f"[{n}]" if len(blocks) > 1 else "")] = t.strip()
    return scen, sweeps


def study_labels(study: Mapping, profile: str | None = None,
                 titles: tuple[Mapping, Mapping] | None = None) -> dict[str, Any]:
    """The labels of one requirements study, from its roles (see the module docstring). ``titles``
    is `plan_titles` of the plan."""
    roles = list(study.get("roles") or [])
    sweeps = [r.get("sweep") or {} for r in roles]
    draws = [("+".join(sorted(r["draws"])) if r.get("draws") else "base") for r in roles]
    labels: dict[str, Any] = {
        "scenario": _one_or_list([r["scenario"] for r in roles]),
        "replicate": _one_or_list([r.get("replicate") for r in roles]),
        "sweep": _one_or_list([s.get("check") for s in sweeps]),
    }
    values = _one_or_list([_scalar(s["value"]) for s in sweeps if "value" in s])
    if values is not None:
        labels["sweep_value"] = values
    labels["draw"] = _one_or_list(draws)
    if profile is not None:
        labels["profile"] = profile
    if titles:
        scen, sweep = titles
        for key, src, names in (("scenario_title", scen, [r["scenario"] for r in roles]),
                                ("sweep_title", sweep, [s.get("check") for s in sweeps])):
            v = _one_or_list([src.get(n) for n in names if n is not None])
            if v is not None:
                labels[key] = v
    return labels


def label_rows(requirements: Mapping, plan: Mapping | None = None) -> list[dict]:
    """One ``simmgr.labels/1`` row per study of a requirements file (``psgs.requirements/1``);
    with the compiled ``plan``, the rows also carry the scenario and sweep titles."""
    profile = requirements.get("profile")
    titles = plan_titles(plan) if plan else None
    rows = []
    for s in requirements.get("studies", []):
        rows.append({"schema": LABELS_SCHEMA, "match": {"spec_digest": s["digest"]},
                     "labels": study_labels(s, profile, titles)})
    return rows


def labels_text(rows: Iterable[Mapping]) -> str:
    """The rows as JSON lines (compact, in order, ``\\n`` after each)."""
    return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)


# -- the panel -----------------------------------------------------------------------------------

def _join(base: str, name: str) -> str:
    return base.rstrip("/") + "/" + name if base else name


def _claim_status(state: str) -> str | None:
    return {"confirmed": "done", "partly": "pending", "inconclusive": "pending",
            "discrepancy": "attention", "error": "attention"}.get(state)


def _tiles(bundle: Mapping) -> list[dict]:
    states: dict[str, dict[str, int]] = {"claim": {}, "assumption": {}}
    for it in bundle["items"]:
        if it["kind"] in states:
            s = it["rollup"]["state"]
            states[it["kind"]][s] = states[it["kind"]].get(s, 0) + 1
    c, a = states["claim"], states["assumption"]
    n = lambda d, k: d.get(k, 0)             # noqa: E731
    bad = n(c, "discrepancy")
    err = n(c, "error")
    tiles = [
        {"label": "claims confirmed", "value": n(c, "confirmed"), "status": "done" if n(c, "confirmed") else None},
        {"label": "claims partly confirmed", "value": n(c, "partly"), "status": "pending" if n(c, "partly") else None},
        {"label": "claims inconclusive", "value": n(c, "inconclusive"),
         "status": "pending" if n(c, "inconclusive") else None},
        {"label": "claims not run", "value": n(c, "not_run"), "status": None},
        {"label": "discrepancies", "value": bad, "status": "attention" if bad else "done"},
        {"label": "claims with errors", "value": err, "status": "attention" if err else "done"},
        {"label": "assumptions needing attention", "value": n(a, "attention"),
         "status": "attention" if n(a, "attention") else "done"},
        {"label": "results", "value": bundle["summary"]["records"]["total"], "status": None},
        {"label": "profile", "value": ", ".join(bundle["run"]["profiles"]) or "no results yet", "status": None},
    ]
    return [{k: v for k, v in t.items() if v is not None} for t in tiles]


def _flagged_scenarios(model: Model) -> set:
    """The scenarios with a result that needs attention (the lists of `_attention_table`)."""
    att = model.attention()
    return {e["scenario"] for key in ATTENTION_LISTS for e in att[key]}


def _verdict_table(model: Model) -> dict:
    flagged = _flagged_scenarios(model)
    by: dict[Any, dict[str, int]] = {}
    for r in model.records:
        d = by.setdefault(r.get("scenario"), {})
        v = str(r.get("verdict"))
        d[v] = d.get(v, 0) + 1
    names = [s for s in model.scenario_order]
    names += sorted(s for s in by if s is not None and s not in names)
    if None in by:
        names.append(None)
    rows = []
    for s in names:
        d = by.get(s, {})
        cell: dict | str = "(no scenario)" if s is None else model.scenario_text(s)
        if s in flagged:
            cell = {"text": cell, "status": "attention"}
        rows.append([cell] + [d.get(v, 0) for v in VERDICT_COLUMNS] + [sum(d.values())])
    return {"title": "Results by scenario", "columns": ["scenario", *VERDICT_COLUMNS, "total"], "rows": rows}


def _state_table(bundle: Mapping) -> dict:
    order: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for it in bundle["items"]:
        if it["kind"] not in ("claim", "assumption"):
            continue
        s = it["rollup"]["state"]
        if s not in order:
            order.append(s)
        counts.setdefault(s, {"claim": 0, "assumption": 0})[it["kind"]] += 1
    rows = []
    for s in order:
        st = _claim_status(s)
        cell: dict | str = {"text": s, "status": st} if st else s
        rows.append([cell, counts[s]["claim"], counts[s]["assumption"]])
    return {"title": "Items by state", "columns": ["state", "claims", "assumptions"], "rows": rows}


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MESSAGE_CHARS else text[:MESSAGE_CHARS - 3].rstrip() + "..."


def _attention_table(model: Model, report_href: str | None) -> dict | None:
    att = model.attention()
    merged: dict[tuple, dict] = {}
    for key, why in ATTENTION_LISTS.items():
        for e in att[key]:
            k = (e["type"], e["id"], e["check"], e["method"], e["scenario"], e["verdict"])
            m = merged.setdefault(k, {"entry": e, "why": []})
            m["why"].append(why)
    rows = []
    for k, m in merged.items():
        e = m["entry"]
        item = f"{e['type']} {e['id']}"
        cell: dict | str = item
        if report_href and e.get("anchor"):
            cell = {"text": item, "href": _join(report_href, "index.html") + "#" + e["anchor"], "status": "attention"}
        else:
            cell = {"text": item, "status": "attention"}
        rows.append([cell, str(e["check"]), str(e["method"]), model.scenario_text(e["scenario"]) if e["scenario"] else "",
                     str(e["verdict"]),
                     ", ".join(m["why"]) + (": " + _short(e["message"]) if e.get("message") else "")])
    if not rows:
        return None
    total = len(rows)
    title = f"Needs attention ({total})" if total <= ATTENTION_ROWS else \
        f"Needs attention ({total}; the first {ATTENTION_ROWS} are listed)"
    return {"title": title, "columns": ["item", "check", "method", "scenario", "verdict", "why"],
            "rows": rows[:ATTENTION_ROWS]}


def _need_table(model: Model, report_href: str | None) -> dict | None:
    cand = [e for e in model.attention()["inconclusive"] if isinstance(e.get("replicates_needed"), (int, float))]
    if not cand:
        return None
    cand.sort(key=lambda e: (-e["replicates_needed"], e["id"], str(e["scenario"])))
    rows = []
    for e in cand[:NEED_ROWS]:
        item = f"{e['type']} {e['id']}"
        cell: dict | str = item
        if report_href and e.get("anchor"):
            cell = {"text": item, "href": _join(report_href, "index.html") + "#" + e["anchor"]}
        have = e.get("replicates")
        rows.append([cell, model.scenario_text(e["scenario"]) if e["scenario"] else "",
                     have if isinstance(have, (int, float)) else str(have or ""),
                     e["replicates_needed"]])
    return {"title": f"Inconclusive results needing the most replicates ({len(cand)} in all)",
            "columns": ["item", "scenario", "replicates", "needed"], "rows": rows}


def build_panel(plan: dict, records: list[dict], *, report_href: str | None = None,
                reader_href: str | None = None, updated_at: str | None = None,
                title: str = "Verification") -> dict:
    """The verification panel (``simmgr.panel/1``) of a compiled plan and its result records.

    The same inputs and ``updated_at`` give the same panel.
    """
    model = Model(plan, records)
    bundle = build_bundle(model)
    if updated_at is None:
        updated_at = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    plan_digest = bundle["run"]["plan_digest"]
    profiles = ", ".join(bundle["run"]["profiles"])
    source = (f"popstatgensim check panel, plan {str(plan_digest)[:8]}"
              + (f", profile {profiles}" if profiles else "") + f", {len(records)} results")
    tables = [_verdict_table(model), _state_table(bundle)]
    for t in (_attention_table(model, report_href), _need_table(model, report_href)):
        if t is not None:
            tables.append(t)
    links = []
    if report_href:
        links.append({"label": "Verification report", "href": _join(report_href, "index.html")})
        links.append({"label": "Reader bundle (reader.json)", "href": _join(report_href, "reader.json")})
    if reader_href:
        links.append({"label": "Web reader", "href": reader_href})
    panel = {"schema": PANEL_SCHEMA, "title": title, "updated_at": updated_at, "source": source,
             "tiles": _tiles(bundle), "tables": tables, "links": links}
    return json.loads(json.dumps(panel, allow_nan=False))      # plain JSON, or fail here
