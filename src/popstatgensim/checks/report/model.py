"""The content of a report as plain data: records matched to the plan's items in document order,
the counts, and the lists the top of the report names. The renderers (`page`, `markdown`) only
lay this out; nothing here is prose."""

from __future__ import annotations

from typing import Any

from ..core.digest import plan_digest  # noqa: F401  (re-exported)
from .loading import canonical

VERDICTS = ("holds", "by_construction", "violated", "inconclusive", "error", "not_run", "not_applicable")
METHODS = ("spec", "simulation", "pedigree", "self", "symbolic")
CHECKS = ("structural", "derived", "sensitivity")
STATUS_RANK = {"violated": 4, "error": 4, "inconclusive": 3, "holds": 1, "by_construction": 1}


def rank(value: Any, order: tuple[str, ...]) -> tuple[int, str]:
    """A sort key that puts known vocabulary in its stated order and anything else after it."""
    s = str(value)
    return (order.index(s) if s in order else len(order), s)


def slug(label: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in label).strip("-") or "x"


def is_flag(rec: dict, flag: str) -> bool:
    return flag in (rec.get("flags") or [])


def diagnosis_of(rec: dict) -> str | None:
    d = rec.get("diagnosis")
    return d if isinstance(d, str) else None


def status_of(records: list[dict]) -> str:
    """One status for an assumption in a scenario: the worst of its measured and structural
    verdicts, else ``unchecked``."""
    best, top = "unchecked", 0
    for r in records:
        v = r.get("verdict")
        if STATUS_RANK.get(v, 0) > top:
            best, top = v, STATUS_RANK[v]
    return "error" if best == "error" else best


class Model:
    """Everything a renderer needs."""

    def __init__(self, plan: dict, records: list[dict], skipped: dict[str, int] | None = None):
        self.plan = plan
        self.records = records
        self.skipped = dict(skipped or {})
        self.document = plan.get("document") or {}
        items = sorted(plan.get("items") or [], key=lambda it: (it.get("position") is None, it.get("position") or 0))
        self.items = items
        self._pos = {(it.get("kind"), it.get("label")): i for i, it in enumerate(items)}
        self.scenario_order = list((plan.get("scenarios") or {}).keys())
        self.by_item: dict[tuple[str, str], list[dict]] = {}
        for r in records:
            self.by_item.setdefault((r["subject"]["type"], r["subject"]["id"]), []).append(r)
        known = {(it.get("kind"), it.get("label")) for it in items}
        self.outside = sorted((k for k in self.by_item if k not in known), key=lambda k: (k[0], k[1]))
        self.item_ids = {}
        used: set[str] = set()
        for it in items:
            base = "item-" + slug(str(it.get("label")))
            sid, n = base, 1
            while sid in used:
                n += 1
                sid = f"{base}-{n}"
            used.add(sid)
            self.item_ids[(it.get("kind"), it.get("label"))] = sid
        for k in self.outside:
            self.item_ids[k] = "item-x-" + slug(f"{k[0]}-{k[1]}")

    # -- readable names -----------------------------------------------------------------------

    def scenario_title(self, name: Any) -> str | None:
        """The scenario's own ``title`` (``scenarios.yaml``), or None when it has none."""
        t = ((self.plan.get("scenarios") or {}).get(name) or {}).get("title")
        return t.strip() if isinstance(t, str) and t.strip() else None

    def scenario_text(self, name: Any) -> str:
        """``Title (id)`` for a scenario with a title, else its id; ``-`` for no scenario."""
        if name is None:
            return "-"
        t = self.scenario_title(name)
        return f"{t} ({name})" if t else str(name)

    def sweep_title(self, rec: dict) -> str | None:
        """The title of the sweep a sensitivity record ran (the ``title`` of its assumption's
        sensitivity block), or None."""
        sub = rec.get("subject") or {}
        for it in self.items:
            if it.get("kind") == sub.get("type") and it.get("label") == sub.get("id"):
                blocks = (it.get("checks") or {}).get("sensitivity")
                for b in (blocks if isinstance(blocks, list) else [blocks]):
                    t = b.get("title") if isinstance(b, dict) else None
                    if isinstance(t, str) and t.strip():
                        return t.strip()
        return None

    # -- grouping ----------------------------------------------------------------------------

    def records_of(self, kind: str, label: str) -> list[dict]:
        return self.by_item.get((kind, label), [])

    def scenarios_of(self, recs: list[dict]) -> list[str | None]:
        seen = {r.get("scenario") for r in recs}
        ordered = [s for s in self.scenario_order if s in seen]
        rest = sorted(s for s in seen if s is not None and s not in self.scenario_order)
        return ordered + rest + ([None] if None in seen else [])

    def sort_records(self, recs: list[dict]) -> list[dict]:
        return sorted(recs, key=lambda r: (rank(r.get("check"), CHECKS), rank(r.get("method"), METHODS),
                                           str((r.get("provenance") or {}).get("check", "")), canonical(r)))

    def status(self, assumption_id: str, scenario: str | None) -> str:
        recs = [r for r in self.records_of("assumption", assumption_id) if r.get("scenario") == scenario]
        return status_of(recs)

    def section_order(self) -> list[tuple[str, list[dict]]]:
        out: list[tuple[str, list[dict]]] = []
        for it in self.items:
            sec = str(it.get("section") or "")
            if not out or out[-1][0] != sec:
                out.append((sec, []))
            out[-1][1].append(it)
        return out

    # -- summary -----------------------------------------------------------------------------

    def counts(self) -> dict[str, Any]:
        by_verdict: dict[str, int] = {}
        by_method: dict[str, dict[str, int]] = {}
        by_check: dict[str, int] = {}
        for r in self.records:
            v, m = str(r.get("verdict")), str(r.get("method"))
            by_verdict[v] = by_verdict.get(v, 0) + 1
            by_method.setdefault(m, {})
            by_method[m][v] = by_method[m].get(v, 0) + 1
            c = str(r.get("check"))
            by_check[c] = by_check.get(c, 0) + 1
        return {
            "total": len(self.records),
            "by_verdict": {k: by_verdict[k] for k in sorted(by_verdict, key=lambda x: rank(x, VERDICTS))},
            "by_method": {m: {k: d[k] for k in sorted(d, key=lambda x: rank(x, VERDICTS))}
                          for m, d in sorted(by_method.items(), key=lambda kv: rank(kv[0], METHODS))},
            "by_check": {k: by_check[k] for k in sorted(by_check, key=lambda x: rank(x, CHECKS))},
        }

    def attention(self) -> dict[str, list[dict]]:
        """The results the top of the report names, each as a small dictionary of record fields."""
        lists: dict[str, list[dict]] = {"discrepancy": [], "unexpected_violation": [],
                                        "structural_measured_conflict": [], "vacuous": [],
                                        "inconclusive": [], "error": []}
        for r in sorted(self.records, key=self._doc_key):
            entry = {
                "type": r["subject"]["type"], "id": r["subject"]["id"], "check": r.get("check"),
                "method": r.get("method"), "relation": r.get("relation"), "scenario": r.get("scenario"),
                "verdict": r.get("verdict"),
                "replicates": r.get("replicates"), "replicates_needed": r.get("replicates_needed"),
                "message": next((m for m in (r.get("messages") or []) if isinstance(m, str)), None),
                "anchor": self.item_ids.get((r["subject"]["type"], r["subject"]["id"])),
            }
            if diagnosis_of(r) == "discrepancy":
                lists["discrepancy"].append(entry)
            if is_flag(r, "unexpected_violation"):
                lists["unexpected_violation"].append(entry)
            if is_flag(r, "structural_measured_conflict"):
                lists["structural_measured_conflict"].append(entry)
            if is_flag(r, "vacuous"):            # a check that cannot fail: listed apart (4.5)
                lists["vacuous"].append(entry)
            if r.get("verdict") == "inconclusive":
                lists["inconclusive"].append(entry)
            if r.get("verdict") == "error":
                lists["error"].append(entry)
        return lists

    def _doc_key(self, r: dict) -> tuple:
        i = self._pos.get((r["subject"]["type"], r["subject"]["id"]), len(self._pos))
        sc = r.get("scenario")
        si = self.scenario_order.index(sc) if sc in self.scenario_order else len(self.scenario_order)
        return (i, r["subject"]["id"], si, str(sc), rank(r.get("check"), CHECKS), rank(r.get("method"), METHODS),
                canonical(r))

    def provenance(self) -> dict[str, Any]:
        doc = self.document
        profiles = sorted({str(r["profile"]) for r in self.records if r.get("profile")})
        tools = sorted({str((r.get("provenance") or {}).get("tool")) for r in self.records
                        if (r.get("provenance") or {}).get("tool")})
        reps: dict[str, list[int]] = {}
        for r in self.records:
            if isinstance(r.get("replicates"), int) and r.get("scenario"):
                reps.setdefault(str(r["scenario"]), [])
                if r["replicates"] not in reps[str(r["scenario"])]:
                    reps[str(r["scenario"])].append(r["replicates"])
        seeds = []
        for name in self.scenario_order:
            sc = (self.plan.get("scenarios") or {})[name]
            for prof in profiles:
                spec = ((sc.get("profiles") or {}).get(prof) or {})
                seed = (spec.get("population") or {}).get("seed") if isinstance(spec, dict) else None
                if seed is not None:
                    seeds.append({"scenario": name, "profile": prof, "seed": seed})
        return {
            "tex": doc.get("tex"), "tex_digest": doc.get("digest"), "commit": doc.get("commit"),
            "plan_digest": plan_digest(self.plan), "plan_schema": self.plan.get("schema"),
            "tools": tools, "profiles": profiles,
            "record_schemas": sorted({str(r.get("schema")) for r in self.records}),
            "replicates": {k: sorted(v) for k, v in sorted(reps.items())},
            "seeds": seeds,
        }

    def scenario_sizes(self) -> list[dict[str, Any]]:
        """Per simulation scenario and profile of the records: its individuals (the founders'
        ``n``), sites, generations (founders included) and replicates, read from the plan.
        Exact scenarios (pedigrees, path models) have no sizes and are listed by kind."""
        from ...study.spec import n_generations
        from ..core.plan import Scenario

        profiles = sorted({str(r["profile"]) for r in self.records if r.get("profile")}) or ["toy"]
        out = []
        for name in self.scenario_order:
            sc = (self.plan.get("scenarios") or {})[name]
            kind = sc.get("kind", "simulation")
            if kind != "simulation":
                out.append({"scenario": name, "kind": kind, "profile": None})
                continue
            for prof in profiles:
                spec = (sc.get("profiles") or {}).get(prof)
                if not isinstance(spec, dict):
                    continue
                pop = spec.get("population") or {}
                row: dict[str, Any] = {"scenario": name, "kind": kind, "profile": prof,
                                       "individuals": (pop.get("founders") or {}).get("n"),
                                       "sites": (pop.get("genome") or {}).get("n_sites")}
                try:
                    row["generations"] = n_generations(pop)
                except (KeyError, TypeError, ValueError):
                    row["generations"] = None
                try:
                    row["replicates"] = Scenario.from_dict(name, sc).counts(prof)
                except (KeyError, TypeError, ValueError):
                    row["replicates"] = sc.get("replicates")
                out.append(row)
        return out

    def coverage(self) -> dict[str, Any]:
        cov = dict(self.document.get("coverage") or {})
        not_active = [{"kind": it.get("kind"), "label": it.get("label"), "status": it.get("status"),
                       "reason": it.get("reason")} for it in self.items if it.get("status") not in (None, "active")]
        return {"counts": {k: cov[k] for k in sorted(cov)}, "not_active": not_active,
                "sync": dict(self.document.get("sync") or {})}

    def conventions(self) -> dict[str, Any]:
        return {"conventions": {k: v for k, v in sorted((self.plan.get("conventions") or {}).items())},
                "tolerance": self.plan.get("tolerance") or {},
                "notes": self.document.get("notes") or {}}

    def summary(self) -> dict[str, Any]:
        return {"provenance": self.provenance(), "scenarios": self.scenario_sizes(),
                "coverage": self.coverage(), "counts": self.counts(),
                "attention": self.attention(), "conventions": self.conventions(),
                "skipped_lines": {k: v for k, v in sorted(self.skipped.items())}}
