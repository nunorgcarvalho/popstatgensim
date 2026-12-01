"""Run studies as the node graph simmgr runs, in memory (integration design, sections 4.1 and 6.1).

`NodeRunner` is the local executor's engine. It asks the tool (`integration.simmgr.tool`) for the
nodes of every study (`plan`), gives each node the identity simmgr gives it (sha256 of the canonical
JSON of ``{kind, schema, behavior, spec, inputs}``, first 16 digits), and builds each distinct node
once, however many studies need it. So local and simmgr execution are one code path: the
studies of a plan that share a population simulate it once, a ``draws.traits`` study costs a
``traits`` node (a redraw of effects on the stored genomes), a ``draws.founders`` study a
population node that redraws the founder alleles on the stored transmissions of the base
population (`Population.redraw_founders`), and a ``draws.cohort`` study a cohort node.

Memory. Finished nodes are kept in memory by identity, but only while a study still needs them:
the runner knows from the plans of all studies which nodes consume which, and drops a node's
object once every node that reads it has been built (a measure or estimate node keeps only its
small records). Studies are run grouped by population, so the peak is the objects of one
population lineage (the base population, the population of one founder draw, its traits, cohorts
and records) and not one per study. ``stats`` of a runner tells how many nodes of each kind were
built, how many nodes more than one study asked for, and the most objects held at once.

A node that fails does not cost unrelated nodes. A failure of a population, traits or cohort node
is a failure of the study (as `study.run_study` raising is), reported on every request of the
study; a failure of a records, measure or estimate node costs the requests that read it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

__all__ = ["Node", "NodeRunner", "components", "node_id", "plan_nodes"]

_STRUCTURAL = ("population", "traits", "cohort")
_ERROR_SCHEMA = "psgs.measurement_error/1"


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def node_id(kind: str, schema: str, behavior: int, spec: Mapping, inputs: Mapping) -> str:
    """The identity of a node, as simmgr computes it (its first 16 hex digits)."""
    payload = {"kind": kind, "schema": schema, "behavior": behavior, "spec": spec, "inputs": inputs}
    return hashlib.sha256(_canonical(payload).encode("ascii")).hexdigest()[:16]


@dataclass
class Node:
    """One node of a study's graph: its identity (``id``), the tool's local name, kind and spec,
    and the identities of its inputs by input name."""

    id: str
    local: str
    kind: str
    spec: dict
    inputs: dict[str, str]          # input name -> parent node id


@dataclass
class _Ctx:
    node_id: str
    load: Any
    memo: dict
    events: list = field(default_factory=list)

    def event(self, name, /, **fields):
        self.events.append((name, fields))


def plan_nodes(tool, spec) -> list[Node]:
    """The node graph of a complete study spec under ``tool`` (default:
    `integration.simmgr.tool`), parents first: a `Node` for each distinct node with the identity
    simmgr gives it, so two studies share a node exactly when they share its ``id``."""
    kinds = tool.kinds()
    requests = {r["local_name"]: r for r in tool.plan(spec)}
    ids: dict[str, str] = {}
    out: list[Node] = []

    def visit(name):
        if name in ids:
            return ids[name]
        r = requests[name]
        parents = {k: visit(v) for k, v in sorted(r.get("inputs", {}).items())}
        info = kinds[r["kind"]]
        nid = node_id(r["kind"], info["schema"], info["behavior"], r["spec"], parents)
        ids[name] = nid
        if all(n.id != nid for n in out):
            out.append(Node(nid, name, r["kind"], r["spec"], parents))
        return nid

    for name in requests:
        visit(name)
    return out


def _refuse_inert_draws(tool, spec, nodes) -> None:
    """A draw index that changes no node is an error, not a silent copy of draw 0 (it would
    count as an independent replicate and be none): for each level of ``draws`` that is not 0,
    the study planned with that index 0 must have other nodes."""
    from ..core.errors import SpecError

    for level, r in spec["draws"].items():
        if not r:
            continue
        base = plan_nodes(tool, {**spec, "draws": {**spec["draws"], level: 0}})
        if {n.id for n in base} == {n.id for n in nodes}:
            raise SpecError(f"draws.{level} = {r} has no effect: the study has the same nodes as "
                            f"with draws.{level} = 0 (nothing in it is drawn again at that level; "
                            "for traits, the traits stay in the population node, see "
                            "integration.split)")


class NodeRunner:
    """Run complete study specs through the node graph (see the module notes)."""

    def __init__(self, tool=None) -> None:
        from .simmgr import tool as default

        self.tool = tool or default
        self.stats: dict[str, Any] = {}

    def run(self, studies: Sequence[Mapping[str, Any]]) -> list[tuple[list[dict], list[dict]]]:
        """``(records, errors)`` as dicts for each study, in the order given (the same plain data
        as `checks.executors.run_one`)."""
        from ..study import complete, digest
        from .simmgr import _is_estimator

        specs = [complete(s) for s in studies]
        sids = [digest(s) for s in specs]
        plans: list[list[Node] | str] = []
        for spec in specs:
            try:
                nodes_of = plan_nodes(self.tool, spec)
                _refuse_inert_draws(self.tool, spec, nodes_of)
                plans.append(nodes_of)
            except Exception as e:  # noqa: BLE001 - reported per request
                plans.append(f"the study could not be run: {type(e).__name__}: {e}")
        nodes: dict[str, Node] = {}
        asked: dict[str, int] = {}
        for p in plans:
            if isinstance(p, str):
                continue
            for n in p:
                nodes.setdefault(n.id, n)
                asked[n.id] = asked.get(n.id, 0) + 1
        self._pending: dict[str, set[str]] = {i: set() for i in nodes}
        for n in nodes.values():
            for p in n.inputs.values():
                self._pending[p].add(n.id)
        self._cache: dict[str, Any] = {}
        self._memo: dict[tuple, Any] = {}
        self._rows: dict[str, list] = {}
        self._failed: dict[str, str] = {}
        self._done: set[str] = set()
        self.stats = {"built": {}, "shared": sum(1 for c in asked.values() if c > 1),
                      "redraws": 0, "peak_held": 0}

        def order(i):
            p = plans[i]
            return () if isinstance(p, str) else tuple(n.id for n in p if n.kind == "population")

        for i in sorted(range(len(specs)), key=order):
            if not isinstance(plans[i], str):
                for n in plans[i]:
                    self._ensure(n)

        out = []
        for spec, sid, p in zip(specs, sids, plans):
            requests = list(spec.get("measurements") or [])
            if isinstance(p, str):
                out.append(([], [{"study": sid, "id": r.get("id"), "error": p} for r in requests]))
                continue
            out.append(self._assemble(spec, sid, p, requests, _is_estimator))
        return out

    # -- building -------------------------------------------------------------------------------

    def _ensure(self, n: Node) -> None:
        if n.id in self._done:
            return
        self._done.add(n.id)
        bad = next((self._failed[p] for p in n.inputs.values() if p in self._failed), None)
        if bad is not None:
            self._failed[n.id] = bad
        else:
            try:
                ctx = _Ctx(n.id, self._cache.__getitem__, self._memo)
                obj, _ = self.tool.build(n.kind, n.spec, n.inputs, ctx)
            except Exception as e:  # noqa: BLE001
                self._failed[n.id] = f"{type(e).__name__}: {e}"
            else:
                st = self.stats["built"]
                st[n.kind] = st.get(n.kind, 0) + 1
                if n.kind == "population" and "base" in n.inputs:
                    self.stats["redraws"] += 1
                if n.kind in ("measure", "estimate"):
                    self._rows[n.id] = obj
                elif self._pending[n.id]:
                    self._cache[n.id] = obj
                self.stats["peak_held"] = max(self.stats["peak_held"],
                                              len(self._cache) + len(self._memo))
        for p in set(n.inputs.values()):                # release what no unbuilt node reads
            self._pending[p].discard(n.id)
            if not self._pending[p]:
                self._cache.pop(p, None)
                for k in [k for k in self._memo if p in k]:
                    del self._memo[k]

    # -- results --------------------------------------------------------------------------------

    def _assemble(self, spec, sid, plan, requests, is_estimator):
        by_local = {n.local: n for n in plan}
        for n in plan:
            if n.kind in _STRUCTURAL and n.id in self._failed:
                msg = self._failed[n.id]
                if n.kind == "cohort":      # the node does not know the cohort's name
                    msg = msg.replace("cohorts['cohort']", f"cohorts[{n.local.split(':', 1)[1]!r}]")
                msg = f"the study could not be run: {msg}"
                return [], [{"study": sid, "id": r.get("id"), "error": msg} for r in requests]
        records: list[dict] = []
        errors: list[dict] = []
        seen: set[str] = set()
        for r in requests:
            if is_estimator(r):
                n = by_local[f"estimate:{r['id']}"]
            else:
                target = (r.get("on") or {}).get("cohort")
                n = by_local[f"measure:{target if target is not None else '*'}"]
            if n.id in self._failed:
                errors.append({"study": sid, "id": r.get("id"), "error": self._failed[n.id]})
                continue
            if n.id in seen:
                continue
            seen.add(n.id)
            for row in self._rows[n.id]:
                if row.get("schema") == _ERROR_SCHEMA:
                    errors.append({"study": sid, "id": row.get("id"), "error": row["error"]})
                else:
                    records.append({**row, "provenance": {**(row.get("provenance") or {}),
                                                          "study": sid}})
        return records, errors


def components(studies: Sequence[Mapping[str, Any]], tool=None) -> list[list[int]]:
    """Indices of the studies grouped so that studies sharing any node are in one group: groups
    can run in separate processes without building a shared node twice."""
    from ..study import complete
    from .simmgr import tool as default

    tool = tool or default
    parent: dict[Any, Any] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, s in enumerate(studies):
        find(("study", i))
        try:
            ids = [n.id for n in plan_nodes(tool, complete(s))]
        except Exception:  # noqa: BLE001 - the runner reports it
            continue
        for nid in ids:
            parent[find(("study", i))] = find(nid)
    groups: dict[Any, list[int]] = {}
    for i in range(len(studies)):
        groups.setdefault(find(("study", i)), []).append(i)
    return list(groups.values())
