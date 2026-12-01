"""A minimal driver of simmgr's tool protocol: plan a study, run its nodes in order, reload them.

It does what simmgr does for one study and no more (no registry, claims, Slurm or packing): node
identities as in integration design section 2.4 (sha256 of the canonical JSON of ``{kind,
schema, behavior, spec, inputs}``, first 16 digits as the id), a build directory renamed to
``artifact/`` when ``run`` returns, and ``ctx.load`` through a cache of loaded parents. It
imports nothing from simmgr; the cross-test against the real identity code is in
``tests/integration/test_simmgr_tool.py``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def node_digest(kind, schema, behavior, spec, inputs) -> str:
    payload = {"kind": kind, "schema": schema, "behavior": behavior, "spec": spec, "inputs": inputs}
    return hashlib.sha256(canonical(payload).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Artifact:
    node_id: str
    kind: str
    path: Path
    summary: dict = field(default_factory=dict)


@dataclass
class Ctx:
    node_id: str
    kind: str
    events: list
    load: Any

    def event(self, name, /, **fields):
        self.events.append((name, fields))


@dataclass
class Planned:
    local: str
    id: str
    kind: str
    spec: dict
    inputs: dict            # input name -> parent node id


def plan_nodes(tool, study) -> list[Planned]:
    """The study's nodes, parents first, with their identities."""
    kinds = tool.kinds()
    requests = {r["local_name"]: r for r in tool.plan(study)}
    ids: dict[str, str] = {}
    out: list[Planned] = []

    def visit(name):
        if name in ids:
            return ids[name]
        r = requests[name]
        parents = {k: visit(v) for k, v in sorted(r.get("inputs", {}).items())}
        info = kinds[r["kind"]]
        nid = node_digest(r["kind"], info["schema"], info["behavior"], r["spec"], parents)[:16]
        ids[name] = nid
        if all(p.id != nid for p in out):
            out.append(Planned(name, nid, r["kind"], r["spec"], parents))
        return nid

    for name in requests:
        visit(name)
    return out


class Driver:
    """Runs planned nodes into ``root/nodes/<id>/artifact`` and keeps what it did."""

    def __init__(self, tool, root: Path):
        self.tool, self.root = tool, Path(root)
        self.events: dict[str, list] = {}
        self.kind_of: dict[str, str] = {}
        self.summary: dict[str, dict] = {}
        self._cache: dict[str, Any] = {}
        self.ran: list[str] = []

    def artifact(self, nid: str) -> Artifact:
        return Artifact(nid, self.kind_of[nid], self.root / "nodes" / nid / "artifact",
                        self.summary.get(nid, {}))

    def load(self, art: Artifact):
        if art.node_id not in self._cache:
            self._cache[art.node_id] = self.tool.load(art.kind, art)
        return self._cache[art.node_id]

    def run(self, study) -> dict[str, str]:
        """Run the study's nodes (those without a complete artifact); returns local name -> id."""
        by_local = {}
        for p in plan_nodes(self.tool, study):
            by_local[p.local] = p.id
            self.kind_of[p.id] = p.kind
            final = self.root / "nodes" / p.id / "artifact"
            if final.exists():
                continue
            work = self.root / "nodes" / p.id / "work"
            work.mkdir(parents=True)
            ev: list = []
            ctx = Ctx(p.id, p.kind, ev, self.load)
            inputs = {k: self.artifact(v) for k, v in p.inputs.items()}
            summary = self.tool.run(p.kind, p.spec, inputs, work, ctx)
            work.rename(final)
            self.events[p.id] = ev
            self.summary[p.id] = summary or {}
            self.ran.append(p.id)
        for p in plan_nodes(self.tool, study):          # local names of nodes already built
            by_local.setdefault(p.local, p.id)
        return by_local
