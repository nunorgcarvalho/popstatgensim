"""popstatgensim as a simmgr tool (integration design, sections 6.1 to 6.3).

simmgr knows a tool only through a small protocol and matches it structurally, so this module
does not import simmgr: it exposes the object ``tool`` (named in a sheet as
``popstatgensim.integration.simmgr:tool``) with ``kinds``, ``complete``, ``plan``, ``run``,
``load`` and ``features``. Everything it exchanges is plain JSON (specs) or files (artifacts).

The seven node kinds
--------------------
==============  ===========================  =====================  =======================================
kind            node spec                    inputs                 artifact (written by ``run``)
==============  ===========================  =====================  =======================================
``population``  the population spec, the     none                   ``population/``: `Population.save`
                traits that drive mating
                only
``traits``      the added traits (draw keys  population             ``values.npz``, ``architecture.npz``,
                included)                                           ``manifest.json``
``cohort``      one cohort's steps and       population; source     ``idx.npy``: global member indices
                ``seed_key``                 cohort if derived
``records``     one record: kind, arguments  population, cohort,    ``record.npz`` (or ``r0.npz``, ...),
                                             [traits]               ``manifest.json``
``measure``     light quantity requests on   population, [cohort],  ``records.jsonl``: measurement records
                one target                   [traits]               and ``psgs.measurement_error/1`` lines
``estimate``    one estimator request and    population, cohort,    ``records.jsonl`` as for ``measure``
                the records it names         [traits], records
``export``      bundle options               population, cohort,    ``bundle/``: `io.export_bundle`
                                             [traits]
==============  ===========================  =====================  =======================================

Every node below ``population`` has the population as a direct input (the protocol gives a
node only its direct parents), and every node that reads trait values has the ``traits`` node
when the study has one. Input names are ``population``, ``cohort``, ``source`` (the cohort a
derived cohort refines), ``traits`` and ``record:<name>``.

Sharing is content addressing, nothing declared: two studies with the same population spec
share the population node; studies that differ only in non-driving traits share it too, because
`integration.split.split_traits` moves those traits to the ``traits`` node (always when the study
says ``redraw: [traits]``, which `study.complete` also resolves the retention for; a sheet states
``redraw`` in its base, and a ``draws.traits`` index without it is refused). A cohort does not
depend on trait values (its members come from the population's streams), so it is shared
across different traits as well.

The study's optional ``exports`` section (a list of ``{cohort, traits, options}``) is turned by
`plan` into ``export`` nodes; the retention counts what they read, and the complete spec of a
study without it is unchanged.

The tool has a ``version`` (`source_version`): the package version and the git commit of the imported
source. simmgr records it in every completion marker and reports done nodes built by another one.

Artifacts never store absolute paths (simmgr builds them in a different directory from where
they end up). ``run`` returns a small summary that simmgr keeps in the completion marker.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..genome.store import genome_resolution
from ..study.canonical import canonical_json
from ..study.complete import BEHAVIOR, complete as complete_study
from ..study.spec import added_trait_is_random, ascertain_design, cohort_is_random, combine_draw

__all__ = ["KINDS", "PsgsTool", "tool", "TOOL_REF", "graft", "evaluate_requests"]

TOOL_REF = "popstatgensim.integration.simmgr:tool"

#: node kind -> (schema, cost, packing, replicate_path). The behavior version is
#: `study.complete.BEHAVIOR`. The replicate path of each level is one path of the study spec:
#: the population's seed replicate, and the study's ``draws`` for the two levels below it. The
#: sheet's ``project_seed_path`` is ``population.seed.project`` (a sheet field, not a kind's). The record, estimate
#: and population kinds are heavy and run one node per job; ``export`` is medium.
KINDS: dict[str, tuple[str, str, str, str | None]] = {
    "population": ("psgs.population/1", "heavy", "one_per_job", "population.seed.replicate"),
    "traits": ("psgs.traits/1", "light", "group", "draws.traits"),
    "cohort": ("psgs.cohort/1", "light", "group", "draws.cohort"),
    "records": ("psgs.records/1", "heavy", "one_per_job", None),
    "measure": ("psgs.measure/1", "light", "group", None),
    "estimate": ("psgs.estimate/1", "heavy", "one_per_job", None),
    "export": ("psgs.export/1", "light", "group", None),
}


def _tool_name() -> str:
    from .. import __version__

    return f"popstatgensim {__version__}"


_SOURCE_VERSION: str | None = None


def source_version(source: str | Path | None = None) -> str:
    """The version of the code that builds artifacts: the package version, and when the imported
    source is a git checkout, ``+g<short commit>`` (``.dirty`` when tracked files differ from it).

    simmgr stores it in each completion marker (``tool_version``) and tells you about done nodes
    that another version built; an installed copy without git gives the package version alone.
    ``source`` is a directory inside the checkout (default: this package)."""
    import subprocess

    from .. import __version__

    here = Path(source) if source is not None else Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True,
                                 timeout=20, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    commit = git("rev-parse", "--short=10", "HEAD")
    if not top or not commit or not (Path(top) / "src" / "popstatgensim").is_dir():
        return str(__version__)  # not a checkout of this package (or git is missing)
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", ":/src")
    return f"{__version__}+g{commit}" + (".dirty" if dirty else "")


# -- artifact helpers ---------------------------------------------------------------------------

def _write_json(path: Path, obj: Any) -> None:
    path.write_text(canonical_json(obj) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _fork(pop):
    """A population that shares everything with ``pop`` except what adding a trait changes, so a
    node can add traits to a parent held read-only in simmgr's cache."""
    from ..traits.values import TraitValues

    new = copy.copy(pop)
    values = TraitValues(pop.individuals)
    values._cols = {t: dict(c) for t, c in pop.values._cols.items()}
    new.values = values
    arch = copy.copy(pop.architecture)
    arch.diagnostics = copy.deepcopy(pop.architecture.diagnostics)
    arch.frozen = copy.deepcopy(pop.architecture.frozen)
    arch._label_draws = copy.deepcopy(pop.architecture._label_draws)
    new.architecture = arch
    new.added_traits = list(pop.added_traits)
    new.log = list(pop.log[:-1]) + [copy.deepcopy(pop.log[-1])]
    return new


@dataclass
class TraitsData:
    """What a ``traits`` artifact holds, in memory: the added traits (specs), per-trait value
    columns ``{trait: {component or None: array}}``, the realized effects of their genetic
    components ``{"trait.component": (sites, effects)}`` and the draw index (``draws.traits``)
    the effects were drawn with."""

    added: list
    columns: dict
    effects: dict
    draw: int = 0


def _load_traits(path: Path) -> TraitsData:
    man = _read_json(path / "manifest.json")
    with np.load(path / "values.npz", allow_pickle=False) as f:
        columns = {t: {c["component"]: np.array(f[c["key"]]) for c in cols}
                   for t, cols in man["columns"].items()}
    with np.load(path / "architecture.npz", allow_pickle=False) as f:
        effects = {lab: (np.array(f[e["sites"]]), np.array(f[e["effects"]]))
                   for lab, e in man["effects"].items()}
    return TraitsData(man["added_traits"], columns, effects, int(man.get("draw", 0)))


#: Relative tolerance of the check that a traits artifact fits a population. The scale of a
#: component's effects comes from a dot product over the causal sites (calibration to ``var``),
#: and BLAS sums it in an order that depends on the CPU's kernel: the same draw made on two
#: kinds of node differs in the last bits. A population the artifact was not drawn on differs
#: in the frequencies, hence in the effects at order one.
EFFECT_RTOL = 1e-9


def _same_effects(sites, b, sites2, b2) -> bool:
    """The redrawn effects ``(sites, b)`` are the stored ones ``(sites2, b2)``: the same causal
    sites and effects equal up to `EFFECT_RTOL` of the largest (rounding, not a different draw)."""
    if not np.array_equal(sites, sites2) or np.shape(b) != np.shape(b2):
        return False
    b, b2 = np.asarray(b, dtype=np.float64), np.asarray(b2, dtype=np.float64)
    scale = float(np.max(np.abs(b2))) if b2.size else 0.0
    return bool(np.all(np.abs(b - b2) <= EFFECT_RTOL * scale))


def graft(pop, data: TraitsData):
    """The population ``pop`` with the traits of ``data`` added (a new object; ``pop`` is not
    changed). The effects are drawn again from the traits' own streams, checked against the
    stored ones (equal up to rounding, `EFFECT_RTOL`), and the stored effects and values are put
    in place: nothing is evaluated."""
    from ..study.spec import AddedTrait

    new = _fork(pop)
    n = new.individuals.n
    for a in data.added:
        at = AddedTrait.from_dict(a)
        new.architecture.add_trait(at.trait, tuple(at.correlations), map=new.map,
                                   founders=new.founders, streams=new.streams,
                                   prior_keys=new._prior_draw_keys(),
                                   draw_key=combine_draw(at.draw_key, data.draw))
        for lab in [lab for lab in new.architecture.genetic_labels
                    if lab.partition(".")[0] == at.trait.name]:
            sites, b = new.architecture.effects(lab)
            s2, b2 = data.effects[lab]
            if not _same_effects(sites, b, s2, b2):
                raise RuntimeError(f"the traits artifact does not belong to this population: "
                                   f"the effects of {lab!r} differ")
            # the stored effects are the ones the stored values were computed with: keep them
            # (they equal the redrawn ones up to the rounding of the machine that drew them)
            b_stored = np.array(b2, dtype=np.float64)
            b_stored.setflags(write=False)
            new.architecture._effects[lab] = (sites, b_stored)
            new.architecture._plan()
        for comp, col in data.columns[at.trait.name].items():
            if col.shape != (n,):
                raise RuntimeError("the traits artifact does not belong to this population: "
                                   "its values have another length")
            new.values.set_generation(at.trait.name, comp, slice(0, n), col)
        new.added_traits.append({**at.to_dict(), "draw_key": combine_draw(at.draw_key, data.draw)})
    return new


def _save_record(rec, out: Path, kind: str) -> dict:
    """Write a record built by `RecordStore` (one `GRM`, `SumStats`, ... a list of GRMs for
    ``rdr``, or a `GRMPartition`) into ``out``; returns the manifest."""
    if isinstance(rec, list):
        files = []
        for i, r in enumerate(rec):
            r.save(out / f"r{i}.npz")
            files.append(f"r{i}.npz")
        return {"kind": kind, "multi": "list", "files": files}
    if hasattr(rec, "grms"):
        files = []
        for i, r in enumerate(rec.grms):
            r.save(out / f"r{i}.npz")
            files.append(f"r{i}.npz")
        np.savez(out / "partition.npz", counts=rec.counts, denominators=rec.denominators,
                 codes=rec.codes, sites=rec.sites)
        return {"kind": kind, "multi": "partition", "files": files, "labels": list(rec.labels),
                "alpha": float(rec.alpha)}
    rec.save(out / "record.npz")
    return {"kind": kind, "multi": None, "files": ["record.npz"]}


def _load_record(path: Path):
    from ..cohort.records import load as load_record

    man = _read_json(path / "manifest.json")
    recs = [load_record(path / f) for f in man["files"]]
    if man["multi"] is None:
        return recs[0]
    if man["multi"] == "list":
        return recs
    from ..cohort.partition import GRMPartition

    with np.load(path / "partition.npz", allow_pickle=False) as f:
        return GRMPartition(grms=recs, labels=list(man["labels"]), counts=np.array(f["counts"]),
                            denominators=np.array(f["denominators"]), codes=np.array(f["codes"]),
                            sites=np.array(f["sites"]), alpha=man["alpha"])


def _write_records(path: Path, records: list, errors: list) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in [*records, *errors]:
            fh.write(canonical_json(r) + "\n")


def _read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()
            if line.strip()]


def evaluate_requests(pop, cohort, requests, store=None, *, node: str | None = None):
    """Evaluate measurement requests one at a time on one cohort, or on none (``cohort=None``: a
    request with no ``on.generation`` is measured at the latest generation; one failing request does not
    cost the others, as in `checks.executors.run_one`). Returns ``(records, errors)`` as dicts;
    a record's provenance names ``node`` and the tool, an error is a ``psgs.measurement_error/1``
    line without a study (the reader of the results knows the study)."""
    from .. import quantities
    from ..quantities.context import QuantityContext
    from ..quantities.estimators import attach_records

    records: list[dict] = []
    errors: list[dict] = []
    ctx = QuantityContext(pop, cohort)
    if store is not None:
        attach_records(ctx, store)
    for req in requests:
        try:
            ms = quantities.evaluate(pop, cohort, [req], context=ctx)
        except Exception as e:  # noqa: BLE001 - reported per request, never swallowed
            errors.append({"schema": "psgs.measurement_error/1", "id": req.get("id"),
                           "error": f"{type(e).__name__}: {e}", "node": node})
            continue
        for m in ms:
            m.provenance = {**m.provenance, "node": node, "tool": _tool_name()}
            records.append(m.to_dict())
    return records, errors


# -- the tool -----------------------------------------------------------------------------------

def _records_needing_traits(records: Mapping, moved: list[str]) -> set[str]:
    """Names of the records whose arguments may read a moved trait (conservative: the trait's
    name appears as a token, and always for a partition, whose classes may be trait-defined)."""
    if not moved:
        return set()
    pat = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, moved)) + r")(?![\w])")
    out = set()
    for name, r in records.items():
        if r["kind"] == "grm_partition" or pat.search(json.dumps(r.get("args") or {})):
            out.add(name)
    return out


def _estimator_records(m: Mapping, records: Mapping) -> list[str]:
    """The names of the study's records that an estimator measurement refers to."""
    from ..quantities.grammar import parse
    from ..quantities.registry import FUNCTIONS

    q = parse(m["quantity"])
    f = FUNCTIONS.get(q["stat"])
    if f is None or not f.rows:
        return []
    opts = {**{k: v for k, v in q.items() if k not in ("stat", "args")}, **(m.get("args") or {})}
    names = []
    for arg in f.records:
        v = opts.get(arg)
        for ref in (v if isinstance(v, (list, tuple)) else [] if v is None else [v]):
            if isinstance(ref, str) and ref in records and ref not in names:
                names.append(ref)
    return names


def _is_estimator(m: Mapping) -> bool:
    from ..quantities.grammar import parse
    from ..quantities.registry import FUNCTIONS

    f = FUNCTIONS.get(parse(m["quantity"])["stat"])
    return f is not None and bool(f.rows)


class PsgsTool:
    """The simmgr tool protocol for popstatgensim (see the module notes)."""

    name = "popstatgensim"

    @property
    def version(self) -> str:
        """Package version and git commit of the imported source (`source_version`), computed once."""
        global _SOURCE_VERSION
        if _SOURCE_VERSION is None:
            _SOURCE_VERSION = source_version()
        return _SOURCE_VERSION

    # -- protocol: kinds, complete, plan -----------------------------------------------------

    def kinds(self) -> dict[str, dict[str, Any]]:
        return {k: {"schema": schema, "behavior": BEHAVIOR[k], "cost": cost, "packing": packing,
                    "replicate_path": rep}
                for k, (schema, cost, packing, rep) in KINDS.items()}

    def complete(self, study: dict) -> dict:
        """`study.complete` (``exports`` is a section of the study spec)."""
        return complete_study(study)

    def plan(self, study: dict) -> list[dict[str, Any]]:
        from ..quantities.estimators import _normalize
        from .split import split_traits

        study = self.complete(study)
        split = split_traits(study["population"], redraw_traits="traits" in study["redraw"])
        reqs: list[dict[str, Any]] = []

        def add(local, kind, spec, **inputs):
            reqs.append({"local_name": local, "kind": kind, "spec": spec,
                         "inputs": {k: v for k, v in inputs.items() if v is not None}})

        pop_spec = split.population
        f = study["draws"]["founders"]
        if f:
            from ..study.run import _founder_key
            from .split import keeps_all_genotypes

            pop_spec = {**pop_spec, "founder_draw": _founder_key(study["population"], f)}
            if keeps_all_genotypes(pop_spec):
                # the redraw keeps the pedigree and every transmission of the base population
                add("pop:base", "population", split.population)
                add("pop", "population", pop_spec, base="pop:base")
            else:
                add("pop", "population", pop_spec)      # nothing to redraw from: simulate again
        else:
            add("pop", "population", pop_spec)
        traits = None
        if split.added:
            traits = "traits"
            tspec: dict[str, Any] = {"added_traits": split.added}
            if any(added_trait_is_random(a) for a in split.added):
                tspec["draw"] = study["draws"]["traits"]
            add("traits", "traits", tspec, population="pop")
        cohorts = study.get("cohorts") or {}
        records = {n: _normalize(r, f"records[{n!r}]") for n, r in (study.get("records") or {}).items()}
        moved = split.moved + [a["trait"]["name"] for a in split.added]
        needs_traits = _records_needing_traits(records, moved)
        measurements = [dict(m) for m in study.get("measurements") or ()]
        exports = study.get("exports") or []

        used: list[str] = []

        def need(name):
            c = cohorts[name]
            if c.get("from") is not None:
                need(c["from"])
            if name not in used:
                used.append(name)

        for r in records.values():
            need(r["on"]["cohort"])
        for m in measurements:
            if "cohort" in m["on"]:
                need(m["on"]["cohort"])
        for e in exports:
            need(e["cohort"])
        for name in used:
            c = cohorts[name]
            spec = {k: v for k, v in c.items() if k != "from"}
            # a profile's reference and provenance are not the node's identity: its design is
            spec["ascertain"] = ascertain_design(spec.get("ascertain"))
            if cohort_is_random(c):
                spec["draw"] = study["draws"]["cohort"]
            add(f"cohort:{name}", "cohort", spec, population="pop",
                source=None if c.get("from") is None else f"cohort:{c['from']}")
        for name, r in records.items():
            add(f"records:{name}", "records", {"kind": r["kind"], "args": r["args"]},
                population="pop", cohort=f"cohort:{r['on']['cohort']}",
                traits=traits if name in needs_traits else None)
        light: dict[str | None, list[dict]] = {}
        for m in measurements:
            if _is_estimator(m):
                refs = _estimator_records(m, records)
                inputs = {f"record:{n}": f"records:{n}" for n in refs}
                add(f"estimate:{m['id']}", "estimate",
                    {"measurement": m, "records": {n: {"kind": records[n]["kind"],
                                                       "args": records[n]["args"]} for n in refs}},
                    population="pop", cohort=f"cohort:{m['on']['cohort']}", traits=traits, **inputs)
            else:
                light.setdefault(m["on"].get("cohort"), []).append(m)
        for target, ms in light.items():
            add(f"measure:{target if target is not None else '*'}", "measure",
                {"measurements": ms}, population="pop", traits=traits,
                cohort=None if target is None else f"cohort:{target}")
        for i, e in enumerate(exports):
            add(f"export:{i}", "export", {"traits": e["traits"], "options": e["options"]},
                population="pop", cohort=f"cohort:{e['cohort']}", traits=traits)
        return reqs

    # -- protocol: run, load, features -------------------------------------------------------

    def run(self, kind: str, spec: dict, inputs: Mapping, out: Path, ctx) -> dict[str, Any]:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        obj, summary = self.build(kind, spec, inputs, ctx, out=out)
        getattr(self, f"_write_{kind}")(obj, spec, out)
        return summary

    def build(self, kind: str, spec: dict, inputs: Mapping, ctx,
              out: Path | None = None) -> tuple[Any, dict[str, Any]]:
        """The node's result in memory and its summary, without writing an artifact: what `load`
        would give for the artifact. ``inputs`` are whatever ``ctx.load`` takes. The local
        executor (`integration.local`) runs the graph through this. An ``export`` node writes its
        bundle into ``out`` (it has no in-memory form), so it needs one."""
        if kind == "export":
            return self._build_export(spec, inputs, ctx, out)
        return getattr(self, f"_build_{kind}")(spec, inputs, ctx)

    def load(self, kind: str, artifact) -> Any:
        """The artifact in memory: a `Population`, `TraitsData`, the member indices of a cohort,
        a record (or list of records), the record dicts of ``measure`` and ``estimate`` nodes,
        or the bundle manifest of an ``export`` node."""
        path = Path(artifact.path)
        if kind == "population":
            from ..simulation.population import Population

            return Population.load(path / "population", verify=False)
        if kind == "traits":
            return _load_traits(path)
        if kind == "cohort":
            return np.load(path / "idx.npy", allow_pickle=False)
        if kind == "records":
            return _load_record(path)
        if kind in ("measure", "estimate"):
            return _read_records(path)
        if kind == "export":
            return _read_json(path / "bundle" / "bundle.json")
        raise ValueError(f"unknown node kind {kind!r}")

    def features(self, kind: str, spec: dict, ) -> dict[str, float]:
        """Numbers for the resource model, read from the spec alone."""
        if kind == "population":
            from ..study.spec import n_generations

            f, g = spec.get("founders") or {}, spec.get("genome") or {}
            return {"n_founders": float(f.get("n") or 0), "n_sites": float(g.get("n_sites") or 0),
                    "n_generations": float(n_generations(spec)),
                    "n_traits": float(len((spec.get("traits") or {}).get("traits") or ()))}
        if kind == "traits":
            return {"n_added": float(len(spec["added_traits"]))}
        if kind == "cohort":
            return {"n": float(spec.get("n") or 0)}
        if kind == "records":
            return {"is_" + spec["kind"]: 1.0}
        if kind == "measure":
            return {"n_requests": float(len(spec["measurements"]))}
        if kind == "estimate":
            return {"n_requests": 1.0, "n_records": float(len(spec["records"]))}
        return {}

    # -- the node kinds ------------------------------------------------------------------------

    def _population(self, inputs, ctx):
        """The population of a node, with the traits node's traits added when it has one. A
        context with a ``memo`` dictionary (the local executor's) keeps the grafted population
        for the nodes that share the same two parents."""
        pop = ctx.load(inputs["population"])
        if "traits" not in inputs:
            return pop
        memo = getattr(ctx, "memo", None)
        if memo is None:
            return graft(pop, ctx.load(inputs["traits"]))
        key = (inputs["population"], inputs["traits"])
        if key not in memo:
            memo[key] = graft(pop, ctx.load(inputs["traits"]))
        return memo[key]

    def _build_population(self, spec, inputs, ctx):
        from ..simulation.population import Population

        if "base" in inputs:      # a founder draw: new alleles on the base population's transmissions
            pop = ctx.load(inputs["base"]).redraw_founders(int(spec["founder_draw"]))
        else:
            pop = Population.from_spec(spec)
        ctx.event("population_built", n_individuals=int(pop.individuals.n))
        return pop, {"n_individuals": int(pop.individuals.n), "n_generations": int(pop.n_generations),
                     "storage": pop.storage, "genome_resolution": genome_resolution(pop.genome),
                     "traits": list(pop.architecture.spec.trait_names)}

    def _write_population(self, pop, spec, out):
        pop.save(out / "population")

    def _build_traits(self, spec, inputs, ctx):
        from ..study.spec import AddedTrait

        pop = _fork(ctx.load(inputs["population"]))
        n_phases = len(pop.schedule)
        draw = int(spec.get("draw", 0))
        names: list[str] = []
        for a in spec["added_traits"]:
            at = AddedTrait.from_dict(a)
            if (at.after if at.after is not None else n_phases) != n_phases:
                raise ValueError("a traits node adds traits after the last phase only")
            pop.add_trait(at.trait.name, *at.trait.components, link=at.trait.link,
                          correlate=[(c.a, c.b, c.r) for c in at.correlations],
                          draw_key=combine_draw(at.draw_key, draw), warn_skipped=False)
            names.append(at.trait.name)
        n = pop.individuals.n
        columns = {t: {comp: np.array(col[:n]) for comp, col in pop.values._cols[t].items()}
                   for t in names}
        effects = {}
        for lab in pop.architecture.genetic_labels:
            if lab.partition(".")[0] in names:
                sites, b = pop.architecture.effects(lab)
                effects[lab] = (np.array(sites), np.array(b))
        ctx.event("traits_added", traits=names)
        return (TraitsData(spec["added_traits"], columns, effects, draw),
                {"traits": names, "n_individuals": int(n)})

    def _write_traits(self, data, spec, out):
        values: dict[str, np.ndarray] = {}
        columns: dict[str, list] = {}
        for t, cols in data.columns.items():
            columns[t] = []
            for comp, col in cols.items():
                key = f"v{len(values)}"
                values[key] = col
                columns[t].append({"component": comp, "key": key})
        effects: dict[str, np.ndarray] = {}
        manifest_effects: dict[str, dict] = {}
        for lab, (sites, b) in data.effects.items():
            manifest_effects[lab] = {"sites": f"s{len(manifest_effects)}",
                                     "effects": f"b{len(manifest_effects)}"}
            effects[manifest_effects[lab]["sites"]] = sites
            effects[manifest_effects[lab]["effects"]] = b
        np.savez(out / "values.npz", **values)
        np.savez(out / "architecture.npz", **effects)
        _write_json(out / "manifest.json", {"added_traits": spec["added_traits"], "draw": data.draw,
                                            "columns": columns, "effects": manifest_effects})

    def _build_cohort(self, spec, inputs, ctx):
        from ..study.run import _build
        from ..study.spec import CohortSpec

        pop = ctx.load(inputs["population"])
        parent = None if "source" not in inputs else pop.cohort(idx=ctx.load(inputs["source"]))
        spec = dict(spec)
        draw = int(spec.pop("draw", 0))
        cohort = _build(pop, "cohort", CohortSpec.from_dict(spec), parent, draw)
        return np.asarray(cohort.idx, dtype=np.int64), {"n": int(cohort.n)}

    def _write_cohort(self, idx, spec, out):
        np.save(out / "idx.npy", idx)

    def _build_records(self, spec, inputs, ctx):
        from ..quantities.estimators import RecordStore

        pop = self._population(inputs, ctx)
        cohort = pop.cohort(idx=ctx.load(inputs["cohort"]))
        store = RecordStore(pop, {"c": cohort}, {"r": {"kind": spec["kind"], "on": {"cohort": "c"},
                                                       "args": spec["args"]}})
        rec = store.get("r", cohort.idx)
        return rec, {"kind": spec["kind"], "n": int(cohort.n)}

    def _write_records(self, rec, spec, out):
        _write_json(out / "manifest.json", _save_record(rec, out, spec["kind"]))

    def _build_measure(self, spec, inputs, ctx):
        pop = self._population(inputs, ctx)
        # no cohort input: no cohort, so a request with no `on.generation` is measured at the
        # latest generation (design 3.5)
        cohort = pop.cohort(idx=ctx.load(inputs["cohort"])) if "cohort" in inputs else None
        records, errors = evaluate_requests(pop, cohort, spec["measurements"], node=ctx.node_id)
        return [*records, *errors], {"n_records": len(records), "n_errors": len(errors)}

    def _write_measure(self, rows, spec, out):
        _write_records(out / "records.jsonl", rows, [])

    def _build_estimate(self, spec, inputs, ctx):
        from ..quantities.estimators import RecordStore

        pop = self._population(inputs, ctx)
        m = spec["measurement"]
        cname = m["on"]["cohort"]
        cohort = pop.cohort(idx=ctx.load(inputs["cohort"]))
        store = RecordStore(pop, {cname: cohort},
                            {n: {**r, "on": {"cohort": cname}} for n, r in spec["records"].items()})
        for n in spec["records"]:
            store.put(n, cohort.idx, ctx.load(inputs[f"record:{n}"]))
        records, errors = evaluate_requests(pop, cohort, [m], store, node=ctx.node_id)
        return ([*records, *errors], {"n_records": len(records), "n_errors": len(errors),
                                      "records_built_here": sum(store.n_built.values())})

    _write_estimate = _write_measure

    def _build_export(self, spec, inputs, ctx, out):
        from ..io.bundle import export_bundle

        if out is None:
            raise ValueError("an export node writes a bundle: it needs a directory")

        pop = self._population(inputs, ctx)
        cohort = pop.cohort(idx=ctx.load(inputs["cohort"]))
        man = export_bundle(cohort, Path(out) / "bundle", spec["traits"], **spec["options"])
        return man, {"n": int(cohort.n), "files": len(man.get("files", ()))}

    def _write_export(self, man, spec, out):
        pass


tool = PsgsTool()
