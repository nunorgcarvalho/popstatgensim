"""Executors: complete study specs in, measurement records out (integration design, section 4.1).

An executor is anything with ``run(studies) -> RunResult``: it never judges, and the engine
never simulates. The result has ``.records`` (the `Measurement` records) and ``.errors`` (a
`MeasurementError` for every request it could not serve); it is not changed afterwards, so one
executor can run any number of times. Every record carries ``provenance["study"]``, the full
sha256 of the canonical complete study spec it came from (`study.digest`, the content address
simmgr also uses), so the engine can tell which study, and through the requirements which
scenarios, replicates and sweep values, a record belongs to. In a file an error is a JSON line
(``psgs.measurement_error/1``) beside the records. For each request of a study the engine finds
a record (it judges), an error (the check is an ``error`` with its message) or neither (the
check is ``not_run``).

`LocalExecutor` runs studies in this process (``jobs=1``) or in a process pool (``jobs > 1``):
this is psgs standing alone. It runs the same node graph simmgr runs (`integration.local`,
`integration.simmgr`) and keeps finished nodes in memory by identity, so studies that share a
population simulate it once: a ``draws.traits`` study costs an effect redraw on the stored
genomes, a ``draws.founders`` study a founder-allele redraw on the stored transmissions, a
``draws.cohort`` study a cohort. With a pool, studies that share a node run in one process,
and each worker process gets an equal share of this process's threads (`core.threads`; at
least one), so ``jobs`` workers do not each use the whole allocation. One request that cannot be served (a missing variable, data the population did not keep) does
not cost the others: it is listed in ``errors`` and the engine reports the checks that needed it
as ``error`` with that message. A study whose population cannot be built lists every one of its
requests there. `run_one` is the one-study reference: it simulates the study whole with
`study.run_study`, and the tests hold the graph to its values.

`SimmgrExecutor` is two-phase and file based and does not import simmgr: `SimmgrExecutor.sheet`
turns a requirements file (``psgs.requirements/1``) into a simmgr sheet with one set per study,
named by the study's digest (so simmgr's ``collection_path`` of a result row is the digest, and
the roles stay in the requirements file and in each set's description); simmgr runs the sheet
(`integration.simmgr`); ``simmgr export-results`` writes ``results.jsonl``, which
`SimmgrExecutor.read` turns into a `RunResult` of measurement records and
``psgs.measurement_error/1`` lines, each carrying its study's digest. `result_row` writes a
record as such a row (``simmgr.result/1``) and `unwrap_result_row` reads one, so the same file
format serves a local run and a simmgr run, and ``check judge`` takes either.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .core.records import (MEASUREMENT_ERROR_SCHEMA, MEASUREMENT_SCHEMA, Measurement,
                           MeasurementError)

__all__ = ["Executor", "LocalExecutor", "RunResult", "SimmgrExecutor", "SimmgrExecutorError",
           "expand_result_row", "result_row", "run_one", "unwrap_result_row"]


@dataclass(frozen=True)
class RunResult:
    """What an executor returns: the measurement records and the requests it could not serve."""

    records: list[Measurement] = field(default_factory=list)
    errors: list[MeasurementError] = field(default_factory=list)


class Executor(Protocol):
    """What the engine needs from an executor."""

    def run(self, studies: Sequence[Mapping[str, Any]]) -> RunResult: ...


def _tool() -> str:
    from .. import __version__

    return f"popstatgensim {__version__}"


def run_one(study: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one study and evaluate its measurements: ``(records as dicts, errors)``.

    Plain data in and out, so it can run in a worker process."""

    from .. import quantities
    from ..quantities.estimators import attach_records
    from ..study import complete, digest, run_study

    spec = complete(study)
    sid = digest(spec)
    requests = list(spec.get("measurements") or [])
    try:
        result = run_study(spec, measure=False)
    except Exception as e:  # noqa: BLE001 - reported per request, never swallowed
        msg = f"the study could not be run: {type(e).__name__}: {e}"
        return [], [{"study": sid, "id": r.get("id"), "error": msg} for r in requests]
    pop = result.population
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    contexts: dict[Any, Any] = {}
    for req in requests:
        cohort_name = (req.get("on") or {}).get("cohort")
        try:
            # no named cohort: no cohort at all, so a request with no `on.generation` is measured
            # at the latest generation (design 3.5)
            cohort = None if cohort_name is None else result.cohorts[cohort_name]
            if cohort_name not in contexts:
                contexts[cohort_name] = quantities.QuantityContext(pop, cohort)
                attach_records(contexts[cohort_name], result.records)   # the study's `records:`
            ms = quantities.evaluate(pop, cohort, [req], context=contexts[cohort_name])
        except Exception as e:  # noqa: BLE001
            errors.append({"study": sid, "id": req.get("id"), "error": f"{type(e).__name__}: {e}"})
            continue
        for m in ms:                       # an estimator gives one record per estimate
            m.provenance = {**m.provenance, "study": sid, "tool": _tool(), "code": _code()}
            records.append(m.to_dict())
    return records, errors


def _code() -> str:
    from .codeversion import code_version

    return code_version()


def _limit_threads(n: int) -> None:
    """Pool-worker initializer: this process's share ``n`` of the threads. Numba's count is what
    every ``n_threads=None`` resolves to (`core.threads`), so it caps Falconer's kernels and BLAS
    in the worker as well as the Numba kernels; the process-wide BLAS limit caps plain numpy."""
    import numba

    numba.set_num_threads(max(1, min(int(n), numba.config.NUMBA_NUM_THREADS)))
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(limits=max(1, int(n)))


def _run_group(studies: list[dict]):
    """Run studies that share nodes in one `NodeRunner` (in a worker process): plain data in and
    out, with the runner's statistics. Every record names the code this process ran
    (``provenance["code"]``, `codeversion.code_version`)."""
    from ..integration.local import NodeRunner

    code = _code()
    runner = NodeRunner()
    out = runner.run(studies)
    for recs, _ in out:
        for r in recs:
            r["provenance"] = {**(r.get("provenance") or {}), "code": code}
    return out, runner.stats


def _add_stats(total: dict, one: Mapping[str, Any]) -> None:
    for k, v in one.items():
        if isinstance(v, dict):
            sub = total.setdefault(k, {})
            for kk, vv in v.items():
                sub[kk] = sub.get(kk, 0) + vv
        elif k == "peak_held":
            total[k] = max(total.get(k, 0), v)
        else:
            total[k] = total.get(k, 0) + v


class LocalExecutor:
    """Run complete study specs in this process or a process pool (see the module notes).

    ``stats`` after a run counts what was built: ``built`` (nodes per kind), ``redraws``
    (population nodes made by a founder redraw), ``shared`` (nodes more than one study asked
    for) and ``peak_held`` (most node objects in memory at once)."""

    def __init__(self, jobs: int = 1) -> None:
        if jobs < 1:
            raise ValueError("jobs must be >= 1")
        self.jobs = int(jobs)
        self.stats: dict[str, Any] = {}

    def run(self, studies: Sequence[Mapping[str, Any]]) -> RunResult:
        from ..integration.local import components

        studies = [dict(s) for s in studies]
        groups = components(studies) if self.jobs > 1 and len(studies) > 1 else [list(range(len(studies)))]
        self.stats = {}
        outs: list[Any] = [None] * len(studies)
        if len(groups) <= 1:
            results = [_run_group([studies[i] for i in g]) for g in groups]
        else:
            import multiprocessing

            from ..core.threads import default_threads

            # spawn, not fork: a fork of a process that already ran threaded numerics can die
            ctx = multiprocessing.get_context("spawn")
            workers = min(self.jobs, len(groups))
            # each worker gets its share of this process's threads, not all of them each
            share = max(1, default_threads() // workers)
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                     initializer=_limit_threads, initargs=(share,)) as pool:
                results = list(pool.map(_run_group, [[studies[i] for i in g] for g in groups]))
        for g, (got, stats) in zip(groups, results):
            _add_stats(self.stats, stats)
            for i, o in zip(g, got):
                outs[i] = o
        records: list[Measurement] = []
        errors: list[MeasurementError] = []
        for recs, errs in outs:
            records.extend(Measurement.from_dict(r) for r in recs)
            errors.extend(MeasurementError(**e) for e in errs)
        return RunResult(records, errors)


# -- simmgr: sheets out, result rows in ------------------------------------------------------------

RESULT_SCHEMA = "simmgr.result/1"
# in the order a set overrides them: simmgr completes the partial study after each override, so the
# redraw is set before the draws that need it (``draws.founders`` without ``redraw: [founders]``
# is refused) and the cohorts before the records on them
_STUDY_KEYS = ("population", "redraw", "draws", "cohorts", "records", "measurements")
# ``exports`` is optional in a complete spec (absent when empty). ``redraw_traits`` is derived by
# `complete` from ``redraw`` and the traits, so a set need not carry it: completing the set's
# overrides gives it back.
_OPTIONAL_KEYS = ("exports",)


class SimmgrExecutorError(ValueError):
    """The requirements cannot become a sheet, or results cannot be read."""


def result_row(record: Mapping[str, Any], *, study: str, node: str | None = None,
               node_kind: str = "measure", collection_path: str | None = None,
               sheet_id: str | None = None, axes: Mapping | None = None,
               replicates: Mapping | None = None, study_nodes: Mapping | None = None,
               parents: Mapping | None = None, artifact: str | None = None,
               status: str = "succeeded") -> dict[str, Any]:
    """A measurement record (or ``psgs.measurement_error/1`` line) as a row of simmgr's
    ``results.jsonl`` (``simmgr.result/1``, simmgr ``docs/results.md``): the record untouched under
    ``record``, joined with where it came from. ``study`` is the complete spec's digest, which is
    the ``collection_path`` the sheet written by `SimmgrExecutor.sheet` gives the study."""
    node_id = node if node is not None else (record.get("provenance") or {}).get("node")
    return {"schema": RESULT_SCHEMA, "sheet_id": sheet_id, "study_id": study[:16],
            "collection_path": study if collection_path is None else collection_path,
            "axes": dict(axes or {}), "replicates": dict(replicates or {}), "node_id": node_id,
            "node_kind": node_kind, "node_status": status,
            "local_names": [], "study_nodes": dict(study_nodes or {}),
            "parents": dict(parents or {}), "artifact": artifact, "record": dict(record)}


def unwrap_result_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The record of a ``simmgr.result/1`` row with its study digest filled in (a measurement's
    ``provenance["study"]``, an error's ``study``); a line that is not a row is returned as is.
    The study is the row's ``collection_path``."""
    if row.get("schema") != RESULT_SCHEMA:
        return dict(row)
    rec = dict(row["record"])
    study = row["collection_path"]
    if rec.get("schema") == MEASUREMENT_ERROR_SCHEMA:
        rec["study"] = study
        rec.pop("node", None)
    else:
        rec["provenance"] = {**(rec.get("provenance") or {}), "study": study,
                             **({"node": row["node_id"]} if row.get("node_id") else {})}
    return rec


NODE_ERROR_SCHEMA = "simmgr.node_error/1"


def expand_result_row(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The records a row of simmgr's ``results.jsonl`` stands for: `unwrap_result_row` of an
    ordinary row, and for an error row (``simmgr.node_error/1``: a node that failed or is blocked)
    one ``psgs.measurement_error/1`` line per measurement request the node carried, so the judge
    reports ``error`` for them and not ``not_run``. A node that carried no request (a population
    or a cohort) gives one line without a request id, saying what failed; the measurement nodes
    below it are blocked and have their own rows."""
    rec = row.get("record") if row.get("schema") == RESULT_SCHEMA else None
    if not isinstance(rec, Mapping) or rec.get("schema") != NODE_ERROR_SCHEMA:
        return [unwrap_result_row(row)]
    spec = rec.get("spec") or {}
    ids = [m.get("id") for m in spec.get("measurements") or ()]
    if isinstance(spec.get("measurement"), Mapping):
        ids.append(spec["measurement"].get("id"))
    unmet = ", ".join(f"{name} {p.get('status')}" for name, p in (rec.get("parents_not_succeeded") or {}).items())
    what = f"simmgr node {str(rec.get('node_id'))[:12]} ({rec.get('kind')}) {rec.get('status')}"
    if rec.get("reason"):
        what += f": {rec['reason']}"
    if unmet:
        what += f" (parents not succeeded: {unmet})"
    study = row["collection_path"]
    return [{"schema": MEASUREMENT_ERROR_SCHEMA, "study": study, "id": i, "error": what}
            for i in (ids or [None])]


def _roles_text(roles) -> str:
    out = []
    for r in roles or ():
        text = f"{r['scenario']} replicate {r['replicate']}"
        if r.get("sweep"):
            text += f" sweep {r['sweep'].get('check')}={r['sweep'].get('value')}"
        out.append(text)
    return "; ".join(out)


class SimmgrExecutor:
    """Two-phase executor: write a sheet, let simmgr run it, read the exported results.

    ``SimmgrExecutor(results)`` reads the file (or rows) simmgr exported;
    ``run(studies)`` then returns the records of those studies. Without results it raises,
    because simmgr has not run yet: use `sheet` or `write_sheet` first.
    """

    def __init__(self, results: Any = None) -> None:
        self.results = results

    # phase one: the sheet
    @staticmethod
    def sheet(requirements: Mapping[str, Any], *, name: str | None = None) -> dict[str, Any]:
        """The simmgr sheet (``simmgr.sheet/1``) of a requirements file: one set per study, named
        by its digest, overriding the study's four sections on the first study as base."""
        from ..study import complete, digest

        studies = list(requirements.get("studies") or ())
        if not studies:
            raise SimmgrExecutorError("the requirements have no studies")
        sets = []
        for s in studies:
            spec = complete(s["spec"])
            if s.get("digest") not in (None, digest(spec)):
                raise SimmgrExecutorError(f"study {s['digest']}: its spec completes to another "
                                          "digest; make the requirements again")
            if set(spec) - {"schema", "tool", "redraw_traits", *_STUDY_KEYS, *_OPTIONAL_KEYS}:
                raise SimmgrExecutorError("a study with fields beyond population, draws, redraw, "
                                          "cohorts, records, measurements and exports cannot be a "
                                          "set of a sheet")
            sets.append({"name": digest(spec), "description": _roles_text(s.get("roles")),
                         "override": {k: spec[k] for k in _STUDY_KEYS}, "_spec": spec})
        # simmgr overrides only paths the completed base has, so when any study has an optional
        # section the base is such a study and the other sets override it to empty
        base = next((st["_spec"] for st in sets if any(k in st["_spec"] for k in _OPTIONAL_KEYS)),
                    sets[0]["_spec"])
        for st in sets:
            for k in _OPTIONAL_KEYS:
                if k in base:
                    st["override"][k] = st["_spec"].get(k, [])
        for st in sets:
            del st["_spec"]
        plan = (requirements.get("plan") or "")[:12]
        return {"schema": "simmgr.sheet/1", "tool": "popstatgensim.integration.simmgr:tool",
                "name": name or f"psgs-check-{plan or 'plan'}-{requirements.get('profile', 'toy')}",
                "description": "popstatgensim check studies, one set per study digest",
                "base": base, "sets": sets}

    @classmethod
    def write_sheet(cls, requirements: Mapping[str, Any], path, **kw) -> Path:
        """Write `sheet` to ``path`` as JSON (which simmgr reads as it does YAML).

        The keys keep the order `sheet` built them in (not sorted): simmgr applies a set's
        overrides in file order, and ``redraw`` must come before ``draws`` or the completion
        refuses a founder redraw. The sheet id is a digest of the sheet's content, not of its
        text, so it does not depend on the order."""
        p = Path(path)
        p.write_text(json.dumps(cls.sheet(requirements, **kw), indent=1, ensure_ascii=False) + "\n",
                     encoding="utf-8")
        return p

    # phase two: the results
    @staticmethod
    def read(results: Any) -> RunResult:
        """A `RunResult` from simmgr's exported rows (a path to ``results.jsonl``, or a list of
        rows). A plain measurement or error line that already names its study is accepted too."""
        if isinstance(results, (str, os.PathLike)):
            rows = [json.loads(line) for line in Path(results).read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        else:
            rows = list(results)
        records: list[Measurement] = []
        errors: list[MeasurementError] = []
        for rec in (r for row in rows for r in expand_result_row(row)):
            if rec.get("schema") == MEASUREMENT_ERROR_SCHEMA:
                if not rec.get("study"):
                    raise SimmgrExecutorError("an error line names no study")
                errors.append(MeasurementError(rec["study"], rec.get("id"), rec["error"]))
            elif rec.get("schema") == MEASUREMENT_SCHEMA:
                if not (rec.get("provenance") or {}).get("study"):
                    raise SimmgrExecutorError(f"record {rec.get('id')!r} names no study")
                records.append(Measurement.from_dict(rec))
            else:
                raise SimmgrExecutorError(f"unknown record schema {rec.get('schema')!r}")
        return RunResult(records, errors)

    def run(self, studies: Sequence[Mapping[str, Any]]) -> RunResult:
        if self.results is None:
            raise SimmgrExecutorError("SimmgrExecutor is two-phase: write the sheet with "
                                      "`SimmgrExecutor.write_sheet`, run it with simmgr, and give "
                                      "the exported results to the executor")
        from ..study import complete, digest

        wanted = {digest(complete(s)) for s in studies}
        got = self.read(self.results)
        return RunResult([r for r in got.records if r.provenance["study"] in wanted],
                         [e for e in got.errors if e.study in wanted])
