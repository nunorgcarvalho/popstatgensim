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
this is psgs standing alone. It builds each population and its cohorts with `study.run_study`
and evaluates the requested quantities one at a time on a shared `QuantityContext` per cohort,
so one request that cannot be served (a missing variable, data the population did not keep)
does not cost the others: it is listed in ``errors`` and the engine reports the checks that
needed it as ``error`` with that message. A study whose population cannot be built lists every
one of its requests there.

`SimmgrExecutor` (task C7) is two-phase and file based: ``check plan`` writes the studies,
simmgr runs them, ``check judge`` reads the exported records back. It does not live here yet.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from .core.records import Measurement, MeasurementError

__all__ = ["Executor", "LocalExecutor", "RunResult", "run_one"]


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
    import numpy as np

    from .. import quantities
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
    census = pop.cohort(idx=np.arange(pop.individuals.n))
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    contexts: dict[Any, Any] = {}
    for req in requests:
        cohort_name = (req.get("on") or {}).get("cohort")
        try:
            cohort = census if cohort_name is None else result.cohorts[cohort_name]
            if cohort_name not in contexts:
                contexts[cohort_name] = quantities.QuantityContext(pop, cohort)
            m = quantities.evaluate(pop, cohort, [req], context=contexts[cohort_name])[0]
        except Exception as e:  # noqa: BLE001
            errors.append({"study": sid, "id": req.get("id"), "error": f"{type(e).__name__}: {e}"})
            continue
        m.provenance = {**m.provenance, "study": sid, "tool": _tool()}
        records.append(m.to_dict())
    return records, errors


class LocalExecutor:
    """Run complete study specs in this process or a process pool (see the module notes)."""

    def __init__(self, jobs: int = 1) -> None:
        if jobs < 1:
            raise ValueError("jobs must be >= 1")
        self.jobs = int(jobs)

    def run(self, studies: Sequence[Mapping[str, Any]]) -> RunResult:
        studies = [dict(s) for s in studies]
        if self.jobs == 1 or len(studies) <= 1:
            outs = [run_one(s) for s in studies]
        else:
            with ProcessPoolExecutor(max_workers=min(self.jobs, len(studies))) as pool:
                outs = list(pool.map(run_one, studies))
        records: list[Measurement] = []
        errors: list[MeasurementError] = []
        for recs, errs in outs:
            records.extend(Measurement.from_dict(r) for r in recs)
            errors.extend(MeasurementError(**e) for e in errs)
        return RunResult(records, errors)
