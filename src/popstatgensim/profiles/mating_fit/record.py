"""The saved result of a mating fit (schema ``psgs.mating_fit/1``), and what it rebuilds.

A record is JSON of aggregates only:

==================  ===============================================================================
``schema``          ``"psgs.mating_fit/1"``
``status``          ``done`` or ``running`` (a checkpoint)
``problem``         the whole `MatingFitProblem` (parametrization, inputs, populations with their
                    setups, targets and deviations, settings), so the fit can be rerun or resumed
``parameters``      the parameter vector at the best point: ``{name, kind, x, value, start_x}``
                    (``value``: the input in its own units, for shared inputs)
``inputs``          per population: every number of the parametrization at the best point, fitted
                    and fixed (``fitted``, ``fixed``), the deviations' coefficients
``targets``         per population and entry: target, tolerance, the fitted value at the fit's
                    seeds and size, its standardized residual, and the out-of-seed value (mean over
                    fresh seeds at the larger size, SD across seeds, standard error, standardized
                    residual, value by generation)
``final``           the out-of-seed evaluation, with every component of every quantity read at
                    every generation (``tables``)
``sensitivity``     per parameter: Jacobian column norm, approximate SE, interval, identified, the
                    targets it moves most (`fit.sensitivity`)
``cost``            best cost, initial cost, evaluations, the optimizer's message
``history``         cost of every evaluated point (Jacobian columns included), in order
``runs``            per call of `fit_mating`: start time, node (host, CPU model, Slurm job), workers,
                    simulations, wall time, seconds per simulation
``code``            psgs commit and whether the tree had changes
==================  ===============================================================================

`MatingFitRecord.model` gives the fitted `YearlyMating` of a population (deviations as
``overrides``), `MatingFitRecord.population` builds a population with it, and
`MatingFitRecord.population_spec` gives its population spec (`study.PopulationSpec`), which
`Population.from_spec` rebuilds and a population profile can carry.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
from typing import Any, Mapping

import numpy as np

__all__ = ["MATING_FIT_SCHEMA", "MatingFitRecord", "build_record", "node_info"]

MATING_FIT_SCHEMA = "psgs.mating_fit/1"


def node_info() -> dict:
    """Host, CPU model, Slurm job and BLAS kernels of this process (a fit never mixes them).

    The same seed can give different continuous birth years (`population.BirthYearModel`, whose
    solve uses BLAS) on different CPUs, because OpenBLAS picks its kernels by CPU (SkylakeX on
    the Xeon Platinum nodes, Haswell on the E5 nodes); ``OPENBLAS_CORETYPE=Haswell``, set before
    numpy is imported, makes them the same everywhere."""
    cpu = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        cpu = platform.processor() or None
    blas = None
    try:
        from threadpoolctl import threadpool_info

        blas = [{"library": d.get("internal_api"), "architecture": d.get("architecture")}
                for d in threadpool_info() if d.get("user_api") == "blas"] or None
    except Exception:       # noqa: BLE001 - threadpoolctl missing or failing
        pass
    return {"host": platform.node(), "cpu": cpu, "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "cores": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "blas": blas, "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE")}


def _code() -> dict:
    here = os.path.dirname(os.path.abspath(__file__))
    out = {"commit": None, "dirty": None}
    try:
        out["commit"] = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                                       text=True, timeout=10).stdout.strip() or None
        st = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "."],
                            capture_output=True, text=True, timeout=10).stdout
        out["dirty"] = bool(st.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else f
    return v


def build_record(problem, ev, sens, final, status, runs, info=None, xb=None) -> "MatingFitRecord":
    """The record of an `Evaluator`'s state (`fit.fit_mating`) at ``xb`` (default its best
    point)."""
    layout = ev.layout
    best = ev.best
    if xb is None:
        xb = np.asarray(best["x"]) if best is not None else layout.x0()
    xb = np.asarray(xb, dtype=float)
    x0 = layout.x0()
    params = []
    for q, v, s in zip(layout.params, xb, x0):
        row = {"name": q.name, "kind": q.kind, "x": float(v), "start_x": float(s)}
        if q.kind == "shared":
            row["value"] = problem._input_transform(q.input).value(v)
            row["start"] = problem._input_transform(q.input).value(s)
        params.append(row)
    inputs, targets = [], []
    for p, pop in enumerate(problem.populations):
        vals = problem.values(layout, xb, p)
        allv = problem.parametrization.with_values(vals).values()
        fitted_names = {i.name for i in problem.inputs}
        devs = [{"input": d.input, "rule": d.rule,
                 "coefficients": {f"{d.input}.{c}": float(xb[j]) for j, q in enumerate(layout.params)
                                  if q.kind == "deviation" and q.population == p
                                  and q.deviation == k for c in [d.coefficients()[q.coef]]}}
                for k, d in enumerate(pop.deviations)]
        inputs.append({"population": pop.name,
                       "fitted": {k: v for k, v in allv.items() if k in fitted_names},
                       "fixed": {k: v for k, v in allv.items() if k not in fitted_names},
                       "deviations": devs})
        try:
            fitted = ev.stats(xb, p)
        except Exception:        # noqa: BLE001 - a checkpoint before the first evaluation
            fitted = {}
        fin = final[p]["targets"] if final else {}
        for e in problem.evaluated_targets(p):
            row = {"population": pop.name, "id": e.id, "quantity": e.quantity,
                   "component": e.component, "kind": e.kind, "use": e.use, "cohort": e.cohort,
                   "generations": (None if e.cohort is not None
                                   else list(e.resolved_generations(pop.setup.generations,
                                                                    problem.settings.window))),
                   "target": e.value, "tolerance": e.tolerance, "source": e.source}
            if e.id in fitted:
                row["fitted"] = fitted[e.id]
                row["fitted_z"] = (fitted[e.id] - e.value) / e.tolerance
            if e.id in fin:
                f = fin[e.id]
                row.update(out_of_seed=f["mean"], out_of_seed_sd=f["sd_seeds"], out_of_seed_se=f["se"],
                           out_of_seed_z=(f["mean"] - e.value) / e.tolerance,
                           by_generation=f["by_generation"])
            targets.append(row)
    first = next((h for h in ev.history if h["what"] == "f"), None)
    cost_b = None
    if ev.cache:
        try:
            rb = ev.residuals_of(xb, [ev.stats(xb, p) for p in range(len(problem.populations))])
            cost_b = float(rb @ rb)
        except Exception:     # noqa: BLE001 - a checkpoint before the first evaluation
            cost_b = None
    doc = {
        "schema": MATING_FIT_SCHEMA, "status": status,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "problem": problem.to_dict(), "parameters": params, "inputs": inputs, "targets": targets,
        "final": final, "sensitivity": sens,
        "cost": {"best": cost_b,
                 "initial": None if first is None else first["cost"],
                 "evaluations": len(ev.history), "simulations": ev.n_sim, "optimizer": info},
        "history": [{"cost": h["cost"], "what": h["what"]} for h in ev.history],
        "runs": runs, "code": _code(),
    }
    return MatingFitRecord(_clean(doc))


class MatingFitRecord:
    """A saved fit (module notes)."""

    def __init__(self, doc: Mapping):
        doc = dict(doc)
        if doc.get("schema") != MATING_FIT_SCHEMA:
            raise ValueError(f"not a mating fit record (schema {doc.get('schema')!r})")
        self.doc = doc

    @classmethod
    def read(cls, path: str) -> "MatingFitRecord":
        with open(path) as f:
            return cls(json.load(f))

    def write(self, path: str) -> str:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.doc, f, indent=1)
        os.replace(tmp, path)
        return path

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.doc))

    @property
    def status(self) -> str:
        return self.doc["status"]

    def problem(self):
        from .problem import MatingFitProblem

        return MatingFitProblem.from_dict(self.doc["problem"])

    def start_values(self) -> dict[str, float]:
        """``{parameter name: value}`` to start (resume) from: inputs in their own units,
        offsets and deviation coefficients on the transformed scale."""
        out = {}
        for q in self.doc["parameters"]:
            out[q["name"]] = q["value"] if q["kind"] == "shared" else q["x"]
        return out

    def x(self) -> np.ndarray:
        return np.array([q["x"] for q in self.doc["parameters"]], dtype=float)

    def fitted(self, population: str | int = 0) -> dict[str, Any]:
        """Every number of the parametrization of a population at the best point."""
        row = self.doc["inputs"][self._p(population)]
        return {**row["fixed"], **row["fitted"]}

    def _p(self, population) -> int:
        if isinstance(population, int):
            return population
        names = [r["population"] for r in self.doc["inputs"]]
        return names.index(population)

    def model(self, population: str | int = 0):
        """The fitted `YearlyMating` of a population (deviations as ``overrides``)."""
        prob = self.problem()
        layout = prob.layout(self.start_values())
        return prob.model(layout, self.x(), self._p(population))

    def population_spec(self, population: str | int = 0, *, n: int | None = None,
                        generations: int | None = None, seed: int = 1, skip=None) -> dict:
        """The population spec (``psgs.population/1`` dict) of a population of the fit with its
        fitted model: the fit's setup (generic founders) at size ``n`` and ``generations``
        (default the fit's), target sizes scaled. Population profiles are built from such a
        spec; `Population.from_spec` runs it."""
        prob = self.problem()
        p = self._p(population)
        S = prob.populations[p].setup.scaled(n, generations)
        if S.profile is not None:
            raise ValueError("this population runs a population profile; use population() or "
                             "the profile's own spec with mating replaced")
        from ...founders import Independent

        d = {"genome": None,
             "founders": (dict(S.founders) if S.founders else Independent(n=int(S.n)).to_dict()),
             "mating": self.model(p).to_dict(), "seed": int(seed),
             "schedule": [{"generations": int(S.generations)}]}
        if S.target_sizes:
            d["target_sizes"] = {"sizes": dict(S.target_sizes)}
        if skip is not None:
            from ...simulation.population import resolve_skip

            d["skip"] = sorted(resolve_skip(skip))
        return d

    def population(self, population: str | int = 0, *, n: int | None = None,
                   generations: int | None = None, seed: int = 1):
        """Build and run a population (pedigree only) of the fit's setup with the fitted model."""
        from .evaluate import simulate

        prob = self.problem()
        p = self._p(population)
        S = prob.populations[p].setup.scaled(n, generations)
        return simulate(S, self.model(p), seed)

    def table(self, population: str | int | None = None) -> list[dict]:
        """Rows of the targets (fitted and out-of-seed values) of one or every population."""
        rows = self.doc["targets"]
        if population is None:
            return rows
        name = self.doc["inputs"][self._p(population)]["population"]
        return [r for r in rows if r["population"] == name]

    def __repr__(self) -> str:
        c = self.doc.get("cost") or {}
        return (f"MatingFitRecord({self.doc['problem'].get('name')!r}, {self.status}, "
                f"cost {c.get('best')})")
