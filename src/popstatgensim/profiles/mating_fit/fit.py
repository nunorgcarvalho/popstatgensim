"""The fit: simulation-based nonlinear least squares with common random numbers.

`fit_mating(problem)` minimizes the sum of squared standardized residuals,
``(statistic - target) / tolerance`` over every fitted entry of every population (stability terms
in a baseline fit), plus ``sqrt(penalty) * offset`` for each population offset of a joint fit,
with `scipy.optimize.least_squares` (``trf``, bounds on the transformed inputs). Every evaluation
at a parameter vector runs each population at the fixed seeds (`FitSettings.seeds`; statistics
averaged over them), so the objective is a deterministic function of the inputs (common random
numbers) and finite differences see the inputs' effect rather than fresh noise.

The Jacobian is forward differences of the transformed inputs (each input's ``step``, default
0.1; a step that would leave the bounds goes the other way), computed by this module, so its
columns (and seeds and populations) run in parallel over ``workers`` processes. A column of a
population offset or deviation re-runs only its population.

After the optimizer stops, the best point evaluated is kept; the Jacobian there gives the
sensitivity table (`sensitivity`); and the model is re-evaluated at fresh seeds and a larger size
(`FitSettings.final_*`), which gives out-of-seed values, their spread over seeds and the
quantities' own standard errors. The result is a `MatingFitRecord`.

**Node types.** The harness's evaluations are meant to run with ``OPENBLAS_CORETYPE=Haswell``
(set before numpy is imported: the validation driver and its Slurm jobs do; `fit_mating` says so
when the kernels in use are others), because OpenBLAS's per-CPU kernels change the last bits of
BLAS results and so the forward birth-year model's years (`record.node_info`). This is the
harness's own setting, not a psgs-wide default: genotype-heavy work keeps the fast kernels.
All evaluations of one call run on the node it runs on (the worker processes are
forked from it). The record names the node's CPU model per run (``runs``); resuming on another
node starts a new run whose evaluations are again all on one node, and only the start point
carries over. So no residual or Jacobian ever mixes node types.
"""

from __future__ import annotations

import datetime
import math
import time
from typing import Callable, Mapping

import numpy as np

from .evaluate import measure, simulate
from .problem import MatingFitProblem
from .record import MatingFitRecord, node_info

__all__ = ["fit_mating", "Evaluator", "sensitivity", "NAN_RESIDUAL"]

#: Residual given to a statistic that came out NaN (no egos, no events).
NAN_RESIDUAL = 10.0

_PROBLEM: MatingFitProblem | None = None


def _init_worker(problem):
    """Make ``problem`` the one `_task` evaluates (in this process only)."""
    global _PROBLEM
    _PROBLEM = problem


def _init_pool_worker(problem):
    """Pool-worker initializer: `_init_worker`, and one Numba thread in this worker process.

    The workers are forked from a process that has already imported Numba, so writing
    ``NUMBA_NUM_THREADS`` into the environment would not reach them; ``numba.set_num_threads``
    does, and acts on this worker only. Nothing here touches the parent's environment or thread
    count: a changed ``NUMBA_NUM_THREADS`` makes Numba refuse a later reload in a process whose
    threads are already running ("Cannot set NUMBA_NUM_THREADS ... threads already launched").
    """
    _init_worker(problem)
    import numba

    numba.set_num_threads(1)


def _task(args):
    """Simulate population ``p`` at seed ``seed`` with the model at ``x``; the statistics."""
    p, seed, x, layout_start, setup, final = args
    prob = _PROBLEM
    layout = prob.layout(layout_start)
    model = prob.model(layout, x, p)
    S = prob.populations[p].setup if setup is None else setup
    t0 = time.perf_counter()
    pop = simulate(S, model, seed)
    t1 = time.perf_counter()
    T = prob.evaluated_targets(p)
    r = measure(pop, T, S, seed=seed, window=prob.settings.window, fast=not final,
                all_generations=final)
    t2 = time.perf_counter()
    out = {"value": r.value, "simulate": t1 - t0, "measure": t2 - t1}
    if final:
        out.update(se=r.se, by_generation={k: {str(g): v for g, v in d.items()}
                                           for k, d in r.by_generation.items()},
                   tables=r.tables)
    return out


class Evaluator:
    """Residuals and Jacobians of a problem, with a cache and a process pool."""

    def __init__(self, problem: MatingFitProblem, start: Mapping[str, float] | None = None,
                 log: Callable[[str], None] | None = None):
        self.problem = problem
        self.start = dict(start or {})
        self.layout = problem.layout(self.start)
        self.npop = len(problem.populations)
        self.cache: dict = {}
        self.history: list[dict] = []
        self.best = None
        self.n_sim = 0
        self.time_sim = 0.0
        self.time_measure = 0.0
        self.log = log or (lambda m: None)
        w = int(problem.settings.workers)
        self.pool = None
        if w > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            self.pool = ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("fork"),
                                            initializer=_init_pool_worker, initargs=(problem,))
        _init_worker(problem)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    # -- statistics -----------------------------------------------------------------------------

    def _key(self, p, seed, x):
        return (p, int(seed), np.asarray(x, dtype=float).round(12).tobytes())

    def _run(self, jobs):
        """Run ``(p, seed, x)`` jobs not in the cache (in parallel when a pool is set)."""
        todo, seen = [], set()
        for p, seed, x in jobs:
            k = self._key(p, seed, x)
            if k not in self.cache and k not in seen:
                seen.add(k)
                todo.append((k, (p, seed, np.asarray(x, dtype=float), self.start, None, False)))
        if not todo:
            return
        if self.pool is not None and len(todo) > 1:
            results = list(self.pool.map(_task, [a for _, a in todo]))
        else:
            results = [_task(a) for _, a in todo]
        for (k, _), r in zip(todo, results):
            self.cache[k] = r["value"]
            self.n_sim += 1
            self.time_sim += r["simulate"]
            self.time_measure += r["measure"]

    def stats(self, x, p) -> dict[str, float]:
        """Population ``p``'s statistics at ``x``, averaged over the seeds."""
        seeds = self.problem.settings.seeds
        self._run([(p, s, x) for s in seeds])
        vals = [self.cache[self._key(p, s, x)] for s in seeds]
        return {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}

    def residuals_of(self, x, stats_by_pop) -> np.ndarray:
        r = []
        for p in range(self.npop):
            s = stats_by_pop[p]
            for e in self.problem.fitted_targets(p):
                v = s[e.id]
                r.append(NAN_RESIDUAL if not math.isfinite(v) else (v - e.value) / e.tolerance)
        pen = math.sqrt(float(self.problem.settings.penalty))
        for q, v in zip(self.layout.params, x):
            if q.kind == "offset":
                r.append(pen * float(v))
        return np.asarray(r, dtype=float)

    def residual_names(self) -> list[str]:
        out = []
        for p, pop in enumerate(self.problem.populations):
            pre = f"{pop.name}:" if self.npop > 1 else ""
            out += [pre + e.id for e in self.problem.fitted_targets(p)]
        out += [f"penalty:{q.name}" for q in self.layout.params if q.kind == "offset"]
        return out

    def _note(self, x, r, what):
        cost = float(r @ r)
        row = {"cost": cost, "what": what, "x": [float(v) for v in x]}
        self.history.append(row)
        if self.best is None or cost < self.best["cost"]:
            self.best = row

    def residuals(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        self._run([(p, s, x) for p in range(self.npop) for s in self.problem.settings.seeds])
        r = self.residuals_of(x, [self.stats(x, p) for p in range(self.npop)])
        self._note(x, r, "f")
        self.log(f"f #{sum(h['what'] == 'f' for h in self.history)}: cost {float(r @ r):.3f} "
                 f"(best {self.best['cost']:.3f}; {self.n_sim} simulations)")
        return r

    def jacobian(self, x, note: bool = True) -> np.ndarray:
        """Forward differences, every column in parallel (``note``: count the column points as
        evaluated points of the fit)."""
        x = np.asarray(x, dtype=float)
        lo, hi = self.layout.bounds()
        h = self.layout.steps().copy()
        back = x + h > hi
        h[back] = -h[back]
        seeds = self.problem.settings.seeds
        points = []
        for j in range(len(x)):
            xj = x.copy()
            xj[j] += h[j]
            points.append(xj)
        jobs = [(p, s, x) for p in range(self.npop) for s in seeds]
        for j, xj in enumerate(points):
            jobs += [(p, s, xj) for p in self.layout.populations_of(j, self.npop) for s in seeds]
        self._run(jobs)
        base = [self.stats(x, p) for p in range(self.npop)]
        r0 = self.residuals_of(x, base)
        J = np.zeros((r0.size, len(x)))
        for j, xj in enumerate(points):
            pops = self.layout.populations_of(j, self.npop)
            st = [self.stats(xj, p) if p in pops else base[p] for p in range(self.npop)]
            rj = self.residuals_of(xj, st)
            if note:
                self._note(xj, rj, f"J{j}")
            J[:, j] = (rj - r0) / h[j]
        self.log(f"jacobian: {len(x)} columns ({self.n_sim} simulations so far)")
        return J

    def final(self, x) -> dict:
        """Out-of-seed re-evaluation (`FitSettings.final_*`): per population, per target the
        mean over the fresh seeds, the SD across them, the quantities' standard error (mean over
        seeds divided by the root of their number), every generation's value and every
        component read."""
        st = self.problem.settings
        out = []
        for p, pop in enumerate(self.problem.populations):
            S0 = pop.setup
            S = S0.scaled(st.final_n or 2 * int(S0.n), st.final_generations or S0.generations)
            args = [(p, s, np.asarray(x, dtype=float), self.start, S, True) for s in st.final_seeds]
            if self.pool is not None and len(args) > 1:
                res = list(self.pool.map(_task, args))
            else:
                res = [_task(a) for a in args]
            T = self.problem.evaluated_targets(p)
            rows = {}
            for e in T:
                v = np.array([r["value"][e.id] for r in res], dtype=float)
                ses = [r["se"][e.id] for r in res]
                se = (float(np.mean(ses)) / math.sqrt(len(ses))
                      if all(s is not None for s in ses) else None)
                byg = {}
                for r in res:
                    for g, val in r["by_generation"][e.id].items():
                        byg.setdefault(g, []).append(val)
                rows[e.id] = {"mean": float(np.nanmean(v)),
                              "sd_seeds": float(np.nanstd(v, ddof=1)) if v.size > 1 else None,
                              "se": se, "by_seed": [float(a) for a in v],
                              "by_generation": {g: float(np.nanmean(a)) for g, a in byg.items()}}
            tables = {}
            for key in res[0]["tables"]:
                tab = res[0]["tables"][key]
                cells = {}
                for r in res:
                    for g, c, val, se in r["tables"][key]["rows"]:
                        cells.setdefault((g, c), []).append((val, se))
                tables[key] = {"quantity": tab["quantity"], "cohort": tab["cohort"],
                               "columns": ["generation", "component", "mean", "sd_seeds", "se"],
                               "rows": [[g, c, _nanmean([a for a, _ in v]), _nansd([a for a, _ in v]),
                                         (float(np.mean([b for _, b in v])) / math.sqrt(len(v))
                                          if all(b is not None for _, b in v) else None)]
                                        for (g, c), v in cells.items()]}
            out.append({"population": pop.name, "n": int(S.n), "generations": int(S.generations),
                        "target_sizes": S.target_sizes, "seeds": list(st.final_seeds),
                        "targets": rows, "tables": tables,
                        "seconds_simulate": float(np.mean([r["simulate"] for r in res])),
                        "seconds_measure": float(np.mean([r["measure"] for r in res]))})
        return out


def _nanmean(v):
    a = np.asarray(v, dtype=float)
    return None if np.all(np.isnan(a)) else float(np.nanmean(a))


def _nansd(v):
    a = np.asarray(v, dtype=float)
    a = a[~np.isnan(a)]
    return float(a.std(ddof=1)) if a.size > 1 else None


def sensitivity(J: np.ndarray, layout, problem, x, residual_names) -> list[dict]:
    """Per parameter: the Jacobian column's norm (residual units per unit of the transformed
    input), the approximate standard error of the transformed input from ``(J'J)^-1`` (Gauss-
    Newton, residuals in tolerance units), the corresponding interval in the input's units, the
    value targets it moves most (d statistic / d transformed input, in the statistic's units;
    trend terms count in the standard error but are not listed), and
    ``identified``: False when the targets do not pin it (SE above 1 on the transformed scale, or
    a column norm under 1% of the largest)."""
    x = np.asarray(x, dtype=float)
    norms = np.linalg.norm(J, axis=0)
    JtJ = J.T @ J
    cov = np.linalg.pinv(JtJ, rcond=1e-10)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tol = {}
    for p, pop in enumerate(problem.populations):
        pre = f"{pop.name}:" if len(problem.populations) > 1 else ""
        for e in problem.fitted_targets(p):
            if e.kind == "value":          # trend slopes are noisy; rank the statistics moved
                tol[pre + e.id] = e.tolerance
    rows = []
    top = max(norms.max(), 1e-300) if norms.size else 1.0
    for j, q in enumerate(layout.params):
        col = J[:, j]
        effects = sorted(((residual_names[i], float(col[i]) * tol.get(residual_names[i], 1.0))
                          for i in range(col.size) if residual_names[i] in tol),
                         key=lambda a: -abs(a[1] / tol[a[0]]))[:3]
        row = {"parameter": q.name, "x": float(x[j]), "column_norm": float(norms[j]),
               "se_x": float(se[j]),
               "identified": bool(se[j] <= 1.0 and norms[j] >= 0.01 * top),
               "moves": [{"target": n, "d_stat_dx": v} for n, v in effects]}
        if q.kind == "shared":
            inp = problem._input_transform(q.input)
            row["value"] = inp.value(x[j])
            lo_b, hi_b = inp.bounds
            row["interval"] = [float(np.clip(inp.value(x[j] - 1.96 * se[j]), lo_b, hi_b)),
                               float(np.clip(inp.value(x[j] + 1.96 * se[j]), lo_b, hi_b))]
        rows.append(row)
    return rows


def fit_mating(problem: MatingFitProblem, *, start: "MatingFitRecord | Mapping | None" = None,
               checkpoint: str | None = None, log: Callable[[str], None] | None = print
               ) -> MatingFitRecord:
    """Fit ``problem``; returns the `MatingFitRecord`.

    Parameters
    ----------
    start : MatingFitRecord or dict, optional
        Start from a record's fitted parameters (resume, or a deviation fit's baseline when its
        names match) or from ``{parameter name or input name: value}`` (natural units for inputs,
        transformed for offsets and deviation coefficients).
    checkpoint : str, optional
        Path the record is written to after each Jacobian (status ``running``), so a stopped fit
        can resume from its best point (``start=MatingFitRecord.read(path)``).
    log : callable or None
        Progress messages.
    """
    from scipy.optimize import least_squares

    say = log or (lambda m: None)
    t_start = time.perf_counter()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    runs = []
    st: dict = {}
    if isinstance(start, MatingFitRecord):
        st = start.start_values()
        runs = list(start.doc.get("runs") or [])
    elif start is not None:
        st = dict(start)
    ev = Evaluator(problem, st, log=say)
    layout = ev.layout
    lo, hi = layout.bounds()
    x0 = layout.x0()
    blas = node_info()["blas"] or []
    if any(b.get("library") == "openblas" and b.get("architecture") != "Haswell" for b in blas):
        say("note: OpenBLAS runs its " + ", ".join(str(b.get("architecture")) for b in blas)
            + " kernels; set OPENBLAS_CORETYPE=Haswell before numpy is imported (as "
            "validation/mating_fit.py and its Slurm jobs do) for results that do not depend on "
            "the node's CPU")
    say(f"fit {problem.name or ''}: {len(layout)} parameters, "
        f"{sum(len(problem.fitted_targets(p)) for p in range(len(problem.populations)))} "
        f"targets, {len(problem.populations)} population(s), seeds {list(problem.settings.seeds)}, "
        f"{problem.settings.workers} worker(s)")
    jac_cache = {}

    def fun(x):
        return ev.residuals(x)

    def jac(x):
        J = ev.jacobian(x)
        jac_cache["x"], jac_cache["J"] = np.asarray(x, dtype=float).copy(), J
        if checkpoint:
            _record(problem, ev, None, None, "running", started, t_start, runs).write(checkpoint)
        return J

    res = None
    try:
        if len(layout):
            res = least_squares(fun, x0, jac=jac, bounds=(lo, hi), method="trf", x_scale=1.0,
                                max_nfev=int(problem.settings.max_nfev),
                                ftol=problem.settings.ftol, xtol=problem.settings.xtol)
        else:
            fun(x0)
        xb = np.asarray(ev.best["x"])
        if len(layout):
            J = (jac_cache["J"] if ("x" in jac_cache and np.array_equal(jac_cache["x"], xb))
                 else ev.jacobian(xb, note=False))
            sens = sensitivity(J, layout, problem, xb, ev.residual_names())
        else:
            sens = []
        final = ev.final(xb) if problem.settings.final else None
    finally:
        ev.close()
    info = None if res is None else {"status": int(res.status), "message": str(res.message),
                                     "nfev": int(res.nfev), "njev": int(res.njev or 0)}
    rec = _record(problem, ev, sens, final, "done", started, t_start, runs, info, xb)
    if checkpoint:
        rec.write(checkpoint)
    say(f"done: cost {ev.best['cost']:.3f} after {ev.n_sim} simulations in "
        f"{time.perf_counter() - t_start:.0f} s")
    return rec


def _record(problem, ev: Evaluator, sens, final, status, started, t_start, runs, info=None,
            xb=None):
    from .record import build_record

    wall = time.perf_counter() - t_start
    run = {"started": started, "node": node_info(), "workers": int(problem.settings.workers),
           "simulations": ev.n_sim, "wall_seconds": wall,
           "seconds_per_simulation": ev.time_sim / max(ev.n_sim, 1),
           "seconds_measure_per_simulation": ev.time_measure / max(ev.n_sim, 1)}
    return build_record(problem, ev, sens, final, status, list(runs) + [run], info, xb)
