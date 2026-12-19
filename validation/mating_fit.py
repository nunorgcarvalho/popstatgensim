"""Checks of the mating-input fitting harness (`popstatgensim.profiles.mating_fit`).

Subcommands (each writes JSON into ``--out``):

``recovery``   simulate a population with known YearlyMating inputs, use its statistics as targets,
               start the fit at the default inputs, and compare the fitted inputs with the truth
               (and the statistics, for inputs the targets do not identify);
``prototype``  fit one of the prototype's target sets (``sweden_parents_1985``,
               ``netherlands_parents_1985``, ...) with the default 12 inputs on a constant-size
               baseline, with stability terms;
``joint``      fit several target sets jointly (``--sets``): shared inputs plus ridge-penalized
               population offsets (``--penalty``);
``stability``  run a fitted record's model for ``--generations`` generations at ``--n`` and
               tabulate its target statistics (and birth-year spread, fertility level, sibling
               spacing) by generation;
``timing``     seconds per evaluation at a size and number of generations, by part;
``spacing``    at a fitted record's model, the effect of each input and of the fixed shapes'
               coefficients on sibling spacing (mean absolute gap between full siblings, the first
               and second birth intervals) and on the fitted statistics (central differences over
               seeds); then, with ``--gap_target``, refit with a target on the full-sibling gap;
``smoke``      end-to-end evaluation at a small size of what the UK fit needs: a population
               profile with the model swapped in, a target-size table, and a target measured
               within a cohort recruited by an ascertainment profile;
``uncertainty`` at a fitted record (``--record``, default the recovery's truth), input standard
               errors from a recomputed Jacobian weighted by the statistics' simulation noise
               (measured across ``--noise_seeds``) rather than by the targets' tolerances, and the
               fresh-seed residuals standardized by the same noise.

    OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit.py recovery --out OUT \
        --n 20000 --generations 8 --workers 13

``OPENBLAS_CORETYPE`` is set to Haswell here when not set, before numpy is imported, so results do
not depend on the node's CPU (`profiles.mating_fit.record.node_info`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse      # noqa: E402
import json          # noqa: E402
import math          # noqa: E402
import time          # noqa: E402

import numpy as np   # noqa: E402

from popstatgensim.profiles import mating_fit as MF   # noqa: E402

#: Inputs of the recovery test's truth (every default input moved).
TRUTH = {
    "propensity_first.peak": 0.20, "propensity_first.mode": 26.0, "propensity_again.level": 0.08,
    "propensity_sd": 0.45, "separation.peak": 0.05, "separation.long_run": 0.008,
    "fertility_by_pair_age.boost": 1.2, "fertility_by_parity.h1": 1.0,
    "fertility_by_parity.h2": 0.30, "fertility_by_parity.h3": 0.20, "male_age_shift": 3.0,
    "fecundity_sd": 0.30,
}

#: Statistics of the recovery test: (id, quantity, component, tolerance).
RECOVERY_STATS = [
    ("offspring_f0", "offspring_distribution(; sex=female)", "0", 0.02),
    ("offspring_f1", "offspring_distribution(; sex=female)", "1", 0.02),
    ("offspring_f2", "offspring_distribution(; sex=female)", "2", 0.02),
    ("offspring_f3", "offspring_distribution(; sex=female)", "3", 0.02),
    ("offspring_f4plus", "offspring_distribution(; sex=female)", "4+", 0.02),
    ("offspring_m0", "offspring_distribution(; sex=male)", "0", 0.02),
    ("offspring_m4plus", "offspring_distribution(; sex=male)", "4+", 0.02),
    ("age_first_birth_f", "parent_age(; sex=female, which=first)", "mean", 0.4),
    ("age_first_birth_f_sd", "parent_age(; sex=female, which=first)", "sd", 0.4),
    ("age_first_birth_m", "parent_age(; sex=male, which=first)", "mean", 0.4),
    ("mate_age_gap", "mate_age_gap(; weight=offspring)", "mean", 0.3),
    ("mate_age_gap_sd", "mate_age_gap(; weight=offspring)", "sd", 0.3),
    ("multi_mate_mothers", "multi_mate_parents(; sex=female)", "share", 0.015),
    ("separated_by_15", "parental_separation(; within=15)", "share", 0.02),
    ("separated_by_6", "parental_separation(; within=6)", "share", 0.02),
    ("remated_within_5", "remating(; within=5, max_age=45, sex=female)", "share", 0.04),
    ("first_birth_interval", "birth_interval(; sex=female, order=1)", "mean", 0.3),
    ("full_sibling_gap", "sibling_gap(; kind=full)", "mean", 0.3),
    ("full_siblings_per_child", "sibship()", "fs_per", 0.1),
    ("half_sibling_share", "sibship()", "half_share", 0.02),
]


def _say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _settings(a, **kw) -> MF.FitSettings:
    return MF.FitSettings(seeds=tuple(a.seeds), max_nfev=a.max_nfev, workers=a.workers,
                          final_seeds=tuple(a.final_seeds), final_n=a.final_n,
                          step_scale=a.step_scale, **kw)


def recovery(a):
    P = MF.Parametrization.default()
    S = MF.PopulationSetup(n=a.n, generations=a.generations)
    T0 = MF.FitTargetSet([dict(id=i, quantity=q, component=c, tolerance=t, source="simulated truth")
                          for i, q, c, t in RECOVERY_STATS])
    truth_model = P.build(TRUTH)
    vals = []
    for s in a.truth_seeds:
        pop = MF.simulate(S, truth_model, s)
        vals.append(MF.measure(pop, T0, S, seed=s).value)
        _say(f"truth seed {s} done")
    tv = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    tol = {e.id: e.tolerance for e in T0}
    if a.noise_tolerance:
        # tolerances = each residual's simulation noise (fit seeds plus truth seeds), from an
        # `uncertainty` run, so the fit is judged on the noise scale rather than a loose one
        with open(a.noise_tolerance) as f:
            sd = {s["id"]: s["noise_sd_at_n"] for s in json.load(f)["statistics"]}
        k = np.sqrt(1.0 / len(a.seeds) + 1.0 / len(a.truth_seeds))
        tol = {i: float(sd[i] * k) for i in tol}
    T = MF.FitTargetSet([dict(e.to_dict(), value=tv[e.id], tolerance=tol[e.id]) for e in T0],
                        name="recovery_truth")
    inputs = MF.default_inputs()
    prob = MF.MatingFitProblem(P, inputs, [MF.FitPopulation("truth", S, T)], name="recovery",
                               settings=_settings(a))
    start = MF.MatingFitRecord.read(a.start) if a.start else None
    rec = MF.fit_mating(prob, start=start, checkpoint=os.path.join(a.out, "recovery_record.json"),
                        log=_say)
    rows = []
    sens = {r["parameter"]: r for r in rec.doc["sensitivity"]}
    for q in rec.doc["parameters"]:
        s = sens[q["name"]]
        inp = next(i for i in inputs if i.name == q["name"])
        z = (q["x"] - inp.x(TRUTH[q["name"]])) / s["se_x"] if s["se_x"] > 0 else float("inf")
        rows.append({"input": q["name"], "truth": TRUTH[q["name"]], "start": q["start"],
                     "fitted": q["value"], "interval": s.get("interval"), "se_x": s["se_x"],
                     "z_vs_truth": z, "recovered": bool(abs(z) <= 1.96),
                     "identified": s["identified"]})
    out = {"inputs": rows, "targets": rec.table(), "cost": rec.doc["cost"], "runs": rec.doc["runs"],
           "truth_seeds": list(a.truth_seeds)}
    with open(os.path.join(a.out, "recovery.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        _say(f"{r['input']:32s} truth {r['truth']:8.4f} start {r['start']:8.4f} fitted "
             f"{r['fitted']:8.4f} z {r['z_vs_truth']:+.2f} "
             f"{'' if r['recovered'] else 'NOT RECOVERED '}{'' if r['identified'] else '(not identified)'}")


def prototype(a):
    T = MF.target_set(a.set)
    if a.trends:
        T = T.with_trends([e.id for e in T if e.use == "fit" and e.id in a.trends] if a.trends != ["all"] else None)
    S = MF.PopulationSetup(n=a.n, generations=a.generations)
    inputs = MF.default_inputs()
    start = None
    if a.start:
        start = MF.MatingFitRecord.read(a.start)
    prob = MF.MatingFitProblem(MF.Parametrization.default(), inputs,
                               [MF.FitPopulation(a.set, S, T)], name=f"prototype_{a.set}",
                               settings=_settings(a))
    rec = MF.fit_mating(prob, start=start, checkpoint=os.path.join(a.out, f"{a.set}_record.json"),
                        log=_say)
    for r in rec.table():
        _say(f"{r['id']:24s} target {r['target']:8.4f} fitted {r.get('fitted', float('nan')):8.4f} "
             f"out-of-seed {r.get('out_of_seed') or float('nan'):8.4f}")


def joint(a):
    pops = []
    for name in a.sets:
        T = MF.target_set(name)
        if a.trends:
            T = T.with_trends(None)
        pops.append(MF.FitPopulation(name, MF.PopulationSetup(n=a.n, generations=a.generations), T))
    prob = MF.MatingFitProblem(MF.Parametrization.default(), MF.default_inputs(), pops,
                               name="joint_" + "_".join(a.sets),
                               settings=_settings(a, penalty=a.penalty))
    rec = MF.fit_mating(prob, checkpoint=os.path.join(a.out, "joint_record.json"), log=_say)
    for q in rec.doc["parameters"]:
        _say(f"{q['name']:48s} x {q['x']:+.3f} {'' if q.get('value') is None else round(q['value'], 4)}")


def stability(a):
    rec = MF.MatingFitRecord.read(a.record)
    prob = rec.problem()
    T = prob.populations[0].targets
    extra = [dict(id="sibling_gap_full", quantity="sibling_gap(; kind=full)", component="mean",
                  tolerance=1.0, use="check"),
             dict(id="birth_interval_f", quantity="birth_interval(; sex=female, order=1)",
                  component="mean", tolerance=1.0, use="check"),
             dict(id="fs_per", quantity="sibship()", component="fs_per", tolerance=1.0, use="check"),
             dict(id="half_share", quantity="sibship()", component="half_share", tolerance=1.0, use="check")]
    have = set(T.ids())
    T = MF.FitTargetSet([e for e in T if e.kind == "value"] + [x for x in extra if x["id"] not in have])
    S = prob.populations[0].setup.scaled(a.n, a.generations)
    model = rec.model()
    out = []
    for s in a.final_seeds:
        t0 = time.perf_counter()
        pop = MF.simulate(S, model, s)
        r = MF.measure(pop, T, S, seed=s, fast=True, all_generations=True)
        table = {}
        for key, tab in r.tables.items():
            for g, c, v, _ in tab["rows"]:
                table.setdefault(f"{key} [{c}]", {})[g] = v
        ind = pop.individuals
        by = np.asarray(ind.attrs["birth_year"], dtype=float)
        gen = np.asarray(ind.generation)
        log = {g: pop.log[g]["mating"]["yearly"]["fertility_level"] for g in range(1, a.generations + 1)}
        out.append({"seed": s, "statistics": table,
                    "birth_year_sd": {int(g): float(by[gen == g].std()) for g in range(a.generations + 1)},
                    "fertility_level": log, "seconds": time.perf_counter() - t0})
        _say(f"seed {s}: {time.perf_counter() - t0:.0f} s")
    with open(os.path.join(a.out, "stability.json"), "w") as f:
        json.dump({"record": a.record, "n": a.n, "generations": a.generations, "runs": out}, f,
                  indent=1, default=float)


def timing(a):
    P = MF.Parametrization.default()
    S = MF.PopulationSetup(n=a.n, generations=a.generations)
    T = MF.target_set("sweden_parents_1985").with_trends(None)
    m = P.build()
    MF.simulate(MF.PopulationSetup(n=500, generations=1), m, 1)      # compile
    rows = []
    for s in a.seeds:
        t0 = time.perf_counter()
        pop = MF.simulate(S, m, s)
        t1 = time.perf_counter()
        from popstatgensim import quantities as Q

        ctx = Q.QuantityContext(pop, None)
        parts = {}
        for e in T:
            if e.kind != "value":
                continue
            t = time.perf_counter()
            gens = e.resolved_generations(a.generations, 3)
            Q.evaluate(pop, None, [{"quantity": e.quantity, "on": {"generation": list(gens)}}], context=ctx)
            parts[e.quantity] = parts.get(e.quantity, 0.0) + time.perf_counter() - t
        t2 = time.perf_counter()
        MF.measure(pop, T, S, seed=s)
        t3 = time.perf_counter()
        gens = {g: pop.log[g]["mating"]["yearly"]["time_matching"] + pop.log[g]["mating"]["yearly"]["time_reproduction"]
                for g in range(1, a.generations + 1)}
        rows.append({"seed": s, "simulate": t1 - t0, "measure_fresh_context": t3 - t2,
                     "by_quantity_first_use": parts, "mating_by_generation": gens})
        _say(json.dumps(rows[-1], default=float))
    with open(os.path.join(a.out, f"timing_{a.n}_{a.generations}.json"), "w") as f:
        json.dump({"n": a.n, "generations": a.generations, "rows": rows,
                   "node": MF.record.node_info()}, f, indent=1, default=float)


SPACING_STATS = [
    ("full_sibling_gap", "sibling_gap(; kind=full)", "mean", 0.3),
    ("first_birth_interval", "birth_interval(; sex=female, order=1)", "mean", 0.3),
    ("second_birth_interval", "birth_interval(; sex=female, order=2)", "mean", 0.3),
]

#: Fixed numbers of the default parametrization also probed by ``spacing`` (step, transform).
SPACING_FIXED = {"fertility_by_age.midpoint": (1.0, "identity"), "fertility_by_age.scale": (0.1, "log"),
                 "fertility_by_pair_age.scale": (0.2, "log"), "fertility_by_parity.decay": (0.1, "logit"),
                 "fertility_year_after_birth": (0.5, "identity"), "fertility_decay_after_birth": (0.1, "identity")}
#: Bounds of the spacing inputs probed above (a one-sided step stays inside them).
SPACING_BOUNDS = {"fertility_year_after_birth": (0.0, 1.0), "fertility_decay_after_birth": (0.0, math.inf)}


def _spacing_task(args):
    values, setup, targets, seed = args
    P = MF.Parametrization.default()
    pop = MF.simulate(setup, P.build(values), seed)
    return MF.measure(pop, targets, setup, seed=seed).value


def spacing(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    rec = MF.MatingFitRecord.read(a.record)
    prob = rec.problem()
    base = dict(rec.fitted(0))
    base = {k: v for k, v in base.items() if not (isinstance(v, str) and v.startswith("@"))}
    T0 = prob.populations[0].targets
    kept = [e for e in T0 if e.kind == "value" and e.use == "fit"]
    T = MF.FitTargetSet(kept + [dict(id=i, quantity=q, component=c, tolerance=t, use="check")
                                for i, q, c, t in SPACING_STATS if i not in {e.id for e in kept}])
    S = prob.populations[0].setup.scaled(a.n, a.generations)
    probes = {}
    for i in prob.inputs:
        h = 0.1 * max(1.0, abs(i.x(base[i.name])))
        probes[i.name] = (i, h)
    for name, (h, tr) in SPACING_FIXED.items():
        probes[name] = (MF.Input(name, tr), h)
    jobs, keys = [], []
    for s in a.final_seeds:
        jobs.append((base, S, T, s))
        keys.append(("base", 0, s))
    for name, (inp, h) in probes.items():
        v0 = base.get(name, MF.Parametrization.default().get(name))
        for sign in (-1, 1):
            v = inp.value(inp.x(v0) + sign * h)
            if name in SPACING_BOUNDS:
                v = min(max(v, SPACING_BOUNDS[name][0]), SPACING_BOUNDS[name][1])
            for s in a.final_seeds:
                jobs.append(({**base, name: v}, S, T, s))
                keys.append((name, sign, s))
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
        res = list(ex.map(_spacing_task, jobs))
    got = {k: r for k, r in zip(keys, res)}
    ids = T.ids()
    b = {i: float(np.mean([got[("base", 0, s)][i] for s in a.final_seeds])) for i in ids}
    rows = []
    for name, (inp, h) in probes.items():
        d = {}
        for i in ids:
            hi = np.mean([got[(name, 1, s)][i] for s in a.final_seeds])
            lo = np.mean([got[(name, -1, s)][i] for s in a.final_seeds])
            d[i] = float((hi - lo) / 2)          # change per step (half the central difference)
        rows.append({"input": name, "value": base.get(name, MF.Parametrization.default().get(name)),
                     "step_x": h, "transform": inp.transform, "change_per_step": d})
        _say(f"{name:32s} gap {d['full_sibling_gap']:+.3f} int1 {d['first_birth_interval']:+.3f} "
             f"int2 {d['second_birth_interval']:+.3f}")
    out = {"record": a.record, "n": a.n, "generations": a.generations, "seeds": a.final_seeds,
           "base": b, "probes": rows}
    with open(os.path.join(a.out, "spacing.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    if a.gap_target is not None:
        T2 = MF.FitTargetSet(list(T0) + [dict(id="full_sibling_gap", quantity="sibling_gap(; kind=full)",
                                              component="mean", value=a.gap_target, tolerance=0.3,
                                              source="what-if value, not a data value")])
        extra = [MF.Input("fertility_by_pair_age.scale", "log", (0.3, 20.0)),
                 MF.Input("fertility_by_parity.decay", "logit", (0.05, 0.99))] if a.gap_extra else []
        prob2 = prob.replace(populations=(MF.FitPopulation("gap_whatif", prob.populations[0].setup, T2),),
                             inputs=tuple(prob.inputs) + tuple(extra), name="spacing_whatif",
                             settings=_settings(a))
        start = {**rec.start_values(), **{i.name: base.get(i.name, MF.Parametrization.default().get(i.name))
                                          for i in extra}}
        r2 = MF.fit_mating(prob2, start=start, checkpoint=os.path.join(a.out, "spacing_whatif_record.json"),
                           log=_say)
        for r in r2.table():
            _say(f"{r['id']:24s} target {r['target']:8.4f} fitted {r.get('fitted', float('nan')):8.4f}")


def smoke(a):
    """A UK-profile population with the default model, a size table and a cohort target."""
    P = MF.Parametrization.default()
    # versions pinned to the registry defaults when this smoke check was written (2026-12-15)
    S = MF.PopulationSetup(n=a.n, generations=a.generations, profile="uk_1900_1970@5",
                           target_sizes={str(g): int(a.n * (1 + 0.1 * g)) for g in range(1, a.generations + 1)},
                           spec_changes={"birth_years": None},
                           cohorts={"biobank": {"ascertainment": "ukb_like@5", "seed_offset": 1}})
    # founders born so that the next-to-last generation is centered in the biobank's birth window
    # (1937-1970), with a spread wide enough to cover it
    model = P.build({"founder_birth_year.mean": 1953.0 - 29.0 * (a.generations - 1),
                     "founder_birth_year.sd": 10.0})
    T = MF.FitTargetSet([
        dict(id="siblings_in_cohort", quantity="kin_counts(; classes=[full_siblings], among=cohort)",
             component="full_siblings", value=0.02, tolerance=0.01, cohort="biobank"),
        dict(id="childless", quantity="offspring_distribution(; sex=female)", component="0",
             value=0.15, tolerance=0.02)])
    t0 = time.perf_counter()
    pop = MF.simulate(S, model, 1)
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    sizes = {int(g): int((gen == g).sum()) for g in range(a.generations + 1)}
    _say("birth years by generation (mean, sd): "
         + ", ".join(f"{g}: {by[gen == g].mean():.0f} ({by[gen == g].std():.1f})" for g in sizes))
    r = MF.measure(pop, T, S, seed=1)
    _say(f"smoke: sizes {sizes}; statistics {r.value}; {time.perf_counter() - t0:.0f} s")
    with open(os.path.join(a.out, "smoke.json"), "w") as f:
        json.dump({"sizes": sizes, "targets": S.target_sizes, "values": r.value}, f, indent=1)


def uncertainty(a):
    """Seed-noise uncertainty of a fit (by default the recovery fit). The Jacobian at the fitted
    point is recomputed and its rows weighted by each statistic's simulation noise, measured
    across ``--noise_seeds`` at the fit's size, instead of by the targets' tolerances. A
    residual's noise is that of the fit's own seeds plus that of the targets (``--target_seeds``
    simulated seeds averaged, for the recovery truth; 0 for data targets). Inputs are compared
    with the truth on the transformed scale; statistics at the fresh seeds with the same noise."""
    from dataclasses import replace as _replace

    rec = MF.MatingFitRecord.read(a.record)
    prob = rec.problem()
    prob = prob.replace(settings=_replace(prob.settings, workers=a.workers))
    ev = MF.fit.Evaluator(prob, rec.start_values(), log=_say)
    x = rec.x()
    try:
        J = ev.jacobian(x, note=False)
        ev._run([(0, s, x) for s in a.noise_seeds])
        noise = [ev.cache[ev._key(0, s, x)] for s in a.noise_seeds]
    finally:
        ev.close()
    targets = prob.fitted_targets(0)
    names = ev.residual_names()
    k_fit = len(prob.settings.seeds)
    k_t = 1.0 / a.target_seeds if a.target_seeds else 0.0
    sd = np.array([np.nanstd([v[e.id] for v in noise], ddof=1) for e in targets])
    tol = np.array([e.tolerance for e in targets])
    scale = sd * np.sqrt(1.0 / k_fit + k_t)
    Jw = J[:len(targets)] * (tol / scale)[:, None]
    se_noise = np.sqrt(np.clip(np.diag(np.linalg.pinv(Jw.T @ Jw, rcond=1e-10)), 0, None))
    se_tol = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T @ J, rcond=1e-10)), 0, None))
    sens = {r["parameter"]: r for r in rec.doc["sensitivity"]}
    rows = []
    for j, q in enumerate(rec.doc["parameters"]):
        inp = next(i for i in prob.inputs if i.name == q["name"])
        row = {"input": q["name"], "start": q["start"], "fitted": q["value"], "x": q["x"],
               "se_x_tolerance": float(se_tol[j]), "se_x_noise": float(se_noise[j]),
               "interval_noise": [inp.value(q["x"] - 1.96 * se_noise[j]),
                                  inp.value(q["x"] + 1.96 * se_noise[j])],
               "identified": sens[q["name"]]["identified"]}
        if a.truth == "recovery":
            dx = q["x"] - inp.x(TRUTH[q["name"]])
            row.update(truth=TRUTH[q["name"]], z_noise=float(dx / se_noise[j]),
                       z_tolerance=float(dx / se_tol[j]),
                       recovered=bool(abs(dx) <= 1.96 * se_noise[j]))
        rows.append(row)
    fin = {t["id"]: t for t in rec.table(0)}
    n = prob.populations[0].setup.n
    n_ratio = n / (prob.settings.final_n or 2 * n)
    k_final = len(prob.settings.final_seeds)
    stats = []
    for i, e in enumerate(targets):
        t = fin[e.id]
        # noise of the fresh-seed mean (scaled to the final size) plus that of the target
        s2 = sd[i] ** 2 * (n_ratio / k_final + k_t)
        oos = t.get("out_of_seed")
        stats.append({"id": e.id, "target": e.value, "tolerance": e.tolerance,
                      "fitted": t.get("fitted"), "out_of_seed": oos,
                      "noise_sd_at_n": float(sd[i]), "z_tolerance": t.get("out_of_seed_z"),
                      "z_noise": None if oos is None else float((oos - e.value) / np.sqrt(s2))})
    out = {"record": a.record, "noise_seeds": list(a.noise_seeds), "target_seeds": a.target_seeds,
           "fit_seeds": k_fit, "residuals": names[:len(targets)],
           "jacobian_tolerance_units": J.tolist(), "inputs": rows, "statistics": stats}
    with open(os.path.join(a.out, "uncertainty.json"), "w") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        _say(f"{r['input']:30s} truth {r.get('truth', float('nan')):8.4f} start {r['start']:8.4f} "
             f"fitted {r['fitted']:8.4f} se_x tol {r['se_x_tolerance']:.3f} noise "
             f"{r['se_x_noise']:.3f} z {r.get('z_noise', float('nan')):+.2f} "
             f"{'' if r.get('recovered', True) else 'NOT RECOVERED'}")
    for s in stats:
        _say(f"{s['id']:26s} target {s['target']:8.4f} out-of-seed {s['out_of_seed']:8.4f} "
             f"noise sd {s['noise_sd_at_n']:.4f} z_noise {s['z_noise']:+.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["recovery", "prototype", "joint", "stability", "timing", "spacing", "smoke",
                                      "uncertainty"])
    p.add_argument("--out", default=".")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[11])
    p.add_argument("--truth_seeds", type=int, nargs="+", default=[901, 902])
    p.add_argument("--final_seeds", type=int, nargs="+", default=[101, 102, 103])
    p.add_argument("--final_n", type=int, default=None)
    p.add_argument("--max_nfev", type=int, default=60)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--step_scale", type=float, default=1.0)
    p.add_argument("--set", default="sweden_parents_1985")
    p.add_argument("--sets", nargs="+", default=["sweden_parents_1985", "netherlands_parents_1985"])
    p.add_argument("--penalty", type=float, default=1.0)
    p.add_argument("--trends", nargs="*", default=["all"])
    p.add_argument("--start", default=None, help="a record to start (resume) from")
    p.add_argument("--record", default=None)
    p.add_argument("--gap_target", type=float, default=None,
                   help="spacing: refit with this target on the full-sibling gap (a what-if value)")
    p.add_argument("--gap_extra", action="store_true",
                   help="spacing: also fit the pair-age boost's scale and the parity decay")
    p.add_argument("--noise_seeds", type=int, nargs="+", default=list(range(201, 209)),
                   help="uncertainty: seeds that measure the statistics' simulation noise")
    p.add_argument("--target_seeds", type=int, default=2,
                   help="uncertainty: simulated seeds averaged in the targets (0 for data)")
    p.add_argument("--noise_tolerance", default=None,
                   help="recovery: tolerances = the statistics' noise from this uncertainty.json")
    p.add_argument("--truth", default="recovery", help="uncertainty: 'recovery' or 'none'")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _say(f"{a.what}: node {MF.record.node_info()}")
    {"recovery": recovery, "prototype": prototype, "stability": stability, "timing": timing,
     "spacing": spacing, "smoke": smoke, "joint": joint, "uncertainty": uncertainty}[a.what](a)


if __name__ == "__main__":
    main()
