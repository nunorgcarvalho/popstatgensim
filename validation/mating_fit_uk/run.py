"""PROVISIONAL UK fit of the yearly mating model: one driver, every stage from one config.

Stages (each writes JSON into the config's ``out``; ``all`` runs them in order and ``report``
prints the tables):

``baseline``  one rule set at constant size (stability terms on) fitted to England and Wales
              vital statistics for women born about 1900-1940 (``uk_1900_1940`` target set),
              generic founders; `profiles.mating_fit.fit_mating`. Writes ``baseline.json`` (a
              `MatingFitRecord`).
``anchor``    the founders' mean birth year that centers the cohort's generation on England
              and Wales births' 1941-1970 generation, measured on the UK population.
``ways``      three ways of meeting the tail's target sizes in the UK population: (a) the
              fertility level alone (soft size regulation's own solve), (b) the share who ever
              mate (per-generation offsets of the never-mated propensity), (c) parity progression
              (per-generation offsets of the parity factors); (b) and (c) are calibrated so the
              solved fertility level stays at its value above the tail. Cohort and population
              statistics of each.
``cohort``    the cohort-level fit of UK Biobank's relative rates (``--arm A`` founders'
              birth-year SD fixed at 6; ``--arm B`` the SD fitted, start 10, floor 8), over the
              deviation chosen from ``ways``.
``compare``   the rounds model (``uk.rounds_profile``'s mating) against both arms in the same
              UK population, same cohort scale and seeds: relative rates with seed spread,
              population statistics, N_e / N by generation, birth-year tables.
``costs``     seconds and peak memory per generation at the configured scales.

    OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py all \
        --config validation/mating_fit_uk/config.yaml

The UK population is the last ``uk.generations`` generations of ``population:uk_1900_1970@6``'s
run-in (the size curve's census above the tail, then England and Wales births), founders at
the first of them, for a cohort of ``uk.reference_cohort`` times the stage's ``scale``; the
pedigree classes through the third degree within the cohort need only the last six generations
(see the README). Aggregates only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse      # noqa: E402
import copy          # noqa: E402
import json          # noqa: E402
import math          # noqa: E402
import resource      # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402

import numpy as np   # noqa: E402
import yaml          # noqa: E402

from popstatgensim.profiles import mating_fit as MF   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                         # validation/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "deep_time", "stage2"))


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def load_config(path):
    with open(path) as f:
        C = yaml.safe_load(f)
    os.makedirs(C["out"], exist_ok=True)
    return C


def out_path(C, name):
    return os.path.join(C["out"], name)


def write(C, name, obj):
    p = out_path(C, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    say(f"wrote {p}")
    return p


def read(C, name):
    with open(out_path(C, name)) as f:
        return json.load(f)


def _json_default(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def parametrization(C) -> MF.Parametrization:
    p = copy.deepcopy(MF.DEFAULT_PARAMETERS)
    p.update(copy.deepcopy(C.get("parametrization") or {}))
    return MF.Parametrization(p)


# -- baseline ------------------------------------------------------------------------------------

def baseline_problem(C) -> MF.MatingFitProblem:
    B = C["baseline"]
    T = MF.target_set(B["targets"])
    if B.get("trends", True):
        T = T.with_trends()
    S = MF.PopulationSetup(n=int(B["n"]), generations=int(B["generations"]))
    return MF.MatingFitProblem(
        parametrization=parametrization(C).with_values(B.get("fixed") or {}),
        inputs=tuple(B["inputs"]),
        populations=[MF.FitPopulation("UK", S, T)], mode="baseline", name=f"{C['name']}:baseline",
        settings=MF.FitSettings(seeds=tuple(B["seeds"]), max_nfev=int(B["max_nfev"]), workers=1,
                                final_seeds=tuple(B["final_seeds"]), final_n=int(B["final_n"])))


def stage_baseline(C, a):
    prob = baseline_problem(C)
    ck = out_path(C, "baseline.json")
    start = MF.MatingFitRecord.read(ck) if (a.resume and os.path.exists(ck)) else None
    rec = MF.fit_mating(prob, start=start, checkpoint=ck, log=say)
    rec.write(ck)
    for r in rec.table():
        say(f"  {r['id']:24s} target {r.get('target', float('nan')):9.4f} "
            f"fitted {r.get('fitted', float('nan')):9.4f} out-of-seed {r.get('out_of_seed', float('nan')):9.4f}")
    return rec


def baseline_values(C) -> dict:
    """Fitted baseline inputs (natural units)."""
    rec = MF.MatingFitRecord.read(out_path(C, "baseline.json"))
    return dict(rec.fitted(0))


# -- the UK population ---------------------------------------------------------------------------

def uk_sizes(C, scale: float) -> tuple[int, dict[str, int], dict]:
    """``(founders, {generation: target size}, info)`` of the reduced UK run at ``scale``: the
    last ``uk.generations`` generations of the reference trajectory (``runin_census`` at
    ``reference_cohort / yield``), scaled."""
    from popstatgensim.founders import histories as H

    U = C["uk"]
    ny = int(round(U["reference_cohort"] / U["yield"]))
    tab = H.runin_census(U["curve"], int(U["runin"]), n_per_generation=ny,
                         handoff_ratio=float(U["ne_over_n"]), tail=int(U["tail"]),
                         tail_shape=U["tail_shape"])
    R, G = int(U["runin"]), int(U["generations"])
    gens = list(range(R - G, R + 1))
    sizes = {str(g - gens[0]): max(2, int(round(tab[g] * scale))) for g in gens if g > R - G}
    n0 = max(2, int(round(tab[R - G] * scale)))
    info = {"reference_n_per_generation": ny, "runin_generations": gens,
            "first_tail_generation": G - int(U["tail"]) + 1}
    return n0, sizes, info


def uk_values(C, values: dict, *, sd: float, mean: float | None = None) -> dict:
    """Inputs of a UK run: the baseline's (or given) values, location matching on, the founders'
    birth-year spread ``sd`` and mean ``mean`` (default: the anchor's)."""
    v = {k: x for k, x in values.items()}
    v["affinity.location_width"] = float(C["uk"]["location_width"])
    v["founder_birth_year.sd"] = float(sd)
    if mean is not None:
        v["founder_birth_year.mean"] = float(mean)
    return v


def build_model(C, values: dict, overrides: dict | None = None):
    P = parametrization(C)
    m = P.build(values)
    if overrides:
        m = m.replace(overrides=overrides)
    return m


def overrides_for(C, values: dict, changes: dict[int, dict[str, float]]) -> dict:
    """``YearlyMating.overrides`` from ``{adults' generation: {input: value}}``: only the fields
    that differ from the base."""
    P = parametrization(C)
    base = P.fields(values)
    out = {}
    for t, ch in changes.items():
        f = P.fields({**values, **ch})
        diff = {k: v for k, v in f.items() if k not in base or not _same(v, base[k])}
        if diff:
            out[str(int(t))] = diff
    return out


def _same(a, b):
    try:
        r = a == b
        return bool(np.all(r)) if isinstance(r, np.ndarray) else bool(r)
    except Exception:       # noqa: BLE001
        return False


def run_uk(C, model, scale: float, seed: int):
    """The reduced UK population at ``scale`` with ``model`` (a `YearlyMating`, or None for the
    rounds model of ``uk.rounds_profile``: its mating and forward birth-year model)."""
    from popstatgensim import profiles
    from popstatgensim.population.size import SizeTrajectory
    from popstatgensim.simulation.population import Population
    from popstatgensim.study.spec import PhaseSpec

    U = C["uk"]
    n0, sizes, _ = uk_sizes(C, scale)
    ts = SizeTrajectory(sizes={g: int(s) for g, s in sizes.items()})
    if model is None:
        # the rounds model of uk.rounds_profile (@6) is @5's (same mating, ages, geography); @6
        # adds the size curve and coalescent founders, which the reduced run replaces by its own
        # sizes and independent founders, so @5's spec is used with those sizes
        P5 = profiles.population(U["profile"])
        ps = P5.spec(int(n0), int(seed), skip="pedigree_only")
        ps = ps.replace(target_sizes=ts, schedule=(PhaseSpec(generations=int(U["generations"])),))
    else:
        P5 = profiles.population(U["profile"])
        ps = P5.spec(int(n0), int(seed), skip="pedigree_only")
        ps = ps.replace(mating=model, target_sizes=ts, birth_years=None,
                        schedule=(PhaseSpec(generations=int(U["generations"])),))
    return Population.from_spec(ps)


UKB_YEAR_DECILES = (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971)
COHORT_KEYS = ("n", "PO", "FS", "deg2", "deg3", "deg2+3", "MZ", "related", "two_parent_ratio",
               "fs_groups", "fs_groups_3plus", "rdr_offspring",
               # degree 2 and 3 by pedigree relationship (per 10,000), and the absolute birth-year
               # gap of the cohort's degree-2 pairs (mean, SD, shares by bin)
               "deg2_HS", "deg2_AV", "deg2_GP", "deg2_other", "deg3_1C", "deg3_HAV", "deg3_other",
               "deg2_gap_mean", "deg2_gap_sd", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20_29",
               "deg2_gap_30p", "deg2_gap_20p")
DEG2_GAP_BINS = (("deg2_gap_0_9", 0, 10), ("deg2_gap_10_19", 10, 20), ("deg2_gap_20_29", 20, 30),
                 ("deg2_gap_30p", 30, np.inf), ("deg2_gap_20p", 20, np.inf))


def degree_detail(pop, fs, by) -> dict:
    """Degree-2 and degree-3 cohort pairs by pedigree relationship (per 10,000) and the
    degree-2 pairs' absolute birth-year gap."""
    from popstatgensim.cohort.relatedness import pair_types

    r = 1e4 / max(fs.n, 1)
    pi, pc = np.asarray(fs.pair_index), np.asarray(fs.pair_class)
    out = {}
    idx = np.unique(pi) if pi.size else pi
    gen = np.asarray(pop.individuals.generation)
    base = int(gen[idx].min()) - 5 if idx.size else None
    base = base if (base is not None and base >= 0) else None
    for deg, named in (("deg2", ("HS", "AV", "GP")), ("deg3", ("1C", "HAV"))):
        sel = pc == deg
        lab = (np.asarray(pair_types(pop.pedigree, pi[sel, 0], pi[sel, 1], base_generation=base)["label"])
               .astype(str) if sel.any() else np.zeros(0, str))
        for nm in named:
            out[f"{deg}_{nm}"] = float(np.sum(lab == nm)) * r
        out[f"{deg}_other"] = float(np.sum(~np.isin(lab, named))) * r
        if deg == "deg2":
            g = np.abs(by[pi[sel, 0]] - by[pi[sel, 1]])
            if g.size:
                out["deg2_gap_mean"] = float(g.mean())
                out["deg2_gap_sd"] = float(g.std(ddof=1)) if g.size > 1 else float("nan")
                for k, lo, hi in DEG2_GAP_BINS:
                    out[k] = float(np.mean((g >= lo) & (g < hi)))
    return out


def cohort_reading(C, pop, seed: int, draws: int, scale: float) -> list[dict]:
    """UK Biobank-like cohorts (``uk.ascertainment``) drawn from ``pop``: relative rates per
    10,000 on pedigree classes, yield, birth-year deciles, generations."""
    from popstatgensim import profiles
    from popstatgensim.cohort.calibration import cohort_stats
    from popstatgensim.cohort.family_structure import family_structure

    A = profiles.ascertainment(C["uk"]["ascertainment"])
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    latest = int((gen == gen.max()).sum())
    out = []
    for k in range(int(draws)):
        sc = A.sample(pop, seed=int(seed) * 1000 + 17 + k)
        fs = family_structure(sc.cohort, classify="pedigree")
        st = cohort_stats(fs)
        idx = np.asarray(sc.cohort.idx)
        row = {q: float(st[q]) for q in COHORT_KEYS if q in st}
        row["yield"] = float(st["n"]) / latest
        row.update(degree_detail(pop, fs, by))
        row["birth_year_deciles"] = np.quantile(by[idx], np.linspace(0, 1, 11)).round(2).tolist()
        g, c = np.unique(gen[idx], return_counts=True)
        row["by_generation"] = {str(int(a)): int(b) for a, b in zip(g, c)}
        out.append(row)
    return out


def mean_rows(rows: list[dict], keys=COHORT_KEYS + ("yield",)) -> dict:
    out = {}
    for q in keys:
        v = [r[q] for r in rows if q in r and r[q] is not None and not
             (isinstance(r[q], float) and math.isnan(r[q]))]
        if v:
            out[q] = float(np.mean(v))
            out[q + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    return out


def pop_reading(C, pop, *, kin: bool = True, gaps: bool = True) -> dict:
    """Population statistics by generation (aggregates)."""
    from popstatgensim import quantities as Q
    from stage_d import ne_by_generation

    G = int(pop.generation)
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    out = {"sizes": [int((gen == g).sum()) for g in range(G + 1)],
           "birth_year": [[round(float(by[gen == g].mean()), 2), round(float(by[gen == g].std()), 2)]
                          for g in range(G + 1)]}
    ctx = Q.QuantityContext(pop, None)

    def series(text, gens):
        m = Q.evaluate(pop, None, [{"quantity": text, "on": {"generation": list(gens)}}], context=ctx)[0]
        from popstatgensim.profiles.mating_fit.evaluate import _rows
        tab: dict = {}
        for g, c, v, s in _rows(m):
            tab.setdefault(str(c), {})[str(g)] = v
        return tab

    out["offspring_female"] = series("offspring_distribution(; sex=female, se=none)", range(0, G))
    out["offspring_male"] = series("offspring_distribution(; sex=male, se=none)", range(0, G))
    out["mother_age"] = series("parent_age(; sex=female, which=all, se=none)", range(0, G))
    out["father_age"] = series("parent_age(; sex=male, which=all, se=none)", range(0, G))
    out["mate_age_gap"] = series("mate_age_gap(; se=none)", range(0, G))
    out["multi_mate_mothers"] = series("multi_mate_parents(; sex=female, se=none)", range(0, G))
    out["sibship"] = series("sibship()", range(1, G + 1))
    if kin:
        out["kin_per_person"] = series(
            "kin_counts(; classes=[full_siblings, half_siblings, aunts_uncles_any, cousins_any, "
            "degree_2, degree_3], se=none)", [G - 1, G - 2])
    out["ne"] = ne_by_generation(pop)
    logs = []
    for e in pop.log[1:]:
        y = ((e.get("mating") or {}).get("yearly")) or {}
        b = ((e.get("mating") or {}).get("birth_years")) or {}
        logs.append({"generation": e["generation"], "fertility_level": y.get("fertility_level"),
                     "ever_mated": y.get("ever_mated"), "target": y.get("target"),
                     "births": y.get("births"), "mother_gap_below_14": b.get("mother_gap_below_14"),
                     "sd": b.get("sd"), "seconds": (e.get("timing") or {}).get("mating")})
    out["yearly_log"] = logs
    if gaps:
        from yearly_mating_scale import relative_gaps
        out["gaps"] = {str(g): relative_gaps(pop, g) for g in (G - 1, G - 2)}
    return out


def evaluate_uk(C, model, scale, seed, draws, *, kin=True, gaps=True) -> dict:
    t0 = time.time()
    pop = run_uk(C, model, scale, seed)
    t1 = time.time()
    rows = cohort_reading(C, pop, seed, draws, scale)
    pr = pop_reading(C, pop, kin=kin, gaps=gaps)
    return {"seed": seed, "scale": scale, "cohorts": rows, "cohort": mean_rows(rows),
            "population": pr, "run_s": t1 - t0, "read_s": time.time() - t1, "peak_gb": peak_gb()}


def nu_levels(ev) -> list[float]:
    return [r["fertility_level"] for r in ev["population"]["yearly_log"]]


# -- anchor --------------------------------------------------------------------------------------

def anchor_mean(C, values, sd, scale=0.05, seed=1) -> dict:
    """Founders' mean birth year that puts generation ``anchor.generation`` at ``anchor.year``:
    one run at a guess (the baseline's mean mother's age as the generation interval), then
    shifted by the miss (the run's interval is unchanged by a shift)."""
    A = C["uk"]["anchor"]
    g, year = int(A["generation"]), float(A["year"])
    L = float(values.get("_interval", 28.5))
    guess = year - g * L
    pop = run_uk(C, build_model(C, uk_values(C, values, sd=sd, mean=guess)), scale, seed)
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    got = float(by[gen == g].mean())
    interval = (got - float(by[gen == 0].mean())) / g
    return {"mean": guess + (year - got), "guess": guess, "realized_at_guess": got,
            "interval": interval}


def stage_anchor(C, a):
    vals = baseline_values(C)
    out = {}
    for arm, sd in (("A", 6.0), ("B", 10.0)):
        out[arm] = anchor_mean(C, vals, sd)
        say(f"anchor arm {arm} (sd {sd}): founders' mean {out[arm]['mean']:.2f}, interval "
            f"{out[arm]['interval']:.2f}")
    write(C, "anchor.json", out)


def anchored(C, arm):
    return read(C, "anchor.json")[arm]["mean"]


# -- three ways of meeting the target sizes ------------------------------------------------------

WAYS = {
    "a_fertility": None,                                           # the solve alone
    "b_propensity": [("propensity_first.peak", "logit")],          # share who ever mate
    "c_parity": [("fertility_by_parity.h1", "log"), ("fertility_by_parity.h2", "log"),
                 ("fertility_by_parity.h3", "log")],               # parity progression
}


def _tr(t, v):
    return math.log(v / (1 - v)) if t == "logit" else math.log(v)


def _itr(t, x):
    return 1 / (1 + math.exp(-x)) if t == "logit" else math.exp(x)


def way_changes(base: dict, way, offsets: dict[int, float]) -> dict[int, dict[str, float]]:
    out = {}
    for t, d in offsets.items():
        out[t] = {name: _itr(tr, _tr(tr, float(base[name])) + d) for name, tr in way}
    return out


def calibrate_way(C, base, way, scale, seed, iterations, adults) -> dict:
    """Per-generation offsets of ``way`` (on its transformed scale) so that the solved fertility
    level of each tail generation's adults stays at its value above the tail (the mean of the
    adults' generations before ``adults``): a secant iteration per generation."""
    offs = {t: 0.0 for t in adults}
    hist = []
    prev = None
    slope = {t: 1.5 for t in adults}       # d offset / d log(nu ratio), first guess
    for it in range(int(iterations) + 1):
        ov = overrides_for(C, base, way_changes(base, way, offs))
        pop = run_uk(C, build_model(C, base, ov), scale, seed)
        nus = [e["mating"]["yearly"]["fertility_level"] for e in pop.log[1:]]
        ref = float(np.mean(nus[:min(adults)]))
        lr = {t: math.log(nus[t] / ref) for t in adults}
        hist.append({"iteration": it, "offsets": dict(offs), "nu": nus, "nu_ref": ref,
                     "log_ratio": lr})
        say(f"   iteration {it}: offsets {[round(offs[t], 3) for t in adults]}, log(nu/nu_ref) "
            f"{[round(lr[t], 3) for t in adults]}")
        if it == int(iterations):
            break
        if prev is not None:
            for t in adults:
                dl = lr[t] - prev[1][t]
                if abs(dl) > 0.01:
                    s = -(offs[t] - prev[0][t]) / dl
                    if 0.2 < s < 20:
                        slope[t] = s
        prev = (dict(offs), lr)
        offs = {t: float(np.clip(offs[t] + slope[t] * lr[t], -4, 4)) for t in adults}
    return {"offsets": offs, "history": hist}


def stage_ways(C, a):
    W = C["ways"]
    vals = baseline_values(C)
    base = uk_values(C, vals, sd=6.0, mean=anchored(C, "A"))
    G = int(C["uk"]["generations"])
    first_tail = uk_sizes(C, 1.0)[2]["first_tail_generation"]
    adults = list(range(first_tail - 1, G))       # adults whose offspring are the tail
    path = out_path(C, "ways.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {}
    for name, way in WAYS.items():
        if name in res and res[name].get("done"):
            continue
        say(f"way {name}")
        cal = None
        ov = None
        if way is not None:
            cal = calibrate_way(C, base, way, W["scale"], W["seeds"][0], W["iterations"], adults)
            ov = overrides_for(C, base, way_changes(base, way, cal["offsets"]))
        evs = [evaluate_uk(C, build_model(C, base, ov), W["scale"], s, W["draws"])
               for s in W["seeds"]]
        allrows = [r for e in evs for r in e["cohorts"]]
        res[name] = {"calibration": cal, "overrides": ov, "evaluations": evs,
                     "cohort": mean_rows(allrows), "seed_means": [e["cohort"] for e in evs],
                     "done": True}
        c = res[name]["cohort"]
        say(f"  {name}: " + ", ".join(f"{k} {c[k]:.1f}" for k in ("PO", "FS", "deg2", "deg3", "MZ", "related")))
        write(C, "ways.json", res)


# -- cohort-level fit ----------------------------------------------------------------------------

def cohort_params(C, arm) -> list[dict]:
    """The cohort fit's parameters: ``cohort_fit.parameters`` (shares of the tail's size change
    carried by a way of ``ways``: its calibrated per-generation offsets times the share), plus,
    in arm B, the founders' birth-year spread."""
    ps = [dict(p) for p in C["cohort_fit"]["parameters"]]
    if arm == "B":
        ps.append(dict(C["cohort_fit"]["arm_B_sd"], name="founder_sd", kind="sd"))
    return ps


def cohort_model(C, arm, theta: dict, ways: dict, base_vals: dict, anchors: dict):
    sd = float(theta.get("founder_sd", 6.0))
    mean = anchors[arm]["mean"] if arm == "A" else anchor_for_sd(anchors, sd)
    base = uk_values(C, base_vals, sd=sd, mean=mean)
    if "remating" in theta:
        base = {**base, **remating_values(base_vals, float(theta["remating"]))}
    changes: dict[int, dict] = {}
    for p in C["cohort_fit"]["parameters"]:
        if p.get("kind") != "way_share":
            continue
        w = float(theta[p["name"]])
        way = WAYS[p["way"]]
        offs = {int(t): w * float(d) for t, d in ways[p["way"]]["calibration"]["offsets"].items()}
        for t, ch in way_changes(base, way, offs).items():
            changes.setdefault(t, {}).update(ch)
    ov = overrides_for(C, base, changes)
    return base, ov


REMATING_INPUTS = ("separation.peak", "separation.long_run", "propensity_again.level")


def remating_values(base_vals: dict, k: float) -> dict:
    """The re-mating path: separation (peak and long-run rate) and the again-mating rate all
    times ``k`` (``k = 1`` is the baseline)."""
    return {n: float(base_vals[n]) * float(k) for n in REMATING_INPUTS}


def stage_multimate(C, a):
    """One-dimensional sensitivity of the cohort's rates to the share of mothers with offspring
    by two or more mates, moved along the re-mating path (``remating_values``): the path's
    factor for each share in ``multimate.shares`` is found at constant size (generic founders),
    then the UK cohort is read there."""
    M = C["multimate"]
    vals = baseline_values(C)
    B = C["baseline"]
    S = MF.PopulationSetup(n=int(B["n"]), generations=int(B["generations"]))
    T = MF.target_set(B["targets"])
    probe = {}
    for k in M["probe"]:
        v = {**vals, **remating_values(vals, k)}
        pop = MF.simulate(S, parametrization(C).build(v), int(B["seeds"][0]))
        r = MF.measure(pop, T.without_trends(), S, seed=int(B["seeds"][0]))
        probe[str(k)] = r.value
        say(f"  remating x{k}: multi-mate mothers {r.value['multi_mate_mothers']:.4f}, "
            f"childless {r.value['childless']:.3f}, separated by 15 {r.value['separated_by_15']:.3f}")
    ks = np.array([float(k) for k in probe])
    sh = np.array([probe[k]["multi_mate_mothers"] for k in probe])
    order = np.argsort(sh)
    anchors = read(C, "anchor.json")
    base = uk_values(C, vals, sd=6.0, mean=anchors["A"]["mean"])
    out = {"probe": probe, "points": []}
    for share in M["shares"]:
        k = float(np.interp(math.log(share), np.log(sh[order]), ks[order]))
        v = {**base, **remating_values(vals, k)}
        evs = [evaluate_uk(C, build_model(C, v), M["scale"], s, M["draws"], gaps=False)
               for s in M["seeds"]]
        rows = [r for e in evs for r in e["cohorts"]]
        mm = [e["population"]["multi_mate_mothers"].get("share", {}) for e in evs]
        out["points"].append({"target_share": share, "k": k, "cohort": mean_rows(rows),
                              "seed_means": [e["cohort"] for e in evs],
                              "uk_multi_mate_by_generation": mm,
                              "kin_per_person": [e["population"].get("kin_per_person") for e in evs],
                              "sibship": [e["population"]["sibship"] for e in evs]})
        c = mean_rows(rows)
        say(f"  share {share} (x{k:.2f}): " + ", ".join(f"{q} {c[q]:.1f}" for q in ("PO", "FS", "deg2", "deg3", "related")))
        write(C, "multimate.json", out)


def anchor_for_sd(anchors, sd):
    """The anchor depends on the spread only through the realized interval; interpolate between
    the two measured arms (A at 6, B at 10)."""
    a, b = anchors["A"], anchors["B"]
    w = (sd - 6.0) / 4.0
    return a["mean"] + w * (b["mean"] - a["mean"])


TARGET_SETS = {"v1": "cohort_targets", "v2_corrected": "cohort_targets_corrected",
               "v2_gap": "cohort_targets_corrected_gap"}
# cohort fits reported: (target set, re-mating capped at cohort_fit.cap_share of multi-mate mothers)
VARIANTS = {"v1": ("v1", False), "v2_corrected": ("v2_corrected", False),
            "v1_cap5": ("v1", True), "v2_corrected_cap5": ("v2_corrected", True),
            "v2_gap": ("v2_gap", False)}


def remating_cap(C) -> float:
    """The re-mating factor giving ``cohort_fit.cap_share`` multi-mate mothers (``multimate``)."""
    share = float(C["cohort_fit"].get("cap_share", 0.05))
    pts = read(C, "multimate.json")["points"]
    return float(next(p["k"] for p in pts if abs(p["target_share"] - share) < 1e-9))


def cohort_targets(C, which: str = "v1"):
    return {k: v for k, v in C[TARGET_SETS[which]].items()}


def cohort_cost(C, stats: dict, which: str = "v1") -> float:
    return float(sum(((stats[k] - t["value"]) / t["tolerance"]) ** 2
                     for k, t in cohort_targets(C, which).items() if t.get("use", "fit") == "fit"))


def design_points(ps) -> list[dict]:
    """A central composite design over the parameters' ranges: the center, the axial points
    and the corners (``1 + 2p + 2^p`` points)."""
    import itertools

    lo = np.array([p["bounds"][0] for p in ps], float)
    hi = np.array([p["bounds"][1] for p in ps], float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    pts = [np.zeros(len(ps))]
    for i in range(len(ps)):
        for s in (-1, 1):
            e = np.zeros(len(ps))
            e[i] = s
            pts.append(e)
    pts += [np.array(x, float) for x in itertools.product((-1, 1), repeat=len(ps))]
    return [{p["name"]: float(c[i] + h[i] * u[i]) for i, p in enumerate(ps)} for u in pts]


def quad_features(ps, theta_list):
    lo = np.array([p["bounds"][0] for p in ps], float)
    hi = np.array([p["bounds"][1] for p in ps], float)
    U = np.array([[(t[p["name"]] - (lo[i] + hi[i]) / 2) / ((hi[i] - lo[i]) / 2)
                   for i, p in enumerate(ps)] for t in theta_list])
    cols = [np.ones(len(U))] + [U[:, i] for i in range(U.shape[1])]
    names = ["1"] + [p["name"] for p in ps]
    for i in range(U.shape[1]):
        for j in range(i, U.shape[1]):
            cols.append(U[:, i] * U[:, j])
            names.append(f"{ps[i]['name']}*{ps[j]['name']}")
    return np.column_stack(cols), names


def stage_cohort(C, a):
    """Cohort-level fit of one arm (``--arm A`` or ``B``): evaluate a central composite design
    (common seeds), fit a quadratic response surface per statistic, minimize the targets' cost
    on it within the bounds, then evaluate the minimizer at the fit's seeds and at fresh seeds."""
    from scipy.optimize import minimize

    arm = a.arm or "A"
    F = C["cohort_fit"]
    ways = read(C, "ways.json")
    anchors = read(C, "anchor.json")
    base_vals = baseline_values(C)
    ps = cohort_params(C, arm)
    path = out_path(C, f"cohort_{arm}.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {"design": []}
    keys = [k for k in cohort_targets(C)]
    shard = getattr(a, "shard", None)
    if shard:                          # one Slurm job's share of the design (``--shard k/n``)
        k_, n_ = (int(x) for x in shard.split("/"))
        path = out_path(C, f"cohort_{arm}.shard{k_}of{n_}.json")
        res = json.load(open(path)) if os.path.exists(path) else {"design": []}
    else:                              # merge the shards' design points, if any
        import glob

        have = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
        for f in sorted(glob.glob(out_path(C, f"cohort_{arm}.shard*of*.json"))):
            for d in json.load(open(f))["design"]:
                if json.dumps(d["theta"], sort_keys=True) not in have:
                    res["design"].append(d)
                    have.add(json.dumps(d["theta"], sort_keys=True))
    done = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
    for i_, th in enumerate(design_points(ps)):
        if json.dumps(th, sort_keys=True) in done or (shard and i_ % n_ != k_):
            continue
        base, ov = cohort_model(C, arm, th, ways, base_vals, anchors)
        rows = []
        for sd_ in F["seeds"]:
            rows += cohort_reading(C, run_uk(C, build_model(C, base, ov), F["scale"], sd_), sd_,
                                   F["draws"], F["scale"])
        st = mean_rows(rows)
        res["design"].append({"theta": th, "cohort": st, "rows": rows, "cost": cohort_cost(C, st)})
        say(f"  design {th}: " + ", ".join(f"{k} {st[k]:.1f}" for k in keys) + f"; cost {cohort_cost(C, st):.2f}")
        write(C, os.path.basename(path), res)
    if shard:
        return
    for d in res["design"]:            # (re)summarize from the stored rows
        d["cohort"] = mean_rows(d["rows"])
    thetas = [d["theta"] for d in res["design"]]
    X, names = quad_features(ps, thetas)
    surf = {}
    for k in COHORT_KEYS + ("yield",):
        if k == "n" or not all(k in d["cohort"] for d in res["design"]):
            continue
        y = np.array([d["cohort"][k] for d in res["design"]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        surf[k] = {"coef": dict(zip(names, coef.tolist())),
                   "rmse": float(np.sqrt(np.mean(resid ** 2)))}
    res["surface"] = surf

    def predict(th):
        Xp, _ = quad_features(ps, [th])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    res.setdefault("best_by_targets", {})
    cap = remating_cap(C)
    for variant, (which, capped) in VARIANTS.items():
        if variant in res["best_by_targets"]:
            continue
        bounds = [(p["bounds"][0], min(p["bounds"][1], cap)) if (capped and p.get("kind") == "remating")
                  else tuple(p["bounds"]) for p in ps]

        def obj(u, which=which):
            return cohort_cost(C, predict({p["name"]: float(v) for p, v in zip(ps, u)}), which)

        best = None
        for d in res["design"]:
            x0 = [min(max(d["theta"][p["name"]], b[0]), b[1]) for p, b in zip(ps, bounds)]
            r = minimize(obj, x0, bounds=bounds, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        th = {p["name"]: float(v) for p, v in zip(ps, best.x)}
        base, ov = cohort_model(C, arm, th, ways, base_vals, anchors)
        say(f"  [{variant}] surface minimum {th}: predicted "
            + ", ".join(f"{k} {predict(th)[k]:.1f}" for k in keys))
        fit_rows = []
        if F.get("verify_at_fit_seeds", True):
            for sd_ in F["seeds"]:
                fit_rows += cohort_reading(C, run_uk(C, build_model(C, base, ov), F["scale"], sd_), sd_,
                                           F["draws"], F["scale"])
        fresh = [int(s) + 500 for s in F["seeds"]] + [int(F["seeds"][-1]) + 501]
        oos_evs = [evaluate_uk(C, build_model(C, base, ov), F["scale"], s, F["draws"]) for s in fresh]
        oos_rows = [r for e in oos_evs for r in e["cohorts"]]
        res["best_by_targets"][variant] = {
            "targets": which, "remating_capped_at": cap if capped else None, "theta": th, "predicted": predict(th), "values": base, "overrides": ov,
            "at_fit_seeds": mean_rows(fit_rows), "out_of_seed": mean_rows(oos_rows),
            "out_of_seed_seed_means": [e["cohort"] for e in oos_evs],
            "out_of_seed_population": [e["population"] for e in oos_evs],
            "fresh_seeds": fresh, "cost_out_of_seed": cohort_cost(C, mean_rows(oos_rows), which),
            "cost_out_of_seed_other": {w: cohort_cost(C, mean_rows(oos_rows), w) for w in TARGET_SETS}}
        o = res["best_by_targets"][variant]["out_of_seed"]
        say(f"  arm {arm} [{variant}] out of seed: " + ", ".join(f"{k} {o[k]:.1f}" for k in keys))
        write(C, f"cohort_{arm}.json", res)
    res["best"] = res["best_by_targets"]["v1"]
    write(C, f"cohort_{arm}.json", res)


def stage_cohort_both(C, a):
    for arm in ("A", "B"):
        a.arm = arm
        stage_cohort(C, a)


# -- comparison and costs ------------------------------------------------------------------------

def fitted_arm(C, arm):
    """``(values, overrides)`` of a fitted arm (``cohort_<arm>.json``)."""
    from popstatgensim.profiles.mating_fit.fitted import overrides_from_json

    d = read(C, f"cohort_{arm}.json")
    return d["best"]["values"], overrides_from_json(d["best"]["overrides"])


def stage_export(C, a):
    """Write the fitted profile (both arms, provisional) into the package's
    ``profiles/data/mating_fits/<name>.json`` (`mating_fit.fitted_model` loads it)."""
    from popstatgensim.profiles.mating_fit.fitted import FITTED_DIR, FITTED_SCHEMA

    arms = {}
    for arm in ("A", "B"):
        if not os.path.exists(out_path(C, f"cohort_{arm}.json")):
            continue
        d = read(C, f"cohort_{arm}.json")
        b = d["best"]
        arms[arm] = {"theta": b["theta"], "values": b["values"], "overrides": b["overrides"],
                     "founders_birth_year": [b["values"]["founder_birth_year.mean"],
                                             b["values"]["founder_birth_year.sd"]],
                     "cohort_out_of_seed": b["out_of_seed"], "fresh_seeds": b["fresh_seeds"],
                     "cohort_yield": b["out_of_seed"].get("yield"),
                     "surface": d.get("surface"),
                     "by_targets": {w: {k: bt.get(k) for k in ("theta", "values", "overrides",
                                                              "out_of_seed", "cost_out_of_seed")}
                                    for w, bt in d.get("best_by_targets", {}).items()}}
    doc = {"schema": FITTED_SCHEMA, "name": C["name"], "status": "provisional",
           "date": time.strftime("%Y-%m-%d"),
           "note": ("PROVISIONAL first UK fit of the yearly model: rerun after the "
                    "dispersal refit with validation/mating_fit_uk/run.py all. Arms A and B differ in "
                    "the founders' birth-year spread, an open user decision; neither is the default "
                    "by decision, default_arm only names the one a bare call loads. Each arm's top-level "
                    "values are the fit to targets:ukb_family_counts@1; by_targets also holds the fit "
                    "to the corrected @2 (excess-relatives participants' pairs removed)."),
           "default_arm": "A",
           "parametrization": parametrization(C).to_dict(),
           "setup": {"uk": C["uk"], "cohort_targets": C["cohort_targets"],
                     "driver": "validation/mating_fit_uk/run.py", "config": C},
           "anchor": read(C, "anchor.json"), "arms": arms,
           "baseline_record": MF.MatingFitRecord.read(out_path(C, "baseline.json")).to_dict()}
    os.makedirs(FITTED_DIR, exist_ok=True)
    p = os.path.join(FITTED_DIR, f"{C['name']}.json")
    with open(p, "w") as f:
        json.dump(doc, f, indent=1, default=_json_default)
    say(f"wrote {p}")


def stage_compare(C, a):
    K = C["compare"]
    path = out_path(C, "compare.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {}
    models = {"rounds": lambda: None}
    for arm in ("A", "B"):
        if os.path.exists(out_path(C, f"cohort_{arm}.json")):
            models[f"yearly_{arm}"] = (lambda arm=arm: build_model(C, *fitted_arm(C, arm)))
    for name, mk in models.items():
        res.setdefault(name, {})
        for s in K["seeds"]:
            if str(s) in res[name]:
                continue
            say(f"compare {name} seed {s}")
            res[name][str(s)] = evaluate_uk(C, mk(), K["scale"], s, K["draws"])
            write(C, "compare.json", res)
    summ = {}
    for name, by in res.items():
        evs = list(by.values())
        seed_means = [e["cohort"] for e in evs]
        summ[name] = {"mean": mean_rows([r for e in evs for r in e["cohorts"]]),
                      "seed_spread": {q: float(np.std([m[q] for m in seed_means], ddof=1))
                                      for q in COHORT_KEYS if len(seed_means) > 1 and q in seed_means[0]},
                      "run_s": float(np.mean([e["run_s"] for e in evs])),
                      "peak_gb": float(max(e["peak_gb"] for e in evs))}
    write(C, "compare_summary.json", summ)


def stage_costs(C, a):
    """Seconds and peak memory of one run per model at each configured scale (one process each,
    so the peak is the run's own)."""
    import subprocess

    out = {}
    path = out_path(C, "costs.json")
    if a.resume and os.path.exists(path):
        out = json.load(open(path))
    for scale in C["costs"]["scales"]:
        for name in ["rounds"] + [f"yearly_{x}" for x in ("A", "B")
                                  if os.path.exists(out_path(C, f"cohort_{x}.json"))]:
            if scale >= 1.0 and name not in C["costs"].get("full_size_models", [name]):
                continue
            lim = C["costs"].get("max_local_gb")
            meas = sorted((float(k.split("@")[1]), v["peak_gb"]) for k, v in out.items()
                          if k.startswith(name + "@") and "peak_gb" in v)
            if lim and scale >= 1.0 and len(meas) >= 2:
                (s0, m0), (s1, m1) = meas[0], meas[-1]
                pred = m1 + (m1 - m0) / (s1 - s0) * (scale - s1)
                if pred > float(lim):
                    out[f"{name}@{scale}"] = {"skipped": f"predicted peak {pred:.1f} GB (linear in "
                                              f"scale from {s0} and {s1}) over the local limit {lim} GB"}
                    say(f"cost run {name}@{scale} skipped: predicted {pred:.1f} GB")
                    write(C, "costs.json", out)
                    continue
            key = f"{name}@{scale}"
            if key in out:
                continue
            cmd = [sys.executable, __file__, "_cost", "--config", a.config, "--arm", f"{name},{scale}"] \
                + [x for kv in a.set for x in ("--set", kv)]
            say("cost run: " + key)
            r = subprocess.run(cmd, capture_output=True, text=True)
            line = [x for x in r.stdout.splitlines() if x.startswith("COST ")]
            out[key] = json.loads(line[-1][5:]) if line else {
                "error": f"exit {r.returncode}" + (" (killed: out of memory?)" if r.returncode in (-9, 137) else "")
                + ": " + r.stderr[-2000:]}
            write(C, "costs.json", out)


def stage_cost_one(C, a):
    name, scale = a.arm.split(",")
    scale = float(scale)
    model = None if name == "rounds" else build_model(C, *fitted_arm(C, name.split("_")[1]))
    t0 = time.time()
    pop = run_uk(C, model, scale, 1)
    wall = time.time() - t0
    per = [((e.get("timing") or {}).get("mating")) for e in pop.log[1:]]
    sizes = [int(x) for x in pop.individuals.generation_sizes]
    print("COST " + json.dumps({"wall_s": wall, "mating_s_by_generation": per, "sizes": sizes,
                                "s_per_generation": wall / max(1, len(sizes) - 1),
                                "peak_gb": peak_gb()}), flush=True)


#: ONS completed family size (mating.presets.ONS_FAMILY_SIZE), women born 1920-1940: the
#: per-cohort check of the adults of generation 6 (born around 1926, the k = 2 generation).
ONS_CHECK_NOTE = ("Check against ONS (Childbearing for women born in different years, 2018): women "
                  "born 1920-1940 (the adults of generation 6) were 11-21% childless (simple mean of the "
                  "cohorts 0.145; weighted to participants' mothers 0.175) with a mean of 2.0-2.4 children.")


# -- report --------------------------------------------------------------------------------------

def _f(v, d=1):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def _tail_series(ev_list, key, comp, gens):
    vals = []
    for g in gens:
        xs = [e["population"][key].get(comp, {}).get(str(g)) for e in ev_list]
        xs = [x for x in xs if x is not None]
        vals.append(float(np.mean(xs)) if xs else None)
    return vals


def stage_report(C, a):
    """Markdown tables of every stage that has run (printed and written to ``report.md``)."""
    L = []
    T = cohort_targets(C)
    keys = ["PO", "FS", "deg2", "deg3", "MZ", "related"]
    if os.path.exists(out_path(C, "baseline.json")):
        rec = MF.MatingFitRecord.read(out_path(C, "baseline.json"))
        L += ["## Baseline (constant size)", "",
              "| target | value | tolerance | fitted | out-of-seed (SD over seeds) | z out-of-seed | use |",
              "|---|---|---|---|---|---|---|"]
        for r in rec.table():
            L.append(f"| {r['id']} | {r['target']:.4g} | {r['tolerance']:.3g} | {_f(r.get('fitted'), 4)} | "
                     f"{_f(r.get('out_of_seed'), 4)} ({_f(r.get('out_of_seed_sd'), 4)}) | "
                     f"{_f(r.get('out_of_seed_z'), 2)} | {r['use']} |")
        L += ["", "Fitted inputs: " + ", ".join(f"{k} = {v:.4g}" for k, v in rec.doc["inputs"][0]["fitted"].items()), ""]
        L += ["| input | value | SE (transformed) | identified | moves most |", "|---|---|---|---|---|"]
        for r in rec.doc.get("sensitivity") or []:
            mv = ", ".join(f"{m['target']} {m['d_stat_dx']:+.3g}" for m in (r.get("moves") or []))
            iv = r.get("interval")
            L.append(f"| {r.get('parameter')} | {_f(r.get('value'), 4)}"
                     + (f" ({iv[0]:.3g}-{iv[1]:.3g})" if iv else "")
                     + f" | {_f(r.get('se_x'), 3)} | {r.get('identified')} | {mv} |")
        L.append("")
    if os.path.exists(out_path(C, "ways.json")):
        W = read(C, "ways.json")
        G = int(C["uk"]["generations"])
        L += ["## Three ways of meeting the tail's sizes (arm A spread, scale "
              f"{C['ways']['scale']}, seeds {C['ways']['seeds']}, {C['ways']['draws']} cohorts each)", "",
              "| way | " + " | ".join(keys) + " | yield |", "|---" * (len(keys) + 2) + "|",
              "| UK Biobank | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | |",
              "| UK Biobank, excess-relatives excluded (draft v2) | "
              + " | ".join(_f(cohort_targets(C, "v2_corrected")[k]["value"]) for k in keys) + " | |"]
        for name, r in W.items():
            c = r["cohort"]
            L.append(f"| {name} | " + " | ".join(f"{_f(c.get(k))} ({_f(c.get(k + '_sd'))})" for k in keys)
                     + f" | {_f(c.get('yield'), 4)} |")
        gens = list(range(0, G))
        L += ["", "Per adults' generation (0 = founders; tail made by adults 2-7): childless women, "
              "offspring per woman, ever mated, fertility level, full siblings per child (of the next generation)", ""]
        for name, r in W.items():
            ev = r["evaluations"]
            ch = _tail_series(ev, "offspring_female", "0", gens)
            mn = _tail_series(ev, "offspring_female", "mean", gens)
            fsp = _tail_series(ev, "sibship", "fs_per", [g + 1 for g in gens])
            em = [float(np.mean([e["population"]["yearly_log"][g]["ever_mated"] for e in ev])) for g in gens]
            nu = [float(np.mean([e["population"]["yearly_log"][g]["fertility_level"] for e in ev])) for g in gens]
            L.append(f"- {name}: childless {[_f(x, 3) for x in ch]}; mean {[_f(x, 2) for x in mn]}; "
                     f"ever mated {[_f(x, 3) for x in em]}; nu {[_f(x, 3) for x in nu]}; FS per child {[_f(x, 2) for x in fsp]}")
            if r.get("calibration"):
                L.append(f"  calibration: log(nu / nu above the tail) at the last iteration "
                         f"{[round(x, 3) for x in r['calibration']['history'][-1]['log_ratio'].values()]}")
                L.append(f"  offsets {[round(x, 3) for x in r['calibration']['offsets'].values()]}")
        L += ["", ONS_CHECK_NOTE, ""]
    if os.path.exists(out_path(C, "multimate.json")):
        M = read(C, "multimate.json")
        L += ["## Multi-partner fertility (re-mating path, arm A, no tail deviation)", "",
              "probe at constant size: " + "; ".join(
                  f"x{k}: multi-mate {v['multi_mate_mothers']:.3f}, childless {v['childless']:.3f}, "
                  f"separated by 15 {v['separated_by_15']:.3f}" for k, v in M["probe"].items()), "",
              "| multi-mate share (k) | " + " | ".join(keys) + " | half siblings per person (gen 7) |",
              "|---" * (len(keys) + 2) + "|"]
        for pt in M["points"]:
            c = pt["cohort"]
            hs = np.mean([k_["half_siblings"]["7"] for k_ in pt["kin_per_person"] if k_])
            L.append(f"| {pt['target_share']} (x{pt['k']:.2f}) | "
                     + " | ".join(f"{_f(c.get(k))} ({_f(c.get(k + '_sd'))})" for k in keys) + f" | {hs:.3f} |")
        L.append("")
    for arm in ("A", "B"):
        if not os.path.exists(out_path(C, f"cohort_{arm}.json")):
            continue
        R_ = read(C, f"cohort_{arm}.json")
        L += [f"## Cohort fit, arm {arm}", "", "| design point | " + " | ".join(keys) + " | cost |",
              "|---" * (len(keys) + 2) + "|"]
        for d in R_["design"]:
            L.append(f"| {', '.join(f'{k}={v:.2f}' for k, v in d['theta'].items())} | "
                     + " | ".join(_f(d["cohort"].get(k)) for k in keys) + f" | {d['cost']:.2f} |")
        for which, b in (R_.get("best_by_targets") or {}).items():
            L.append(f"[fit to {which}]")
            L += ["", f"Best {b['theta']}: predicted " + ", ".join(f"{k} {_f(b['predicted'].get(k))}" for k in keys)
                  + "; at fit seeds " + ", ".join(f"{k} {_f(b['at_fit_seeds'].get(k))}" for k in keys)
                  + "; out of seed " + ", ".join(f"{k} {_f(b['out_of_seed'].get(k))}" for k in keys)
                  + f"; cost out of seed {b['cost_out_of_seed']:.2f}", ""]
            L.append("Surface (linear terms, units per half range): " + "; ".join(
                f"{k}: " + ", ".join(f"{n} {v:+.1f}" for n, v in R_["surface"][k]["coef"].items()
                                     if n != "1" and "*" not in n) for k in keys if k in R_["surface"]))
            L.append("")
    L += _variant_report(C)
    if os.path.exists(out_path(C, "compare_summary.json")):
        S = read(C, "compare_summary.json")
        L += [f"## Comparison (scale {C['compare']['scale']}, seeds {C['compare']['seeds']})", "",
              "| model | " + " | ".join(keys) + " | yield | cohort n |", "|---" * (len(keys) + 3) + "|",
              "| UK Biobank | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | | |",
              "| UK Biobank, excess-relatives excluded (draft v2) | "
              + " | ".join(_f(cohort_targets(C, "v2_corrected")[k]["value"]) for k in keys) + " | | |"]
        for name, r in S.items():
            m, sp = r["mean"], r["seed_spread"]
            L.append(f"| {name} | " + " | ".join(f"{_f(m.get(k))} ({_f(sp.get(k))})" for k in keys)
                     + f" | {_f(m.get('yield'), 4)} | {_f(m.get('n'), 0)} |")
        L.append("")
    if os.path.exists(out_path(C, "costs.json")):
        K = read(C, "costs.json")
        L += ["## Costs (one core)", "", "| run | s per generation | wall s | peak GB | sizes |", "|---|---|---|---|---|"]
        for k, r in K.items():
            if "error" in r or "skipped" in r:
                L.append(f"| {k} | {r.get('skipped') or r.get('error', 'error')[:200]} | | | |")
                continue
            L.append(f"| {k} | {r['s_per_generation']:.1f} | {r['wall_s']:.0f} | {r['peak_gb']:.2f} | "
                     f"{r['sizes'][0]}-{max(r['sizes'])} |")
    txt = "\n".join(L)
    print(txt)
    with open(out_path(C, "report.md"), "w") as f:
        f.write(txt + "\n")


UKB_DEG2_GAP = {"deg2_gap_0_9": 0.307, "deg2_gap_10_19": 0.432, "deg2_gap_20_29": 0.261,
                "deg2_gap_30p": 0.0001, "deg2_gap_mean": 14.31, "deg2_gap_sd": 7.34}
DETAIL = ["deg2_HS", "deg2_AV", "deg2_GP", "deg2_other", "deg3_1C", "deg3_HAV", "deg3_other"]
GAPS = ["deg2_gap_mean", "deg2_gap_sd", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20_29", "deg2_gap_30p"]


def _pop_mean(pops, path, default=None):
    vals = []
    for p in pops:
        x = p
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
            if x is None:
                break
        if x is not None:
            vals.append(float(x))
    return float(np.mean(vals)) if vals else default


def _variant_report(C) -> list[str]:
    """Every arm's cohort fits (variants: target set, re-mating free or capped) out of seed, the
    degree-2/3 decomposition and degree-2 birth-year gaps beside rounds and UK Biobank, and the
    birth-year tables."""
    rows = []
    for arm in ("A", "B"):
        if os.path.exists(out_path(C, f"cohort_{arm}.json")):
            for v, b in (read(C, f"cohort_{arm}.json").get("best_by_targets") or {}).items():
                rows.append((arm, v, b))
    if not rows:
        return []
    keys = ["PO", "FS", "deg2", "deg3", "related"]
    L = ["## Cohort fits by variant (out of seed: fresh seeds, mean over seeds and draws; SD over draws)", "",
         "Variants: v1 = UK Biobank as published; v2_corrected = excess-relatives pairs removed; "
         "_cap5 = re-mating bounded at 5% multi-mate mothers; v2_gap = v2 plus the degree-2 "
         "birth-year gap bins.", "",
         "| arm | variant | share_propensity | remating | founder SD | multi-mate mothers (gen 6) | "
         + " | ".join(keys) + " | cost v1 | cost v2 | cost v2+gap |", "|---" * (len(keys) + 9) + "|"]
    for name in ("v1", "v2_corrected"):
        T = cohort_targets(C, name)
        L.append(f"| UK Biobank | {name} | | | | | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | | | |")
    for arm, v, b in rows:
        th, o, pops = b["theta"], b["out_of_seed"], b.get("out_of_seed_population") or []
        mm = _pop_mean(pops, ["multi_mate_mothers", "share", "6"])
        co = b.get("cost_out_of_seed_other", {})
        L.append(f"| {arm} | {v} | {_f(th.get('share_propensity'), 2)} | {_f(th.get('remating'), 2)} | "
                 f"{_f(th.get('founder_sd', 6.0), 2)} | {_f(mm, 3)} | "
                 + " | ".join(f"{_f(o.get(k))} ({_f(o.get(k + '_sd'))})" for k in keys)
                 + f" | {_f(co.get('v1'), 2)} | {_f(co.get('v2_corrected'), 2)} | {_f(co.get('v2_gap'), 2)} |")
    S = read(C, "compare_summary.json") if os.path.exists(out_path(C, "compare_summary.json")) else {}
    L += ["", "### Degree 2 and 3 by relationship (per 10,000) and the degree-2 pairs' birth-year gap", "",
          "| source | " + " | ".join(DETAIL + GAPS) + " |", "|---" * (len(DETAIL) + len(GAPS) + 1) + "|",
          "| UK Biobank (excess removed; no subtype labels) | " + " | ".join("" for _ in DETAIL) + " | "
          + " | ".join(_f(UKB_DEG2_GAP[k], 3) for k in GAPS) + " |"]
    for name, r in S.items():
        m = r["mean"]
        L.append(f"| compare: {name} (v1 fit for yearly) | " + " | ".join(_f(m.get(k)) for k in DETAIL) + " | "
                 + " | ".join(_f(m.get(k), 3) for k in GAPS) + " |")
    for arm, v, b in rows:
        o = b["out_of_seed"]
        L.append(f"| arm {arm} {v} | " + " | ".join(_f(o.get(k)) for k in DETAIL) + " | "
                 + " | ".join(_f(o.get(k), 3) for k in GAPS) + " |")
    L += ["", "### Birth years (out of seed, generation 7 = cohort's main generation, 6 = its parents)", ""]
    for arm, v, b in rows:
        if v not in ("v1", "v2_corrected"):
            continue
        pops = b.get("out_of_seed_population") or []
        g = {}
        for gen in ("7", "6"):
            for cls in ("mother_offspring", "father_offspring", "full_siblings", "half_siblings",
                        "avuncular", "grandparent_grandchild", "first_cousins"):
                for st in ("mean", "mean_abs", "sd", "below_14"):
                    val = _pop_mean(pops, ["gaps", gen, cls, st])
                    if val is not None:
                        g[(gen, cls, st)] = val
        L.append(f"- arm {arm} {v}: " + "; ".join(
            f"gen {gen} {cls} {st} {val:.3g}" for (gen, cls, st), val in g.items()))
    if os.path.exists(out_path(C, "compare.json")):
        L += ["", "Cohort birth-year deciles (compare stage; yearly arms at their v1 fit)", "",
              "| source | " + " | ".join(f"q{10 * i}" for i in range(11)) + " |", "|---" * 12 + "|"]
        L.append("| UK Biobank | " + " | ".join(str(x) for x in C["uk"].get("ukb_year_quantiles", [])) + " |")
        for name, by in read(C, "compare.json").items():
            dec = np.mean([r["birth_year_deciles"] for e in by.values() for r in e["cohorts"]], axis=0)
            L.append(f"| {name} | " + " | ".join(f"{x:.1f}" for x in dec) + " |")
    return L


STAGES = {"report": stage_report, "baseline": stage_baseline, "anchor": stage_anchor, "ways": stage_ways,
          "multimate": stage_multimate, "cohort": stage_cohort, "cohort_both": stage_cohort_both, "compare": stage_compare, "export": stage_export, "costs": stage_costs, "_cost": stage_cost_one}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=sorted(STAGES) + ["all"])
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="cohort stage: evaluate only design points i with i %% N == K into "
                         "cohort_<arm>.shardKofN.json (one Slurm job each); a later run without "
                         "--shard merges them and fits")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=YAML",
                    help="override a config entry by dotted key, e.g. --set compare.scale=1.0 "
                         "--set 'compare.seeds=[101,102,103,104,105,106,107,108]' --set out=/path")
    a = ap.parse_args()
    C = load_config(a.config)
    for kv in a.set:
        key, val = kv.split("=", 1)
        *path, last = key.split(".")
        d = C
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    os.makedirs(C["out"], exist_ok=True)
    t0 = time.time()
    if a.stage == "all":
        for s in ORDER:
            STAGES[s](C, a)
    else:
        STAGES[a.stage](C, a)
    say(f"{a.stage} done in {time.time() - t0:.0f} s, peak {peak_gb():.2f} GB")


ORDER = ["baseline", "anchor", "ways", "multimate", "cohort_both", "compare", "costs", "export", "report"]

if __name__ == "__main__":
    main()
