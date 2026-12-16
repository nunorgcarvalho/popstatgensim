"""Per-generation cohort yields of simulation:ukb_like@6 (and the yearly model's provisional UK
fit): measure them, then check that a cohort of a requested size comes out at that size under a
flat and under the census-shaped (England and Wales births, D-0174) size tail. See README.md.

Reduced populations (local runs): the last ``--generations`` generations of the profile's size
trajectory (relative sizes ``s_g`` taken at the profile's own sizing of a 20,000 cohort), scaled so
that the latest generation has the size asked for, with independent founders at the first of
them (as validation/mating_fit_uk/run.py does). The ascertainment only recruits generations
0, -1 and -2 (birth window 1937-1970; the latest generation's mean birth year is 1985), which lie
inside the 6-generation tail, so the generations above the tail matter only as ancestors.

    python validation/cohort_yields/run.py measure --model rounds --tail ew_births --out DIR
    python validation/cohort_yields/run.py check --model rounds --n-cohort 2500 --out DIR
    python validation/cohort_yields/run.py measure --model yearly_A ...   # the yearly fit

Outputs are JSON (aggregates only).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

from popstatgensim import profiles
from popstatgensim.profiles.build import size_from_generation_yields, size_from_yield

REF_COHORT = 20_000
UKB_YEAR_DECILES = (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971)
SIM = "simulation:ukb_like@6"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def simulation(tail: str):
    """``ukb_like@6`` with the births tail (its own) or a flat tail."""
    sim = profiles.simulation(SIM)
    if tail == "flat":
        sc = dict(sim.population_profile.params()["size_curve"])
        sc["tail_shape"] = None
        sim = sim.modify(population={"size_curve": sc})
    return sim


def reference_shape(sim, generations: int) -> dict[int, float]:
    """``s_g`` of the last ``generations`` + 1 generations (founders included) at the profile's
    sizing of a 20,000 cohort with version 5's single yield (the sizing the stage 2 and mating-fit
    runs used)."""
    n_ref = size_from_yield(REF_COHORT, 0.0272)
    rel = sim.population_profile.relative_sizes(n_ref)
    return {g: rel[g] for g in range(-generations, 1)}


def yearly_model(arm: str, tail: str):
    from popstatgensim.profiles import mating_fit as MF

    # the per-generation overrides absorb the births tail's size changes; a flat trajectory
    # runs the arm's baseline rules (constant size)
    return MF.fitted_model("uk_yearly_provisional", arm=arm, with_overrides=(tail != "flat"))


def build(sim, n_latest: int, seed: int, generations: int, model=None):
    """The reduced population (module notes), pedigree only."""
    from popstatgensim.population.size import SizeTrajectory
    from popstatgensim.simulation.population import Population
    from popstatgensim.study.spec import PhaseSpec

    shape = reference_shape(sim, generations)
    sizes = {g: max(2, int(round(s * n_latest))) for g, s in shape.items()}
    sizes[0] = int(n_latest)
    n0 = sizes[-generations]
    ts = SizeTrajectory(sizes={str(g + generations): int(n) for g, n in sizes.items() if g > -generations})
    P = sim.population_profile.modify(founders="independent", coalescent=None, size_curve=None)
    from popstatgensim.genome.map import GenomeMap

    # a token genome: pedigree only, the genealogy does not read it
    ps = P.spec(int(n0), int(seed), skip="pedigree_only", genome=GenomeMap.human_like(200))
    ps = ps.replace(target_sizes=ts, schedule=(PhaseSpec(generations=int(generations)),))
    if model is not None:
        ps = ps.replace(mating=model, birth_years=None)
    return Population.from_spec(ps), sizes


def read_cohorts(sim, pop, seed: int, draws: int) -> dict:
    """Per draw: cohort size, members and yield by generation (from the latest, 0), birth-year
    deciles. Plus each recruited generation's birth-year distribution in the population."""
    A = sim.ascertainment_profile
    gen = np.asarray(pop.individuals.generation)
    rel = gen - gen.max()
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    gsize = {int(g): int(n) for g, n in zip(*np.unique(rel, return_counts=True))}
    rows = []
    for k in range(int(draws)):
        sc = A.sample(pop, seed=int(seed) * 1000 + 17 + k)
        idx = np.asarray(sc.cohort.idx)
        g, c = np.unique(rel[idx], return_counts=True)
        counts = {int(a): int(b) for a, b in zip(g, c)}
        rows.append({"n": int(idx.size), "by_generation": counts,
                     "yield_by_generation": {g: counts[g] / gsize[g] for g in counts},
                     "yield_latest": idx.size / gsize[0],
                     "birth_year_deciles": np.quantile(by[idx], np.linspace(0, 1, 11)).round(2)
                     .tolist()})
    # birth years of each generation that the window can reach, and the share of the population
    # born 1937-1970 by generation (the "implied" split below uses them)
    years = np.arange(1937, 1971)
    gens = sorted({g for r in rows for g in r["by_generation"]} | {0, -1, -2, -3}, reverse=True)
    per_year = {g: np.bincount(np.clip(np.floor(by[rel == g]).astype(int) - 1937, -1, 34) + 1,
                               minlength=36)[1:35].tolist() for g in gens}
    gstats = {g: {"size": gsize.get(g, 0),
                  "birth_year_mean": float(by[rel == g].mean()) if gsize.get(g) else None,
                  "birth_year_sd": float(by[rel == g].std()) if gsize.get(g) else None,
                  "in_window": int(np.sum((rel == g) & (by >= 1937) & (by < 1971)))}
              for g in gens}
    return {"rows": rows, "generation_sizes": gsize, "generations": gstats,
            "births_by_year": {"years": years.tolist(), "by_generation": per_year}}


def implied_split(births_by_year: dict) -> dict:
    """Share of a cohort with UK Biobank's birth-year distribution (deciles, uniform within) that
    each generation would supply, given who is born in each year: sum_y t(y) P(g | y)."""
    qs = np.asarray(UKB_YEAR_DECILES, float)
    years = np.asarray(births_by_year["years"])
    cdf = np.interp(np.append(years, years[-1] + 1), qs, np.linspace(0, 1, qs.size))
    t = np.diff(cdf)
    B = {int(g): np.asarray(v, float) for g, v in births_by_year["by_generation"].items()}
    tot = sum(B.values())
    return {g: float(np.sum(t * np.where(tot > 0, b / np.maximum(tot, 1), 0.0))) for g, b in B.items()}


def model_of(name: str, tail: str):
    if name == "rounds":
        return None
    return yearly_model(name.split("_", 1)[1], tail)


def stage_measure(a):
    sim = simulation(a.tail)
    n_latest = int(a.n_latest)
    out = {"what": "measure", "model": a.model, "tail": a.tail, "n_latest": n_latest,
           "generations": a.generations, "draws": a.draws, "seeds": a.seeds, "runs": []}
    for seed in a.seeds:
        t0, c0 = time.time(), cpu_s()
        pop, sizes = build(sim, n_latest, seed, a.generations, model_of(a.model, a.tail))
        t1, c1 = time.time(), cpu_s()
        r = read_cohorts(sim, pop, seed, a.draws)
        r.update(seed=seed, target_sizes={str(g): n for g, n in sizes.items()},
                 build_wall_s=t1 - t0, build_cpu_s=c1 - c0, read_cpu_s=cpu_s() - c1,
                 peak_gb=peak_gb())
        out["runs"].append(r)
        say(f"{a.model} {a.tail} seed {seed}: n {[x['n'] for x in r['rows']]}, by generation "
            f"{r['rows'][0]['by_generation']}, cpu {c1 - c0:.0f}+{cpu_s() - c1:.0f} s, "
            f"peak {peak_gb():.2f} GB")
        del pop
    out["summary"] = summarize_measure(out)
    write(a.out, f"measure_{a.model}_{a.tail}.json", out)
    say(json.dumps(out["summary"], indent=1))


def summarize_measure(out) -> dict:
    """Mean and standard error over seeds (draws averaged within a seed first) of each y_g and
    of the realized size relative to the latest generation."""
    per_seed = []
    for r in out["runs"]:
        gs = sorted({g for x in r["rows"] for g in x["yield_by_generation"]}, reverse=True)
        per_seed.append({"y": {g: float(np.mean([x["yield_by_generation"].get(g, 0.0)
                                                  for x in r["rows"]])) for g in gs},
                         "s": {g: r["generation_sizes"][g] / r["generation_sizes"][0]
                               for g in r["generation_sizes"]},
                         "latest": float(np.mean([x["yield_latest"] for x in r["rows"]])),
                         "implied": implied_split(r["births_by_year"]),
                         "split": {g: float(np.mean([x["by_generation"].get(g, 0) / x["n"]
                                                     for x in r["rows"]])) for g in gs}})
    gs = sorted({g for p in per_seed for g in p["y"]}, reverse=True)

    def ms(vals):
        v = np.asarray(vals, float)
        return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None]

    return {"y_g": {str(g): ms([p["y"].get(g, 0.0) for p in per_seed]) for g in gs},
            "realized_s_g": {str(g): ms([p["s"].get(g, 0.0) for p in per_seed]) for g in gs},
            "cohort_over_latest": ms([p["latest"] for p in per_seed]),
            "split": {str(g): ms([p["split"].get(g, 0.0) for p in per_seed]) for g in gs},
            "implied_split_ukb_years": {str(g): ms([p["implied"].get(g, 0.0) for p in per_seed])
                                        for g in gs},
            "birth_year_deciles": np.mean([x["birth_year_deciles"] for r in out["runs"]
                                           for x in r["rows"]], axis=0).round(2).tolist(),
            "generation_birth_years": {
                str(g): [float(np.mean([r["generations"][g]["birth_year_mean"]
                                        for r in out["runs"]])),
                         float(np.mean([r["generations"][g]["birth_year_sd"]
                                        for r in out["runs"]]))]
                for g in gs}}


def stage_check(a):
    """Request a cohort of ``n_cohort``: size the latest generation from the yields under each
    trajectory, build, draw, compare."""
    ys = {int(g): float(v) for g, v in json.loads(a.yields).items()} if a.yields else None
    out = {"what": "check", "model": a.model, "n_cohort": a.n_cohort, "generations": a.generations,
           "draws": a.draws, "seeds": a.seeds, "yields": ys, "tails": {}}
    for tail in a.tails:
        sim = simulation(tail)
        if ys is None:
            n_latest = sim.population_size(int(a.n_cohort))
            used = {str(g): v for g, v in sim.generation_yields.items()}
        else:
            rel = sim.population_profile.relative_sizes(size_from_yield(REF_COHORT, 0.0272))
            n_latest = size_from_generation_yields(int(a.n_cohort), ys, rel)
            used = {str(g): v for g, v in ys.items()}
        res = {"n_latest": n_latest, "yields_used": used, "runs": []}
        for seed in a.seeds:
            c0 = cpu_s()
            pop, sizes = build(sim, n_latest, seed, a.generations, model_of(a.model, tail))
            r = read_cohorts(sim, pop, seed, a.draws)
            r.update(seed=seed, cpu_s=cpu_s() - c0, peak_gb=peak_gb())
            res["runs"].append(r)
            say(f"check {a.model} {tail} seed {seed}: N_latest {n_latest}, n "
                f"{[x['n'] for x in r['rows']]} (asked {a.n_cohort})")
            del pop
        ns = np.array([np.mean([x["n"] for x in r["rows"]]) for r in res["runs"]])
        res["realized_mean"] = float(ns.mean())
        res["realized_se"] = float(ns.std(ddof=1) / np.sqrt(ns.size)) if ns.size > 1 else None
        res["ratio"] = float(ns.mean() / a.n_cohort)
        res["summary"] = summarize_measure({"runs": res["runs"]})
        out["tails"][tail] = res
        say(f"{a.model} {tail}: asked {a.n_cohort}, realized {res['realized_mean']:.0f} "
            f"(SE {res['realized_se']}), ratio {res['ratio']:.3f}")
    write(a.out, f"check_{a.model}_{a.n_cohort}{a.tag}.json", out)


def write(d, name, obj):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    say(f"wrote {p}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["measure", "check"])
    ap.add_argument("--model", default="rounds", help="rounds, yearly_A or yearly_B")
    ap.add_argument("--tail", default="ew_births", choices=["ew_births", "flat"])
    ap.add_argument("--tails", nargs="+", default=["ew_births", "flat"])
    ap.add_argument("--n-latest", type=int, default=73_530)
    ap.add_argument("--n-cohort", type=int, default=2500)
    ap.add_argument("--yields", default=None, help="JSON {g: y_g}; default: the profile's")
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="/n/scratch/users/n/nur479/cohort_yields")
    a = ap.parse_args(argv)
    {"measure": stage_measure, "check": stage_check}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
