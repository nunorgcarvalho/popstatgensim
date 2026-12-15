"""Deep-time stage 2, step D: the UK-like population on the fitted size curve, pedigree only.

The run-in is ``--runin`` generations on the provisional curve F4 (stage A; Ne 610k over the
last 20 generations, 338k at 60, 24k at 120, Tennessen's 9,279 at 204.6), census = Ne / 0.82,
founders the census at the hand-off; its last ``--tail`` generations follow England and Wales
births per generation scaled so the latest generation is n / yield (D-0174, ``--tail-shape
ew_births``), or are flat at n / yield (``--tail-shape flat``, for comparison). Token genome
(200 sites on the human-like map; the pedigree does not depend on the genome), mating and
geography of ``simulation:ukb_like@5`` (the rounds model, through ``target_sizes``).

Measured (aggregates only):

* realized size of every generation against its target;
* Ne / N of every generation (exact one-generation rate, as stage 1b's ``ne_pedigree.py``):
  above the tail and in it;
* children per couple and per parent by generation; full-sibship sizes of generation -1;
* first and second cousins (full or half, not closer) per member of a random sample of
  generation -1 (the cohort's main generation), and full siblings;
* the UK Biobank-like cohort drawn by the profile's ascertainment, tabulated as the family
  targets are (``cohort_stats``; KING classes from exact IBD on the token genome's map),
  against ``targets:ukb_family_counts@1``; and its realized yield.

Run: ``python stage_d.py --n-cohort 20000 --tail-shape ew_births --seed 1 --out DIR``.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time

import numpy as np

F4 = [[0.0, 610085.19120746], [20.0, 610085.19120746], [60.0, 337515.84660502657],
      [120.0, 24299.847668656403], [204.6, 9279.212349452768]]
PROFILE = "simulation:ukb_like@5"


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def build(a):
    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.founders import histories as H
    from popstatgensim.simulation.population import Population

    sim = profiles.simulation(PROFILE)
    ny = sim.population_size(a.n_cohort)
    curve = H.History(name="F4", deme="UK", graph=H.curve_graph(F4), mutation_rate=2.36e-8,
                      status="provisional", fitted_runin=float(a.runin), max_runin=200.0,
                      description="stage 2 F4", source="validation/deep_time/stage2",
                      handoff="curve")
    shape = None if a.tail_shape == "flat" else "ew_births"
    ne = (lambda t: curve.size_at(t) * a.curve_scale)   # curve_scale < 1: smoke tests only
    table = H.runin_census(ne, a.runin, n_per_generation=ny, handoff_ratio=0.82,
                           tail=a.tail, tail_shape=shape)
    n0 = H.handoff_founders(ne, a.runin, handoff_ratio=0.82)
    ps, _ = sim.population_profile._prepare(ny, a.seed, False,
                                            {"genome": psg.GenomeMap.human_like(200)})
    d = ps.to_dict()
    d["founders"] = {"kind": "independent", "n": int(n0)}
    d["schedule"] = [{"generations": int(a.runin)}]
    d["target_sizes"] = {"sizes": {str(g): int(n) for g, n in table.items()}}
    d["storage_options"] = {**(d.get("storage_options") or {}), "lazy_founders": True}
    pop = Population.from_spec(d)
    return sim, pop, ny, n0, table


def ne_by_generation(pop):
    ped = pop.pedigree
    gen = np.asarray(ped.generation)
    mo = np.asarray(ped.mother, dtype=np.int64)
    fa = np.asarray(ped.father, dtype=np.int64)
    alias = np.arange(gen.size, dtype=np.int64)
    if getattr(ped, "mz_alias", None) is not None:
        alias = np.asarray(ped.mz_alias, dtype=np.int64)
    out = []
    for g in range(1, int(gen.max()) + 1):
        kids = np.flatnonzero(gen == g)
        ng = kids.size
        km = np.bincount(mo[kids] - mo[kids].min())
        kf = np.bincount(fa[kids] - fa[kids].min())
        same = float((km * (km - 1.0)).sum() + (kf * (kf - 1.0)).sum())
        twins = int((alias[kids] != kids).sum())
        rate = (same / 2.0 + 2.0 * twins) / ((2.0 * ng) * (2.0 * ng - 1.0))
        adults = int((gen == g - 1).sum())
        par = np.concatenate([km[km > 0], kf[kf > 0]])
        # children per adult of the previous generation, the childless included
        per_adult = np.zeros(adults)
        per_adult[:par.size] = par
        couples = np.unique(mo[kids] * (fa.max() + 1) + fa[kids], return_counts=True)[1]
        out.append({"g": g, "N": int(ng), "N_parents_gen": adults, "Ne": 1.0 / (2.0 * rate),
                    "Ne_over_N": 1.0 / (2.0 * rate) / ng,
                    "children_per_adult_mean": float(per_adult.mean()),
                    "children_per_adult_var": float(per_adult.var()),
                    "children_per_couple_with_children_mean": float(couples.mean()),
                    "childless_share": float((per_adult == 0).mean())})
    return out


def kin_counts(pop, g, n_sample, seed):
    """Full siblings, first and second cousins (full or half; not closer) per member of a random
    sample of generation ``g``, counted in the whole population."""
    ped = pop.pedigree
    gen = np.asarray(ped.generation)
    mo = np.asarray(ped.mother, dtype=np.int64)
    fa = np.asarray(ped.father, dtype=np.int64)
    n = gen.size
    has = np.flatnonzero(mo >= 0)
    par = np.concatenate([mo[has], fa[has]])
    kid = np.concatenate([has, has])
    order = np.argsort(par, kind="stable")
    par, kid = par[order], kid[order]
    off = np.searchsorted(par, np.arange(n + 1))

    def children(xs):
        return set(np.concatenate([kid[off[x]:off[x + 1]] for x in xs]).tolist()) if xs else set()

    def parents(xs):
        return {int(p) for x in xs for p in (mo[x], fa[x]) if p >= 0}

    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(gen == g)
    pick = rng.choice(pool, size=min(n_sample, pool.size), replace=False)
    fs, c1, c2, hs = [], [], [], []
    for i in pick.tolist():
        p = parents([i])
        gp = parents(p)
        ggp = parents(gp)
        sibs = children(p)                       # self, full and half siblings
        full = {s for s in sibs if mo[s] == mo[i] and fa[s] == fa[i]} - {i}
        cous1 = children(children(gp)) if gp else set()
        cous2 = children(children(children(ggp))) if ggp else set()
        fs.append(len(full))
        hs.append(len(sibs - full - {i}))
        c1.append(len(cous1 - sibs))
        c2.append(len(cous2 - cous1 - sibs))

    def summ(v):
        v = np.asarray(v, dtype=float)
        return {"mean": float(v.mean()), "sd": float(v.std()), "q50": float(np.median(v)),
                "zero_share": float((v == 0).mean())}
    return {"generation": int(g), "sample": int(pick.size), "full_sibs": summ(fs),
            "half_sibs": summ(hs), "first_cousins": summ(c1), "second_cousins": summ(c2)}


def sibships(pop, g):
    ped = pop.pedigree
    gen = np.asarray(ped.generation)
    idx = np.flatnonzero(gen == g)
    mo = np.asarray(ped.mother, dtype=np.int64)[idx]
    fa = np.asarray(ped.father, dtype=np.int64)[idx]
    _, sizes = np.unique(mo * (int(fa.max()) + 1) + fa, return_counts=True)
    hist = np.bincount(sizes)
    return {"generation": int(g), "sibships": int(sizes.size), "mean": float(sizes.mean()),
            "per_person_mean": float((sizes * sizes).sum() / sizes.sum()),
            "share_size": {str(k): float(hist[k] / sizes.size) for k in range(1, min(hist.size, 9))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cohort", type=int, required=True)
    ap.add_argument("--runin", type=int, default=30)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--tail-shape", choices=["ew_births", "flat"], default="ew_births")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--kin-sample", type=int, default=3000)
    ap.add_argument("--cohorts", type=int, default=2)
    ap.add_argument("--curve-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    rec = {"args": vars(a), "curve_knots": F4}
    sim, pop, ny, n0, table = build(a)      # from_spec runs the schedule (the run-in)
    rec.update(n_per_generation=ny, founders=n0, target=table)
    log(f"built and ran: n/yield {ny}, founders {n0}, {a.runin} generations")
    if pop.generation != a.runin:
        raise RuntimeError(f"expected {a.runin} generations, got {pop.generation}")
    sizes = [int(x) for x in pop.individuals.generation_sizes]
    rec["realized_sizes"] = sizes
    rec["size_ok"] = len(sizes) == a.runin + 1 and all(sizes[g] == table[g]
                                                       for g in range(1, a.runin + 1))
    rec["people"] = int(sum(sizes))
    rec["run_s"] = time.time() - t0
    rec["peak_gb_after_run"] = peak_gb()
    log(f"ran in {rec['run_s']:.0f} s, {rec['people']} people, peak {peak_gb():.1f} GB")
    rec["ne"] = ne_by_generation(pop)
    G = a.runin
    rec["sibships"] = [sibships(pop, G - k) for k in range(0, 4)]
    rec["kin"] = [kin_counts(pop, G - 1, a.kin_sample, a.seed + 11),
                  kin_counts(pop, G - 2, a.kin_sample // 2, a.seed + 12)]
    log("pedigree measures done")
    from popstatgensim.cohort.calibration import cohort_stats
    from popstatgensim.cohort.family_structure import family_structure

    rec["cohorts"] = []
    for k in range(a.cohorts):
        t1 = time.time()
        sc = sim.cohort(a.n_cohort, seed=a.seed * 100 + k, pop=pop)
        fs = family_structure(sc.cohort)
        st = {q: v for q, v in cohort_stats(fs).items() if isinstance(v, (int, float))}
        idx = np.asarray(sc.cohort.idx)
        gen = np.asarray(pop.pedigree.generation)[idx]
        st["by_generation_before_latest"] = {str(int(G - g)): int((gen == g).sum())
                                             for g in np.unique(gen)}
        st["yield"] = st["n"] / ny
        st["seconds"] = time.time() - t1
        rec["cohorts"].append(st)
        log(f"cohort {k}: n {st['n']}, PO {st['PO']:.1f} FS {st['FS']:.1f} "
            f"deg2+3 {st['deg2+3']:.1f} per 10k")
    rec["peak_gb"] = peak_gb()
    rec["wall_s"] = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"d_{a.n_cohort}_{a.tail_shape}_R{a.runin}_K{a.tail}_s{a.seed}.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
