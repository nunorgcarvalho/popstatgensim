"""Cost and multi-generation stability of the yearly mating model in a `Population`.

A population on a ``G x G`` grid of demes (stepping-stone migration) runs ``--generations``
generations at constant target size under one fixed `YearlyMating`: the prototype's demographic
curves (validation/yearly_mating.py, demog.DEFAULT), age matching by a kernel in years (mates
about 2.5 years apart, gap SD about 3.5), location matching by a kernel on the deme coordinates,
and a relatedness penalty. Per generation it reports the size, offspring per adult, the fertility
level solved by soft size regulation, the share ever mated, sibling and half-sibling counts per
child, the spread of birth years, the mates' age gap and distance, and the time of the mating
step (matching and reproduction) and of the whole generation, plus the process's peak memory.

    PYTHONPATH=src python validation/yearly_mating_scale.py --n 20000 --generations 10 --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yearly_mating import DEFAULT, demog_tables  # noqa: E402

import popstatgensim as psg  # noqa: E402
from popstatgensim.mating.yearly import Affinity, Candidates, YearlyMating  # noqa: E402


def model(age_width: float, loc_width: float, penalty: float, k: int,
          birth_years: str = "stationary", founder_sd: float = 6.0) -> YearlyMating:
    t = DEFAULT
    tb = demog_tables(t)
    aff = Affinity.kernel("age", age_width, male_offset=t["male_shift"])
    if loc_width > 0:
        aff = aff + Affinity.kernel(("x", "y"), loc_width)
    return YearlyMating(age_window=(tb["amin"], tb["amax"]),
                        propensity_first=tuple(tb["eta_first"]), propensity_again=tuple(tb["eta_again"]),
                        propensity_sd=t["eta_sd"], male_age_shift=t["male_shift"],
                        separation=tuple(tb["sep"]), fertility_level=t["nu"],
                        fertility_by_age=tuple(tb["fa"]), fertility_by_pair_age=tuple(tb["fd"]),
                        fertility_by_parity=tuple(tb["fn"]), birth_gap=1, fecundity_sd=t["phi_sd"],
                        affinity=aff, relatedness_penalty=penalty, size="target", scale="year",
                        candidates=Candidates(k=k), founder_birth_year=(1900.0, founder_sd),
                        birth_years=birth_years)


def sibs(mother, father):
    n = mother.size
    N = int(max(mother.max(), father.max())) + 1
    _, cp = np.unique(mother * N + father, return_counts=True)
    _, cm = np.unique(mother, return_counts=True)
    _, cf = np.unique(father, return_counts=True)
    fs = (cp * (cp - 1) // 2).sum()
    mhs = (cm * (cm - 1) // 2).sum() - fs
    phs = (cf * (cf - 1) // 2).sum() - fs
    return 2 * fs / n, 2 * (mhs + phs) / n


def relative_gaps(pop, g: int) -> dict:
    """Recorded birth-year gaps between relatives whose younger member is in generation ``g``
    (aggregates only). Directed relations (older generation first): mean and SD of the younger
    member's year minus the older's. Symmetric ones (siblings, cousins, both in ``g``): mean
    absolute gap and SD of the signed gap in random order (its root mean square). Also the share
    of mother-offspring and father-offspring gaps below 14 years."""
    from popstatgensim.population import relatives as R

    ind = pop.individuals
    by = np.asarray(ind.attrs["birth_year"], dtype=np.float64)
    gen = np.asarray(ind.generation)
    ped = pop.pedigree
    lo = max(g - 2, 0)
    who = np.flatnonzero((gen >= lo) & (gen <= g))
    out = {}
    for name, fn, directed in (("mother_offspring", R.mother_offspring, True),
                               ("father_offspring", R.father_offspring, True),
                               ("full_siblings", R.full_siblings, False),
                               ("half_siblings", R.half_siblings, False),
                               ("avuncular", R.avuncular, True),
                               ("grandparent_grandchild", R.grandparent_grandchild, True),
                               ("first_cousins", R.first_cousins, False)):
        pr = fn(ped, who)
        if directed:
            pr = pr[gen[pr[:, 1]] == g]
            d = by[pr[:, 1]] - by[pr[:, 0]]
            row = {"n": int(d.size), "mean": float(d.mean()) if d.size else None,
                   "sd": float(d.std()) if d.size else None}
            if name in ("mother_offspring", "father_offspring") and d.size:
                row["below_14"] = float((d < 14).mean())
        else:
            pr = pr[(gen[pr[:, 0]] == g) & (gen[pr[:, 1]] == g)]
            d = by[pr[:, 1]] - by[pr[:, 0]]
            row = {"n": int(d.size), "mean_abs": float(np.abs(d).mean()) if d.size else None,
                   "sd": float(np.sqrt((d ** 2).mean())) if d.size else None}
        out[name] = row
    return out


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--grid", type=int, default=20)
    p.add_argument("--migration", type=float, default=0.2)
    p.add_argument("--age_width", type=float, default=2.5)
    p.add_argument("--loc_width", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=20.0)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--sites", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=".")
    p.add_argument("--tag", default="")
    p.add_argument("--birth_years", default="stationary", choices=("stationary", "exact"))
    p.add_argument("--founder_sd", type=float, default=6.0,
                   help="SD of the founders' birth years (the spread a stationary run keeps)")
    p.add_argument("--gaps_every", type=int, default=1,
                   help="relative gap statistics every this many generations (from generation 2)")
    a = p.parse_args()
    G = a.grid
    D = G * G
    per = a.n // D
    S = psg.Structure.grid(G, G, n=per, m=a.migration)
    from popstatgensim.founders.structured import grid_levels

    L = grid_levels(G, G)
    founders = psg.founders.Structured.grid(G, G, n=per, fst_by_level=(0.01 / max(L, 1),) * L)
    m = model(a.age_width, a.loc_width, a.penalty, a.k, a.birth_years, a.founder_sd)
    t0 = time.perf_counter()
    pop = psg.Population(genome=psg.GenomeMap.uniform(a.sites, n_chrom=2, morgans=2.0),
                         founders=founders, structure=S, mating=m, seed=a.seed,
                         storage_options={"crossover_draw": "stream"})
    print(f"construction {time.perf_counter() - t0:.1f}s, peak {peak_gb():.2f} GB", flush=True)
    rows = []
    for g in range(1, a.generations + 1):
        t = time.perf_counter()
        pop.run(1)
        dt = time.perf_counter() - t
        ind = pop.individuals
        by = np.asarray(ind.attrs["birth_year"])
        r_par = ind.generation_slice(g - 1)
        r_new = ind.generation_slice(g)
        mo, fa = np.asarray(ind.mother[r_new]), np.asarray(ind.father[r_new])
        y = pop.log[g]["mating"]["yearly"]
        fs, hs = sibs(mo, fa)
        h = pop.mate_history
        sel = np.isin(h.female, np.arange(r_par.start, r_par.stop))
        hf, hm = h.female[sel], h.male[sel]
        xy = np.asarray(S.coords)
        deme = np.asarray(ind.deme)          # birth demes (mating demes differ by migration)
        dist = float(np.linalg.norm(xy[deme[hf]] - xy[deme[hm]], axis=1).mean())
        row = dict(generation=g, adults=int(r_par.stop - r_par.start), born=int(mo.size),
                   offspring_per_adult=float(mo.size / (r_par.stop - r_par.start)),
                   fertility_level=y["fertility_level"], ever_mated=y["ever_mated"],
                   spells=int(sel.sum()), separations=int(np.isfinite(h.separated[sel]).sum()),
                   full_sibs_per_child=float(fs), half_sibs_per_child=float(hs),
                   birth_year_sd=float(by[r_new].std()), birth_year_mean=float(by[r_new].mean()),
                   mate_age_gap_mean=float((by[hm] - by[hf]).mean()),
                   mate_age_gap_sd=float((by[hm] - by[hf]).std()),
                   mate_distance=dist, years=y["years"], samplers=y["samplers"],
                   time_matching=y["time_matching"], time_reproduction=y["time_reproduction"],
                   time_mating_step=pop.log[g]["timing"]["mating"], time_generation=dt,
                   peak_gb=peak_gb())
        if g >= 2 and (g - 2) % a.gaps_every == 0 or g == a.generations:
            t = time.perf_counter()
            row["gaps"] = relative_gaps(pop, g)
            row["time_gaps"] = time.perf_counter() - t
        if "birth_years" in pop.log[g]["mating"]:
            row["stationary"] = pop.log[g]["mating"]["birth_years"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    out = dict(args=vars(a), rows=rows, total_seconds=time.perf_counter() - t0, peak_gb=peak_gb())
    name = f"yearly_mating_scale{('_' + a.tag) if a.tag else ''}.json"
    with open(os.path.join(a.out, name), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", name)


if __name__ == "__main__":
    main()
