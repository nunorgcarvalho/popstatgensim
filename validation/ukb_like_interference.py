"""Version 5 of the UK Biobank-like profiles against version 4: crossover interference (D-0145).

``simulation:ukb_like@5`` is ``@4`` with crossover interference in meiosis (gamma model, nu = 4).
Meioses draw from their own random stream, so for a seed both versions must give the same
population (pedigree, sexes, birth years, places) and the same cohort; only the genomes differ.
This script checks that on cohorts of ``--n-cohort`` (seeds ``--seed`` onward), tabulates the
family structure of both (KING classes from the exact IBD record, so interference can move a
pair across a class boundary), and times the population builds (the cost of the model).

Run: ``PYTHONPATH=src python validation/ukb_like_interference.py --n-cohort 20000 --reps 3
--seed 101 --out DIR`` (about 6 minutes and 11 GB per replicate and version). Writes
``ukb_like_interference.{md,json}`` (aggregates only).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def _same_population(a, b) -> bool:
    ia, ib = a.individuals, b.individuals
    if ia.n != ib.n or a.genome.generation_slices != b.genome.generation_slices:
        return False
    for k in ("sex",):
        if not np.array_equal(np.asarray(getattr(ia, k)), np.asarray(getattr(ib, k))):
            return False
    for g in range(1, a.n_generations):
        rows = ia.generation_slice(g)
        if not (np.array_equal(ia.mother[rows], ib.mother[rows])
                and np.array_equal(ia.father[rows], ib.father[rows])):
            return False
    for k in ("birth_year", "co_twin"):
        if not np.array_equal(np.asarray(ia.attrs[k]), np.asarray(ib.attrs[k])):
            return False
    return True


def _plain(x):
    """JSON form of nested counts (mapping keys, tuples included, as strings)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cohort", type=int, default=20_000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--sites", type=int, default=2000)
    ap.add_argument("--out", default="validation_out")
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.cohort.family_structure import (UKB_FAMILY_COUNTS, compare_table,
                                                       family_structure)

    sims = {v: profiles.simulation(f"ukb_like@{v}") for v in (4, 5)}
    os.makedirs(a.out, exist_ok=True)
    counts = {4: [], 5: []}
    reps = []
    for r in range(a.reps):
        seed = a.seed + r
        rec = {"seed": seed}
        sc = {}
        for v, sim in sims.items():
            t0 = time.perf_counter()
            sc[v] = sim.cohort(a.n_cohort, seed=seed, genome=psg.GenomeMap.human_like(a.sites))
            rec[f"build_seconds_v{v}"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            fs = family_structure(sc[v].cohort)
            rec[f"table_seconds_v{v}"] = time.perf_counter() - t0
            counts[v].append(fs.as_counts())
            rec[f"pairs_v{v}"] = fs.pairs
        p4, p5 = sc[4].cohort.pop, sc[5].cohort.pop
        rec["map_nu_v5"] = p5.map.interference_nu
        rec["map_nu_v4"] = p4.map.interference_nu
        rec["same_population"] = _same_population(p4, p5)
        rec["same_members"] = bool(np.array_equal(sc[4].cohort.idx, sc[5].cohort.idx))
        reps.append(rec)
        print(json.dumps(rec), flush=True)
        del sc, p4, p5

    ok = all(r["same_population"] and r["same_members"] for r in reps)
    lines = [f"# simulation:ukb_like@5 (interference nu = 4) against @4: {a.reps} cohort(s) of "
             f"about {a.n_cohort:,} (seeds {a.seed}-{a.seed + a.reps - 1}, {a.sites} sites)", "",
             f"Same population (pedigree, sex, birth years, twins) and same cohort members for "
             f"every seed: **{ok}**.", "",
             "Version 4 (Haldane meiosis):", "", compare_table(counts[4], UKB_FAMILY_COUNTS), "",
             "Version 5 (interference, nu = 4):", "", compare_table(counts[5], UKB_FAMILY_COUNTS),
             "", "| step | version 4 (s) | version 5 (s) |", "|---|---:|---:|"]
    for k in ("build_seconds", "table_seconds"):
        lines.append(f"| {k} (mean) | {np.mean([r[k + '_v4'] for r in reps]):.1f} | "
                     f"{np.mean([r[k + '_v5'] for r in reps]):.1f} |")
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(a.out, "ukb_like_interference.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "ukb_like_interference.json"), "w") as f:
        json.dump({"args": vars(a), "replicates": reps,
                   "counts": _plain({v: cs for v, cs in counts.items()})}, f, indent=1,
                  default=str)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
