"""A population on coalescent founders at scale: build, run, save, reload, compare. Aggregates only.

    python coalescent_population.py --n 10000 --chroms 21 22 --generations 3 --out pop.json

Founders: `founders.Coalescent` (AncientEurope_4A21, Bronze held at the hand-off size, DTWF for
the last 100 generations, HapMapII_GRCh37) with array-like sites (`Sites("array")`). The
population keeps the founders' number per generation, with crossovers keyed by child (D-0096)
unless ``--stream``, and an additive trait whose causal sites are carried through meiosis. The
saved population is reloaded and its last generation's genotypes are compared with the run's.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import tempfile
import time

import numpy as np


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--chroms", nargs="+", default=["21", "22"])
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--select", default="array")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim.founders import Coalescent
    from popstatgensim.study.genome import Sites

    res = {"n": a.n, "chroms": a.chroms, "generations": a.generations, "select": a.select,
           "crossovers": "stream" if a.stream else "keyed"}
    spec = Coalescent(samples={"Bronze": a.n}, model="AncientEurope_4A21",
                      chromosomes=tuple(a.chroms))
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=1000), psg.Noise(var=0.5))
    opts = {"crossover_draw": "stream" if a.stream else "keyed"}
    t0 = time.time()
    pop = psg.Population(genome=Sites(select=a.select), founders=spec, traits=arch, seed=a.seed,
                         storage_options=opts)
    res["build_s"] = time.time() - t0
    res["n_sites"] = int(pop.map.n_sites)
    res["founders_log"] = {k: v for k, v in pop.log[0]["founders"].items() if k != "deme_names"}
    t0 = time.time()
    pop.run(a.generations)
    res["run_s"] = time.time() - t0
    last = pop.individuals.generation_slice(pop.individuals.n_generations - 1)
    ids = np.arange(last.start, last.stop)
    t0 = time.time()
    G = pop.genome.genotypes(ids)
    res["genotypes_last_generation_s"] = time.time() - t0
    res["mean_dosage"] = float(G.mean())
    d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    try:
        t0 = time.time()
        path = pop.save(os.path.join(d, "pop"))
        res["save_s"] = time.time() - t0
        res["save_mb"] = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path)
                             for f in fs) / 1e6
        t0 = time.time()
        q = psg.Population.load(path)
        res["load_s"] = time.time() - t0
        t0 = time.time()
        Gq = q.genome.genotypes(ids)
        res["reload_genotypes_s"] = time.time() - t0
        res["reload_identical"] = bool(np.array_equal(G, Gq))
        res["values_identical"] = bool(np.array_equal(pop.values.get("y"), q.values.get("y")))
        pop.run(1)
        q.run(1)
        res["continue_identical"] = bool(np.array_equal(pop.values.get("y"), q.values.get("y")))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    res["peak_rss_gb"] = rss_gb()
    s = json.dumps(res, indent=1, default=str)
    print(s)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(s)


if __name__ == "__main__":
    main()
