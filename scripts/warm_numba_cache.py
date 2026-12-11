"""Warm the numba cache of one popstatgensim checkout on this machine's CPU model.

popstatgensim's compiled kernels use ``cache=True``: numba writes each compiled signature to
the ``__pycache__`` directory next to its source file, keyed by the CPU model (``broadwell``,
``sapphirerapids``, ...), so every checkout keeps one cache that serves all the nodes with
the same CPU. The first run after a merge on a given CPU model compiles every kernel it uses
(about 20-30 s per job); later runs load them (about 1 s). This script runs a few small
workloads that use the common kernels, so that the jobs after a merge start warm. Run it
once per checkout and CPU model after a merge (``scripts/warm_numba_cache.sh`` submits one
job per node group). Do not set ``NUMBA_CACHE_DIR`` in jobs: it moves the cache away from
the checkout, and every job then compiles cold.

Usage: python scripts/warm_numba_cache.py [--quick]

Prints the CPU model and the number of cached signatures for it before and after.
Nothing individual-level is printed.
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def cached_entries(pkg_dir: str, cpu: str) -> int:
    """Number of cached signatures for ``cpu`` in the package's numba index files."""
    n = 0
    for f in glob.glob(os.path.join(pkg_dir, "**", "__pycache__", "*.nbi"), recursive=True):
        try:
            with open(f, "rb") as fh:
                pickle.load(fh)                      # numba version
                _, overloads = pickle.loads(fh.read())
        except Exception:
            continue
        n += sum(1 for k in overloads if k[1][1] == cpu)
    return n


def step(name, fn):
    t = time.perf_counter()
    fn()
    print(f"  {name}: {time.perf_counter() - t:.1f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="skip the coalescent founders")
    a = ap.parse_args()
    if os.environ.get("NUMBA_CACHE_DIR"):
        sys.exit("NUMBA_CACHE_DIR is set: unset it so the cache is the checkout's")
    import llvmlite.binding as llvm
    import numpy as np

    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.cohort import family_structure
    from popstatgensim.cohort.relatedness import ibd_segments_among

    pkg = os.path.dirname(os.path.abspath(psg.__file__))
    if not pkg.startswith(ROOT):
        sys.exit(f"imported {pkg}, not this checkout ({ROOT})")
    cpu = llvm.get_host_cpu_name()
    before = cached_entries(pkg, cpu)
    print(f"checkout {ROOT}\ncpu {cpu}: {before} cached signatures before", flush=True)
    t0 = time.perf_counter()

    def digest(cohort):
        for _, blk in cohort.genotypes.blocks(standardize=False, dtype="uint8"):
            pass

    def ukb(mode, founders=None):
        def run():
            sim = profiles.simulation("ukb_like@5")
            if founders is not None:
                sim = sim.modify(population={"founders": founders})
            so = {"crossover_draw": "keyed"} if mode == "keyed" else {}
            sc = sim.cohort(400, seed=1, storage_options=so)
            family_structure(sc.cohort)
            digest(sc.cohort)
            pop = sc.cohort.pop
            last = np.flatnonzero(np.asarray(pop.individuals.generation)
                                  == np.asarray(pop.individuals.generation).max())[:200]
            ibd_segments_among(pop, last)
        return run

    step("ukb_like@5, stream crossovers", ukb("stream"))
    step("ukb_like@5, keyed crossovers", ukb("keyed"))
    step("ukb_like@5, realistic founders", ukb("stream", "realistic"))

    def forward():
        arch = psg.Architecture()
        arch.trait("y", psg.Additive(var=0.5, n_causal=200), psg.Noise(var=0.5))
        mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.3))
        for opts in ({}, {"records": "replay"}):
            pop = psg.Population(seed=1, genome=psg.GenomeMap.human_like(5_000),
                                 founders=psg.founders.Independent(n=2_000), traits=arch,
                                 mating=mating, storage="mosaic", storage_options=opts)
            pop.run(3)
            digest(pop.cohort(idx=np.arange(pop.individuals.n - 500, pop.individuals.n)))

    step("forward run with a trait (stored and replayed records)", forward)

    if not a.quick:
        def coalescent():
            from popstatgensim.founders import Coalescent

            spec = Coalescent(samples={"pop": 200}, chromosomes=("a", "b"), genetic_map=None,
                              length_bp=2e6, recombination_rate=1e-8, mutation_rate=3e-8)
            pop = psg.Population(genome={"kind": "sites", "select": "maf>=0.01"},
                                 founders=spec, seed=1)
            pop.run(2)
            digest(pop.cohort(idx=np.arange(pop.individuals.n - 100, pop.individuals.n)))

        try:
            step("coalescent founders", coalescent)
        except ImportError as e:                       # msprime not installed
            print(f"  coalescent founders skipped: {e}")

    after = cached_entries(pkg, cpu)
    print(f"cpu {cpu}: {after} cached signatures after (+{after - before}), "
          f"{time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
