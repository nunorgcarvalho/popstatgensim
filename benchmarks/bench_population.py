"""Benchmark the Population orchestrator: time and peak RSS per stage per generation.

Prints one JSON line per stage: ``founders`` (drawing them), ``construct`` (genome store,
tables, realizing the architecture, traits of generation 0) and then, for every generation, ``mating`` (migration and pairing),
``meiosis`` (transmission records and, for a mosaic store, composing the new mosaics),
``tables`` (appending unions and individuals) and ``traits`` (decoding the causal sites and
evaluating every component). Kernel compilation is done first on a tiny population and reported
as its own stage, so the timed stages measure steady-state work (with a warm numba cache the
compile stage is short).

Each line has ``seconds``; ``peak_rss_mb``, the highest resident set size seen *during that
stage* (sampled every ``--sample-ms`` by a background thread, so a peak shorter than the
interval can be missed); ``rss_mb`` at the end of the stage; and ``max_rss_mb``, the process's
high-water mark so far (``ru_maxrss``, monotonic). Sizes are in MB.

Examples (one thread)::

    python benchmarks/bench_population.py --n 10000 --sites 100000 --generations 5
    python benchmarks/bench_population.py --n 100000 --sites 200000 --causal 2000 \\
        --traits rich --demes 16 --assortment 0.3 --generations 3

Run from the repository root (the script puts ``src`` first on the path, since the shared
environment also has an editable install of the alpha package).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=10_000, help="individuals per generation (founders too)")
    p.add_argument("--sites", type=int, default=100_000, help="number of sites M")
    p.add_argument("--generations", type=int, default=3, help="generations after the founders")
    p.add_argument("--map", choices=["human", "uniform", "unlinked"], default="human",
                   help="human-like 22 autosomes (35.6 M), uniform (--morgans over --chrom), or unlinked")
    p.add_argument("--chrom", type=int, default=22)
    p.add_argument("--morgans", type=float, default=35.6)
    p.add_argument("--storage", choices=["auto", "mosaic", "dense"], default="auto")
    p.add_argument("--demes", type=int, default=1, help="islands (Structured founders + Structure)")
    p.add_argument("--fst", type=float, default=0.02)
    p.add_argument("--migration", type=float, default=0.01)
    p.add_argument("--traits", choices=["none", "simple", "rich"], default="simple",
                   help="simple: y = A + E; rich: two traits with parental genetic effects, "
                        "transmission, family and deme groups, a causal link")
    p.add_argument("--causal", type=int, default=1000, help="causal sites per genetic component")
    p.add_argument("--assortment", type=float, default=0.0, help="mate correlation on the first trait")
    p.add_argument("--partners", type=float, nargs="*", default=[1.0],
                   help="Partners q (e.g. 1 0.16 0.03); default monogamy")
    p.add_argument("--mutation-rate", type=float, default=0.0,
                   help="de novo mutation rate per site and gamete (default 0: no mutation)")
    p.add_argument("--read-latest", action="store_true",
                   help="finally decode the latest generation's genotypes at every site, in blocks "
                        "(stage read_latest; composes its mosaics)")
    p.add_argument("--threads", type=int, default=1, help="numba threads")
    p.add_argument("--sample-ms", type=float, default=5.0, help="RSS sampling interval")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:                                                          # pragma: no cover
        return float("nan")


class _Sampler:
    """Background RSS sampler: the peak since the last `reset`."""

    def __init__(self, interval_s: float) -> None:
        self.interval = interval_s
        self.peak = _rss_mb()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            r = _rss_mb()
            if r > self.peak:
                self.peak = r

    def reset(self) -> float:
        """Peak since the last reset (including now); starts a new window."""
        peak = max(self.peak, _rss_mb())
        self.peak = _rss_mb()
        return peak

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def _emit(stage: str, seconds: float, sampler: _Sampler, **extra) -> None:
    rec = {"stage": stage, "seconds": round(seconds, 4), "peak_rss_mb": round(sampler.reset(), 1),
           "rss_mb": round(_rss_mb(), 1),
           "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)}
    rec.update(extra)
    print(json.dumps(rec), flush=True)


def _setup(args, psg, n: int, sites: int, causal: int):
    if args.map == "human":
        genome = psg.GenomeMap.human_like(sites, n_chrom=args.chrom)
    elif args.map == "uniform":
        genome = psg.GenomeMap.uniform(sites, n_chrom=args.chrom, morgans=args.morgans)
    else:
        genome = psg.GenomeMap.unlinked_sites(sites)
    k = args.demes
    per = max(2, n // k)
    if k > 1:
        founders = psg.founders.Structured.islands(k, n=per, fst=args.fst)
        structure = psg.Structure.islands(k, n=per, m=args.migration)
    else:
        founders = psg.founders.Independent(n=n)
        structure = None
    causal = min(causal, sites)
    arch = psg.Architecture()
    first = None
    if args.traits == "simple":
        arch.trait("y", psg.Additive(var=0.5, n_causal=causal), psg.Noise(var=0.5))
        first = "y"
    elif args.traits == "rich":
        arch.trait("edu", psg.Additive(var=0.4, n_causal=causal),
                   psg.ParentalGenetic(var=0.05, n_causal=causal),
                   psg.Transmission(source="edu", coef=0.15), psg.Group(by="sibship", var=0.1),
                   psg.Group(by="deme", var=0.05), psg.Noise(var=0.3))
        arch.trait("income", psg.Additive(var=0.2, n_causal=causal), psg.Causal(source="edu", coef=0.3),
                   psg.Noise(var=0.6))
        arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
        first = "edu"
    assortment = (psg.Assortment(on=first, r=args.assortment)
                  if args.assortment and first is not None else None)
    mating = psg.Mating(assortment=assortment, partners=psg.Partners(q=tuple(args.partners)))
    return dict(genome=genome, founders=founders, traits=arch, mating=mating, structure=structure,
                storage=args.storage, mutation_rate=args.mutation_rate)


def main() -> None:
    args = _parse()
    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    import numba

    numba.set_num_threads(args.threads)
    import popstatgensim as psg
    from popstatgensim.founders.base import Founders

    sampler = _Sampler(args.sample_ms / 1000.0)
    print(json.dumps({"config": vars(args), "popstatgensim": psg.__version__,
                      "numba_threads": numba.get_num_threads()}), flush=True)

    t = time.perf_counter()
    tiny = psg.Population(seed=args.seed, **_setup(args, psg, 64, 512, 32))
    tiny.run(2)
    _emit("compile", time.perf_counter() - t, sampler)

    cfg = _setup(args, psg, args.n, args.sites, args.causal)
    t = time.perf_counter()
    founders = cfg["founders"].generate(cfg["genome"], psg.Streams(args.seed).get("founders"))
    assert isinstance(founders, Founders)
    _emit("founders", time.perf_counter() - t, sampler, n=founders.n, sites=founders.n_sites,
          packed=founders.haplotypes.packed)
    t = time.perf_counter()
    cfg["founders"] = founders                     # drawn above, from the same stream
    pop = psg.Population(seed=args.seed, **cfg)
    total = time.perf_counter() - t
    timing = pop.log[0]["timing"]
    _emit("construct", total, sampler, generation=0, n=pop.n_latest, **{f"of_which_{k}": round(v, 4)
                                                                    for k, v in timing.items()})

    def hook(stage, g, seconds):
        _emit(stage, seconds, sampler, generation=g, n=pop.n_latest)

    pop._stage_hook = hook
    for _ in range(args.generations):
        t = time.perf_counter()
        pop.run(1)
        g = pop.generation
        _emit("generation", time.perf_counter() - t, sampler, generation=g, n=pop.n_latest,
              n_unions=pop.log[g]["mating"]["n_unions"],
              cached_mosaics=getattr(pop.genome, "cached_generations", None))
    if args.read_latest:
        t = time.perf_counter()
        rows = pop.individuals.generation_slice(-1)
        total = 0
        for _, block in pop.genome.iter_genotypes(rows, block_size=8192):
            total += int(block.sum(dtype="int64"))
        mos = pop.genome.mosaics(rows) if hasattr(pop.genome, "mosaics") else None
        _emit("read_latest", time.perf_counter() - t, sampler, generation=pop.generation,
              n=pop.n_latest, segments=None if mos is None else mos.n_segments,
              flips=None if mos is None else mos.n_flips)
    sampler.stop()
    print(json.dumps({"stage": "done", "individuals": pop.individuals.n,
                      "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)}),
          flush=True)


if __name__ == "__main__":
    main()
