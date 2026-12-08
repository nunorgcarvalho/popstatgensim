"""Benchmark the genome core: draw, compose, block decode and scattered decode.

Prints one JSON line per stage with wall seconds and the process's peak RSS so far
(``ru_maxrss``, monotonic over the run) and current RSS, both in MB. Kernel compilation is done
first on a tiny problem and reported as its own stage.

Example (one thread)::

    python benchmarks/bench_genome.py --n 2000 --sites 20000 --generations 3 --threads 1

Founder alleles are random bits drawn already packed, so large ``n * sites`` never needs an
unpacked copy; storage then follows the default rule (packed when ``2n * sites > 2**28``)
unless ``--packed`` says otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=2000, help="individuals per generation (founders too)")
    p.add_argument("--sites", type=int, default=20_000, help="number of sites M")
    p.add_argument("--generations", type=int, default=3, help="generations after the founders")
    p.add_argument("--threads", type=int, default=1, help="numba threads")
    p.add_argument("--chrom", type=int, default=22, help="chromosomes of the human-like map")
    p.add_argument("--block-size", type=int, default=4096, help="sites per iter_genotypes block")
    p.add_argument("--scattered", type=int, default=1000, help="sites in the scattered decode")
    p.add_argument("--packed", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--mosaic-cache", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def _rss_mb() -> tuple[float, float]:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # KB on Linux
    try:
        with open("/proc/self/statm") as fh:
            cur = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except OSError:                                                          # pragma: no cover
        cur = float("nan")
    return round(peak, 1), round(cur, 1)


def _emit(stage: str, seconds: float, **extra) -> None:
    peak, cur = _rss_mb()
    rec = {"stage": stage, "seconds": round(seconds, 4), "peak_rss_mb": peak, "rss_mb": cur}
    rec.update(extra)
    print(json.dumps(rec), flush=True)


def main() -> None:
    args = _parse()
    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

    import numba
    import numpy as np

    from popstatgensim.genome import FounderHaplotypes, GenomeMap, MosaicStore, draw_transmission
    from popstatgensim.genome import founders as founders_mod

    numba.set_num_threads(args.threads)
    _emit("config", 0.0, n=args.n, sites=args.sites, generations=args.generations,
          threads=numba.get_num_threads(), chrom=args.chrom, block_size=args.block_size,
          numba=numba.__version__, numpy=np.__version__)

    def founders(n2: int, m: int, rng) -> FounderHaplotypes:
        bits = rng.integers(0, 256, size=(n2, (m + 7) // 8), dtype=np.uint8)
        packed = {"yes": True, "no": False, "auto": n2 * m > founders_mod.PACK_THRESHOLD}
        fh = FounderHaplotypes.from_packed(bits, m)
        if not packed[args.packed]:
            fh = FounderHaplotypes(np.unpackbits(bits, axis=1, count=m), packed=False)
        return fh

    # compile every kernel signature used below on a tiny problem
    t0 = time.perf_counter()
    small_map = GenomeMap.human_like(300, n_chrom=3)
    for packed in ("yes", "no"):
        saved, args.packed = args.packed, packed
        st = MosaicStore(small_map, founders(20, 300, np.random.default_rng(0)), mosaic_cache=1)
        args.packed = saved
        rng = np.random.default_rng(0)
        for _ in range(3):
            sl = st.generation_slices[-1]
            par = rng.integers(sl.start, sl.stop, size=(2, 10))
            st.add_generation(par[0], par[1], None,
                              transmission=draw_transmission(small_map, 20, rng))
        last = np.arange(st.generation_slices[-1].start, st.n_individuals)
        for _ in st.iter_genotypes(last, block_size=64):
            pass
        st.genotypes(last, np.arange(0, 300, 7))
        st.haplotypes(np.array([10, 11]))
    _emit("compile", time.perf_counter() - t0)

    rng = np.random.default_rng(args.seed)
    map = GenomeMap.human_like(args.sites, n_chrom=args.chrom)
    t0 = time.perf_counter()
    fh = founders(2 * args.n, args.sites, rng)
    store = MosaicStore(map, fh, mosaic_cache=args.mosaic_cache, compose="eager")  # times composing
    _emit("founders", time.perf_counter() - t0, packed=fh.packed,
          founder_mb=round(fh.nbytes / 2**20, 1), morgans=round(map.morgans, 3))

    for g in range(1, args.generations + 1):
        sl = store.generation_slices[-1]
        mother = rng.integers(sl.start, sl.stop, size=args.n)
        father = rng.integers(sl.start, sl.stop, size=args.n)
        t0 = time.perf_counter()
        t = draw_transmission(map, 2 * args.n, rng)
        _emit("draw", time.perf_counter() - t0, generation=g, gametes=t.n_gametes,
              switches_per_gamete=round(t.switches.size / max(1, t.n_gametes), 3))
        t0 = time.perf_counter()
        store.add_generation(mother, father, None, transmission=t)
        mos = store._cache[g]
        mos_bytes = mos.left.nbytes + mos.founder.nbytes + mos.offsets.nbytes
        _emit("compose", time.perf_counter() - t0, generation=g, offspring=args.n,
              segments_per_hap=round(mos.n_segments / max(1, mos.n_haps), 2),
              mosaic_mb=round(mos_bytes / 2**20, 1))

    last = np.arange(store.generation_slices[-1].start, store.n_individuals)
    t0 = time.perf_counter()
    checksum = 0
    for _, x in store.iter_genotypes(last, block_size=args.block_size):
        checksum += int(x[:, 0].sum())
    sec = time.perf_counter() - t0
    out_gb = last.size * args.sites / 1e9
    _emit("decode_all_blocks", sec, individuals=int(last.size), gb_out=round(out_gb, 3),
          gb_per_s=round(out_gb / sec, 3) if sec > 0 else None)

    m_sc = min(args.scattered, args.sites)
    sites = np.sort(rng.choice(args.sites, size=m_sc, replace=False))
    t0 = time.perf_counter()
    x = store.genotypes(last, sites)
    _emit("decode_scattered", time.perf_counter() - t0, individuals=int(last.size), sites=m_sc,
          shape=list(x.shape))

    if args.generations > args.mosaic_cache:
        old = np.arange(store.generation_slices[1].start, store.generation_slices[1].start + 100)
        old = old[old < store.generation_slices[1].stop]
        t0 = time.perf_counter()
        store.genotypes(old)
        _emit("decode_evicted_100", time.perf_counter() - t0, individuals=int(old.size),
              generation=1)


if __name__ == "__main__":
    main()
