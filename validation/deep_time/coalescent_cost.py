"""Cost of coalescent founders (founders.Coalescent), one chromosome per call; aggregates only.

Measures, for one chromosome and one founder count: the simulation (ancestry plus mutations),
the tree sequence's size (tskit and tszip), counting and selecting sites ("array" and
"sequence"), and decoding every selected site for every founder through the founder store
(TreeSequenceHaplotypes). Peak memory is the process's (one chromosome per process).

    python coalescent_cost.py --chrom 22 --n 10000 --out cost_chr22_n10000.json

The history is stdpopsim's AncientEurope_4A21 with the Bronze deme held at the hand-off size
(D-0142; default: the number of founders) and DTWF for the last 100 generations, on the
HapMapII_GRCh37 map. Not a fit (stage 1b).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time

import numpy as np


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", default="22")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--handoff", type=float, default=None)
    ap.add_argument("--model", default="AncientEurope_4A21")
    ap.add_argument("--deme", default="Bronze")
    ap.add_argument("--dtwf", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from popstatgensim.founders import Coalescent
    from popstatgensim.founders import coalescent as cmod
    from popstatgensim.study.genome import Sites

    spec = Coalescent(samples={a.deme: a.n}, model=a.model, chromosomes=(a.chrom,),
                      handoff_size=a.handoff,
                      recent_model=None if a.dtwf <= 0 else ("dtwf", a.dtwf))
    res = {"chrom": a.chrom, "n_founders": a.n, "handoff_size": a.handoff or a.n,
           "model": a.model, "dtwf_generations": a.dtwf}
    seed = spec.library_seed(a.seed)
    t0 = time.time()
    ts = spec.simulate(seed, a.chrom)
    res["simulate_s"] = time.time() - t0
    res["rss_after_simulate_gb"] = rss_gb()
    res.update(num_sites=ts.num_sites, num_mutations=ts.num_mutations, num_edges=ts.num_edges,
               num_trees=ts.num_trees, ts_mb=ts.nbytes / 1e6)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        t0 = time.time()
        cmod._write_tsz(ts, os.path.join(d, "x.tsz"))
        res["tszip_s"] = time.time() - t0
        res["tsz_mb"] = os.path.getsize(os.path.join(d, "x.tsz")) / 1e6
        t0 = time.time()
        cmod._load_ts(os.path.join(d, "x.tsz"))
        res["tsz_load_s"] = time.time() - t0
    # the cache holds it now? (make below simulates again unless cached: put it there)
    cache = cmod.cache_dir()
    want = cmod._versions(True)
    digest = cmod._sha(spec.recipe(seed, a.chrom, want))
    if cache is not None and not (cache / f"{digest}.tsz").exists():
        cmod._write_tsz(ts, cache / f"{digest}.tsz")
    del ts
    for select in ("array", "sequence"):
        t0 = time.time()
        mp, f = spec.make(Sites(select=select), None,
                          realization={"policy": "library", "member": a.seed, "seed": seed})
        r = {"make_s": time.time() - t0, "n_sites": int(mp.n_sites),
             "chrom_cm": float(mp.chrom_cm[0]), "report": f.haplotypes.provenance["sites"]}
        h = f.haplotypes
        p = f.freq
        maf = np.minimum(p, 1 - p)
        r["share_maf_below_0.01"] = float((maf < 0.01).mean())
        r["share_maf_below_0.05"] = float((maf < 0.05).mean())
        r["singleton_share"] = float((np.minimum(p, 1 - p) * 2 * a.n <= 1.5).mean())
        r["tile_width"] = h.tile_width
        t0 = time.time()
        W = h.tile_width
        het = 0.0
        for s in range(0, mp.n_sites, W):
            b = h.block(s, min(mp.n_sites, s + W), np.arange(0, 2 * a.n, max(1, a.n // 1000)))
            het += float(b.mean())
        r["decode_all_sites_s"] = time.time() - t0
        r["decode_s_per_1000_sites"] = 1000 * r["decode_all_sites_s"] / max(1, mp.n_sites)
        res[select] = r
        del f, h
    res["peak_rss_gb"] = rss_gb()
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(s)


if __name__ == "__main__":
    main()
