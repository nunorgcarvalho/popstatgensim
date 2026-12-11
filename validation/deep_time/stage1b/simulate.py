"""Simulate one chromosome of a candidate history as seen today (histories.py), for the fit.

``python simulate.py --cand uk --n-run 581000 --n1 40000 --t1 60 --chrom 12 --n 5000 --seed 1
--out DIR``: writes ``DIR/<tag>.trees`` and ``DIR/<tag>.json`` (cost and settings). The run-in
(present to ``R``) is a panmictic deme of popstatgensim's effective size; Hudson's coalescent
unless ``--dtwf T`` (the discrete-time Wright-Fisher model for the last T generations).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import histories as H  # noqa: E402


def tag_of(a) -> str:
    t = f"{a.cand}_nrun{int(a.n_run)}_R{int(a.R)}"
    if a.n_handoff is not None:
        t += f"_nh{int(a.n_handoff)}"
    if a.n1 is not None:
        t += f"_n1{int(a.n1)}_t1{int(a.t1)}"
    if a.dtwf is not None:
        t += f"_dtwf{int(a.dtwf)}"
    if a.at_handoff:
        t += "_ho"
    return t + f"_chr{a.chrom}_n{a.n}_s{a.seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--n-run", type=float, required=True)
    ap.add_argument("--R", type=float, default=50.0)
    ap.add_argument("--n-handoff", type=float, default=None)
    ap.add_argument("--n1", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--chrom", default="22")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtwf", type=float, default=None,
                    help="DTWF for this many generations above the sampling time, then Hudson")
    ap.add_argument("--at-handoff", action="store_true",
                    help="sample at the hand-off (time R): the founders, as stage 1a draws them")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import msprime
    from popstatgensim.founders.coalescent import _rate_map

    dem, deme, mu = H.build(a.cand, a.n_run, a.R, a.n_handoff, a.n1, a.t1)
    rm = _rate_map("HapMapII_GRCh37", "HomSap", f"chr{a.chrom}", None, None)
    model = None
    t_s = a.R if a.at_handoff else 0.0
    if a.dtwf is not None:
        model = [msprime.DiscreteTimeWrightFisher(duration=t_s + a.dtwf),
                 msprime.StandardCoalescent()]
    samples = [msprime.SampleSet(a.n, population=deme, time=t_s)]
    t0 = time.time()
    ts = msprime.sim_ancestry(samples=samples, demography=dem, recombination_rate=rm,
                              model=model, random_seed=a.seed, discrete_genome=True,
                              record_provenance=False)
    t_anc = time.time() - t0
    ts = msprime.sim_mutations(ts, rate=mu, random_seed=a.seed + 1,
                               model=msprime.BinaryMutationModel(), discrete_genome=True)
    t_all = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    tag = tag_of(a)
    ts.dump(os.path.join(a.out, tag + ".trees"))
    rec = {"tag": tag, **{k: v for k, v in vars(a).items()}, "mutation_rate": mu,
           "simulate_s": t_all, "ancestry_s": t_anc, "sites": ts.num_sites,
           "trees": ts.num_trees, "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
