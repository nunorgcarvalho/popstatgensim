"""Deep-time stage 2, step B: simulate one chromosome of a candidate effective-size curve, as seen
today, for stage 1b's statistics (``stage1b/analyze.py``: sfs, ld, ibd).

The whole history is one curve (``analytic.curve_graph_with_tail``): the run-in is a panmictic
deme following the curve (stage 1b found geography does not change the random-pair coalescence
rate over 50 generations), optionally with the cohort's last generations at ``--tail-ne``.

``python simulate.py --name F1 --knots '[[0,5e5],[10,5e5],...]' --chrom 12 --n 5000 --seed 1
--out DIR`` writes ``DIR/<tag>.trees`` and ``DIR/<tag>.json``; the tag keeps ``_chr<c>_`` for
``analyze.py``. DTWF for the first ``--dtwf`` generations (default 205: past the curve's last
steep change, D-0152's rule), then Hudson.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analytic as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--knots", required=True, help="JSON list of [t, Ne]")
    ap.add_argument("--tail-ne", type=float, default=None)
    ap.add_argument("--tail", type=float, default=5.0)
    ap.add_argument("--chrom", default="22")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtwf", type=float, default=205.0)
    ap.add_argument("--mu", type=float, default=2.36e-8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import demes
    import msprime
    from popstatgensim.founders.coalescent import _rate_map

    knots = [tuple(k) for k in json.loads(a.knots)]
    g = A.curve_graph_with_tail(knots, a.tail_ne, a.tail)
    dem = msprime.Demography.from_demes(demes.Builder.fromdict(g).resolve())
    rm = _rate_map("HapMapII_GRCh37", "HomSap", f"chr{a.chrom}", None, None)
    model = [msprime.DiscreteTimeWrightFisher(duration=a.dtwf), msprime.StandardCoalescent()]
    t0 = time.time()
    ts = msprime.sim_ancestry(samples=[msprime.SampleSet(a.n, population="UK", time=0)],
                              demography=dem, recombination_rate=rm, model=model,
                              random_seed=a.seed, discrete_genome=True, record_provenance=False)
    t_anc = time.time() - t0
    ts = msprime.sim_mutations(ts, rate=a.mu, random_seed=a.seed + 1,
                               model=msprime.BinaryMutationModel(), discrete_genome=True)
    os.makedirs(a.out, exist_ok=True)
    tail = "" if a.tail_ne is None else f"_tail{int(a.tail_ne)}"
    tag = f"{a.name}{tail}_chr{a.chrom}_n{a.n}_s{a.seed}"
    ts.dump(os.path.join(a.out, tag + ".trees"))
    rec = {"tag": tag, **vars(a), "knots": knots, "ancestry_s": t_anc,
           "simulate_s": time.time() - t0, "sites": ts.num_sites, "trees": ts.num_trees,
           "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    json.dump(rec, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
