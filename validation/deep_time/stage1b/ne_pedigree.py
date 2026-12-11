"""Effective size of popstatgensim's own population, measured from its pedigree (stage 1b, D-0142).

The long time scale's size just above the hand-off must equal the short time scale's effective
size: the rate at which two gene lineages find a common ancestor per generation is 1 / (2 Ne).
Two measures, from a UK-like population (``simulation:ukb_like@5``) run for ``--generations``
generations with a token genome (the pedigree does not depend on the genome):

* **one generation, exact**: for each generation g, the probability that two distinct genes of
  generation g (chosen at random among its 2 N genes) copy the same gene of generation g - 1. A
  parent with k children passes one gene to each; two of them copy the same parental gene with
  probability 1/2 (with probability 1 for monozygotic co-twins). ``Ne_g = 1 / (2 rate_g)``.
* **traced**: ``--lineages`` random genes of the latest generation traced back to the founders
  through the pedigree, a random parental gene at each step; the hazard per generation is the
  pairs coalescing there over the pairs not yet coalesced. This includes the geography (nearby
  lineages meet sooner), so it is the rate the long time scale must continue.

Aggregates only. Run: ``PYTHONPATH=<pinned psgs>/src python ne_pedigree.py --n-cohort 20000
--generations 30 --seed 1 --out DIR``.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time

import numpy as np


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cohort", type=int, required=True)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lineages", type=int, default=200_000)
    ap.add_argument("--profile", default="simulation:ukb_like@5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim import profiles

    t0 = time.time()
    sim = profiles.simulation(a.profile)
    pop = sim.population(a.n_cohort, seed=a.seed, run=False,
                         genome=psg.GenomeMap.human_like(200),
                         storage_options={"lazy_founders": True})
    pop.run(a.generations)
    log(f"built and ran in {time.time() - t0:.0f} s")
    ped = pop.pedigree
    gen = np.asarray(ped.generation)
    mo = np.asarray(ped.mother, dtype=np.int64)
    fa = np.asarray(ped.father, dtype=np.int64)
    N = int((gen == 0).sum())
    G = int(gen.max())
    # MZ twins: canonical member of each MZ pair (genetically one individual)
    alias = np.arange(gen.size, dtype=np.int64)
    if getattr(ped, "mz_alias", None) is not None:
        alias = np.asarray(ped.mz_alias, dtype=np.int64)
    n_mz = int((alias != np.arange(gen.size)).sum())

    rec = {"profile": a.profile, "n_cohort": a.n_cohort, "per_generation": N,
           "generations": G, "seed": a.seed, "mz_pairs": n_mz, "one_generation": []}
    # -- exact one-generation rate -------------------------------------------------------------
    for g in range(1, G + 1):
        kids = np.flatnonzero(gen == g)
        ng = kids.size
        km_ = np.bincount(mo[kids] - mo[kids].min(), minlength=1)
        kf_ = np.bincount(fa[kids] - fa[kids].min(), minlength=1)
        pairs_same_parent = float((km_ * (km_ - 1.0)).sum() + (kf_ * (kf_ - 1.0)).sum())
        twins = int((alias[kids] != kids).sum())        # MZ pairs whose later member is here
        C = pairs_same_parent / 2.0 + 2.0 * twins       # ordered gene pairs copying one gene
        rate = C / ((2.0 * ng) * (2.0 * ng - 1.0))
        nparents = int(np.unique(mo[kids]).size + np.unique(fa[kids]).size)
        var_k = float(np.concatenate([km_[km_ > 0], kf_[kf_ > 0]]).var()) if ng else 0.0
        rec["one_generation"].append({"g": g, "N": ng, "rate": rate, "Ne": 1.0 / (2.0 * rate),
                                      "Ne_over_N": 1.0 / (2.0 * rate) / ng,
                                      "parents": nparents, "var_offspring_of_parents": var_k})
    log("one-generation rates done")
    # -- traced lineages -----------------------------------------------------------------------
    rng = np.random.default_rng(a.seed + 7)
    last = np.flatnonzero(gen == G)
    M = min(a.lineages, 2 * last.size)
    pick = rng.choice(2 * last.size, size=M, replace=False)
    ind = alias[last[pick // 2]]
    side = (pick % 2).astype(np.int8)                   # 0 maternal gene, 1 paternal gene
    w = np.ones(M, dtype=np.float64)

    def merge(ind, side, w):
        key = ind * 2 + side
        order = np.argsort(key, kind="stable")
        key, ind, side, w = key[order], ind[order], side[order], w[order]
        start = np.r_[True, key[1:] != key[:-1]]
        grp = np.cumsum(start) - 1
        W = np.bincount(grp, weights=w)
        W2 = np.bincount(grp, weights=w * w)
        coal = float(((W * W - W2) / 2.0).sum())
        return ind[start], side[start], W, coal

    ind, side, w, c0 = merge(ind, side, w)
    traced = []
    for g in range(G, 0, -1):
        tot = float(w.sum())
        pairs_open = (tot * tot - float((w * w).sum())) / 2.0
        par = np.where(side == 0, mo[ind], fa[ind])
        ind = alias[par]
        side = rng.integers(0, 2, size=ind.size).astype(np.int8)
        ind, side, w, coal = merge(ind, side, w)
        traced.append({"step": f"{g}->{g - 1}", "pairs_open": pairs_open, "coalesced": coal,
                       "hazard": coal / pairs_open if pairs_open else float("nan"),
                       "Ne": pairs_open / (2.0 * coal) if coal else float("inf"),
                       "lineages_left": int(ind.size)})
    rec["traced"] = {"lineages": M, "steps": traced}
    rec["peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    rec["wall_s"] = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"ne_{a.n_cohort}_g{a.generations}_s{a.seed}.json")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1)
    og = rec["one_generation"]
    log(f"N={N} Ne/N one-gen median {np.median([r['Ne_over_N'] for r in og]):.3f}; "
        f"traced Ne median {np.median([s['Ne'] for s in traced]):.0f}; wrote {path}")


if __name__ == "__main__":
    main()
