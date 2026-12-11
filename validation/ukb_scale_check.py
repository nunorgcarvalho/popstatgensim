"""How the distant-relative share of a UK Biobank-like cohort changes with population size.

Measurement only (D-0130): ``simulation:ukb_like@3`` with every setting fixed but the size.
A cohort of ``scale x n_cohort`` is drawn with the profile's yield, so the population is
``scale x n_cohort / yield`` per generation and the recruited fraction of each generation is
the same at every scale. Rates of close relatives per participant depend on that fraction, so
they should not move; what moves with size is the background relatedness of a small population.

For each replicate it records (aggregates only): the share of participants whose closest
relative (largest total exact IBD over segments of at least 2 cM) reaches each threshold of a
curve (Nait Saada et al. 2020, Fig. 3a: 226.5 cM, 23.4%; 56.6 cM, 64.6%; KING's third-degree
bound 630 cM, UKB 30.2%), the KING-class pair counts per 10,000 beside UK Biobank's, the
population's size and mean pairwise background, and the wall time of the steps. Nait Saada et
al.'s values are FastSMC's 10-generation totals, about threefold low; like for like (hap-IBD ->
IBDkin, `validation/ukb_ibdkin_compare.py`) UK Biobank has 0.606 at 226.5 cM and 0.968 at
56.6 cM, which version 3 matches within 3%, while it has 0.71x / 0.67x / 0.49x UK Biobank's
fourth- / fifth- / sixth-degree pairs. The ``UKB`` dict keeps the published values.

Run: ``PYTHONPATH=src python validation/ukb_scale_check.py --scale 2 --seed 101 --out DIR``
(peak memory is taken outside, with ``/usr/bin/time -v``). Writes ``scale<k>_seed<s>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

#: thresholds (cM) of the closest-relative curve
THRESHOLDS = (20.0, 40.0, 56.6, 100.0, 150.0, 226.5, 300.0, 400.0, 630.0, 1000.0, 1700.0)
#: UK Biobank's values where known (Nait Saada et al. 2020; KING third degree)
UKB = {226.5: 0.234, 56.6: 0.646, 630.0: 147_428 / 487_661}


def closest_totals(pop, idx, min_cm=2.0):
    """Each member's largest total IBD (cM) with any other member (0 when none)."""
    from popstatgensim.cohort.relatedness import ibd_segments_among

    seg = ibd_segments_among(pop, idx, min_cm=min_cm)
    n_all = pop.individuals.n
    key = seg.i.astype(np.int64) * n_all + seg.j
    keys, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, weights=seg.end_cm - seg.start_cm, minlength=keys.size)
    pos = np.full(n_all, -1, dtype=np.int64)
    pos[np.asarray(idx)] = np.arange(len(idx))
    a, b = pos[keys // n_all], pos[keys % n_all]
    best = np.zeros(len(idx))
    np.maximum.at(best, a, tot)
    np.maximum.at(best, b, tot)
    return best, (a, b, tot)


def subsample_best(pairs, n, keep):
    """``closest_totals`` within a subset of the members (boolean ``keep`` of length n)."""
    a, b, tot = pairs
    m = keep[a] & keep[b]
    best = np.zeros(n)
    np.maximum.at(best, a[m], tot[m])
    np.maximum.at(best, b[m], tot[m])
    return best[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--n-cohort", type=int, default=20_000, help="cohort size at scale 1")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--sites", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.cohort.family_structure import UKB_FAMILY_COUNTS, family_structure

    sim = profiles.simulation("simulation:ukb_like@3")
    n = int(round(a.scale * a.n_cohort))
    rec = {"profile": str(sim.ref), "scale": a.scale, "n_requested": n, "seed": a.seed,
           "sites": a.sites, "cohort_yield": sim.cohort_yield,
           "n_per_generation": n / sim.cohort_yield}
    t0 = time.time()
    sc = sim.cohort(n, seed=a.seed, genome=psg.GenomeMap.human_like(a.sites))
    rec["t_cohort_s"] = time.time() - t0
    pop, idx = sc.cohort.pop, np.asarray(sc.cohort.idx)
    rec["n_population"] = int(pop.individuals.n)
    rec["n_cohort"] = int(idx.size)

    t1 = time.time()
    fs = family_structure(sc.cohort)
    rec["t_family_structure_s"] = time.time() - t1
    c = fs.as_counts()
    ukb = UKB_FAMILY_COUNTS
    rec["pairs_per_10k"] = {k: 1e4 * v / c["n"] for k, v in c["pairs"].items()}
    rec["pairs_ratio_ukb"] = {k: (v / c["n"]) / (ukb["pairs"][k] / ukb["n"])
                              for k, v in c["pairs"].items() if ukb["pairs"].get(k)}
    rec["related_individuals_share"] = c["related_individuals"] / c["n"]

    t2 = time.time()
    best, pairs = closest_totals(pop, idx)
    rec["t_ibd_s"] = time.time() - t2
    rec["closest_share"] = {str(t): float(np.mean(best >= t)) for t in THRESHOLDS}
    rec["closest_median_cm"] = float(np.median(best))
    rec["pairs_sharing_any_per_member"] = 2 * pairs[2].size / idx.size
    rec["mean_total_ibd_per_pair_cm"] = float(pairs[2].sum()) / (idx.size * (idx.size - 1) / 2)
    # the same population at a lower recruited fraction: a random half and quarter of the cohort
    rng = np.random.default_rng(a.seed + 7)
    rec["closest_share_subsample"] = {}
    for frac in (0.5, 0.25):
        keep = rng.random(idx.size) < frac
        bs = subsample_best(pairs, idx.size, keep)
        rec["closest_share_subsample"][str(frac)] = {str(t): float(np.mean(bs >= t))
                                                     for t in THRESHOLDS}
    rec["t_total_s"] = time.time() - t0

    os.makedirs(a.out, exist_ok=True)
    tag = f"scale{a.scale:g}_seed{a.seed}"
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("scale", "n_population", "n_cohort", "closest_share",
                                          "pairs_ratio_ukb", "t_total_s")}, indent=1))


if __name__ == "__main__":
    main()
