"""Genotype reads and exact IBD on shortcut founders (generator D) at UK Biobank-like scale.

    PYTHONPATH=src python benchmarks/bench_shortcut_reads.py OUT_PREFIX N_COHORT \
        [--sites 2000] [--depth 4] [--subset 0] [--bands] [--seed 1]

Builds ``simulation:ukb_like@7`` with its ``structured_founders`` opt-in, source ``shortcut``
(K = 6 regions plus 2 isolates, migration 0.03, merge time 200: the setting of the Deff reruns),
on a 22-chromosome human-like map of 20,000 sites. Then times genotype reads at ``--sites``
random sites (seeded) of

- the cohort;
- its parents;
- its ancestors up to ``--depth`` generations above it (parents included), the reads the
  cultural transmission scenario needs;

and, with ``--bands``, the label composition (`GenomeStore.ibd_mosaics`) and the fused
`ibd_band_kinship` (bands 2/5/13/35/100 cM). ``--subset k`` reads only the first ``k`` cohort
members (and their parents and ancestors): for timing the old code, which is too slow for whole
cohorts. Saves the genotypes (``OUT_PREFIX.npz``) for bit-identity checks between code versions,
and the timings and peak memory (``OUT_PREFIX.json``). Uses only the public API, so it runs on
any version that has the shortcut source.
"""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def build(n_cohort: int, seed: int, n_sites: int):
    from popstatgensim import profiles

    sim = profiles.simulation("simulation:ukb_like@7")
    sf = {"regions": 6, "isolates": True, "source": "shortcut",
          "history": {"migration": 0.03, "t_merge": 200.0}}
    sim.population_profile = sim.population_profile.modify(founders="independent",
                                                           structured_founders=sf)
    seeds = sim._seeds(int(seed), None, None)
    sc = sim.cohort(int(n_cohort), population_seed=seeds["population"],
                    sampling_seed=seeds["sampling"],
                    genome={"kind": "human_like", "n_sites": int(n_sites)})
    return sc.cohort.pop, np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))


def ancestors(pop, idx: np.ndarray, depth: int) -> list[np.ndarray]:
    """Distinct ancestors of ``idx``, one array per generation above it (1 = parents)."""
    mother = np.asarray(pop.individuals.mother)
    father = np.asarray(pop.individuals.father)
    out, cur, seen = [], idx, set()
    for _ in range(depth):
        nxt = np.unique(np.concatenate([mother[cur], father[cur]]))
        nxt = nxt[nxt >= 0]
        nxt = np.array([x for x in nxt.tolist() if x not in seen], dtype=np.int64)
        seen.update(nxt.tolist())
        out.append(nxt)
        cur = nxt
        if not cur.size:
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("n_cohort", type=int)
    ap.add_argument("--sites", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--bands", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    import numba

    res = {"n_target": a.n_cohort, "threads": numba.get_num_threads(), "sites": a.sites,
           "depth": a.depth, "subset": a.subset}
    t = time.time()
    pop, idx = build(a.n_cohort, a.seed, 20000)
    res.update(build_s=round(time.time() - t, 1), n_cohort=int(idx.size),
               n_people=int(pop.individuals.n), peak_after_build_gb=round(peak_gb(), 2))
    print(json.dumps(res), flush=True)
    read_idx = idx[:a.subset] if a.subset else idx
    sites = np.sort(np.random.default_rng(1).choice(pop.genome.map.n_sites, a.sites,
                                                    replace=False))
    gens = ancestors(pop, read_idx, a.depth)
    saved = {}
    # warm the compiled kernels on a few people so the timings are not compile times
    pop.genome.genotypes(read_idx[:2], sites[:50])
    t = time.time()
    saved["cohort"] = pop.genome.genotypes(read_idx, sites)
    res["geno_cohort_s"] = round(time.time() - t, 2)
    res["n_cohort_read"] = int(read_idx.size)
    t = time.time()
    saved["parents"] = pop.genome.genotypes(gens[0], sites)
    res["geno_parents_s"] = round(time.time() - t, 2)
    res["n_parents_read"] = int(gens[0].size)
    if len(gens) > 1:
        older = np.sort(np.concatenate(gens[1:]))
        t = time.time()
        saved["older"] = pop.genome.genotypes(older, sites)
        res["geno_older_ancestors_s"] = round(time.time() - t, 2)
        res["n_older_ancestors_read"] = int(older.size)
    res["ancestors_per_participant"] = round(sum(g.size for g in gens) / max(1, read_idx.size),
                                             2)
    res["peak_after_reads_gb"] = round(peak_gb(), 2)
    print(json.dumps(res), flush=True)
    if a.bands:
        from popstatgensim.cohort.relatedness import ibd_band_kinship

        t = time.time()
        pop.genome.ibd_mosaics(idx)
        res["ibd_mosaics_s"] = round(time.time() - t, 1)
        t = time.time()
        bk = ibd_band_kinship(pop, idx, [2, 5, 13, 35, 100], dtype=np.float64)
        res["band_kinship_s"] = round(time.time() - t, 1)
        res["peak_after_bands_gb"] = round(peak_gb(), 2)
        iu = np.triu_indices(min(idx.size, 400), 1)
        for k, v in bk.bands.items():
            saved[f"band_{k[0]:g}_{k[1]:g}"] = v[:400, :400][iu]
        saved["K_all"] = bk.K_all[:400, :400][iu]
        res["n_segments"] = int(np.asarray(bk.segments.i).size)
    res["peak_gb"] = round(peak_gb(), 2)
    np.savez_compressed(a.out + ".npz", sites=sites, **saved)
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
