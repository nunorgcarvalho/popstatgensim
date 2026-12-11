"""G-6: genomes on demand at scale. Eager store against on demand: wall time, peak memory and
equality of genotypes.

  ukb  -- profiles.simulation("ukb_like@V").cohort(n) at storage options of the mode, then
          family_structure and a digest of the cohort's genotypes at every site.
  fwd  -- the G-0 forward run (2 traits, assortment, uk_1970 mating), IBD among a sample of the
          last generation, then a digest of that sample's genotypes and trait values.

modes: dense     storage='dense' (as a linked-map user who forces dense)
       eager     lazy_founders False, compose "eager"      (the store before parts A and B)
       ondemand  lazy_founders True,  compose "auto"       (the defaults of parts A and B, A switched on)
One JSON line per stage (wall seconds, ru_maxrss so far). Digests are sha256 of the bytes; no
individual-level values are printed.
"""
from __future__ import annotations

import argparse, hashlib, json, os, resource, sys, time
from collections import defaultdict

SRC = os.environ.get("PSG_SRC", "/n/groups/price/nuno/worktrees/worker-popstatgensim-20261208-170604/src")
sys.path.insert(0, SRC)


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def emit(stage, seconds, **kw):
    print(json.dumps({"stage": stage, "seconds": round(seconds, 3), "max_rss_mb": rss(), **kw}), flush=True)


class T:
    def __init__(self, name, **kw): self.name, self.kw = name, kw
    def __enter__(self): self.t = time.perf_counter(); return self
    def __exit__(self, *a): emit(self.name, time.perf_counter() - self.t, **self.kw)


def opts(mode):
    if mode == "dense":
        return {}
    return {"lazy_founders": mode == "ondemand", "compose": "eager" if mode == "eager" else "auto"}


def genotype_digest(cohort):
    h = hashlib.sha256()
    n = 0
    for sl, blk in cohort.genotypes.blocks(standardize=False, dtype="uint8"):
        h.update(memoryview(blk.tobytes())); n += blk.shape[1]
    return h.hexdigest(), int(cohort.n), n


def run_ukb(a, psg):
    from popstatgensim import profiles
    from popstatgensim.cohort import family_structure
    sim = profiles.simulation(f"ukb_like@{a.version}")
    with T("cohort_build", n=a.n, version=a.version):
        sc = sim.cohort(a.n, seed=a.seed, storage_options=opts(a.mode), **({"storage": "dense"} if a.mode == "dense" else {}))
    coh = sc.cohort
    print(json.dumps({"cohort_n": int(coh.n), "individuals": int(coh.pop.individuals.n)}), flush=True)
    with T("family_structure"):
        fs = family_structure(coh)
    with T("genotypes_digest") as tm:
        d = genotype_digest(coh)
    print(json.dumps({"genotypes_sha256": d[0], "n": d[1], "sites": d[2],
                      "cohort_idx_sha256": hashlib.sha256(coh.idx.tobytes()).hexdigest()}), flush=True)


def run_fwd(a, psg):
    import numpy as np
    from popstatgensim.cohort.relatedness import ibd_segments_among, pair_ibd_summary
    sys.path.insert(0, "/n/scratch/users/n/nur479/g0_profile/drivers")
    genome = psg.GenomeMap.human_like(a.sites)
    arch = psg.Architecture()
    arch.trait("edu", psg.Additive(var=0.4, n_causal=a.causal), psg.ParentalGenetic(var=0.05, n_causal=a.causal),
               psg.Transmission(source="edu", coef=0.15), psg.Group(by="sibship", var=0.1), psg.Noise(var=0.45))
    arch.trait("income", psg.Additive(var=0.2, n_causal=a.causal), psg.Causal(source="edu", coef=0.3), psg.Noise(var=0.6))
    arch.correlate("edu.additive", "edu.parental_genetic", r=0.5)
    mating = psg.Mating(assortment=psg.Assortment(on="edu", r=a.assortment), partners=psg.Partners.preset("uk_1970"),
                        offspring=psg.Offspring.preset("uk_1970"))
    with T("population_construct", n=a.n, sites=a.sites):
        pop = psg.Population(seed=a.seed, genome=genome, founders=psg.founders.Independent(n=a.n), traits=arch,
                             mating=mating, storage=("dense" if a.mode == "dense" else "mosaic"), storage_options=opts(a.mode))
    with T("population_run"):
        pop.run(a.generations)
    gen = np.asarray(pop.individuals.generation)
    last = np.flatnonzero(gen == gen.max())
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(last, size=min(a.ibd_n, last.size), replace=False))
    with T("ibd_segments_among"):
        seg = ibd_segments_among(pop, idx)
    with T("pair_ibd_summary"):
        summ = pair_ibd_summary(pop, seg)
    print(json.dumps({"n_pairs_with_ibd": int(summ.i.size), "n_segments": int(seg.n)}), flush=True)
    coh = pop.cohort(idx=idx)
    with T("genotypes_digest"):
        d = genotype_digest(coh)
    ph = hashlib.sha256()
    for tr in ("edu", "income"):
        ph.update(np.ascontiguousarray(coh.phenotype(tr)).tobytes())
    print(json.dumps({"genotypes_sha256": d[0], "n": d[1], "sites": d[2], "phenotypes_sha256": ph.hexdigest()}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workload", choices=["ukb", "fwd"])
    p.add_argument("mode", choices=["eager", "ondemand", "dense"])
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--version", type=int, default=3)
    p.add_argument("--sites", type=int, default=100_000)
    p.add_argument("--causal", type=int, default=1000)
    p.add_argument("--generations", type=int, default=10)
    p.add_argument("--assortment", type=float, default=0.3)
    p.add_argument("--ibd-n", type=int, default=10_000)
    a = p.parse_args()
    t0 = time.perf_counter()
    import numba, popstatgensim as psg
    print(json.dumps({"config": vars(a), "psg_file": psg.__file__, "numba_threads": numba.get_num_threads()}), flush=True)
    {"ukb": run_ukb, "fwd": run_fwd}[a.workload](a, psg)
    emit("total", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
