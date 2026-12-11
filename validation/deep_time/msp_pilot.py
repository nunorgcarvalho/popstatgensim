"""Timing pilot: msprime under stdpopsim AncientEurope_4A21, one chromosome, n diploid
present-day samples from the Bronze (modern European) deme. Aggregates only."""
import argparse, resource, time, json, sys
import numpy as np
import stdpopsim, msprime, tskit

ap = argparse.ArgumentParser()
ap.add_argument("--chrom", default="chr22")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--model", default="AncientEurope_4A21")
ap.add_argument("--pop", default="Bronze")
ap.add_argument("--map", default="HapMapII_GRCh37")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--read", type=int, default=2000, help="haplotypes to decode in the read test")
ap.add_argument("--out", default=None)
a = ap.parse_args()

def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

sp = stdpopsim.get_species("HomSap")
model = sp.get_demographic_model(a.model)
contig = sp.get_contig(a.chrom, genetic_map=a.map, mutation_rate=model.mutation_rate)
eng = stdpopsim.get_engine("msprime")
res = {"chrom": a.chrom, "n_diploid": a.n, "model": a.model, "length_bp": contig.length}
t0 = time.time()
# ancestry only, then mutations separately to time each
ts = eng.simulate(model, contig, {a.pop: a.n}, seed=a.seed, msprime_model="hudson")
res["anc_plus_mut_s"] = time.time() - t0
res["rss_after_sim_gb"] = rss_gb()
res["num_trees"] = ts.num_trees
res["num_edges"] = ts.num_edges
res["num_sites"] = ts.num_sites
res["num_mutations"] = ts.num_mutations
if a.out:
    ts.dump(a.out)
    import os
    res["ts_file_mb"] = os.path.getsize(a.out) / 1e6

# allele frequency spectrum of the sample (biallelic sites), via tskit's AFS
t0 = time.time()
afs = ts.allele_frequency_spectrum(polarised=False, span_normalise=False)
res["afs_s"] = time.time() - t0
nh = ts.num_samples
k = np.arange(afs.size)
maf = k / nh
tot = afs[1:].sum()
res["frac_sites_maf_lt_0.001"] = float(afs[(maf > 0) & (maf < 0.001)].sum() / tot)
res["frac_sites_maf_lt_0.01"] = float(afs[(maf > 0) & (maf < 0.01)].sum() / tot)
res["frac_sites_maf_ge_0.01"] = float(afs[maf >= 0.01].sum() / tot)
res["frac_sites_maf_ge_0.05"] = float(afs[maf >= 0.05].sum() / tot)
res["singletons_frac"] = float(afs[1] / tot)

# read test: decode `read` haplotypes at all sites (the lazy-founder access pattern)
r = min(a.read, nh)
t0 = time.time()
sub = np.sort(np.random.default_rng(0).choice(nh, r, replace=False))
cnt = 0
for v in ts.variants(samples=sub):
    cnt += int(v.genotypes.sum() > 0)
res["read_haps"] = r
res["read_all_sites_s"] = time.time() - t0
res["read_polymorphic_in_subset"] = cnt
# full genotype pass over all samples (counts only)
t0 = time.time()
for v in ts.variants():
    pass
res["full_variant_pass_s"] = time.time() - t0
res["peak_rss_gb"] = rss_gb()
print(json.dumps(res, indent=1))
