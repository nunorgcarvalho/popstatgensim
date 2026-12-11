"""Timing pilot: SLiM through stdpopsim, AncientEurope_4A21 with the Bronze deme held at 50,000
(no exponential growth, as in Akbari et al.'s SLiM model), Gamma_K17 DFE on exons (CDS),
a window of chr22. Aggregates only."""
import argparse, copy, json, resource, time
import numpy as np
import stdpopsim, msprime

ap = argparse.ArgumentParser()
ap.add_argument("--left", type=float, default=20e6)
ap.add_argument("--length", type=float, default=10e6)
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--Q", type=float, default=10.0)
ap.add_argument("--burn", type=float, default=10.0)
ap.add_argument("--dfe", default="Gamma_K17")
ap.add_argument("--neutral", action="store_true")
ap.add_argument("--slim", default="slim")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--bronze", type=float, default=50_000)
a = ap.parse_args()

sp = stdpopsim.get_species("HomSap")
m0 = sp.get_demographic_model("AncientEurope_4A21")
dem = copy.deepcopy(m0.model)
dem["Bronze"].initial_size = a.bronze
dem["Bronze"].growth_rate = 0
model = stdpopsim.DemographicModel(id="AncientEurope_capped", description="capped",
                                   long_description="", model=dem,
                                   generation_time=m0.generation_time,
                                   mutation_rate=m0.mutation_rate)
contig = sp.get_contig("chr22", left=a.left, right=a.left + a.length,
                       genetic_map="DeCodeSexAveraged_GRCh38",
                       mutation_rate=m0.mutation_rate)
if not a.neutral:
    dfe = sp.get_dfe(a.dfe)
    ann = sp.get_annotations("ensembl_havana_104_CDS")
    iv = ann.get_chromosome_annotations("chr22")
    iv = iv[(iv[:, 1] > a.left) & (iv[:, 0] < a.left + a.length)]
    iv = np.clip(iv, a.left, a.left + a.length).astype(int)
    contig.add_dfe(intervals=iv, DFE=dfe)
    cds_bp = int((iv[:, 1] - iv[:, 0]).sum())
else:
    cds_bp = 0
eng = stdpopsim.get_engine("slim")
t0 = time.time()
ts = eng.simulate(model, contig, {"Bronze": a.n}, seed=a.seed, slim_path=a.slim,
                  slim_scaling_factor=a.Q, slim_burn_in=a.burn)
el = time.time() - t0
res = dict(bronze=a.bronze, window_mb=a.length / 1e6, n_diploid=a.n, Q=a.Q, burn_in_N=a.burn, dfe=None if a.neutral else a.dfe,
           cds_bp_in_window=cds_bp, wall_s=el, peak_rss_gb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
           self_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
           num_sites=ts.num_sites, num_mutations=ts.num_mutations, num_trees=ts.num_trees)
# selected vs neutral mutation counts, from SLiM metadata
sel = 0
for mut in ts.mutations():
    md = mut.metadata
    if md and "mutation_list" in md and any(x["selection_coeff"] != 0 for x in md["mutation_list"]):
        sel += 1
res["selected_mutations"] = sel
afs = ts.allele_frequency_spectrum(polarised=False, span_normalise=False)
k = np.arange(afs.size) / ts.num_samples
tot = afs[1:].sum()
res["frac_sites_maf_lt_0.01"] = float(afs[(k > 0) & (k < 0.01)].sum() / tot)
print(json.dumps(res, indent=1))
