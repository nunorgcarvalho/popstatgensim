"""Timing pilot for option S3: AncientEurope_4A21 with a recent structured epoch, a grid of
nx x ny regions (stepping stone, rate m per generation) for the last T_s generations, split from
the Bronze deme at T_s; DTWF for the recent epoch, Hudson above. Aggregates only."""
import argparse, copy, json, resource, time
import numpy as np, msprime, stdpopsim

ap = argparse.ArgumentParser()
ap.add_argument("--nx", type=int, default=5); ap.add_argument("--ny", type=int, default=8)
ap.add_argument("--size", type=float, default=20000); ap.add_argument("--m", type=float, default=0.05)
ap.add_argument("--Ts", type=int, default=100); ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--chrom", default="chr22"); ap.add_argument("--dtwf", type=int, default=1)
ap.add_argument("--seed", type=int, default=5)
a = ap.parse_args()
sp = stdpopsim.get_species("HomSap")
m0 = sp.get_demographic_model("AncientEurope_4A21")
dem = copy.deepcopy(m0.model)
K = a.nx * a.ny
names = [f"R{k}" for k in range(K)]
for nm in names:
    dem.add_population(name=nm, initial_size=a.size)
for iy in range(a.ny):
    for ix in range(a.nx):
        k = iy * a.nx + ix
        for jx, jy in ((ix + 1, iy), (ix, iy + 1)):
            if jx < a.nx and jy < a.ny:
                dem.set_symmetric_migration_rate([names[k], names[jy * a.nx + jx]], a.m / 4)
# Bronze before T_s: hold at the regions' total size
dem["Bronze"].initial_size = a.size * K
dem["Bronze"].growth_rate = 0
dem["Bronze"].initially_active = False
dem.add_population_split(time=a.Ts, derived=names, ancestral="Bronze")
dem.sort_events()
contig = sp.get_contig(a.chrom, genetic_map="HapMapII_GRCh37", mutation_rate=m0.mutation_rate)
per = a.n // K
samples = [msprime.SampleSet(per, population=nm) for nm in names]
model = [msprime.DiscreteTimeWrightFisher(duration=a.Ts + 20), msprime.StandardCoalescent()] if a.dtwf else None
t0 = time.time()
ts = msprime.sim_ancestry(samples=samples, demography=dem, recombination_rate=contig.recombination_map,
                          model=model, random_seed=a.seed)
ta = time.time() - t0
ts = msprime.sim_mutations(ts, rate=m0.mutation_rate, model=msprime.BinaryMutationModel(), random_seed=a.seed)
tm = time.time() - t0 - ta
# F_ST-like: mean pairwise divergence within vs between nearest and farthest regions
node_sets = [ts.samples(population=dem[nm].id) for nm in names]
pairs = [(0, 1), (0, K - 1)]
div = ts.divergence([node_sets[i] for i in range(K)], indexes=pairs, mode="site")
pi = ts.diversity([node_sets[0], node_sets[1], node_sets[K - 1]], mode="site")
res = dict(regions=K, size_each=a.size, m=a.m, Ts=a.Ts, n_diploid=per * K, dtwf=bool(a.dtwf),
           ancestry_s=ta, mutation_s=tm, num_sites=ts.num_sites, num_trees=ts.num_trees,
           fst_neighbors=float(1 - pi[:2].mean() / div[0]), fst_far=float(1 - pi[[0, 2]].mean() / div[1]),
           peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
print(json.dumps(res, indent=1))
