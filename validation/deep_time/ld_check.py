"""LD decay of a simulated chromosome against the UK Biobank array table (ukb_like_cohort.md):
sites with MAF >= 1%, thinned to about 166 per cM, r^2 minus the sampling term 1/n_haps,
mean by distance bin in cM; and the mean LD Score in a 1 cM window. Aggregates only."""
import sys, json
import numpy as np, tskit, stdpopsim
ts = tskit.load(sys.argv[1])
mapname = sys.argv[2] if len(sys.argv) > 2 else "HapMapII_GRCh37"
chrom = sys.argv[3] if len(sys.argv) > 3 else "chr22"
sp = stdpopsim.get_species("HomSap")
rm = sp.get_contig(chrom, genetic_map=mapname).recombination_map
G = ts.genotype_matrix()  # (sites, haps)
pos = ts.tables.sites.position
nh = G.shape[1]
f = G.mean(1); maf = np.minimum(f, 1 - f)
keep = (maf >= 0.01) & (G.max(1) <= 1)
pos, G = pos[keep], G[keep].astype(np.float32)
cm = rm.get_cumulative_mass(pos) * 100
rng = np.random.default_rng(0)
target = int(166 * (cm[-1] - cm[0]))
idx = np.sort(rng.choice(pos.size, min(target, pos.size), replace=False))
cm, G = cm[idx], G[idx]
X = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True)
bins = [(0, .002), (.005, .01), (.02, .035), (.05, .075), (.1, .15), (.2, .3), (.3, .5), (.5, .75), (1, 1.5)]
sums = np.zeros(len(bins)); cnts = np.zeros(len(bins)); lds = np.ones(X.shape[0])
B = 2000
for s in range(0, X.shape[0], B):
    hi = np.searchsorted(cm, cm[min(s + B, X.shape[0]) - 1] + 1.5)
    R = (X[s:s + B] @ X[s:hi].T / nh) ** 2 - 1.0 / nh
    D = np.abs(cm[s:s + B, None] - cm[None, s:hi])
    I = np.arange(s, min(s + B, X.shape[0]))[:, None]; J = np.arange(s, hi)[None, :]
    up = J > I
    for k, (lo, h) in enumerate(bins):
        m = up & (D >= lo) & (D < h)
        sums[k] += R[m].sum(); cnts[k] += m.sum()
    w = (D <= 1.0) & (J != I)
    lds[s:s + B] += (R * w).sum(1)
    # pairs (j < s) are added symmetrically below
    lo_i = np.searchsorted(cm, cm[s] - 1.0)
    if lo_i < s:
        R2 = (X[s:s + B] @ X[lo_i:s].T / nh) ** 2 - 1.0 / nh
        D2 = np.abs(cm[s:s + B, None] - cm[None, lo_i:s])
        lds[s:s + B] += (R2 * (D2 <= 1.0)).sum(1)
out = {"n_sites_used": int(X.shape[0]), "sites_per_cm": X.shape[0] / (cm[-1] - cm[0]),
       "mean_r2_by_bin": {f"{lo}-{h}": float(sums[k] / max(cnts[k], 1)) for k, (lo, h) in enumerate(bins)},
       "mean_ld_score_1cM": float(lds.mean())}
print(json.dumps(out, indent=1))
