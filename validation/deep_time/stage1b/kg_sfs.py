"""Folded site frequency spectrum of a sequenced sample: 1000 Genomes phase 3 (IMPUTE reference
files), biallelic SNPs, GBR (91) and GBR+CEU (190). Aggregates only: counts of sites by minor
allele count. Run: ``python kg_sfs.py DIR chrom OUT.json``."""
import gzip
import json
import sys

import numpy as np

d, chrom, out = sys.argv[1], sys.argv[2], sys.argv[3]
pops = [l.split()[1] for l in open(f"{d}/1000GP_Phase3.sample").read().splitlines()[1:]]
pops = np.array(pops)
groups = {"GBR": np.flatnonzero(pops == "GBR"), "GBR+CEU": np.flatnonzero(np.isin(pops, ["GBR", "CEU"]))}
cols = {k: np.sort(np.concatenate([2 * v, 2 * v + 1])) for k, v in groups.items()}
hist = {k: np.zeros(len(v) // 2 + 1, dtype=np.int64) for k, v in cols.items()}
pos_first = pos_last = None
n_snp = 0
with gzip.open(f"{d}/1000GP_Phase3_chr{chrom}.legend.gz", "rt") as lg, \
        gzip.open(f"{d}/1000GP_Phase3_chr{chrom}.hap.gz", "rb") as hp:
    next(lg)
    for leg, hap in zip(lg, hp):
        f = leg.split()
        if f[4] != "Biallelic_SNP":
            continue
        n_snp += 1
        p = int(f[1])
        pos_first = p if pos_first is None else pos_first
        pos_last = p
        row = np.frombuffer(hap, dtype=np.uint8)[0:-1:2] - 48     # "0 1 0 ..." -> 0/1
        for k, c in cols.items():
            ac = int(row[c].sum())
            mac = min(ac, len(c) - ac)
            hist[k][mac] += 1
res = {"chrom": chrom, "biallelic_snps": n_snp, "span_bp": [pos_first, pos_last]}
for k, h in hist.items():
    poly = int(h[1:].sum())
    res[k] = {"n_haplotypes": int(len(cols[k])), "polymorphic": poly,
              "singleton_share": h[1] / poly, "doubleton_share": h[2] / poly,
              "mac_le_5_share": h[1:6].sum() / poly,
              "maf_lt_1pct_share": h[1:int(np.ceil(0.01 * len(cols[k])))].sum() / poly,
              "maf_lt_5pct_share": h[1:int(np.ceil(0.05 * len(cols[k])))].sum() / poly,
              "folded_sfs": h.tolist()}
json.dump(res, open(out, "w"), indent=1, default=float)
print(json.dumps({k: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != "folded_sfs"}) for k, v in res.items()}, default=float, indent=1))
