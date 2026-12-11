"""Folded site frequency spectrum of GoNL release 5.3's public site list (AC/AN among the 499
unrelated parents, 998 haplotypes; PASS SNVs with AN = 998). Aggregates only.
Run: ``python gonl_sfs.py VCF.gz OUT.json``."""
import gzip
import json
import sys

import numpy as np

vcf, out = sys.argv[1], sys.argv[2]
N = 998
h = np.zeros(N // 2 + 1, dtype=np.int64)
skipped = 0
with gzip.open(vcf, "rt") as fh:
    for line in fh:
        if line[0] == "#":
            continue
        f = line.split("\t", 8)
        if f[6] != "PASS" or len(f[3]) != 1 or len(f[4]) != 1:
            skipped += 1
            continue
        info = dict(kv.split("=", 1) for kv in f[7].strip().split(";") if "=" in kv)
        if info.get("set") != "SNP" or int(info.get("AN", 0)) != N:
            skipped += 1
            continue
        ac = int(info["AC"])
        h[min(ac, N - ac)] += 1
poly = int(h[1:].sum())
res = {"n_haplotypes": N, "polymorphic": poly, "skipped": skipped,
       "singleton_share": h[1] / poly, "doubleton_share": h[2] / poly,
       "mac_le_5_share": h[1:6].sum() / poly,
       "maf_lt_1pct_share": h[1:int(np.ceil(0.01 * N))].sum() / poly,
       "maf_lt_5pct_share": h[1:int(np.ceil(0.05 * N))].sum() / poly, "folded_sfs": h.tolist()}
json.dump(res, open(out, "w"), indent=1, default=float)
print({k: v for k, v in res.items() if k != "folded_sfs"})
