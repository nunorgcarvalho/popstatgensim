"""Spectrum of a founder sample drawn at the hand-off (simulate.py --at-handoff), for the DTWF
window choice: all founders, and the first 499. Aggregates only. ``python dtwf_stats.py TREES``."""
import json
import sys

import numpy as np
import tskit
from popstatgensim.founders.coalescent import site_counts

ts = tskit.load(sys.argv[1])
out = {}
for name, n in (("all", ts.num_samples // 2), ("n499", 499)):
    s = np.arange(2 * n, dtype=np.int32)
    c = site_counts(ts, s)
    mac = np.minimum(c, 2 * n - c)
    poly = mac > 0
    out[name] = {"n": n, "polymorphic": int(poly.sum()),
                 "singleton_share": float((mac == 1).sum() / poly.sum()),
                 "doubleton_share": float((mac == 2).sum() / poly.sum()),
                 "maf_lt_1pct_share": float(((mac > 0) & (mac < 0.01 * 2 * n)).sum() / poly.sum()),
                 "maf_lt_0.1pct_share": float(((mac > 0) & (mac < 0.001 * 2 * n)).sum() / poly.sum())}
out["diversity_per_bp"] = float(np.ravel(ts.diversity(sample_sets=[np.arange(2000)]))[0])
json.dump(out, open(sys.argv[1][:-6] + ".dtwf.json", "w"), indent=1)
print(json.dumps(out))
