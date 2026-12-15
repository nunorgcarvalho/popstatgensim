"""Deep-time stage 2, step B: one table of every candidate curve against the real targets.

Reads ``DIR/<name>[_tail...]_chr<c>_n5000_s<seed>.{sfs,ld,ibd2,ibd4}.json`` (``stage1b/analyze.py``)
and prints a markdown table, one row per candidate and seed, and writes ``DIR/summary.json``.
Targets (stage 1b section 3; stage 1c for LD on rule-selected sites):

* hap-IBD calls per pair per 1000 cM: chr12 at 2 cM, 2-4 cM: 0.287; genome at 4 cM: 4-6 cM
  0.0098, 6-10 cM 0.0036;
* GoNL (499 sequenced Dutch parents), chr22: singleton share 0.343, doubleton 0.081;
* r^2 on rule ``array/1`` sites, GoNL (stage 1c, four chromosomes pooled): 0.5-0.75 cM 0.0017,
  1-1.5 cM 0.0005; LD Score 7.45 (chr22 alone 5.20).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

REAL = {"ibd2_2-4": 0.287, "ibd4_4-6": 0.0098, "ibd4_6-10": 0.0036, "single": 0.343,
        "double": 0.081, "r2_0.5-0.75": 0.0017, "r2_1-1.5": 0.0005, "ldscore": 7.45}


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def main(d):
    rows = {}
    for p in glob.glob(os.path.join(d, "*_chr*_n*_s*.json")):
        m = re.match(r"(.+)_chr(\d+)_n(\d+)_s(\d+)\.(sfs|ld|ibd2|ibd4)\.json$", os.path.basename(p))
        if not m:
            continue
        name, ch, n, seed, kind = m.groups()
        r = rows.setdefault((name, int(seed)), {})
        x = load(p)
        if x is None:
            continue
        if kind == "ibd2":
            r["ibd2_2-4"] = x["hapibd"]["per_pair_per_1000cM"]["2-4"]
            if "true" in x:
                t = x["true"]["per_pair_per_1000cM"]
                r["true_2-4"], r["true_4-6"], r["true_6-10"] = t["2-4"], t["4-6"], t["6-10"]
        elif kind == "ibd4":
            h = x["hapibd"]["per_pair_per_1000cM"]
            r["ibd4_4-6"], r["ibd4_6-10"] = h["4-6"], h["6-10"]
        elif kind == "sfs":
            r["single"], r["double"] = x["n499"]["singleton_share"], x["n499"]["doubleton_share"]
        elif kind == "ld":
            b = x["mean_r2_by_bin"]
            r["r2_0.5-0.75"], r["r2_1-1.5"] = b["0.5-0.75"], b["1-1.5"]
            r["ldscore"] = x["mean_ld_score_1cM"]
    cols = list(REAL)
    print("| candidate | seed | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    print("| real | | " + " | ".join(f"{REAL[c]:.4g}" for c in cols) + " |")
    for (name, seed), r in sorted(rows.items()):
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append("" if v is None else f"{v:.4g} ({v / REAL[c]:.2f})")
        print(f"| {name} | {seed} | " + " | ".join(cells) + " |")
    json.dump({"real": REAL, "rows": [{"name": k[0], "seed": k[1], **v}
                                      for k, v in sorted(rows.items())]},
              open(os.path.join(d, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/n/scratch/users/n/nur479/deep_time_stage2/B")
