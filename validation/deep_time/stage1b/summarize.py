"""Fit table for stage 1b from the JSON outputs (simulate.py, analyze.py, gonl_sfs.py, kg_sfs.py).
``python summarize.py SIMS_DIR GONL_DIR`` prints markdown. Aggregates only."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import histories as H  # noqa: E402

D, G = sys.argv[1], sys.argv[2]
ARRAY = [0.082, 0.070, 0.050, 0.028, 0.014, 0.0057, 0.0029, 0.0014, 0.0004]
REAL_IBD2 = {"2-4": 0.287, "4-6": 0.0145, "6-10": 0.0046}      # chr12, 2 cM calls, UK pairs
REAL_IBD4 = {"4-6": 0.0098, "6-10": 0.0036}                    # genome, 4 cM calls, between centers


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


gonl = {c: load(f"{G}/sfs_chr{c}.json") for c in ("12", "22")}
rows = []
for meta in sorted(glob.glob(f"{D}/*_s[0-9].json")):
    stem = meta[:-5]
    m = load(meta)
    if m.get("at_handoff"):
        continue
    r = {"tag": m["tag"], "cand": m["cand"], "chrom": m["chrom"], "m": m,
         "sfs": load(stem + ".sfs.json"), "ld": load(stem + ".ld.json"),
         "ibd2": load(stem + ".ibd2.json"), "ibd4": load(stem + ".ibd4.json")}
    r["seed"] = m["seed"]
    rows.append(r)


def label(m):
    s = {"4A21": "4A21 capped", "2T12": "2T12 capped", "uk": "2T12 growth re-anchored",
         "ukstep": "UK-fitted"}[m["cand"]]
    if m.get("n1"):
        s += f" (n1 {int(m['n1']) // 1000}k at {int(m['t1'])})"
    return s


print("| history | chr | singletons n499 (GoNL) | doubletons n499 (GoNL) | MAF<1% n499 (GoNL) |"
      " r2 0.05-0.075 / 0.1-0.15 / 0.2-0.3 / 0.5-0.75 / 1-1.5 cM (array 0.028/0.014/0.0057/0.0014/0.0004) |"
      " LD Score (4.32) | hap-IBD 2cM: 2-4 / 4-6 / 6-10 (UKB 0.287/0.0145/0.0046) |"
      " hap-IBD 4cM: 4-6 / 6-10 (UKB 0.0098/0.0036) | analytic 2-4 / 4-6 / 6-10 |")
print("|" + "---|" * 10)
for r in rows:
    m = r["m"]
    g = gonl.get(r["chrom"])
    s = r["sfs"]["n499"] if r["sfs"] else None
    cells = [label(m), f"{r['chrom']} (seed {m['seed']})"]
    if s and g:
        cells += [f"{s['singleton_share']:.3f} ({g['singleton_share']:.3f})",
                  f"{s['doubleton_share']:.3f} ({g['doubleton_share']:.3f})",
                  f"{s['maf_lt_1pct_share']:.3f} ({g['maf_lt_1pct_share']:.3f})"]
    else:
        cells += ["", "", ""]
    if r["ld"]:
        v = list(r["ld"]["mean_r2_by_bin"].values())
        cells += [" / ".join(f"{v[i]:.4f}" for i in (3, 4, 5, 7, 8)),
                  f"{r['ld']['mean_ld_score_1cM']:.2f}"]
    else:
        cells += ["", ""]
    if r["ibd2"] and "hapibd" in r["ibd2"]:
        h = r["ibd2"]["hapibd"]["per_pair_per_1000cM"]
        cells.append(" / ".join(f"{h[k]:.4f}" for k in ("2-4", "4-6", "6-10")))
    else:
        cells.append("")
    if r["ibd4"] and "hapibd" in r["ibd4"]:
        h = r["ibd4"]["hapibd"]["per_pair_per_1000cM"]
        cells.append(" / ".join(f"{h[k]:.4f}" for k in ("4-6", "6-10")))
    else:
        cells.append("")
    dem, deme, _ = H.build(m["cand"], m["n_run"], m["R"], m.get("n_handoff"), m.get("n1"),
                           m.get("t1"))
    t, f, P = H.pair_density(dem, deme)
    a = H.ibd_counts(t, f, [(2, 4), (4, 6), (6, 10)])
    cells.append(" / ".join(f"{x:.4f}" for x in a))
    print("| " + " | ".join(cells) + " |")
