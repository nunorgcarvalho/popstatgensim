"""Tables of stage D (``stage_d.py`` records): cohort relative counts against the UK Biobank targets,
sibships and cousins, Ne / N in the tail and above it, for the births-shaped and flat tails.

Run: ``python summarize_d.py DIR`` (prints markdown; writes ``DIR/summary_d.json``).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

TARGETS = {"PO": 128.1, "FS": 463.8, "deg2": 227.2, "deg3": 1369.8, "deg2+3": 1597.0, "MZ": 3.67,
           "two_parent_ratio": 0.257, "fs_groups": 412.2, "fs_groups_3plus": 22.4,
           "fs_groups_5plus": 0.246, "related": 3023.0, "rdr_offspring": 946.0}


def one(d):
    R, K = d["args"]["runin"], d["args"]["tail"]
    ne = d["ne"]
    tail = [e for e in ne if e["g"] > R - K]
    above = [e for e in ne if e["g"] <= R - K]
    out = {"n_cohort": d["args"]["n_cohort"], "shape": d["args"]["tail_shape"],
           "sizes_tail": d["realized_sizes"][R - K:], "size_ok": d["size_ok"],
           "ne_over_n_above": float(np.mean([e["Ne_over_N"] for e in above])),
           "ne_over_n_tail": [round(e["Ne_over_N"], 3) for e in tail],
           "childless_tail": [round(e["childless_share"], 3) for e in tail],
           "children_mean_tail": [round(e["children_per_adult_mean"], 3) for e in tail],
           "sibships": d["sibships"], "kin": d["kin"], "wall_s": d["wall_s"], "peak_gb": d["peak_gb"]}
    keys = [k for k in TARGETS if k in d["cohorts"][0]]
    c = {k: float(np.mean([x[k] for x in d["cohorts"]])) for k in keys}
    out["cohort"] = c
    out["cohort_over_target"] = {k: c[k] / TARGETS[k] for k in keys}
    out["cohort_n"] = [x["n"] for x in d["cohorts"]]
    out["cohort_extra"] = {k: [x[k] for x in d["cohorts"]] for k in d["cohorts"][0]
                           if k not in keys and k != "n"}
    return out


def main(dirn):
    rows = [one(json.load(open(p))) for p in sorted(glob.glob(os.path.join(dirn, "d_*.json")))]
    rows.sort(key=lambda r: (r["n_cohort"], r["shape"]))
    with open(os.path.join(dirn, "summary_d.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    ks = ["PO", "FS", "deg2", "deg3", "deg2+3", "MZ", "two_parent_ratio", "fs_groups_3plus", "related"]
    print("| cohort | tail | " + " | ".join(ks) + " |")
    print("|---|---|" + "---|" * len(ks))
    print("| target | | " + " | ".join(f"{TARGETS[k]:g}" for k in ks) + " |")
    for r in rows:
        print(f"| {r['n_cohort']} | {r['shape']} | " + " | ".join(
            f"{r['cohort'].get(k, float('nan')):.3g}" for k in ks) + " |")
    print()
    for r in rows:
        k1 = r["kin"][0]
        s1 = [s for s in r["sibships"]][:2]
        print(f"{r['n_cohort']} {r['shape']}: tail sizes {r['sizes_tail']}; Ne/N above "
              f"{r['ne_over_n_above']:.3f}, tail {r['ne_over_n_tail']}; childless {r['childless_tail']}")
        print(f"   gen {k1['generation']}: full sibs {k1['full_sibs']['mean']:.2f}, half "
              f"{k1['half_sibs']['mean']:.2f}, 1st cousins {k1['first_cousins']['mean']:.2f}, "
              f"2nd cousins {k1['second_cousins']['mean']:.2f}; sibship mean "
              + ", ".join(f"g{s['generation']} {s['mean']:.2f}" for s in s1)
              + f"; {r['wall_s']:.0f} s, {r['peak_gb']:.1f} GB")


if __name__ == "__main__":
    main(sys.argv[1])
