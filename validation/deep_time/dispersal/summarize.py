"""Dispersal refit: turn fast-path points into hap-IBD-equivalent place ratios and compare with the
real targets (F0).

For each R, the calibration (``calib_point.py`` with today's kernel) gives, per band, the
founders' background ``B = hap-IBD rate - exact run-in rate`` (calls per pair per 1000 cM, pairs
of degree <= 3 left out; 2-4 cM from the 2 cM run, longer bands from the 4 cM run). A fast-path
point's exact within and between rates ``R_w``, ``R_b`` then give the hap-IBD-equivalent ratio
``(B + R_w) / (B + R_b)``, and the same for every distance bin over the between-square rate.
The calibration's own exact rates converted this way are checked against its hap-IBD ratios.

Uncertainty here is Poisson on the segment counts (within and between treated as independent);
pair-level clustering is not in it, so seed replicates (F3) give the real noise.

Run: ``python summarize.py --f2 DIR [DIR ...] --calib DIR [--out FILE]``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = ("2-4", "4-6", "6-10", "10+")
DIST = ("same", "1-50", "50-100", "100-150", "150-300", "300-450", "450-600", ">600")


def rates(c: dict, grp: str, band: str, span: float):
    """Within and between rates per pair per 1000 cM, and their Poisson SEs."""
    g = c[grp]
    w, b = g[band]["within"], g[band]["between"]
    k = 1000.0 / span
    return (w / g["within_pairs"] * k, b / g["between_pairs"] * k,
            np.sqrt(w) / g["within_pairs"] * k, np.sqrt(b) / g["between_pairs"] * k)


def background(cal: dict) -> dict:
    """B per band (per pair per 1000 cM) from a calibration record."""
    n = cal["cohort"]["all_pairs"]
    out = {}
    for band in BANDS:
        run = "min2" if band == "2-4" else "min4"
        hap = cal["hapibd"][run]["all"][band] / n * 1000.0 / cal["hapibd"]["span_cm"]
        ex = cal["exact"]["all"][band] / n * 1000.0 / cal["exact"]["span_cm"]
        out[band] = {"hapibd": hap, "exact": ex, "B": hap - ex,
                     "runin_share": ex / hap if hap else None}
    return out


def converted(c: dict, span: float, B: dict) -> dict:
    out = {}
    for grp in ("center", "square"):
        for band in BANDS:
            w, b, sw, sb = rates(c, grp, band, span)
            r = (B[band] + w) / (B[band] + b)
            se = r * np.hypot(sw / (B[band] + w), sb / (B[band] + b))
            out.setdefault(grp, {})[band] = {"exact_ratio": w / b if b else None,
                                             "hapibd_equiv": r, "se": se}
    d = c["distance"]
    pairs = d["pairs"]
    for band in BANDS:
        k = 1000.0 / span
        between = sum(d[band][x] for x in DIST[1:]) / sum(pairs[x] for x in DIST[1:]) * k
        row = {}
        for x in DIST:
            if pairs[x] <= 0:
                continue
            rate = d[band][x] / pairs[x] * k
            row[x] = (B[band] + rate) / (B[band] + between)
        out.setdefault("distance", {})[band] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f2", nargs="+", default=["/n/scratch/users/n/nur479/dispersal_refit/f2",
                                             "/n/scratch/users/n/nur479/dispersal_refit/f3"],
                    help="directories of fast-path points (F2, F3)")
    ap.add_argument("--calib", default="/n/scratch/users/n/nur479/dispersal_refit/calib")
    ap.add_argument("--targets", default=os.path.join(HERE, "real_targets.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    real = json.load(open(a.targets))
    cals = {}
    for p in sorted(glob.glob(os.path.join(a.calib, "c_*.json"))):
        r = json.load(open(p))
        if "exact" not in r:
            continue
        cals[int(r["args"]["runin"])] = r
    res = {"backgrounds": {}, "calibration_check": {}, "points": []}
    for R, cal in cals.items():
        B = background(cal)
        res["backgrounds"][R] = B
        Bv = {k: v["B"] for k, v in B.items()}
        chk = converted(cal["exact"], cal["exact"]["span_cm"], Bv)
        meas = {}
        for grp in ("center", "square"):
            for band in BANDS:
                run = "min2" if band == "2-4" else "min4"
                w, b, _, _ = rates(cal["hapibd"][run], grp, band, cal["hapibd"]["span_cm"])
                meas.setdefault(grp, {})[band] = {"hapibd": w / b if b else None,
                                                  "predicted": chk[grp][band]["hapibd_equiv"]}
        res["calibration_check"][R] = meas
    for p in sorted(q for d in a.f2 for q in glob.glob(os.path.join(d, "p_*.json"))):
        r = json.load(open(p))
        if "exact" not in r or int(r["args"]["runin"]) not in cals:
            continue
        R = int(r["args"]["runin"])
        Bv = {k: v["B"] for k, v in res["backgrounds"][R].items()}
        conv = converted(r["exact"], r["exact"]["span_cm"], Bv)
        res["points"].append({"tag": r["tag"], "runin": R, "t_switch": r["args"]["t_switch"],
                              "long_e": r["args"]["long_e"], "scale_e": r["args"]["scale_e"],
                              "seed": r["args"]["seed"], "converted": conv,
                              "trait_end": r.get("trait_end"), "t_total_s": r.get("t_total_s"),
                              "peak_gb": r.get("peak_gb")})
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    # print
    print("backgrounds (calls per pair per 1000 cM):")
    for R, B in res["backgrounds"].items():
        print(f"  R={R}: " + "; ".join(f"{k} hap {v['hapibd']:.4g} exact {v['exact']:.4g} "
                                       f"run-in share {v['runin_share']:.2f}" for k, v in B.items()))
    for R, m in res["calibration_check"].items():
        for grp in m:
            print(f"  check R={R} {grp}: " + "; ".join(
                f"{b} hap {v['hapibd']:.3f} pred {v['predicted']:.3f}" for b, v in m[grp].items()))
    rb = real["bands"]
    print("real: center " + ", ".join(f"{b} {rb['ukcenter'][b]['ratio']:.3f}" for b in BANDS[1:])
          + "; square " + ", ".join(f"{b} {rb['ukbirth'][b]['ratio']:.3f}" for b in BANDS[1:]))
    for pt in sorted(res["points"], key=lambda x: (x["runin"], -x["long_e"], x["t_switch"],
                                                     x["scale_e"], x["seed"])):
        c, s = pt["converted"]["center"], pt["converted"]["square"]
        print(f"R={pt['runin']} long_e={pt['long_e']:<6g} t={pt['t_switch']} s={pt['scale_e']:g} "
              f"seed={pt['seed']} center " +
              " ".join(f"{b}:{c[b]['hapibd_equiv']:.3f}±{c[b]['se']:.3f}" for b in BANDS) +
              " | square " + " ".join(f"{b}:{s[b]['hapibd_equiv']:.3f}" for b in BANDS))


if __name__ == "__main__":
    main()
