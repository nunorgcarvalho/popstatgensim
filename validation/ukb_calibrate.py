"""Fit the UK Biobank-like recipe on one population: one point of the outer (population) grid.

Builds a version-2 population (`cohort.ukb_like`, ``"ukb_parents"`` mating with the given
multi-partner scale; or, with ``--partners uk_1970``, version 1's mating), records its
demographic statistics (`calibration.population_stats`), measures the KING/pedigree ratio of
pooled second- and third-degree pairs once, fits the sampling design's four knobs to UK
Biobank's pooled deg2+3, FS, PO and two-parent ratio (`calibration.calibrate_design`, pedigree
classes with the KING ratio applied), and evaluates the fitted design on fresh sampling seeds
with KING classes. The deg2/deg3 split, sibling-group sizes and related individuals are then
compared across grid points (``--collect``) to choose the multi-partner scale.

Run one point:  ``PYTHONPATH=src python validation/ukb_calibrate.py --mpf-scale 0.25 --out d``
Collect:        ``PYTHONPATH=src python validation/ukb_calibrate.py --collect d/*.json``
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

KNOBS = {"fraction": "deg2+3", "enrich_siblings": "FS", "enrich_parent_offspring": "PO",
         "enrich_mates": "two_parent_ratio"}
REPORT = ["PO", "FS", "deg2", "deg3", "deg2+3", "two_parent_ratio", "fs_groups",
          "fs_groups_3plus", "fs_groups_5plus", "related", "rdr_offspring"]


def run_point(a):
    import popstatgensim as psg
    from popstatgensim.cohort import SamplingDesign, family_structure, sample_cohort
    from popstatgensim.cohort.calibration import (UKB_TARGETS, calibrate_design, cohort_stats,
                                                  population_stats, target_table)
    from popstatgensim.cohort.ukb_like import ukb_like_mating, ukb_like_population

    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    if a.partners == "uk_1970":
        mating = ukb_like_mating(version=1)
        label = "uk_1970"
    else:
        mating = ukb_like_mating(version=2, mpf_scale=a.mpf_scale)
        label = f"mpf{a.mpf_scale:g}"
    pop = ukb_like_population(a.n_gen * 0.040, genome=psg.GenomeMap.human_like(a.sites),
                              seed=a.seed, version=2, mating=mating)
    log(f"built {label}: {pop}")
    ps = population_stats(pop)
    log(f"population: {ps}")

    # calibration needs fixed per-person random numbers (cohort.ascertainment)
    design = SamplingDesign.preset("ukb_like_families_v2", uniforms="per_person")
    if a.flat_years:
        design = design.replace(year_quantiles=None)
    if a.start:
        design = design.replace(**json.loads(a.start))
    # KING / pedigree ratio of pooled deg2+3 at the starting design (one cohort)
    fs = family_structure(sample_cohort(pop, design, seed=999).cohort)
    st = cohort_stats(fs)
    kratio = st["deg2+3"] / max(st["ped_deg2"] + st["ped_deg3"], 1e-9)
    log(f"KING/pedigree deg2+3 ratio {kratio:.3f}")

    res = calibrate_design(pop, design, KNOBS, seeds=tuple(range(1, a.nseeds + 1)),
                           iters=a.iters, corrections={"deg2+3": kratio}, log=log)
    finals = []
    for k in range(a.nverify):
        sc = sample_cohort(pop, res.design, seed=5000 + k)
        fs = family_structure(sc.cohort)
        s = cohort_stats(fs)
        yb = np.floor(np.asarray(pop.individuals.attrs["birth_year"])[sc.cohort.idx])
        s["birth_year_deciles"] = np.percentile(yb, np.arange(10, 100, 10)).tolist()
        s["king_by_truth"] = fs.king_by_truth
        finals.append(s)
        log(f"verify {k}: n={s['n']} " + " ".join(f"{r}={s[r]:.2f}" for r in REPORT))
    table = target_table(finals, UKB_TARGETS, REPORT)
    log("\n" + table)
    os.makedirs(a.out, exist_ok=True)
    out = {"label": label, "args": vars(a), "population": ps, "king_ratio_deg23": kratio,
           "x": res.x, "history": [{"x": h["x"], "stats": h["stats"]} for h in res.history],
           "verify": finals, "seconds": time.time() - t0}
    with open(os.path.join(a.out, f"calib_{label}{'_flat' if a.flat_years else ''}.json"),
              "w") as f:
        json.dump(out, f, indent=1, default=str)


def collect(paths):
    from popstatgensim.cohort.calibration import UKB_FACTS, UKB_TARGETS

    rows = []
    for p in sorted(paths):
        d = json.load(open(p))
        v = d["verify"]
        m = {k: float(np.mean([s[k] for s in v])) for k in REPORT}
        m["deg2_share_HS"] = float(np.mean([s.get("deg2_share_HS", np.nan) for s in v]))
        rows.append((d["label"] + ("_flat" if d["args"].get("flat_years") else ""), d, m))
    hdr = ["point", "parents MPF", "half sibs", "full sibs", "fraction", "e_sib", "e_po",
           "e_mates"] + [f"{k} ratio" for k in REPORT] + ["deg2 HS share"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for lab, d, m in rows:
        ps, x = d["population"], d["x"]
        cells = [lab, f"{ps['parents_mpf']:.3f}", f"{ps['half_sibs']:.3f}",
                 f"{ps['full_sibs']:.2f}", f"{x['fraction']:.4f}", f"{x['enrich_siblings']:.4f}",
                 f"{x['enrich_parent_offspring']:.4f}", f"{x['enrich_mates']:.3f}"]
        cells += [f"{m[k] / UKB_TARGETS[k]:.2f}" for k in REPORT]
        cells.append(f"{m['deg2_share_HS']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print(f"\nUK Biobank reported full siblings: {UKB_FACTS['full_sibs_reported']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mpf-scale", type=float, default=0.25)
    ap.add_argument("--partners", choices=["ukb_parents", "uk_1970"], default="ukb_parents")
    ap.add_argument("--flat-years", action="store_true", help="no age-specific participation")
    ap.add_argument("--n-gen", type=int, default=400_000, help="individuals per generation")
    ap.add_argument("--sites", type=int, default=500)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--nseeds", type=int, default=3)
    ap.add_argument("--nverify", type=int, default=3)
    ap.add_argument("--start", default=None, help="JSON of starting knob values")
    ap.add_argument("--out", default="calib_out")
    ap.add_argument("--collect", nargs="*", default=None)
    a = ap.parse_args()
    if a.collect is not None:
        collect([p for g in a.collect for p in glob.glob(g)])
    else:
        run_point(a)


if __name__ == "__main__":
    main()
