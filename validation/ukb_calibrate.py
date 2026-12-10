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

**Version 3** (``--version 3``): builds the version-3 population (twins, the map with its
dispersal kernel), records the twin shares, and fits the six knobs of `UKBLikeDesign`
in rounds: the four knobs above (as version 2), then ``move``, the chance of a later move, to
the share of parent-offspring pairs recruited at the same center, then ``enrich_twins`` to the
identical-twin pairs (a small count: more seeds and secant steps; one six-knob Newton fit with
a single Jacobian went astray); ``--family-sd`` also fits the shared effect by nuclear family
and center to the full siblings' share with `calibration.geography_stats` as extra statistics; the verification adds the
geography statistics against `calibration.UKB_GEO_TARGETS`.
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
GEO_REPORT = ["same_center_MZ", "same_center_PO", "same_center_FS", "same_center_deg2",
              "same_center_deg3", "same_center_related", "same_center_random",
              "related_per_pair", "relatives_0", "relatives_1", "relatives_2+"]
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

    design = SamplingDesign.preset("ukb_like_families_v2")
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


def run_point_v3(a):
    import popstatgensim as psg
    from popstatgensim.cohort import family_structure, sample_cohort
    from popstatgensim.cohort.calibration import (UKB_GEO_TARGETS, UKB_TARGETS, calibrate_design,
                                                  cohort_stats, geography_stats,
                                                  population_stats, target_table)
    from popstatgensim.cohort.ukb_like import UKB_LIKE_V3, ukb_like_design, ukb_like_population

    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    from popstatgensim.cohort.ukb_like import (founder_deme_map, ukb_like_mating,
                                               ukb_like_structure)

    n_cohort = a.n_gen * UKB_LIKE_V3["yield"]
    extra = {}
    if (a.births is not None or a.family_moves is not None or a.dispersal is not None
            or a.map is not None):
        # births per cell, moves of families between births, adults' dispersal kernel
        # (default: the recipe's; `Structure`)
        n = int(np.ceil(n_cohort / UKB_LIKE_V3["yield"]))
        fm = ... if a.family_moves is None else json.loads(a.family_moves)
        S = ukb_like_structure(n + n % 2, 3, births=a.births, family_moves=fm,
                               dispersal=None if a.dispersal is None else json.loads(a.dispersal),
                               map=None if a.map is None else json.loads(a.map))
        extra = {"structure": S, "deme_map": founder_deme_map(S)}
    pop = ukb_like_population(n_cohort, genome=psg.GenomeMap.human_like(a.sites), seed=a.seed,
                              version=3, mating=ukb_like_mating(version=3, mpf_scale=a.mpf_scale),
                              **extra)
    log(f"built version 3: {pop}")
    ps = population_stats(pop)
    ind = pop.individuals
    yb = np.floor(np.asarray(ind.attrs["birth_year"]))
    win = (yb >= 1937) & (yb <= 1970)
    co, mz = np.asarray(ind.attrs["co_twin"]), np.asarray(ind.attrs["twin_mz"])
    ps["twin_share"] = float(np.mean(co[win] >= 0))
    ps["mz_share_of_twins"] = float(np.mean(mz[win & (co >= 0)] == 1))
    log(f"population: {ps}")

    design = ukb_like_design(3)
    if a.start:
        design = design.replace(**json.loads(a.start))
    targets = {**UKB_TARGETS, **UKB_GEO_TARGETS}
    seeds = tuple(range(1, a.nseeds + 1))

    fs = family_structure(sample_cohort(pop, design, seed=999).cohort)
    st = cohort_stats(fs)
    kratio = st["deg2+3"] / max(st["ped_deg2"] + st["ped_deg3"], 1e-9)
    log(f"KING/pedigree deg2+3 ratio {kratio:.3f}")

    def stat_at(d, name, sds):
        """A statistic pooled over seeds (counts summed for MZ pairs)."""
        num = den = 0.0
        for sd in sds:
            sc = sample_cohort(pop, d, seed=sd)
            fs = family_structure(sc.cohort, classify="pedigree")
            if name == "MZ":
                num += fs.pairs["MZ"] * 1e4
                den += fs.n
            else:   # the design's own places: their later moves change with the knob
                num += geography_stats(sc.cohort, fs, d.places)[name] * fs.n
                den += fs.n
        return num / den

    def fit_1d(d, knob, name, x0, x1, sds, lo=0.0, hi=1.0):
        """Secant steps on one knob (the statistic is close to linear in it)."""
        f0, f1 = stat_at(d.replace(**{knob: x0}), name, sds), None
        f1 = stat_at(d.replace(**{knob: x1}), name, sds)
        for _ in range(2):
            if f1 == f0:
                break
            x2 = float(np.clip(x1 + (targets[name] - f1) * (x1 - x0) / (f1 - f0), lo, hi))
            log(f"  {knob}: {x0:.4g}->{f0:.4g}, {x1:.4g}->{f1:.4g}; next {x2:.4g}")
            x0, f0, x1 = x1, f1, x2
            f1 = stat_at(d.replace(**{knob: x1}), name, sds)
        log(f"  {knob} = {x1:.4g}: {name} {f1:.4g} (target {targets[name]:.4g})")
        return float(f"{x1:.4g}")

    # Rounds of: the four family knobs (as version 2), then the later move to the
    # parent-offspring same-center share, then the twins' referral to the MZ pairs (a small
    # count: more seeds, and a secant rather than a Jacobian).
    history = []
    for rnd in range(a.rounds):
        res = calibrate_design(pop, design, KNOBS, targets=targets, seeds=seeds, iters=a.iters,
                               corrections={"deg2+3": kratio}, log=log)
        design = res.design
        mv = fit_1d(design, "move", "same_center_PO", design.move,
                    min(0.9, design.move * 1.5 + 0.02), seeds, hi=0.9)
        design = design.replace(move=mv)
        tw = fit_1d(design, "enrich_twins", "MZ", 0.0, max(design.enrich_twins, 0.2),
                    tuple(range(1, 3 * a.nseeds + 1)))
        design = design.replace(enrich_twins=tw)
        if a.family_sd:
            fsd = fit_1d(design, "family_sd", "same_center_FS", design.family_sd,
                         design.family_sd + 0.5, seeds, hi=3.0)
            design = design.replace(family_sd=fsd)
        log(f"round {rnd}: {design.to_dict()}")
        history.append({"x": res.x, "move": mv, "enrich_twins": tw,
                        "history": [{"x": h["x"], "stats": h["stats"]} for h in res.history]})
    res.design, res.x = design, {**res.x, "move": design.move,
                                 "enrich_twins": design.enrich_twins,
                                 "family_sd": design.family_sd}
    res.history = history
    finals = []
    n_gen = ind.n / (UKB_LIKE_V3["generations"] + 1)
    for k in range(a.nverify):
        sc = sample_cohort(pop, res.design, seed=5000 + k)
        fs = family_structure(sc.cohort)
        s = cohort_stats(fs)
        s.update(geography_stats(sc.cohort, fs, res.design.places, seed=k))
        s["yield"] = s["n"] / n_gen
        yb = np.floor(np.asarray(ind.attrs["birth_year"])[sc.cohort.idx])
        s["birth_year_deciles"] = np.percentile(yb, np.arange(10, 100, 10)).tolist()
        s["female_share"] = float(np.mean(np.asarray(ind.sex)[sc.cohort.idx] == 0))
        s["king_by_truth"] = fs.king_by_truth
        finals.append(s)
        log(f"verify {k}: n={s['n']} yield={s['yield']:.4f} "
            + " ".join(f"{r}={s.get(r, np.nan):.3f}" for r in REPORT + ["MZ"] + GEO_REPORT))
    log("\n" + target_table(finals, UKB_TARGETS, REPORT + ["MZ"]))
    geo_names = [k for k in UKB_GEO_TARGETS if not k.startswith("center_share")]
    log("\n" + target_table(finals, UKB_GEO_TARGETS, geo_names))
    log("\n" + target_table(finals, UKB_GEO_TARGETS,
                             [k for k in UKB_GEO_TARGETS if k.startswith("center_share")]))
    os.makedirs(a.out, exist_ok=True)
    out = {"label": "v3", "args": vars(a), "population": ps, "king_ratio_deg23": kratio,
           "x": res.x, "rounds": res.history, "verify": finals, "seconds": time.time() - t0}
    with open(os.path.join(a.out, f"calib_v3_mpf{a.mpf_scale:g}_seed{a.seed}"
                           f"{'_' + a.births if a.births else ''}{a.tag}.json"), "w") as f:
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
    ap.add_argument("--version", type=int, choices=[2, 3], default=2)
    ap.add_argument("--rounds", type=int, default=2, help="version 3: rounds of the fit")
    ap.add_argument("--family-sd", action="store_true",
                    help="version 3: also fit the shared effect by nuclear family and center to the same-center share of full siblings")
    ap.add_argument("--mpf-scale", type=float, default=0.25)
    ap.add_argument("--births", choices=["fixed", "adults", "unions"], default=None,
                    help="version 3: births per map cell fixed, following the adults, or "
                         "drawn by the unions "
                         "(default: the recipe's)")
    ap.add_argument("--family-moves", default=None,
                    help="version 3: JSON Dispersal of family moves between births, or null "
                         "(default: the recipe's)")
    ap.add_argument("--dispersal", default=None,
                    help="version 3: JSON Dispersal of the adults (default: the recipe's)")
    ap.add_argument("--map", default=None,
                    help="version 3: JSON map, e.g. {\"density\": \"gb_1975_20km\", "
                         "\"min_size\": 50} or a uniform rectangle (default: the recipe's)")
    ap.add_argument("--tag", default="", help="suffix of the output file")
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
    elif a.version == 3:
        run_point_v3(a)
    else:
        run_point(a)


if __name__ == "__main__":
    main()
