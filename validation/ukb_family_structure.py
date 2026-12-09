"""Simulate UK Biobank-like cohorts and tabulate their family structure beside UK Biobank's.

Each replicate builds a population with `cohort.ukb_like_population` (its own seed), recruits
a cohort with the recipe's design (version 2, ``"ukb_like_families_v2"``, by default;
``--version 1``: ``"ukb_like_families"``; ``--version 3``: `UKBLikeDesign`, with the geography
statistics of `calibration.geography_stats` against `UKB_GEO_TARGETS`) and tabulates it with
`cohort.family_structure.family_structure` (KING classes from exact IBD). The table gives UK
Biobank's counts (`UKB_FAMILY_COUNTS`, aggregates) and the simulated ones per 10,000
participants (replicates pooled, with the replicate SD) and scaled to UK Biobank's 487,661.

Distant relatives are checked against Nait Saada et al. 2020 (Nat Commun 11:6130, Fig. 3a):
the share of participants whose closest relative (largest total IBD, in cM) shares at least
the expected amount of a second cousin (226.5 cM; UKB 23.4%) or a third cousin (56.6 cM; UKB
64.6%). These are reported, not fitted: the simulation's IBD comes only from its pedigree (about
ten generations of unrelated founders), while UK Biobank's also comes from deeper shared
ancestry and from regional recruitment, and FastSMC's totals for close relatives run low. A
third threshold, 630 cM (KING's third-degree bound, kinship 0.0442, as total IBD on the 35.6 M
map), is compared with KING's share of participants with a relative up to third degree (147,428
of 487,661, 30.2%); Nait Saada et al.'s curve has fewer participants at 226.5 cM (23.4%) than
KING has at 630 cM, so its totals for close relatives cannot be read as KING's.

Run: ``PYTHONPATH=src python validation/ukb_family_structure.py --n-cohort 10000 --reps 4``
(about 4 minutes and 10 GB per replicate at 10,000; ``--n-cohort 2000 --reps 1`` for a quick
look). Writes ``ukb_family_structure.{md,json}`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

#: Nait Saada et al. 2020, Fig. 3a: share of participants whose closest relative shares at
#: least this many cM (expected sharing of second and third cousins, 2 G (1/2)^(2(k+1))).
NAIT_SAADA_CLOSEST = {226.5: 0.234, 56.6: 0.646}
#: KING's third-degree bound as total IBD (4 x 0.0442 x 3562 cM), and UK Biobank's share of
#: participants with a KING relative up to third degree.
KING_DEG3_CM, KING_DEG3_SHARE = 630.0, 147_428 / 487_661


def closest_relative_shares(pop, idx, thresholds=(KING_DEG3_CM, *NAIT_SAADA_CLOSEST), min_cm=2.0):
    """Share of ``idx`` whose largest total IBD (sum of haplotype segments of at least
    ``min_cm``, cM) with any other member reaches each threshold."""
    from popstatgensim.cohort.relatedness import ibd_segments_among

    seg = ibd_segments_among(pop, idx, min_cm=min_cm)
    n_all = pop.individuals.n
    key = seg.i * n_all + seg.j
    keys, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, weights=seg.end_cm - seg.start_cm, minlength=keys.size)
    best = {}
    for a, b, t in zip((keys // n_all).tolist(), (keys % n_all).tolist(), tot.tolist()):
        best[a] = max(best.get(a, 0.0), t)
        best[b] = max(best.get(b, 0.0), t)
    vals = np.array(list(best.values()) + [0.0] * (len(idx) - len(best)))
    return {float(t): float(np.mean(vals >= t)) for t in thresholds}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cohort", type=int, default=10_000)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1, help="seed of the first replicate")
    ap.add_argument("--sites", type=int, default=2000, help="sites on the human-like map")
    ap.add_argument("--no-distant", action="store_true", help="skip the closest-relative check")
    ap.add_argument("--version", type=int, default=2,
                    help="recipe version (cohort.ukb_like; default 2, the current default)")
    ap.add_argument("--out", default="validation_out")
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim.cohort import ukb_like_cohort
    from popstatgensim.cohort.calibration import (UKB_FACTS, UKB_GEO_TARGETS, geography_stats,
                                                  population_stats, target_table)
    from popstatgensim.cohort.family_structure import (UKB_FAMILY_COUNTS, compare_table,
                                                       family_structure)

    os.makedirs(a.out, exist_ok=True)
    counts, reps = [], []
    for r in range(a.reps):
        t0 = time.time()
        sc = ukb_like_cohort(a.n_cohort, seed=a.seed + r, version=a.version,
                             genome=psg.GenomeMap.human_like(a.sites))
        fs = family_structure(sc.cohort)
        rec = fs.to_dict()
        rec.update(seed=a.seed + r, n_eligible=sc.n_eligible, n_enriched=int(sc.enriched.sum()))
        rec["population"] = population_stats(sc.cohort.pop)
        yb = np.floor(sc.cohort.attr("birth_year"))
        rec["birth_year_deciles"] = np.percentile(yb, np.arange(10, 100, 10)).tolist()
        if a.version == 3:
            from popstatgensim.cohort.ukb_like import ukb_like_design
            rec["geography"] = geography_stats(sc.cohort, fs, ukb_like_design(3).places)
            co = np.asarray(sc.cohort.pop.individuals.attrs["co_twin"])
            ywin = np.floor(np.asarray(sc.cohort.pop.individuals.attrs["birth_year"]))
            win = (ywin >= 1937) & (ywin <= 1970)
            rec["population"]["twin_share"] = float(np.mean(co[win] >= 0))
            rec["cohort_twin_share"] = float(np.mean(co[sc.cohort.idx] >= 0))
            rec["female_share"] = float(np.mean(np.asarray(sc.cohort.pop.individuals.sex)
                                                [sc.cohort.idx] == 0))
        if not a.no_distant:
            rec["closest_relative"] = closest_relative_shares(sc.cohort.pop, sc.cohort.idx)
        counts.append(fs.as_counts())
        reps.append(rec)
        print(f"replicate {r}: n={fs.n} pairs={fs.pairs} ({time.time() - t0:.0f}s)", flush=True)

    table = compare_table(counts, UKB_FAMILY_COUNTS)
    lines = [f"# UK Biobank-like cohorts (recipe version {a.version}): {a.reps} replicate(s) of "
             f"about {a.n_cohort:,}", "",
             table, ""]
    if not a.no_distant:
        lines += ["| closest relative shares at least | UKB | simulated |", "|---|---|---|"]
        ref = {KING_DEG3_CM: KING_DEG3_SHARE, **NAIT_SAADA_CLOSEST}
        for t, u in ref.items():
            v = [rec["closest_relative"][t] for rec in reps]
            lines.append(f"| {t} cM | {u:.1%} | {np.mean(v):.1%} |")
    ps = [rec["population"] for rec in reps]
    dec = np.mean([rec["birth_year_deciles"] for rec in reps], axis=0)
    lines += ["", "| population (born 1937-1970) | UKB / literature | simulated |", "|---|---|---|",
              f"| full siblings | {UKB_FACTS['full_sibs_reported']:.2f} (reported) | "
              f"{np.mean([p['full_sibs'] for p in ps]):.2f} |",
              f"| half siblings | - | {np.mean([p['half_sibs'] for p in ps]):.2f} |",
              f"| parents with offspring by 2+ partners | - | "
              f"{np.mean([p['parents_mpf'] for p in ps]):.3f} |",
              f"| cohort birth-year deciles | {UKB_FACTS['birth_year_deciles'][1:-1]} | "
              f"{tuple(int(round(x)) for x in dec)} |"]
    if a.version == 3:
        geo = [rec["geography"] for rec in reps]
        names = [k for k in UKB_GEO_TARGETS if not k.startswith("center_share")]
        lines += ["", "Geography (shares; per replicate mean +- SD):", "",
                  target_table(geo, UKB_GEO_TARGETS, names), "",
                  target_table(geo, UKB_GEO_TARGETS,
                               [k for k in UKB_GEO_TARGETS if k.startswith("center_share")]), "",
                  "| related share by center | simulated (mean) |", "|---|---|"]
        for k in sorted({k for g in geo for k in g if k.startswith("related_share_")}):
            lines.append(f"| {k[14:]} | {np.mean([g[k] for g in geo if k in g]):.2f} |")
        lines += ["", "| twins | UKB | simulated |", "|---|---|---|",
                  f"| share of participants who are twins | "
                  f"{UKB_FACTS['multiple_birth_share']:.4f} (any multiple birth) | "
                  f"{np.mean([r['cohort_twin_share'] for r in reps]):.4f} |",
                  f"| female share | 0.544 | {np.mean([r['female_share'] for r in reps]):.3f} |"]
    md = "\n".join(lines)
    print(md)
    with open(os.path.join(a.out, "ukb_family_structure.md"), "w") as f:
        f.write(md + "\n")
    with open(os.path.join(a.out, "ukb_family_structure.json"), "w") as f:
        json.dump({"args": vars(a), "replicates": reps}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
