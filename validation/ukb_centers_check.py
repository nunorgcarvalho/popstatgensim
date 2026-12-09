"""Version 3: the participants-per-center and same-center checks under two sets of center
coordinates, at the fitted design (no refit).

Builds one small version-3 population, samples the cohort with the design as fitted and with
the centers replaced by ``--old`` (JSON name -> [easting km, northing km]; default the
coordinates written from memory before the move to UK Biobank resource 11002), and prints
`calibration.geography_stats` against `UKB_GEO_TARGETS`, averaged over sampling seeds.

Run:  ``PYTHONPATH=src python validation/ukb_centers_check.py --old old.json``
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import popstatgensim as psg
from popstatgensim.cohort import family_structure, sample_cohort
from popstatgensim.cohort.calibration import UKB_GEO_TARGETS, cohort_stats, geography_stats
from popstatgensim.cohort.ukb_like import ukb_like_design, ukb_like_population


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--n-cohort", type=int, default=6000)
    ap.add_argument("--sites", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    old = {k: tuple(v) for k, v in json.load(open(a.old)).items()}
    pop = ukb_like_population(a.n_cohort, genome=psg.GenomeMap.human_like(a.sites), seed=a.seed,
                              version=3)
    res = {}
    shares = ukb_like_design(3).center_shares   # the same participant shares in both runs
    for label, kw in (("old", {"centers": old, "center_shares": shares}), ("new", {})):
        d = ukb_like_design(3, **kw)
        runs = []
        for k in range(a.seeds):
            sc = sample_cohort(pop, d, seed=100 + k)
            fs = family_structure(sc.cohort)
            s = cohort_stats(fs)
            s.update(geography_stats(sc.cohort, fs, d.places, seed=k))
            runs.append(s)
        res[label] = {k: float(np.mean([r[k] for r in runs if k in r]))
                      for k in runs[0] if isinstance(runs[0][k], (int, float))}
    keys = [k for k in UKB_GEO_TARGETS if k in res["new"]]
    print(f"{'statistic':28s}{'target':>9s}{'old':>9s}{'new':>9s}")
    for k in keys:
        print(f"{k:28s}{UKB_GEO_TARGETS[k]:9.4f}{res['old'].get(k, np.nan):9.4f}"
              f"{res['new'][k]:9.4f}")
    for k in ("n", "PO", "FS", "deg2+3", "MZ"):
        print(f"{k:28s}{'':9s}{res['old'][k]:9.2f}{res['new'][k]:9.2f}")
    # center-share error: mean absolute difference in share points
    cs = [k for k in keys if k.startswith("center_share_")]
    for lab in ("old", "new"):
        e = np.mean([abs(res[lab][k] - UKB_GEO_TARGETS[k]) for k in cs])
        print(f"mean |center share - target| {lab}: {100 * e:.3f} points")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
