"""Dispersal refit (D-0176, D-0178): stage C with a two-epoch mobility and a 10+ cM band.

Used twice:

* **calibration** (``--long-e 0.08 --scale-e 25.4``: today's kernel throughout) at R = 30 and
  R = 50: hap-IBD calls and exact run-in segments on the same cohort give the founders'
  background ``B = hap-IBD rate - exact run-in rate`` per band, which turns the fast path's exact
  ratios into hap-IBD-equivalent ones, ``(B + R_w) / (B + R_b)``;
* **finalists** (step F5): the fitted early epoch, checked end to end.

Everything is stage C's (`validation/deep_time/stage2/stage_c.py`, reused by import): coalescent
founders from the size curve (cached per chromosome, ``--cache-only``; the founder tile store),
the run-in's sizes with the births tail, trait-based assortative mating in every generation
(D-0170), hap-IBD at the same settings (2 cM run for 2-4 cM, 4 cM run for longer bands), pairs of
pedigree degree <= 3 left out. Added here: the early epoch, the 10+ cM band, and counts by place
and by birth-square distance in the units of `fit_point` (so the two pool). Aggregates only.

Run: ``python calib_point.py --runin 30 --long-e 0.08 --scale-e 25.4 --t-switch 3 --seed 2
--chroms 21,22 --tile-processes 8 --out DIR`` (``--cache-only 21`` first for a new R).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stage2"))
sys.path.insert(0, os.path.dirname(HERE))

import fit_point as FP                                      # noqa: E402
import stage_c as SC                                        # noqa: E402


def build(a):
    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.founders import histories as H
    from popstatgensim.simulation.population import Population
    from runin_pilot import TRAITS

    h = SC.register(a.curve_scale)                  # stage C's curve name: its founder caches
    sim = profiles.simulation(SC.PROFILE)
    ny = sim.population_size(a.n_cohort)
    table = H.runin_census(h.size_at, a.runin, n_per_generation=ny, handoff_ratio=0.82,
                           tail=a.tail, tail_shape="ew_births")
    n0 = H.handoff_founders(h.size_at, a.runin, handoff_ratio=0.82)
    ep = FP.early_epoch(a.long_e, a.scale_e, a.stay_e)
    fam = profiles.population("uk_1900_1970@5", generations=a.runin,
                              dispersal_history=[{"generations": a.runin - a.t_switch, **ep}]).family
    eps = fam.structures(ny)
    ps, _ = sim.population_profile._prepare(ny, a.seed, False,
                                            {"genome": psg.GenomeMap.human_like(200)})
    d = ps.to_dict()
    d["genome"] = {"kind": "sites", "select": "array"}
    d["founders"] = SC.coalescent_spec(a, n0).to_dict()
    d["schedule"] = []
    d["traits"] = TRAITS
    d["target_sizes"] = {"sizes": {str(g): int(n) for g, n in table.items()}}
    d["structure"] = eps[0][1].to_dict()
    so = {**(d.get("storage_options") or {}), "lazy_founders": True}
    if a.tile_processes:
        so["founder_tiles"] = {"dir": a.tile_dir, "processes": int(a.tile_processes)}
    d["storage_options"] = so
    return sim, Population.from_spec(d), ny, n0, table, eps, ep


def counts(seg_i, seg_j, L, idx, center, sq, rxy, n_all, drop):
    return {"center": FP.place_counts(seg_i, seg_j, L, idx, center, n_all, drop),
            "square": FP.place_counts(seg_i, seg_j, L, idx, np.maximum(sq, 0), n_all, drop,
                                      valid=sq >= 0),
            "distance": FP.distance_counts(seg_i, seg_j, L, idx, sq, rxy, n_all, drop),
            "all": {nm: int(((L >= lo) & (L < hi) & ~np.isin(
                np.minimum(seg_i, seg_j) * n_all + np.maximum(seg_i, seg_j), drop)).sum())
                for (lo, hi), nm in zip(FP.BANDS, FP.BAND_NAMES)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runin", type=int, default=30)
    ap.add_argument("--t-switch", type=int, default=3)
    ap.add_argument("--long-e", type=float, default=0.08)
    ap.add_argument("--scale-e", type=float, default=25.4)
    ap.add_argument("--stay-e", type=float, default=0.85)
    ap.add_argument("--n-cohort", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--chroms", default="21,22")
    ap.add_argument("--cache-only", default=None)
    ap.add_argument("--curve-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--java-gb", type=int, default=32)
    ap.add_argument("--tile-processes", type=int, default=0)
    ap.add_argument("--tile-dir", default=os.environ.get("POPSTATGENSIM_TILE_CACHE"))
    ap.add_argument("--targets", default=os.path.join(HERE, "real_targets.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.chroms = [c.strip() for c in str(a.chroms).split(",")]
    if a.cache_only:
        return SC.cache_only(a)
    import runin_pilot as RP
    from popstatgensim.cohort.relatedness import ibd_segments_among

    os.makedirs(a.out, exist_ok=True)
    tag = (f"c_R{a.runin}_t{a.t_switch}_l{a.long_e:g}_s{a.scale_e:g}_st{a.stay_e:g}"
           f"_n{a.n_cohort}_seed{a.seed}" + ("" if a.curve_scale == 1 else f"_x{a.curve_scale:g}"))
    path = os.path.join(a.out, tag + ".json")
    rec = {"tag": tag, "args": vars(a), "curve": SC.NAME, "profile": SC.PROFILE,
           "mating": "D-0170: trait-based assortative mating every run-in generation",
           "epochs": {"modern": FP.MODERN}}

    def save():
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, default=float)

    t0 = time.time()
    sim, pop, ny, n0, table, eps, ep = build(a)
    rec["epochs"]["early"] = ep
    rec["epochs"]["generations"] = [g for g, _ in eps]
    rec.update(n_per_generation=ny, founders=n0, t_build_s=time.time() - t0)
    RP.log(f"{tag}: built, founders {n0}, epochs {rec['epochs']['generations']}")
    tm = RP.trait_mating(pop.mating)
    t = time.time()
    pop.run(eps[0][0], mating=tm)
    for g, S in eps[1:]:
        pop.run(g, structure=S)
    rec["t_run_s"] = time.time() - t
    sizes = [int(pop.individuals.generation_slice(g).stop - pop.individuals.generation_slice(g).start)
             for g in range(pop.n_generations)]
    rec["size_ok"] = len(sizes) == a.runin + 1 and all(sizes[g] == table[g] for g in range(1, a.runin + 1))
    rec["peak_gb_after_run"] = RP.peak_gb()
    save()

    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    n_all = pop.individuals.n
    drop = RP.close_pairs(pop, idx)
    center = np.asarray(sim.ascertainment_profile.family.centers_of(pop, idx)[0], dtype=np.int64)
    x = np.asarray(pop.individuals.attrs["x"], dtype=float)[idx]
    y = np.asarray(pop.individuals.attrs["y"], dtype=float)[idx]
    key = np.floor(x / 100).astype(np.int64) * 100 + np.floor(y / 100).astype(np.int64)
    _, rkeys, rxy = FP.real_squares(a.targets)
    pos = {int(k): i for i, k in enumerate(rkeys)}
    sq = np.array([pos.get(int(k), -1) for k in key], dtype=np.int64)
    n = idx.size
    rec["cohort"] = {"n": int(n), "close_pairs_deg3": int(drop.size),
                     "all_pairs": n * (n - 1) / 2 - drop.size,
                     "in_real_squares": float((sq >= 0).mean())}
    save()

    work = os.path.join(a.out, tag + ".work")
    os.makedirs(work, exist_ok=True)
    span, segs = 0.0, {2.0: [], 4.0: []}
    for c_name in a.chroms:
        c = a.chroms.index(c_name)
        vcf, mpf, sp, m = SC.write_inputs(pop, idx, c, work)
        span += sp
        for mc in (2.0, 4.0):
            segs[mc].append(SC.run_hapibd(vcf, mpf, os.path.join(work, f"c{c + 1}_m{mc:g}"), mc, a))
        os.remove(vcf)
        RP.log(f"chr{c_name}: {m} sites, {sp:.1f} cM")
    rec["hapibd"] = {"span_cm": span}
    for mc in (2.0, 4.0):
        i = idx[np.concatenate([s[0] for s in segs[mc]])]
        j = idx[np.concatenate([s[1] for s in segs[mc]])]
        L = np.concatenate([s[2] for s in segs[mc]])
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        rec["hapibd"][f"min{mc:g}"] = counts(lo, hi, L, idx, center, sq, rxy, n_all, drop)
    save()
    t = time.time()
    ex = ibd_segments_among(pop, idx, min_cm=2.0)
    # exact segments on the same chromosomes as the hap-IBD calls (the store's map holds the
    # array-rule sites of a.chroms only), so B = hap-IBD rate - exact rate per band
    rec["exact"] = counts(ex.i, ex.j, np.asarray(ex.length_cm), idx, center, sq, rxy, n_all, drop)
    rec["exact"]["span_cm"] = float(np.sum(pop.map.chrom_cm))
    rec["exact"]["t_s"] = time.time() - t
    rec["t_total_s"] = time.time() - t0
    rec["peak_gb"] = RP.peak_gb()
    save()
    RP.log(f"wrote {path} ({rec['t_total_s']:.0f} s, peak {rec['peak_gb']:.1f} GB)")


if __name__ == "__main__":
    main()
