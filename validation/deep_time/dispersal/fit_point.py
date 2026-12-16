"""Dispersal refit (D-0176, D-0178), steps F1-F3: one point of the fast path.

One forward run of the run-in under a two-epoch mobility (``dispersal_history`` of
`profiles.families.ukb_like.UK1900To1970`), measured by exact run-in IBD only:

* the population: ``simulation:ukb_like@5``'s geography, families and ages (version 6 =
  version 5 on the size curve), the run-in's sizes from the fitted curve ``uk_fitted@2`` with the
  England and Wales births tail (D-0169, D-0174), ``R`` generations from the hand-off, trait-based
  assortative mating in every generation (D-0170, the run-in pilot's arm A);
* the founders: the profile's own (realistic, unstructured, placed by cell size), as many as the
  curve's census at the hand-off. Founder genotypes do not enter the genealogy except through
  the trait, so exact run-in IBD is what coalescent founders would give, statistically;
* mobility: the early epoch's kernel is ``Dispersal(stay, scale_e, long_e, balance)`` and its
  family moves ``Dispersal(0.90, scale_e, 0.06 * long_e / 0.08, balance)``; the last ``t_switch``
  generations keep the profile's own kernels (fitted to relatives' birthplaces);
* measured on the UK Biobank-like cohort: exact segments since the founders, in the bands 2-4,
  4-6, 6-10 and 10+ cM, pairs of pedigree degree <= 3 left out, counted within and between places
  (assessment center; 100 km birth square, restricted to the real target's 36 squares) and by
  distance between birth squares (the real squares' centroids, the bins of F0).

Counts are saved, not only ratios, so seeds pool and the hap-IBD-equivalent ratio
``(B + R_w) / (B + R_b)`` can be formed later with the background ``B`` of a stage C calibration.
Aggregates only.

Run: ``python fit_point.py --runin 30 --long-e 0.02 --scale-e 25.4 --t-switch 3 --seed 1
--n-cohort 20000 --out DIR``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # runin_pilot

PROFILE = "simulation:ukb_like@5"
CURVE = "uk_fitted@2"
BANDS = ((2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, np.inf))
BAND_NAMES = ("2-4", "4-6", "6-10", "10+")
DIST_EDGES = (0.0, 50.0, 100.0, 150.0, 300.0, 450.0, 600.0)     # as F0 (same square apart)
DIST_NAMES = ("same", "1-50", "50-100", "100-150", "150-300", "300-450", "450-600", ">600")
MODERN = {"dispersal": {"stay": 0.85, "scale": 25.4, "long": 0.08, "balance": True},
          "family_moves": {"stay": 0.90, "scale": 25.4, "long": 0.06, "balance": True}}


def early_epoch(long_e: float, scale_e: float, stay_e: float) -> dict:
    """The early epoch's kernels: adults' long share ``long_e`` and local scale ``scale_e``; the
    family moves' long share scaled by the same factor as the adults'."""
    f = long_e / MODERN["dispersal"]["long"]
    return {"dispersal": {"stay": stay_e, "scale": scale_e, "long": long_e, "balance": True},
            "family_moves": {"stay": MODERN["family_moves"]["stay"], "scale": scale_e,
                             "long": MODERN["family_moves"]["long"] * f, "balance": True}}


def curve(scale: float) -> str:
    """The curve's name: ``uk_fitted@2``, or for smoke tests only a copy with every size times
    ``scale``, registered in this process as ``dispersal_smoke@0``."""
    if scale == 1.0:
        return CURVE
    import dataclasses

    from popstatgensim.founders import histories as H

    graph = json.loads(json.dumps(H.curve_graph(H.UK_FITTED_2_KNOTS)))
    for dm in graph["demes"]:
        for e in dm["epochs"]:
            for k in ("start_size", "end_size"):
                if k in e:
                    e[k] = e[k] * scale
    H.HISTORIES["dispersal_smoke@0"] = dataclasses.replace(
        H.history(CURVE), name="dispersal_smoke@0", graph=graph,
        status="provisional", description="smoke test: uk_fitted@2 scaled")
    return "dispersal_smoke@0"


def build(a):
    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.founders import histories as H
    from popstatgensim.simulation.population import Population
    from runin_pilot import TRAITS

    sim = profiles.simulation(PROFILE)
    ny = sim.population_size(a.n_cohort)
    cv = curve(a.curve_scale)
    table = H.runin_census(cv, a.runin, n_per_generation=ny, handoff_ratio=0.82,
                           tail=a.tail, tail_shape="ew_births")
    n0 = H.handoff_founders(cv, a.runin, handoff_ratio=0.82)
    ep = early_epoch(a.long_e, a.scale_e, a.stay_e)
    hist = [{"generations": a.runin - a.t_switch, **ep}]
    fam = profiles.population("uk_1900_1970@5", generations=a.runin,
                              dispersal_history=hist).family
    eps = fam.structures(ny)
    ps, _ = sim.population_profile._prepare(
        ny, a.seed, False, {"genome": psg.GenomeMap.human_like(a.sites, a.n_chrom)})
    d = ps.to_dict()
    f = d["founders"]
    f["base"]["n"] = int(n0)                 # the census at the hand-off
    d["schedule"] = []
    d["traits"] = TRAITS
    d["target_sizes"] = {"sizes": {str(g): int(n) for g, n in table.items()}}
    d["structure"] = eps[0][1].to_dict()
    d["storage_options"] = {**(d.get("storage_options") or {}), "lazy_founders": True}
    pop = Population.from_spec(d)
    return sim, pop, ny, n0, table, eps, ep


def place_counts(seg_i, seg_j, L, idx, code, n_all, drop, valid=None):
    """Within/between segment counts by band and the matching pair counts, among the cohort
    members with ``valid`` (default all); ``code`` aligned with ``idx`` (sorted)."""
    valid = np.ones(idx.size, bool) if valid is None else valid
    key = np.minimum(seg_i, seg_j) * n_all + np.maximum(seg_i, seg_j)
    pi, pj = np.searchsorted(idx, seg_i), np.searchsorted(idx, seg_j)
    ok = ~np.isin(key, drop) & valid[pi] & valid[pj]
    same = code[pi] == code[pj]
    cnt = np.bincount(code[valid], minlength=int(code.max()) + 1).astype(float)
    m = valid.sum()
    n_within = float((cnt * (cnt - 1) / 2).sum())
    n_between = m * (m - 1) / 2 - n_within
    da, db = drop // n_all, drop % n_all
    ia, ib = np.searchsorted(idx, da), np.searchsorted(idx, db)
    dv = valid[ia] & valid[ib]
    dsame = (code[ia] == code[ib]) & dv
    n_within -= float(dsame.sum())
    n_between -= float((dv & ~dsame).sum())
    out = {"within_pairs": n_within, "between_pairs": n_between, "n_places": int((cnt > 0).sum())}
    for (lo, hi), nm in zip(BANDS, BAND_NAMES):
        inb = ok & (L >= lo) & (L < hi)
        out[nm] = {"within": int((inb & same).sum()), "between": int((inb & ~same).sum())}
    return out


def distance_counts(seg_i, seg_j, L, idx, sq, centroid, n_all, drop):
    """Segment and pair counts by distance between birth squares (``sq`` = index into
    ``centroid`` or -1), bins of F0."""
    valid = sq >= 0
    K = centroid.shape[0]
    d = np.hypot(centroid[:, None, 0] - centroid[None, :, 0],
                 centroid[:, None, 1] - centroid[None, :, 1])
    b = np.searchsorted(DIST_EDGES[1:], d, side="left") + 1
    np.fill_diagonal(b, 0)                                        # same square
    n = np.bincount(sq[valid], minlength=K).astype(float)
    npair = np.outer(n, n)
    np.fill_diagonal(npair, n * (n - 1) / 2)
    da, db = drop // n_all, drop % n_all
    sa, sb = sq[np.searchsorted(idx, da)], sq[np.searchsorted(idx, db)]
    dv = (sa >= 0) & (sb >= 0)
    np.subtract.at(npair, (sa[dv], sb[dv]), 1.0)
    off = dv & (sa != sb)
    np.subtract.at(npair, (sb[off], sa[off]), 1.0)
    iu = np.triu_indices(K)
    pairs_by_bin = np.bincount(b[iu], weights=npair[iu], minlength=len(DIST_NAMES))
    key = np.minimum(seg_i, seg_j) * n_all + np.maximum(seg_i, seg_j)
    qi, qj = sq[np.searchsorted(idx, seg_i)], sq[np.searchsorted(idx, seg_j)]
    ok = ~np.isin(key, drop) & (qi >= 0) & (qj >= 0)
    sb_ = b[qi[ok], qj[ok]]
    out = {"pairs": dict(zip(DIST_NAMES, pairs_by_bin.tolist()))}
    for (lo, hi), nm in zip(BANDS, BAND_NAMES):
        inb = (L[ok] >= lo) & (L[ok] < hi)
        out[nm] = dict(zip(DIST_NAMES, np.bincount(sb_[inb], minlength=len(DIST_NAMES)).tolist()))
    return out


def real_squares(path):
    with open(path) as fh:
        r = json.load(fh)["birth_squares"]
    xy = np.asarray(r["centroid_km"], dtype=float)
    keys = (np.floor(xy[:, 0] / 100).astype(np.int64) * 100 + np.floor(xy[:, 1] / 100).astype(np.int64))
    return r["labels"], keys, xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runin", type=int, default=30)
    ap.add_argument("--t-switch", type=int, default=3)
    ap.add_argument("--long-e", type=float, required=True)
    ap.add_argument("--scale-e", type=float, default=25.4)
    ap.add_argument("--stay-e", type=float, default=0.85)
    ap.add_argument("--n-cohort", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sites", type=int, default=3000)
    ap.add_argument("--n-chrom", type=int, default=4, help="first autosomes (map length)")
    ap.add_argument("--curve-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--targets", default=os.path.join(HERE, "real_targets.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import runin_pilot as RP
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from popstatgensim.quantities import bundles as Q

    os.makedirs(a.out, exist_ok=True)
    tag = (f"p_R{a.runin}_t{a.t_switch}_l{a.long_e:g}_s{a.scale_e:g}_st{a.stay_e:g}"
           f"_n{a.n_cohort}_seed{a.seed}" + ("" if a.curve_scale == 1 else f"_x{a.curve_scale:g}"))
    path = os.path.join(a.out, tag + ".json")
    rec = {"tag": tag, "args": vars(a), "profile": PROFILE, "curve": CURVE,
           "mating": "D-0170: trait-based assortative mating every run-in generation",
           "epochs": {"modern": MODERN}}

    def save():
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, default=float)

    t0 = time.time()
    sim, pop, ny, n0, table, eps, ep = build(a)
    rec["epochs"]["early"] = ep
    rec["epochs"]["generations"] = [g for g, _ in eps]
    rec.update(n_per_generation=ny, founders=n0, t_build_s=time.time() - t0,
               map_cm=float(np.sum(pop.map.chrom_cm)))
    RP.log(f"{tag}: built, founders {n0}, epochs {rec['epochs']['generations']}")
    tm = RP.trait_mating(pop.mating)
    t = time.time()
    (g1, _), rest = eps[0], eps[1:]
    pop.run(g1, mating=tm)                    # the first epoch's structure is the population's own
    for g, S in rest:
        pop.run(g, structure=S)
    rec["t_run_s"] = time.time() - t
    sizes = [int(pop.individuals.generation_slice(g).stop - pop.individuals.generation_slice(g).start)
             for g in range(pop.n_generations)]
    rec["size_ok"] = len(sizes) == a.runin + 1 and all(sizes[g] == table[g] for g in range(1, a.runin + 1))
    rec["schedule_long"] = [None if ph.get("structure") is None else
                            ph["structure"]["dispersal"]["long"] for ph in pop.schedule]
    q = Q.am_quantities(pop, "y", drift=False, hw_departure=False)
    rec["trait_end"] = {"V_A": q.V_A, "V_Y": q.V_Y, "rho_y": q.rho_y, "rho_g": q.rho_g}
    rec["peak_gb_after_run"] = RP.peak_gb()
    RP.log(f"ran in {rec['t_run_s']:.0f} s, size_ok {rec['size_ok']}")
    save()

    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    n_all = pop.individuals.n
    drop = RP.close_pairs(pop, idx)
    center = np.asarray(sim.ascertainment_profile.family.centers_of(pop, idx)[0], dtype=np.int64)
    x = np.asarray(pop.individuals.attrs["x"], dtype=float)[idx]
    y = np.asarray(pop.individuals.attrs["y"], dtype=float)[idx]
    key = np.floor(x / 100).astype(np.int64) * 100 + np.floor(y / 100).astype(np.int64)
    labels, rkeys, rxy = real_squares(a.targets)
    pos = {int(k): i for i, k in enumerate(rkeys)}
    sq = np.array([pos.get(int(k), -1) for k in key], dtype=np.int64)
    rec["cohort"] = {"n": int(idx.size), "close_pairs_deg3": int(drop.size),
                     "in_real_squares": float((sq >= 0).mean())}
    t = time.time()
    seg = ibd_segments_among(pop, idx, min_cm=2.0)
    span = float(rec["map_cm"])
    rec["exact"] = {"span_cm": span, "segments": int(seg.i.size),
                    "all_pairs": idx.size * (idx.size - 1) / 2 - drop.size}
    L = np.asarray(seg.length_cm)
    rec["exact"]["center"] = place_counts(seg.i, seg.j, L, idx, center, n_all, drop)
    rec["exact"]["square"] = place_counts(seg.i, seg.j, L, idx, np.maximum(sq, 0), n_all, drop,
                                          valid=sq >= 0)
    rec["exact"]["distance"] = distance_counts(seg.i, seg.j, L, idx, sq, rxy, n_all, drop)
    for grp in ("center", "square"):
        c = rec["exact"][grp]
        c["ratio"] = {nm: (c[nm]["within"] / c["within_pairs"]) /
                      (c[nm]["between"] / c["between_pairs"]) if c[nm]["between"] else None
                      for nm in BAND_NAMES}
    rec["exact"]["t_s"] = time.time() - t
    rec["t_total_s"] = time.time() - t0
    rec["peak_gb"] = RP.peak_gb()
    save()
    RP.log(f"{tag}: center {rec['exact']['center']['ratio']}, square {rec['exact']['square']['ratio']}"
           f" ({rec['t_total_s']:.0f} s, peak {rec['peak_gb']:.1f} GB)")


if __name__ == "__main__":
    main()
