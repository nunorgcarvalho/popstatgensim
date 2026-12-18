"""Validation gate of the shortcut founders (generator D) against msprime, at the founders.

The same regional history (`founders.RegionalHistory` on ``gb_regions(6)``: six regions of Great
Britain plus its two isolates, islands migration ``m``, merge ``T`` generations above the
hand-off ``R``) is drawn two ways on one chromosome: generator D (`founders.shortcut`) and the
exact coalescent (msprime, Hudson). Both sample ``n`` haplotypes per region at the hand-off.

Reported (aggregates only), against the analytic target (`analysis.founder_ibd`, depths up to
``tau_max``, chromosome ends included):

- IBD per length band, segments per haplotype pair and Morgan, by region pair and grouped
  (within a main region, within an isolate, between main regions, main and isolate);
- multi-way sharing: the probability that three haplotypes share an ancestor at a depth cut,
  over the square of the pair probability;
- F_ST between regions: msprime (branch, all depths), analytic (`deme_fst`), D from its labels
  (``(F_w - F_b) / (1 - F_b)``) and from its alleles (Hudson, ratio of averages);
- per-founder spread: the mean and SD of each haplotype's segment count by band.

    python validation/shortcut_founders_gate.py OUT_DIR [--n-per-region 300] [--morgans 1]
        [--m 0.03] [--t-merge 200] [--runin 30] [--seed 1] [--sites 20000]

msprime IBD: tskit's exact segments with MRCA at most ``tau_max`` generations above the
samples, touching pieces with the same MRCA merged (unmerged, tskit undercounts 0.5-5 cM two- to
three-fold). D: maximal runs of a shared label, touching pieces of a pair merged.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numba as nb
import numpy as np

BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 13.0), (13.0, 35.0)]
CUTS = [55.0, 115.0, 220.0, 300.0]


# ---------------------------------------------------------------------------------------------
# segments from label pieces
# ---------------------------------------------------------------------------------------------

@nb.njit(cache=True)
def _sweep(hap, start, end, gstart, cap, oi, oj, os_, oe):
    n = 0
    for g in range(gstart.shape[0] - 1):
        a, b = gstart[g], gstart[g + 1]
        for i in range(a, b):
            for k in range(i + 1, b):
                if start[k] >= end[i]:
                    break
                if hap[k] == hap[i]:
                    continue
                s = max(start[i], start[k])
                e = min(end[i], end[k])
                if e > s:
                    if n >= cap:
                        return -1
                    oi[n] = min(hap[i], hap[k])
                    oj[n] = max(hap[i], hap[k])
                    os_[n] = s
                    oe[n] = e
                    n += 1
    return n


def label_segments(o, s, e, lab, chrom_ticks, tpm):
    """Pairwise IBD segments (i, j, start_cm-free length in Morgans) from top-label pieces of
    founder haplotypes (owner ``o``); runs of one label, touching pieces of a pair merged."""
    chrom = np.searchsorted(chrom_ticks, s, side="right") - 1
    key = chrom.astype(np.int64) * (int(lab.max()) + 1) + lab
    order = np.lexsort((s, key))
    hap, st, en, key = o[order], s[order], e[order], key[order]
    gstart = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True]).astype(np.int64)
    sizes = np.diff(gstart)
    cap = int(max(1_000_000, 4 * float(np.sum(sizes * (sizes - 1) / 2)) / max(1, 1)))
    cap = min(cap, 400_000_000)
    while True:
        bufs = (np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap, np.int64),
                np.empty(cap, np.int64))
        n = _sweep(hap, st, en, gstart, cap, *bufs)
        if n >= 0:
            break
        cap *= 2
    i, j, ss, ee = (b[:n] for b in bufs)
    oo = np.lexsort((ss, j, i))
    i, j, ss, ee = i[oo], j[oo], ss[oo], ee[oo]
    new = np.r_[True, ~((i[1:] == i[:-1]) & (j[1:] == j[:-1]) & (ss[1:] == ee[:-1]))]
    idx = np.flatnonzero(new)
    last = np.r_[idx[1:] - 1, i.size - 1]
    return dict(i=i[idx], j=j[idx], length=(ee[last] - ss[idx]) / tpm)


# ---------------------------------------------------------------------------------------------
# msprime
# ---------------------------------------------------------------------------------------------

def msprime_run(history, runin, n_per_region, L_cm, seed):
    import msprime

    dem = history.demography(runin)
    samples = {d: n_per_region // 2 for d in history.demes}
    return msprime.sim_ancestry(samples=samples, demography=dem, sequence_length=L_cm,
                                recombination_rate=0.01, random_seed=seed, ploidy=2,
                                discrete_genome=False)


def msprime_segments(ts, max_time):
    res = ts.ibd_segments(min_span=0.0, max_time=max_time, store_segments=True)
    I, J, Ls = [], [], []
    n_raw = 0
    for (a, b), segs in res.items():
        left, right, node = np.asarray(segs.left), np.asarray(segs.right), np.asarray(segs.node)
        n_raw += left.size
        o = np.argsort(left)
        left, right, node = left[o], right[o], node[o]
        new = np.r_[True, ~((left[1:] == right[:-1]) & (node[1:] == node[:-1]))]
        idx = np.flatnonzero(new)
        st = left[idx]
        en = right[np.r_[idx[1:] - 1, left.size - 1]]
        keep = (en - st) >= 0.25
        I.append(np.full(int(keep.sum()), min(a, b), np.int64))
        J.append(np.full(int(keep.sum()), max(a, b), np.int64))
        Ls.append((en - st)[keep] / 100.0)
    return dict(i=np.concatenate(I), j=np.concatenate(J), length=np.concatenate(Ls)), n_raw


def msprime_clusters_at(ts, x_cm, cut, n):
    tree = ts.at(x_cm)
    t = ts.nodes_time
    out = np.empty(n, np.int64)
    for smp in range(n):
        u = smp
        while True:
            p = tree.parent(u)
            if p == -1 or t[p] > cut:
                break
            u = p
        out[smp] = u if u != smp else -1 - smp
    return out


# ---------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------

def band_matrix(seg, region, K, L_morgans):
    """(K, K, n_bands) segments per haplotype pair per Morgan, and counts."""
    nr = np.bincount(region, minlength=K).astype(float)
    pairs = np.outer(nr, nr)
    pairs[np.diag_indices(K)] = nr * (nr - 1) / 2
    out = np.zeros((K, K, len(BANDS)))
    cnt = np.zeros((K, K, len(BANDS)), dtype=np.int64)
    ri, rj = region[seg["i"]], region[seg["j"]]
    a, b = np.minimum(ri, rj), np.maximum(ri, rj)
    for k, (lo, hi) in enumerate(BANDS):
        sel = (seg["length"] >= lo / 100) & (seg["length"] < hi / 100)
        c = np.zeros((K, K), dtype=np.int64)
        np.add.at(c, (a[sel], b[sel]), 1)
        c = c + np.triu(c, 1).T
        cnt[..., k] = c
        out[..., k] = c / pairs / L_morgans
    return out, cnt, pairs


def grouped(mat, cnt, pairs, isolate):
    main = np.flatnonzero(~isolate)
    iso = np.flatnonzero(isolate)
    groups = {"within_main": [(r, r) for r in main], "within_isolate": [(r, r) for r in iso],
              "between_main": [(r, s) for r in main for s in main if r < s],
              "main_isolate": [(r, s) for r in main for s in iso]}
    out = {}
    for g, prs in groups.items():
        if not prs:
            continue
        w = np.array([pairs[r, s] for r, s in prs])
        c = np.array([cnt[r, s] for r, s in prs]).sum(0)
        v = np.array([mat[r, s] * pairs[r, s] for r, s in prs]).sum(0) / w.sum()
        out[g] = {"rate": v.tolist(), "n_segments": c.tolist()}
    return out


def target_matrix(history, runin, L_cm, tau_max):
    from popstatgensim.analysis.founder_ibd import band_ibd, coalescence_densities

    dens = coalescence_densities(history.demography(runin), list(history.demes),
                                 min_length_cm=0.5, method="pair_chain")
    full = band_ibd(dens, BANDS, genome_cm=[L_cm]).segments / (L_cm / 100.0)
    keep = dens.t < tau_max
    dens.f_w = dens.f_w * keep[None, None, :]
    cut = band_ibd(dens, BANDS, genome_cm=[L_cm]).segments / (L_cm / 100.0)
    return cut, full


def analytic_fst(history, runin, t_max=20000.0):
    """Hudson F_ST 1 - (T_rr + T_ss) / (2 T_rs) from the pair chain's mean coalescence times
    (beyond ``t_max``: the last epoch's single deme, mean 2N more)."""
    from popstatgensim.analysis.founder_ibd import coalescence_densities

    dem = history.demography(runin)
    d = coalescence_densities(dem, list(history.demes), t_max=t_max, method="pair_chain",
                              dt_far=20.0)
    n_last = max(p.start_size for p in dem.debug().epochs[-1].populations)
    T = (d.f_w * d.t).sum(-1) + d.uncoalesced * (t_max + 2.0 * n_last)
    dg = np.diag(T)
    F = 1.0 - (dg[:, None] + dg[None, :]) / (2.0 * T)
    np.fill_diagonal(F, 0.0)
    return F


def cluster_stats(ids):
    v = ids[ids >= 0]
    if v.size == 0:
        return np.zeros(2)
    _, c = np.unique(v, return_counts=True)
    return np.array([np.sum(c * (c - 1) / 2), np.sum(c * (c - 1) * (c - 2) / 6)], float)


def per_hap(seg, n, region=None, isolate=None):
    """Mean, SD and CV of each haplotype's segment count by band: over all haplotypes, and over
    the main regions' haplotypes counting segments with main-region partners only."""
    out = {}
    groups = [("all", None)]
    if region is not None and isolate is not None and isolate.any():
        groups.append(("main", ~isolate[region]))
    for gname, keep in groups:
        for lo, hi in ((1.0, 2.0), (2.0, 5.0)):
            sel = (seg["length"] >= lo / 100) & (seg["length"] < hi / 100)
            if keep is not None:
                sel &= keep[seg["i"]] & keep[seg["j"]]
            c = (np.bincount(seg["i"][sel], minlength=n)
                 + np.bincount(seg["j"][sel], minlength=n))
            if keep is not None:
                c = c[keep]
            out[f"{gname} {lo:g}-{hi:g}"] = {
                "mean": float(c.mean()), "sd": float(c.std()),
                "cv": float(c.std() / c.mean()) if c.mean() > 0 else None}
    return out


def hudson_fst(G, region, K):
    """(K, K) Hudson F_ST (ratio of averages) from (n_haps, M) alleles."""
    p = np.stack([G[region == r].mean(0) for r in range(K)])
    nr = np.bincount(region, minlength=K)
    hw = np.stack([2 * p[r] * (1 - p[r]) * nr[r] / (nr[r] - 1) for r in range(K)])
    F = np.zeros((K, K))
    for r in range(K):
        for s in range(r + 1, K):
            num = (p[r] - p[s]) ** 2 - hw[r] / (2 * nr[r]) - hw[s] / (2 * nr[s])
            den = p[r] * (1 - p[s]) + p[s] * (1 - p[r])
            F[r, s] = F[s, r] = num.sum() / den.sum()
    return F


def summarize_fst(F, isolate):
    main = np.flatnonzero(~isolate)
    iso = np.flatnonzero(isolate)
    mm = [F[r, s] for r in main for s in main if r < s]
    mi = [F[r, s] for r in main for s in iso]
    return {"main_main_mean": float(np.mean(mm)),
            "main_isolate_mean": float(np.mean(mi)) if mi else None}


# ---------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n-per-region", type=int, default=300)
    ap.add_argument("--morgans", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--m", type=float, default=0.03)
    ap.add_argument("--t-merge", type=float, default=200.0)
    ap.add_argument("--runin", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sites", type=int, default=20000)
    ap.add_argument("--probes", type=int, default=40)
    ap.add_argument("--skip-msprime", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from popstatgensim.founders.regional import RegionalHistory
    from popstatgensim.founders.shortcut import NestedLabels, Shortcut
    from popstatgensim.genome.map import GenomeMap
    from popstatgensim.population.regions import gb_regions

    timing = {}
    t0 = time.time()
    rm = gb_regions(a.k)
    hist = RegionalHistory(weights=np.asarray(rm.population, float), names=tuple(rm.names),
                           isolates=tuple(bool(b) for b in rm.isolate), migration=a.m,
                           t_merge=a.t_merge)
    K = hist.K
    isolate = np.asarray(rm.isolate, bool)
    n = a.n_per_region * K
    region = np.repeat(np.arange(K), a.n_per_region)
    sc = Shortcut(history=hist, n_founders=K * 10, runin=a.runin)
    tg, levels = sc.calibration()
    tau_max = float(sc.edges[-1])
    timing["calibrate_s"] = time.time() - t0
    L_cm = 100.0 * a.morgans
    mp = GenomeMap.uniform(a.sites, n_chrom=1, morgans=a.morgans)
    tpm = float(mp.ticks_per_morgan)

    # --- generator D
    t1 = time.time()
    lab = NestedLabels(levels, region, hist.shares, np.asarray(mp.chrom_ticks, np.int64), tpm,
                       a.seed * 7919 + 13)
    tot = mp.total_ticks
    o, s, e, L = lab.compose(np.arange(n), np.zeros(n, np.int64), np.full(n, tot, np.int64),
                             np.arange(n))
    timing["D_compose_s"] = time.time() - t1
    timing["D_top_pieces_per_hap_per_morgan"] = o.size / n / a.morgans
    t1 = time.time()
    segD = label_segments(o, s, e, L, np.asarray(mp.chrom_ticks, np.int64), tpm)
    timing["D_segments_s"] = time.time() - t1

    # alleles: model frequencies uniform on 0.05-0.95
    from popstatgensim.founders.shortcut import ShortcutHaplotypes

    rng = np.random.default_rng(a.seed)
    p = rng.uniform(0.05, 0.95, a.sites)
    t1 = time.time()
    H = ShortcutHaplotypes(lab, mp, p, a.seed * 31 + 5)
    G = H.block(0, a.sites)
    timing["D_alleles_s"] = time.time() - t1
    fst_D_alleles = hudson_fst(G.astype(float), region, K)
    realized_dev = float(np.sqrt(np.mean((G.mean(0) - p) ** 2 / (p * (1 - p)))))

    # labels at probes: multi-way, and label-based F_ST
    xs_cm = (np.arange(a.probes) + 0.5) * L_cm / a.probes
    xt = (xs_cm / 100.0 * tpm).astype(np.int64)
    edges = np.asarray(sc.edges)
    mwD = {c: np.zeros(2) for c in CUTS}
    same_w = same_b = 0.0
    nr = np.bincount(region, minlength=K).astype(float)
    pw = np.outer(nr, nr)
    pw[np.diag_indices(K)] = nr * (nr - 1) / 2
    lab_share = np.zeros((K, K))
    for x in xt:
        for c in CUTS:
            lvl = int(np.flatnonzero(edges == c)[0])
            ids = lab.ancestors_at(np.arange(n), np.full(n, x), lvl)
            mwD[c] += cluster_stats(ids)
        top = lab.ancestors_at(np.arange(n), np.full(n, x))
        for r in range(K):
            for q in range(r, K):
                A, B = top[region == r], top[region == q]
                if r == q:
                    _, cc = np.unique(A, return_counts=True)
                    lab_share[r, r] += np.sum(cc * (cc - 1) / 2)
                else:
                    ua, ca = np.unique(A, return_counts=True)
                    ub, cb = np.unique(B, return_counts=True)
                    com, ia, ib = np.intersect1d(ua, ub, return_indices=True)
                    v = float(np.sum(ca[ia] * cb[ib]))
                    lab_share[r, q] += v
                    lab_share[q, r] += v
    Fprob = lab_share / pw / len(xt)
    fst_D_labels = np.zeros((K, K))
    for r in range(K):
        for q in range(r + 1, K):
            fw = 0.5 * (Fprob[r, r] + Fprob[q, q])
            fb = Fprob[r, q]
            fst_D_labels[r, q] = fst_D_labels[q, r] = (fw - fb) / (1 - fb)

    # --- msprime
    segM = None
    if not a.skip_msprime:
        t1 = time.time()
        ts = msprime_run(hist, a.runin, a.n_per_region, L_cm, a.seed * 101 + 7)
        timing["msprime_sim_s"] = time.time() - t1
        timing["msprime_trees"] = ts.num_trees
        t1 = time.time()
        segM, nraw = msprime_segments(ts, tau_max)
        timing["msprime_ibd_s"] = time.time() - t1
        timing["msprime_raw_pieces"] = int(nraw)
        mwM = {c: np.zeros(2) for c in CUTS}
        for x in xs_cm:
            for c in CUTS:
                mwM[c] += cluster_stats(msprime_clusters_at(ts, x, c, n))
        sets = [list(range(r * a.n_per_region, (r + 1) * a.n_per_region)) for r in range(K)]
        idx = [(r, q) for r in range(K) for q in range(r + 1, K)]
        # Hudson's F_ST = 1 - (pi_r + pi_s) / (2 d_rs) (tskit's Fst is another definition)
        pi = np.atleast_1d(ts.diversity(sets, mode="branch"))
        dv = np.atleast_1d(ts.divergence(sets, indexes=idx, mode="branch"))
        fst_M = np.zeros((K, K))
        for (r, q), v in zip(idx, dv):
            fst_M[r, q] = fst_M[q, r] = 1.0 - (pi[r] + pi[q]) / (2.0 * v)

    # --- targets
    tgt_cut, tgt_full = target_matrix(hist, a.runin, L_cm, tau_max)
    fst_an = analytic_fst(hist, a.runin)
    # D's own expected F_ST from its calibrated levels (labels to tau_max, alleles independent
    # per label): (F_w - F_b) / (1 - F_b) with F the model's coalescence probabilities
    Fm = np.sum([np.asarray(d["F_model"]) for d in levels], axis=0)
    Ft = np.sum([np.asarray(d["F"]) for d in levels], axis=0)
    fst_D_model = np.zeros((K, K))
    fst_target_cut = np.zeros((K, K))
    for r in range(K):
        for q in range(r + 1, K):
            for M_, out in ((Fm, fst_D_model), (Ft, fst_target_cut)):
                fw = 0.5 * (M_[r, r] + M_[q, q])
                out[r, q] = out[q, r] = (fw - M_[r, q]) / (1 - M_[r, q])

    matD, cntD, pairs = band_matrix(segD, region, K, a.morgans)
    res = {"settings": vars(a), "regions": list(hist.names), "isolate": isolate.tolist(),
           "shares": hist.shares.tolist(), "tau_max": tau_max, "levels": [
               {k: d[k] for k in ("level", "tau", "lam", "alpha", "pooled", "P")} for d in levels],
           "bands_cm": BANDS, "timing": timing}
    eye = np.ones((K, K))
    res["target"] = grouped(tgt_cut, np.zeros((K, K, len(BANDS)), int), pairs, isolate)
    res["target_all_depths"] = grouped(tgt_full, np.zeros((K, K, len(BANDS)), int), pairs,
                                       isolate)
    res["D"] = grouped(matD, cntD, pairs, isolate)
    res["D_per_hap"] = per_hap(segD, n, region, isolate)
    res["fst"] = {"analytic_all_depths": summarize_fst(fst_an, isolate),
                  "analytic_to_tau_max": summarize_fst(fst_target_cut, isolate),
                  "D_model": summarize_fst(fst_D_model, isolate),
                  "D_labels": summarize_fst(fst_D_labels, isolate),
                  "D_alleles": summarize_fst(fst_D_alleles, isolate)}
    res["D_realized_freq_rms_z"] = realized_dev
    pairs_all = n * (n - 1) / 2
    trip = n * (n - 1) * (n - 2) / 6
    res["multiway"] = {}
    srcs = [("D", mwD)] + ([] if segM is None else [("msprime", mwM)])
    for nm, acc in srcs:
        res["multiway"][nm] = {}
        for c in CUTS:
            pp = acc[c][0] / len(xt) / pairs_all
            p3 = acc[c][1] / len(xt) / trip
            res["multiway"][nm][str(int(c))] = {"p_pair": pp, "p_triple": p3,
                                                "triple_over_pair_sq": p3 / pp ** 2 if pp else None}
    if segM is not None:
        matM, cntM, _ = band_matrix(segM, region, K, a.morgans)
        res["msprime"] = grouped(matM, cntM, pairs, isolate)
        res["msprime_per_hap"] = per_hap(segM, n, region, isolate)
        res["fst"]["msprime_branch"] = summarize_fst(fst_M, isolate)
        np.save(os.path.join(a.out, "bands_msprime.npy"), matM)
    np.save(os.path.join(a.out, "bands_D.npy"), matD)
    np.save(os.path.join(a.out, "bands_target.npy"), tgt_cut)
    res["fst_matrices"] = {"analytic": fst_an.tolist(), "D_model": fst_D_model.tolist(),
                           "analytic_to_tau_max": fst_target_cut.tolist(),
                           "D_labels": fst_D_labels.tolist(),
                           "D_alleles": fst_D_alleles.tolist()}
    if segM is not None:
        res["fst_matrices"]["msprime_branch"] = fst_M.tolist()
    with open(os.path.join(a.out, "gate.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    # a short printout
    for g in res["D"]:
        print(g, "target", np.round(res["target"][g]["rate"], 6))
        print(g, "D/target", np.round(np.array(res["D"][g]["rate"]) / res["target"][g]["rate"], 3))
        if segM is not None:
            print(g, "msp/target", np.round(np.array(res["msprime"][g]["rate"])
                                            / res["target"][g]["rate"], 3))
    print(json.dumps(res["fst"], indent=1))
    print(json.dumps(res["multiway"], indent=1))
    print(json.dumps({"D": res["D_per_hap"], "msprime": res.get("msprime_per_hap")}, indent=1))
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    sys.exit(main())
