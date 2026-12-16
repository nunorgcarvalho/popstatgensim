"""Dispersal refit (D-0176, D-0178), step F0: the real place targets, including the 10+ cM band.

Reads the UK Biobank aggregates of task-20261211-024723 (h2est `scripts/10_structure_targets`:
hap-IBD calls at 4 cM binned by length band, 2 Mb block and place pair; relatives of 3rd degree or
closer already skipped). Uses that task's artifact mask unchanged (`ibd_4cM_blocks.tsv`, column
``keep``, defined on the 4-6 and 6-10 cM densities), so the 4-6 and 6-10 cM values reproduce
`notes/structure_targets_ukb.md` and the 10+ cM band is on the same blocks. Aggregates only: place
pairs with at least 100 people per place; no per-person values are read.

Outputs (``--out``):

* ``within_between.tsv``: within- over between-place call rates by band, UK ancestry, places =
  assessment center and 100 km birth square, with delete-one-block jackknife SEs;
* ``birth_distance.tsv``: rate by distance between birth squares (centroids = the people's mean
  birth coordinates), relative to the between-square rate, two ways: ``pooled`` (pairs pooled
  within a distance bin, over pairs pooled across all different squares; jackknife SE) and
  ``median`` (the median over square pairs of the pair rate over the median between-square rate,
  as in the note's table);
* ``center_self.tsv``: per center, the within rate over the mean rate to the other centers;
* ``targets.json``: all of the above in one record.

Run: ``python f0_real_targets.py --out DIR`` (one core, a few minutes, under 2 GB).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

SRC = "/n/scratch/users/n/nur479/h2est_scratch/structure_targets"
BANDS = ["2-4", "4-6", "6-10", "10+"]
REP = [1, 2, 3]                              # 4-6, 6-10, 10+ (the 4 cM run has no 2-4)
GNAMES = ["center", "birth", "anc", "ukcenter", "ukbirth"]
LABF = {"ukcenter": "center", "ukbirth": "birth"}
MIN_N = 100
MASK_X = 2.0
DIST_BINS = [-1, 0, 50, 100, 150, 300, 450, 600, 2000]
DIST_LABELS = ["same", "1-50", "50-100", "100-150", "150-300", "300-450", "450-600", ">600"]


def meta(prefix):
    return dict(l.split("\t") for l in open(f"{prefix}.meta.txt").read().strip().split("\n"))


def jk_se(values: np.ndarray) -> float:
    nb = values.shape[0]
    return float(np.sqrt((nb - 1) / nb * ((values - values.mean()) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = f"{a.src}/ibd4"
    B = pd.read_csv(f"{a.src}/ibd_4cM_blocks.tsv", sep="\t")
    L = float(B.loc[B.keep, "cm"].sum())
    # The 10+ cM band gets its own artifact rule on top of the mask: the same rule as the mask's
    # (density over MASK_X times the median), on the band's own density among retained blocks.
    # One pericentromeric block holds about 40% of all retained 10+ calls and no 4-10 cM calls.
    d3 = B.n3 / B.cm.clip(lower=1e-9)
    B["keep10"] = B.keep & (d3 <= MASK_X * d3[B.keep].median())
    L10 = float(B.loc[B.keep10, "cm"].sum())
    Lband = {1: L, 2: L, 3: L10}
    s = pd.read_csv(f"{a.src}/ibdagg_samples.txt", sep=" ", header=None, names=["IID"] + GNAMES)
    s = s[(s.IID > 0) & (s.IID < 7000000)].reset_index(drop=True)
    idx = pd.Series(np.arange(len(s)), index=s.IID)
    rel = pd.read_csv(f"{a.src}/relpairs.txt", sep=" ", header=None, names=["a", "b"])
    rel = rel[rel.a.isin(idx.index) & rel.b.isin(idx.index)].drop_duplicates()
    ra, rb = idx.loc[rel.a].values, idx.loc[rel.b].values

    rec = {"source": "task-20261211-024723 aggregates (hap-IBD 4 cM, EUR; UK ancestry places)",
           "mask": "ibd_4cM_blocks.tsv keep (unchanged); 10+ cM also drops blocks whose 10+ density "
                   "exceeds 2x its median over retained blocks",
           "retained_cM": L, "retained_cM_10plus": L10,
           "masked_10plus_extra": {"blocks": int((B.keep & ~B.keep10).sum()),
                                   "share_of_retained_10plus_calls":
                                       float(B.n3[B.keep & ~B.keep10].sum() / B.n3[B.keep].sum())},
           "bands": {}, "birth_distance": {}, "center_self": {}}
    wb_rows, dist_rows, self_rows = [], [], []
    for g in ("ukcenter", "ukbirth"):
        gi = GNAMES.index(g)
        lab = pd.read_csv(f"{a.src}/labels_{LABF[g]}.tsv", sep="\t", keep_default_na=False)
        Mb = []
        for c in range(1, 23):
            m = meta(f"{D}/chr{c}")
            nblk, K = int(m["nblk"]), int(m[f"K{gi}"])
            bc = B[B.chr == c].sort_values("blk")
            keepb, keep10 = bc.keep.values, bc.keep10.values
            x = np.fromfile(f"{D}/chr{c}.g{gi}_cnt.f64").reshape(nblk, 4, K, K).copy()
            x[~keep10, 3] = 0.0                                   # 10+ artifact blocks
            Mb.append(x[keepb][:, REP])
        Mb = np.concatenate(Mb)                                   # [nb, 3, K, K], upper triangle
        K = Mb.shape[2]
        Mb = Mb + np.transpose(Mb, (0, 1, 3, 2)) * (1 - np.eye(K))[None, None]
        n = np.bincount(s[g].values, minlength=K)[:K].astype(float)
        npair = np.outer(n, n)
        np.fill_diagonal(npair, n * (n - 1) / 2)
        ga, gb = s[g].values[ra], s[g].values[rb]
        np.subtract.at(npair, (ga, gb), 1.0)
        off_rel = ga != gb
        np.subtract.at(npair, (gb[off_rel], ga[off_rel]), 1.0)
        P = np.array([k for k in range(K) if n[k] >= MIN_N and k < len(lab)
                      and lab.label[k] != "NA"])
        W = np.ix_(P, P)
        NP = npair[W]
        diag = np.eye(len(P), dtype=bool)
        T = Mb.sum(0)[:, P][:, :, P]                               # [3, p, p]
        Tb = Mb[:, :, P][:, :, :, P]                               # [nb, 3, p, p]
        nb = Tb.shape[0]

        def wb(Tt):
            w = Tt[..., diag].sum(-1) / NP[diag].sum()
            bt = Tt[..., ~diag].sum(-1) / NP[~diag].sum()
            return w, bt

        w, bt = wb(T)
        Tjk = T[None] - Tb
        wj, bj = wb(Tjk)
        for k, bd in enumerate(REP):
            ratio = w[k] / bt[k]
            row = {"grouping": g, "band": BANDS[bd], "n_places": int(len(P)),
                   "within_per1000cM": w[k] * 1000 / Lband[bd],
                   "between_per1000cM": bt[k] * 1000 / Lband[bd],
                   "ratio": ratio, "ratio_se": jk_se(wj[:, k] / bj[:, k]),
                   "within_se_per1000cM": jk_se(wj[:, k]) * 1000 / Lband[bd],
                   "between_se_per1000cM": jk_se(bj[:, k]) * 1000 / Lband[bd]}
            wb_rows.append(row)
            rec["bands"].setdefault(g, {})[BANDS[bd]] = row
        labels = lab.label.values[P]
        if g == "ukcenter":
            R = T / NP[None]
            for k, bd in enumerate(REP):
                for i, c in enumerate(labels):
                    v = R[k, i, i] / np.delete(R[k, i], i).mean()
                    self_rows.append({"center": c, "band": BANDS[bd], "self_ratio": v})
                    rec["center_self"].setdefault(BANDS[bd], {})[c] = v
        else:
            lb = lab.set_index("label")
            xy = np.array([[float(lb.mean_east_km[c]), float(lb.mean_north_km[c])] for c in labels])
            dkm = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
            dkm[diag] = 0.0
            binid = np.digitize(dkm, DIST_BINS[1:-1], right=True)   # 0 = same square
            iu = np.triu_indices(len(P))
            for k, bd in enumerate(REP):
                base = bt[k]
                baseJ = bj[:, k]
                R = T[k] / NP
                med = np.median(R[~diag])
                for b, name in enumerate(DIST_LABELS):
                    sel = np.zeros_like(diag)
                    sel[iu] = binid[iu] == b
                    if not sel.any():
                        continue
                    pooled = T[k][sel].sum() / NP[sel].sum() / base
                    pj = Tjk[:, k][:, sel].sum(-1) / NP[sel].sum() / baseJ
                    row = {"band": BANDS[bd], "distance_km": name,
                           "square_pairs": int(sel.sum()), "people_pairs": float(NP[sel].sum()),
                           "pooled_rel": pooled, "pooled_rel_se": jk_se(pj),
                           "median_rel": float(np.median(R[sel] / med))}
                    dist_rows.append(row)
                    rec["birth_distance"].setdefault(BANDS[bd], {})[name] = row
            rec["birth_squares"] = {"labels": labels.tolist(), "centroid_km": xy.tolist(),
                                    "n": n[P].astype(int).tolist()}
    pd.DataFrame(wb_rows).to_csv(f"{a.out}/within_between.tsv", sep="\t", index=False,
                                 float_format="%.6g")
    pd.DataFrame(dist_rows).to_csv(f"{a.out}/birth_distance.tsv", sep="\t", index=False,
                                   float_format="%.6g")
    pd.DataFrame(self_rows).to_csv(f"{a.out}/center_self.tsv", sep="\t", index=False,
                                   float_format="%.6g")
    with open(f"{a.out}/targets.json", "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    print(pd.DataFrame(wb_rows).to_string())
    print(pd.DataFrame(dist_rows).to_string())


if __name__ == "__main__":
    main()
