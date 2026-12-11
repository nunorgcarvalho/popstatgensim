"""Aggregate targets for realistic founders from a real genotyping array (D-0134).

Derives, from a phased genotyping array held as plink2 pfiles (one per autosome), only aggregate
statistics, never individual-level data:

* ``freq``: the folded allele frequency spectrum (a histogram of minor allele frequencies over
  the array's sites, with fine bins for rare alleles), the share of monomorphic sites and the
  mean heterozygosity ``2 p q``; written as the ``.npz`` dataset that
  `popstatgensim.founders.spectra` ships (``--npz``) and a JSON summary.
* ``ld``: the decay of linkage disequilibrium with genetic distance among the array's sites
  (MAF >= ``--maf``): the mean r^2 between pairs of sites by distance bin, from the phased
  haplotypes of a random subset of people, with the r^2 expected from sampling alone
  subtracted; the mean LD Score of the array's sites in a window of ``--window-cm``; the site
  density. Genetic positions come from a genetic map in hap-IBD's plink format (linear
  interpolation in bp).

The numbers are what `founders.spectra` and the ``realistic`` founder model are matched to
(``docs/architecture/ukb_like_cohort.md``, Founders). Run on the UK Biobank array phased by
Loh et al. (pfiles under ``/n/groups/price/nuno/resources/poru_phased/ALL_pfile``) with the
HapMap II GRCh37 map::

    python validation/array_spectrum.py freq --pfiles DIR --plink2 PLINK2 --work W \
        --npz src/popstatgensim/founders/data/ukb_array_maf.npz
    python validation/array_spectrum.py ld --pfiles DIR --maps MAPDIR --freq-dir W/freq \
        --chroms 2,8,15,22 --n-people 5000 --out W/ld.json
    python validation/array_spectrum.py fit --ld W/ld.json --freq W/freq.json --out W/fit.json

Needs ``pgenlib`` (for ``ld``) and a plink2 binary (for ``freq``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np

#: Minor allele frequency bin edges of the shipped spectrum: fine below 5%, 0.01 wide above.
MAF_EDGES = np.concatenate([
    [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04],
    np.round(np.arange(0.05, 0.5001, 0.01), 4)])

#: Distance bins (cM) of the r^2 decay.
DIST_EDGES = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
                       0.5, 0.75, 1.0, 1.5, 2.0])


def _read_afreq(path):
    import pandas as pd

    d = pd.read_csv(path, sep="\t")
    return d["ALT_FREQS"].to_numpy(float), d["OBS_CT"].to_numpy(np.int64)


# -- freq -------------------------------------------------------------------------------------

def cmd_freq(a):
    out = os.path.join(a.work, "freq")
    os.makedirs(out, exist_ok=True)
    alt = []
    for c in range(1, 23):
        stem = os.path.join(out, f"chr{c}")
        if not os.path.exists(stem + ".afreq"):
            subprocess.run([a.plink2, "--pfile", os.path.join(a.pfiles, f"chr{c}"), "--freq",
                            "--threads", str(a.threads), "--out", stem], check=True,
                           stdout=subprocess.DEVNULL)
        f, _ = _read_afreq(stem + ".afreq")
        alt.append(f)
    alt = np.concatenate(alt)
    maf = np.minimum(alt, 1.0 - alt)
    poly = maf > 0
    counts = np.histogram(maf[poly], MAF_EDGES)[0]
    if counts.sum() != poly.sum():
        raise RuntimeError("MAF outside the bins")
    het = 2 * alt * (1 - alt)
    summary = {
        "n_sites": int(maf.size), "n_polymorphic": int(poly.sum()),
        "monomorphic_share": float(1 - poly.mean()),
        "mean_het_all": float(het.mean()), "mean_het_polymorphic": float(het[poly].mean()),
        "mean_maf_polymorphic": float(maf[poly].mean()),
        "share_maf_lt_0.01": float((maf[poly] < 0.01).mean()),
        "share_maf_lt_0.05": float((maf[poly] < 0.05).mean()),
        "maf_edges": MAF_EDGES.tolist(), "counts": counts.tolist(),
    }
    with open(os.path.join(a.work, "freq.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    if a.npz:
        np.savez(a.npz, edges=MAF_EDGES.astype(np.float64), counts=counts.astype(np.int64))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("maf_edges", "counts")}))


# -- ld ---------------------------------------------------------------------------------------

def _gmap(path):
    m = np.loadtxt(path, usecols=(2, 3))
    return m[:, 1], m[:, 0]                 # bp, cM


def _pvar_bp(path):
    bp = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            bp.append(int(line.split("\t", 2)[1]))
    return np.asarray(bp, dtype=np.int64)


def cmd_ld(a):
    import pgenlib

    rng = np.random.default_rng(a.seed)
    sums = np.zeros(DIST_EDGES.size - 1)
    sums_raw = np.zeros(DIST_EDGES.size - 1)
    npairs = np.zeros(DIST_EDGES.size - 1, dtype=np.int64)
    ld_scores, per_chrom = [], {}
    W = a.window_cm
    for c in [int(x) for x in a.chroms.split(",")]:
        stem = os.path.join(a.pfiles, f"chr{c}")
        alt, _ = _read_afreq(os.path.join(a.freq_dir, f"chr{c}.afreq"))
        bp = _pvar_bp(stem + ".pvar")
        mbp, mcm = _gmap(os.path.join(a.maps, f"chr{c}.map"))
        cm = np.interp(bp, mbp, mcm)
        maf = np.minimum(alt, 1 - alt)
        keep = np.flatnonzero(maf >= a.maf)
        reader0 = pgenlib.PgenReader(stem.encode() + b".pgen")
        n_raw = reader0.get_raw_sample_ct()
        reader0.close()
        sub = np.sort(rng.choice(n_raw, size=min(a.n_people, n_raw), replace=False)).astype(
            np.uint32)
        r = pgenlib.PgenReader(stem.encode() + b".pgen", sample_subset=sub)
        k = 2 * sub.size
        X = np.empty((keep.size, k), dtype=np.float32)
        buf = np.empty((1, k), dtype=np.int32)
        for j, v in enumerate(keep):
            r.read_alleles_range(int(v), int(v) + 1, buf)
            X[j] = buf[0]
        r.close()
        X -= X.mean(axis=1, keepdims=True)
        sd = np.sqrt((X * X).mean(axis=1))
        ok = sd > 0
        X, pos = X[ok] / sd[ok, None], cm[keep][ok]
        m = X.shape[0]
        ls = np.ones(m)
        step = 1000
        for s in range(0, m, step):
            e = min(s + step, m)
            hi = np.searchsorted(pos, pos[e - 1] + max(W, DIST_EDGES[-1]), side="right")
            R = (X[s:e] @ X[s:hi].T) / k
            r2 = R.astype(np.float64) ** 2
            r2a = r2 - (1 - r2) / (k - 2)
            d = pos[s:hi][None, :] - pos[s:e, None]
            jj = np.arange(s, hi)[None, :]
            ii = np.arange(s, e)[:, None]
            upper = jj > ii
            b = np.searchsorted(DIST_EDGES, d, side="right") - 1
            sel = upper & (d < DIST_EDGES[-1])
            np.add.at(sums, b[sel], r2a[sel])
            np.add.at(sums_raw, b[sel], r2[sel])
            np.add.at(npairs, b[sel], 1)
            # LD Score: pairs within W on both sides (each pair counted for both sites)
            w = upper & (d <= W)
            rows, cols = np.nonzero(w)
            vals = r2a[rows, cols]
            np.add.at(ls, rows + s, vals)
            np.add.at(ls, cols + s, vals)
        ld_scores.append(ls)
        span = pos[-1] - pos[0]
        per_chrom[c] = {"sites": int(m), "cM": float(span), "sites_per_cM": float(m / span),
                        "mean_ld_score": float(ls.mean())}
        print(c, per_chrom[c], flush=True)
    ls = np.concatenate(ld_scores)
    out = {
        "chroms": a.chroms, "n_people": int(a.n_people), "maf_min": a.maf, "window_cm": W,
        "dist_edges_cm": DIST_EDGES.tolist(), "pairs": npairs.tolist(),
        "mean_r2_adj": (sums / np.maximum(npairs, 1)).tolist(),
        "mean_r2_raw": (sums_raw / np.maximum(npairs, 1)).tolist(),
        "mean_ld_score": float(ls.mean()), "median_ld_score": float(np.median(ls)),
        "per_chrom": per_chrom,
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


# -- fit --------------------------------------------------------------------------------------

def cmd_fit(a):
    """The realistic model's panel size and switch rate from the aggregates (see the module
    notes of ``popstatgensim.founders._realistic``), and what the model then gives."""
    from scipy.optimize import brentq

    from popstatgensim.founders import expected_ld_score

    ld = json.load(open(a.ld))
    fq = json.load(open(a.freq))
    edges = np.asarray(ld["dist_edges_cm"])
    r2 = np.asarray(ld["mean_r2_adj"])
    pairs = np.asarray(ld["pairs"], dtype=float)
    near = edges[1:] <= a.near_cm
    r2_near = float(np.sum(r2[near] * pairs[near]) / pairs[near].sum())
    P = int(round(1 + 1 / r2_near))
    sites = sum(v["sites"] for v in ld["per_chrom"].values())
    morgans = sum(v["cM"] for v in ld["per_chrom"].values()) / 100
    delta = sites / morgans
    target = ld["mean_ld_score"]
    rho = brentq(lambda r: expected_ld_score(P, r, delta, window_cm=ld["window_cm"]) - target,
                 1.0, 1e6)
    # the founders' spectrum: panel allele counts Binomial(P, q) for q from the spectrum's bins
    e = np.asarray(fq["maf_edges"])
    w = np.asarray(fq["counts"], float)
    w /= w.sum()
    q = np.concatenate([np.linspace(lo, hi, 201)[1:-1] for lo, hi in zip(e[:-1], e[1:])])
    wq = np.repeat(w / 199, 199)
    poly = 1 - q ** P - (1 - q) ** P
    het = 2 * q * (1 - q)
    mid = 0.5 * (edges[:-1] + edges[1:]) / 100
    model = np.exp(-2 * rho * mid) / (P - 1)
    out = {
        "r2_near": r2_near, "near_cm": a.near_cm, "panel_size": P,
        "sites_per_morgan": delta, "mean_ld_score": target, "switches_per_morgan": rho,
        "r2_decay_cm": 50 / rho,
        "array_mean_het": float(np.sum(wq * het)),
        "founder_mean_het": float(np.sum(wq * het) * (1 - 1 / P)),
        "founder_polymorphic_share": float(np.sum(wq * poly)),
        "r2_by_distance": [{"cM": f"{lo:g}-{hi:g}", "array": float(x), "model": float(y)}
                           for lo, hi, x, y in zip(edges[:-1], edges[1:], r2, model)],
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "r2_by_distance"}, indent=1))
    for row in out["r2_by_distance"]:
        print(row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freq")
    f.add_argument("--pfiles", required=True)
    f.add_argument("--plink2", default="plink2")
    f.add_argument("--work", required=True)
    f.add_argument("--npz")
    f.add_argument("--threads", type=int, default=1)
    g = sp.add_parser("ld")
    g.add_argument("--pfiles", required=True)
    g.add_argument("--maps", required=True)
    g.add_argument("--freq-dir", required=True)
    g.add_argument("--chroms", default="22")
    g.add_argument("--n-people", type=int, default=5000)
    g.add_argument("--maf", type=float, default=0.01)
    g.add_argument("--window-cm", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--out", required=True)
    h = sp.add_parser("fit")
    h.add_argument("--ld", required=True)
    h.add_argument("--freq", required=True)
    h.add_argument("--near-cm", type=float, default=0.002)
    h.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"freq": cmd_freq, "ld": cmd_ld, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
