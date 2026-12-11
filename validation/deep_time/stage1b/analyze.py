"""Fit statistics of one simulated chromosome (simulate.py) against the real-data targets.

Subcommands (each writes ``<trees stem>.<cmd>.json``; aggregates only):

* ``sfs``: folded spectrum of all polymorphic sites in the first 91, 190 and 499 individuals (the
  sizes of 1000 Genomes GBR and GBR+CEU, and of GoNL's unrelated parents): singleton and
  doubleton shares, MAF < 1% and < 5%.
* ``ld``: the array table's recipe (docs/architecture/ukb_like_cohort.md): array rule
  ``array/1`` on the whole sample, then MAF >= 1%, thinned to 166 per cM, r^2 minus 1/n_haps by
  distance bin, and the mean LD Score in a 1 cM window. ``--n-ld`` individuals (5,000 as in the
  table).
* ``ibd``: (a) hap-IBD (the real calls' settings: ``min-seed = min-output = --min-cm``) on the
  array-rule sites of the first ``--n-ibd`` individuals, perfectly phased; (b) the true IBD
  segments (tskit ``ibd_segments``: stretches with one common ancestor node) among the first
  ``--n-true`` individuals. Both as segments per pair of individuals per 1000 cM, by band.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import time

import numpy as np

BANDS = [(2, 4), (4, 6), (6, 10), (10, 1e9)]
LD_BINS = [(0, .002), (.005, .01), (.02, .035), (.05, .075), (.1, .15), (.2, .3), (.3, .5),
           (.5, .75), (1, 1.5)]
HAPIBD = os.path.expanduser("~/my_software/hap-ibd/hap-ibd.jar")


def chrom_of(ts_path):
    return os.path.basename(ts_path).split("_chr")[1].split("_")[0]


def rate_map(chrom):
    from popstatgensim.founders.coalescent import _rate_map
    return _rate_map("HapMapII_GRCh37", "HomSap", f"chr{chrom}", None, None)


def array_sites(ts, samples, chrom):
    """Indices of the sites the array rule keeps, from the allele counts among ``samples``."""
    from popstatgensim.founders.coalescent import _map_span
    from popstatgensim.founders.sites import parse_rule, select_sites
    cnt = counts_of(ts, samples)
    sel = select_sites(parse_rule("array"), [cnt], samples.size,
                       [ts.tables.sites.position], [_map_span(rate_map(chrom))])
    return sel.site_ids[0], sel.report, cnt


def counts_of(ts, samples):
    from popstatgensim.founders.coalescent import site_counts
    return np.asarray(site_counts(ts, np.asarray(samples)), dtype=np.int64)


def cmd_sfs(ts, a, chrom):
    out = {}
    for n in (91, 190, 499):
        s = np.arange(2 * n, dtype=np.int32)
        cnt = counts_of(ts, s)
        mac = np.minimum(cnt, 2 * n - cnt)
        h = np.bincount(mac, minlength=n + 1)
        poly = int(h[1:].sum())
        span_bp = ts.sequence_length
        out[f"n{n}"] = {"polymorphic": poly, "singleton_share": h[1] / poly,
                        "doubleton_share": h[2] / poly, "mac_le_5_share": h[1:6].sum() / poly,
                        "maf_lt_1pct_share": h[1:int(np.ceil(0.01 * 2 * n))].sum() / poly,
                        "maf_lt_5pct_share": h[1:int(np.ceil(0.05 * 2 * n))].sum() / poly,
                        "folded_sfs": h.tolist()}
    return out


def cmd_ld(ts, a, chrom):
    n = min(a.n_ld, ts.num_individuals)
    samples = np.arange(2 * n, dtype=np.int32)
    ids, rep, cnt = array_sites(ts, samples, chrom)
    nh = samples.size
    f = cnt[ids] / nh
    maf = np.minimum(f, 1 - f)
    ids = ids[maf >= 0.01]
    pos = ts.tables.sites.position[ids]
    cm = rate_map(chrom).get_cumulative_mass(pos) * 100
    rng = np.random.default_rng(0)
    target = int(166 * (cm[-1] - cm[0]))
    keep = np.sort(rng.choice(ids.size, min(target, ids.size), replace=False))
    ids, cm = ids[keep], cm[keep]
    want = np.zeros(ts.num_sites, bool)
    want[ids] = True
    G = np.empty((ids.size, nh), dtype=np.float32)
    k = 0
    for v in ts.variants(samples=samples, copy=False):
        if want[v.site.id]:
            G[k] = v.genotypes
            k += 1
    X = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True)
    sums = np.zeros(len(LD_BINS)); cnts = np.zeros(len(LD_BINS)); lds = np.ones(X.shape[0])
    B = 2000
    for s in range(0, X.shape[0], B):
        e = min(s + B, X.shape[0])
        hi = np.searchsorted(cm, cm[e - 1] + 1.5)
        R = (X[s:e] @ X[s:hi].T / nh) ** 2 - 1.0 / nh
        D = np.abs(cm[s:e, None] - cm[None, s:hi])
        I = np.arange(s, e)[:, None]; J = np.arange(s, hi)[None, :]
        up = J > I
        for b, (lo, h) in enumerate(LD_BINS):
            m = up & (D >= lo) & (D < h)
            sums[b] += R[m].sum(); cnts[b] += m.sum()
        lds[s:e] += (R * ((D <= 1.0) & (J != I))).sum(1)
        lo_i = np.searchsorted(cm, cm[s] - 1.0)
        if lo_i < s:
            R2 = (X[s:e] @ X[lo_i:s].T / nh) ** 2 - 1.0 / nh
            D2 = np.abs(cm[s:e, None] - cm[None, lo_i:s])
            lds[s:e] += (R2 * (D2 <= 1.0)).sum(1)
    return {"n_individuals": n, "array_rule": rep, "n_sites_used": int(X.shape[0]),
            "sites_per_cm": X.shape[0] / (cm[-1] - cm[0]),
            "mean_r2_by_bin": {f"{lo}-{h}": float(sums[b] / max(cnts[b], 1))
                               for b, (lo, h) in enumerate(LD_BINS)},
            "mean_ld_score_1cM": float(lds.mean())}


def band_rates(lengths_cm, n_pairs, span_cm):
    L = np.asarray(lengths_cm)
    return {f"{lo}-{hi if hi < 1e8 else 'inf'}": float(((L >= lo) & (L < hi)).sum())
            / n_pairs / (span_cm / 1000.0) for lo, hi in BANDS}


def cmd_ibd(ts, a, chrom, stem):
    rm = rate_map(chrom)
    res = {}
    # (b) truth
    if a.n_true > 0:
        t0 = time.time()
        nt = a.n_true
        samp = np.arange(2 * nt)
        seg = ts.ibd_segments(within=samp, min_span=2e5, store_segments=True)
        L = []
        for (x, y), sl in seg.items():
            if x // 2 == y // 2:
                continue
            l = np.asarray(sl.left); r = np.asarray(sl.right)
            L.append((rm.get_cumulative_mass(r) - rm.get_cumulative_mass(l)) * 100)
        L = np.concatenate(L) if L else np.zeros(0)
        span_cm = (rm.get_cumulative_mass(ts.sequence_length - 1) -
                   rm.get_cumulative_mass(ts.first().interval.left)) * 100
        res["true"] = {"n_individuals": nt, "span_cm": float(span_cm),
                       "per_pair_per_1000cM": band_rates(L, nt * (nt - 1) / 2, span_cm),
                       "seconds": time.time() - t0}
    # (a) hap-IBD on array-rule sites
    if a.n_ibd > 0:
        t0 = time.time()
        n = a.n_ibd
        samples = np.arange(2 * n, dtype=np.int32)
        ids, rep, cnt = array_sites(ts, samples, chrom)
        want = np.zeros(ts.num_sites, bool); want[ids] = True
        work = stem + f".hapibd{a.min_cm:g}"
        os.makedirs(work, exist_ok=True)
        vcf = os.path.join(work, "in.vcf.gz")
        pos_all = ts.tables.sites.position.astype(np.int64)
        with gzip.open(vcf, "wt", compresslevel=1) as fh:
            fh.write("##fileformat=VCFv4.2\n")
            fh.write(f"##contig=<ID={chrom}>\n")
            fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
            fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
                     + "\t".join(f"i{k}" for k in range(n)) + "\n")
            last = -1
            for v in ts.variants(samples=samples, copy=False):
                if not want[v.site.id]:
                    continue
                p = int(pos_all[v.site.id]) + 1
                if p <= last:
                    continue
                last = p
                g = v.genotypes.reshape(n, 2)
                gt = np.char.add(np.char.add(g[:, 0].astype("U1"), "|"), g[:, 1].astype("U1"))
                fh.write(f"{chrom}\t{p}\t.\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gt) + "\n")
        mp = os.path.join(work, "map.txt")
        grid = np.linspace(rm.left[0] if rm.left[0] > 0 else 1, ts.sequence_length - 1, 20000)
        cmv = rm.get_cumulative_mass(grid) * 100
        ok = np.isfinite(cmv)
        with open(mp, "w") as fh:
            for p_, c_ in zip(grid[ok], cmv[ok]):
                fh.write(f"{chrom} . {c_:.6f} {int(p_) + 1}\n")
        out = os.path.join(work, "out")
        cmd = ["java", f"-Xmx{a.java_gb}g", "-jar", HAPIBD, f"gt={vcf}", f"map={mp}",
               f"out={out}", f"min-seed={a.min_cm:g}", f"min-output={a.min_cm:g}",
               f"nthreads={a.threads}"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        L = []
        with gzip.open(out + ".ibd.gz", "rt") as fh:
            for line in fh:
                L.append(float(line.split("\t")[7]))
        pos_sel = pos_all[ids]
        span_cm = (rm.get_cumulative_mass(pos_sel[-1]) - rm.get_cumulative_mass(pos_sel[0])) * 100
        res["hapibd"] = {"n_individuals": n, "min_cm": a.min_cm, "array_rule": rep,
                         "span_cm": float(span_cm), "segments": len(L),
                         "per_pair_per_1000cM": band_rates(L, n * (n - 1) / 2, span_cm),
                         "seconds": time.time() - t0}
        for f_ in (vcf,):
            os.remove(f_)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sfs", "ld", "ibd"])
    ap.add_argument("trees")
    ap.add_argument("--n-ld", type=int, default=5000)
    ap.add_argument("--n-ibd", type=int, default=3000)
    ap.add_argument("--n-true", type=int, default=300)
    ap.add_argument("--min-cm", type=float, default=2.0)
    ap.add_argument("--java-gb", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import tskit
    ts = tskit.load(a.trees)
    chrom = chrom_of(a.trees)
    stem = a.trees[:-len(".trees")]
    t0 = time.time()
    if a.cmd == "sfs":
        res = cmd_sfs(ts, a, chrom)
    elif a.cmd == "ld":
        res = cmd_ld(ts, a, chrom)
    else:
        res = cmd_ibd(ts, a, chrom, stem)
    res["seconds_total"] = time.time() - t0
    suffix = a.cmd if a.cmd != "ibd" else f"ibd{a.min_cm:g}"
    json.dump(res, open(f"{stem}.{suffix}.json", "w"), indent=1, default=float)
    print(json.dumps(res, default=float)[:3000])


if __name__ == "__main__":
    main()
