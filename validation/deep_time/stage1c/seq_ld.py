"""Short-range LD in a sequenced sample, with and without the array's choice of sites (stage 1c).

Question (thesisMgr notes/deep_time_design_review.md section 10; stage1b_fit.md section 5): the
UK-fitted history gives an LD Score of 7.2 on the array rule's sites against the UK Biobank
array's 4.32, with about 1.5 times the array's r^2 at the shortest distances. Is that the
array's tag-site ascertainment (which rule ``array/1`` does not model), as assumed?

Data: GoNL release 5.3, the phased haplotype panel (``06_IL_haplotype_panel``; the 499 unrelated
parents, 998 haplotypes, about 13x sequencing), PASS biallelic SNVs. Two site sets on one
chromosome, each then put through the array table's LD recipe (docs/architecture/
ukb_like_cohort.md, as ``validation/deep_time/stage1b/analyze.py ld``: MAF >= 1%, thinned at
random to 166 sites per cM, r^2 minus 1/n_haps by distance bin, mean LD Score in a 1 cM window,
HapMap II GRCh37 map):

* ``array_positions``: the GoNL SNVs at the UK Biobank array's positions (the array's own sites,
  frequencies from GoNL);
* ``array_rule``: every GoNL SNV, then rule ``array/1`` (`founders.sites`: the array's density and
  MAF histogram, sites spread evenly by rank; no tag-site preference), exactly as the simulated
  founders are selected. Matched frequency by construction.

If ascertainment explains the gap, ``array_positions`` reads near the array's 4.3 and
``array_rule`` near the simulation's 7.2. Aggregates only (counts, sums, means).

The same recipe on a simulated chromosome (stage 1b's ``simulate.py`` output), its first ``N``
people, gives the like-for-like simulated values: ``python seq_ld.py ts TREES CHROM N OUT.json``.

Run: ``python seq_ld.py CHROM OUT.json`` (imports popstatgensim for the array rule and the map).
"""
from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np

GONL = "/n/groups/price/GoNL/release5.3/06_IL_haplotype_panel/gonl.chr{c}.snps_indels.r5.3.vcf.gz"
ARRAY = "/n/groups/price/nuno/resources/poru_phased/ALL_pfile/chr{c}.pvar"
LD_BINS = [(0, .002), (.005, .01), (.02, .035), (.05, .075), (.1, .15), (.2, .3), (.3, .5),
           (.5, .75), (1, 1.5)]
PER_CM = 166
#: contiguous distance bins (cM) covering the LD Score's 1 cM window, for its breakdown
EDGES = [0, .002, .005, .01, .02, .035, .05, .075, .1, .15, .2, .3, .5, .75, 1.0]


def read_gonl(c):
    """Positions and the (sites, haplotypes) 0/1 matrix of PASS biallelic SNVs."""
    pos, rows = [], []
    with gzip.open(GONL.format(c=c), "rb") as fh:
        for line in fh:
            if line.startswith(b"#"):
                continue
            f = line.split(b"\t", 9)
            ref, alt, flt = f[3], f[4], f[6]
            if len(ref) != 1 or len(alt) != 1 or flt != b"PASS":
                continue
            g = np.frombuffer(f[9].rstrip(b"\n"), dtype=np.uint8)
            # "a|b\t" per individual: alleles at offsets 0 and 2 of every 4 bytes
            n_ind = (g.size + 1) // 4
            h = np.empty(2 * n_ind, dtype=np.uint8)
            h[0::2] = g[0::4][:n_ind]
            h[1::2] = g[2::4][:n_ind]
            rows.append(h - 48)
            pos.append(int(f[1]))
    H = np.vstack(rows)
    if H.max() > 1:
        raise ValueError("non-0/1 haplotype states")
    return np.asarray(pos, dtype=np.int64), H


def ld_recipe(H, cm, seed=0):
    """The array table's recipe on the sites (rows of ``H``) at genetic positions ``cm``."""
    nh = H.shape[1]
    f = H.mean(1)
    maf = np.minimum(f, 1 - f)
    keep = np.flatnonzero(maf >= 0.01)
    H, cm = H[keep], cm[keep]
    rng = np.random.default_rng(seed)
    target = int(PER_CM * (cm[-1] - cm[0]))
    sub = np.sort(rng.choice(cm.size, min(target, cm.size), replace=False))
    G, cm = H[sub].astype(np.float32), cm[sub]
    X = (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True)
    sums = np.zeros(len(LD_BINS)); cnts = np.zeros(len(LD_BINS)); lds = np.ones(X.shape[0])
    E = np.asarray(EDGES)
    csum = np.zeros(E.size - 1); ccnt = np.zeros(E.size - 1)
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
        for b in range(E.size - 1):
            m = up & (D >= E[b]) & ((D < E[b + 1]) if b < E.size - 2 else (D <= E[b + 1]))
            csum[b] += R[m].sum(); ccnt[b] += m.sum()
        lds[s:e] += (R * ((D <= 1.0) & (J != I))).sum(1)
        lo_i = np.searchsorted(cm, cm[s] - 1.0)
        if lo_i < s:
            R2 = (X[s:e] @ X[lo_i:s].T / nh) ** 2 - 1.0 / nh
            D2 = np.abs(cm[s:e, None] - cm[None, lo_i:s])
            lds[s:e] += (R2 * (D2 <= 1.0)).sum(1)
    return {"n_sites_used": int(X.shape[0]), "sites_per_cm": X.shape[0] / (cm[-1] - cm[0]),
            "maf_mean": float(np.minimum(G.mean(1), 1 - G.mean(1)).mean()),
            "r2_sum_by_bin": sums.tolist(), "pairs_by_bin": cnts.tolist(),
            "mean_r2_by_bin": {f"{lo}-{h}": float(sums[b] / max(cnts[b], 1))
                               for b, (lo, h) in enumerate(LD_BINS)},
            "ld_score_sum": float(lds.sum()), "mean_ld_score_1cM": float(lds.mean()),
            "ld_score_quantiles": {str(q): float(np.quantile(lds, q))
                                   for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
            # 2 * sum r^2 over pairs in each contiguous bin / sites: LD Score - 1 by distance
            "ld_score_by_bin": {f"{EDGES[b]}-{EDGES[b + 1]}": float(2 * csum[b] / X.shape[0])
                                for b in range(E.size - 1)},
            "pairs_by_contiguous_bin": ccnt.tolist()}


class _TS:
    """Stage 1b's simulated tree sequence, first ``n`` individuals: allele counts of every site,
    haplotypes decoded for the selected sites only."""

    def __init__(self, path, n):
        import tskit

        from popstatgensim.founders.treeseq import site_counts

        self.ts = tskit.load(path)
        self.samples = np.arange(2 * n, dtype=np.int32)
        self.counts = np.asarray(site_counts(self.ts, self.samples), dtype=np.int64)
        self.pos = np.asarray(self.ts.tables.sites.position, dtype=np.float64)

    def haplotypes(self, ids):
        want = np.zeros(self.ts.num_sites, bool)
        want[ids] = True
        H = np.empty((ids.size, self.samples.size), dtype=np.uint8)
        k = 0
        for v in self.ts.variants(samples=self.samples, copy=False):
            if want[v.site.id]:
                H[k] = v.genotypes
                k += 1
        return H


def main():
    if sys.argv[1] == "ts":       # seq_ld.py ts TREES CHROM N OUT.json
        path, c, n, out = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    else:                         # seq_ld.py CHROM OUT.json
        path, c, n, out = None, sys.argv[1], None, sys.argv[2]
    from popstatgensim.founders.coalescent import _map_span, _rate_map
    from popstatgensim.founders.sites import parse_rule, select_sites

    t0 = time.time()
    rm = _rate_map("HapMapII_GRCh37", "HomSap", f"chr{c}", None, None)
    rate = np.asarray(rm.rate)
    ok = np.flatnonzero(~np.isnan(rate))
    lo, hi = rm.left[ok[0]], rm.right[ok[-1]]
    if path is None:
        pos, H = read_gonl(c)
        nh = H.shape[1]
        inside = (pos >= lo) & (pos < hi)       # sites outside the map have no cM position
        pos, H = pos[inside], H[inside]
        counts = H.sum(1).astype(np.int64)
    else:
        src = _TS(path, n)
        nh = src.samples.size
        pos, counts = src.pos, src.counts
    cm_of = lambda p: 100.0 * np.asarray(rm.get_cumulative_mass(np.asarray(p, np.float64)))  # noqa: E731
    res = {"chrom": c, "source": path or "GoNL", "n_haplotypes": int(nh),
           "snvs": int(((counts > 0) & (counts < nh)).sum()), "read_s": time.time() - t0}
    if path is None:
        # the array's positions, frequencies from GoNL
        arr = np.loadtxt(ARRAY.format(c=c), comments="#", usecols=1, dtype=np.int64)
        at = np.isin(pos, arr)
        res["array_sites"] = int(arr.size)
        res["array_sites_in_gonl"] = int(at.sum())
        res["array_positions"] = ld_recipe(H[at], cm_of(pos[at]))
    # rule array/1 on every SNV, as the simulated founders are selected
    sel = select_sites(parse_rule("array"), [counts], nh, [np.asarray(pos, np.float64)],
                       [_map_span(rm)])
    ids = sel.site_ids[0]
    res["array_rule_report"] = sel.report
    Hs = H[ids] if path is None else src.haplotypes(ids)
    res["array_rule"] = ld_recipe(Hs, cm_of(pos[ids]))
    res["total_s"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "array_rule_report"}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()
