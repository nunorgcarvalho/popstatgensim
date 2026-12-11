"""What realistic founders (D-0134, D-0135) achieve, beside the UK Biobank array's aggregates.

Draws `founders.realistic(n)` on demand on ``GenomeMap.human_like(--sites)`` (the array's 716,197
sites by default) and reports, aggregates only:

* over all sites, from all ``2 n`` founder haplotypes: the share of sites polymorphic in the
  founders and the mean heterozygosity ``2 p (1 - p)`` of the realized frequencies (and both
  among copied and overlay sites);
* on ``--chroms`` (0-based chromosome indices of the map; default the map's chromosomes 2, 8,
  15 and 22), among sites with realized MAF >= 1%: the mean r^2 by genetic distance (the bins of
  ``validation/array_spectrum.py``, sampling term removed) and the mean LD Score in a 1 cM
  window, as ``array_spectrum.py ld`` computes them on the array.

Run: ``PYTHONPATH=src python validation/realistic_founders_check.py --n 5000 --out check.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from array_spectrum import DIST_EDGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--sites", type=int, default=716_197)
    ap.add_argument("--chroms", default="1,7,14,21")
    ap.add_argument("--window-cm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from popstatgensim.founders import realistic
    from popstatgensim.genome import GenomeMap

    m = GenomeMap.human_like(a.sites)
    f = realistic(a.n).generate(m, np.random.default_rng(a.seed), lazy=True)
    hap = f.haplotypes
    k = hap.n_haplotypes
    p = hap.allele_freq()
    q0 = np.minimum(f.freq, 1 - f.freq)
    ov = q0 < realistic(a.n).overlay_cut
    poly = (p > 0) & (p < 1)
    het = 2 * p * (1 - p)
    out = {"n_founders": a.n, "sites": a.sites, "overlay_share": float(ov.mean()),
           "polymorphic_share": float(poly.mean()),
           "polymorphic_share_copied": float(poly[~ov].mean()),
           "polymorphic_share_overlay": float(poly[ov].mean()),
           "mean_het": float(het.mean()), "mean_het_copied": float(het[~ov].mean()),
           "mean_het_overlay": float(het[ov].mean())}

    sums = np.zeros(DIST_EDGES.size - 1)
    npairs = np.zeros(DIST_EDGES.size - 1, dtype=np.int64)
    scores = []
    W = a.window_cm
    chrom = np.asarray(m.chrom)
    chroms = [int(x) for x in a.chroms.split(",") if x]
    for c in chroms:
        idx = np.flatnonzero((chrom == c) & (np.minimum(p, 1 - p) >= 0.01))
        X = hap.take(idx).astype(np.float32)
        X -= X.mean(axis=0, keepdims=True)
        X /= X.std(axis=0, keepdims=True)
        X = np.ascontiguousarray(X.T)
        pos = np.asarray(m.pos_cm)[idx]
        ls = np.ones(idx.size)
        for s in range(0, idx.size, 1000):
            e = min(s + 1000, idx.size)
            hi = np.searchsorted(pos, pos[e - 1] + max(W, DIST_EDGES[-1]), side="right")
            r2 = ((X[s:e] @ X[s:hi].T) / k).astype(np.float64) ** 2
            r2 = r2 - (1 - r2) / (k - 2)
            d = pos[s:hi][None, :] - pos[s:e, None]
            upper = np.arange(s, hi)[None, :] > np.arange(s, e)[:, None]
            b = np.searchsorted(DIST_EDGES, d, side="right") - 1
            sel = upper & (d < DIST_EDGES[-1])
            np.add.at(sums, b[sel], r2[sel])
            np.add.at(npairs, b[sel], 1)
            rows, cols = np.nonzero(upper & (d <= W))
            np.add.at(ls, rows + s, r2[rows, cols])
            np.add.at(ls, cols + s, r2[rows, cols])
        scores.append(ls)
    out.update(dist_edges_cm=DIST_EDGES.tolist(), pairs=npairs.tolist(),
               mean_r2_adj=(sums / np.maximum(npairs, 1)).tolist(),
               mean_ld_score=float(np.concatenate(scores).mean()) if scores else None,
               sites_per_cm_maf01=float(sum(s.size for s in scores)
                                        / sum(float(m.chrom_cm[c]) for c in chroms))
               if scores else None)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("dist_edges_cm", "pairs")}))


if __name__ == "__main__":
    main()
