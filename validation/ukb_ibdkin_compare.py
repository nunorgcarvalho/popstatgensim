"""Distant relatives in ``simulation:ukb_like@3`` measured like UK Biobank's hap-IBD -> IBDkin run.

Like-for-like check for task-20261210-231118 (step 2): the simulated cohort's exact IBD segments
of at least 4 cM are written as hap-IBD files (`export/ibd.py`, writer ``hapibd.ibd``) and run
through IBDkin with h2est's settings (``--cutcm 4 4``, other options at their defaults, as in
h2est's ``scripts/05_intermediates/IBD_hapibd/02_run_ibdkin.sbatch``). The kinship file is then
summarized by ``validation/ibdkin_summary/ibdkin_summary.c``, the same program run on UK
Biobank's full-EUR kinship file, so both sides go through the same IBDkin and the same summary.

For a cross-check without IBDkin, the script also records the same summary computed directly
from the exact segments (at least 4 cM, summed per pair; no merging or masking).

Kinship-equivalent total IBD of a pair is 4 x kinship x 3562 cM (the summed length of its
haplotype segments on a 35.62 M map); relationship classes use KING's bounds 2^-(k + 1/2).

Run: ``PYTHONPATH=src python validation/ukb_ibdkin_compare.py --seed 101 --out DIR
--summary BIN`` (fitted size: 20,000 requested). Writes ``seed<s>.json`` (aggregates only);
the export and IBDkin files go to ``DIR/work_seed<s>`` and can be deleted.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

IBDKIN = "/home/nur479/my_software/IBDkin/IBDkin"
GENOME_CM = 3562.0
THRESHOLDS = (20, 40, 56.6, 100, 150, 226.5, 300, 400, 630, 1000, 1700, 3000)
#: KING bounds: MZ, degrees 1-6 (kinship at least this); below the last is "below6"
BOUNDS = [2.0 ** -(k + 0.5) for k in range(1, 8)]
CLASSES = ["MZ", "deg1", "deg2", "deg3", "deg4", "deg5", "deg6", "below6"]


def _cls(k):
    k = np.asarray(k)
    out = np.full(k.shape, len(BOUNDS), dtype=int)
    for c in range(len(BOUNDS) - 1, -1, -1):
        out[k >= BOUNDS[c]] = c
    return out


def summarize_pairs(n, a, b, kin):
    """The summary of ibdkin_summary.c from pair arrays (member indices, kinship)."""
    t = 4.0 * kin * GENOME_CM
    best = np.zeros(n)
    np.maximum.at(best, a, t)
    np.maximum.at(best, b, t)
    c = _cls(kin)
    rec = {"n": int(n), "pairs": int(a.size),
           "closest_share": {f"{x:g}": float(np.mean(best >= x)) for x in THRESHOLDS},
           "pairs_by_class": {nm: int(np.sum(c == i)) for i, nm in enumerate(CLASSES)}}
    per = {}
    for i, nm in enumerate(CLASSES):
        m = c == i
        cnt = np.bincount(a[m], minlength=n) + np.bincount(b[m], minlength=n)
        per[nm] = {"share_with_any": float(np.mean(cnt > 0)), "mean": float(cnt.mean())}
    rec["per_participant"] = per
    cb = _cls(best / (4.0 * GENOME_CM))
    rec["closest_class_share"] = {nm: float(np.mean((cb == i) & (best > 0)))
                                  for i, nm in enumerate(CLASSES)}
    rec["closest_class_share"]["none"] = float(np.mean(best <= 0))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cohort", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--sites", type=int, default=2000)
    ap.add_argument("--min-cm", type=float, default=4.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summary", required=True, help="compiled ibdkin_summary binary")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from popstatgensim.export import Layout, Output, export_cohort

    out = Path(a.out)
    ctx_label = lambda c: str(c + 1)  # chromosome labels of the hap-IBD files (1-based)
    work = out / f"work_seed{a.seed}"
    work.mkdir(parents=True, exist_ok=True)
    rec = {"profile": "simulation:ukb_like@3", "seed": a.seed, "n_requested": a.n_cohort,
           "sites": a.sites, "min_cm": a.min_cm, "genome_cm": GENOME_CM}
    t0 = time.time()
    sim = profiles.simulation("simulation:ukb_like@3")
    rec["profile_resolved"] = str(sim.ref)
    sc = sim.cohort(a.n_cohort, seed=a.seed, genome=psg.GenomeMap.human_like(a.sites))
    pop, idx = sc.cohort.pop, np.asarray(sc.cohort.idx)
    n = idx.size
    rec["n_cohort"] = int(n)
    rec["t_cohort_s"] = time.time() - t0

    # exact segments, summed per pair (cross-check without IBDkin)
    seg = ibd_segments_among(pop, idx, min_cm=a.min_cm)
    n_all = pop.individuals.n
    key = seg.i.astype(np.int64) * n_all + seg.j
    keys, inv = np.unique(key, return_inverse=True)
    tot = np.bincount(inv, weights=seg.end_cm - seg.start_cm, minlength=keys.size)
    pos = np.full(n_all, -1, dtype=np.int64)
    pos[idx] = np.arange(n)
    rec["exact"] = summarize_pairs(n, pos[keys // n_all], pos[keys % n_all],
                                   tot / (4.0 * GENOME_CM))

    # hap-IBD files and a map, then IBDkin at h2est's settings
    t1 = time.time()
    layout = Layout(name="ibdkin_compare", outputs=(
        Output(writer="plink1", path="geno"),
        Output(writer="hapibd.ibd", path="ibd/chr{chrom}.ibd.gz", options={"min_cm": a.min_cm}),
    ))
    res = export_cohort(sc.cohort, work / "release", layout, seed=a.seed, overwrite=True)
    root = res.root
    # IBDkin's map and ranges from the simulated map itself (the .bim carries no cM): each
    # chromosome from bp 1 at 0 cM to its full length, so the range spans the whole map
    from popstatgensim.genome.map import _HUMAN_BP
    mp = pop.genome.map
    labels = [ctx_label(c) for c in range(mp.n_chrom)]
    with open(work / "plink.map", "w") as fh, open(work / "range.txt", "w") as fr:
        for c in range(mp.n_chrom):
            sel = mp.chrom == c
            bp = np.concatenate([[1], mp.pos_bp[sel], [int(_HUMAN_BP[c])]])
            cm = np.concatenate([[0.0], mp.pos_cm[sel], [float(mp.chrom_cm[c])]])
            for k, (b, g) in enumerate(zip(bp, cm)):
                fh.write(f"{labels[c]}\tm{c}_{k}\t{g:.6f}\t{b}\n")
            fr.write(f"{labels[c]}\t{bp[0]}\t{bp[-1]}\n")
    files = sorted((root / "ibd").glob("chr*.ibd.gz"))
    (work / "ibd.txt").write_text("".join(f"{f}\n" for f in files))
    # ids as they appear in the hap-IBD files: the .fam's IIDs
    fam = np.loadtxt(root / "geno.fam", dtype=str, ndmin=2)
    with gzip.open(files[0], "rt") as fh:
        first = fh.readline().split("\t")
    col = 1 if first and first[0] in set(fam[:, 1]) else 0
    ids = fam[:, col]
    (work / "ind.txt").write_text("".join(f"{i}\n" for i in ids))
    rec["t_export_s"] = time.time() - t1
    t2 = time.time()
    subprocess.run([IBDKIN, "--ibdfile", str(work / "ibd.txt"), "--map", str(work / "plink.map"),
                    "--ind", str(work / "ind.txt"), "--range", str(work / "range.txt"),
                    "--nthreads", str(a.threads), "--cutcm", str(a.min_cm), str(a.min_cm),
                    "--out", str(work / "sim")], check=True, stdout=subprocess.DEVNULL)
    rec["t_ibdkin_s"] = time.time() - t2
    summ = subprocess.run(f"gzip -dc {work / 'sim.kinship.gz'} | {a.summary} "
                          f"{work / 'ind.txt'} {GENOME_CM}", shell=True, check=True,
                          capture_output=True, text=True).stdout
    rec["ibdkin"] = json.loads(summ)
    rec["t_total_s"] = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{a.seed}.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ("n_cohort", "t_total_s")}))
    print(json.dumps({"exact": rec["exact"]["closest_share"],
                      "ibdkin": rec["ibdkin"]["closest_share"]}, indent=1))


if __name__ == "__main__":
    main()
