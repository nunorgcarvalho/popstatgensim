"""Deep-time stage 2, step C: the fitted curve forward, with genomes; hap-IBD calls and place ratios.

The founders are the whole population at the hand-off, ``R`` generations before today, drawn
from the provisional curve F4 (stage A) by the coalescent (`founders.Coalescent`, the curve kept
as written above the hand-off, D-0169). The run-in follows the same curve (census = Ne / 0.82),
its last 6 generations shaped by England and Wales births (D-0174), with the geography, family
and age model of ``simulation:ukb_like@5`` and trait-based assortative mating in every run-in
generation, the causal sites carried from the founders (D-0170; the regime of the run-in
pilot's arm A). The UK Biobank-like cohort is drawn from the end.

Measured (aggregates only):

* realized size of every generation against its target, and the mate correlations at the end;
* hap-IBD (the same jar and settings as stages 1b and B: 2 cM seed and output, then 4 cM) on the
  cohort's phased genotypes at the array-rule sites of each simulated chromosome: calls per
  pair per 1000 cM in the bands 2-4, 4-6 and 6-10 cM, over all pairs and with pairs of
  pedigree degree <= 3 left out;
* within- over between-place call rates by band, places = assessment center and 100 km birth
  square, pairs of degree <= 3 left out (`runin_pilot.place_ratios`, the run-in pilot's
  definition, here on hap-IBD calls instead of exact segments);
* the same ratios from the exact segments since the founders (run-in IBD only), for
  comparison.

The curve is registered for this process only, as ``stage2_f4@0`` (not a package history: the
package's ``uk_fitted@2`` waits for the choice of R). Tree sequences are cached per chromosome
(``$POPSTATGENSIM_TS_CACHE``); ``--cache-only CHROM`` simulates one chromosome's founders and
exits, so each chromosome's coalescent runs in its own job.

Run: ``python stage_c.py --runin 30 --n-cohort 20000 --chroms 12,22 --out DIR``.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))                  # runin_pilot
from stage_d import F4, PROFILE, log, peak_gb             # noqa: E402

HAPIBD = os.path.expanduser("~/my_software/hap-ibd/hap-ibd.jar")
NAME = "stage2_f4@0"
BANDS = ((2.0, 4.0), (4.0, 6.0), (6.0, 10.0))
REAL = {"hapibd_per_pair_per_1000cM": {"2-4": 0.287, "4-6": 0.0098, "6-10": 0.0036},
        "place_ratio_center": {"2-4": 1.06, "4-6": 1.40, "6-10": 1.75},
        "place_ratio_square": {"2-4": 1.07, "4-6": 1.56, "6-10": 2.01}}


def scaled_graph(graph: dict, s: float) -> dict:
    out = json.loads(json.dumps(graph))
    for d in out["demes"]:
        for ep in d["epochs"]:
            for k in ("start_size", "end_size"):
                if k in ep:
                    ep[k] = ep[k] * s
    return out


def register(scale: float = 1.0):
    """Register F4 (sizes times ``scale``, smoke tests only) as ``stage2_f4@0`` in this process."""
    from popstatgensim.founders import histories as H

    g = H.curve_graph(F4)
    if scale != 1.0:
        g = scaled_graph(g, scale)
    H.HISTORIES[NAME] = H.History(
        name=NAME, deme="UK", graph=g, mutation_rate=2.36e-8, status="provisional",
        fitted_runin=30.0, max_runin=200.0, description="stage 2 provisional curve F4",
        source="validation/deep_time/stage2", handoff="curve")
    return H.HISTORIES[NAME]


def coalescent_spec(a, n0):
    from popstatgensim.founders import Coalescent

    return Coalescent(samples={"UK": int(n0)}, model=NAME, runin=float(a.runin),
                      chromosomes=tuple(a.chroms), library_size=1, realization=0)


def cache_only(a):
    from popstatgensim.founders import histories as H
    from popstatgensim.study.genome import Sites

    h = register(a.curve_scale)
    n0 = H.handoff_founders(h.size_at, a.runin, handoff_ratio=0.82)
    a.chroms = [a.cache_only]
    spec = coalescent_spec(a, n0)
    t = time.time()
    log(f"founders {n0}, chromosome {a.cache_only}, DTWF window {spec.dtwf_window()}")
    mp, f = spec.make(Sites(select="array"), np.random.default_rng(0))
    rec = {"chrom": a.cache_only, "runin": a.runin, "founders": int(n0), "sites": int(mp.n_sites),
           "provenance": f.provenance if hasattr(f, "provenance") else None,
           "seconds": time.time() - t, "peak_gb": peak_gb()}
    log(f"done: {mp.n_sites} array sites, {rec['seconds']:.0f} s, peak {rec['peak_gb']:.1f} GB")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"cache_R{a.runin}_chr{a.cache_only}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


def build(a):
    from popstatgensim import profiles
    import popstatgensim as psg
    from popstatgensim.founders import histories as H
    from popstatgensim.simulation.population import Population
    from runin_pilot import TRAITS

    h = register(a.curve_scale)
    sim = profiles.simulation(PROFILE)
    ny = sim.population_size(a.n_cohort)
    table = H.runin_census(h.size_at, a.runin, n_per_generation=ny, handoff_ratio=0.82,
                           tail=a.tail, tail_shape="ew_births")
    n0 = H.handoff_founders(h.size_at, a.runin, handoff_ratio=0.82)
    ps, _ = sim.population_profile._prepare(ny, a.seed, False,
                                            {"genome": psg.GenomeMap.human_like(200)})
    d = ps.to_dict()
    d["genome"] = {"kind": "sites", "select": "array"}
    d["founders"] = coalescent_spec(a, n0).to_dict()
    d["schedule"] = []
    d["traits"] = TRAITS
    d["target_sizes"] = {"sizes": {str(g): int(n) for g, n in table.items()}}
    so = {**(d.get("storage_options") or {}), "lazy_founders": True}
    if a.tile_processes:        # decode every founder tile once, in parallel, into a reusable file
        so["founder_tiles"] = {"dir": a.tile_dir, "processes": int(a.tile_processes)}
    d["storage_options"] = so
    pop = Population.from_spec(d)
    return sim, pop, ny, n0, table


# -- hap-IBD on the cohort -----------------------------------------------------------------------

def write_inputs(pop, idx, c, work):
    """VCF (phased, array-rule sites of chromosome index ``c``) and PLINK map for hap-IBD."""
    mp = pop.map
    sites = np.flatnonzero(np.asarray(mp.chrom) == c)
    pos = np.asarray(mp.pos_bp, dtype=np.int64)[sites] + 1
    cm = np.asarray(mp.pos_cm, dtype=float)[sites]
    keep = np.r_[True, np.diff(pos) > 0]
    sites, pos, cm = sites[keep], pos[keep], cm[keep]
    label = str(c + 1)
    vcf = os.path.join(work, f"c{label}.vcf.gz")
    rd = pop.genome.reader(idx)
    names = "\t".join(f"i{k}" for k in range(idx.size))
    with gzip.open(vcf, "wt", compresslevel=1) as fh:
        fh.write("##fileformat=VCFv4.2\n" f"##contig=<ID={label}>\n"
                 '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
                 "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + names + "\n")
        for s0 in range(0, sites.size, 2048):
            blk = sites[s0:s0 + 2048]
            H = rd.haplotypes(blk) if hasattr(rd, "haplotypes") else pop.genome.haplotypes(idx, sites=blk)
            for k in range(blk.size):
                g = H[:, :, k]
                gt = np.char.add(np.char.add(g[:, 0].astype("U1"), "|"), g[:, 1].astype("U1"))
                fh.write(f"{label}\t{pos[s0 + k]}\t.\tA\tG\t.\tPASS\t.\tGT\t" + "\t".join(gt) + "\n")
    mpf = os.path.join(work, f"c{label}.map")
    with open(mpf, "w") as fh:
        for p_, c_ in zip(pos, cm):
            fh.write(f"{label} . {c_:.6f} {p_}\n")
    return vcf, mpf, float(cm[-1] - cm[0]), int(sites.size)


def run_hapibd(vcf, mpf, out, min_cm, a):
    cmd = ["java", f"-Xmx{a.java_gb}g", "-jar", HAPIBD, f"gt={vcf}", f"map={mpf}", f"out={out}",
           f"min-seed={min_cm:g}", f"min-output={min_cm:g}", f"nthreads={a.threads}"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    i, j, L = [], [], []
    with gzip.open(out + ".ibd.gz", "rt") as fh:
        for line in fh:
            f = line.split("\t")
            i.append(int(f[0][1:])); j.append(int(f[2][1:])); L.append(float(f[7]))
    return np.array(i, np.int64), np.array(j, np.int64), np.array(L)


class Seg:
    def __init__(self, i, j, length_cm):
        self.i, self.j, self.length_cm = i, j, length_cm


def band_rates(L, n_pairs, span_cm):
    return {f"{lo:g}-{hi:g}": float(((L >= lo) & (L < hi)).sum()) / n_pairs / span_cm * 1000.0
            for lo, hi in BANDS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runin", type=int, default=30)
    ap.add_argument("--n-cohort", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chroms", default="12,22")
    ap.add_argument("--cache-only", default=None)
    ap.add_argument("--curve-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--java-gb", type=int, default=24)
    ap.add_argument("--exact", type=int, default=1, help="also the exact run-in segments")
    ap.add_argument("--tile-processes", type=int, default=0,
                    help="founder tile store: decode processes (0: no store)")
    ap.add_argument("--tile-dir", default=os.environ.get("POPSTATGENSIM_TILE_CACHE"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.chroms = [c.strip() for c in str(a.chroms).split(",")]
    if a.cache_only:
        return cache_only(a)
    import runin_pilot as RP
    from popstatgensim.cohort.relatedness import ibd_segments_among
    from popstatgensim.quantities import bundles as B

    os.makedirs(a.out, exist_ok=True)
    tag = f"c_{a.n_cohort}_R{a.runin}_K{a.tail}_s{a.seed}" + ("" if a.curve_scale == 1 else f"_x{a.curve_scale:g}")
    path = os.path.join(a.out, tag + ".json")
    rec = {"tag": tag, "args": vars(a), "curve": NAME, "knots": F4, "profile": PROFILE,
           "mating": "D-0170: trait-based assortative mating every run-in generation (run-in pilot arm A)",
           "real": REAL}

    def save():
        with open(path, "w") as fh:
            json.dump(rec, fh, indent=1, default=float)

    t0 = time.time()
    sim, pop, ny, n0, table = build(a)
    rec.update(n_per_generation=ny, founders=n0, target=table, t_build_s=time.time() - t0,
               founder_provenance=getattr(pop.founders, "provenance", None) if hasattr(pop, "founders") else None,
               n_sites=int(pop.map.n_sites))
    log(f"built: n/yield {ny}, founders {n0}, {pop.map.n_sites} sites ({rec['t_build_s']:.0f} s)")
    tm = RP.trait_mating(pop.mating)
    rec["mating_trait"] = tm.to_dict()
    t = time.time()
    pop.run(a.runin, mating=tm)
    rec["t_run_s"] = time.time() - t
    sizes = [int(pop.individuals.generation_slice(g).stop - pop.individuals.generation_slice(g).start)
             for g in range(pop.n_generations)]
    rec["realized_sizes"] = sizes
    rec["size_ok"] = len(sizes) == a.runin + 1 and all(sizes[g] == table[g] for g in range(1, a.runin + 1))
    rec["peak_gb_after_run"] = peak_gb()
    log(f"ran {a.runin} generations in {rec['t_run_s']:.0f} s, {pop.individuals.n} people, "
        f"size_ok {rec['size_ok']}, peak {rec['peak_gb_after_run']:.1f} GB")
    q = B.am_quantities(pop, "y", drift=False, hw_departure=False)
    rec["trait_end"] = {"V_A": q.V_A, "V_Y": q.V_Y, "h2": q.h2, "genic_V_A_current": q.genic_V_A_current,
                        "rho_y": q.rho_y, "rho_g": q.rho_g}
    save()

    t = time.time()
    sc = sim.cohort(a.n_cohort, pop=pop, sampling_seed=a.seed + 1)
    idx = np.sort(np.asarray(sc.cohort.idx, dtype=np.int64))
    gens = np.asarray(pop.individuals.generation)[idx]
    rec["cohort"] = {"n": int(idx.size), "t_s": time.time() - t,
                     "by_generation": {str(int(g)): int(c) for g, c in zip(*np.unique(gens, return_counts=True))}}
    n_all = pop.individuals.n
    t = time.time()
    drop = RP.close_pairs(pop, idx)
    rec["cohort"]["close_pairs_deg3"] = int(drop.size)
    fam = sim.ascertainment_profile.family
    center = np.asarray(fam.centers_of(pop, idx)[0], dtype=np.int64)
    square = RP.square_100km(pop, idx)
    rec["cohort"]["n_centers"] = int(np.unique(center).size)
    rec["cohort"]["n_squares"] = int(np.unique(square).size)
    log(f"cohort {idx.size} ({rec['cohort']['by_generation']}); {drop.size} close pairs")
    save()

    work = os.path.join(a.out, tag + ".work")
    os.makedirs(work, exist_ok=True)
    n = idx.size
    n_pairs = n * (n - 1) / 2
    span, segs = 0.0, {2.0: [], 4.0: []}
    rec["hapibd"] = {"chromosomes": {}}
    for c_name in a.chroms:
        c = a.chroms.index(c_name)
        t = time.time()
        vcf, mpf, sp, m = write_inputs(pop, idx, c, work)
        span += sp
        info = {"span_cm": sp, "sites": m, "t_vcf_s": time.time() - t}
        for mc in (2.0, 4.0):
            t = time.time()
            i, j, L = run_hapibd(vcf, mpf, os.path.join(work, f"c{c + 1}_m{mc:g}"), mc, a)
            segs[mc].append((i, j, L))
            info[f"min{mc:g}"] = {"segments": int(L.size), "t_s": time.time() - t,
                                  "per_pair_per_1000cM": band_rates(L, n_pairs, sp)}
        os.remove(vcf)
        rec["hapibd"]["chromosomes"][c_name] = info
        log(f"chr{c_name}: {m} sites, {sp:.1f} cM; calls {info['min2']['segments']} (2 cM), "
            f"{info['min4']['segments']} (4 cM)")
        save()
    rec["hapibd"]["span_cm"] = span
    for mc in (2.0, 4.0):
        i = np.concatenate([s[0] for s in segs[mc]]); j = np.concatenate([s[1] for s in segs[mc]])
        L = np.concatenate([s[2] for s in segs[mc]])
        gi, gj = idx[i], idx[j]
        key = np.minimum(gi, gj) * n_all + np.maximum(gi, gj)
        close = np.isin(key, drop)
        out = {"all_pairs": band_rates(L, n_pairs, span),
               "unrelated_deg3": band_rates(L[~close], n_pairs - drop.size, span)}
        out["over_real_unrelated"] = {k: out["unrelated_deg3"][k] / v
                                      for k, v in REAL["hapibd_per_pair_per_1000cM"].items()}
        seg = Seg(gi, gj, L)
        out["place_ratio_center"] = RP.place_ratios(pop, idx, center, seg=seg)
        out["place_ratio_square"] = RP.place_ratios(pop, idx, square, seg=seg)
        rec["hapibd"][f"min{mc:g}"] = out
    rec["t_hapibd_s"] = sum(v["t_vcf_s"] + v["min2"]["t_s"] + v["min4"]["t_s"]
                            for v in rec["hapibd"]["chromosomes"].values())
    save()
    log("hap-IBD: unrelated calls/real " + ", ".join(
        f"{k} {rec['hapibd']['min2' if k == '2-4' else 'min4']['over_real_unrelated'][k]:.2f}"
        for k in REAL["hapibd_per_pair_per_1000cM"]))

    if a.exact:
        t = time.time()
        ex = ibd_segments_among(pop, idx, min_cm=2.0)
        rec["exact_runin"] = {"segments": int(ex.i.size),
                              "place_ratio_center": RP.place_ratios(pop, idx, center, seg=ex),
                              "place_ratio_square": RP.place_ratios(pop, idx, square, seg=ex),
                              "t_s": time.time() - t}
        save()
    rec["t_total_s"] = time.time() - t0
    rec["peak_gb"] = peak_gb()
    save()
    log(f"wrote {path} ({rec['t_total_s']:.0f} s, peak {rec['peak_gb']:.1f} GB)")


if __name__ == "__main__":
    main()
