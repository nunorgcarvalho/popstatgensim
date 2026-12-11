"""Tables for validation/deep_time/runin_pilot.md from the JSON records of runin_pilot.py.

Run: ``python validation/deep_time/runin_summary.py DIR [--n N]``; prints markdown.
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def load(d, pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, pattern))):
        out[os.path.basename(f)[:-5]] = json.load(open(f))
    return out


def fmt(x, p=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{p}g}"
    return str(x)


def tail_fit(ia, npairs, ref=49):
    """Per-generation rates by bin against the constant-size shape g exp(-g L / 50) (g: depth of
    the ancestor below generation ``ref``, where most of the cohort is), scaled to the bins with
    g >= 6, and the share of segments the shape puts below the founders (g >= ref + 1)."""
    import math

    levels = ia["levels"]
    last = ia["latest_generation"]
    print(f"Per-generation rate (per 1,000 pairs) against the constant-size shape, depth from generation {ref}:\n")
    print("| L | " + " | ".join(f"depth {ref - lv - (((levels[i + 1] - 1) if i + 1 < len(levels) else last) - lv) / 2:.1f}"
                              for i, lv in enumerate(levels)) + " | fitted share beyond the founders |")
    print("|---|" + "---|" * (len(levels) + 1))
    for L in (2, 3, 4):
        c = L / 50.0
        obs, th, gs = [], [], []
        for i, lv in enumerate(levels):
            hi = (levels[i + 1] - 1) if i + 1 < len(levels) else last
            n_g = hi - lv + 1
            g = ref - (lv + hi) / 2
            v = ia["bins"][f"{lv - last}..{hi - last}"][f">={L}cM"]
            obs.append(1e3 * v / npairs / n_g)
            th.append(max(g, 0.5) * math.exp(-c * max(g, 0.5)))
            gs.append(g)
        use = [i for i, g in enumerate(gs) if g >= 6]
        k = sum(obs[i] * th[i] for i in use) / sum(th[i] ** 2 for i in use)
        D = ref + 0.5
        miss = k * math.exp(-c * D) * (D / c + 1 / c ** 2)
        tot = 1e3 * ia["total"][f">={L}cM"] / npairs
        print(f"| {L} cM | " + " | ".join(f"{o:.2f} ({k * t:.2f})" for o, t in zip(obs, th))
              + f" | {miss / (miss + tot):.2f} |")
    print("\n(observed, with the fitted shape in parentheses)\n")


UKB_RATIO = {"centers": (1.06, 1.40, 1.75), "squares": (1.07, 1.56, 2.01)}


def print_places(places, tens):
    bands = ("2-4", "4-6", "6-10")
    print("### Within-place over between-place IBD (segments per pair), degree <= 3 pairs left out\n")
    print("| run | place | generation | " + " | ".join(f"{b} cM" for b in bands) + " |")
    print("|---|---|---|---|---|---|")
    runs = [(f"arm {k}", r) for k, r in sorted(places.items())] + [(f"10 gen ({k})", r) for k, r in sorted(tens.items())]
    for name, r in runs:
        for g, st in sorted(r["structure"].items(), key=lambda x: int(x[0])):
            for pk, pl in (("ibd_ratio_squares", "100 km square, random sample"), ("ibd_ratio_cells", "20 km cell, random sample")):
                if pk in st:
                    print(f"| {name} | {pl} | {g} | " + " | ".join(f"{st[pk][b]['ratio']:.2f}" for b in bands) + " |")
        c = r["centers"]
        last = max(int(x) for x in r["structure"])
        print(f"| {name} | assessment center, cohort | end | " + " | ".join(f"{c['ibd_ratio_centers'][b]['ratio']:.2f}" for b in bands) + " |")
        print(f"| {name} | 100 km square, cohort | end | " + " | ".join(f"{c['ibd_ratio_squares'][b]['ratio']:.2f}" for b in bands) + " |")
    print("| UK Biobank (UK ancestry) | assessment center | - | " + " | ".join(f"{v:.2f}" for v in UKB_RATIO["centers"]) + " |")
    print("| UK Biobank (UK ancestry) | 100 km birth square | - | " + " | ".join(f"{v:.2f}" for v in UKB_RATIO["squares"]) + " |")
    print("\n### F_ST between assessment centers (cohort, one member of each degree <= 3 pair dropped)\n")
    print("| run | F_ST | unrelated members |")
    print("|---|---|---|")
    for name, r in runs:
        print(f"| {name} | {r['centers']['fst_centers']:.2e} | {r['centers']['n_unrelated']:,} |")
    print("| UK Biobank (UK ancestry) | 8.28e-05 | 381,113 (EUR unrelated) |")
    print("\n### F_ST between places in random samples, every 10 generations (places-only reruns)\n")
    print("| run | generation | neighbors / regions / far cells |")
    print("|---|---|---|")
    for name, r in runs:
        for g, st in sorted(r["structure"].items(), key=lambda x: int(x[0])):
            print(f"| {name} | {g} | {st['fst_neighbor_cells']:.2e} / {st['fst_regions']:.2e} / {st['fst_far_cells']:.2e} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--places", default=None, help="print only the place tables; the 10-generation records' dir")
    a = ap.parse_args()
    arms = {r["arm"]: r for k, r in load(a.dir, f"arm*_n{a.n}_*.json").items() if "places" not in k}
    tens = {r["regime"]: r for r in load(a.dir, f"ten_*_n{a.n}_*.json").values()}
    if a.places:
        places = {r["arm"]: r for k, r in load(a.dir, f"arm*_n{a.n}_*places.json").items()}
        ptens = {r["regime"]: r for r in load(a.places, f"ten_*_n{a.n}_*.json").values()}
        print_places(places, ptens)
        return

    print("### Cost\n")
    print("| stage | " + " | ".join(f"arm {k}" for k in sorted(arms)) + " |")
    print("|---|" + "---|" * len(arms))
    rows = [("people per generation / in all", lambda r: f"{r['n_per_generation']:,} / {r['n_population']:,}"),
            ("build (founders, generation 0)", lambda r: f"{r['t_build_s']:.0f} s"),
            ("pedigree (mating, ages, tables)", lambda r: f"{r['stage_s']['pedigree (mating, ages, tables)']:.0f} s"),
            ("crossovers (meiosis minus splicing)", lambda r: f"{r['stage_s']['crossovers (meiosis minus splicing)']:.0f} s"),
            ("causal sites (splicing + traits)", lambda r: f"{r['stage_s']['causal sites (splicing + trait evaluation)']:.0f} s"),
            ("of which, the switch (arm B)", lambda r: f"{r.get('t_switch_evaluate_s', 0):.0f} s"),
            ("whole run, peak RSS", lambda r: f"{r['t_run_s']:.0f} s, {r['peak_gb_after_run']:.1f} GB"),
            ("cohort draw", lambda r: f"{r['t_cohort_s']:.0f} s ({r['n_cohort']:,} members)"),
            ("compose the cohort's mosaics, peak RSS", lambda r: f"{r['t_compose_s']:.0f} s, {r['peak_gb_after_compose']:.1f} GB"),
            ("decode dosages, all 716,197 sites (est. from chr 22)", lambda r: f"{r['decode']['t_all_sites_est_s']:.0f} s"),
            ("segments per haplotype at the end, mean (p95)", lambda r: f"{r['segments_per_haplotype']['mean']:.0f} ({r['segments_per_haplotype']['p95']:.0f})"),
            ("whole job incl. measurements, peak RSS", lambda r: f"{r['t_total_s'] / 60:.0f} min, {r['peak_gb']:.1f} GB")]
    for name, fn in rows:
        print(f"| {name} | " + " | ".join(fn(arms[k]) for k in sorted(arms)) + " |")

    print("\n### Item 1: IBD segments per 1,000 cohort pairs by the generation of the common ancestor\n")
    for k in sorted(arms):
        ia = arms[k]["ibd_by_ancestor"]
        npairs = ia["n_pairs"]
        print(f"Arm {k} ({npairs:,.0f} pairs; cohort generations {arms[k]['cohort_generations']})\n")
        print("| ancestor generation (0 = latest) | >= 2 cM | >= 3 cM | >= 4 cM | share of >= 2 cM |")
        print("|---|---|---|---|---|")
        tot2 = ia["total"][">=2cM"]
        for b, v in ia["bins"].items():
            print(f"| {b} | " + " | ".join(f"{1e3 * v[f'>={l}cM'] / npairs:.3f}" for l in (2, 3, 4))
                  + f" | {v['>=2cM'] / tot2:.3f} |")
        print("| all | " + " | ".join(f"{1e3 * ia['total'][f'>={l}cM'] / npairs:.3f}" for l in (2, 3, 4)) + " | 1 |\n")
        tail_fit(ia, npairs)

    print("### Item 2: structure every 10 generations\n")
    print("| generation | " + " | ".join(f"arm {k}: F_ST neighbors / regions / far cells" for k in sorted(arms)) + " |")
    print("|---|" + "---|" * len(arms))
    gens = sorted({int(g) for r in arms.values() for g in r["structure"]})
    for g in gens:
        cells = []
        for k in sorted(arms):
            s = arms[k]["structure"].get(str(g))
            cells.append("-" if s is None else f"{s['fst_neighbor_cells']:.2e} / {s['fst_regions']:.2e} / {s['fst_far_cells']:.2e}")
        print(f"| {g} | " + " | ".join(cells) + " |")
    print()
    bins = ["same cell", "<=50", "50-100", "100-200", "200-400", ">400"]
    for k in sorted(arms):
        print(f"Arm {k}: IBD (segments >= 2 cM) per pair by distance between birth cells (km), cM per pair (share of pairs sharing any)\n")
        print("| generation | " + " | ".join(bins) + " |")
        print("|---|" + "---|" * len(bins))
        for g in gens:
            d = arms[k]["structure"][str(g)]["ibd_distance"]
            print(f"| {g} | " + " | ".join(f"{d[b]['cm_per_pair']:.2f} ({d[b]['share_pairs_any']:.3f})" for b in bins) + " |")
        print()
    for reg, r in sorted(tens.items()):
        d = r["structure"]["10"]
        print(f"10 generations ({reg} mating), generation 10: F_ST {d['fst_neighbor_cells']:.2e} / {d['fst_regions']:.2e} / {d['fst_far_cells']:.2e}; IBD "
              + " | ".join(f"{d['ibd_distance'][b]['cm_per_pair']:.2f} ({d['ibd_distance'][b]['share_pairs_any']:.3f})" for b in bins) + "\n")

    print("### Item 3: the trait at the end\n")
    keys = [("V_A", "genetic variance V_A"), ("genic", "genic variance"), ("h2", "h2"),
            ("rho_y", "mate correlation, y"), ("rho_g", "mate correlation, genetic value"),
            ("cross_chrom_share", "share of V_A from cross-chromosome covariance"),
            ("within_chrom_ld_share", "share of V_A from within-chromosome LD")]
    print("| quantity | " + " | ".join(f"arm {k}" for k in sorted(arms)) + " |")
    print("|---|" + "---|" * len(arms))
    for key, name in keys:
        print(f"| {name} | " + " | ".join(fmt(arms[k]["trait_end"][key]) for k in sorted(arms)) + " |")
    print("| mate correlation, age (last generation) | " + " | ".join(fmt(arms[k]["per_generation"][-1]["rho_age"]) for k in sorted(arms)) + " |")
    print()
    print("Trajectory (every 4th generation): V_A, rho_y, rho_age\n")
    print("| generation | " + " | ".join(f"arm {k}" for k in sorted(arms)) + " |")
    print("|---|" + "---|" * len(arms))
    n = len(next(iter(arms.values()))["per_generation"])
    for i in list(range(0, n, 4)) + ([n - 1] if (n - 1) % 4 else []):
        cells = []
        for k in sorted(arms):
            e = arms[k]["per_generation"][i]
            cells.append(f"{fmt(e.get('V_A'))}, {fmt(e.get('rho_y'))}, {fmt(e.get('rho_age'))}")
        print(f"| {arms[k]['per_generation'][i]['g']} | " + " | ".join(cells) + " |")

    print("\n### Item 4: cohort pairs per 10,000 members by degree\n")
    cols = []
    for k in sorted(arms):
        for d, v in arms[k]["pedigree_degrees"].items():
            cols.append((f"arm {k}, pedigree, depth {d}", v))
        cols.append((f"arm {k}, IBD", arms[k]["ibd_degrees"]))
    for reg, r in sorted(tens.items()):
        for d, v in r["pedigree_degrees"].items():
            cols.append((f"10 gen ({reg}), pedigree, depth {d}", v))
        cols.append((f"10 gen ({reg}), IBD", r["ibd_degrees"]))
    print("| degree | " + " | ".join(c for c, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for d in range(1, 7):
        print(f"| {d} | " + " | ".join(f"{v[f'deg{d}']['per_10k']:.0f}" for _, v in cols) + " |")
    for reg, r in sorted(tens.items()):
        print(f"\n10 gen ({reg}): segments per 1,000 pairs " + ", ".join(f"{k} {1e3 * v:.3f}" for k, v in r["ibd_per_pair"].items()))


if __name__ == "__main__":
    main()
