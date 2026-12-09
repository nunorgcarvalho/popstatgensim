"""LD Score regression on `Copying` founders with LD that varies along the genome.

Simulated: founders from ``founders.Copying.for_targets(Independent, mean_ld_score=8,
r2_decay_cm=0.3, rate_variation=0.5)`` on a 5-Morgan, 5-chromosome map (a panel of about ten
haplotypes per region, so allele frequencies are multiples of 1/P; a lognormal switch-rate
multiplier per 5 cM region makes LD Scores vary, which is what identifies a free intercept).
Two traits ``y1``, ``y2``, each ``Additive(var=0.4)`` on every site polymorphic in the founders (the default ``polymorphic_only``: with a panel of 10 haplotypes
about 11% of sites are fixed and would otherwise add effects but no variance) plus
``Noise(var=0.6)``, with genetic effects correlated ``r = 0.5`` and independent noise. GWAS in
the founder generation (no relatives, no structure, so the true intercept is 1); LD Scores from a
separate reference panel of the same generation.

Theory: ``E[chi^2_j] = 1 + N h2 l_j / M`` with ``h2`` the genic heritability
``sum 2 p0 q0 b^2 / Var(y)`` (the estimand of a model with independent per-SNP effects; the
realized ``Var(g)/Var(y)`` differs from it by chance LD between causal sites and is
shown as information); ``rg`` against the genic correlation. Two LD Score windows: 5 cM, which
covers the LD (expected to agree), and LDSC's usual 1 cM, which truncates the LD of the
low-rate regions (reported as a bias).

Measured: `ldsc_h2` with the intercept fixed at 1 and free; `ldsc_rg` on disjoint halves with
intercepts ``(1, 1, 0)`` and on one sample with the gencov intercept free (whose truth is the
phenotypic correlation, ``N_s / sqrt(N1 N2) = 1``). SE = replicate SD / sqrt(R); the mean
jackknife SE is in the note.
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, paired, parse_args, set_threads

SIZES = {"toy": dict(m=10000, morgans=2, n=3000, nref=500),
         "full": dict(m=50000, morgans=5, n=20000, nref=1000)}
WIDE = 5.0


def one_replicate(size, seed, threads):
    import popstatgensim as psg
    from popstatgensim import estimators as E

    gmap = psg.GenomeMap.uniform(size["m"], n_chrom=size["morgans"], morgans=float(size["morgans"]))
    n, nref = size["n"], size["nref"]
    founders = psg.founders.Copying.for_targets(psg.founders.Independent(n=n + nref), gmap,
                                                mean_ld_score=8, r2_decay_cm=0.3, rate_variation=0.5)
    arch = psg.Architecture()
    arch.trait("y1", psg.Additive(var=0.4), psg.Noise(var=0.6))
    arch.trait("y2", psg.Additive(var=0.4), psg.Noise(var=0.6))
    arch.correlate("y1.additive", "y2.additive", r=0.5)
    pop = psg.Population(genome=gmap, founders=founders, traits=arch, seed=seed)
    c = pop.cohort(generation=0)
    gw, ref = c.subset(np.arange(n)), c.subset(np.arange(n, n + nref))
    half1, half2 = gw.subset(np.arange(n // 2)), gw.subset(np.arange(n // 2, n))
    t = gw.truth()
    out = {"h2_genic": float(t.genic["y1.additive"]) / t.var_y["y1"], "h2_real": t.h2["y1"],
           "rg_genic": t.rg_genic["y1", "y2"], "rg_real": t.rg["y1", "y2"],
           "rho_p": float(np.corrcoef(gw.phenotype("y1"), gw.phenotype("y2"))[0, 1]),
           "panel_size": founders.panel_size}
    ss1, ss2 = gw.gwas("y1"), gw.gwas("y2")
    h1, h2 = half1.gwas("y1"), half2.gwas("y2")
    for w in (1.0, WIDE):
        ld = ref.ld_scores(window_cm=w, n_threads=threads)
        out[f"mean_l_{w}"] = float(np.mean(ld.l2))
        out[f"sd_l_{w}"] = float(np.std(ld.l2))
        r1 = E.ldsc_h2(ss1, ld, intercept=1.0, n_threads=threads)
        r0 = E.ldsc_h2(ss1, ld, n_threads=threads)
        out[f"h2_fixed_{w}"], out[f"h2_fixed_se_{w}"] = r1.params["h2"]
        out[f"h2_free_{w}"], out[f"h2_free_se_{w}"] = r0.params["h2"]
        out[f"int_{w}"], out[f"int_se_{w}"] = r0.params["intercept"]
        rd = E.ldsc_rg(h1, h2, ld, intercepts=(1.0, 1.0, 0.0), n_threads=threads)
        ro = E.ldsc_rg(ss1, ss2, ld, intercepts=(1.0, 1.0, None), n_threads=threads)
        out[f"rg_disjoint_{w}"], out[f"rg_disjoint_se_{w}"] = rd.params["rg"]
        out[f"rg_overlap_{w}"], out[f"rg_overlap_se_{w}"] = ro.params["rg"]
        out[f"gencov_int_{w}"] = ro.params["gencov_intercept"][0]
    return out


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 6})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    reps = [one_replicate(size, args.seed + k, args.threads) for k in range(args.reps)]
    get = lambda k: [r[k] for r in reps]   # noqa: E731
    jk = lambda k: f"mean jackknife SE {np.mean(get(k)):.3f}"   # noqa: E731
    checks = []
    for w in (WIDE, 1.0):
        kind = "agree" if w == WIDE else "bias"
        t = (f"LD Score window {w:g} cM (mean LD Score {np.mean(get(f'mean_l_{w}')):.2f}, "
             f"SD across sites {np.mean(get(f'sd_l_{w}')):.2f})")
        p, m, se = paired(get("h2_genic"), get(f"h2_fixed_{w}"))
        checks.append(Check(t, "h2, intercept fixed at 1", p, m, se, kind=kind, note=jk(f"h2_fixed_se_{w}")))
        p, m, se = paired(get("h2_genic"), get(f"h2_free_{w}"))
        checks.append(Check(t, "h2, free intercept", p, m, se, kind=kind, note=jk(f"h2_free_se_{w}")))
        p, m, se = paired([1.0] * len(reps), get(f"int_{w}"))
        checks.append(Check(t, "free intercept", p, m, se, kind=kind, note=jk(f"int_se_{w}")))
        p, m, se = paired(get("rg_genic"), get(f"rg_disjoint_{w}"))
        checks.append(Check(t, "rg, disjoint halves, intercepts (1,1,0)", p, m, se, kind=kind,
                            note=jk(f"rg_disjoint_se_{w}")))
        p, m, se = paired(get("rg_genic"), get(f"rg_overlap_{w}"))
        checks.append(Check(t, "rg, one sample, gencov intercept free", p, m, se, kind=kind,
                            note=jk(f"rg_overlap_se_{w}")))
        p, m, se = paired(get("rho_p"), get(f"gencov_int_{w}"))
        checks.append(Check(t, "gencov intercept vs phenotypic correlation", p, m, se, kind=kind))
    t = "truth: genic vs realized"
    p, m, se = paired(get("h2_genic"), get("h2_real"))
    checks.append(Check(t, "h2 realized vs genic", p, m, se, kind="info"))
    p, m, se = paired(get("rg_genic"), get("rg_real"))
    checks.append(Check(t, "rg realized vs genic", p, m, se, kind="info"))
    header = (f"{size['m']} sites on {size['morgans']} chromosomes of 1 Morgan; Copying panel size "
              f"{reps[0]['panel_size']}; GWAS N = {size['n']} founders (halves of {size['n'] // 2} "
              f"for the disjoint rg); reference panel {size['nref']}; {args.reps} replicates.")
    finish("ldsc", args, checks, header=header, extra={"reps": reps}, t0=t0)


if __name__ == "__main__":
    main()
