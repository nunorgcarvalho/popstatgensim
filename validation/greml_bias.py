"""GREML with a SNP GRM under random mating, assortative mating and stratification, and the
relatedness-disequilibrium (RDR) design.

Every trait has effects on every site (all causal variants are genotyped), so a SNP GRM is the
right kernel and the only biases left are the ones each scenario introduces.

1. Random mating: ``y = A + E``, ``h2 = 0.5``, one generation after independent founders.
   Expected unbiased for ``h2 = Var(g) / Var(y)``.
2. Assortative mating: the same trait after ``AM_GEN`` generations of phenotypic assortment
   (``r = 0.5``). Theory: AM adds positive LD between trait-increasing alleles, so
   ``Var(g)`` exceeds the genic variance ``sum 2 p q b^2``; GREML's model (independent
   per-SNP effects, a GRM that averages over sites) does not see the LD contribution in full.
   Reported against both the total ``h2`` and the genic share ``genic V_A / V_Y``, with no
   direction asserted, for the whole generation (which contains full siblings, whose genetic
   correlation under AM is ``(1 + rho_g) / 2`` rather than the GRM's 1/2) and for one member
   per sibship.
3. Stratification: twenty island demes (founder ``F_ST = 0.05``, migration 0.01) with a deme
   environment ``Group(by="deme", var=0.2)``; ``y = A(0.4) + C_deme + E(0.4)``. The GRM
   carries deme membership, so without correction the deme environment loads onto the genetic
   component (upward bias expected); fitted three ways: no covariates, deme indicators, 10 PCs.
   With deme fixed effects the estimand becomes the within-deme heritability
   ``Var_within(A) / Var_within(y)``, which is the truth for that row.
4. RDR: ``y = A(0.4) + P(0.1) + E(0.5)`` with ``P`` a parental genetic effect correlated
   ``0.5`` with ``A`` on the standardized scale, random mating; the cohort is the last generation
   with its parents' genotypes; ``greml(..., components=("rdr",))`` against ``var[o] = Var(A)``,
   ``var[p] = Var(P)``, ``var[op] = 2 Cov(A, P)``.

Rows compare the mean estimate across replicates with the mean truth; SE is the replicate SD of
(estimate - truth) / sqrt(R).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, mean_se, paired, parse_args, set_threads

SIZES = {"toy": dict(n=500, m=1500, am_gen=3), "full": dict(n=3000, m=10000, am_gen=10)}


def _genome(psg, m):
    return psg.GenomeMap.uniform(m, n_chrom=10, morgans=10.0)


def _fit(cohort, trait, threads, **kw):
    from popstatgensim import estimators

    return estimators.greml(cohort, trait, n_threads=threads, **kw)


def rep_random(size, seed, threads, am=False):
    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5), psg.Noise(var=0.5))
    mating = psg.Mating(assortment=psg.Assortment(on="y", r=0.5)) if am else psg.Mating()
    pop = psg.Population(genome=_genome(psg, size["m"]), founders=psg.founders.Independent(n=size["n"]),
                         traits=arch, mating=mating, seed=seed)
    pop.run(size["am_gen"] if am else 1)
    c = pop.cohort()
    t = c.truth("y")
    res = _fit(c, "y", threads)
    e = res.get("h2", "snp")
    out = {"h2_snp": e.estimate, "se": e.se,
           "h2": t.h2["y"], "h2_genic": float(t.genic["y.additive"]) / t.var_y["y"]}
    # one member per sibship: no full siblings in the sample
    fam = c.family("sibship")
    _, first = np.unique(fam, return_index=True)
    one = c.subset(np.sort(first))
    t1 = one.truth("y")
    r1 = _fit(one, "y", threads)
    out.update(h2_snp_one=r1.get("h2", "snp").estimate, h2_one=t1.h2["y"],
               h2_genic_one=float(t1.genic["y.additive"]) / t1.var_y["y"], n_one=one.n)
    return out


def rep_strat(size, seed, threads):
    import popstatgensim as psg

    k = 20
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4), psg.Group(by="deme", var=0.2), psg.Noise(var=0.4))
    pop = psg.Population(genome=_genome(psg, size["m"]),
                         founders=psg.founders.Structured.islands(k, n=size["n"] // k, fst=0.05),
                         structure=psg.Structure.islands(k, n=size["n"] // k, m=0.01),
                         traits=arch, seed=seed)
    pop.run(2)
    c = pop.cohort()
    t = c.truth("y")
    out = {"h2": t.h2["y"], "share_deme": t.share["y.group_deme"]}
    # with deme fixed effects the estimand is the within-deme heritability
    A, y = c.phenotype("y", "additive"), c.phenotype("y")
    deme = c.attr("deme")
    w = {d: np.mean(deme == d) for d in np.unique(deme)}
    va_w = sum(np.var(A[deme == d]) * f for d, f in w.items())
    vy_w = sum(np.var(y[deme == d]) * f for d, f in w.items())
    out["h2_within"] = va_w / vy_w
    for label, kw in (("none", {}), ("deme", {"covariates": ["deme"]}), ("pcs10", {"pcs": 10})):
        r = _fit(c, "y", threads, **kw)
        out[f"h2_{label}"] = r.get("h2", "snp").estimate
    return out


def rep_rdr(size, seed, threads):
    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.4), psg.ParentalGenetic(var=0.1), psg.Noise(var=0.5))
    arch.correlate("y.additive", "y.parental_genetic", r=0.5)
    pop = psg.Population(genome=_genome(psg, size["m"]), founders=psg.founders.Independent(n=size["n"]),
                         traits=arch, seed=seed)
    pop.run(2)
    res = _fit(pop.cohort(), "y", threads, components=("rdr",))
    return {k: (res.params[k][0], res.truth.get(k, np.nan)) for k in ("var[o]", "var[p]", "var[op]")}


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 20})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    checks, extra = [], {}

    reps = [rep_random(size, args.seed + k, args.threads) for k in range(args.reps)]
    t = "1. random mating: GREML h2 (SNP GRM, all causal sites genotyped)"
    p, m, se = paired([r["h2"] for r in reps], [r["h2_snp"] for r in reps])
    checks.append(Check(t, "h2[snp] vs h2 = Var(g)/Var(y)", p, m, se,
                        note=f"mean GREML SE {np.mean([r['se'] for r in reps]):.3f}"))
    p, m, se = paired([r["h2_genic"] for r in reps], [r["h2_snp"] for r in reps])
    checks.append(Check(t, "h2[snp] vs genic share", p, m, se))
    p, m, se = paired([r["h2_one"] for r in reps], [r["h2_snp_one"] for r in reps])
    checks.append(Check(t, f"one per sibship (n={reps[0]['n_one']}): h2[snp] vs h2", p, m, se))
    extra["random"] = reps

    reps = [rep_random(size, args.seed + 100 + k, args.threads, am=True) for k in range(args.reps)]
    t = f"2. assortative mating (r=0.5, {size['am_gen']} generations): GREML h2"
    p, m, se = paired([r["h2"] for r in reps], [r["h2_snp"] for r in reps])
    checks.append(Check(t, "h2[snp] vs h2 = Var(g)/Var(y)", p, m, se, kind="bias", direction=0))
    p, m, se = paired([r["h2_genic"] for r in reps], [r["h2_snp"] for r in reps])
    checks.append(Check(t, "h2[snp] vs genic share", p, m, se, kind="bias", direction=0))
    p, m, se = paired([r["h2_one"] for r in reps], [r["h2_snp_one"] for r in reps])
    checks.append(Check(t, f"one per sibship (n={reps[0]['n_one']}): h2[snp] vs h2", p, m, se, kind="bias",
                        direction=0))
    p, m, se = paired([r["h2_genic_one"] for r in reps], [r["h2_snp_one"] for r in reps])
    checks.append(Check(t, "one per sibship: h2[snp] vs genic share", p, m, se, kind="bias", direction=0))
    extra["am"] = reps

    reps = [rep_strat(size, args.seed + 200 + k, args.threads) for k in range(args.reps)]
    t = "3. stratification with deme environment: GREML h2"
    p, m, se = paired([r["h2"] for r in reps], [r["h2_none"] for r in reps])
    checks.append(Check(t, "no covariates vs h2", p, m, se, kind="bias", direction=+1,
                        note=f"deme environment share {np.mean([r['share_deme'] for r in reps]):.3f}"))
    p, m, se = paired([r["h2"] for r in reps], [r["h2_deme"] for r in reps])
    checks.append(Check(t, "deme indicators vs h2", p, m, se, kind="bias", direction=0))
    p, m, se = paired([r["h2_within"] for r in reps], [r["h2_deme"] for r in reps])
    checks.append(Check(t, "deme indicators vs within-deme h2", p, m, se,
                        note="Var_within(A) / Var_within(y): the estimand once deme means are removed"))
    p, m, se = paired([r["h2_within"] for r in reps], [r["h2_pcs10"] for r in reps])
    checks.append(Check(t, "10 PCs vs within-deme h2", p, m, se, kind="bias", direction=0,
                        note="10 PCs span only part of the 19 dimensions of deme structure"))
    p, m, se = paired([r["h2"] for r in reps], [r["h2_pcs10"] for r in reps])
    checks.append(Check(t, "10 PCs vs h2", p, m, se, kind="bias", direction=0))
    extra["strat"] = reps

    reps = [rep_rdr(size, args.seed + 300 + k, args.threads) for k in range(args.reps)]
    t = "4. relatedness disequilibrium (RDR), random mating"
    for k in ("var[o]", "var[p]", "var[op]"):
        p, m, se = paired([r[k][1] for r in reps], [r[k][0] for r in reps])
        checks.append(Check(t, f"{k} estimate vs truth", p, m, se))
    extra["rdr"] = [{k: list(v) for k, v in r.items()} for r in reps]

    header = (f"Cohorts of {size['n']} individuals, {size['m']} sites on 10 chromosomes "
              f"(every site causal), {args.reps} replicates per scenario; Falconer's direct "
              "REML solver.")
    finish("greml_bias", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
