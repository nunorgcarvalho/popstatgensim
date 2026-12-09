"""PRS-CS against marginal GWAS weights, in the GWAS generation and in the next one.

Simulated: `Copying` founders with varying LD (as in ``ldsc.py``: mean LD Score 8, r^2 decay
0.3 cM, regional rate variation 0.5) on a 2-Morgan map; ``y = A + E`` with ``h2 = 0.5`` and
``n_causal`` causal sites drawn among sites polymorphic in the founders (sparse, the setting where
shrinkage should beat marginal weights).
The founders are split at random into two mating demes without migration for one generation
of random mating. GWAS on ``n`` founders of deme 0; LD reference: ``nref`` founders of deme 1
(1 cM blocks); targets of ``ntarget`` each: founders of deme 1 (same generation, unrelated to
the GWAS sample), children in deme 1 (next generation, no parent in the GWAS sample), and
children in deme 0 (next generation, children of the GWAS sample).

Scores: PRS-CS-auto (``phi`` learned) and the marginal per-allele GWAS effects of every site.
Each is evaluated by ``PolygenicScore.evaluate`` as the squared correlation with the true
genetic value ``g`` (``r2_genetic``) and with the phenotype.

Theory: PRS-CS should predict better than unshrunk marginal effects (sign check); one
generation of random mating should leave each score's accuracy unchanged (recombination
erodes LD at 1 cM by about 1%, and the effects are the same), so next-generation and
same-generation accuracies should agree when the targets are unrelated to the GWAS sample.
Children of the GWAS sample are not independent of it: a marginal score evaluated on individual
``c`` contains ``(M / N) sum_i G_ci y_i`` over the GWAS individuals ``i`` (``G`` the genomic
relatedness), which for a child is about ``(M / N) / 2`` times its parents' phenotypes, and those
predict its genetic value; their accuracy is expected to be higher (sign check).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, paired, parse_args, set_threads

SIZES = {"toy": dict(m=6000, morgans=1, n=2000, nref=500, ntarget=1000, n_causal=300, n_iter=200, burn=100),
         "full": dict(m=20000, morgans=2, n=10000, nref=1000, ntarget=2000, n_causal=1000,
                      n_iter=1000, burn=500)}


def one_replicate(size, seed, threads):
    import popstatgensim as psg
    from popstatgensim import estimators as E

    n, nref, nt = size["n"], size["nref"], size["ntarget"]
    half = n                                   # founders per mating deme
    gmap = psg.GenomeMap.uniform(size["m"], n_chrom=size["morgans"], morgans=float(size["morgans"]))
    founders = psg.founders.Copying.for_targets(psg.founders.Independent(n=2 * half), gmap,
                                                mean_ld_score=8, r2_decay_cm=0.3, rate_variation=0.5)
    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5, n_causal=size["n_causal"]), psg.Noise(var=0.5))
    pop = psg.Population(genome=gmap, founders=founders, traits=arch, seed=seed)
    # One generation of random mating inside two mating demes without migration: every founder is
    # sent to deme 0 or 1 at random, so deme 1's children have no parent in deme 0.
    pop.run(1, structure=psg.Structure.islands(2, n=half, m=0.0), deme_map=np.array([[0.5, 0.5]]))
    ind = pop.individuals
    kids = np.flatnonzero(np.asarray(ind.generation) == 1)
    kid_deme = np.asarray(ind.deme)[kids]
    f_deme = np.full(2 * half, -1)
    f_deme[np.asarray(ind.mother)[kids]] = kid_deme
    f_deme[np.asarray(ind.father)[kids]] = kid_deme
    rng = np.random.default_rng(seed)
    in0, in1 = np.flatnonzero(f_deme == 0), np.flatnonzero(f_deme == 1)
    gwas_idx = rng.choice(in0, size=min(n, in0.size), replace=False)
    other = rng.permutation(in1)
    gw = pop.cohort(idx=np.sort(gwas_idx))
    ref = pop.cohort(idx=np.sort(other[:nref]))
    tgt0 = pop.cohort(idx=np.sort(other[nref:nref + nt]))
    tgt_unrel = pop.cohort(idx=np.sort(rng.choice(kids[kid_deme == 1], nt, replace=False)))
    tgt_kids = pop.cohort(idx=np.sort(rng.choice(kids[kid_deme == 0], nt, replace=False)))

    t_start = time.time()
    ss = gw.gwas("y")
    blocks = ref.ld_blocks(block_cm=1.0)
    prs = E.prscs(ss, blocks, n_iter=size["n_iter"], n_burnin=size["burn"], seed=seed, n_threads=threads)
    marg = E.PolygenicScore(ss.site, np.nan_to_num(ss.beta), "marginal", {})   # NaN: monomorphic
    out = {"prscs_seconds": time.time() - t_start, "h2": gw.truth("y").h2["y"],
           "n_gwas": int(gw.n)}
    for label, tgt in (("same", tgt0), ("next", tgt_unrel), ("kids", tgt_kids)):
        A = tgt.phenotype("y", "additive")
        y = tgt.phenotype("y")
        for name, score in (("prscs", prs), ("marginal", marg)):
            ev = score.evaluate(y, A, genotypes=tgt)
            out[f"{name}_{label}_g"] = ev.params["r2_genetic"][0]
            out[f"{name}_{label}_y"] = ev.params["r2_phenotype"][0]
    return out


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 5})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    reps = [one_replicate(size, args.seed + k, args.threads) for k in range(args.reps)]
    get = lambda k: [r[k] for r in reps]   # noqa: E731
    checks = []
    t = "PRS-CS vs marginal weights (r2 with the true genetic value)"
    for label in ("same", "next"):
        p, m, se = paired(get(f"marginal_{label}_g"), get(f"prscs_{label}_g"))
        checks.append(Check(t, f"{label} generation: PRS-CS (measured) vs marginal (predicted)", p, m,
                            se, kind="bias", direction=+1, note="PRS-CS should be higher"))
    t = "next generation, parents outside the GWAS sample, vs the GWAS generation"
    for name in ("prscs", "marginal"):
        for v, lab in (("g", "r2 genetic"), ("y", "r2 phenotype")):
            p, m, se = paired(get(f"{name}_same_{v}"), get(f"{name}_next_{v}"))
            checks.append(Check(t, f"{name}: {lab}, next vs same", p, m, se, atol=0.005))
    t = "next generation, children of the GWAS sample, vs unrelated next generation"
    for name in ("prscs", "marginal"):
        p, m, se = paired(get(f"{name}_next_g"), get(f"{name}_kids_g"))
        checks.append(Check(t, f"{name}: r2 genetic, children of GWAS vs unrelated", p, m, se,
                            kind="bias", direction=+1,
                            note="the score carries the parents' phenotypes through relatedness"))
    t = "orientation"
    h2 = float(np.mean(get("h2")))
    for name in ("prscs", "marginal"):
        p, m, se = paired([x * h2 for x in get(f"{name}_same_g")], get(f"{name}_same_y"))
        checks.append(Check(t, f"{name}: r2 phenotype vs h2 x r2 genetic", p, m, se, kind="info"))
    checks.append(Check(t, "PRS-CS run time (s)", 0.0, float(np.mean(get("prscs_seconds"))),
                        float("nan"), kind="info"))
    header = (f"{size['m']} sites on {size['morgans']} Morgans, {size['n_causal']} causal; GWAS N = "
              f"{size['n']}; LD reference {size['nref']}; targets {size['ntarget']} per generation; "
              f"PRS-CS-auto {size['n_iter']} iterations ({size['burn']} burn-in); {args.reps} replicates.")
    finish("prscs", args, checks, header=header, extra={"reps": reps}, t0=t0)


if __name__ == "__main__":
    main()
