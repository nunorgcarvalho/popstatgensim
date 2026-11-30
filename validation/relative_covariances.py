"""Relative correlations by class against `theory.relatives.predicted_cov`.

Simulated: ``y = A + E`` with ``h2_0 = 0.5`` on an unlinked genome, under four mating
regimes: random or assortative (requested ``r = 0.5``) mating, each with monogamous pairs and
Poisson family sizes, or with the UK non-monogamy presets (``Partners.preset("uk_1970")`` and
``Offspring.preset("uk_1970")``: about 16% of adults have a second partner, 3% a third, and
the family-size pmf of the 1969 cohort). The run lasts long enough to be near the AM
equilibrium; the cohort is the last three generations.

Theory: the path-product formula with proband corrections (writeup ``eq:path-product``,
``eq:proband-correction``) at the measured ``V_A``, ``V_Y``, pooled ``rho_y`` and ``rho_g``
(`cohort.relative_covariance` defaults), for the phenotype ``y`` and the additive value
``A_total``. Under random mating the spouse row's prediction ``V_A rho_y^2 / rho_g`` is a
ratio of two sampling noises, so there the spouse prediction is set to its random-mating value
0.

Measured: the correlation of each class among the cohort's pairs (double-entry for symmetric
classes). Rows compare correlations (``pred_corr`` against ``corr``); SE is the replicate SD of
the difference / sqrt(R).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, paired, parse_args, set_threads

SIZES = {"toy": dict(n=2000, m=300, generations=4),
         "full": dict(n=20000, m=1000, generations=12)}
KINDS = ["spouses", "parent_offspring", "full_siblings", "half_siblings",
         "grandparent_grandchild", "avuncular", "first_cousins"]
SCENARIOS = [("random, monogamous", 0.0, False), ("random, UK presets", 0.0, True),
             ("AM r=0.5, monogamous", 0.5, False), ("AM r=0.5, UK presets", 0.5, True)]


def build(r, uk, n, m, seed):
    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5), psg.Noise(var=0.5))
    kw = {}
    if r:
        kw["assortment"] = psg.Assortment(on="y", r=r)
    if uk:
        kw.update(partners=psg.Partners.preset("uk_1970"), offspring=psg.Offspring.preset("uk_1970"))
    else:
        kw.update(offspring=psg.Offspring.poisson())
    return psg.Population(genome=psg.GenomeMap.unlinked_sites(m),
                          founders=psg.founders.Independent(n=n), traits=arch,
                          mating=psg.Mating(**kw), seed=seed)


def one_replicate(r, uk, size, seed):
    pop = build(r, uk, size["n"], size["m"], seed).run(size["generations"])
    rc = pop.cohort(generations=[-3, -2, -1]).relative_covariance("y", KINDS)
    out = {}
    for row in rc.rows:
        pred = row["pred_corr"]
        if row["kind"] == "spouses" and r == 0.0:
            pred = 0.0
        out[(row["kind"], row["value"])] = (pred, row["corr"], row["n_pairs"])
    return out, rc


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 4})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    checks, extra = [], {}
    for si, (label, r, uk) in enumerate(SCENARIOS):
        reps, rcs = [], []
        for k in range(args.reps):
            o, rc = one_replicate(r, uk, size, args.seed + 100 * si + k)
            reps.append(o), rcs.append(rc)
        inp = {k: float(np.mean([rc.inputs[k] for rc in rcs])) for k in ("V_A", "V_Y", "rho_y", "rho_g")}
        title = (f"{label}: correlations (mean inputs V_A={inp['V_A']:.3f} V_Y={inp['V_Y']:.3f} "
                 f"rho_y={inp['rho_y']:.3f} rho_g={inp['rho_g']:.3f})")
        for key in reps[0]:
            npairs = int(np.mean([o[key][2] for o in reps]))
            if npairs == 0:
                continue
            p, m, se = paired([o[key][0] for o in reps], [o[key][1] for o in reps])
            checks.append(Check(title, f"{key[0]} [{key[1]}]", p, m, se, atol=0.005,
                                note=f"{npairs} pairs"))
        extra[label] = [rc.to_dict() for rc in rcs]
    header = (f"Unlinked genome of {size['m']} sites, {size['n']} individuals per generation, "
              f"{size['generations']} generations; cohort = last 3 generations; "
              f"{args.reps} replicates. Correlations: predicted (theory at measured inputs) "
              "vs simulated.")
    finish("relative_covariances", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
