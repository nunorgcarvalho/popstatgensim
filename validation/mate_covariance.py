"""Why the predicted mate covariance can fall below the measured ``rho_y V_Y`` (task item 4).

The path formula for mates (``eq:path-product`` with two terminal-mating proband
corrections) is ``Cov(y_m, y_f) = V_A rho_g (rho_y / rho_g)^2 = V_A rho_y^2 / rho_g``. It equals
the definitional ``rho_y V_Y`` exactly when ``rho_g = rho_y h2`` (``eq:rhog-t``), so

    predicted / measured = (V_A / V_Y) rho_y / rho_g = rho_y h2 / rho_g.

Three candidate explanations of a ratio below 1, each measured here:

(a) the predictor's inputs: `relative_covariance` used to take ``rho_y`` and ``rho_g``
    pooled over every union that produced the cohort's generations (including the matings of a
    generation that is not in the cohort), and ``V_A``, ``V_Y`` over the whole cohort, while the
    mates in a cohort of generations ``[-2, -1]`` are only the parents in generation ``-2``.
    Since this study, the mate row takes its inputs from the mates' own generation and
    matings (``inputs["mates"]``); the script reports that default next to the pooled inputs
    (still ``inputs["V_A"]``, ... for the other classes);
(b) non-equilibrium: under AM ``V_A`` and ``h2`` change from one generation to the next, so
    mixing generations in the inputs is not innocuous;
(c) the rank-matching mating model: does ``rho_g`` exceed ``rho_y h2`` systematically for
    mates chosen by it?

For (c) the script uses an exact identity. In the parents' generation let
``b = Cov(A, y) / Var(y)`` and ``u = A - b y`` (so ``u`` is uncorrelated with ``y`` among the
parents). Over the union rows,
``Cov(A_m, A_f) = b^2 Cov(y_m, y_f) + b [Cov(y_m, u_f) + Cov(u_m, y_f)] + Cov(u_m, u_f)``.
Theory keeps only the first term; any mating rule that pairs on ``y`` alone (whatever its rank
rule) leaves the other terms at zero in expectation. Their replicate mean and SE say whether
the rank-matching model adds a systematic genetic resemblance beyond ``rho_y h2``.

Simulated: ``y = A + E`` with ``h2_0 = 0.5``, requested ``r = 0.5``, unlinked genome, three
generations from random-mating founders (a small, non-equilibrium run), monogamous with
``Offspring.equal`` and with the UK presets; many replicates.
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, mean_se, parse_args, set_threads

SIZES = {"toy": dict(n=2000, m=300, generations=3), "full": dict(n=4000, m=500, generations=3)}


def _cov(a, b):
    return float(np.mean((a - a.mean()) * (b - b.mean())))


def _gen(pop, g):
    return np.asarray(pop.cohort(g).idx)


def one_replicate(uk, size, seed):
    import popstatgensim as psg
    from popstatgensim import quantities as Q
    from popstatgensim.quantities import bundles as B

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5), psg.Noise(var=0.5))
    kw = dict(assortment=psg.Assortment(on="y", r=0.5))
    if uk:
        kw.update(partners=psg.Partners.preset("uk_1970"), offspring=psg.Offspring.preset("uk_1970"))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(size["m"]),
                         founders=psg.founders.Independent(n=size["n"]), traits=arch,
                         mating=psg.Mating(**kw), seed=seed).run(size["generations"])
    G = pop.n_generations - 1                      # latest generation
    # the default call: cohort of the last two generations, measured inputs
    rc = pop.cohort(generations=[-2, -1]).relative_covariance("y", ["mates"], values=("y",))
    row = rc.row("mates", "y")
    i = rc.inputs
    out = {"default_pred_cov": row["pred_cov"], "measured_cov": row["cov"],
           "default_ratio": row["pred_cov"] / row["cov"],
           "pooled_ratio": i["V_A"] * i["rho_y"] ** 2 / i["rho_g"] / row["cov"],
           "default_rho_y": i["rho_y"], "default_rho_g": i["rho_g"]}
    # the mates' own generation (G - 1) and the matings that produced G
    def val(label, ids):
        return Q.values(pop, label, ids, trait="y")

    par = _gen(pop, G - 1)
    A, y = val("g", par), val("y", par)
    V_A, V_Y = float(np.var(A)), float(np.var(y))
    b = _cov(A, y) / V_Y
    mc = B.mate_correlations(pop, "y", generation=G)
    rho_y, rho_g = mc.rho_y, mc.rho_g
    h2 = V_A / V_Y
    out.update(own_rho_y=rho_y, own_rho_g=rho_g, own_h2=h2, own_corr2=_cov(A, y) ** 2 / (V_A * V_Y))
    out["own_ratio_measured_inputs"] = (V_A * rho_y ** 2 / rho_g) / row["cov"]
    out["own_ratio_consistent"] = (V_A * rho_y ** 2 / (rho_y * h2)) / row["cov"]
    out["rho_g_minus_rho_y_h2"] = rho_g - rho_y * h2
    # exact decomposition over union rows (pairs as in mate_correlations)
    rows = np.flatnonzero(np.asarray(pop.unions.generation) == G)
    mo, fa = np.asarray(pop.unions.mother)[rows], np.asarray(pop.unions.father)[rows]
    mean_A, mean_y = A.mean(), y.mean()
    Am, Af = val("g", mo) - mean_A, val("g", fa) - mean_A
    ym, yf = val("y", mo) - mean_y, val("y", fa) - mean_y
    um, uf = Am - b * ym, Af - b * yf
    cov_g = _cov(Am, Af)
    out.update(cov_g=cov_g, term_b2=b * b * _cov(ym, yf), term_cross=b * (_cov(ym, uf) + _cov(um, yf)),
               term_uu=_cov(um, uf))
    # generations: how far V_A and h2 move between the mates and the cohort
    coh = np.concatenate([par, _gen(pop, G)])
    out.update(cohort_VA_over_own_VA=float(np.var(val("g", coh))) / V_A,
               cohort_h2_over_own_h2=(float(np.var(val("g", coh)))
                                      / float(np.var(val("y", coh)))) / h2)
    prev = B.mate_correlations(pop, "y", generation=G - 1)
    out["prev_rho_g"] = prev.rho_g
    return out


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 4, "full": 100})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    checks, extra = [], {}
    for si, (label, uk) in enumerate((("monogamous", False), ("UK presets", True))):
        reps = [one_replicate(uk, size, args.seed + 1000 * si + k) for k in range(args.reps)]
        get = lambda k: [r[k] for r in reps]   # noqa: E731
        t = f"{label}: mate covariance, predicted / measured"
        m, se = mean_se(get("pooled_ratio"))
        frac = float(np.mean(np.array(get("pooled_ratio")) < 1))
        checks.append(Check(t, "inputs pooled over the cohort (the earlier default)", 1.0, m, se,
                            kind="info", note=f"{frac:.0%} of replicates below 1"))
        sd = float(np.std(get("pooled_ratio"), ddof=1))
        checks.append(Check(t, "replicate SD of that ratio", 0.0, sd, float("nan"), kind="info"))
        m, se = mean_se(get("default_ratio"))
        checks.append(Check(t, "default relative_covariance (mates' own generation)", 1.0, m, se,
                            note=f"{float(np.mean(np.array(get('default_ratio')) < 1)):.0%} of replicates below 1"))
        d = np.array(get("default_ratio")) - np.array(get("own_ratio_measured_inputs"))
        checks.append(Check(t, "default - inputs computed here from the mates' generation", 0.0,
                            float(np.max(np.abs(d))), float("nan"), atol=1e-9))
        m, se = mean_se(get("own_ratio_consistent"))
        checks.append(Check(t, "own generation, rho_g := rho_y h2", 1.0, m, se, atol=0.01,
                            note="1 by algebra, up to the mates' variances vs the generation's"))
        c = np.corrcoef(get("pooled_ratio"), np.array(get("default_rho_g")))[0, 1]
        checks.append(Check(t, "corr(ratio, pooled rho_g) across replicates", 0.0, float(c),
                            float("nan"), kind="info"))
        t = f"{label}: is rho_g above rho_y h2 for rank-matched mates? (mates' generation)"
        m, se = mean_se(get("rho_g_minus_rho_y_h2"))
        checks.append(Check(t, "rho_g - rho_y h2", 0.0, m, se,
                            note=f"replicate SD {np.std(get('rho_g_minus_rho_y_h2'), ddof=1):.4f}"))
        for k, name in (("term_cross", "b [Cov(y_m,u_f) + Cov(u_m,y_f)]"),
                        ("term_uu", "Cov(u_m, u_f)")):
            m, se = mean_se(get(k))
            checks.append(Check(t, f"{name} (share of Cov(A_m,A_f): "
                                   f"{np.mean(get(k)) / np.mean(get('cov_g')):+.3f})", 0.0, m, se))
        t = f"{label}: how much the inputs move between generations"
        for k, name in (("cohort_VA_over_own_VA", "V_A(cohort) / V_A(mates)"),
                        ("cohort_h2_over_own_h2", "h2(cohort) / h2(mates)")):
            m, se = mean_se(get(k))
            checks.append(Check(t, name, 1.0, m, se, kind="info"))
        d = np.array(get("default_rho_g")) - np.array(get("own_rho_g"))
        m, se = mean_se(d)
        checks.append(Check(t, "pooled rho_g - mates' own rho_g", 0.0, m, se, kind="info",
                            note="pooling adds the previous generation's matings"))
        extra[label] = reps
    header = (f"{args.reps} replicates of {size['generations']} generations, {size['n']} "
              f"individuals per generation, unlinked genome of {size['m']} sites, h2_0 = 0.5, "
              "requested r = 0.5.")
    finish("mate_covariance", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
