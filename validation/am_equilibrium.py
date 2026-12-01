"""Assortative mating to equilibrium against `theory.am`: trajectory and fixed point.

Simulated: primary phenotypic assortative mating on ``y = A + E`` (``Additive`` on every site,
genic calibration, plus ``Noise``) on an unlinked genome (the theory's setting), monogamous
rank-matching pairs with ``Offspring.equal``, from founders in Hardy-Weinberg and linkage
equilibrium; four configurations, ``h2_0`` in {0.3, 0.6} x requested mate correlation ``r`` in
{0.3, 0.6}.

Theory (`theory.am`): the infinitesimal recursion ``V_A[t+1] = (V_A[t](1 + rho_g[t]) + V_A0)/2``
with ``rho_g[t] = rho_y h2[t]`` (`am_trajectory`, run at the mean realized ``rho_y``), and the
equilibrium equations evaluated at measured inputs as in `cohort.measure.compare_to_theory`:
``eq:rhog-eq`` from the measured ``rho_y`` and ``h2_0``; ``eq:VA-eq``, ``eq:hsq-eq``,
``eq:g-seg-var`` from the measured ``rho_g``; the exact forms from the measured drag
``sum beta^2 a_kk`` with ``V_A0`` the genic variance.

Measured: per replicate, the covariance-free moments of every generation
(`compare_trajectory`) and, for the equilibrium, `am_quantities` averaged over the last
``LAST`` generations. Each row's SE is the replicate SD of (measured - predicted) / sqrt(R).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, paired, parse_args, set_threads

SIZES = {"toy": dict(n=1000, m=200, generations=6, last=2),
         "full": dict(n=20000, m=2000, generations=25, last=5)}
CONFIGS = [(0.3, 0.3), (0.3, 0.6), (0.6, 0.3), (0.6, 0.6)]   # (h2_0, r)


def build(h2_0, r, n, m, seed):
    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=h2_0), psg.Noise(var=1.0 - h2_0))
    return psg.Population(genome=psg.GenomeMap.unlinked_sites(m),
                          founders=psg.founders.Independent(n=n), traits=arch,
                          mating=psg.Mating(assortment=psg.Assortment(on="y", r=r)), seed=seed)


def one_replicate(h2_0, r, size, seed):
    from popstatgensim import theory
    from popstatgensim.cohort import measure as M
    from popstatgensim.quantities import bundles as B

    pop = build(h2_0, r, size["n"], size["m"], seed)
    base = B.am_quantities(pop, "y", drift=False)
    G, last = size["generations"], size["last"]
    acc = {k: [] for k in ("V_A", "h2_cov_free", "rho_y", "rho_g", "var_seg", "sum_beta2_a")}
    for g in range(1, G + 1):
        pop.run(1)
        if g > G - last:
            q = B.am_quantities(pop, "y", drift=False)
            for k in acc:
                acc[k].append(getattr(q, k))
    traj = M.compare_trajectory(pop, "y")
    a = {k: float(np.mean(v)) for k, v in acc.items()}
    rg = a["rho_g"]
    eq = {
        "eq:rhog-eq  rho_g": (theory.predict_rho_g_eq(a["rho_y"], base.h2_cov_free), rg),
        "eq:VA-eq  V_A": (theory.predict_VA_eq(base.V_A, rg), a["V_A"]),
        "eq:VA-eq-exact  V_A": (theory.predict_VA_eq_exact(base.genic_V_A, a["sum_beta2_a"], rg),
                                a["V_A"]),
        "eq:hsq-eq  h2": (theory.predict_h2_eq(base.h2_cov_free, rg), a["h2_cov_free"]),
        "eq:g-seg-var  var_seg": (theory.predict_seg_var(a["V_A"], rg), a["var_seg"]),
        "eq:g-seg-var-exact  var_seg": (theory.predict_seg_var_exact(base.genic_V_A,
                                                                    a["sum_beta2_a"]),
                                        a["var_seg"]),
    }
    # V_A relative to the base: the headline inflation factor 1 / (1 - rho_g)
    eq["V_A / V_A0 (inflation)"] = (1.0 / (1.0 - rg), a["V_A"] / base.V_A)
    return traj, eq, {"rho_y": a["rho_y"], "M_e": base.M_e, "h2_0": base.h2_cov_free}


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 6})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    checks, extra = [], {}
    G = size["generations"]
    show = sorted({1, 2, 3, 5, 10, G} & set(range(1, G + 1)))
    for ci, (h2_0, r) in enumerate(CONFIGS):
        trajs, eqs, infos = [], [], []
        for k in range(args.reps):
            tr, eq, info = one_replicate(h2_0, r, size, args.seed + 1000 * ci + k)
            trajs.append(tr), eqs.append(eq), infos.append(info)
        ry = np.mean([i["rho_y"] for i in infos])
        title = f"AM h2_0={h2_0}, r={r} (realized rho_y={ry:.3f}): trajectory"
        # trajectory rows
        for col, pc, gens in (("VA", "VA_pred", show), ("h2", "h2_pred", [G]),
                              ("rho_g", "rho_g_pred", [g for g in (0, 1, G - 1)])):
            for g in gens:
                p, m, se = paired([t.rows[g][pc] for t in trajs], [t.rows[g][col] for t in trajs])
                checks.append(Check(title, f"{col}[t={g}]" + (" (units of V_Y0)" if col == "VA" else ""),
                                    p, m, se, atol=0.002))
        zs = []
        for g in range(1, G + 1):
            p, m, se = paired([t.rows[g]["VA_pred"] for t in trajs], [t.rows[g]["VA"] for t in trajs])
            zs.append((m - p) / se if se > 0 else 0.0)
        checks.append(Check(title, "max |z| of VA over all generations", 0.0,
                            float(np.max(np.abs(zs))), float("nan"), kind="info",
                            note=f"{G} generations; |z| > 4 would flag a generation"))
        title = f"AM h2_0={h2_0}, r={r}: equilibrium (mean of last {size['last']} generations)"
        for name in eqs[0]:
            p, m, se = paired([e[name][0] for e in eqs], [e[name][1] for e in eqs])
            checks.append(Check(title, name, p, m, se, atol=0.001 if "rho" in name else 0.0))
        extra[f"h2_{h2_0}_r_{r}"] = {"trajectories": [t.to_dict() for t in trajs], "info": infos}
    header = (f"Unlinked genome of {size['m']} sites, {size['n']} individuals per generation, "
              f"{G} generations, {args.reps} replicates per configuration. Predictions at "
              "measured inputs; SE = replicate SD of (measured - predicted) / sqrt(reps).")
    finish("am_equilibrium", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
