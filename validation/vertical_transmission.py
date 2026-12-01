"""Vertical transmission: build-up across generations against the linear recursion of its
structural equation.

Simulated: ``y = A + VT + E`` with ``A = Additive(var=0.5)``, ``E = Noise(var=0.5)`` and
``VT = Transmission(source="y", coef=b)``, under random mating (monogamous, two children per
couple), from founders (who have ``VT = 0``). Two configurations: transmission from the parents'
mean phenotype (``b = 0.6``) and from the mother only (``b = 0.4``, ``relation="mother"``).

Theory. With ``V_t = Var(y_t)`` and ``C_t = Cov(A_t, y_t)``, random mating (mates
independent) and Mendelian segregation give, for the parents' mean,

    VT_{t+1} = b (y_m + y_f) / 2,  Var(VT_{t+1}) = b^2 V_t / 2,  Cov(A_{t+1}, VT_{t+1}) = b C_t / 2
    C_{t+1} = V_A + b C_t / 2
    V_{t+1} = V_A + V_E + b^2 V_t / 2 + b C_t
    Cov(y_o, y_mother) = (C_t + b V_t) / 2

and, for the mother only, ``Var(VT) = b^2 V_t``, ``Cov(A, VT) = b C_t / 2``,
``V_{t+1} = V_A + V_E + b^2 V_t + b C_t``, ``Cov(y_o, y_mother) = C_t / 2 + b V_t``; with
``C_0 = V_A``, ``V_0 = V_A + V_E``. The recursion is run with each generation's measured
``V_A = Var(g)`` and ``V_E = Var(E)`` (constant in expectation under random mating, but the
founders' realized ``V_A`` carries chance LD between causal sites that free recombination
halves every generation), while ``V_t`` and ``C_t`` are propagated by the recursion alone. Fixed points:
``C* = V_A / (1 - b/2)`` and ``V* = (V_A + V_E + b C*) / (1 - b^2/2)`` (parents' mean).

Measured: per generation, ``Var(y)``, ``Var(VT)``, ``Cov(g, y)`` and the mother-offspring
covariance; SE = replicate SD of (measured - predicted) / sqrt(R).
"""

from __future__ import annotations

import time

import numpy as np

from _common import Check, finish, paired, parse_args, set_threads

SIZES = {"toy": dict(n=2000, m=500, generations=4), "full": dict(n=20000, m=2000, generations=8)}
CONFIGS = [("parents' mean, b=0.6", "parents", 0.6), ("mother only, b=0.4", "mother", 0.4)]


def recursion(VA, VE, b, relation, G):
    """The recursion with per-generation ``VA[t]``, ``VE[t]`` (sequences of length G + 1)."""
    f = 0.5 if relation == "parents" else 1.0          # Var of the transmitted parental value
    V, C = [VA[0] + VE[0]], [VA[0]]
    vt, cav, po = [0.0], [0.0], [np.nan]
    for t in range(1, G + 1):
        Vt, Ct = V[-1], C[-1]
        vt.append(b * b * f * Vt)
        cav.append(b * Ct / 2)
        po.append(Ct / 2 + b * Vt * (0.5 if relation == "parents" else 1.0))
        C.append(VA[t] + b * Ct / 2)
        V.append(VA[t] + VE[t] + b * b * f * Vt + b * Ct)
    return {"V_y": V, "C_Ay": C, "V_VT": vt, "C_A_VT": cav, "cov_mo": po}


def _gen(pop, g):
    return np.asarray(pop.cohort(g).idx)


def one_replicate(relation, b, size, seed):
    import popstatgensim as psg
    from popstatgensim import quantities as Q
    from popstatgensim.quantities import bundles as B

    arch = psg.Architecture()
    arch.trait("y", psg.Additive(var=0.5), psg.Transmission(source="y", coef=b, relation=relation),
               psg.Noise(var=0.5))
    pop = psg.Population(genome=psg.GenomeMap.unlinked_sites(size["m"]),
                         founders=psg.founders.Independent(n=size["n"]), traits=arch, seed=seed)
    pop.run(size["generations"])
    def val(label, ids):
        return Q.values(pop, label, ids, trait="y")

    vt_name = "transmission" if relation == "parents" else "transmission_mother"
    meas = {k: [] for k in ("V_y", "C_Ay", "V_VT", "C_A_VT", "cov_mo")}
    VA, VE = [], []
    for g in range(pop.n_generations):
        idx = _gen(pop, g)
        A, y, vt = val("g", idx), val("y", idx), val(vt_name, idx)
        meas["V_y"].append(float(np.var(y)))
        meas["C_Ay"].append(float(np.cov(A, y, ddof=0)[0, 1]))
        meas["V_VT"].append(float(np.var(vt)))
        meas["C_A_VT"].append(float(np.cov(A, vt, ddof=0)[0, 1]))
        if g == 0:
            meas["cov_mo"].append(np.nan)
        else:
            mo = np.asarray(pop.individuals.mother)[idx]
            meas["cov_mo"].append(float(np.cov(y, val("y", mo), ddof=0)[0, 1]))
        VA.append(float(np.var(A)))
        VE.append(float(np.var(val("noise", idx))))
    pred = recursion(VA, VE, b, relation, size["generations"])
    return meas, pred


def main():
    args = parse_args(__doc__.split("\n")[0], {"toy": 2, "full": 8})
    set_threads(args.threads)
    t0 = time.time()
    size = SIZES[args.size]
    G = size["generations"]
    checks, extra = [], {}
    names = {"V_y": "Var(y)", "C_Ay": "Cov(A, y)", "V_VT": "Var(VT)", "C_A_VT": "Cov(A, VT)",
             "cov_mo": "Cov(y, y_mother)"}
    for ci, (label, relation, b) in enumerate(CONFIGS):
        reps = [one_replicate(relation, b, size, args.seed + 100 * ci + k) for k in range(args.reps)]
        t = f"{label}: per-generation moments vs the recursion"
        for key, name in names.items():
            for g in sorted({1, 2, 3, G}):
                p, m, se = paired([r[1][key][g] for r in reps], [r[0][key][g] for r in reps])
                checks.append(Check(t, f"{name} [t={g}]", p, m, se, atol=0.003))
        extra[label] = [{"measured": r[0], "predicted": r[1]} for r in reps]
        if relation == "parents":
            VA = np.mean([r[1]["C_Ay"][-1] - b * r[1]["C_Ay"][-2] / 2 for r in reps])
            VE = np.mean([r[0]["V_y"][0] for r in reps]) - np.mean([r[1]["C_Ay"][0] for r in reps])
            Cs = VA / (1 - b / 2)
            Vs = (VA + VE + b * Cs) / (1 - b * b / 2)
            p, m, se = paired([Vs] * len(reps), [r[0]["V_y"][G] for r in reps])
            checks.append(Check(f"{label}: fixed point", f"Var(y) at t={G} vs V* = {Vs:.4f}", Vs, m, se,
                                kind="info", note="the recursion converges geometrically"))
    header = (f"Unlinked genome of {size['m']} sites, {size['n']} individuals per generation, {G} "
              f"generations of random mating, {args.reps} replicates.")
    finish("vertical_transmission", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
