"""Dispersal refit, F4: fit the early epoch's long-move share ``long_e`` to the real place ratios.

Input is ``summarize.py``'s output (hap-IBD-equivalent ratios of fast-path points). For one run-in
length R (with t_switch 3 and scale 25.4 km), each grouping g (center, square) and band b, the
ratio is smooth in ``u = log(long_e)``. It is interpolated with a quadratic in u through the
seed-1 scan points. The fit minimizes

    sum_{g, b in fit bands} (f_gb(u) - real_gb)^2 / (s2_sim_gb + s2_real_gb)

over u, where ``s2_sim`` is the seed-to-seed variance of the replicates (F3 seeds at one point,
falling back to the Poisson SE when there are fewer than 2 seeds) and ``s2_real`` the real
jackknife SE squared. The SE of ``log(long_e)`` comes from a parametric bootstrap: the scan points
and the real targets are redrawn with those variances and the fit is repeated; with more than one fit target the SE is also given inflated by
sqrt(chi2 / dof) when the targets disagree beyond their noise. Every band's
fitted ratio (with bootstrap SE) is saved, the fit bands and the checks alike, and the effects of
t_switch and scale_e from F3 are listed as differences at the shared point.

Run: ``python fit_f4.py --summary FILE --runin 30 [--fit-bands 6-10] [--out FILE]``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = ("2-4", "4-6", "6-10", "10+")
GROUPS = {"center": "ukcenter", "square": "ukbirth"}
BASE = {"t_switch": 3, "scale_e": 25.4}


def is_base(p):
    return p["t_switch"] == BASE["t_switch"] and abs(p["scale_e"] - BASE["scale_e"]) < 1e-9


def curve_fit(u, y):
    """Quadratic in u (linear when only 2 distinct points)."""
    deg = 2 if len(set(np.round(u, 9))) >= 3 else 1
    return np.polyfit(u, y, deg)


def fit_u(coef, real, var, keys, lo, hi):
    grid = np.linspace(lo, hi, 4001)
    sse = sum((np.polyval(coef[k], grid) - real[k]) ** 2 / var[k] for k in keys)
    i = int(np.argmin(sse))
    return grid[i], float(sse[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="/n/scratch/users/n/nur479/dispersal_refit/summary.json")
    ap.add_argument("--targets", default=os.path.join(HERE, "real_targets.json"))
    ap.add_argument("--runin", type=int, required=True)
    ap.add_argument("--fit-bands", nargs="+", default=["6-10"])
    ap.add_argument("--groups", nargs="+", default=["center", "square"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = json.load(open(a.summary))
    real_all = json.load(open(a.targets))["bands"]
    pts = [p for p in S["points"] if p["runin"] == a.runin]
    scan = sorted((p for p in pts if is_base(p) and p["seed"] == 1), key=lambda p: p["long_e"])
    if len(scan) < 2:
        raise SystemExit(f"R={a.runin}: fewer than 2 scan points")
    u = np.log([p["long_e"] for p in scan])
    keys = [(g, b) for g in GROUPS for b in BANDS]
    y = {k: np.array([p["converted"][k[0]][k[1]]["hapibd_equiv"] for p in scan]) for k in keys}
    pois = {k: np.array([p["converted"][k[0]][k[1]]["se"] for p in scan]) for k in keys}

    # seed-to-seed variance at the replicated point(s)
    reps = {}
    for p in pts:
        if is_base(p):
            reps.setdefault(p["long_e"], []).append(p)
    rep_pt = max(reps, key=lambda l: len(reps[l]))
    s2_sim, sim_src = {}, {}
    for k in keys:
        v = [p["converted"][k[0]][k[1]]["hapibd_equiv"] for p in reps[rep_pt]]
        if len(v) >= 2:
            s2_sim[k], sim_src[k] = float(np.var(v, ddof=1)), f"{len(v)} seeds at long_e {rep_pt:g}"
        else:
            s2_sim[k], sim_src[k] = float(np.mean(pois[k] ** 2)), "Poisson"
    real, s2_real = {}, {}
    for g, b in keys:
        if b in real_all[GROUPS[g]]:
            real[(g, b)] = real_all[GROUPS[g]][b]["ratio"]
            s2_real[(g, b)] = real_all[GROUPS[g]][b]["ratio_se"] ** 2
    fit_keys = [(g, b) for g in a.groups for b in a.fit_bands]
    var = {k: s2_sim[k] + s2_real[k] for k in fit_keys}
    lo, hi = u.min() - 0.5, u.max() + 0.5     # a little extrapolation, flagged below

    coef = {k: curve_fit(u, y[k]) for k in keys}
    u_hat, sse = fit_u(coef, real, var, fit_keys, lo, hi)
    rng = np.random.default_rng(a.seed)
    boot_u, boot_f = [], {k: [] for k in keys}
    sd_pt = {k: np.sqrt(np.maximum(s2_sim[k], pois[k] ** 2)) for k in keys}
    for _ in range(a.boot):
        cb = {k: curve_fit(u, y[k] + rng.normal(0, sd_pt[k])) for k in keys}
        rb = {k: real[k] + rng.normal(0, np.sqrt(s2_real[k])) for k in fit_keys}
        ub, _ = fit_u(cb, rb, var, fit_keys, lo, hi)
        boot_u.append(ub)
        for k in keys:
            boot_f[k].append(np.polyval(cb[k], ub))
    boot_u = np.array(boot_u)

    fitted = {}
    for g, b in keys:
        k = (g, b)
        fitted.setdefault(g, {})[b] = {
            "fitted": float(np.polyval(coef[k], u_hat)), "se": float(np.std(boot_f[k], ddof=1)),
            "real": real.get(k), "real_se": None if k not in s2_real else float(np.sqrt(s2_real[k])),
            "in_fit": k in fit_keys, "sim_var_source": sim_src[k]}
    # F3 effects at the replicated point: difference from the seed-1 base point there
    base_pt = next((p for p in scan if p["long_e"] == rep_pt), None)
    effects = []
    for p in pts:
        if is_base(p) or base_pt is None or p["long_e"] != rep_pt:
            continue
        effects.append({"t_switch": p["t_switch"], "scale_e": p["scale_e"], "seed": p["seed"],
                        "delta": {g: {b: p["converted"][g][b]["hapibd_equiv"] -
                                      base_pt["converted"][g][b]["hapibd_equiv"] for b in BANDS}
                                  for g in GROUPS}})
    res = {"runin": a.runin, "base": BASE, "fit_bands": a.fit_bands, "groups": a.groups,
           "scan_long_e": [p["long_e"] for p in scan],
           "long_e": float(np.exp(u_hat)), "log_long_e": float(u_hat),
           "log_long_e_se": float(np.std(boot_u, ddof=1)),
           "long_e_ci95": [float(np.exp(np.quantile(boot_u, 0.025))),
                           float(np.exp(np.quantile(boot_u, 0.975)))],
           "extrapolated": bool(u_hat < u.min() or u_hat > u.max()),
           "chi2": sse, "dof": len(fit_keys) - 1,
           # center and square can disagree beyond their noise: inflate by sqrt(chi2 / dof)
           "log_long_e_se_inflated": float(np.std(boot_u, ddof=1) *
                                           np.sqrt(max(1.0, sse / max(1, len(fit_keys) - 1)))), "fitted": fitted, "f3_effects": effects,
           "interp_coef": {f"{g}|{b}": coef[(g, b)].tolist() for g, b in keys},
           "boot": a.boot}
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    print(f"R={a.runin} fit {a.groups} x {a.fit_bands}: long_e {res['long_e']:.4f} "
          f"(95% {res['long_e_ci95'][0]:.4f}-{res['long_e_ci95'][1]:.4f}; SE log {res['log_long_e_se']:.3f},"
          f" inflated {res['log_long_e_se_inflated']:.3f})"
          f" chi2 {sse:.2f} on {res['dof']} dof" + (" EXTRAPOLATED" if res["extrapolated"] else ""))
    for g in GROUPS:
        print(f"  {g}: " + "; ".join(
            f"{b} {v['fitted']:.3f}±{v['se']:.3f} (real {v['real']:.3f})" if v["real"] else
            f"{b} {v['fitted']:.3f}±{v['se']:.3f}" for b, v in fitted[g].items()))
    for e in effects:
        print(f"  F3 t={e['t_switch']} s={e['scale_e']:g} seed={e['seed']}: " + "; ".join(
            f"{g} " + " ".join(f"{b}:{d:+.3f}" for b, d in e["delta"][g].items()) for g in GROUPS))


if __name__ == "__main__":
    main()
