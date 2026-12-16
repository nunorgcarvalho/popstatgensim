"""Deep-time stage 2, step A (D-0169): fit the effective-size curve analytically.

One curve N_e(t), t generations before today, serves both time scales (``founders.histories``,
``handoff="curve"``). Here it is fitted to UK Biobank's IBD per pair by length through the
expected true IBD (Palamara-style, from the pair-coalescence density; stage 1b's
``pair_density`` / ``ibd_counts``), mapped to hap-IBD calls with stage 1b's measured caller
factors (calls / expected true, UK-fitted history: 1.81 at 2-4 cM, 1.20 at 4-6, 1.13 at 6-10).
Step B checks the candidates through hap-IBD itself, with the spectrum and LD.

The curve: flat at ``N_a`` from today to ``t_a``, log-linear to ``N_b`` at ``t_b``, to ``N_c`` at
``t_c``, then to Tennessen et al.'s 9,279 at 204.6 generations (and their sizes above). The
cohort's last generations (the tail at ``n / yield``) are a cohort-layer change; their effect on
these bands is reported for cohorts of 5,000, 20,000 and 500,000.

Run: ``python validation/deep_time/stage2/analytic.py --out DIR`` (minutes, one core).
Writes ``DIR/analytic.json``: every candidate's parameters, predicted calls, residuals and the
depth profile of each band. Aggregates only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "stage1b"))
from histories import ibd_by_depth, ibd_counts  # noqa: E402

import msprime  # noqa: E402

from popstatgensim.founders import histories as H  # noqa: E402

BANDS = [(2.0, 4.0), (4.0, 6.0), (6.0, 10.0)]
#: UK Biobank hap-IBD calls per pair per 1000 cM (stage 1b section 3): chr12 at 2 cM for 2-4,
#: the genome at 4 cM for 4-6 and 6-10
REAL_CALLS = np.array([0.287, 0.0098, 0.0036])
#: calls / expected true for the UK-fitted history (stage 1b fit table), and the spread over
#: the histories measured there (2T12 re-anchored: 2.26, 1.17, 1.13)
CALLER = np.array([0.280 / 0.155, 0.0104 / 0.0087, 0.0035 / 0.0031])
CALLER_ALT = np.array([0.190 / 0.084, 0.0077 / 0.0066, 0.0035 / 0.0031])
HANDOFF_RATIO = 0.82
YIELD = 0.0272
#: time grid of the pair-coalescence density: every generation to 300, then every 5 to 1,500
#: (segments of 2 cM and more from deeper are negligible: mean length 100 / (2 t) cM)
T_GRID = np.concatenate([np.arange(0.0, 300.0), np.arange(300.0, 1500.0 + 1, 5.0)])
DEPTH_EDGES = [0, 5, 10, 20, 30, 50, 80, 120, 204.6, 3000]


def knots_of(p):
    """Knots [(t, N)] of parameters ``p`` = dict(N_a, t_a, N_b, t_b, N_c, t_c)."""
    k = [(0.0, p["N_a"]), (p["t_a"], p["N_a"]), (p["t_b"], p["N_b"])]
    if p.get("t_c") is not None:
        k.append((p["t_c"], p["N_c"]))
    k.append((H._T_EUR_GROWTH, H._N_EUR_GROWTH))
    return k


def curve_graph_with_tail(knots, tail_ne=None, tail=5.0):
    """The curve's demes graph; with ``tail_ne``, the last ``tail`` generations at that size
    (the cohort layer) and the curve from ``tail`` on."""
    g = H.curve_graph(knots)
    if tail_ne is None:
        return g
    h = H.History(name="x", deme="UK", graph=g, mutation_rate=1.0, status="", fitted_runin=0.0,
                  max_runin=0.0, description="", source="", handoff="curve")
    eps = []
    for e in g["demes"][0]["epochs"]:
        if e["end_time"] >= tail:
            eps.append(e)
        elif not eps or eps[-1]["end_time"] > tail:
            eps.append({**e, "end_time": float(tail), "end_size": h.size_at(tail)})
            break
    eps.append({"end_time": 0.0, "start_size": float(tail_ne)})
    return {**g, "demes": [{**g["demes"][0], "epochs": eps}]}


def demography(knots, tail_ne=None, tail=5.0):
    """msprime.Demography (present-day time) of the curve, optionally with the cohort's tail."""
    import demes

    return msprime.Demography.from_demes(
        demes.Builder.fromdict(curve_graph_with_tail(knots, tail_ne, tail)).resolve())


def predict(knots, tail_ne=None):
    dem = demography(knots, tail_ne)
    t = T_GRID
    rates, P = dem.debug().coalescence_rate_trajectory(t, lineages={"UK": 2})
    f = rates * P
    true = np.array(ibd_counts(t, f, BANDS))
    depth = {f"{lo:g}-{hi:g}": ibd_by_depth(t, f, lo, hi, DEPTH_EDGES) for lo, hi in BANDS}
    return true, depth


def loss(calls):
    return float(np.sum(np.log(calls / REAL_CALLS) ** 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="F1,F2,F3,F2pt",
                    help="F*: free sizes; M*: sizes constrained not to rise going back in time")
    ap.add_argument("--tag", default="analytic")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    out = {"real_calls": REAL_CALLS.tolist(), "caller": CALLER.tolist(),
           "caller_alt": CALLER_ALT.tolist(), "bands": BANDS, "depth_edges": DEPTH_EDGES,
           "families": {}}
    # baseline: uk_fitted@1 with a 50-generation run-in at a 20,000 cohort (Ne 600,000)
    ne20k = HANDOFF_RATIO * 20_000 / YIELD
    base = [(0.0, ne20k), (50.0, ne20k), (60.0, 115_000.0), (H._T_EUR_GROWTH, H._N_EUR_GROWTH)]
    tr, dp = predict(base)
    out["baseline_uk_fitted_1"] = {"knots": base, "true": tr.tolist(),
                                   "calls": (tr * CALLER).tolist(), "loss": loss(tr * CALLER),
                                   "depth": dp}
    # knot families: (t_a, t_b, t_c); sizes fitted by Nelder-Mead on log sizes, three starts
    from scipy.optimize import minimize

    families = {"F1": (10.0, 30.0, 80.0), "F2": (15.0, 40.0, 100.0), "F3": (5.0, 25.0, 60.0),
                "F2pt": (10.0, 50.0, None), "F4": (20.0, 60.0, 120.0),
                "M1": (10.0, 30.0, 80.0), "M2": (15.0, 40.0, 100.0), "M4": (20.0, 60.0, 120.0)}
    for name in a.families.split(","):
        ta, tb, tc = families[name]
        mono = name.startswith("M")
        keys = ["N_a", "N_b"] + (["N_c"] if tc is not None else [])

        base_p = {"N_a": 5e5, "t_a": ta, "N_b": 2e5, "t_b": tb, "N_c": 8e4 if tc else None,
                  "t_c": tc}

        def to_sizes(x):
            """Sizes from optimizer coordinates: log sizes, or (monotone) the log of the most
            recent size and softplus log-drops going back in time."""
            if not mono:
                return {k: float(np.exp(v)) for k, v in zip(keys, x)}
            out, cur = {}, float(x[0])
            out[keys[0]] = math.exp(cur)
            for k, v in zip(keys[1:], x[1:]):
                cur -= float(np.logaddexp(0.0, v))
                out[k] = math.exp(cur)
            return out

        def from_sizes(sz):
            if not mono:
                return [math.log(sz[k]) for k in keys]
            x = [math.log(sz[keys[0]])]
            for k0, k1 in zip(keys, keys[1:]):
                d = max(math.log(sz[k0] / sz[k1]), 1e-3)
                x.append(math.log(math.expm1(d)))
            return x

        def f(x, base_p=base_p):
            p = dict(base_p, **to_sizes(x))
            tr, _ = predict(knots_of(p))
            return loss(tr * CALLER)

        starts = [from_sizes({k: base_p[k] for k in keys}),
                  from_sizes(dict(zip(keys, (6e5, 3e5, 1e5)))),
                  from_sizes(dict(zip(keys, (8e5, 1.5e5, 4e4))))]
        tried = []
        for x0 in starts:
            r_ = minimize(f, x0, method="Nelder-Mead", options={"xatol": 2e-3, "fatol": 1e-6,
                                                                 "maxiter": 300})
            tried.append({"loss": float(r_.fun), **to_sizes(r_.x)})
            if not tried[:-1] or r_.fun < res.fun:
                res = r_
        best = dict(base_p, **to_sizes(res.x))
        tr, dp = predict(knots_of(best))
        tails = {}
        for nc in (5_000, 20_000, 500_000):
            tt, _ = predict(knots_of(best), tail_ne=HANDOFF_RATIO * nc / YIELD)
            tails[str(nc)] = {"true": tt.tolist(), "calls": (tt * CALLER).tolist()}
        # sensitivity: the alternative caller factors
        def f_alt(x, base_p=best):
            p = dict(base_p, **to_sizes(x))
            tr_, _ = predict(knots_of(p))
            return loss(tr_ * CALLER_ALT)

        ra = minimize(f_alt, res.x, method="Nelder-Mead", options={"xatol": 1e-3,
                                                                   "fatol": 1e-6, "maxiter": 400})
        alt = dict(best, **to_sizes(ra.x))
        # profile: how far each size can move before the loss rises by 0.01 (about a 6%
        # misfit in one band), a crude uncertainty
        prof = {}
        for i, k in enumerate(keys):
            lo = hi = None
            for s in np.exp(np.linspace(0, math.log(3), 40))[1:]:
                for sign in (-1, 1):
                    q = dict(best)
                    q[k] = best[k] * s ** sign
                    if loss(predict(knots_of(q))[0] * CALLER) - res.fun > 0.01:
                        if sign < 0 and lo is None:
                            lo = best[k] / s
                        if sign > 0 and hi is None:
                            hi = best[k] * s
                if lo is not None and hi is not None:
                    break
            prof[k] = [lo, hi]
        out["families"][name] = {
            "times": [ta, tb, tc], "monotone": mono, "best": best, "knots": knots_of(best), "loss": float(res.fun),
            "true": tr.tolist(), "calls": (tr * CALLER).tolist(),
            "calls_over_real": (tr * CALLER / REAL_CALLS).tolist(), "depth": dp,
            "tail_effect": tails, "fit_with_alt_caller": alt, "range_loss_plus_0.01": prof,
            "starts": tried,
            "ne_at": {str(t): float(np.exp(np.interp(t, [k_[0] for k_ in knots_of(best)],
                                                     [math.log(k_[1]) for k_ in knots_of(best)])))
                      for t in (0, 10, 20, 30, 50, 60, 80, 100, 150)},
        }
        print(name, f"loss {res.fun:.4g}", {k: round(best[k]) for k in keys},
              "calls/real", np.round(tr * CALLER / REAL_CALLS, 3), flush=True)
    out["seconds"] = time.time() - t0
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
