"""The 1955 generation's own family-size curve (2026-12-18, user option A): PROVISIONAL.

The factor of the yearly birth chance by the number of earlier offspring is a two-parameter curve
(`profiles.mating_fit.shapes`: ``parity_drop`` or ``parity_rise_fall``). The baseline's curve is
fitted at constant size (`spacing_factor.py`, fits ``drop`` and ``rise_fall``). Here the women of
the 1955 generation (adults' generation ``curve_1955.generation``, 7) get their own two curve
parameters as a per-generation override, with the UK size tail's new last step
(``uk.last_step = curve_1955.last_step``, 1.013 = k_ONS / 2, D-0231), and their ever-mating share
set by the delivered fit's rule (way (b): a logit shift of the never-mated propensity peak such
that the generation's solved fertility level equals the mean of the adults' generations before
the tail, ``ref_generations``).

The three numbers (two curve parameters, the ever-mating shift) are fitted by least squares on
one seed (common random numbers) to: the generation's childless share against ONS
(`run.ONS_CHILDLESS`, weighted by the women's birth years as the childlessness reading), its
shares with 1 / 2 / 3 / 4+ offspring against the ONS completed distribution
(`run.ONS_COMPLETED_DISTRIBUTION`, nearest printed year), both among the women born in the
ONS years, and the rule (log of the solved fertility level over the reference, tolerance
``rule_tolerance``). A second fit holds the curve at the baseline's and fits the shift alone to
the rule (the reference: what the new step and the rule give without a curve of the
generation's own). Both are read at ``verify_seeds``; the generation before (born about 1926) is
read too and must not move. Whole generations, no recruited cohort, population level only.

For comparison, an ``extra_starts`` entry with ``free_table: true`` gives the generation its own
free table instead (h1-h3, h3 times ``free_decay`` per further offspring), fitted with the shift
to the same targets and rule.

Stage ``curve_1955`` (``run.py curve_1955 --config config_capped.yaml --set
curve_1955.fit=<profile .json>``) writes ``curve_1955.json`` (every fitted value, the residuals,
the Jacobian, a linearized seed spread and the readings per seed); ``curve_1955_report`` writes
``curve_1955_report.md``.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from popstatgensim.profiles import mating_fit as MF

FIELD = "fertility_by_parity"
FREE = [f"{FIELD}.h1", f"{FIELD}.h2", f"{FIELD}.h3"]


def _free(curve) -> bool:
    """Whether ``curve`` gives the free table's factors (h1-h3) instead of the curve's two."""
    return bool(curve) and all(n in curve for n in FREE)


def _curve(C):
    """The profile's parity shape and its two coefficients (input names)."""
    from popstatgensim.profiles.mating_fit.fitted import fitted_profile

    F = fitted_profile(C["curve_1955"]["fit"])
    spec = F["parametrization"][FIELD]
    names = [f"{FIELD}.{c}" for c in spec if c not in ("shape", "length")]
    if spec["shape"] not in ("parity_drop", "parity_rise_fall") or len(names) != 2:
        raise ValueError(f"curve_1955: the profile's {FIELD} is {spec['shape']!r}, not a two-parameter curve")
    return F, spec["shape"], names


def _transforms(C, names):
    tr = {i["name"]: i.get("transform", "identity") for i in C["spacing_factor"]["inputs"]}
    return [tr.get(n, "identity") for n in names]


def _to_x(v, t):
    return float(np.log(v)) if t == "log" else float(v)


def _from_x(x, t):
    return float(np.exp(x)) if t == "log" else float(x)


def model(R, C, curve: dict | None, shift: float):
    """Arm A of the profile with adults' generation ``generation`` given the curve ``curve``
    (input name -> value; None keeps the baseline's) and the never-mated propensity peak shifted
    by ``shift`` (logit) from the baseline's."""
    from popstatgensim.profiles.mating_fit.fitted import fitted_model, overrides_from_json

    K = C["curve_1955"]
    F, _, _ = _curve(C)
    A = F["arms"]["A"]
    spec = dict(F["parametrization"])
    vals = dict(A["values"])
    if _free(curve):
        # the generation's own free table: h1-h3, then h3 times decay per further offspring
        # (``free_decay``, held: the constant-size free fit's), in place of the curve
        spec[FIELD] = {"shape": "parity", "h1": 1.0, "h2": 0.5, "h3": 0.4,
                       "decay": float(K.get("free_decay", 0.8)), "length": int(vals.get(f"{FIELD}.length", 12))}
        vals = {k: v for k, v in vals.items() if not k.startswith(FIELD + ".")}
        vals.update({f"{FIELD}.decay": spec[FIELD]["decay"], f"{FIELD}.length": spec[FIELD]["length"]})
    par = MF.Parametrization(spec)
    p = float(vals["propensity_first.peak"])
    v = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + float(shift))))
    ch = {**vals, "propensity_first.peak": v, **(curve or {})}
    fields = par.fields(ch)
    t = str(int(K["generation"]))
    ov = dict(overrides_from_json(A["overrides"]) or {})
    ov[t] = {**ov.get(t, {}), "propensity_first": fields["propensity_first"]}
    if curve:
        ov[t]["fertility_by_parity"] = fields["fertility_by_parity"]
    return fitted_model(K["fit"], arm="A").replace(overrides=ov)


def reading(R, C, pop) -> dict:
    """The generation's (and the one before's) ONS comparison, sizes and solved fertility levels."""
    import last_step as LS

    K = C["curve_1955"]
    t = int(K["generation"])
    ons = LS.ons_reading(R, pop)
    fam = R.family_reading(pop)
    nus = [e["mating"]["yearly"]["fertility_level"] for e in pop.log[1:]]
    out = {"nu": nus, "nu_ref": float(np.mean(nus[:int(K["ref_generations"])]))}
    for g in (t - 1, t):
        o, f = ons[str(g)], fam[str(g)]
        out[str(g)] = {
            "childless": f.get("childless_ons"), "ons_childless": f.get("ons_childless_target"),
            "shares": o["sim_dist_in_range"], "ons_shares": o["ons_dist"], "mean": o["sim_mean_in_range"],
            "k_ons": o["k_ons"], "coverage": o["ons_coverage"],
            "variance": f.get("var"), "birth_year_mean": f.get("birth_year_mean"),
            "age_birth_mean": f.get("age_birth_mean"), "women": f.get("women"),
            "B12_median_cap10": f.get("B12_median_cap10"), "B23_median_cap10": f.get("B23_median_cap10")}
    return out


def residuals(C, rd: dict, *, rule_only: bool = False) -> np.ndarray:
    """Childless and shares 1 / 2 / 3 / 4+ against ONS (tolerance ``share_tolerance``) and the
    rule (``rule_tolerance``); with ``rule_only`` the rule alone."""
    K = C["curve_1955"]
    g = rd[str(int(K["generation"]))]
    lr = float(np.log(rd["nu"][int(K["generation"])] / rd["nu_ref"]))
    rule = [lr / float(K["rule_tolerance"])]
    if rule_only:
        return np.array(rule)
    st = float(K["share_tolerance"])
    sh = [(g["childless"] - g["ons_childless"]) / st]
    sh += [(g["shares"][j] - g["ons_shares"][j]) / st for j in (1, 2, 3, 4)]
    return np.array(sh + rule)


def _run(R, C, curve, shift, seed):
    K = C["curve_1955"]
    C2 = json.loads(json.dumps(C))
    C2["uk"]["last_step"] = float(K["last_step"])
    t0 = time.time()
    pop = R.run_uk(C2, model(R, C2, curve, shift), float(K["scale"]), int(seed))
    rd = reading(R, C2, pop)
    rd["seconds"] = round(time.time() - t0, 1)
    return rd


def fit(R, C, label: str, res: dict, *, curve_free: bool, start: dict | None = None) -> dict:
    """Least squares on the fit seed: the two curve parameters and the shift (``curve_free``), or
    the shift alone to the rule. A start with ``free_table`` fits the free table's h1-h3 and the
    shift instead of the curve (its ``curve`` gives h1-h3)."""
    from scipy.optimize import least_squares

    K = C["curve_1955"]
    F, shp, names = _curve(C)
    base = {n: float(F["arms"]["A"]["values"][n]) for n in names}
    if (start or {}).get("free_table"):
        shp, names, base = "parity", list(FREE), {}
    trs = _transforms(C, names)
    hist = []

    def unpack(x):
        if curve_free:
            return {n: _from_x(x[i], t) for i, (n, t) in enumerate(zip(names, trs))}, float(x[-1])
        return None, float(x[0])

    def fun(x):
        curve, shift = unpack(x)
        rd = _run(R, C, curve, shift, int(K["fit_seed"]))
        r = residuals(C, rd, rule_only=not curve_free)
        hist.append({"curve": curve, "shift": shift, "residuals": r.tolist(), "cost": float(r @ r),
                     "seconds": rd["seconds"]})
        R.say(f"curve_1955 {label} #{len(hist)}: {curve} shift {shift:+.4f} cost {float(r @ r):.3f}")
        res.setdefault("history", {})[label] = hist
        R.write(C, "curve_1955.json", res)
        return r

    st = dict(start or {})
    c0 = {**base, **(st.get("curve") or {})}
    if st.get("free_table") and not _free(c0):
        raise ValueError(f"curve_1955 {label}: a free-table start gives h1, h2 and h3")
    x0 = ([_to_x(c0[n], t) for n, t in zip(names, trs)] if curve_free else []) \
        + [float(st.get("shift", K["start_shift"]))]
    ls = least_squares(fun, np.array(x0), method="trf", diff_step=float(K["diff_step"]),
                       max_nfev=int(K["max_nfev"]), x_scale=1.0)
    curve, shift = unpack(ls.x)
    J = np.asarray(ls.jac)
    cov = np.linalg.pinv(J.T @ J)
    return {"curve": curve, "shift": shift, "x": ls.x.tolist(), "transforms": (trs if curve_free else []) + ["identity"],
            "names": (names if curve_free else []) + ["propensity_first.peak logit shift"],
            "baseline_curve": base, "shape": shp, "cost": float(2 * ls.cost), "status": int(ls.status),
            "nfev": int(ls.nfev), "jacobian": J.tolist(), "se_x": np.sqrt(np.diag(cov)).tolist(),
            "residuals": ls.fun.tolist()}


def stage_curve_1955(R, C, a):
    K = C["curve_1955"]
    path = R.out_path(C, "curve_1955.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    if res.get("fit") != K["fit"] or res.get("last_step") != K["last_step"]:
        res = {"fit": K["fit"], "last_step": K["last_step"], "generation": K["generation"]}
    res.setdefault("fits", {})
    todo = [("rule_only", False, None), ("curve", True, None)]
    # further starts of the curve fit (``extra_starts``: label, curve, shift), e.g. to check that
    # the first is not a local minimum
    todo += [(e["label"], True, e) for e in (K.get("extra_starts") or [])]
    for label, free, start in todo:
        if label not in res["fits"]:
            R.say(f"curve_1955 fit {label}")
            res["fits"][label] = fit(R, C, label, res, curve_free=free, start=start)
            R.write(C, "curve_1955.json", res)
    # readings at the verify seeds, and the linearized seed spread of the fitted numbers
    res.setdefault("verify", {})
    for label in res["fits"]:
        f = res["fits"][label]
        ver = res["verify"].setdefault(label, {})
        for s in K["verify_seeds"]:
            if str(s) in ver:
                continue
            R.say(f"curve_1955 verify {label} seed {s}")
            ver[str(s)] = _run(R, C, f["curve"], f["shift"], int(s))
            R.write(C, "curve_1955.json", res)
        J = np.array(f["jacobian"])
        rs = [residuals(C, v, rule_only=(label == "rule_only")) for v in ver.values()]
        rbar = np.mean(rs, axis=0)
        P = np.linalg.pinv(J.T @ J) @ J.T
        dx = np.array([-P @ (r - rbar) for r in rs])
        f["seed_spread_x"] = {"sd_one_seed": dx.std(axis=0, ddof=1).tolist(),
                              "note": "linearized: each verify seed's residuals at the fit through the "
                                      "Gauss-Newton step, on the fitted scale (log for log inputs)"}
    R.write(C, "curve_1955.json", res)
    stage_curve_1955_report(R, C, a)


def _ms(v, d=3, sc=1.0):
    v = [x * sc for x in v if x is not None]
    if not v:
        return ""
    return f"{np.mean(v):.{d}f}" + (f" ({np.std(v, ddof=1):.{d}f})" if len(v) > 1 else "")


def stage_curve_1955_report(R, C, a):
    K = C["curve_1955"]
    res = json.load(open(R.out_path(C, "curve_1955.json")))
    t = int(K["generation"])
    L = ["# The 1955 generation's own family-size curve (PROVISIONAL)", "",
         f"Profile `{os.path.basename(K['fit'])}` (arm A), UK size tail with last step {K['last_step']}, reduced "
         f"scale {K['scale']}, whole generations, no recruited cohort. Fitted on seed {K['fit_seed']}, read at seeds "
         f"{K['verify_seeds']} (mean, SD over seeds in brackets). Women born in the ONS years only "
         "(childlessness: `ONS_CHILDLESS` weighted by birth year; shares: `ONS_COMPLETED_DISTRIBUTION`, nearest "
         "printed year).", ""]
    for label, f in res["fits"].items():
        what = ("ever-mating shift alone, curve at the baseline" if label == "rule_only" else
                f"own free table (h3 decay {K.get('free_decay', 0.8)} per further offspring, held) and ever-mating shift"
                if f["shape"] == "parity" else "curve and ever-mating shift")
        oos = [float(np.sum(residuals(C, v, rule_only=(label == "rule_only")) ** 2))
               for v in res.get("verify", {}).get(label, {}).values()]
        L += [f"## Fit `{label}` ({what})", "",
              f"Cost {f['cost']:.3f} on the fit seed (status {f['status']}, {f['nfev']} runs)"
              + (f"; at the read seeds {_ms(oos, 1)}." if oos else ".") , "",
              "| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |", "|---|---|---|---|---|"]
        ss = f.get("seed_spread_x", {}).get("sd_one_seed", [None] * len(f["names"]))
        vals = ([f["curve"][n] for n in f["names"][:-1]] if f["curve"] else []) + [f["shift"]]
        for i, n in enumerate(f["names"]):
            b = f["baseline_curve"].get(n, "")
            L.append(f"| {n} | {vals[i]:.4f} | {f['se_x'][i]:.4f} | {'' if ss[i] is None else f'{ss[i]:.4f}'} | "
                     f"{'' if b == '' else f'{b:.4f}'} |")
        L.append("")
        if label == "rule_only" and ss[0] is not None and ss[0] > f["se_x"][0]:
            L += ["A known weakness at this scale: the rule barely depends on the shift here, so the shift's "
                  "seed spread exceeds its standard error; the shift is poorly pinned by the rule alone.", ""]
    for g, title in ((t - 1, "born about 1926"), (t, "born about 1955")):
        L += [f"## Generation {g} ({title})", "", "| quantity | " + " | ".join(res["verify"]) + " | ONS |",
              "|---" * (len(res["verify"]) + 2) + "|"]
        rows = [("mean offspring", lambda v: v[str(g)]["mean"], lambda v: v[str(g)]["k_ons"], 2),
                ("childless", lambda v: v[str(g)]["childless"], lambda v: v[str(g)]["ons_childless"], 3)]
        rows += [(f"share {lab}", (lambda j: lambda v: v[str(g)]["shares"][j])(j),
                  (lambda j: lambda v: v[str(g)]["ons_shares"][j])(j), 3)
                 for j, lab in enumerate(("0", "1", "2", "3", "4+"))]
        rows += [("variance of offspring", lambda v: v[str(g)]["variance"], None, 2),
                 ("mean birth year", lambda v: v[str(g)]["birth_year_mean"], None, 1),
                 ("mother's age at a birth", lambda v: v[str(g)]["age_birth_mean"], None, 2),
                 ("women", lambda v: v[str(g)]["women"], None, 0)]
        for lab, fs, fo, d in rows:
            cells = [_ms([fs(v) for v in res["verify"][k].values()], d) for k in res["verify"]]
            ons = _ms([fo(v) for k in res["verify"] for v in res["verify"][k].values()], d) if fo else ""
            L.append(f"| {lab} | " + " | ".join(cells) + f" | {ons} |")
        L.append("")
    if all(str(s) in res["verify"].get(k, {}) for k in res["verify"] for s in K["verify_seeds"]):
        same = all(json.dumps(res["verify"][k][str(s)][str(t - 1)], sort_keys=True)
                   == json.dumps(res["verify"]["rule_only"][str(s)][str(t - 1)], sort_keys=True)
                   for k in res["verify"] for s in K["verify_seeds"])
        L += [f"Generation {t - 1} identical between the fits at every seed: {same}.", ""]
    txt = "\n".join(L) + "\n"
    with open(R.out_path(C, "curve_1955_report.md"), "w") as fh:
        fh.write(txt)
    print(txt)
