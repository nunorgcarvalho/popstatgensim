"""Birth spacing by years since the mother's last birth (D-0226, D-0227): the population-level fit.

PROVISIONAL. The yearly model's birth chance carries a factor ``f(tau)`` of ``tau``, the whole
calendar years since the mother's last birth (``tau = 1``: the calendar year right after it):
``f(1) = a`` (``fertility_year_after_birth``), ``f(tau) = exp(-b (tau - 2))`` for ``tau >= 2``
(``fertility_decay_after_birth``). Here ``a`` and ``b`` are fitted at constant size (generic founders,
the UK baseline's other inputs, exact birth years as the baseline) to the Ni Bhrolchain (1987)
B12 and B23 medians and shares under 24 months (``uk_birth_intervals_1941_1971``), with the
offspring-number factor (``fertility_by_parity.h1-h3``) refitted alongside so the completed
family-size distribution keeps its ``uk_1900_1940`` targets; the young-pair boost
(``fertility_by_pair_age.boost``) is held at the baseline's value. Population level only: no
recruited cohort, nothing tuned to UK Biobank.

Stages (``run.py <stage> --config config_capped.yaml``; outputs in the config's ``out``):

``spacing_factor``         the fits of ``spacing_factor.fits`` (`fit_mating`, a record each:
                           ``spacing_factor_<name>.json``), then the before/after readings at
                           ``verify_seeds`` (``spacing_factor_verify.json``), the local Jacobian at
                           the main fit (``spacing_factor_local.json``: the fitted inputs and the
                           young-pair boost) and the fit surface over an (a, b) grid
                           (``spacing_factor_surface.json``).
``spacing_factor_export``  a provisional fit profile: the delivered profile's arm A with the fitted
                           a, b and parity factors (``spacing_factor_profile.json``, not registered),
                           for the Family Census check (``famcensus --fit <that path>``).
``spacing_factor_report``  the tables (``spacing_factor_report.md``).

Aggregates only.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import time

import numpy as np

from popstatgensim.profiles import mating_fit as MF

SPACING = ("fertility_year_after_birth", "fertility_decay_after_birth")
PARITY = ("fertility_by_parity.h1", "fertility_by_parity.h2", "fertility_by_parity.h3")
BOOST = "fertility_by_pair_age.boost"


# -- the problem -----------------------------------------------------------------------------------

def fit_entry(C, name: str | None = None) -> dict:
    """The config entry of fit ``name`` (default: the first analyzed fit, `analyzed`)."""
    F = C["spacing_factor"]
    if name is None:
        A = F.get("analyze") or F["fits"][0]["name"]
        name = A if isinstance(A, str) else A[0]
    return next(f for f in F["fits"] if f["name"] == name)


def targets(C, fit: dict | None = None) -> MF.FitTargetSet:
    """The value entries of ``family_targets`` named in the fit's ``family_fit`` (default the
    section's ``family_fit``) fitted, the others checks; and every entry of ``interval_targets``:
    with the fit's ``interval_fit`` those named are fitted and the others checks, without it each
    entry keeps its own use. ``fit`` defaults to the analyzed fit (`fit_entry`)."""
    F = C["spacing_factor"]
    fit = fit if fit is not None else fit_entry(C)
    fit_ids = set(fit.get("family_fit", F["family_fit"]))
    fam = [dataclasses.replace(e, use="fit" if e.id in fit_ids else "check")
           for e in MF.target_set(F["family_targets"]) if e.kind == "value"]
    iv = list(MF.target_set(F["interval_targets"]))
    if fit.get("interval_fit") is not None:
        keep = set(fit["interval_fit"])
        iv = [dataclasses.replace(e, use="fit" if e.id in keep else "check") for e in iv]
    return MF.FitTargetSet(fam + iv, name="uk_spacing",
                           description="uk_1900_1940 family sizes and Ni Bhrolchain (1987) B12/B23 intervals")


def log_inputs(C) -> set:
    """Inputs fitted on the log scale (steps and standard errors per unit of log)."""
    return {i["name"] for i in C["spacing_factor"]["inputs"] if i.get("transform") == "log"}


def parametrization(R, C, fixed: dict | None = None, shapes: dict | None = None) -> MF.Parametrization:
    """The baseline's model: the config's parametrization, the baseline's fixed settings and its
    fitted values; then ``shapes`` (field -> a shape, e.g. a parity curve in place of the free
    table) and ``fixed`` (inputs the parametrization lacks, such as the free table's factors
    under a curve, are left out)."""
    par = R.parametrization(C).with_values(C["baseline"].get("fixed") or {})
    par = par.with_values(R.baseline_values(C))
    if shapes:
        par = MF.Parametrization({**par.to_dict(), **{k: dict(v) for k, v in shapes.items()}})
    if fixed:
        par = par.with_values({k: v for k, v in fixed.items() if par.has(k)})
    return par


def fit_par(R, C, name: str | None = None) -> MF.Parametrization:
    """The parametrization of fit ``name`` (its ``shapes``), without its values."""
    return parametrization(R, C, shapes=fit_entry(C, name).get("shapes"))


def analyzed(C) -> list[str]:
    """The fits of the local Jacobian (``analyze``: a name or a list; default the first fit). The
    surface is drawn around the first of them."""
    A = C["spacing_factor"].get("analyze") or C["spacing_factor"]["fits"][0]["name"]
    return [A] if isinstance(A, str) else list(A)


def setup(C) -> MF.PopulationSetup:
    F = C["spacing_factor"]
    return MF.PopulationSetup(n=int(F["n"]), generations=int(F["generations"]))


def problem(R, C, fit: dict) -> MF.MatingFitProblem:
    F = C["spacing_factor"]
    names = set(fit["inputs"])
    inputs = tuple(dict(i) for i in F["inputs"] if i["name"] in names)
    fixed = dict(fit.get("fixed") or {})
    earlier = F.get("start_dir") and os.path.join(F["start_dir"], f"spacing_factor_{fit['name']}.json")
    if earlier and os.path.exists(earlier):
        # a rerun (e.g. after a model change): start at the same fit's values in an earlier run's
        # output directory (``start_dir``); the config's own start values are then dropped
        fixed = {**fit_values(R, {**C, "out": F["start_dir"]}, fit["name"]), **fixed}
        inputs = tuple({k: v for k, v in i.items() if k != "start"} for i in inputs)
    elif fit.get("start_from"):
        # start at another fit's values (the config's own start values are then dropped)
        fixed = {**fit_values(R, C, fit["start_from"]), **fixed}
        inputs = tuple({k: v for k, v in i.items() if k != "start"} for i in inputs)
    return MF.MatingFitProblem(
        parametrization=parametrization(R, C, fixed, fit.get("shapes")), inputs=inputs,
        populations=[MF.FitPopulation("UK", setup(C), targets(C, fit))], mode="baseline",
        name=f"{C['name']}:spacing_factor:{fit['name']}",
        settings=MF.FitSettings(seeds=tuple(F["seeds"]), max_nfev=int(F["max_nfev"]), workers=1,
                                final_seeds=tuple(F["verify_seeds"]), final_n=int(F["n"])))


def fit_values(R, C, name: str) -> dict:
    """Every input value of a finished fit (its start fit's, its ``fixed`` and the fitted ones)."""
    rec = MF.MatingFitRecord.read(R.out_path(C, f"spacing_factor_{name}.json"))
    fit = fit_entry(C, name)
    base = fit_values(R, C, fit["start_from"]) if fit.get("start_from") else {}
    par = fit_par(R, C, name)
    return {k: v for k, v in {**base, **(fit.get("fixed") or {}), **rec.fitted(0)}.items() if par.has(k)}


# -- readings --------------------------------------------------------------------------------------

def residuals(C, T: MF.FitTargetSet, values: dict) -> tuple[np.ndarray, list[str]]:
    """Standardized residuals of the fitted value entries."""
    ids = [e.id for e in T if e.use == "fit" and e.kind == "value"]
    return np.array([(values[i] - T[i].value) / T[i].tolerance for i in ids]), ids


def evaluate(R, C, par: MF.Parametrization, values: dict, seeds, *, readings: bool = False) -> dict:
    """The model at ``values`` on each seed: the target statistics (`MF.measure`), and with
    ``readings`` the population readings (`run.baseline_spacing_reading`)."""
    S, T = setup(C), targets(C)
    out = {"values": values, "seeds": {}}
    for s in seeds:
        t0 = time.time()
        pop = MF.simulate(S, par.build(values), int(s))
        r = MF.measure(pop, T, S, seed=int(s))
        row = {"stats": r.value, "se": r.se}
        if readings:
            row["reading"] = R.baseline_spacing_reading(C, pop)
        row["seconds"] = round(time.time() - t0, 1)
        out["seeds"][str(s)] = row
    st = [v["stats"] for v in out["seeds"].values()]
    out["stats"] = {k: float(np.mean([x[k] for x in st])) for k in st[0]}
    out["stats_sd"] = {k: float(np.std([x[k] for x in st], ddof=1)) if len(st) > 1 else None for k in st[0]}
    return out


def summary(evs: dict) -> dict:
    """Seed means and SDs of the readings (`run.baseline_spacing_reading`): the mean over the
    adults' generations, and the population gaps."""
    rows = [v["reading"] for v in evs["seeds"].values()]
    keys = sorted({k for r in rows for k in r["mean_over_generations"]})
    out = {}
    for k in keys:
        v = [r["mean_over_generations"][k] for r in rows if r["mean_over_generations"].get(k) is not None]
        if v:
            out[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    for b in ("B12", "B23", "B34"):
        q1, q3 = f"{b}_q25_cap10", f"{b}_q75_cap10"
        v = [r["mean_over_generations"][q3] - r["mean_over_generations"][q1] for r in rows
             if r["mean_over_generations"].get(q1) is not None and r["mean_over_generations"].get(q3) is not None]
        if v:
            out[f"{b}_iqr_cap10"] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    for grp in ("fs", "av"):
        for k in (rows[0]["gaps"].get(grp) or {}):
            v = [r["gaps"][grp][k] for r in rows if grp in r["gaps"]]
            out[f"{grp}_{k}"] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None)
    return out


def local_file(C, name: str) -> str:
    return f"spacing_factor_local_{name}.json"


def local_points(R, C, name: str) -> None:
    """The local Jacobian's simulations at fit ``name`` (`local_file`)."""
    F = C["spacing_factor"]
    lpath = R.out_path(C, local_file(C, name))
    loc = json.load(open(lpath)) if os.path.exists(lpath) else {}
    x0 = fit_values(R, C, name)
    par = fit_par(R, C, name)
    if loc.get("values") != x0:
        loc = {"values": x0, "points": {}}
    fitted = set(fit_entry(C, name)["inputs"])
    todo = [("center", {})]
    for k, h in F["local_steps"].items():
        h = float(h)
        if k == BOOST:
            todo += [(f"{k}-", {k: float(par.get(k)) * np.exp(-h)}), (f"{k}+", {k: float(par.get(k)) * np.exp(h)})]
        elif k not in fitted:
            continue
        elif k in log_inputs(C):
            todo.append((f"{k}+", {k: float(x0[k]) * np.exp(h)}))
        else:
            v = float(x0[k]) + h
            if k == "fertility_year_after_birth" and v > 1:
                v = float(x0[k]) - h
            todo.append((f"{k}+", {k: v}))
    for lab, ch in todo:
        if lab in loc["points"]:
            continue
        R.say(f"spacing_factor local {name} {lab} {ch}")
        loc["points"][lab] = {"change": ch, **evaluate(R, C, par, {**x0, **ch}, F["seeds"])}
        R.write(C, local_file(C, name), loc)


# -- stages ----------------------------------------------------------------------------------------

def stage_spacing_factor(R, C, a):
    F = C["spacing_factor"]
    T = targets(C)
    vpath = R.out_path(C, "spacing_factor_verify.json")

    def verify(name, vals, par):
        ver = json.load(open(vpath)) if os.path.exists(vpath) else {}
        if name in ver and ver[name]["values"] == vals:
            return
        R.say(f"spacing_factor verify {name}")
        ev = evaluate(R, C, par, vals, F["verify_seeds"], readings=True)
        ev["summary"] = summary(ev)
        ver[name] = ev
        R.write(C, "spacing_factor_verify.json", ver)
        sm = ev["summary"]
        R.say(f"  {name}: B12 / B23 median {12 * sm['B12_median_cap10'][0]:.1f} / {12 * sm['B23_median_cap10'][0]:.1f} "
              f"months, under 24 months {sm['B12_under2_cap10'][0]:.3f} / {sm['B23_under2_cap10'][0]:.3f}, "
              f"childless {sm['childless'][0]:.3f}, variance {sm['var'][0]:.2f}, FS gap {sm['fs_mean'][0]:.2f}")

    # 0. the baseline before anything is fitted (the reference of the before/after table)
    verify("baseline", {}, parametrization(R, C))
    # 1. the fits
    only = F.get("only")
    for fit in F["fits"]:
        if (only and fit["name"] not in only) or F.get("skip_fits"):
            # skip_fits: readings, Jacobian and surface only (fits running elsewhere are left alone)
            continue
        ck = R.out_path(C, f"spacing_factor_{fit['name']}.json")
        if os.path.exists(ck) and MF.MatingFitRecord.read(ck).status == "done":
            R.say(f"spacing_factor fit {fit['name']}: done ({ck})")
            continue
        start = MF.MatingFitRecord.read(ck) if (a.resume and os.path.exists(ck)) else None
        R.say(f"spacing_factor fit {fit['name']}: inputs {fit['inputs']}, fixed {fit.get('fixed')}")
        rec = MF.fit_mating(problem(R, C, fit), start=start, checkpoint=ck, log=R.say)
        rec.write(ck)
        for r in rec.table():
            R.say(f"  {r['id']:16s} target {r.get('target', float('nan')):8.4f} fitted "
                  f"{r.get('fitted', float('nan')):8.4f} out-of-seed {r.get('out_of_seed', float('nan')):8.4f}")
    if only:
        # a fit-only run (`--set 'spacing_factor.only=[...]'`, e.g. fits in parallel jobs); the
        # readings, the Jacobian and the surface follow in a run without it
        R.say(f"spacing_factor: fits {only} done")
        return
    # 2. after, at the verify seeds (the readings of the population, all kept)
    for f in F["fits"]:
        ck = R.out_path(C, f"spacing_factor_{f['name']}.json")
        if not (os.path.exists(ck) and MF.MatingFitRecord.read(ck).status == "done"):
            R.say(f"spacing_factor verify {f['name']}: no finished record, skipped")
            continue
        verify(f["name"], fit_values(R, C, f["name"]), fit_par(R, C, f["name"]))
    if not F.get("local_steps"):
        return
    # 3. the local Jacobian at each analyzed fit (`analyzed`): forward steps of its fitted inputs,
    #    a central step of the young-pair boost (log scale), at the fit seeds
    for name in analyzed(C):
        ck = R.out_path(C, f"spacing_factor_{name}.json")
        if not (os.path.exists(ck) and MF.MatingFitRecord.read(ck).status == "done"):
            R.say(f"spacing_factor local {name}: no finished record, skipped")
            continue
        local_points(R, C, name)
    main = analyzed(C)[0]
    if not os.path.exists(R.out_path(C, f"spacing_factor_{main}.json")):
        return
    x0 = fit_values(R, C, main)
    par = fit_par(R, C, main)
    if not F.get("surface"):
        return
    # 4. the fit surface over (a, b), the other inputs at the analyzed fit's values
    spath = R.out_path(C, "spacing_factor_surface.json")
    sur = json.load(open(spath)) if os.path.exists(spath) else {}
    if sur.get("values") != x0:
        sur = {"values": x0, "grid": {}}
    for av in F["surface"]["a"]:
        for bv in F["surface"]["b"]:
            lab = f"{float(av):g},{float(bv):g}"
            if lab in sur["grid"]:
                continue
            ch = {"fertility_year_after_birth": float(av), "fertility_decay_after_birth": float(bv)}
            R.say(f"spacing_factor surface {lab}")
            ev = evaluate(R, C, par, {**x0, **ch}, F["seeds"])
            r, ids = residuals(C, T, ev["stats"])
            sur["grid"][lab] = {"a": float(av), "b": float(bv), "stats": ev["stats"], "residuals": r.tolist(),
                                "cost": float(r @ r), "seconds": [v["seconds"] for v in ev["seeds"].values()]}
            R.write(C, "spacing_factor_surface.json", sur)
    R.say("spacing_factor: done")


def local_analysis(R, C, name: str) -> dict:
    """From fit ``name``'s `local_file`: the Jacobian of the fitted residuals in the fitted inputs
    (per unit of the input; parity factors per unit of log), the implied standard errors and
    correlations (residuals in tolerance units, as the harness's sensitivity table), the shift of
    the fitted inputs per unit change of the log young-pair boost (Gauss-Newton), and a
    linearized seed spread of the fitted inputs (each verify seed's residuals at the fit, mapped
    through the same least-squares step)."""
    F = C["spacing_factor"]
    T = targets(C, fit_entry(C, name))
    loc = json.load(open(R.out_path(C, local_file(C, name))))
    P = loc["points"]
    r0, ids = residuals(C, T, P["center"]["stats"])
    names, cols = [], []
    for k, h in F["local_steps"].items():
        lab = f"{k}+"
        if k == BOOST or lab not in P:
            continue
        d = P[lab]["change"][k] - loc["values"][k]
        if k in log_inputs(C):
            d = np.log(P[lab]["change"][k] / loc["values"][k])
        cols.append((residuals(C, T, P[lab]["stats"])[0] - r0) / d)
        names.append(k)
    J = np.column_stack(cols)
    JtJ = J.T @ J
    cov = np.linalg.pinv(JtJ)
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    hb = float(F["local_steps"][BOOST])
    db = (residuals(C, T, P[f"{BOOST}+"]["stats"])[0] - residuals(C, T, P[f"{BOOST}-"]["stats"])[0]) / (2 * hb)
    shift = -cov @ J.T @ db
    out = {"inputs": names, "residual_ids": ids, "J": J.tolist(), "se": dict(zip(names, se.tolist())),
           "corr": corr.tolist(), "boost_log_shift_effect": dict(zip(names, shift.tolist())),
           "boost_residual_effect": dict(zip(ids, db.tolist())),
           "singular_values": np.linalg.svd(J, compute_uv=False).tolist()}
    ver = json.load(open(R.out_path(C, "spacing_factor_verify.json")))
    main = name
    if main in ver:
        rs = [residuals(C, T, v["stats"])[0] for v in ver[main]["seeds"].values()]
        rbar = np.mean(rs, axis=0)
        dx = np.array([-cov @ J.T @ (r - rbar) for r in rs])
        k = len(F["seeds"])
        out["seed_spread"] = {"per_seed_shift": dict(zip(names, dx.T.tolist())),
                              "sd_one_seed": dict(zip(names, dx.std(axis=0, ddof=1).tolist())),
                              "sd_fit": dict(zip(names, (dx.std(axis=0, ddof=1) / np.sqrt(k)).tolist())),
                              "note": f"linearized: each verify seed's residuals at the fit, through the "
                                      f"Gauss-Newton step; sd_fit divides by sqrt({k}), the fit's seeds"}
    return out


def profile_surface(R, C, la: dict) -> dict:
    """The surface's cost with the other fitted inputs (all but a and b) profiled out to first
    order: at each grid point the residuals ``r`` (the others at the analyzed fit) minus their
    projection on those inputs' columns of the local Jacobian, ``min_d |r + J_h d|^2``; and the
    cost with them held."""
    sur = json.load(open(R.out_path(C, "spacing_factor_surface.json")))
    J = np.array(la["J"])
    hcols = [i for i, n in enumerate(la["inputs"]) if n not in SPACING]
    Jh = J[:, hcols]
    out = []
    for lab, g in sur["grid"].items():
        r = np.array(g["residuals"])
        d, *_ = np.linalg.lstsq(Jh, -r, rcond=None)
        rp = r + Jh @ d
        out.append({"a": g["a"], "b": g["b"], "cost_held": g["cost"], "cost_profiled": float(rp @ rp),
                    "others_shift": dict(zip([la["inputs"][i] for i in hcols], d.tolist())),
                    "stats": g["stats"]})
    return {"points": out}


def stage_spacing_factor_export(R, C, a):
    """The delivered profile's arm A with each spacing fit's a, b and parity factors: provisional
    profile files in ``out`` (not registered), for the Family Census check and item 5:
    ``spacing_factor_profile_<fit>.json`` for every fit, and ``spacing_factor_profile.json`` for
    the analyzed fit (`fit_entry`)."""
    F = C["spacing_factor"]
    base = F.get("profile", C["name"])
    for i, fit in enumerate(F["fits"]):
        name = fit["name"]
        rec = R.out_path(C, f"spacing_factor_{name}.json")
        if not os.path.exists(rec):
            R.say(f"spacing_factor_export: no record for fit '{name}', skipped")
            continue
        keys = {i["name"] for i in F["inputs"]} | set(fit.get("fixed") or {})
        vals = {k: float(v) for k, v in fit_values(R, C, name).items() if k in keys}
        d = copy.deepcopy(MF.fitted_profile(base))
        d["name"] = f"{d['name']}_spacing_{name}"
        d["note"] = (f"PROVISIONAL, NOT REGISTERED: {base} arm A with the birth-spacing fit "
                     f"'{name}' (D-0226/D-0227; validation/mating_fit_uk/spacing_factor.py) substituted: "
                     + ", ".join(f"{k} {v:.4g}" for k, v in vals.items())
                     + ". Per-generation overrides unchanged. For population-level checks only.")
        d["arms"] = {"A": copy.deepcopy(d["arms"]["A"])}
        for field, spec in (fit.get("shapes") or {}).items():
            # a curve in place of the field's shape: the profile states it, and the arm's values
            # of the replaced shape's coefficients go
            full = MF.Parametrization({field: dict(spec)}).to_dict()[field]
            d["parametrization"][field] = full
            vv = d["arms"]["A"]["values"]
            for k in [k for k in vv if k.startswith(f"{field}.")]:
                del vv[k]
            for c, x in full.items():
                if c != "shape":
                    vv[f"{field}.{c}"] = x
        for k, v in vals.items():
            d["arms"]["A"]["values"][k] = float(v)
        for key in ("by_targets", "variants", "fit_surface", "fit_minima"):
            d.pop(key, None)
        names = [f"spacing_factor_profile_{name}.json"] + (["spacing_factor_profile.json"] if name == fit_entry(C)["name"] else [])
        for fn in names:
            path = R.out_path(C, fn)
            with open(path, "w") as f:
                json.dump(d, f, indent=1)
            R.say(f"spacing_factor_export: {path}")


def _f(x, d=3):
    if x is None:
        return ""
    if isinstance(x, (tuple, list)):
        m, s = x
        return f"{m:.{d}f}" + (f" ({s:.{d}f})" if s is not None else "")
    return f"{x:.{d}f}"


def stage_spacing_factor_report(R, C, a):
    F = C["spacing_factor"]
    T = targets(C)
    L = ["# Birth spacing by years since the mother's last birth: population-level fit (PROVISIONAL)", "",
         "$f(1) = a$ (`fertility_year_after_birth`), $f(\\tau) = e^{-b(\\tau - 2)}$ for $\\tau \\ge 2$ "
         "(`fertility_decay_after_birth`); $\\tau$ = whole calendar years since the mother's last birth. "
         f"Constant size, {F['n']} per generation, {F['generations']} generations, generic founders, the UK "
         f"baseline's other inputs; fit seeds {F['seeds']}, readings at seeds {F['verify_seeds']}.", "",
         "## Fits", ""]
    for fit in F["fits"]:
        if not os.path.exists(R.out_path(C, f"spacing_factor_{fit['name']}.json")):
            continue
        rec = MF.MatingFitRecord.read(R.out_path(C, f"spacing_factor_{fit['name']}.json"))
        doc = rec.to_dict()
        L.append(f"### {fit['name']} (fixed: {fit.get('fixed') or '-'}; status {rec.status}; cost "
                 f"{doc['cost']['initial']} to {doc['cost']['best']}; {doc['cost']['simulations']} simulations)")
        L.append("")
        L.append("| input | value | start |")
        L.append("|---|---|---|")
        for p in doc["parameters"]:
            L.append(f"| {p['name']} | {p['value']:.4f} | {p['start']:.4f} |")
        L += ["", "| target | value | tolerance | fitted | out of seed (SD) | z | use |", "|---|---|---|---|---|---|---|"]
        for r in doc["targets"]:
            L.append(f"| {r['id']} | {r['target']:.4f} | {r['tolerance']} | {_f(r.get('fitted'), 4)} | "
                     f"{_f(r.get('out_of_seed'), 4)} ({_f(r.get('out_of_seed_sd'), 4)}) | "
                     f"{_f(r.get('out_of_seed_z'), 2)} | {r['use']} |")
        L.append("")
    recs = {f["name"]: MF.MatingFitRecord.read(R.out_path(C, f"spacing_factor_{f['name']}.json")).to_dict()
            for f in F["fits"] if os.path.exists(R.out_path(C, f"spacing_factor_{f['name']}.json"))}
    if len(recs) > 1:
        names = list(recs)
        L += ["## Fits side by side: each target, out of seed (z in tolerance units; * = fitted in that fit)", "",
              "| target | value | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
        ids = []
        for d in recs.values():
            ids += [r["id"] for r in d["targets"] if r["id"] not in ids]
        for i in ids:
            cells, tv = [], None
            for nm in names:
                r = next((x for x in recs[nm]["targets"] if x["id"] == i), None)
                if r is None:
                    cells.append("-")
                    continue
                tv = r["target"]
                cells.append(f"{_f(r.get('out_of_seed'), 4)} ({_f(r.get('out_of_seed_z'), 2)}){'*' if r['use'] == 'fit' else ''}")
            L.append(f"| {i} | {tv:.4f} | " + " | ".join(cells) + " |")
        L += ["| cost (fitted targets) | | " + " | ".join(f"{recs[nm]['cost']['best']:.2f}" for nm in names) + " |", "",
              "The shares under 12 months are unreliable under the whole-year reading (half of every "
              "one-calendar-year interval falls under 12 months; real intervals are at least about nine "
              "months long).", ""]
    las = {}
    for nm in analyzed(C):
        if not os.path.exists(R.out_path(C, local_file(C, nm))):
            continue
        la = local_analysis(R, C, nm)
        las[nm] = la
        R.write(C, f"spacing_factor_local_analysis_{nm}.json", la)
        L += [f"## Identifiability at the fit '{nm}' (local Jacobian, residuals in tolerance units)", "",
              "| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |",
              "|---|---|---|---|---|"]
        ss = la.get("seed_spread", {})
        for n in la["inputs"]:
            L.append(f"| {n} | {la['se'][n]:.4f} | {la['boost_log_shift_effect'][n]:+.4f} | "
                     f"{_f(ss.get('sd_one_seed', {}).get(n), 4)} | {_f(ss.get('sd_fit', {}).get(n), 4)} |")
        L += ["", "Correlations of the estimates: " + "; ".join(
            f"{la['inputs'][i]} / {la['inputs'][j]} {la['corr'][i][j]:+.2f}"
            for i in range(len(la["inputs"])) for j in range(i + 1, len(la["inputs"]))),
              "", "Singular values of the Jacobian: " + ", ".join(f"{v:.3g}" for v in la["singular_values"]), ""]
    la = las.get(analyzed(C)[0])
    if la is not None:
        if os.path.exists(R.out_path(C, "spacing_factor_surface.json")):
            ps = profile_surface(R, C, la)
            R.write(C, "spacing_factor_surface_profiled.json", ps)
            av = sorted({p["a"] for p in ps["points"]})
            bv = sorted({p["b"] for p in ps["points"]})
            cell = {(p["a"], p["b"]): p for p in ps["points"]}
            for key, title in (("cost_profiled", "cost, the other inputs profiled out (first order)"),
                               ("cost_held", f"cost, the other inputs held at the fit '{fit_entry(C)['name']}'")):
                L += [f"### Fit surface: {title}", "", "| a \\ b | " + " | ".join(f"{b:g}" for b in bv) + " |",
                      "|---" * (len(bv) + 1) + "|"]
                for a_ in av:
                    L.append(f"| {a_:g} | " + " | ".join(_f(cell[(a_, b)][key], 1) if (a_, b) in cell else ""
                                                       for b in bv) + " |")
                L.append("")
            L += ["### Interval statistics on the grid (other inputs held): B12 / B23 median (months); B12 / B23 under 24 months", "",
                  "| a \\ b | " + " | ".join(f"{b:g}" for b in bv) + " |", "|---" * (len(bv) + 1) + "|"]
            for a_ in av:
                L.append(f"| {a_:g} | " + " | ".join(
                    (lambda s: f"{12 * s['B12_median']:.1f} / {12 * s['B23_median']:.1f}; "
                               f"{s['B12_under_24m']:.3f} / {s['B23_under_24m']:.3f}"
                               + (f"; IQR {12 * s['B12_iqr']:.1f} / {12 * s['B23_iqr']:.1f}" if "B12_iqr" in s else ""))(cell[(a_, b)]["stats"])
                    if (a_, b) in cell else "" for b in bv) + " |")
            L.append("")
    if os.path.exists(R.out_path(C, "spacing_factor_verify.json")):
        ver = json.load(open(R.out_path(C, "spacing_factor_verify.json")))
        L += ["## Before and after (population level; mean over adults' generations "
              f"{C['spacing_baseline']['generations']}; seed SD in brackets)", ""]
        cols = list(ver)
        rows = [("B12 median (months)", "B12_median_cap10", 12), ("B12 lower / upper quartile (months)", ("B12_q25_cap10", "B12_q75_cap10"), 12),
                ("B12 / B23 interquartile range (months)", ("B12_iqr_cap10", "B23_iqr_cap10"), 12),
                ("B12 under 12 / 24 / 60 months", ("B12_under1_cap10", "B12_under2_cap10", "B12_under5_cap10"), 1),
                ("B23 median (months)", "B23_median_cap10", 12), ("B23 lower / upper quartile (months)", ("B23_q25_cap10", "B23_q75_cap10"), 12),
                ("B23 under 12 / 24 / 60 months", ("B23_under1_cap10", "B23_under2_cap10", "B23_under5_cap10"), 1),
                ("B12 / B23 mean, uncapped (years)", ("B12_mean", "B23_mean"), 1),
                ("childless", "childless", 1), ("1 / 2 / 3 / 4 / 5+", ("share_1", "share_2", "share_3", "share_4", "share_5p"), 1),
                ("mean offspring (variance)", ("mean", "var"), 1),
                ("mother's age at a birth: mean / SD", ("age_birth_mean", "age_birth_sd"), 1),
                ("mother's age at first / last birth", ("age_first", "age_last"), 1),
                ("births at 35+ / 40+", ("births_35plus", "births_40plus"), 1),
                ("full-sibling gap: mean / SD / median (years)", ("fs_mean", "fs_sd", "fs_median"), 1),
                ("full-sibling gap 0-2 / 3-5 / 6-10 / 11+", ("fs_0_2", "fs_3_5", "fs_6_10", "fs_11p"), 1),
                ("aunt/uncle to niece/nephew gap: mean / SD", ("av_mean", "av_sd"), 1),
                ("aunt/uncle gap 0-9 / 10-19 / 20+", ("av_0_9", "av_10_19", "av_20p"), 1)]
        L += ["| quantity | published | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
        pub = {"B12 median (months)": "30.2 (27.0-34.4)", "B23 median (months)": "33.6 (31.0-36.7)",
               "B12 under 12 / 24 / 60 months": "0.032 / 0.331 / 0.860", "B23 under 12 / 24 / 60 months": "0.034 / 0.291 / 0.756",
               "childless": "0.192", "1 / 2 / 3 / 4 / 5+": "0.207 / 0.291 / 0.167 / 0.143 (4+)",
               "mother's age at a birth: mean / SD": "27.75 / 5.25",
               "B12 lower / upper quartile (months)": "IQR 25.8", "B23 lower / upper quartile (months)": "IQR 35.2",
               "B12 / B23 interquartile range (months)": "25.8 / 35.2"}
        for lab, keys, sc in rows:
            keys = (keys,) if isinstance(keys, str) else keys
            cells = []
            for c in cols:
                sm = ver[c]["summary"]
                d = 1 if sc == 12 else (2 if lab.startswith(("mother", "B12 /", "full-sibling gap: mean", "aunt/uncle to")) or "variance" in lab else 3)
                cells.append(" / ".join(_f(((sm[k][0] * sc), None if sm[k][1] is None else sm[k][1] * sc), d)
                                        if k in sm else "-" for k in keys))
            L.append(f"| {lab} | {pub.get(lab, '')} | " + " | ".join(cells) + " |")
        L += ["", "The shares under 12 months are unreliable under the whole-year reading: it puts half of every "
              "one-calendar-year interval under 12 months, where real intervals are at least about nine months long.", ""]
    txt = "\n".join(L) + "\n"
    with open(R.out_path(C, "spacing_factor_report.md"), "w") as f:
        f.write(txt)
    print(txt)
