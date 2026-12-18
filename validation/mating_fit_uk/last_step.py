"""The UK size tail's last step from completed family size (D-0230, reading D-0231): a check.

PROVISIONAL. The tail's sizes come from England and Wales births per calendar window (D-0174);
its last step (the generation born about 1986 over the one born about 1955) is 0.87, which forces
about 1.74 offspring per woman of the 1955 generation. D-0231 sets that one step instead to
``k_ONS / 2``, ``k_ONS`` the ONS completed family size of the women of the 1955 generation
(`run.ONS_COMPLETED_FAMILY_SIZE`), averaged over the birth years the generation covers with the
weights of the childlessness reading (`run.family_reading`: each woman of the generation born in
a published year counts once). Only the last step changes (``uk.last_step``, `run.uk_sizes`).

Stage ``last_step`` (``run.py last_step --config config_capped.yaml``): the reduced UK population
(``last_step.scale``, ``last_step.seeds``), whole generations, no recruited cohort, for each
model of ``last_step.models`` (a fitted profile name or file, arm A) under (i) the current tail
and (ii) the tail with the new last step. ``k_ONS`` is read on the first model's current-tail
runs (the 1955 generation's birth years do not depend on the last step). Writes
``last_step.json`` (aggregates per seed) and ``last_step_report.md``.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from popstatgensim.profiles import mating_fit as MF

KEYS = ("women", "childless", "childless_ons", "ons_childless_target", "ons_coverage", "mean", "var",
        "share_1", "share_2", "share_3", "share_4", "share_5p", "birth_year_mean", "birth_year_sd",
        "age_birth_mean", "age_birth_sd", "age_first", "age_last", "multi")


def ons_reading(R, pop) -> dict:
    """Per adults' generation: the ONS completed family size and the completed distribution
    (0 / 1 / 2 / 3 / 4+, the nearest printed year of birth) averaged over the generation's women
    born in 1920-1973, the share of its women in that range, and the simulated mean and shares of
    those women."""
    ind, ped = pop.individuals, pop.pedigree
    gen = np.asarray(ind.generation)
    by = np.rint(np.asarray(ind.attrs["birth_year"], dtype=float)).astype(int)
    sex = np.asarray(ped.sex) if getattr(ped, "sex", None) is not None else np.asarray(ind.sex)
    mother = np.asarray(ped.mother)
    kids = np.bincount(mother[mother >= 0], minlength=gen.size)
    K = R.ONS_COMPLETED_FAMILY_SIZE
    D = R.ONS_COMPLETED_DISTRIBUTION
    printed = np.array(sorted(D))
    out = {}
    for g in range(int(gen.max())):
        w = np.flatnonzero((gen == g) & (sex == 0))
        if not w.size:
            continue
        inr = (by[w] >= min(K)) & (by[w] <= max(K))
        if not inr.any():
            out[str(g)] = {"ons_coverage": 0.0}
            continue
        yw = by[w][inr]
        near = printed[np.abs(yw[:, None] - printed[None, :]).argmin(axis=1)]
        dist = np.mean([np.array(D[int(y)], float) / 100 for y in near], axis=0)
        k = kids[w][inr]
        out[str(g)] = {"ons_coverage": float(inr.mean()),
                       "k_ons": float(np.mean([K[int(y)] for y in yw])),
                       "ons_dist": dist.tolist(),
                       "sim_mean_in_range": float(k.mean()),
                       "sim_dist_in_range": [float(np.mean(k == 0)), float(np.mean(k == 1)), float(np.mean(k == 2)),
                                             float(np.mean(k == 3)), float(np.mean(k >= 4))]}
    return out


def _model(R, C, fit: str, gen_offset: tuple[int, float] | None = None):
    """Arm A of ``fit``; with ``gen_offset = (t, d)`` the ever-mating override of adults' generation
    ``t`` is replaced by the baseline's never-mated propensity with its peak shifted by ``d`` on the
    logit scale (the delivered fit's way (b), `run.WAYS`)."""
    from popstatgensim.profiles.mating_fit.fitted import fitted_model, fitted_profile, overrides_from_json

    m = fitted_model(fit, arm="A")
    if gen_offset is None:
        return m
    t, d = gen_offset
    F = fitted_profile(fit)
    A = F["arms"]["A"]
    par = MF.Parametrization(F["parametrization"])
    p = float(A["values"]["propensity_first.peak"])
    v = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + float(d))))
    ov = overrides_from_json(A["overrides"]) or {}
    ov = dict(ov)
    ov[str(int(t))] = {**ov.get(str(int(t)), {}),
                       "propensity_first": par.fields({**A["values"], "propensity_first.peak": v})["propensity_first"]}
    return m.replace(overrides=ov)


def delivered_offset(R, fit: str, t: int) -> float:
    """The logit shift of the never-mated propensity peak that reproduces ``fit``'s arm A override of
    adults' generation ``t`` (a grid search then a refinement on the table's distance)."""
    from popstatgensim.profiles.mating_fit.fitted import fitted_profile

    F = fitted_profile(fit)
    A = F["arms"]["A"]
    par = MF.Parametrization(F["parametrization"])
    target = np.array(A["overrides"][str(int(t))]["propensity_first"])
    p = float(A["values"]["propensity_first.peak"])

    def dist(d):
        v = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + d)))
        return float(np.sum((np.array(par.fields({**A["values"], "propensity_first.peak": v})["propensity_first"])
                             - target) ** 2))

    grid = np.linspace(-4, 4, 801)
    d0 = grid[int(np.argmin([dist(x) for x in grid]))]
    fine = np.linspace(d0 - 0.01, d0 + 0.01, 201)
    return float(fine[int(np.argmin([dist(x) for x in fine]))])


def recalibrate(R, C2, fit: str, t: int, ref_generations: int, scale: float, seed: int, iterations: int) -> dict:
    """The delivered fit's own rule for way (b), for adults' generation ``t`` only: the logit shift
    of its never-mated propensity peak such that its solved fertility level equals the mean of the
    adults' generations before the tail (the first ``ref_generations``); a secant iteration from
    the delivered shift (`run.calibrate_way`)."""
    d = delivered_offset(R, fit, t)
    hist, prev, slope = [], None, 1.5
    for it in range(int(iterations) + 1):
        pop = R.run_uk(C2, _model(R, C2, fit, (t, d)), scale, seed)
        nus = [e["mating"]["yearly"]["fertility_level"] for e in pop.log[1:]]
        ref = float(np.mean(nus[:int(ref_generations)]))
        lr = float(np.log(nus[t] / ref))
        hist.append({"iteration": it, "offset": d, "nu": nus, "nu_ref": ref, "log_ratio": lr})
        R.say(f"   recalibrate {fit} generation {t}: offset {d:.4f}, log(nu/nu_ref) {lr:+.4f}")
        if it == int(iterations) or abs(lr) < 0.005:
            break
        if prev is not None and abs(lr - prev[1]) > 0.005:
            s_ = -(d - prev[0]) / (lr - prev[1])
            if 0.2 < s_ < 20:
                slope = s_
        prev = (d, lr)
        d = float(np.clip(d + slope * lr, -4, 4))
    return {"delivered_offset": delivered_offset(R, fit, t), "offset": d, "history": hist}


def stage_last_step(R, C, a):
    L_ = C["last_step"]
    path = R.out_path(C, "last_step.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    res.setdefault("runs", {})
    gen55 = str(L_["generation"])
    models = [m for m in L_["models"] if m.get("fit")]

    def run(label, fit, last_step, gen_offset=None):
        ent = res["runs"].setdefault(label, {"fit": fit, "last_step": last_step, "gen_offset": gen_offset,
                                             "seeds": {}})
        if ent["last_step"] != last_step or ent.get("gen_offset") != gen_offset:
            ent.update(last_step=last_step, gen_offset=gen_offset, seeds={})
        for s in L_["seeds"]:
            if str(s) in ent["seeds"]:
                continue
            R.say(f"last_step {label} seed {s}")
            t0 = time.time()
            C2 = json.loads(json.dumps(C))
            C2["uk"]["last_step"] = last_step
            pop = R.run_uk(C2, _model(R, C2, fit, gen_offset), float(L_["scale"]), int(s))
            fam = R.family_reading(pop)
            ent["seeds"][str(s)] = {"family": {g: {k: v for k, v in d.items() if k in KEYS or k.endswith("_cap10")}
                                               for g, d in fam.items()},
                                    "ons": ons_reading(R, pop),
                                    "sizes": {str(g): int(np.sum(np.asarray(pop.individuals.generation) == g))
                                              for g in range(int(np.max(pop.individuals.generation)) + 1)},
                                    "seconds": round(time.time() - t0, 1)}
            R.write(C, "last_step.json", res)

    # (i) the current tail, first model: k_ONS of the 1955 generation, then the new step
    first = models[0]
    run(f"{first['name']}:current", first["fit"], None)
    ks = [v["ons"][gen55]["k_ons"] for v in res["runs"][f"{first['name']}:current"]["seeds"].values()]
    cov = [v["ons"][gen55]["ons_coverage"] for v in res["runs"][f"{first['name']}:current"]["seeds"].values()]
    k = float(np.mean(ks))
    step = round(k / 2.0, 4)
    res["k_ons"] = {"generation": int(gen55), "value": k, "by_seed": ks, "coverage": float(np.mean(cov)),
                    "last_step": step,
                    "how": "ONS completed family size (2018 release, Table 1 'Final') of each woman of the "
                           "generation born in 1920-1973, averaged (weights: women per birth year, as the "
                           "childlessness reading); last step = k_ONS / 2"}
    R.write(C, "last_step.json", res)
    R.say(f"last_step: k_ONS {k:.4f} (coverage {np.mean(cov):.4f}) -> last step {step}")
    for m in models:
        run(f"{m['name']}:current", m["fit"], None)
        run(f"{m['name']}:ons", m["fit"], step)
    # (iii) the new step with the 1955 generation's ever-mating override recalibrated by the
    #       delivered fit's own rule (way (b): its solved fertility level at the pre-tail level)
    if L_.get("recalibrate"):
        RC = L_["recalibrate"]
        C2 = json.loads(json.dumps(C))
        C2["uk"]["last_step"] = step
        for m in models:
            key = f"{m['name']}:ons_recal"
            rc = res.setdefault("recalibration", {}).get(m["name"])
            if rc is None or rc.get("last_step") != step:
                R.say(f"last_step recalibrate {m['name']}")
                rc = recalibrate(R, C2, m["fit"], int(L_["generation"]), int(RC["ref_generations"]),
                                 float(L_["scale"]), int(RC["seed"]), int(RC["iterations"]))
                rc["last_step"] = step
                res["recalibration"][m["name"]] = rc
                R.write(C, "last_step.json", res)
            run(key, m["fit"], step, [int(L_["generation"]), rc["offset"]])
    stage_last_step_report(R, C, a)


def _ms(vals, d=3):
    v = [x for x in vals if x is not None]
    if not v:
        return ""
    m = float(np.mean(v))
    return f"{m:.{d}f}" + (f" ({float(np.std(v, ddof=1)):.{d}f})" if len(v) > 1 else "")


def stage_last_step_report(R, C, a):
    L_ = C["last_step"]
    res = json.load(open(R.out_path(C, "last_step.json")))
    labels = list(res["runs"])
    kk = res.get("k_ons", {})
    gens = [str(g) for g in L_["report_generations"]]
    L = ["# The UK size tail's last step from completed family size (D-0230, D-0231): check (PROVISIONAL)", "",
         f"Reduced UK population (scale {L_['scale']}, seeds {L_['seeds']}), whole generations, no recruited "
         "cohort. Means over seeds, SD over seeds in brackets.", "",
         f"k_ONS of generation {kk.get('generation')}: {kk.get('value', float('nan')):.4f} "
         f"(by seed {', '.join(f'{x:.4f}' for x in kk.get('by_seed', []))}; share of its women born in "
         f"1920-1973: {kk.get('coverage', float('nan')):.4f}); new last step k_ONS / 2 = {kk.get('last_step')} "
         "(current: 0.868). " + kk.get("how", ""), ""]
    hdr = "| quantity | " + " | ".join(labels) + " |"
    sep = "|---" * (len(labels) + 1) + "|"
    for g in gens:
        L += [f"## Generation {g}", "", hdr, sep]

        def fam(k, d=3):
            return [_ms([s["family"].get(g, {}).get(k) for s in res["runs"][x]["seeds"].values()], d) for x in labels]

        def ons(k, i=None, d=3):
            out = []
            for x in labels:
                vs = [s["ons"].get(g, {}).get(k) for s in res["runs"][x]["seeds"].values()]
                if i is not None:
                    vs = [v[i] if v is not None else None for v in vs]
                out.append(_ms(vs, d))
            return out

        rows = [("generation size", [_ms([s["sizes"].get(g) for s in res["runs"][x]["seeds"].values()], 0) for x in labels]),
                ("next generation's size", [_ms([s["sizes"].get(str(int(g) + 1)) for s in res["runs"][x]["seeds"].values()], 0) for x in labels]),
                ("mean birth year (SD)", fam("birth_year_mean", 1)),
                ("childless, all women", fam("childless")),
                ("childless, women born in ONS years", fam("childless_ons")),
                ("ONS childless for those years", fam("ons_childless_target")),
                ("mean offspring, all women", fam("mean", 2)),
                ("mean, women born in ONS years", ons("sim_mean_in_range", d=2)),
                ("ONS completed family size for those years", ons("k_ons", d=3)),
                ("variance of offspring", fam("var", 2))]
        for i, lab in enumerate(("0", "1", "2", "3", "4+")):
            rows.append((f"share {lab}, women born in ONS years", ons("sim_dist_in_range", i)))
            rows.append((f"ONS share {lab} (nearest printed year)", ons("ons_dist", i)))
        rows += [("mother's age at a birth", fam("age_birth_mean", 2)),
                 ("B12 / B23 median, capped (months)", [
                     " / ".join(_ms([12 * s["family"].get(g, {}).get(f"{b}_median_cap10") for s in res["runs"][x]["seeds"].values()
                                     if s["family"].get(g, {}).get(f"{b}_median_cap10") is not None], 1) for b in ("B12", "B23"))
                     for x in labels])]
        for lab, cells in rows:
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    txt = "\n".join(L) + "\n"
    with open(R.out_path(C, "last_step_report.md"), "w") as f:
        f.write(txt)
    print(txt)
