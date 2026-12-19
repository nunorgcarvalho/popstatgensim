"""Why the 1955 generation's own parity factors cannot reach the ONS distribution (PROVISIONAL).

A diagnostic for `curve_1955.py`; nothing is fitted. At a fitted point (a fit of
``curve_1955.json``) and at probe points (the fit's free table with one factor pushed to its
bound), one UK run per seed, as in `curve_1955._run`, and for the women of adults' generation
``curve_1955.generation`` the routes by which a mother stops at one offspring:

- the age at her first birth (the age schedule closes the window);
- whether the union of her first birth separated before a second birth could follow (separation);
- whether she had a later union;
- the rest: in a continuing union, first birth before 35, and still no second birth (the
  parity factor, the spacing factor and the fecundity spread).

Also the shares 0 / 1 / 2 / 3 / 4+ at each point, and childlessness split into women never in a
union and women in a union without a birth. Aggregates only.

    python curve_1955_why.py --config config_capped.yaml --set out=<dir with curve_1955.json> \\
        --set curve_1955.fit=<profile .json> --fit <label> [--seeds 1 2 3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import curve_1955 as CV  # noqa: E402
import run as R  # noqa: E402

BANDS = ((0, 22), (22, 26), (26, 30), (30, 35), (35, 99))


def routes(pop, generation: int) -> dict:
    """Shares and the routes of stopping at one offspring for the women of ``generation``."""
    ped, ind, h = pop.pedigree, pop.individuals, pop.mate_history
    gen = np.asarray(ind.generation)
    mother, father = np.asarray(ped.mother), np.asarray(ped.father)
    sex = np.asarray(ped.sex) if getattr(ped, "sex", None) is not None else np.asarray(ind.sex)
    by = np.asarray(ind.attrs["birth_year"], dtype=float)
    bym = np.asarray(ind.attrs.get("birth_year_mating", ind.attrs["birth_year"]), dtype=float)
    n = gen.size
    women = np.flatnonzero((gen == generation) & (sex == 0))
    kids = np.bincount(mother[mother >= 0], minlength=n)
    has = np.flatnonzero(mother >= 0)
    # first and second birth year of each mother (mating calendar), the first child's father
    order = has[np.lexsort((bym[has], mother[has]))]
    m_sorted = mother[order]
    first_idx = np.full(n, -1)
    second_year = np.full(n, np.inf)
    start = np.r_[True, m_sorted[1:] != m_sorted[:-1]]
    first_idx[m_sorted[start]] = order[start]
    pos = np.flatnonzero(start)
    nxt = pos + 1
    ok = (nxt < m_sorted.size)
    ok[ok] &= m_sorted[nxt[ok]] == m_sorted[pos[ok]]
    second_year[m_sorted[pos[ok]]] = bym[order[nxt[ok]]]
    hf, hm = np.asarray(h.female), np.asarray(h.male)
    hfo, hse = np.asarray(h.formed, dtype=float), np.asarray(h.separated, dtype=float)
    # each woman's union with the first child's father (the earliest such), and her later unions
    sep_of = {}
    last_formed = np.full(n, -np.inf)
    np.maximum.at(last_formed, hf.astype(np.int64), hfo)
    for i in np.argsort(hfo, kind="stable"):
        f = int(hf[i])
        sep_of.setdefault((f, int(hm[i])), hse[i])
    w = women
    k = kids[w]
    out = {"women": int(w.size),
           "shares": [float(np.mean(k == j)) for j in range(4)] + [float(np.mean(k >= 4))]}
    # childlessness: never in a union, or in a union without a birth
    in_union = np.isfinite(last_formed[w])
    out["never_in_union"] = float(np.mean(~in_union))
    out["childless_if_in_union"] = float(np.mean(k[in_union] == 0)) if np.any(in_union) else None
    out["childless_from_union_without_birth"] = float(np.mean(in_union & (k == 0)))
    mothers = w[k >= 1]
    fi = first_idx[mothers]
    fy = bym[fi]
    age1 = fy - by[mothers]
    fa = father[fi]
    sep = np.array([sep_of.get((int(m), int(f)), np.nan) for m, f in zip(mothers, fa)])
    # the union of the first birth ended before a second birth (or without one)
    two = kids[mothers] >= 2
    sep_before = np.isfinite(sep) & (sep < np.where(two, second_year[mothers], np.inf))
    later = last_formed[mothers] > fy
    out["mothers"] = int(mothers.size)
    out["p_second"] = float(np.mean(two))
    out["by_age_at_first_birth"] = [
        {"band": f"{a}-{b - 1}" if b < 99 else f"{a}+", "share_of_mothers": float(np.mean((age1 >= a) & (age1 < b))),
         "p_second": float(np.mean(two[(age1 >= a) & (age1 < b)])) if np.any((age1 >= a) & (age1 < b)) else None}
        for a, b in BANDS]
    out["by_separation"] = {
        "share_separated_before_second": float(np.mean(sep_before)),
        "p_second_if_separated": float(np.mean(two[sep_before])) if np.any(sep_before) else None,
        "p_second_if_not": float(np.mean(two[~sep_before])) if np.any(~sep_before) else None}
    one = ~two
    late = age1 >= 35
    route = {"first_birth_35plus": late & one,
             "union_separated_after_first_birth": ~late & sep_before & one,
             "continuing_union_first_birth_under_35": ~late & ~sep_before & one}
    out["one_offspring_routes"] = {r: float(v.sum() / max(one.sum(), 1)) for r, v in route.items()}
    out["one_offspring_with_later_union"] = float(np.mean(later[one])) if np.any(one) else None
    out["mean_age_first_birth"] = float(np.mean(age1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--fit", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--probe_bound", type=float, nargs=2, default=[4.0, 0.05],
                    help="h1 pushed up to the first, h2 down to the second (the fit inputs' bounds)")
    a = ap.parse_args()
    C = R.load_config(a.config)
    for kv in a.set:
        key, val = kv.split("=", 1)
        *path, last = key.split(".")
        d = C
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    K = C["curve_1955"]
    res = json.load(open(R.out_path(C, "curve_1955.json")))
    f = res["fits"][a.fit]
    C2 = json.loads(json.dumps(C))
    C2["uk"]["last_step"] = float(K["last_step"])
    pts = {"fit": (f["curve"], f["shift"])}
    if f["curve"] and CV._free(f["curve"]):
        pts["h1_at_bound"] = ({**f["curve"], "fertility_by_parity.h1": a.probe_bound[0]}, f["shift"])
        pts["h2_at_bound"] = ({**f["curve"], "fertility_by_parity.h2": a.probe_bound[1]}, f["shift"])
    out = {"fit": a.fit, "generation": int(K["generation"]), "points": {}}
    for name, (curve, shift) in pts.items():
        rows = {}
        for s in a.seeds:
            pop = R.run_uk(C2, CV.model(R, C2, curve, shift), float(K["scale"]), int(s))
            rows[str(s)] = routes(pop, int(K["generation"]))
            R.say(f"why {name} seed {s}: shares {np.round(rows[str(s)]['shares'], 3).tolist()}")
        out["points"][name] = {"curve": curve, "shift": shift, "seeds": rows}
        R.write(C, f"curve_1955_why_{a.fit}.json", out)
    print(json.dumps({k: v["seeds"][str(a.seeds[0])] for k, v in out["points"].items()}, indent=1))


if __name__ == "__main__":
    main()
