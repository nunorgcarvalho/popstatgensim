"""PROVISIONAL UK fit of the yearly mating model: one driver, every stage from one config.

Stages (each writes JSON into the config's ``out``; ``all`` runs them in order and ``report``
prints the tables):

``baseline``  one rule set at constant size (stability terms on) fitted to England and Wales
              vital statistics for women born about 1900-1940 (``uk_1900_1940`` target set),
              generic founders; `profiles.mating_fit.fit_mating`. Writes ``baseline.json`` (a
              `MatingFitRecord`).
``anchor``    the founders' mean birth year that centers the cohort's generation on England
              and Wales births' 1941-1970 generation, measured on the UK population.
``ways``      three ways of meeting the tail's target sizes in the UK population: (a) the
              fertility level alone (soft size regulation's own solve), (b) the share who ever
              mate (per-generation offsets of the never-mated propensity), (c) parity progression
              (per-generation offsets of the parity factors); (b) and (c) are calibrated so the
              solved fertility level stays at its value above the tail. Cohort and population
              statistics of each.
``cohort``    the cohort-level fit of UK Biobank's relative rates (``--arm A`` founders'
              birth-year SD fixed at 6; ``--arm B`` the SD fitted, start 10, floor 8), over the
              deviation chosen from ``ways``.
``compare``   the rounds model (``uk.rounds_profile``'s mating) against both arms in the same
              UK population, same cohort scale and seeds: relative rates with seed spread,
              population statistics, N_e / N by generation, birth-year tables.
``costs``     seconds and peak memory per generation at the configured scales.

    OPENBLAS_CORETYPE=Haswell PYTHONPATH=src python validation/mating_fit_uk/run.py all \
        --config validation/mating_fit_uk/config.yaml

The UK population is the last ``uk.generations`` generations of ``population:uk_1900_1970@6``'s
run-in (the size curve's census above the tail, then England and Wales births), founders at
the first of them, for a cohort of ``uk.reference_cohort`` times the stage's ``scale``; the
pedigree classes through the third degree within the cohort need only the last six generations
(see the README). Aggregates only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")

import argparse      # noqa: E402
import copy          # noqa: E402
import json          # noqa: E402
import math          # noqa: E402
import resource      # noqa: E402
import sys           # noqa: E402
import time          # noqa: E402

import numpy as np   # noqa: E402
import yaml          # noqa: E402

from popstatgensim.profiles import mating_fit as MF   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                         # validation/
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "deep_time", "stage2"))
sys.path.insert(0, HERE)


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def load_config(path):
    with open(path) as f:
        C = yaml.safe_load(f)
    os.makedirs(C["out"], exist_ok=True)
    return C


def out_path(C, name):
    return os.path.join(C["out"], name)


def write(C, name, obj):
    p = out_path(C, name)
    _atomic_json(p, obj)
    say(f"wrote {p}")
    return p


def _atomic_json(p, obj):
    """Write JSON to ``p`` through a temporary file and a rename, so a concurrent job never
    reads a half-written file."""
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, p)


def src_path(C, name):
    """``name`` in the config's ``out``, else in its ``reuse`` directory (stages of an earlier
    output directory that this configuration shares, e.g. the baseline and the ways)."""
    p = out_path(C, name)
    if not os.path.exists(p) and C.get("reuse") and os.path.exists(os.path.join(C["reuse"], name)):
        return os.path.join(C["reuse"], name)
    return p


def read(C, name):
    with open(src_path(C, name)) as f:
        return json.load(f)


def _json_default(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def parametrization(C) -> MF.Parametrization:
    p = copy.deepcopy(MF.DEFAULT_PARAMETERS)
    p.update(copy.deepcopy(C.get("parametrization") or {}))
    return MF.Parametrization(p)


# -- baseline ------------------------------------------------------------------------------------

def baseline_problem(C) -> MF.MatingFitProblem:
    B = C["baseline"]
    T = MF.target_set(B["targets"])
    if B.get("trends", True):
        T = T.with_trends()
    S = MF.PopulationSetup(n=int(B["n"]), generations=int(B["generations"]))
    return MF.MatingFitProblem(
        parametrization=parametrization(C).with_values(B.get("fixed") or {}),
        inputs=tuple(B["inputs"]),
        populations=[MF.FitPopulation("UK", S, T)], mode="baseline", name=f"{C['name']}:baseline",
        settings=MF.FitSettings(seeds=tuple(B["seeds"]), max_nfev=int(B["max_nfev"]), workers=1,
                                final_seeds=tuple(B["final_seeds"]), final_n=int(B["final_n"])))


def stage_baseline(C, a):
    prob = baseline_problem(C)
    ck = out_path(C, "baseline.json")
    start = MF.MatingFitRecord.read(ck) if (a.resume and os.path.exists(ck)) else None
    rec = MF.fit_mating(prob, start=start, checkpoint=ck, log=say)
    rec.write(ck)
    for r in rec.table():
        say(f"  {r['id']:24s} target {r.get('target', float('nan')):9.4f} "
            f"fitted {r.get('fitted', float('nan')):9.4f} out-of-seed {r.get('out_of_seed', float('nan')):9.4f}")
    return rec


def baseline_values(C) -> dict:
    """Fitted baseline inputs (natural units). A record written before the birth-spacing input
    (2026-12-18) carries the former integer ``birth_gap``; it is read as the equivalent spacing
    inputs (1: ``fertility_year_after_birth`` 0, 0: 1; ``fertility_decay_after_birth`` 0)."""
    rec = MF.MatingFitRecord.read(src_path(C, "baseline.json"))
    v = dict(rec.fitted(0))
    if "birth_gap" in v:
        gap = int(v.pop("birth_gap"))
        if gap not in (0, 1):
            raise ValueError(f"baseline.json: birth_gap {gap} has no equivalent spacing inputs")
        v.update(fertility_year_after_birth=1.0 if gap == 0 else 0.0, fertility_decay_after_birth=0.0)
    return v


# -- the UK population ---------------------------------------------------------------------------

def uk_sizes(C, scale: float) -> tuple[int, dict[str, int], dict]:
    """``(founders, {generation: target size}, info)`` of the reduced UK run at ``scale``: the
    last ``uk.generations`` generations of the reference trajectory (``runin_census`` at
    ``reference_cohort / yield``), scaled."""
    from popstatgensim.founders import histories as H

    U = C["uk"]
    ny = int(round(U["reference_cohort"] / U["yield"]))
    tab = H.runin_census(U["curve"], int(U["runin"]), n_per_generation=ny,
                         handoff_ratio=float(U["ne_over_n"]), tail=int(U["tail"]),
                         tail_shape=U["tail_shape"])
    R, G = int(U["runin"]), int(U["generations"])
    if U.get("last_step") is not None:
        # the tail's last step set directly (D-0230, D-0231: N_last / N_previous = k_ONS / 2, the
        # 1955 generation's completed family size over 2); every earlier size as before
        tab = dict(tab)
        tab[R] = max(1, int(round(tab[R - 1] * float(U["last_step"]))))
    gens = list(range(R - G, R + 1))
    sizes = {str(g - gens[0]): max(2, int(round(tab[g] * scale))) for g in gens if g > R - G}
    n0 = max(2, int(round(tab[R - G] * scale)))
    info = {"reference_n_per_generation": ny, "runin_generations": gens,
            "first_tail_generation": G - int(U["tail"]) + 1, "last_step": U.get("last_step")}
    return n0, sizes, info


def uk_values(C, values: dict, *, sd: float, mean: float | None = None) -> dict:
    """Inputs of a UK run: the baseline's (or given) values, location matching on, the founders'
    birth-year spread ``sd`` and mean ``mean`` (default: the anchor's)."""
    v = {k: x for k, x in values.items()}
    v["affinity.location_width"] = float(C["uk"]["location_width"])
    v["founder_birth_year.sd"] = float(sd)
    if mean is not None:
        v["founder_birth_year.mean"] = float(mean)
    return v


def build_model(C, values: dict, overrides: dict | None = None):
    P = parametrization(C)
    m = P.build(values)
    if overrides:
        m = m.replace(overrides=overrides)
    return m


def overrides_for(C, values: dict, changes: dict[int, dict[str, float]]) -> dict:
    """``YearlyMating.overrides`` from ``{adults' generation: {input: value}}``: only the fields
    that differ from the base."""
    P = parametrization(C)
    base = P.fields(values)
    out = {}
    for t, ch in changes.items():
        f = P.fields({**values, **ch})
        diff = {k: v for k, v in f.items() if k not in base or not _same(v, base[k])}
        if diff:
            out[str(int(t))] = diff
    return out


def _same(a, b):
    try:
        r = a == b
        return bool(np.all(r)) if isinstance(r, np.ndarray) else bool(r)
    except Exception:       # noqa: BLE001
        return False


def run_uk(C, model, scale: float, seed: int):
    """The reduced UK population at ``scale`` with ``model`` (a `YearlyMating`, or None for the
    rounds model of ``uk.rounds_profile``: its mating and forward birth-year model)."""
    from popstatgensim import profiles
    from popstatgensim.population.size import SizeTrajectory
    from popstatgensim.simulation.population import Population
    from popstatgensim.study.spec import PhaseSpec

    U = C["uk"]
    n0, sizes, _ = uk_sizes(C, scale)
    ts = SizeTrajectory(sizes={g: int(s) for g, s in sizes.items()})
    if model is None:
        # the rounds model of uk.rounds_profile (@6) is @5's (same mating, ages, geography); @6
        # adds the size curve and coalescent founders, which the reduced run replaces by its own
        # sizes and independent founders, so @5's spec is used with those sizes
        P5 = profiles.population(U["profile"])
        ps = P5.spec(int(n0), int(seed), skip="pedigree_only")
        ps = ps.replace(target_sizes=ts, schedule=(PhaseSpec(generations=int(U["generations"])),))
    else:
        P5 = profiles.population(U["profile"])
        ps = P5.spec(int(n0), int(seed), skip="pedigree_only")
        ps = ps.replace(mating=model, target_sizes=ts, birth_years=None,
                        schedule=(PhaseSpec(generations=int(U["generations"])),))
    return Population.from_spec(ps)


UKB_YEAR_DECILES = (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971)
COHORT_KEYS = ("n", "PO", "FS", "deg2", "deg3", "deg2+3", "MZ", "related", "two_parent_ratio",
               "fs_groups", "fs_groups_3plus", "rdr_offspring",
               # degree 2 and 3 by pedigree relationship (per 10,000), and the absolute birth-year
               # gap of the cohort's degree-2 pairs (mean, SD, shares by bin)
               "deg2_HS", "deg2_AV", "deg2_GP", "deg2_other", "deg3_1C", "deg3_HAV", "deg3_other",
               "deg2_gap_mean", "deg2_gap_sd", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20_29",
               "deg2_gap_30p", "deg2_gap_20p")
DEG2_GAP_BINS = (("deg2_gap_0_9", 0, 10), ("deg2_gap_10_19", 10, 20), ("deg2_gap_20_29", 20, 30),
                 ("deg2_gap_30p", 30, np.inf), ("deg2_gap_20p", 20, np.inf))
# degree-2 pairs per 10,000 by relationship and birth-year gap bin (half siblings, aunt or uncle
# to niece or nephew, grandparent), and aunt/uncle pairs per 10,000 by the generation of their
# most recent common ancestors (the aunt's or uncle's parents)
SUB_GAP_BINS = (("0_9", 0, 10), ("10_19", 10, 20), ("20p", 20, np.inf))
DEG2_SUB_KEYS = tuple(f"deg2_{nm}_gap_{b}" for nm in ("HS", "AV", "GP") for b, _, _ in SUB_GAP_BINS)
AV_MRCA_KEYS = tuple(f"deg2_AV_mrca_{g}" for g in range(0, 9))
# the cohort's full-sibling pairs: absolute birth-year gap (whole years), as UK Biobank's FS pairs
FS_GAP_BINS = (("fs_gap_0_2", 0, 3), ("fs_gap_3_5", 3, 6), ("fs_gap_6_10", 6, 11), ("fs_gap_11p", 11, np.inf))
FS_GAP_KEYS = ("fs_gap_mean", "fs_gap_sd", "fs_gap_median") + tuple(k for k, _, _ in FS_GAP_BINS)
COHORT_KEYS = COHORT_KEYS + DEG2_SUB_KEYS + AV_MRCA_KEYS + FS_GAP_KEYS


def degree_detail(pop, fs, by) -> dict:
    """Degree-2 and degree-3 cohort pairs by pedigree relationship (per 10,000) and the
    degree-2 pairs' absolute birth-year gap."""
    from popstatgensim.cohort.relatedness import pair_types

    r = 1e4 / max(fs.n, 1)
    pi, pc = np.asarray(fs.pair_index), np.asarray(fs.pair_class)
    out = {}
    idx = np.unique(pi) if pi.size else pi
    gen = np.asarray(pop.individuals.generation)
    base = int(gen[idx].min()) - 5 if idx.size else None
    base = base if (base is not None and base >= 0) else None
    fsel = pc == "FS"
    if fsel.any():
        g = np.abs(by[pi[fsel, 0]] - by[pi[fsel, 1]])
        out["fs_gap_mean"] = float(g.mean())
        out["fs_gap_sd"] = float(g.std(ddof=1)) if g.size > 1 else float("nan")
        out["fs_gap_median"] = float(np.median(g))
        for k, lo, hi in FS_GAP_BINS:
            out[k] = float(np.mean((g >= lo) & (g < hi)))
    for deg, named in (("deg2", ("HS", "AV", "GP")), ("deg3", ("1C", "HAV"))):
        sel = pc == deg
        pt = (pair_types(pop.pedigree, pi[sel, 0], pi[sel, 1], base_generation=base)
              if sel.any() else {"label": np.zeros(0, str), "mrca_generation": np.zeros(0, int)})
        lab = np.asarray(pt["label"]).astype(str)
        for nm in named:
            out[f"{deg}_{nm}"] = float(np.sum(lab == nm)) * r
        out[f"{deg}_other"] = float(np.sum(~np.isin(lab, named))) * r
        if deg == "deg2":
            g = np.abs(by[pi[sel, 0]] - by[pi[sel, 1]])
            if g.size:
                out["deg2_gap_mean"] = float(g.mean())
                out["deg2_gap_sd"] = float(g.std(ddof=1)) if g.size > 1 else float("nan")
                for k, lo, hi in DEG2_GAP_BINS:
                    out[k] = float(np.mean((g >= lo) & (g < hi)))
            for nm in named:
                for b, lo, hi in SUB_GAP_BINS:
                    out[f"deg2_{nm}_gap_{b}"] = float(np.sum((lab == nm) & (g >= lo) & (g < hi))) * r
            mg = np.asarray(pt["mrca_generation"])
            for k in AV_MRCA_KEYS:
                out[k] = float(np.sum((lab == "AV") & (mg == int(k.rsplit("_", 1)[1])))) * r
    return out


def window_reading(pop, window=(1937, 1970)) -> dict:
    """Relatives per person among everyone born in the cohort's birth window (no ascertainment):
    a low-noise companion of the cohort rates. Degree-2 relatives by relationship and birth-year
    gap bin, full siblings, first cousins; per person in the window (each pair counted from both
    members, so per 10,000 pairs it is half of this times 10,000)."""
    from popstatgensim.population import relatives as R

    ped = pop.pedigree
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    who = np.flatnonzero((by >= window[0]) & (by <= window[1]))
    inw = np.zeros(by.size, bool)
    inw[who] = True
    n = max(who.size, 1)
    out = {"n": int(who.size)}
    for nm, fn in (("HS", R.half_siblings), ("AV", R.avuncular), ("GP", R.grandparent_grandchild),
                   ("FS", R.full_siblings), ("1C", R.first_cousins)):
        pr = fn(ped, who)
        pr = pr[inw[pr[:, 0]] & inw[pr[:, 1]]]
        # each relation once per unordered pair (symmetric functions may list both orders)
        pr = np.unique(np.sort(pr, axis=1), axis=0) if pr.size else pr.reshape(0, 2)
        g = np.abs(by[pr[:, 0]] - by[pr[:, 1]])
        out[nm] = 2.0 * pr.shape[0] / n
        if nm in ("HS", "AV", "GP"):
            for b, lo, hi in SUB_GAP_BINS:
                out[f"{nm}_gap_{b}"] = 2.0 * float(np.sum((g >= lo) & (g < hi))) / n
    d2 = out["HS"] + out["AV"] + out["GP"]
    out["deg2"] = d2
    for b, _, _ in SUB_GAP_BINS:
        out[f"deg2_gap_{b}"] = (sum(out[f"{nm}_gap_{b}"] for nm in ("HS", "AV", "GP")) / d2
                                if d2 > 0 else None)
    return out


#: Completed childlessness (share of women with no live birth by 45) by year of birth, England and
#: Wales: ONS, "Childbearing for women born in different years, England and Wales: 2018", Figure 4
#: ("By end of childbearing"; whole percents). Fit target of the childless share (user, 2026-12-16).
ONS_CHILDLESS = dict(zip(range(1920, 1974), (np.array([
    21, 18, 18, 16, 17, 17, 16, 16, 15, 15, 13, 14, 14, 13, 11, 12, 12, 12, 11, 12, 11, 11, 11, 12,
    11, 10, 9, 12, 11, 13, 14, 14, 14, 15, 16, 16, 17, 17, 18, 19, 19, 20, 20, 20, 20, 20, 20, 19,
    18, 18, 17, 18, 18, 19]) / 100).tolist()))
#: Completed family size (average live-born children per woman, births after the 45th birthday up
#: to 2018 included) by year of birth, England and Wales, 1920-1973: ONS, "Childbearing for women
#: born in different years, England and Wales: 2018" (published 4 December 2019; the release of
#: ONS_CHILDLESS, whose values are one minus its Table 2 at age 45), reference tables
#: cohortfertility2018final.xlsx, Table 1, column "Final" (copy in /n/groups/price/nuno/mating_sources/
#: ons_childbearing_cohortfertility2018final.xlsx). Sets the UK size tail's last step (D-0230, D-0231).
ONS_COMPLETED_FAMILY_SIZE = dict(zip(range(1920, 1974), [
    2.00, 2.05, 2.05, 2.10, 2.11, 2.12, 2.18, 2.20, 2.24, 2.26, 2.35, 2.34,
    2.34, 2.39, 2.42, 2.42, 2.40, 2.39, 2.39, 2.36, 2.36, 2.34, 2.29, 2.24,
    2.21, 2.19, 2.19, 2.08, 2.11, 2.08, 2.07, 2.04, 2.05, 2.05, 2.02, 2.02,
    2.02, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.93, 1.92, 1.91, 1.91, 1.91,
    1.92, 1.91, 1.91, 1.90, 1.89, 1.89,
]))
#: The completed distribution, percent of women with 0 / 1 / 2 / 3 / 4+ live-born children: the
#: same workbook, Table 3, block "45" (completion of childbearing), printed every fifth year of birth
#: and for 1973 (rows may not add to 100: rounding).
ONS_COMPLETED_DISTRIBUTION = {
    1920: (21, 21, 27, 16, 15), 1925: (17, 22, 28, 17, 16), 1930: (13, 18, 30, 19, 20),
    1935: (12, 15, 32, 21, 20), 1940: (11, 13, 36, 22, 18), 1945: (10, 14, 43, 21, 12),
    1950: (14, 13, 44, 20, 10), 1955: (16, 13, 41, 19, 11), 1960: (19, 12, 38, 20, 11),
    1965: (20, 13, 38, 19, 10), 1970: (17, 18, 37, 17, 10), 1973: (19, 18, 37, 16, 10),
}
#: Published birth intervals: Ni Bhrolchain (1987), Population Studies 41(1):103-125, Tables 3-5
#: (ever-married women, England and Wales, period life tables from the 1971 Census maternity
#: histories; intervals among women with the next birth within 10 years).
NI_BHROLCHAIN = {
    "median_months": {"B12": {1951: 34.4, 1956: 31.2, 1961: 29.0, 1966: 27.7, 1970.5: 29.1},
                      "B23": {1951: 34.9, 1956: 34.5, 1961: 32.2, 1966: 34.7, 1970.5: 34.5},
                      "B34": {1951: 36.4, 1956: 32.8, 1961: 31.7, 1966: 37.4, 1970.5: 33.2}},
    "iqr_months": {"B12": {1951: 33.6, 1961: 23.9, 1970.5: 20.8}, "B23": {1951: 42.7, 1961: 32.9, 1970.5: 38.1}},
    "share_60plus_months": {"B12": {1951: 0.211, 1970.5: 0.096}, "B23": {1951: 0.283, 1970.5: 0.258}},
}
INTERVAL_PERIOD = (1951, 1966)


def ordered_births(pop):
    """Each birth with a known mother, sorted by mother and year: ``(mother, child, year in the
    mother's calendar, recorded year)``."""
    ped = pop.pedigree
    ind = pop.individuals
    mother = np.asarray(ped.mother)
    by = np.asarray(ind.attrs["birth_year"], dtype=float)
    bym = np.asarray(ind.attrs.get("birth_year_mating", ind.attrs["birth_year"]), dtype=float)
    c = np.flatnonzero(mother >= 0)
    o = np.lexsort((bym[c], mother[c]))
    c = c[o]
    return mother[c], c, bym[c], by[c]


def interval_reading(pop, period=INTERVAL_PERIOD, cap=10.0) -> dict:
    """Birth intervals by order (B12: first to second birth, B23, B34) of every mother, for the
    intervals whose later birth's recorded year falls in ``period`` (as a period life table
    reads them), and at most ``cap`` years: count, mean, median and quartiles (whole-year
    smoothing, `outcomes.interval_quantile`), and the share of 5+ years (60+ months); the
    uncapped mean too."""
    from popstatgensim.population.outcomes import interval_quantile

    mo, _, ym, yr = ordered_births(pop)
    out = {}
    if mo.size == 0:
        return out
    start = np.r_[0, np.flatnonzero(mo[1:] != mo[:-1]) + 1]
    size = np.diff(np.r_[start, mo.size])
    for k, name in ((1, "B12"), (2, "B23"), (3, "B34")):
        ok = size > k
        a = start[ok] + k - 1
        gap = ym[a + 1] - ym[a]
        inp = (yr[a + 1] >= period[0]) & (yr[a + 1] <= period[1])
        g_all = gap[inp]
        g = g_all[g_all <= cap]
        if not g.size:
            continue
        q = [interval_quantile(g, p, whole_years=True)[0] for p in (0.25, 0.5, 0.75)]
        out[name] = {"n": int(g.size), "mean": float(g.mean()), "median": q[1], "q25": q[0], "q75": q[2],
                     "iqr": q[2] - q[0], "share_5plus": float(np.mean(g >= 5)),
                     "mean_uncapped": float(g_all.mean()), "share_capped_out": float(np.mean(g_all > cap))}
    return out


def ons_childless_target(years) -> tuple[float, float]:
    """The ONS completed childlessness averaged over women born in ``years`` (those in the
    published range), and the share of ``years`` in that range."""
    y = np.rint(np.asarray(years, dtype=float)).astype(int)
    inr = (y >= min(ONS_CHILDLESS)) & (y <= max(ONS_CHILDLESS))
    if not inr.any():
        return float("nan"), 0.0
    v = np.array([ONS_CHILDLESS[int(t)] for t in y[inr]])
    return float(v.mean()), float(inr.mean())


def family_reading(pop) -> dict:
    """Realized offspring-number distribution of each adults' generation (women: every woman of
    the generation, childless ones included) and the timing of their births (ages from the
    mother's recorded year and the children's years in the parents' calendar). Aggregates."""
    ped = pop.pedigree
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    mother = np.asarray(ped.mother)
    n = gen.size
    by = np.asarray(ind.attrs["birth_year"], dtype=float)
    bym = np.asarray(ind.attrs.get("birth_year_mating", ind.attrs["birth_year"]), dtype=float)
    sex = np.asarray(ped.sex) if getattr(ped, "sex", None) is not None else np.asarray(ind.sex)
    kids = np.bincount(mother[mother >= 0], minlength=n)
    has = mother >= 0
    age = np.full(n, np.nan)
    age[has] = bym[has] - by[mother[has]]
    first = np.full(n, np.inf)
    last = np.full(n, -np.inf)
    np.minimum.at(first, mother[has], age[has])
    np.maximum.at(last, mother[has], age[has])
    father = np.asarray(ped.father)
    # birth-year span of each full sibship (same mother and father; 2+ offspring)
    fs_first, fs_last, fs_n, fs_mother = {}, {}, {}, {}
    hc = np.flatnonzero(has & (father >= 0))
    if hc.size:
        key = mother[hc].astype(np.int64) * (n + 1) + father[hc]
        uk_, inv = np.unique(key, return_inverse=True)
        yrs = bym[hc]
        lo = np.full(uk_.size, np.inf)
        hi = np.full(uk_.size, -np.inf)
        np.minimum.at(lo, inv, yrs)
        np.maximum.at(hi, inv, yrs)
        cnt = np.bincount(inv, minlength=uk_.size)
        mom = (uk_ // (n + 1)).astype(np.int64)
        fs_span_by_gen = {}
        sel = cnt >= 2
        for gg in np.unique(gen[mom[sel]]):
            v = (hi - lo)[sel & (gen[mom] == gg)]
            fs_span_by_gen[int(gg)] = (float(v.mean()), float(v.std()), int(v.size))
    else:
        fs_span_by_gen = {}
    out = {}
    for g in range(int(gen.max())):
        w = np.flatnonzero((gen == g) & (sex == 0))
        if not w.size:
            continue
        k = kids[w]
        m = w[k > 0]
        m2 = w[k > 1]
        out[str(g)] = {
            "women": int(w.size), "childless": float(np.mean(k == 0)), "mean": float(k.mean()),
            "var": float(k.var()), "share_1": float(np.mean(k == 1)), "share_2": float(np.mean(k == 2)),
            "share_3": float(np.mean(k == 3)), "share_4": float(np.mean(k == 4)),
            "share_5p": float(np.mean(k >= 5)), "mean_mothers": float(k[k > 0].mean()) if m.size else None,
            "age_first": float(first[m].mean()) if m.size else None,
            "age_last": float(last[m].mean()) if m.size else None,
            "age_last_sd": float(last[m].std()) if m.size else None,
            "span_2plus": float((last[m2] - first[m2]).mean()) if m2.size else None,
            "span_2plus_sd": float((last[m2] - first[m2]).std()) if m2.size else None,
            # offspring born to mothers with 5+ offspring (share of the next generation)
            "offspring_in_5plus": float(k[k >= 5].sum() / max(k.sum(), 1)),
            "birth_year_mean": float(by[gen == g].mean())}
        # ages of the generation's women at their births (one value per birth)
        b = has & (gen == g + 1)
        ab = age[b][np.isin(mother[b], w)]
        if ab.size:
            out[str(g)].update({"age_birth_mean": float(ab.mean()), "age_birth_sd": float(ab.std()),
                                "births_35plus": float(np.mean(ab >= 35)),
                                "births_40plus": float(np.mean(ab >= 40))})
        if g in fs_span_by_gen:
            m_, s_, k_ = fs_span_by_gen[g]
            out[str(g)].update({"fs_span_mean": m_, "fs_span_sd": s_, "fs_sibships_2plus": k_})
        # childless share of the women born in the years ONS publishes, and ONS's value for them
        tgt, cov = ons_childless_target(by[w])
        if cov > 0:
            yw = np.rint(by[w])
            inr = (yw >= min(ONS_CHILDLESS)) & (yw <= max(ONS_CHILDLESS))
            out[str(g)].update({"childless_ons": float(np.mean(k[inr] == 0)), "ons_childless_target": tgt,
                                "ons_coverage": cov})
        out[str(g)]["birth_year_sd"] = float(by[w].std())
    # birth intervals of each generation's mothers by order (uncapped mean; capped median)
    from popstatgensim.population.outcomes import interval_quantile, interval_share_below
    mo_, _, ym_, _ = ordered_births(pop)
    if mo_.size:
        st_ = np.r_[0, np.flatnonzero(mo_[1:] != mo_[:-1]) + 1]
        sz_ = np.diff(np.r_[st_, mo_.size])
        for k_, name in ((1, "B12"), (2, "B23"), (3, "B34")):
            ok = sz_ > k_
            a = st_[ok] + k_ - 1
            gap, gm = ym_[a + 1] - ym_[a], gen[mo_[a]]
            for g in np.unique(gm):
                if str(int(g)) not in out:
                    continue
                v = gap[gm == g]
                vc = v[v <= 10]
                out[str(int(g))][f"{name}_mean"] = float(v.mean())
                out[str(int(g))][f"{name}_median_cap10"] = (interval_quantile(vc, 0.5, whole_years=True)[0]
                                                           if vc.size else None)
                # quartiles and shares under 1, 2 and 5 years (12, 24, 60 months) of the same
                # capped, whole-year-smoothed intervals (Ni Bhrolchain 1987 Tables 4 and 5)
                if vc.size:
                    for q_, lab in ((0.25, "q25"), (0.75, "q75")):
                        out[str(int(g))][f"{name}_{lab}_cap10"] = interval_quantile(vc, q_, whole_years=True)[0]
                    for t_ in (1, 2, 5):
                        out[str(int(g))][f"{name}_under{t_}_cap10"] = interval_share_below(vc, t_, whole_years=True)
                    out[str(int(g))][f"{name}_n_cap10"] = int(vc.size)
    return out


def cohort_reading(C, pop, seed: int, draws: int, scale: float, params: dict | None = None) -> list[dict]:
    """UK Biobank-like cohorts (``uk.ascertainment``, its parameters changed by ``params``)
    drawn from ``pop``: relative rates per 10,000 on pedigree classes, yield, birth-year
    deciles, generations."""
    from popstatgensim import profiles
    from popstatgensim.cohort.calibration import cohort_stats
    from popstatgensim.cohort.family_structure import family_structure

    A = profiles.ascertainment(C["uk"]["ascertainment"], **(params or {}))
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    latest = int((gen == gen.max()).sum())
    out = []
    for k in range(int(draws)):
        sc = A.sample(pop, seed=int(seed) * 1000 + 17 + k)
        fs = family_structure(sc.cohort, classify="pedigree")
        st = cohort_stats(fs)
        idx = np.asarray(sc.cohort.idx)
        row = {q: float(st[q]) for q in COHORT_KEYS if q in st}
        row["yield"] = float(st["n"]) / latest
        row.update(degree_detail(pop, fs, by))
        row["birth_year_deciles"] = np.quantile(by[idx], np.linspace(0, 1, 11)).round(2).tolist()
        g, c = np.unique(gen[idx], return_counts=True)
        row["by_generation"] = {str(int(a)): int(b) for a, b in zip(g, c)}
        out.append(row)
    return out


def mean_rows(rows: list[dict], keys=COHORT_KEYS + ("yield",)) -> dict:
    out = {}
    for q in keys:
        v = [r[q] for r in rows if q in r and r[q] is not None and not
             (isinstance(r[q], float) and math.isnan(r[q]))]
        if v:
            out[q] = float(np.mean(v))
            out[q + "_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
    return out


def pop_reading(C, pop, *, kin: bool = True, gaps: bool = True) -> dict:
    """Population statistics by generation (aggregates)."""
    from popstatgensim import quantities as Q
    from stage_d import ne_by_generation

    G = int(pop.generation)
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    out = {"sizes": [int((gen == g).sum()) for g in range(G + 1)],
           "birth_year": [[round(float(by[gen == g].mean()), 2), round(float(by[gen == g].std()), 2)]
                          for g in range(G + 1)]}
    ctx = Q.QuantityContext(pop, None)

    def series(text, gens):
        m = Q.evaluate(pop, None, [{"quantity": text, "on": {"generation": list(gens)}}], context=ctx)[0]
        from popstatgensim.profiles.mating_fit.evaluate import _rows
        tab: dict = {}
        for g, c, v, s in _rows(m):
            tab.setdefault(str(c), {})[str(g)] = v
        return tab

    out["offspring_female"] = series("offspring_distribution(; sex=female, se=none)", range(0, G))
    out["offspring_male"] = series("offspring_distribution(; sex=male, se=none)", range(0, G))
    out["mother_age"] = series("parent_age(; sex=female, which=all, se=none)", range(0, G))
    out["father_age"] = series("parent_age(; sex=male, which=all, se=none)", range(0, G))
    out["mate_age_gap"] = series("mate_age_gap(; se=none)", range(0, G))
    out["multi_mate_mothers"] = series("multi_mate_parents(; sex=female, se=none)", range(0, G))
    out["sibship"] = series("sibship()", range(1, G + 1))
    if kin:
        out["kin_per_person"] = series(
            "kin_counts(; classes=[full_siblings, half_siblings, aunts_uncles_any, cousins_any, "
            "degree_2, degree_3], se=none)", [G - 1, G - 2])
    out["ne"] = ne_by_generation(pop)
    out["family"] = family_reading(pop)
    out["window"] = window_reading(pop, tuple(C["uk"].get("window", (1937, 1970))))
    out["intervals"] = interval_reading(pop)
    logs = []
    for e in pop.log[1:]:
        y = ((e.get("mating") or {}).get("yearly")) or {}
        b = ((e.get("mating") or {}).get("birth_years")) or {}
        logs.append({"generation": e["generation"], "fertility_level": y.get("fertility_level"),
                     "ever_mated": y.get("ever_mated"), "target": y.get("target"),
                     "births": y.get("births"), "mother_gap_below_14": b.get("mother_gap_below_14"),
                     "sd": b.get("sd"), "lineage_weight": b.get("lineage_weight"),
                     "seconds": (e.get("timing") or {}).get("mating")})
    out["yearly_log"] = logs
    if gaps:
        from yearly_mating_scale import relative_gaps
        out["gaps"] = {str(g): relative_gaps(pop, g) for g in (G - 1, G - 2)}
    return out


def evaluate_uk(C, model, scale, seed, draws, *, kin=True, gaps=True, params=None) -> dict:
    t0 = time.time()
    pop = run_uk(C, model, scale, seed)
    t1 = time.time()
    rows = cohort_reading(C, pop, seed, draws, scale, params=params)
    pr = pop_reading(C, pop, kin=kin, gaps=gaps)
    return {"seed": seed, "scale": scale, "cohorts": rows, "cohort": mean_rows(rows),
            "population": pr, "run_s": t1 - t0, "read_s": time.time() - t1, "peak_gb": peak_gb()}


def nu_levels(ev) -> list[float]:
    return [r["fertility_level"] for r in ev["population"]["yearly_log"]]


# -- anchor --------------------------------------------------------------------------------------

def anchor_mean(C, values, sd, scale=0.05, seed=1) -> dict:
    """Founders' mean birth year that puts generation ``anchor.generation`` at ``anchor.year``:
    one run at a guess (the baseline's mean mother's age as the generation interval), then
    shifted by the miss (the run's interval is unchanged by a shift)."""
    A = C["uk"]["anchor"]
    g, year = int(A["generation"]), float(A["year"])
    L = float(values.get("_interval", 28.5))
    guess = year - g * L
    pop = run_uk(C, build_model(C, uk_values(C, values, sd=sd, mean=guess)), scale, seed)
    gen = np.asarray(pop.individuals.generation)
    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
    got = float(by[gen == g].mean())
    interval = (got - float(by[gen == 0].mean())) / g
    return {"mean": guess + (year - got), "guess": guess, "realized_at_guess": got,
            "interval": interval}


def stage_anchor(C, a):
    vals = baseline_values(C)
    out = {}
    for arm, sd in (("A", 6.0), ("B", 10.0)):
        out[arm] = anchor_mean(C, vals, sd)
        say(f"anchor arm {arm} (sd {sd}): founders' mean {out[arm]['mean']:.2f}, interval "
            f"{out[arm]['interval']:.2f}")
    write(C, "anchor.json", out)


def anchored(C, arm):
    return read(C, "anchor.json")[arm]["mean"]


# -- three ways of meeting the target sizes ------------------------------------------------------

WAYS = {
    "a_fertility": None,                                           # the solve alone
    "b_propensity": [("propensity_first.peak", "logit")],          # share who ever mate
    "c_parity": [("fertility_by_parity.h1", "log"), ("fertility_by_parity.h2", "log"),
                 ("fertility_by_parity.h3", "log")],               # parity progression
}


def _tr(t, v):
    if t == "identity":
        return float(v)
    return math.log(v / (1 - v)) if t == "logit" else math.log(v)


def _itr(t, x):
    if t == "identity":
        return float(x)
    return 1 / (1 + math.exp(-x)) if t == "logit" else math.exp(x)


def way_changes(base: dict, way, offsets: dict[int, float]) -> dict[int, dict[str, float]]:
    out = {}
    for t, d in offsets.items():
        out[t] = {name: _itr(tr, _tr(tr, float(base[name])) + d) for name, tr in way}
    return out


def calibrate_way(C, base, way, scale, seed, iterations, adults) -> dict:
    """Per-generation offsets of ``way`` (on its transformed scale) so that the solved fertility
    level of each tail generation's adults stays at its value above the tail (the mean of the
    adults' generations before ``adults``): a secant iteration per generation."""
    offs = {t: 0.0 for t in adults}
    hist = []
    prev = None
    slope = {t: 1.5 for t in adults}       # d offset / d log(nu ratio), first guess
    for it in range(int(iterations) + 1):
        ov = overrides_for(C, base, way_changes(base, way, offs))
        pop = run_uk(C, build_model(C, base, ov), scale, seed)
        nus = [e["mating"]["yearly"]["fertility_level"] for e in pop.log[1:]]
        ref = float(np.mean(nus[:min(adults)]))
        lr = {t: math.log(nus[t] / ref) for t in adults}
        hist.append({"iteration": it, "offsets": dict(offs), "nu": nus, "nu_ref": ref,
                     "log_ratio": lr})
        say(f"   iteration {it}: offsets {[round(offs[t], 3) for t in adults]}, log(nu/nu_ref) "
            f"{[round(lr[t], 3) for t in adults]}")
        if it == int(iterations):
            break
        if prev is not None:
            for t in adults:
                dl = lr[t] - prev[1][t]
                if abs(dl) > 0.01:
                    s = -(offs[t] - prev[0][t]) / dl
                    if 0.2 < s < 20:
                        slope[t] = s
        prev = (dict(offs), lr)
        offs = {t: float(np.clip(offs[t] + slope[t] * lr[t], -4, 4)) for t in adults}
    return {"offsets": offs, "history": hist}


def stage_ways(C, a):
    W = C["ways"]
    vals = baseline_values(C)
    base = uk_values(C, vals, sd=6.0, mean=anchored(C, "A"))
    G = int(C["uk"]["generations"])
    first_tail = uk_sizes(C, 1.0)[2]["first_tail_generation"]
    adults = list(range(first_tail - 1, G))       # adults whose offspring are the tail
    path = out_path(C, "ways.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {}
    for name, way in WAYS.items():
        if name in res and res[name].get("done"):
            continue
        say(f"way {name}")
        cal = None
        ov = None
        if way is not None:
            cal = calibrate_way(C, base, way, W["scale"], W["seeds"][0], W["iterations"], adults)
            ov = overrides_for(C, base, way_changes(base, way, cal["offsets"]))
        evs = [evaluate_uk(C, build_model(C, base, ov), W["scale"], s, W["draws"])
               for s in W["seeds"]]
        allrows = [r for e in evs for r in e["cohorts"]]
        res[name] = {"calibration": cal, "overrides": ov, "evaluations": evs,
                     "cohort": mean_rows(allrows), "seed_means": [e["cohort"] for e in evs],
                     "done": True}
        c = res[name]["cohort"]
        say(f"  {name}: " + ", ".join(f"{k} {c[k]:.1f}" for k in ("PO", "FS", "deg2", "deg3", "MZ", "related")))
        write(C, "ways.json", res)


# -- cohort-level fit ----------------------------------------------------------------------------

def cohort_params(C, arm) -> list[dict]:
    """The cohort fit's parameters: ``cohort_fit.parameters`` (shares of the tail's size change
    carried by a way of ``ways``: its calibrated per-generation offsets times the share), plus,
    in arm B, the founders' birth-year spread."""
    ps = [dict(p) for p in C["cohort_fit"]["parameters"]]
    if arm == "B":
        ps.append(dict(C["cohort_fit"]["arm_B_sd"], name="founder_sd", kind="sd"))
    return ps


def cohort_model(C, arm, theta: dict, ways: dict, base_vals: dict, anchors: dict):
    base, changes = cohort_changes(C, arm, theta, ways, base_vals, anchors)
    return base, overrides_for(C, base, changes)


def cohort_changes(C, arm, theta: dict, ways: dict, base_vals: dict, anchors: dict):
    """``(values, {adults' generation: {input: value}})`` of a cohort-fit point (before they are
    turned into overrides)."""
    sd = float(theta.get("founder_sd", 6.0))
    mean = anchors[arm]["mean"] if arm == "A" else anchor_for_sd(anchors, sd)
    base = uk_values(C, base_vals, sd=sd, mean=mean)
    if "remating" in theta:
        base = {**base, **remating_values(base_vals, float(theta["remating"]))}
    changes: dict[int, dict] = {}
    for p in C["cohort_fit"]["parameters"]:
        if p.get("kind") != "way_share":
            continue
        w = float(theta[p["name"]])
        way = WAYS[p["way"]]
        offs = {int(t): w * float(d) for t, d in ways[p["way"]]["calibration"]["offsets"].items()}
        for t, ch in way_changes(base, way, offs).items():
            changes.setdefault(t, {}).update(ch)
    return base, changes


# -- family-size shape levers (capped re-mating) ---------------------------------------------------

#: transform of each lever input on which a ``shift`` acts (the rest: log)
LEVER_TRANSFORMS = {"propensity_first.peak": "logit", "fertility_by_age.midpoint": "identity"}


def apply_lever(base: dict, changes: dict, lever: dict, weights: dict[int, float]) -> dict:
    """``changes`` with a lever applied at the adults' generations in ``weights``: ``set`` gives
    absolute values (``weights`` only selects the generations), ``shift`` adds ``weight * delta``
    on the input's transformed scale (`LEVER_TRANSFORMS`) to the value in force there (the
    baseline's, or a way's per-generation value)."""
    out = {int(t): dict(ch) for t, ch in changes.items()}
    for t, wgt in weights.items():
        if not wgt:
            continue
        ch = out.setdefault(int(t), {})
        for name, v in (lever.get("set") or {}).items():
            ch[name] = v
        for name, d in (lever.get("shift") or {}).items():
            tr = LEVER_TRANSFORMS.get(name, "log")
            cur = float(ch.get(name, base[name]))
            ch[name] = _itr(tr, _tr(tr, cur) + float(wgt) * float(d))
    return {t: ch for t, ch in out.items() if ch}


def stage_sensitivity(C, a):
    """Sensitivity of the cohort's relative rates to the shape of the offspring-number
    distribution (and the span of childbearing) of chosen adults' generations, at the
    re-mating factor and way-(b) share of ``sensitivity`` (arm A spread). Each point names a
    lever (``set``/``shift`` of inputs, `apply_lever`) and optionally its own generations;
    soft size regulation keeps each generation's mean at its target. Reads the cohort, the
    birth-window population and each generation's realized family sizes."""
    S = C["sensitivity"]
    ways, anchors, base_vals = read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C)
    theta = {"share_propensity": float(S["share_propensity"]), "remating": float(S["remating"])}
    base, changes = cohort_changes(C, "A", theta, ways, base_vals, anchors)
    path = out_path(C, "sensitivity.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for pt in S["points"]:
        name = pt["name"]
        spec = {k: v for k, v in pt.items() if k != "name"}
        old = res.get(name)
        if old and old.get("spec") == spec and len(old.get("evaluations", [])) >= len(S["seeds"]):
            continue
        gens = pt.get("generations", S["generations"])
        weights = ({int(t): float(w) for t, w in gens.items()} if isinstance(gens, dict)
                   else {int(t): 1.0 for t in gens})
        ch = apply_lever(base, changes, spec, weights)
        ov = overrides_for(C, base, ch)
        evs = (old or {}).get("evaluations", []) if (old and old.get("spec") == spec) else []
        for s in S["seeds"][len(evs):]:
            say(f"sensitivity {name} seed {s}")
            evs.append(evaluate_uk(C, build_model(C, base, ov), S["scale"], s, S["draws"],
                                   kin=False, gaps=False))
            rows = [r for e in evs for r in e["cohorts"]]
            res[name] = {"spec": spec, "theta": theta, "overrides": ov, "evaluations": evs,
                         "cohort": mean_rows(rows), "seed_means": [e["cohort"] for e in evs]}
            write(C, "sensitivity.json", res)
        c = res[name]["cohort"]
        say(f"  {name}: " + ", ".join(f"{k} {c.get(k, float('nan')):.1f}" for k in
                                      ("PO", "FS", "deg2", "deg3", "deg2_AV", "deg2_HS"))
            + f", gap 0-9 {c.get('deg2_gap_0_9', float('nan')):.3f}")


REMATING_INPUTS = ("separation.peak", "separation.long_run", "propensity_again.level")


def remating_values(base_vals: dict, k: float) -> dict:
    """The re-mating path: separation (peak and long-run rate) and the again-mating rate all
    times ``k`` (``k = 1`` is the baseline)."""
    return {n: float(base_vals[n]) * float(k) for n in REMATING_INPUTS}


def stage_multimate(C, a):
    """One-dimensional sensitivity of the cohort's rates to the share of mothers with offspring
    by two or more mates, moved along the re-mating path (``remating_values``): the path's
    factor for each share in ``multimate.shares`` is found at constant size (generic founders),
    then the UK cohort is read there."""
    M = C["multimate"]
    vals = baseline_values(C)
    B = C["baseline"]
    S = MF.PopulationSetup(n=int(B["n"]), generations=int(B["generations"]))
    T = MF.target_set(B["targets"])
    probe = {}
    for k in M["probe"]:
        v = {**vals, **remating_values(vals, k)}
        pop = MF.simulate(S, parametrization(C).build(v), int(B["seeds"][0]))
        r = MF.measure(pop, T.without_trends(), S, seed=int(B["seeds"][0]))
        probe[str(k)] = r.value
        say(f"  remating x{k}: multi-mate mothers {r.value['multi_mate_mothers']:.4f}, "
            f"childless {r.value['childless']:.3f}, separated by 15 {r.value['separated_by_15']:.3f}")
    ks = np.array([float(k) for k in probe])
    sh = np.array([probe[k]["multi_mate_mothers"] for k in probe])
    order = np.argsort(sh)
    anchors = read(C, "anchor.json")
    base = uk_values(C, vals, sd=6.0, mean=anchors["A"]["mean"])
    out = {"probe": probe, "points": []}
    for share in M["shares"]:
        k = float(np.interp(math.log(share), np.log(sh[order]), ks[order]))
        v = {**base, **remating_values(vals, k)}
        evs = [evaluate_uk(C, build_model(C, v), M["scale"], s, M["draws"], gaps=False)
               for s in M["seeds"]]
        rows = [r for e in evs for r in e["cohorts"]]
        mm = [e["population"]["multi_mate_mothers"].get("share", {}) for e in evs]
        out["points"].append({"target_share": share, "k": k, "cohort": mean_rows(rows),
                              "seed_means": [e["cohort"] for e in evs],
                              "uk_multi_mate_by_generation": mm,
                              "kin_per_person": [e["population"].get("kin_per_person") for e in evs],
                              "sibship": [e["population"]["sibship"] for e in evs]})
        c = mean_rows(rows)
        say(f"  share {share} (x{k:.2f}): " + ", ".join(f"{q} {c[q]:.1f}" for q in ("PO", "FS", "deg2", "deg3", "related")))
        write(C, "multimate.json", out)


def anchor_for_sd(anchors, sd):
    """The anchor depends on the spread only through the realized interval; interpolate between
    the two measured arms (A at 6, B at 10)."""
    a, b = anchors["A"], anchors["B"]
    w = (sd - 6.0) / 4.0
    return a["mean"] + w * (b["mean"] - a["mean"])


TARGET_SETS = {"v1": "cohort_targets", "v2_corrected": "cohort_targets_corrected",
               "v2_gap": "cohort_targets_corrected_gap"}
# cohort fits reported: (target set, re-mating capped at cohort_fit.cap_share of multi-mate mothers)
VARIANTS = {"v1": ("v1", False), "v2_corrected": ("v2_corrected", False),
            "v1_cap5": ("v1", True), "v2_corrected_cap5": ("v2_corrected", True),
            "v2_gap": ("v2_gap", False)}


def remating_cap(C) -> float:
    """The re-mating factor giving ``cohort_fit.cap_share`` multi-mate mothers (``multimate``)."""
    share = float(C["cohort_fit"].get("cap_share", 0.05))
    pts = read(C, "multimate.json")["points"]
    return float(next(p["k"] for p in pts if abs(p["target_share"] - share) < 1e-9))


def cohort_targets(C, which: str = "v1"):
    return {k: v for k, v in C[TARGET_SETS[which]].items()}


def cohort_cost(C, stats: dict, which: str = "v1") -> float:
    return float(sum(((stats[k] - t["value"]) / t["tolerance"]) ** 2
                     for k, t in cohort_targets(C, which).items() if t.get("use", "fit") == "fit"))


def design_points(ps) -> list[dict]:
    """A central composite design over the parameters' ranges: the center, the axial points
    and the corners (``1 + 2p + 2^p`` points)."""
    import itertools

    lo = np.array([p["bounds"][0] for p in ps], float)
    hi = np.array([p["bounds"][1] for p in ps], float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    pts = [np.zeros(len(ps))]
    for i in range(len(ps)):
        for s in (-1, 1):
            e = np.zeros(len(ps))
            e[i] = s
            pts.append(e)
    pts += [np.array(x, float) for x in itertools.product((-1, 1), repeat=len(ps))]
    return [{p["name"]: float(c[i] + h[i] * u[i]) for i, p in enumerate(ps)} for u in pts]


def quad_features(ps, theta_list):
    lo = np.array([p["bounds"][0] for p in ps], float)
    hi = np.array([p["bounds"][1] for p in ps], float)
    U = np.array([[(t[p["name"]] - (lo[i] + hi[i]) / 2) / ((hi[i] - lo[i]) / 2)
                   for i, p in enumerate(ps)] for t in theta_list])
    cols = [np.ones(len(U))] + [U[:, i] for i in range(U.shape[1])]
    names = ["1"] + [p["name"] for p in ps]
    for i in range(U.shape[1]):
        for j in range(i, U.shape[1]):
            cols.append(U[:, i] * U[:, j])
            names.append(f"{ps[i]['name']}*{ps[j]['name']}")
    return np.column_stack(cols), names


def stage_cohort(C, a):
    """Cohort-level fit of one arm (``--arm A`` or ``B``): evaluate a central composite design
    (common seeds), fit a quadratic response surface per statistic, minimize the targets' cost
    on it within the bounds, then evaluate the minimizer at the fit's seeds and at fresh seeds."""
    from scipy.optimize import minimize

    arm = a.arm or "A"
    F = C["cohort_fit"]
    ways = read(C, "ways.json")
    anchors = read(C, "anchor.json")
    base_vals = baseline_values(C)
    ps = cohort_params(C, arm)
    path = out_path(C, f"cohort_{arm}.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {"design": []}
    keys = [k for k in cohort_targets(C)]
    shard = getattr(a, "shard", None)
    if shard:                          # one Slurm job's share of the design (``--shard k/n``)
        k_, n_ = (int(x) for x in shard.split("/"))
        path = out_path(C, f"cohort_{arm}.shard{k_}of{n_}.json")
        res = json.load(open(path)) if os.path.exists(path) else {"design": []}
    else:                              # merge the shards' design points, if any
        import glob

        have = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
        for f in sorted(glob.glob(out_path(C, f"cohort_{arm}.shard*of*.json"))):
            for d in json.load(open(f))["design"]:
                if json.dumps(d["theta"], sort_keys=True) not in have:
                    res["design"].append(d)
                    have.add(json.dumps(d["theta"], sort_keys=True))
    done = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
    for i_, th in enumerate(design_points(ps)):
        if json.dumps(th, sort_keys=True) in done or (shard and i_ % n_ != k_):
            continue
        base, ov = cohort_model(C, arm, th, ways, base_vals, anchors)
        rows = []
        for sd_ in F["seeds"]:
            rows += cohort_reading(C, run_uk(C, build_model(C, base, ov), F["scale"], sd_), sd_,
                                   F["draws"], F["scale"])
        st = mean_rows(rows)
        res["design"].append({"theta": th, "cohort": st, "rows": rows, "cost": cohort_cost(C, st)})
        say(f"  design {th}: " + ", ".join(f"{k} {st[k]:.1f}" for k in keys) + f"; cost {cohort_cost(C, st):.2f}")
        write(C, os.path.basename(path), res)
    if shard:
        return
    for d in res["design"]:            # (re)summarize from the stored rows
        d["cohort"] = mean_rows(d["rows"])
    thetas = [d["theta"] for d in res["design"]]
    X, names = quad_features(ps, thetas)
    surf = {}
    for k in COHORT_KEYS + ("yield",):
        if k == "n" or not all(k in d["cohort"] for d in res["design"]):
            continue
        y = np.array([d["cohort"][k] for d in res["design"]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        surf[k] = {"coef": dict(zip(names, coef.tolist())),
                   "rmse": float(np.sqrt(np.mean(resid ** 2)))}
    res["surface"] = surf

    def predict(th):
        Xp, _ = quad_features(ps, [th])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    res.setdefault("best_by_targets", {})
    cap = remating_cap(C)
    for variant, (which, capped) in VARIANTS.items():
        if variant in res["best_by_targets"]:
            continue
        bounds = [(p["bounds"][0], min(p["bounds"][1], cap)) if (capped and p.get("kind") == "remating")
                  else tuple(p["bounds"]) for p in ps]

        def obj(u, which=which):
            return cohort_cost(C, predict({p["name"]: float(v) for p, v in zip(ps, u)}), which)

        best = None
        for d in res["design"]:
            x0 = [min(max(d["theta"][p["name"]], b[0]), b[1]) for p, b in zip(ps, bounds)]
            r = minimize(obj, x0, bounds=bounds, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        th = {p["name"]: float(v) for p, v in zip(ps, best.x)}
        base, ov = cohort_model(C, arm, th, ways, base_vals, anchors)
        say(f"  [{variant}] surface minimum {th}: predicted "
            + ", ".join(f"{k} {predict(th)[k]:.1f}" for k in keys))
        fit_rows = []
        if F.get("verify_at_fit_seeds", True):
            for sd_ in F["seeds"]:
                fit_rows += cohort_reading(C, run_uk(C, build_model(C, base, ov), F["scale"], sd_), sd_,
                                           F["draws"], F["scale"])
        fresh = [int(s) + 500 for s in F["seeds"]] + [int(F["seeds"][-1]) + 501]
        oos_evs = [evaluate_uk(C, build_model(C, base, ov), F["scale"], s, F["draws"]) for s in fresh]
        oos_rows = [r for e in oos_evs for r in e["cohorts"]]
        res["best_by_targets"][variant] = {
            "targets": which, "remating_capped_at": cap if capped else None, "theta": th, "predicted": predict(th), "values": base, "overrides": ov,
            "at_fit_seeds": mean_rows(fit_rows), "out_of_seed": mean_rows(oos_rows),
            "out_of_seed_seed_means": [e["cohort"] for e in oos_evs],
            "out_of_seed_population": [e["population"] for e in oos_evs],
            "fresh_seeds": fresh, "cost_out_of_seed": cohort_cost(C, mean_rows(oos_rows), which),
            "cost_out_of_seed_other": {w: cohort_cost(C, mean_rows(oos_rows), w) for w in TARGET_SETS}}
        o = res["best_by_targets"][variant]["out_of_seed"]
        say(f"  arm {arm} [{variant}] out of seed: " + ", ".join(f"{k} {o[k]:.1f}" for k in keys))
        write(C, f"cohort_{arm}.json", res)
    res["best"] = res["best_by_targets"]["v1"]
    write(C, f"cohort_{arm}.json", res)


def stage_cohort_both(C, a):
    for arm in ("A", "B"):
        a.arm = arm
        stage_cohort(C, a)


# -- comparison and costs ------------------------------------------------------------------------

def fitted_arm(C, arm):
    """``(values, overrides)`` of a fitted arm (``cohort_<arm>.json``)."""
    from popstatgensim.profiles.mating_fit.fitted import overrides_from_json

    d = read(C, f"cohort_{arm}.json")
    return d["best"]["values"], overrides_from_json(d["best"]["overrides"])


def stage_export(C, a):
    """Write the fitted profile (both arms, provisional) into the package's
    ``profiles/data/mating_fits/<name>.json`` (`mating_fit.fitted_model` loads it)."""
    from popstatgensim.profiles.mating_fit.fitted import FITTED_DIR, FITTED_SCHEMA

    arms = {}
    for arm in ("A", "B"):
        if not os.path.exists(out_path(C, f"cohort_{arm}.json")):
            continue
        d = read(C, f"cohort_{arm}.json")
        b = d["best"]
        arms[arm] = {"theta": b["theta"], "values": b["values"], "overrides": b["overrides"],
                     "founders_birth_year": [b["values"]["founder_birth_year.mean"],
                                             b["values"]["founder_birth_year.sd"]],
                     "cohort_out_of_seed": b["out_of_seed"], "fresh_seeds": b["fresh_seeds"],
                     "cohort_yield": b["out_of_seed"].get("yield"),
                     "surface": d.get("surface"),
                     "by_targets": {w: {k: bt.get(k) for k in ("theta", "values", "overrides",
                                                              "out_of_seed", "cost_out_of_seed")}
                                    for w, bt in d.get("best_by_targets", {}).items()}}
    doc = {"schema": FITTED_SCHEMA, "name": C["name"], "status": "provisional",
           "date": time.strftime("%Y-%m-%d"),
           "note": ("PROVISIONAL first UK fit of the yearly model: rerun after the "
                    "dispersal refit with validation/mating_fit_uk/run.py all. Arms A and B differ in "
                    "the founders' birth-year spread, an open user decision; neither is the default "
                    "by decision, default_arm only names the one a bare call loads. Each arm's top-level "
                    "values are the fit to targets:ukb_family_counts@1; by_targets also holds the fit "
                    "to the corrected @2 (excess-relatives participants' pairs removed)."),
           "default_arm": "A",
           "parametrization": parametrization(C).to_dict(),
           "setup": {"uk": C["uk"], "cohort_targets": C["cohort_targets"],
                     "driver": "validation/mating_fit_uk/run.py", "config": C},
           "anchor": read(C, "anchor.json"), "arms": arms,
           "baseline_record": MF.MatingFitRecord.read(out_path(C, "baseline.json")).to_dict()}
    os.makedirs(FITTED_DIR, exist_ok=True)
    p = os.path.join(FITTED_DIR, f"{C['name']}.json")
    with open(p, "w") as f:
        json.dump(doc, f, indent=1, default=_json_default)
    say(f"wrote {p}")


def stage_compare(C, a):
    K = C["compare"]
    path = out_path(C, "compare.json")
    res = json.load(open(path)) if (a.resume and os.path.exists(path)) else {}
    models = {"rounds": lambda: None}
    for arm in ("A", "B"):
        if os.path.exists(out_path(C, f"cohort_{arm}.json")):
            models[f"yearly_{arm}"] = (lambda arm=arm: build_model(C, *fitted_arm(C, arm)))
    for name, mk in models.items():
        res.setdefault(name, {})
        for s in K["seeds"]:
            if str(s) in res[name]:
                continue
            say(f"compare {name} seed {s}")
            res[name][str(s)] = evaluate_uk(C, mk(), K["scale"], s, K["draws"])
            write(C, "compare.json", res)
    summ = {}
    for name, by in res.items():
        evs = list(by.values())
        seed_means = [e["cohort"] for e in evs]
        summ[name] = {"mean": mean_rows([r for e in evs for r in e["cohorts"]]),
                      "seed_spread": {q: float(np.std([m[q] for m in seed_means], ddof=1))
                                      for q in COHORT_KEYS if len(seed_means) > 1 and q in seed_means[0]},
                      "run_s": float(np.mean([e["run_s"] for e in evs])),
                      "peak_gb": float(max(e["peak_gb"] for e in evs))}
    write(C, "compare_summary.json", summ)


def stage_costs(C, a):
    """Seconds and peak memory of one run per model at each configured scale (one process each,
    so the peak is the run's own)."""
    import subprocess

    out = {}
    path = out_path(C, "costs.json")
    if a.resume and os.path.exists(path):
        out = json.load(open(path))
    for scale in C["costs"]["scales"]:
        for name in ["rounds"] + [f"yearly_{x}" for x in ("A", "B")
                                  if os.path.exists(out_path(C, f"cohort_{x}.json"))]:
            if scale >= 1.0 and name not in C["costs"].get("full_size_models", [name]):
                continue
            lim = C["costs"].get("max_local_gb")
            meas = sorted((float(k.split("@")[1]), v["peak_gb"]) for k, v in out.items()
                          if k.startswith(name + "@") and "peak_gb" in v)
            if lim and scale >= 1.0 and len(meas) >= 2:
                (s0, m0), (s1, m1) = meas[0], meas[-1]
                pred = m1 + (m1 - m0) / (s1 - s0) * (scale - s1)
                if pred > float(lim):
                    out[f"{name}@{scale}"] = {"skipped": f"predicted peak {pred:.1f} GB (linear in "
                                              f"scale from {s0} and {s1}) over the local limit {lim} GB"}
                    say(f"cost run {name}@{scale} skipped: predicted {pred:.1f} GB")
                    write(C, "costs.json", out)
                    continue
            key = f"{name}@{scale}"
            if key in out:
                continue
            cmd = [sys.executable, __file__, "_cost", "--config", a.config, "--arm", f"{name},{scale}"] \
                + [x for kv in a.set for x in ("--set", kv)]
            say("cost run: " + key)
            r = subprocess.run(cmd, capture_output=True, text=True)
            line = [x for x in r.stdout.splitlines() if x.startswith("COST ")]
            out[key] = json.loads(line[-1][5:]) if line else {
                "error": f"exit {r.returncode}" + (" (killed: out of memory?)" if r.returncode in (-9, 137) else "")
                + ": " + r.stderr[-2000:]}
            write(C, "costs.json", out)


def stage_cost_one(C, a):
    name, scale = a.arm.split(",")
    scale = float(scale)
    model = None if name == "rounds" else build_model(C, *fitted_arm(C, name.split("_")[1]))
    t0 = time.time()
    pop = run_uk(C, model, scale, 1)
    wall = time.time() - t0
    per = [((e.get("timing") or {}).get("mating")) for e in pop.log[1:]]
    sizes = [int(x) for x in pop.individuals.generation_sizes]
    print("COST " + json.dumps({"wall_s": wall, "mating_s_by_generation": per, "sizes": sizes,
                                "s_per_generation": wall / max(1, len(sizes) - 1),
                                "peak_gb": peak_gb()}), flush=True)


#: ONS completed family size (mating.presets.ONS_FAMILY_SIZE), women born 1920-1940: the
#: per-cohort check of the adults of generation 6 (born around 1926, the k = 2 generation).
ONS_CHECK_NOTE = ("Check against ONS (Childbearing for women born in different years, 2018): women "
                  "born 1920-1940 (the adults of generation 6) were 11-21% childless (simple mean of the "
                  "cohorts 0.145; weighted to participants' mothers 0.175) with a mean of 2.0-2.4 children.")


# -- report --------------------------------------------------------------------------------------

def _f(v, d=1):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def _tail_series(ev_list, key, comp, gens):
    vals = []
    for g in gens:
        xs = [e["population"][key].get(comp, {}).get(str(g)) for e in ev_list]
        xs = [x for x in xs if x is not None]
        vals.append(float(np.mean(xs)) if xs else None)
    return vals


def stage_report(C, a):
    """Markdown tables of every stage that has run (printed and written to ``report.md``)."""
    L = []
    T = cohort_targets(C)
    keys = ["PO", "FS", "deg2", "deg3", "MZ", "related"]
    if os.path.exists(out_path(C, "baseline.json")):
        rec = MF.MatingFitRecord.read(out_path(C, "baseline.json"))
        L += ["## Baseline (constant size)", "",
              "| target | value | tolerance | fitted | out-of-seed (SD over seeds) | z out-of-seed | use |",
              "|---|---|---|---|---|---|---|"]
        for r in rec.table():
            L.append(f"| {r['id']} | {r['target']:.4g} | {r['tolerance']:.3g} | {_f(r.get('fitted'), 4)} | "
                     f"{_f(r.get('out_of_seed'), 4)} ({_f(r.get('out_of_seed_sd'), 4)}) | "
                     f"{_f(r.get('out_of_seed_z'), 2)} | {r['use']} |")
        L += ["", "Fitted inputs: " + ", ".join(f"{k} = {v:.4g}" for k, v in rec.doc["inputs"][0]["fitted"].items()), ""]
        L += ["| input | value | SE (transformed) | identified | moves most |", "|---|---|---|---|---|"]
        for r in rec.doc.get("sensitivity") or []:
            mv = ", ".join(f"{m['target']} {m['d_stat_dx']:+.3g}" for m in (r.get("moves") or []))
            iv = r.get("interval")
            L.append(f"| {r.get('parameter')} | {_f(r.get('value'), 4)}"
                     + (f" ({iv[0]:.3g}-{iv[1]:.3g})" if iv else "")
                     + f" | {_f(r.get('se_x'), 3)} | {r.get('identified')} | {mv} |")
        L.append("")
    if os.path.exists(out_path(C, "ways.json")):
        W = read(C, "ways.json")
        G = int(C["uk"]["generations"])
        L += ["## Three ways of meeting the tail's sizes (arm A spread, scale "
              f"{C['ways']['scale']}, seeds {C['ways']['seeds']}, {C['ways']['draws']} cohorts each)", "",
              "| way | " + " | ".join(keys) + " | yield |", "|---" * (len(keys) + 2) + "|",
              "| UK Biobank | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | |",
              "| UK Biobank, excess-relatives excluded (draft v2) | "
              + " | ".join(_f(cohort_targets(C, "v2_corrected")[k]["value"]) for k in keys) + " | |"]
        for name, r in W.items():
            c = r["cohort"]
            L.append(f"| {name} | " + " | ".join(f"{_f(c.get(k))} ({_f(c.get(k + '_sd'))})" for k in keys)
                     + f" | {_f(c.get('yield'), 4)} |")
        gens = list(range(0, G))
        L += ["", "Per adults' generation (0 = founders; tail made by adults 2-7): childless women, "
              "offspring per woman, ever mated, fertility level, full siblings per child (of the next generation)", ""]
        for name, r in W.items():
            ev = r["evaluations"]
            ch = _tail_series(ev, "offspring_female", "0", gens)
            mn = _tail_series(ev, "offspring_female", "mean", gens)
            fsp = _tail_series(ev, "sibship", "fs_per", [g + 1 for g in gens])
            em = [float(np.mean([e["population"]["yearly_log"][g]["ever_mated"] for e in ev])) for g in gens]
            nu = [float(np.mean([e["population"]["yearly_log"][g]["fertility_level"] for e in ev])) for g in gens]
            L.append(f"- {name}: childless {[_f(x, 3) for x in ch]}; mean {[_f(x, 2) for x in mn]}; "
                     f"ever mated {[_f(x, 3) for x in em]}; nu {[_f(x, 3) for x in nu]}; FS per child {[_f(x, 2) for x in fsp]}")
            if r.get("calibration"):
                L.append(f"  calibration: log(nu / nu above the tail) at the last iteration "
                         f"{[round(x, 3) for x in r['calibration']['history'][-1]['log_ratio'].values()]}")
                L.append(f"  offsets {[round(x, 3) for x in r['calibration']['offsets'].values()]}")
        L += ["", ONS_CHECK_NOTE, ""]
    if os.path.exists(out_path(C, "multimate.json")):
        M = read(C, "multimate.json")
        L += ["## Multi-partner fertility (re-mating path, arm A, no tail deviation)", "",
              "probe at constant size: " + "; ".join(
                  f"x{k}: multi-mate {v['multi_mate_mothers']:.3f}, childless {v['childless']:.3f}, "
                  f"separated by 15 {v['separated_by_15']:.3f}" for k, v in M["probe"].items()), "",
              "| multi-mate share (k) | " + " | ".join(keys) + " | half siblings per person (gen 7) |",
              "|---" * (len(keys) + 2) + "|"]
        for pt in M["points"]:
            c = pt["cohort"]
            hs = np.mean([k_["half_siblings"]["7"] for k_ in pt["kin_per_person"] if k_])
            L.append(f"| {pt['target_share']} (x{pt['k']:.2f}) | "
                     + " | ".join(f"{_f(c.get(k))} ({_f(c.get(k + '_sd'))})" for k in keys) + f" | {hs:.3f} |")
        L.append("")
    for arm in ("A", "B"):
        if not os.path.exists(out_path(C, f"cohort_{arm}.json")):
            continue
        R_ = read(C, f"cohort_{arm}.json")
        L += [f"## Cohort fit, arm {arm}", "", "| design point | " + " | ".join(keys) + " | cost |",
              "|---" * (len(keys) + 2) + "|"]
        for d in R_["design"]:
            L.append(f"| {', '.join(f'{k}={v:.2f}' for k, v in d['theta'].items())} | "
                     + " | ".join(_f(d["cohort"].get(k)) for k in keys) + f" | {d['cost']:.2f} |")
        for which, b in (R_.get("best_by_targets") or {}).items():
            L.append(f"[fit to {which}]")
            L += ["", f"Best {b['theta']}: predicted " + ", ".join(f"{k} {_f(b['predicted'].get(k))}" for k in keys)
                  + "; at fit seeds " + ", ".join(f"{k} {_f(b['at_fit_seeds'].get(k))}" for k in keys)
                  + "; out of seed " + ", ".join(f"{k} {_f(b['out_of_seed'].get(k))}" for k in keys)
                  + f"; cost out of seed {b['cost_out_of_seed']:.2f}", ""]
            L.append("Surface (linear terms, units per half range): " + "; ".join(
                f"{k}: " + ", ".join(f"{n} {v:+.1f}" for n, v in R_["surface"][k]["coef"].items()
                                     if n != "1" and "*" not in n) for k in keys if k in R_["surface"]))
            L.append("")
    L += _variant_report(C)
    if os.path.exists(out_path(C, "compare_summary.json")):
        S = read(C, "compare_summary.json")
        L += [f"## Comparison (scale {C['compare']['scale']}, seeds {C['compare']['seeds']})", "",
              "| model | " + " | ".join(keys) + " | yield | cohort n |", "|---" * (len(keys) + 3) + "|",
              "| UK Biobank | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | | |",
              "| UK Biobank, excess-relatives excluded (draft v2) | "
              + " | ".join(_f(cohort_targets(C, "v2_corrected")[k]["value"]) for k in keys) + " | | |"]
        for name, r in S.items():
            m, sp = r["mean"], r["seed_spread"]
            L.append(f"| {name} | " + " | ".join(f"{_f(m.get(k))} ({_f(sp.get(k))})" for k in keys)
                     + f" | {_f(m.get('yield'), 4)} | {_f(m.get('n'), 0)} |")
        L.append("")
    if os.path.exists(out_path(C, "costs.json")):
        K = read(C, "costs.json")
        L += ["## Costs (one core)", "", "| run | s per generation | wall s | peak GB | sizes |", "|---|---|---|---|---|"]
        for k, r in K.items():
            if "error" in r or "skipped" in r:
                L.append(f"| {k} | {r.get('skipped') or r.get('error', 'error')[:200]} | | | |")
                continue
            L.append(f"| {k} | {r['s_per_generation']:.1f} | {r['wall_s']:.0f} | {r['peak_gb']:.2f} | "
                     f"{r['sizes'][0]}-{max(r['sizes'])} |")
    txt = "\n".join(L)
    print(txt)
    with open(out_path(C, "report.md"), "w") as f:
        f.write(txt + "\n")


UKB_DEG2_GAP = {"deg2_gap_0_9": 0.307, "deg2_gap_10_19": 0.432, "deg2_gap_20_29": 0.261,
                "deg2_gap_30p": 0.0001, "deg2_gap_mean": 14.31, "deg2_gap_sd": 7.34}
DETAIL = ["deg2_HS", "deg2_AV", "deg2_GP", "deg2_other", "deg3_1C", "deg3_HAV", "deg3_other"]
GAPS = ["deg2_gap_mean", "deg2_gap_sd", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20_29", "deg2_gap_30p"]


def _pop_mean(pops, path, default=None):
    vals = []
    for p in pops:
        x = p
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
            if x is None:
                break
        if x is not None:
            vals.append(float(x))
    return float(np.mean(vals)) if vals else default


def _variant_report(C) -> list[str]:
    """Every arm's cohort fits (variants: target set, re-mating free or capped) out of seed, the
    degree-2/3 decomposition and degree-2 birth-year gaps beside rounds and UK Biobank, and the
    birth-year tables."""
    rows = []
    for arm in ("A", "B"):
        if os.path.exists(out_path(C, f"cohort_{arm}.json")):
            for v, b in (read(C, f"cohort_{arm}.json").get("best_by_targets") or {}).items():
                rows.append((arm, v, b))
    if not rows:
        return []
    keys = ["PO", "FS", "deg2", "deg3", "related"]
    L = ["## Cohort fits by variant (out of seed: fresh seeds, mean over seeds and draws; SD over draws)", "",
         "Variants: v1 = UK Biobank as published; v2_corrected = excess-relatives pairs removed; "
         "_cap5 = re-mating bounded at 5% multi-mate mothers; v2_gap = v2 plus the degree-2 "
         "birth-year gap bins.", "",
         "| arm | variant | share_propensity | remating | founder SD | multi-mate mothers (gen 6) | "
         + " | ".join(keys) + " | cost v1 | cost v2 | cost v2+gap |", "|---" * (len(keys) + 9) + "|"]
    for name in ("v1", "v2_corrected"):
        T = cohort_targets(C, name)
        L.append(f"| UK Biobank | {name} | | | | | " + " | ".join(_f(T[k]["value"]) for k in keys) + " | | | |")
    for arm, v, b in rows:
        th, o, pops = b["theta"], b["out_of_seed"], b.get("out_of_seed_population") or []
        mm = _pop_mean(pops, ["multi_mate_mothers", "share", "6"])
        co = b.get("cost_out_of_seed_other", {})
        L.append(f"| {arm} | {v} | {_f(th.get('share_propensity'), 2)} | {_f(th.get('remating'), 2)} | "
                 f"{_f(th.get('founder_sd', 6.0), 2)} | {_f(mm, 3)} | "
                 + " | ".join(f"{_f(o.get(k))} ({_f(o.get(k + '_sd'))})" for k in keys)
                 + f" | {_f(co.get('v1'), 2)} | {_f(co.get('v2_corrected'), 2)} | {_f(co.get('v2_gap'), 2)} |")
    S = read(C, "compare_summary.json") if os.path.exists(out_path(C, "compare_summary.json")) else {}
    L += ["", "### Degree 2 and 3 by relationship (per 10,000) and the degree-2 pairs' birth-year gap", "",
          "| source | " + " | ".join(DETAIL + GAPS) + " |", "|---" * (len(DETAIL) + len(GAPS) + 1) + "|",
          "| UK Biobank (excess removed; no subtype labels) | " + " | ".join("" for _ in DETAIL) + " | "
          + " | ".join(_f(UKB_DEG2_GAP[k], 3) for k in GAPS) + " |"]
    for name, r in S.items():
        m = r["mean"]
        L.append(f"| compare: {name} (v1 fit for yearly) | " + " | ".join(_f(m.get(k)) for k in DETAIL) + " | "
                 + " | ".join(_f(m.get(k), 3) for k in GAPS) + " |")
    for arm, v, b in rows:
        o = b["out_of_seed"]
        L.append(f"| arm {arm} {v} | " + " | ".join(_f(o.get(k)) for k in DETAIL) + " | "
                 + " | ".join(_f(o.get(k), 3) for k in GAPS) + " |")
    L += ["", "### Birth years (out of seed, generation 7 = cohort's main generation, 6 = its parents)", ""]
    for arm, v, b in rows:
        if v not in ("v1", "v2_corrected"):
            continue
        pops = b.get("out_of_seed_population") or []
        g = {}
        for gen in ("7", "6"):
            for cls in ("mother_offspring", "father_offspring", "full_siblings", "half_siblings",
                        "avuncular", "grandparent_grandchild", "first_cousins"):
                for st in ("mean", "mean_abs", "sd", "below_14"):
                    val = _pop_mean(pops, ["gaps", gen, cls, st])
                    if val is not None:
                        g[(gen, cls, st)] = val
        L.append(f"- arm {arm} {v}: " + "; ".join(
            f"gen {gen} {cls} {st} {val:.3g}" for (gen, cls, st), val in g.items()))
    if os.path.exists(out_path(C, "compare.json")):
        L += ["", "Cohort birth-year deciles (compare stage; yearly arms at their v1 fit)", "",
              "| source | " + " | ".join(f"q{10 * i}" for i in range(11)) + " |", "|---" * 12 + "|"]
        L.append("| UK Biobank | " + " | ".join(str(x) for x in C["uk"].get("ukb_year_quantiles", [])) + " |")
        for name, by in read(C, "compare.json").items():
            dec = np.mean([r["birth_year_deciles"] for e in by.values() for r in e["cohorts"]], axis=0)
            L.append(f"| {name} | " + " | ".join(f"{x:.1f}" for x in dec) + " |")
    return L


def _seed_sd(seed_means, k):
    v = [m[k] for m in seed_means if m.get(k) is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def _evals_mean(evs, path):
    return _pop_mean([e["population"] for e in evs], path)


def evaluation_rows(name, cohort, seed_means, evs, gens=(4, 5)) -> list[str]:
    """One row each of the four tables of a capped-fit report (rates, decomposition and gaps,
    birth-window population, families of the lever generations) for an evaluated point."""
    c = cohort
    r1 = (f"| {name} | " + " | ".join(f"{_f(c.get(k))} ({_f(_seed_sd(seed_means, k))})"
                                     for k in ("PO", "FS", "deg2", "deg3")) + " |")
    r2 = (f"| {name} | " + " | ".join(_f(c.get(k)) for k in ("deg2_HS", "deg2_AV", "deg2_GP", "deg2_other",
                                                          "deg3_1C", "deg3_HAV", "deg3_other"))
          + " | " + " | ".join(_f(c.get(k), 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p"))
          + f" | {_f(c.get('deg2_gap_mean'))} | {_f(c.get('deg2_AV_gap_0_9'))} | {_f(c.get('deg2_HS_gap_0_9'))} |")
    w = {k: _evals_mean(evs, ["window", k]) for k in
         ("deg2", "HS", "AV", "AV_gap_0_9", "HS_gap_0_9", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p",
          "FS", "1C")}
    r3 = (f"| {name} | " + " | ".join(_f(w[k], 3) for k in ("deg2", "HS", "AV", "AV_gap_0_9", "HS_gap_0_9"))
          + " | " + " | ".join(_f(w[k], 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p"))
          + f" | {_f(w['FS'], 2)} | {_f(w['1C'], 2)} |")
    cells = []
    for g in gens:
        f = {k: _evals_mean(evs, ["family", str(g), k]) for k in
             ("childless", "mean", "var", "share_5p", "age_last", "span_2plus")}
        cells.append(f"{_f(f['childless'], 3)} / {_f(f['mean'], 2)} / {_f(f['var'], 2)} / "
                     f"{_f(f['share_5p'], 3)} / {_f(f['age_last'], 1)} / {_f(f['span_2plus'], 1)}")
    ne = []
    for g in range(4, 9):
        v = [x["Ne_over_N"] for e in evs for x in (e["population"].get("ne") or []) if x.get("g") == g]
        ne.append(float(np.mean(v)) if v else None)
    ch6 = _evals_mean(evs, ["family", "6", "childless"])
    s = []
    for g in (4, 5, 6):
        v = [e["population"]["yearly_log"][g].get("lineage_weight") for e in evs]
        s.append(float(np.mean(v)) if all(x is not None for x in v) else None)
    yrs = [float(np.mean([e["population"]["birth_year"][g][0] for e in evs])) for g in (6, 7)]
    dec = np.mean([r["birth_year_deciles"] for e in evs for r in e["cohorts"]], axis=0)
    r4 = (f"| {name} | " + " | ".join(cells) + f" | {_f(ch6, 3)} | "
          + ", ".join(_f(x, 2) for x in ne) + " | " + ", ".join(_f(x, 2) for x in s)
          + f" | {yrs[0]:.1f}, {yrs[1]:.1f} | {dec[1]:.0f}/{dec[5]:.0f}/{dec[9]:.0f} |")
    return [r1, r2, r3, r4]


TABLE_HEADS = [
    ["| point | PO (seed SD) | FS | deg2 | deg3 |", "|---|---|---|---|---|"],
    ["| point | HS | AV | GP | deg2 other | 1C | half AV | deg3 other | gap 0-9 | 10-19 | 20+ | mean gap | AV 0-9 | HS 0-9 |",
     "|---" * 14 + "|"],
    ["| point | deg2 per person | HS | AV | AV 0-9 | HS 0-9 | gap 0-9 | 10-19 | 20+ | FS per person | 1C per person |",
     "|---" * 11 + "|"],
    ["| point | gen 4 women: childless / mean / var / 5+ / age at last birth / span (2+ offspring) | gen 5 (same) | "
     "gen 6 childless | N_e/N gens 4-8 | lineage weight s, adults 4/5/6 | mean birth year gens 6, 7 | "
     "cohort birth year q10/q50/q90 |", "|---" * 8 + "|"]]
TABLE_TITLES = ["Cohort rates per 10,000 (pedigree classes; mean over seeds and draws, SD over seed means)",
                "Degree 2 and 3 by relationship (per 10,000) and degree-2 birth-year gaps (shares; AV 0-9 and "
                "HS 0-9 per 10,000)",
                "Everyone born 1937-1970 (no ascertainment): relatives per person, degree-2 gap shares",
                "Families of the lever generations (women), childlessness of generation 6, N_e/N, birth years"]


def tables_report(points: list[tuple[str, dict, list, list]], gens=(4, 5)) -> list[str]:
    """The four tables of `evaluation_rows` for ``(name, cohort, seed_means, evaluations)``."""
    rows = [[], [], [], []]
    for name, c, sm, evs in points:
        for i, x in enumerate(evaluation_rows(name, c, sm, evs, gens)):
            rows[i].append(x)
    L = []
    for i in range(4):
        L += [f"### {TABLE_TITLES[i]}", ""] + TABLE_HEADS[i]
        if i == 0:
            L.append("| UK Biobank @2 | 128.1 | 463.6 | 227.1 | 1256.6 |")
        if i == 1:
            L.append("| UK Biobank @2 | | | | | | | | 0.307 | 0.432 | 0.261 | 14.3 | | |")
        L += rows[i] + [""]
    return L


def sensitivity_report(C) -> list[str]:
    if not os.path.exists(out_path(C, "sensitivity.json")):
        return []
    S = read(C, "sensitivity.json")
    sc = C["sensitivity"]
    L = [f"## Sensitivity (re-mating x{sc['remating']}, way (b) share {sc['share_propensity']}, arm A, "
         f"levers on adults' generations {sc['generations']} unless named; scale {sc['scale']}, "
         f"seeds {sc['seeds']}, {sc['draws']} cohorts each)", ""]
    L += ["Levers: " + "; ".join(f"{n}: {r['spec'] or 'none'}" for n, r in S.items()), ""]
    return L + tables_report([(n, r["cohort"], r["seed_means"], r["evaluations"]) for n, r in S.items()])


def stage_report2(C, a):
    """The capped fit's report (``report.md`` in ``out``): sensitivity, fit, verification."""
    L = spacing_baseline_report(C) + childless_population_report(C) + fit3_report(C) + childless_report(C) + spacing_report(C) + sensitivity_report(C) + fit2_report(C) + recruit_report(C)
    txt = "\n".join(L)
    print(txt)
    with open(out_path(C, "report.md"), "w") as f:
        f.write(txt + "\n")


def fit2_model(C, theta: dict, ctx: tuple):
    """``(values, overrides)`` of a capped-fit point: way (b) at ``share_propensity``, re-mating
    at ``fit2.remating``, and each lever parameter's ``shift`` times its value, weighted by
    adults' generation (``weights``)."""
    ways, anchors, base_vals = ctx
    F = C["fit2"]
    th = {"share_propensity": float(theta.get("share_propensity", F.get("share_propensity", 1.0))),
          "remating": float(F.get("remating", 1.0))}
    base, changes = cohort_changes(C, "A", th, ways, base_vals, anchors)
    for p in F["parameters"]:
        if p.get("kind") != "lever":
            continue
        x = float(theta[p["name"]])
        lever = {"shift": {k: x * float(v) for k, v in p["shift"].items()}}
        changes = apply_lever(base, changes, lever, {int(t): float(w) for t, w in p["weights"].items()})
    ov = overrides_for(C, base, changes)
    if F.get("reanchor"):
        base = {**base, "founder_birth_year.mean": reanchored_mean(C, theta, base, ov)}
    return base, ov


def reanchored_mean(C, theta, base, ov, R_=None) -> float:
    """Founders' mean birth year that keeps generation ``uk.anchor.generation`` at
    ``uk.anchor.year`` under a lever that moves ages at birth: one run at ``fit2.reanchor``'s
    scale and seed, shifted by the miss (cached in ``anchors2.json``)."""
    R_ = R_ or C["fit2"]["reanchor"]
    path = out_path(C, "anchors2.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    key = json.dumps({k: (round(float(v), 6) if isinstance(v, (int, float)) else v)
                      for k, v in theta.items()}, sort_keys=True)
    if key not in cache:
        A = C["uk"]["anchor"]
        pop = run_uk(C, build_model(C, base, ov), float(R_["scale"]), int(R_["seed"]))
        gen = np.asarray(pop.individuals.generation)
        by = np.asarray(pop.individuals.attrs["birth_year"], dtype=float)
        got = float(by[gen == int(A["generation"])].mean())
        m0 = float(base["founder_birth_year.mean"])
        entry = {"mean": m0 + float(A["year"]) - got, "from": m0, "realized_at_from": got}
        # re-read and merge before writing: several Slurm jobs share the cache
        cache = json.load(open(path)) if os.path.exists(path) else {}
        cache[key] = entry
        _atomic_json(path, cache)
        say(f"  re-anchored {theta}: generation {A['generation']} at {got:.2f} -> founders' mean "
            f"{cache[key]['mean']:.2f}")
    return float(cache[key]["mean"])


def fit2_cost(C, stats: dict) -> float:
    """Squared standardized residuals against ``fit2.targets`` (a config key of a target set)."""
    T = C[C["fit2"].get("targets", "cohort_targets_corrected_gap")]
    return float(sum(((stats[k] - t["value"]) / t["tolerance"]) ** 2
                     for k, t in T.items() if t.get("use", "fit") == "fit" and stats.get(k) is not None))


def stage_fit2(C, a):
    """Capped-re-mating cohort fit: a central composite design over ``fit2.parameters`` (the way
    (b) share and the lever coefficients), common seeds, a quadratic surface per statistic, and
    the cost (``fit2.targets``: UK Biobank @2 plus the degree-2 gap bins) minimized on it; also
    the minimum with every lever at 0 (the capped baseline). ``verify2`` evaluates both at fresh
    seeds."""
    from scipy.optimize import minimize

    F = C["fit2"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    ps = [dict(p) for p in F["parameters"]]
    path = out_path(C, "fit2.json")
    res = json.load(open(path)) if os.path.exists(path) else {"design": []}
    done = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
    for th in design_points(ps) + [dict(t) for t in F.get("extra_points", [])]:
        if json.dumps(th, sort_keys=True) in done:
            continue
        base, ov = fit2_model(C, th, ctx)
        evs = [evaluate_uk(C, build_model(C, base, ov), F["scale"], s, F["draws"], kin=False, gaps=False)
               for s in F["seeds"]]
        rows = [r for e in evs for r in e["cohorts"]]
        st = with_intervals(mean_rows(rows), evs)
        res["design"].append({"theta": th, "cohort": st, "seed_means": [with_intervals(e["cohort"], [e]) for e in evs],
                              "family": [e["population"]["family"] for e in evs],
                              "window": [e["population"]["window"] for e in evs],
                              "ne": [e["population"]["ne"] for e in evs], "cost": fit2_cost(C, st)})
        done.add(json.dumps(th, sort_keys=True))
        say(f"  design {th}: " + ", ".join(f"{k} {st.get(k, float('nan')):.3g}" for k in
                                          ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "deg2_gap_20p"))
            + f"; cost {fit2_cost(C, st):.2f}")
        write(C, "fit2.json", res)
    thetas = [d["theta"] for d in res["design"]]
    X, names = quad_features(ps, thetas)
    surf = {}
    for k in COHORT_KEYS + ("yield",):
        if k == "n" or not all(k in d["cohort"] for d in res["design"]):
            continue
        y = np.array([d["cohort"][k] for d in res["design"]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        surf[k] = {"coef": dict(zip(names, coef.tolist())),
                   "rmse": float(np.sqrt(np.mean((y - X @ coef) ** 2)))}
    res["surface"] = surf

    def predict(th):
        Xp, _ = quad_features(ps, [th])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    res["minima"] = {}
    for label, free in (("capped_plus_deviation", [p["name"] for p in ps]),
                        ("capped_baseline", [p["name"] for p in ps if p.get("kind") != "lever"])):
        fixed = {p["name"]: 0.0 for p in ps if p["name"] not in free}
        fp = [p for p in ps if p["name"] in free]

        def obj(u, fp=fp, fixed=fixed):
            return fit2_cost(C, predict({**fixed, **{p["name"]: float(v) for p, v in zip(fp, u)}}))

        best = None
        for d in res["design"]:
            x0 = [min(max(d["theta"][p["name"]], p["bounds"][0]), p["bounds"][1]) for p in fp]
            r = minimize(obj, x0, bounds=[tuple(p["bounds"]) for p in fp], method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        th = {**fixed, **{p["name"]: float(v) for p, v in zip(fp, best.x)}}
        pr = predict(th)
        res["minima"][label] = {"theta": th, "predicted": pr, "predicted_cost": float(best.fun)}
        say(f"  [{label}] surface minimum {th}: predicted " + ", ".join(
            f"{k} {pr[k]:.3g}" for k in ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "deg2_gap_20p"))
            + f"; cost {best.fun:.2f}")
    write(C, "fit2.json", res)


def stage_verify2(C, a):
    """The fit's minimizers (and ``verify2.extra``) at fresh seeds, with every reading."""
    F, V = C["fit2"], C["verify2"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    pts = {k: m["theta"] for k, m in read(C, "fit2.json")["minima"].items()}
    pts.update({k: dict(v) for k, v in (V.get("extra") or {}).items()})
    path = out_path(C, "verify2.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, th in pts.items():
        old = res.get(name)
        evs = old["evaluations"] if (old and old["theta"] == th) else []
        base, ov = fit2_model(C, th, ctx)
        for s in V["seeds"][len(evs):]:
            say(f"verify {name} seed {s}")
            evs.append(evaluate_uk(C, build_model(C, base, ov), F["scale"], s, V["draws"], kin=True, gaps=True))
            rows = [r for e in evs for r in e["cohorts"]]
            st = mean_rows(rows)
            res[name] = {"theta": th, "values": base, "overrides": ov, "evaluations": evs, "cohort": st,
                         "seed_means": [e["cohort"] for e in evs], "cost": fit2_cost(C, st),
                         "cost_v2": cohort_cost(C, st, "v2_corrected"), "cost_v1": cohort_cost(C, st, "v1")}
            write(C, "verify2.json", res)
        c = res[name]["cohort"]
        say(f"  {name} out of seed: " + ", ".join(f"{k} {c.get(k, float('nan')):.3g}" for k in
                                                  ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "deg2_gap_20p")))


# -- the delivered capped fit: relative counts, no historical lever ---------------------------------

RECRUIT_KEYS = ("family_sd",)


def fit3_cost(C, stats: dict) -> float:
    T = C[C["fit3"]["targets"]]
    return float(sum(((stats[k] - t["value"]) / t["tolerance"]) ** 2
                     for k, t in T.items() if t.get("use", "fit") == "fit" and stats.get(k) is not None))


def model_point(C, theta: dict, ctx: tuple, section: str):
    """``(values, overrides)`` of a point of config section ``section`` (fit2 or fit3): way (b)
    share, re-mating at the section's factor, lever parameters (``kind: lever``; a missing one is
    0), re-anchored when the section says so. Recruitment parameters are ignored here."""
    ways, anchors, base_vals = ctx
    F = C[section]
    th = {"share_propensity": float(theta.get("share_propensity", F.get("share_propensity", 1.0))),
          "remating": float(F.get("remating", 1.0))}
    base, changes = cohort_changes(C, "A", th, ways, base_vals, anchors)
    for p in F["parameters"]:
        if p.get("kind") != "lever":
            continue
        x = float(theta.get(p["name"], 0.0))
        if x == 0.0:
            continue
        lever = {"shift": {k: x * float(v) for k, v in p["shift"].items()}}
        changes = apply_lever(base, changes, lever, {int(t): float(w) for t, w in p["weights"].items()})
    ov = overrides_for(C, base, changes)
    if F.get("reanchor"):
        mt = {k: v for k, v in theta.items() if k not in RECRUIT_KEYS}
        base = {**base, "founder_birth_year.mean": reanchored_mean(C, mt, base, ov, F["reanchor"])}
    return base, ov


def stage_fit3(C, a):
    """The delivered capped fit: the way (b) share on ``fit3.share_grid`` (each population at
    ``fit3.seeds``), cohorts read at every ``fit3.family_sd_grid`` value from the same
    populations; a quadratic surface per statistic over (share, family_sd); the cost
    (``fit3.targets``) minimized with family_sd at 0 (``delivered``, the released ascertainment)
    and with family_sd free (``with_recruitment``, a sensitivity)."""
    from scipy.optimize import minimize

    F = C["fit3"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    path = out_path(C, "fit3.json")
    res = json.load(open(path)) if os.path.exists(path) else {"grid": {}}
    for sh in F["share_grid"]:
        th = {"share_propensity": float(sh)}
        base, ov = model_point(C, th, ctx, "fit3")
        for s in F["seeds"]:
            k0 = json.dumps({"share_propensity": float(sh), "family_sd": float(F["family_sd_grid"][0])}, sort_keys=True)
            if str(s) in res["grid"].get(k0, {}).get("by_seed", {}):
                continue
            say(f"fit3 share {sh} seed {s}")
            pop = run_uk(C, build_model(C, base, ov), F["scale"], s)
            fam = family_reading(pop)
            for fsd in F["family_sd_grid"]:
                key = json.dumps({"share_propensity": float(sh), "family_sd": float(fsd)}, sort_keys=True)
                ent = res["grid"].setdefault(key, {"theta": {"share_propensity": float(sh), "family_sd": float(fsd)},
                                                   "by_seed": {}, "family": {}})
                ent["by_seed"][str(s)] = cohort_reading(C, pop, s, F["draws"], F["scale"],
                                                        params={"family_sd": float(fsd)} if fsd else None)
                ent["family"][str(s)] = fam
                rows = [r for v in ent["by_seed"].values() for r in v]
                ent["cohort"] = mean_rows(rows)
                ent["seed_means"] = [mean_rows(v) for v in ent["by_seed"].values()]
                ent["cost"] = fit3_cost(C, ent["cohort"])
            c = res["grid"][k0]["cohort"]
            say("  family_sd 0 so far: " + ", ".join(f"{k} {c.get(k, float('nan')):.3g}" for k in
                                                       ("PO", "FS", "deg2", "deg3", "related", "deg2_gap_0_9")))
            write(C, "fit3.json", res)
    pts = list(res["grid"].values())
    ps = [{"name": "share_propensity", "bounds": [0.0, 1.0]},
          {"name": "family_sd", "bounds": [float(min(F["family_sd_grid"])), float(max(F["family_sd_grid"]))]}]
    X, names = quad_features(ps, [p["theta"] for p in pts])
    surf = {}
    for k in COHORT_KEYS + ("yield",):
        if k == "n" or not all(k in p["cohort"] for p in pts):
            continue
        y = np.array([p["cohort"][k] for p in pts])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        surf[k] = {"coef": dict(zip(names, coef.tolist())), "rmse": float(np.sqrt(np.mean((y - X @ coef) ** 2)))}
    res["surface"] = surf

    def predict(th):
        Xp, _ = quad_features(ps, [th])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    res["minima"] = {}
    for label, free in (("delivered", ["share_propensity"]), ("with_recruitment", ["share_propensity", "family_sd"])):
        fp = [p for p in ps if p["name"] in free]
        fixed = {p["name"]: 0.0 for p in ps if p["name"] not in free}
        best = None
        for x0 in itertools_product([[0.1, 0.5, 0.9]] * len(fp)):
            r = minimize(lambda u: fit3_cost(C, predict({**fixed, **{p["name"]: float(v) for p, v in zip(fp, u)}})),
                         [lo + x * (hi - lo) for x, (lo, hi) in zip(x0, [p["bounds"] for p in fp])],
                         bounds=[tuple(p["bounds"]) for p in fp], method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        th = {**fixed, **{p["name"]: float(v) for p, v in zip(fp, best.x)}}
        res["minima"][label] = {"theta": th, "predicted": predict(th), "predicted_cost": float(best.fun)}
        say(f"  [{label}] surface minimum {th}: predicted " + ", ".join(
            f"{k} {predict(th)[k]:.3g}" for k in ("PO", "FS", "deg2", "deg3", "related", "deg2_gap_0_9"))
            + f"; cost {best.fun:.2f}")
    write(C, "fit3.json", res)


def itertools_product(lists):
    import itertools
    return list(itertools.product(*lists))


def stage_verify3(C, a):
    """fit3's minima and ``verify3.extra`` points (e.g. the delivered share plus a span shift)
    at fresh seeds, every reading kept."""
    F, V = C["fit3"], C["verify3"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    fit = read(C, "fit3.json")
    pts = {k: dict(m["theta"]) for k, m in fit["minima"].items()}
    for k, v in (V.get("extra") or {}).items():
        th = dict(v)
        if th.get("share_propensity") == "delivered":
            th["share_propensity"] = fit["minima"]["delivered"]["theta"]["share_propensity"]
        pts[k] = th
    path = out_path(C, "verify3.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name, th in pts.items():
        old = res.get(name)
        evs = old["evaluations"] if (old and old["theta"] == th) else []
        base, ov = model_point(C, th, ctx, "fit3")
        params = {k: float(th[k]) for k in RECRUIT_KEYS if th.get(k)}
        seeds = V["seeds"] if name == "delivered" else V.get("seeds_other", V["seeds"])
        for s in seeds[len(evs):]:
            say(f"verify3 {name} seed {s}")
            evs.append(evaluate_uk(C, build_model(C, base, ov), F["scale"], s, V["draws"], kin=True, gaps=True,
                                   params=params or None))
            rows = [r for e in evs for r in e["cohorts"]]
            st = mean_rows(rows)
            res[name] = {"theta": th, "values": base, "overrides": ov, "evaluations": evs, "cohort": st,
                         "seed_means": [e["cohort"] for e in evs], "cost": fit3_cost(C, st),
                         "cost_gap": cohort_cost(C, st, "v2_gap"), "cost_v1": cohort_cost(C, st, "v1")}
            write(C, "verify3.json", res)
        c = res[name]["cohort"]
        say(f"  {name} out of seed: " + ", ".join(f"{k} {c.get(k, float('nan')):.3g}" for k in
                                                  ("PO", "FS", "deg2", "deg3", "related", "deg2_gap_0_9")))


def childless_terms(C, fams: list[dict], shift: dict | None = None, generations=None) -> dict:
    """Per adults' generation with ONS coverage of at least ``childless_fit.min_coverage``: the
    simulated childless share of the women born in ONS's years (mean over ``fams``, family
    readings of seeds), ONS's value for them, and the cost term ``((sim - ONS) / tolerance)^2``.
    ``shift``: per generation, a value to use in place of the simulated share (a prediction)."""
    K = C["childless_fit"]
    out = {}
    for g in map(str, generations if generations is not None else K.get("generations", range(9))):
        rows = [f[g] for f in fams if g in f and f[g].get("childless_ons") is not None]
        if not rows or np.mean([r["ons_coverage"] for r in rows]) < float(K["min_coverage"]):
            continue
        sim = float(np.mean([r["childless_ons"] for r in rows]))
        if shift and g in shift:
            sim = shift[g]
        tgt = float(np.mean([r["ons_childless_target"] for r in rows]))
        out[g] = {"sim": sim, "ons": tgt, "coverage": float(np.mean([r["ons_coverage"] for r in rows])),
                  "seed_sd": float(np.std([r["childless_ons"] for r in rows], ddof=1)) if len(rows) > 1 else None,
                  "term": ((sim - tgt) / float(K["tolerance"])) ** 2}
    return out


def stage_childless(C, a):
    """The delivered fit with the childless share as an ordinary target (user, 2026-12-16): each
    adults' generation the ONS series covers (``childless_fit.min_coverage``) is pulled toward
    ONS's completed childlessness of its women born in the published years, symmetric, with
    ``childless_fit.tolerance``. The share of way (b) is chosen on fit3's grid: the counts from
    fit3's surface (family_sd 0) and each generation's childless share from a quadratic in the
    share over the grid's whole-generation readings, moved by the offset (women born in ONS's
    years minus the whole generation) that verify3's delivered runs measure. The minimum is
    verified at verify3's seeds with every reading."""
    from scipy.optimize import minimize_scalar

    K, F, V = C["childless_fit"], C["fit3"], C["verify3"]
    fit = read(C, "fit3.json")
    ver = read(C, "verify3.json")["delivered"]
    fams_v = [e["population"]["family"] for e in ver["evaluations"]]
    terms_v = childless_terms(C, fams_v)
    gens = list(terms_v)
    off = {g: float(np.mean([f[g]["childless_ons"] - f[g]["childless"] for f in fams_v])) for g in gens}
    grid = [e for e in fit["grid"].values() if float(e["theta"]["family_sd"]) == 0.0]
    sh = np.array([float(e["theta"]["share_propensity"]) for e in grid])
    quad = {}
    for g in gens:
        y = np.array([np.mean([f[g]["childless"] for f in e["family"].values()]) for e in grid])
        quad[g] = np.polyfit(sh, y, 2).tolist()
    ps = [{"name": "share_propensity", "bounds": [0.0, 1.0]},
          {"name": "family_sd", "bounds": [float(min(F["family_sd_grid"])), float(max(F["family_sd_grid"]))]}]
    surf = fit["surface"]

    def predict(x):
        Xp, _ = quad_features(ps, [{"share_propensity": x, "family_sd": 0.0}])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    def child(x):
        return {g: float(np.polyval(quad[g], x)) + off[g] for g in gens}

    def cost(x):
        return fit3_cost(C, predict(x)) + sum(((child(x)[g] - terms_v[g]["ons"]) / float(K["tolerance"])) ** 2
                                              for g in gens)

    r = minimize_scalar(cost, bounds=(0.0, 1.0), method="bounded")
    x = float(r.x)
    res = {"generations": gens, "offsets": off, "quadratics": quad, "ons_targets": {g: terms_v[g]["ons"] for g in gens},
           "tolerance": float(K["tolerance"]),
           "minimum": {"share_propensity": x, "predicted": predict(x), "predicted_childless": child(x),
                       "predicted_cost": float(r.fun), "predicted_cost_counts": fit3_cost(C, predict(x))},
           "delivered_childless": terms_v}
    say(f"childless fit: share {x:.3f}; predicted childless " + ", ".join(f"gen {g} {v:.3f} (ONS {terms_v[g]['ons']:.3f})"
                                                                         for g, v in child(x).items())
        + f"; predicted cost {r.fun:.2f} (counts {fit3_cost(C, predict(x)):.2f})")
    fname = f"{K.get('name', 'childless_fit')}.json"
    path = out_path(C, fname)
    old = json.load(open(path)) if os.path.exists(path) else {}
    th = {"share_propensity": x, "family_sd": 0.0}
    evs = old.get("verified", {}).get("evaluations", []) if old.get("verified", {}).get("theta") == th else []
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    base, ov = model_point(C, th, ctx, "fit3")
    for s in K.get("seeds", V["seeds"])[len(evs):]:
        say(f"childless verify seed {s}")
        evs.append(evaluate_uk(C, build_model(C, base, ov), F["scale"], s, V["draws"], kin=True, gaps=True))
        rows = [r_ for e in evs for r_ in e["cohorts"]]
        st = mean_rows(rows)
        terms = childless_terms(C, [e["population"]["family"] for e in evs])
        res["verified"] = {"theta": th, "values": base, "overrides": ov, "evaluations": evs, "cohort": st,
                           "seed_means": [e["cohort"] for e in evs], "cost_counts": fit3_cost(C, st),
                           "childless": terms, "cost": fit3_cost(C, st) + sum(t["term"] for t in terms.values())}
        write(C, fname, res)
    v = res["verified"]
    say("  out of seed: " + ", ".join(f"{k} {v['cohort'].get(k, float('nan')):.3g}" for k in
                                     ("PO", "FS", "deg2", "deg3", "related", "deg2_gap_0_9"))
        + "; childless " + ", ".join(f"gen {g} {t['sim']:.3f} (ONS {t['ons']:.3f})" for g, t in v["childless"].items()))


def childless_fits(C) -> list[tuple[str, dict]]:
    """The childless-constrained variants run so far (``childless_fit*.json``)."""
    import glob

    return [(os.path.basename(f)[:-5], json.load(open(f)))
            for f in sorted(glob.glob(out_path(C, "childless_fit*.json")))]


def childless_report(C) -> list[str]:
    fits = [(fn, R_) for fn, R_ in childless_fits(C) if R_.get("verified")]
    if not fits:
        return []
    ver = read(C, "verify3.json")["delivered"]
    gens = [str(g) for g in range(9)
            if str(g) in childless_terms(C, [e["population"]["family"] for e in ver["evaluations"]], generations=range(9))]
    K = C["childless_fit"]
    L = ["## Delivered fit with the childless share as a target (variants)", "",
         f"ONS completed childlessness (2018 bulletin, Figure 4) of each generation's women born in "
         f"1920-1973 (the simulated share is over the same women), tolerance {K['tolerance']}, symmetric; "
         f"generations with ONS coverage of at least {K['min_coverage']}: {', '.join(gens)}. Each variant "
         "names the generations it targets. Out of seed (seed SD in parentheses).", "",
         "| variant | targeted generations | share | PO | FS | deg2 | deg3 | related | counts cost | "
         + " | ".join(f"childless gen {g} (ONS)" for g in gens) + " |",
         "|---" * (9 + len(gens)) + "|"]
    seeds_c = sorted({e["seed"] for _, R_ in fits for e in R_["verified"]["evaluations"]})
    evs_p = [e for e in ver["evaluations"] if e["seed"] in seeds_c]
    paired = None
    if evs_p and len(evs_p) < len(ver["evaluations"]):
        rows_p = [r for e in evs_p for r in e["cohorts"]]
        paired = {**ver, "evaluations": evs_p, "cohort": mean_rows(rows_p), "seed_means": [e["cohort"] for e in evs_p]}
    entries = [("delivered (unconstrained)", "-", ver)]
    if paired:
        entries.append((f"delivered at seeds {seeds_c}", "-", paired))
    entries += [(fn, ", ".join(R_["generations"]), R_["verified"]) for fn, R_ in fits]
    for name, tg, v in entries:
        c, sm, th = v["cohort"], v["seed_means"], v["theta"]
        terms = childless_terms(C, [e["population"]["family"] for e in v["evaluations"]], generations=gens)
        L.append(f"| {name} | {tg} | {th['share_propensity']:.3f} | "
                 + " | ".join(f"{_f(c.get(k))} ({_f(_seed_sd(sm, k))})" for k in ("PO", "FS", "deg2", "deg3", "related"))
                 + f" | {fit3_cost(C, c):.2f} | "
                 + " | ".join(f"{terms[g]['sim']:.3f} ({terms[g]['ons']:.3f})" if g in terms else "-" for g in gens)
                 + " |")
    L.append("")
    for fn, R_ in fits:
        L.append(f"- {fn}: predicted on fit3's grid: share {R_['minimum']['share_propensity']:.3f}, childless "
                 + ", ".join(f"gen {g} {v:.3f}" for g, v in R_["minimum"]["predicted_childless"].items())
                 + f"; predicted cost {R_['minimum']['predicted_cost']:.2f} (counts {R_['minimum']['predicted_cost_counts']:.2f}).")
    L.append("")
    return L


def childless_population_report(C) -> list[str]:
    """Population level (whole generations, no cohort draw): the childless share of each adults'
    generation under the size tail, by the way (b) share (fit3's grid populations) and at the
    verified points, against ONS's completed childlessness."""
    if not os.path.exists(out_path(C, "fit3.json")):
        return []
    fit = read(C, "fit3.json")
    grid = sorted((e for e in fit["grid"].values() if float(e["theta"]["family_sd"]) == 0.0),
                  key=lambda e: e["theta"]["share_propensity"])
    gens = ["3", "4", "5", "6", "7"]
    L = ["## Population level: childless share by generation under the size tail (whole generations)", "",
         "Every woman of the adults' generation (no cohort draw). ONS (2018 bulletin, Figure 4) publishes "
         "completed childlessness for women born 1920-1973: generation 6 (born about 1926, SD 6) is 86% "
         "covered, generation 7 (about 1956) fully; generations 3-5 (born about 1837-1895) have no "
         "published value. Mean birth years from the delivered fit.", "",
         "| point | " + " | ".join(f"gen {g}" for g in gens) + " | gen 6, 7 women born 1920-1973 (ONS) |",
         "|---" * (len(gens) + 2) + "|"]
    for e in grid:
        fams = list(e["family"].values())
        L.append(f"| grid: way (b) share {e['theta']['share_propensity']:.2f} (seeds {', '.join(e['family'])}) | "
                 + " | ".join(_f(np.mean([f[g]["childless"] for f in fams if g in f]), 3) for g in gens) + " | |")
    pts = []
    if os.path.exists(out_path(C, "verify3.json")):
        pts.append(("delivered (share 1.00), fresh seeds", read(C, "verify3.json")["delivered"]["evaluations"]))
    for fn, R_ in childless_fits(C):
        if R_.get("verified"):
            pts.append((f"{fn} (share {R_['verified']['theta']['share_propensity']:.2f}), fresh seeds",
                        R_["verified"]["evaluations"]))
    for n, evs in pts:
        fams = [e["population"]["family"] for e in evs]
        t = childless_terms(C, fams, generations=["6", "7"])
        L.append(f"| {n} | " + " | ".join(_f(np.mean([f[g]["childless"] for f in fams if g in f]), 3) for g in gens)
                 + " | " + ", ".join(f"{t[g]['sim']:.3f} ({t[g]['ons']:.3f})" for g in t) + " |")
    if pts:
        fams = [e["population"]["family"] for e in pts[0][1]]
        L.append("| mean birth year | " + " | ".join(_f(np.mean([f[g]["birth_year_mean"] for f in fams if g in f]), 0)
                                                    for g in gens) + " | |")
    L.append("")
    return L


def fit3_report(C) -> list[str]:
    L = []
    if os.path.exists(out_path(C, "fit3.json")):
        R_ = read(C, "fit3.json")
        F = C["fit3"]
        L += [f"## Delivered capped fit: grid (re-mating x{F.get('remating', 1.0)}, arm A, re-anchored; scale "
              f"{F['scale']}, seeds {F['seeds']}, {F['draws']} cohorts each; cost on {F['targets']}; the gap bins "
              "are not fitted)", "",
              "| share_propensity | family_sd | PO | FS | deg2 | deg3 | related | gap 0-9 | 10-19 | 20+ | yield | cost |",
              "|---" * 12 + "|"]
        for p in sorted(R_["grid"].values(), key=lambda p: (p["theta"]["family_sd"], p["theta"]["share_propensity"])):
            c, sm = p["cohort"], p["seed_means"]
            L.append(f"| {p['theta']['share_propensity']:.2f} | {p['theta']['family_sd']:.2f} | "
                     + " | ".join(f"{_f(c.get(k))} ({_f(_seed_sd(sm, k))})" for k in ("PO", "FS", "deg2", "deg3", "related"))
                     + " | " + " | ".join(_f(c.get(k), 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p"))
                     + f" | {_f(c.get('yield'), 4)} | {p['cost']:.2f} |")
        L.append("")
        for k, m in (R_.get("minima") or {}).items():
            L.append(f"- {k}: {m['theta']}; predicted cost {m['predicted_cost']:.2f}; predicted "
                     + ", ".join(f"{q} {m['predicted'][q]:.3g}" for q in
                                 ("PO", "FS", "deg2", "deg3", "related", "deg2_gap_0_9", "deg2_gap_20p")))
        L += ["", "Surface (linear terms, units per half range; rmse): " + "; ".join(
            f"{k}: " + ", ".join(f"{n} {v:+.3g}" for n, v in R_["surface"][k]["coef"].items()
                                 if n != "1" and "*" not in n) + f" ({R_['surface'][k]['rmse']:.3g})"
            for k in ("PO", "FS", "deg2", "deg3", "related") if k in R_["surface"]), ""]
    if os.path.exists(out_path(C, "verify3.json")):
        V = read(C, "verify3.json")
        L += [f"## Delivered capped fit out of seed (seeds {C['verify3']['seeds']}, {C['verify3']['draws']} cohorts each)", "",
              "| point | theta | cost (@2 + related) | cost @2 + gap bins | cost @1 |", "|---|---|---|---|---|"]
        for n, r in V.items():
            L.append(f"| {n} | {r['theta']} | {r['cost']:.2f} | {r['cost_gap']:.2f} | {r['cost_v1']:.2f} |")
        L.append("")
        pts = [(n, r["cohort"], r["seed_means"], r["evaluations"]) for n, r in V.items()]
        if os.path.exists(src_path(C, "compare.json")):
            evs = list(read(C, "compare.json").get("rounds", {}).values())
            if evs:
                pts.insert(0, ("rounds @6 (compare stage of config.yaml, seeds 101-104)",
                               mean_rows([r for e in evs for r in e["cohorts"]]), [e["cohort"] for e in evs], evs))
        L += tables_report(pts)
        L += ["### Generation 5's women (the cohort's grandmothers) and generation 6's full sibships", "",
              "| point | births at 35+ | births at 40+ | mean age at a birth (SD) | full-sibship span, gen 6 (SD; sibships of 2+) | childless gen 4, 5, 6 |",
              "|---|---|---|---|---|---|",
              "| ONS 1938-1941 (synthetic cohort, women born about 1894-1906 at 35-44) | 0.169-0.173 | 0.046-0.048 | | | 1920-1940 cohorts: 0.11-0.21 |"]
        for n, r in V.items():
            pops = [e["population"] for e in r["evaluations"]]
            q = {k: _pop_mean(pops, ["family", "5", k]) for k in
                 ("births_35plus", "births_40plus", "age_birth_mean", "age_birth_sd", "fs_span_mean", "fs_span_sd")}
            ch = [_pop_mean(pops, ["family", str(g), "childless"]) for g in (4, 5, 6)]
            L.append(f"| {n} | {_f(q['births_35plus'], 3)} | {_f(q['births_40plus'], 3)} | {_f(q['age_birth_mean'])} "
                     f"({_f(q['age_birth_sd'])}) | {_f(q['fs_span_mean'])} ({_f(q['fs_span_sd'])}) | "
                     + ", ".join(_f(x, 3) for x in ch) + " |")
        L += ["", "### Birth-year gaps between relatives (generation 7) and multi-mate mothers", ""]
        for n, r in V.items():
            pops = [e["population"] for e in r["evaluations"]]
            g = []
            for cls in ("full_siblings", "half_siblings", "avuncular", "first_cousins"):
                stat = "mean" if cls == "avuncular" else "mean_abs"
                g.append(f"{cls} {_f(_pop_mean(pops, ['gaps', '7', cls, stat]))} "
                         f"({_f(_pop_mean(pops, ['gaps', '7', cls, 'sd']))})")
            mm = [_pop_mean(pops, ["multi_mate_mothers", "share", str(t)]) for t in (5, 6)]
            L.append(f"- {n}: " + "; ".join(g) + f"; multi-mate mothers gens 5, 6: {_f(mm[0], 3)}, {_f(mm[1], 3)}")
        L.append("")
    return L


# -- side fit: sibling spacing (a variant beside the delivered fit) ---------------------------------

#: UK Biobank's full-sibling pairs (both EUR, excess-relatives pairs removed, n = 21,781; whole-year
#: difference of birth years), aggregates of the SibReg pair set (see config_capped.yaml)
UKB_FS_GAP = {"fs_gap_mean": 4.727, "fs_gap_sd": 3.342, "fs_gap_median": 4.0, "fs_gap_0_2": 0.2904,
              "fs_gap_3_5": 0.3972, "fs_gap_6_10": 0.2420, "fs_gap_11p": 0.0704}
ALL_GENERATIONS = tuple(range(0, 8))


def delivered_share(C) -> float:
    return float(read(C, "fit3.json")["minima"]["delivered"]["theta"]["share_propensity"])


def spacing_model(C, section: str, theta: dict, point: dict, ctx: tuple):
    """``(values, overrides)``: the delivered fit's share, then ``point``'s lever (``set`` /
    ``shift``, every adults' generation unless it names ``generations``) and the section's
    lever parameters at ``theta``; re-anchored."""
    ways, anchors, base_vals = ctx
    F = C[section]
    th = {"share_propensity": delivered_share(C), "remating": float(F.get("remating", 1.0))}
    base, changes = cohort_changes(C, "A", th, ways, base_vals, anchors)
    gens = point.get("generations", F.get("generations", ALL_GENERATIONS))
    w = {int(t): 1.0 for t in gens}
    lever = {k: v for k, v in point.items() if k in ("set", "shift")}
    if lever:
        changes = apply_lever(base, changes, lever, w)
    for p in F.get("parameters", []):
        x = float(theta.get(p["name"], 0.0))
        if x:
            changes = apply_lever(base, changes, {"shift": {k: x * float(v) for k, v in p["shift"].items()}}, w)
    ov = overrides_for(C, base, changes)
    key = {"section": section, "point": json.dumps(point, sort_keys=True), **theta}
    base = {**base, "founder_birth_year.mean": reanchored_mean(C, key, base, ov, F["reanchor"])}
    return base, ov


def spacing_cost(C, st: dict) -> float:
    T = C[C["spacing_fit"]["targets"]]
    return float(sum(((st[k] - t["value"]) / t["tolerance"]) ** 2
                     for k, t in T.items() if t.get("use", "fit") == "fit" and st.get(k) is not None))


INTERVAL_KEYS = ("median", "iqr", "share_5plus", "mean", "mean_uncapped", "n")


def with_intervals(st: dict, evs: list[dict]) -> dict:
    """``st`` (cohort means) plus the populations' period birth intervals (`interval_reading`,
    mean over seeds) as ``B12_median`` etc."""
    out = dict(st)
    for b in ("B12", "B23", "B34"):
        for k in INTERVAL_KEYS:
            v = [e["population"].get("intervals", {}).get(b, {}).get(k) for e in evs]
            v = [x for x in v if x is not None]
            if v:
                out[f"{b}_{k}"] = float(np.mean(v))
    return out


def stage_spacing(C, a):
    """Sensitivity of the cohort's full-sibling spacing (and counts) to the spacing inputs, at
    the delivered fit's share, every generation (``spacing.points``)."""
    S = C["spacing"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    path = out_path(C, "spacing.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for pt in S["points"]:
        name = pt["name"]
        spec = {k: v for k, v in pt.items() if k != "name"}
        old = res.get(name)
        evs = old["evaluations"] if (old and old.get("spec") == spec) else []
        if len(evs) >= len(S["seeds"]):
            continue
        base, ov = spacing_model(C, "spacing", {}, spec, ctx)
        for s in S["seeds"][len(evs):]:
            say(f"spacing {name} seed {s}")
            evs.append(evaluate_uk(C, build_model(C, base, ov), S["scale"], s, S["draws"], kin=False, gaps=False))
            rows = [r for e in evs for r in e["cohorts"]]
            res[name] = {"spec": spec, "overrides": ov, "values": base, "evaluations": evs,
                         "cohort": with_intervals(mean_rows(rows), evs),
                         "seed_means": [with_intervals(e["cohort"], [e]) for e in evs]}
            write(C, "spacing.json", res)
        c = res[name]["cohort"]
        say(f"  {name}: " + ", ".join(f"{k} {c.get(k, float('nan')):.3g}" for k in
                                      ("PO", "FS", "deg2", "deg3", "fs_gap_mean", "fs_gap_0_2", "fs_gap_11p",
                                       "B12_median", "B23_median")))


def stage_spacing_fit(C, a):
    """Side fit of the spacing inputs (``spacing_fit.parameters``, shifts on every generation,
    on top of ``spacing_fit.base_point``'s fixed settings) to the counts plus UK Biobank's
    full-sibling gap (``spacing_fit.targets``): central composite design, quadratic surface,
    minimum."""
    from scipy.optimize import minimize

    F = C["spacing_fit"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    ps = [dict(p) for p in F["parameters"]]
    point = dict(F.get("base_point") or {})
    fname = f"{F.get('name', 'spacing_fit')}.json"
    path = out_path(C, fname)
    res = json.load(open(path)) if os.path.exists(path) else {"design": []}
    done = {json.dumps(d["theta"], sort_keys=True) for d in res["design"]}
    for th in design_points(ps):
        if json.dumps(th, sort_keys=True) in done:
            continue
        base, ov = spacing_model(C, "spacing_fit", th, point, ctx)
        evs = [evaluate_uk(C, build_model(C, base, ov), F["scale"], s, F["draws"], kin=False, gaps=False)
               for s in F["seeds"]]
        rows = [r for e in evs for r in e["cohorts"]]
        st = with_intervals(mean_rows(rows), evs)
        res["design"].append({"theta": th, "cohort": st, "seed_means": [with_intervals(e["cohort"], [e]) for e in evs],
                              "family": [e["population"]["family"] for e in evs],
                              "intervals": [e["population"]["intervals"] for e in evs], "cost": spacing_cost(C, st)})
        done.add(json.dumps(th, sort_keys=True))
        say(f"  design {th}: " + ", ".join(f"{k} {st.get(k, float('nan')):.3g}" for k in
                                          ("PO", "FS", "deg2", "deg3", "fs_gap_mean", "fs_gap_0_2",
                                           "B12_median", "B23_median"))
            + f"; cost {spacing_cost(C, st):.2f}")
        write(C, fname, res)
    X, names = quad_features(ps, [d["theta"] for d in res["design"]])
    surf = {}
    keys = [k for k in COHORT_KEYS if k != "n"] + [f"{b}_{k}" for b in ("B12", "B23", "B34") for k in INTERVAL_KEYS]
    for k in keys:
        if not all(d["cohort"].get(k) is not None for d in res["design"]):
            continue
        y = np.array([d["cohort"][k] for d in res["design"]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        surf[k] = {"coef": dict(zip(names, coef.tolist())), "rmse": float(np.sqrt(np.mean((y - X @ coef) ** 2)))}
    res["surface"] = surf

    def predict(th):
        Xp, _ = quad_features(ps, [th])
        return {k: float(Xp[0] @ np.array(list(surf[k]["coef"].values()))) for k in surf}

    best = None
    for d in res["design"]:
        r = minimize(lambda u: spacing_cost(C, predict({p["name"]: float(v) for p, v in zip(ps, u)})),
                     [d["theta"][p["name"]] for p in ps], bounds=[tuple(p["bounds"]) for p in ps], method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    th = {p["name"]: float(v) for p, v in zip(ps, best.x)}
    res["minimum"] = {"theta": th, "predicted": predict(th), "predicted_cost": float(best.fun)}
    say(f"  surface minimum {th}: cost {best.fun:.2f}")
    # out of seed
    base, ov = spacing_model(C, "spacing_fit", th, point, ctx)
    V = C["verify3"]
    evs = [evaluate_uk(C, build_model(C, base, ov), F["scale"], s, V["draws"], kin=True, gaps=True)
           for s in F.get("verify_seeds", V["seeds"])]
    rows = [r for e in evs for r in e["cohorts"]]
    st = with_intervals(mean_rows(rows), evs)
    res["verified"] = {"theta": th, "base_point": point, "values": base, "overrides": ov, "evaluations": evs,
                       "cohort": st, "seed_means": [with_intervals(e["cohort"], [e]) for e in evs],
                       "cost": spacing_cost(C, st),
                       "cost_counts": fit3_cost(C, st)}
    write(C, fname, res)
    say("  out of seed: " + ", ".join(f"{k} {st.get(k, float('nan')):.3g}" for k in
                                     ("PO", "FS", "deg2", "deg3", "fs_gap_mean", "fs_gap_0_2", "deg2_gap_0_9",
                                      "B12_median", "B23_median")))


def stage_rounds_fs(C, a):
    """The rounds model (``uk.rounds_profile``'s mating) at verify3's seeds, every reading (for
    the full-sibling gap, which config.yaml's compare stage did not read)."""
    V = C["verify3"]
    path = out_path(C, "rounds_verify.json")
    res = json.load(open(path)) if os.path.exists(path) else {"evaluations": []}
    for s in (C.get("rounds_fs") or {}).get("seeds", V["seeds"])[len(res["evaluations"]):]:
        say(f"rounds seed {s}")
        res["evaluations"].append(evaluate_uk(C, None, C["fit3"]["scale"], s, V["draws"], kin=True, gaps=True))
        rows = [r for e in res["evaluations"] for r in e["cohorts"]]
        res["cohort"] = with_intervals(mean_rows(rows), res["evaluations"])
        res["seed_means"] = [with_intervals(e["cohort"], [e]) for e in res["evaluations"]]
        write(C, "rounds_verify.json", res)


FS_COLS = ("fs_gap_mean", "fs_gap_sd", "fs_gap_median", "fs_gap_0_2", "fs_gap_3_5", "fs_gap_6_10", "fs_gap_11p")


def spacing_fits(C) -> list[tuple[str, dict]]:
    """The side fits run so far (``spacing_fit*.json``: one per ``spacing_fit.name``)."""
    import glob

    return [(os.path.basename(f)[:-5], json.load(open(f)))
            for f in sorted(glob.glob(out_path(C, "spacing_fit*.json")))]


def spacing_report(C) -> list[str]:
    L = []
    rows = [("UK Biobank FS pairs (n 21,781)", UKB_FS_GAP, None)]
    if os.path.exists(out_path(C, "rounds_verify.json")):
        r = read(C, "rounds_verify.json")
        rows.append((f"rounds @6 (seeds {[e['seed'] for e in r['evaluations']]})", r["cohort"], r["seed_means"]))
    if os.path.exists(out_path(C, "verify3.json")):
        for n, r in read(C, "verify3.json").items():
            rows.append((f"{n} (seeds {[e['seed'] for e in r['evaluations']]})", with_intervals(r["cohort"], r["evaluations"]),
                         [with_intervals(e["cohort"], [e]) for e in r["evaluations"]]))
    for fn, R_ in childless_fits(C):
        if R_.get("verified"):
            r = R_["verified"]
            rows.append((f"{fn} (seeds {[e['seed'] for e in r['evaluations']]})", with_intervals(r["cohort"], r["evaluations"]),
                         [with_intervals(e["cohort"], [e]) for e in r["evaluations"]]))
    if os.path.exists(out_path(C, "spacing.json")):
        if os.path.exists(out_path(C, "verify3.json")):
            sp = set(C["spacing"]["seeds"])
            ev = [e for e in read(C, "verify3.json")["delivered"]["evaluations"] if e["seed"] in sp]
            if ev:
                rows.append((f"spacing reference: delivered at seed(s) {sorted(sp)}",
                             with_intervals(mean_rows([r for e in ev for r in e["cohorts"]]), ev),
                             [with_intervals(e["cohort"], [e]) for e in ev]))
        for n, r in read(C, "spacing.json").items():
            rows.append((f"spacing sensitivity: {n} {r['spec'] or ''}", r["cohort"], r["seed_means"]))
    for fn, R_ in spacing_fits(C):
        for d in R_["design"]:
            rows.append((f"{fn} design { {k: round(v, 3) for k, v in d['theta'].items()} }", d["cohort"], d["seed_means"]))
        if "verified" in R_:
            rows.append((f"{fn} side fit { {k: round(v, 3) for k, v in R_['verified']['theta'].items()} } + {R_['verified']['base_point']} "
                         f"(seeds {[e['seed'] for e in R_['verified']['evaluations']]})",
                         R_["verified"]["cohort"], R_["verified"]["seed_means"]))
    if len(rows) == 1:
        return L
    L += ["## Full-sibling spacing (cohort FS pairs, whole-year gaps) and counts", "",
          "| source | FS gap mean (seed SD) | SD | median | 0-2 | 3-5 | 6-10 | 11+ | PO | FS | deg2 | deg3 | related | deg2 gap 0-9 / 10-19 / 20+ |",
          "|---" * 14 + "|"]
    for n, c, sm in rows:
        L.append(f"| {n} | {_f(c.get('fs_gap_mean'), 2)} ({_f(_seed_sd(sm, 'fs_gap_mean') if sm else None, 2)}) | "
                 + " | ".join(_f(c.get(k), 2 if k in ('fs_gap_sd', 'fs_gap_median') else 3) for k in FS_COLS[1:])
                 + " | " + " | ".join(_f(c.get(k)) for k in ("PO", "FS", "deg2", "deg3", "related"))
                 + " | " + " / ".join(_f(c.get(k), 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p")) + " |")
    L.append("")
    nb = NI_BHROLCHAIN
    pub = {b: float(np.mean([v for y, v in nb["median_months"][b].items() if 1951 <= y <= 1966])) for b in ("B12", "B23", "B34")}
    L += [f"Birth intervals whose later birth falls in {INTERVAL_PERIOD[0]}-{INTERVAL_PERIOD[1]} (recorded year), "
          "intervals of at most 10 years, in months (medians and quartiles with births uniform within "
          "their whole years). Published (Ni Bhrolchain 1987, Tables 3-5, ever-married women, England and "
          f"Wales; 1951-1966 mean of the medians): B12 {pub['B12']:.1f}, B23 {pub['B23']:.1f}, B34 {pub['B34']:.1f}; "
          "IQR B12 33.6 (1951) / 23.9 (1961), B23 42.7 / 32.9; share of 60+ months B12 0.211 (1951) / 0.096 "
          "(1970-71), B23 0.283 / 0.258. Fit targets in the side fit: B12 31, B23 34 months (coordinator).", "",
          "| source | B12 median (seed SD) | B23 median (seed SD) | B34 median | B12 IQR | B23 IQR | B12 60+ | B23 60+ | B12 mean uncapped | B23 mean uncapped |",
          "|---" * 10 + "|"]
    for n, c, sm in rows[1:]:
        if c.get("B12_median") is None:
            continue
        mo = lambda k: _f(12 * c[k], 1) if c.get(k) is not None else "-"
        sd = lambda k: _f(12 * _seed_sd(sm, k), 1) if sm and _seed_sd(sm, k) is not None else "-"
        L.append(f"| {n} | {mo('B12_median')} ({sd('B12_median')}) | {mo('B23_median')} ({sd('B23_median')}) | "
                 f"{mo('B34_median')} | {mo('B12_iqr')} | {mo('B23_iqr')} | {_f(c.get('B12_share_5plus'), 3)} | "
                 f"{_f(c.get('B23_share_5plus'), 3)} | {mo('B12_mean_uncapped')} | {mo('B23_mean_uncapped')} |")
    L.append("")
    fits = [(fn, R_) for fn, R_ in spacing_fits(C) if "verified" in R_]
    if fits:
        L += ["Completed family size of generation 6's women (the baseline's generation; tilted ONS target "
              "0.192 / 0.207 / 0.291 / 0.167 / 0.143 for 0 / 1 / 2 / 3 / 4+):", ""]
        src = [(f"{fn} side fit", [e["population"] for e in R_["verified"]["evaluations"]]) for fn, R_ in fits]
        if os.path.exists(out_path(C, "verify3.json")):
            src.insert(0, ("delivered", [e["population"] for e in read(C, "verify3.json")["delivered"]["evaluations"]]))
        for n, pp in src:
            f = {k: _pop_mean(pp, ["family", "6", k]) for k in ("childless", "share_1", "share_2", "share_3", "share_4", "share_5p", "mean", "fs_span_mean")}
            four = (f["share_4"] or 0) + (f["share_5p"] or 0)
            L.append(f"- {n}: {_f(f['childless'], 3)} / {_f(f['share_1'], 3)} / {_f(f['share_2'], 3)} / "
                     f"{_f(f['share_3'], 3)} / {four:.3f}; mean {_f(f['mean'], 2)}; full-sibship span {_f(f['fs_span_mean'])}")
        L.append("")
    return L


# -- population level: the baseline's spacing at constant size -------------------------------------

def population_gaps(pop, g: int) -> dict:
    """Birth-year gaps in the whole population (no cohort draw): full siblings both in
    generation ``g`` (absolute whole-year gap: mean, SD, median, shares 0-2 / 3-5 / 6-10 / 11+)
    and aunts or uncles (full siblings of a parent) with their nieces and nephews in ``g`` (the
    younger's year minus the older's: mean, SD, shares 0-9 / 10-19 / 20+ of the absolute gap)."""
    from popstatgensim.population import relatives as R

    by = np.asarray(pop.individuals.attrs["birth_year"], dtype=np.float64)
    gen = np.asarray(pop.individuals.generation)
    who = np.flatnonzero((gen >= g - 1) & (gen <= g))
    out = {}
    pr = R.full_siblings(pop.pedigree, np.flatnonzero(gen == g))
    d = np.abs(np.rint(by[pr[:, 1]]) - np.rint(by[pr[:, 0]]))
    if d.size:
        out["fs"] = {"n": int(d.size), "mean": float(d.mean()), "sd": float(d.std()), "median": float(np.median(d)),
                     "0_2": float(np.mean(d <= 2)), "3_5": float(np.mean((d >= 3) & (d <= 5))),
                     "6_10": float(np.mean((d >= 6) & (d <= 10))), "11p": float(np.mean(d >= 11))}
    pr = R.avuncular(pop.pedigree, who)
    pr = pr[gen[pr[:, 1]] == g]
    d = by[pr[:, 1]] - by[pr[:, 0]]
    if d.size:
        a_ = np.abs(d)
        out["av"] = {"n": int(d.size), "mean": float(d.mean()), "sd": float(d.std()),
                     "0_9": float(np.mean(a_ < 10)), "10_19": float(np.mean((a_ >= 10) & (a_ < 20))),
                     "20p": float(np.mean(a_ >= 20))}
    return out


def baseline_spacing_reading(C, pop) -> dict:
    """The constant-size population's readings for the spacing fit: per adults' generation the
    family reading (offspring distribution, mother's ages, birth intervals by order), averaged
    over ``spacing_baseline.generations``, and the population's full-sibling and aunt/uncle gaps
    among the offspring of the last of them."""
    SB = C["spacing_baseline"]
    fam = family_reading(pop)
    gens = [str(g) for g in SB["generations"] if str(g) in fam]
    keys = sorted({k for g in gens for k, v in fam[g].items() if isinstance(v, (int, float))})
    avg = {k: float(np.mean([fam[g][k] for g in gens if fam[g].get(k) is not None]))
           for k in keys if any(fam[g].get(k) is not None for g in gens)}
    return {"family": fam, "mean_over_generations": avg, "generations": gens,
            "gaps": population_gaps(pop, int(gens[-1]) + 1)}


def baseline_spacing_cost(C, st: dict) -> float:
    T = C["spacing_baseline"]["targets"]
    return float(sum(((st[k] - t["value"]) / t["tolerance"]) ** 2 for k, t in T.items()
                     if t.get("use", "fit") == "fit" and st.get(k) is not None))


def stage_spacing_baseline(C, a):
    """Population level (no cohort draw): the baseline's two spacing inputs
    (``spacing_baseline.parameters``: shifts of the parity factors and of the pair-duration
    boost) fitted at constant size to the published median birth intervals (Ni Bhrolchain 1987,
    capped at 10 years), for each ``spacing_baseline.base_points`` (the former birth_gap 0 and 1): central
    composite design at ``seeds``, quadratic surface, minimum, verified at ``verify_seeds`` with
    the unchanged baseline at the same seeds as the reference."""
    from scipy.optimize import minimize

    SB = C["spacing_baseline"]
    S = MF.PopulationSetup(n=int(SB["n"]), generations=int(SB["generations_run"]))
    par = parametrization(C).with_values(C["baseline"].get("fixed") or {})
    base = baseline_values(C)
    ps = [dict(p) for p in SB["parameters"]]
    path = out_path(C, "spacing_baseline.json")
    res = json.load(open(path)) if os.path.exists(path) else {}

    def values_at(point, th):
        v = dict(base)
        for k, x in (point.get("set") or {}).items():
            v[k] = x
        for p in ps:
            for k, d in p["shift"].items():
                tr = LEVER_TRANSFORMS.get(k, "log")
                v[k] = _itr(tr, _tr(tr, float(v[k])) + float(th[p["name"]]) * float(d))
        return v

    def evaluate(v, seeds):
        out = []
        for sd in seeds:
            pop = MF.simulate(S, par.build(v), int(sd))
            out.append({"seed": int(sd), **baseline_spacing_reading(C, pop)})
        return out

    def summary(evs):
        ks = evs[0]["mean_over_generations"].keys()
        st = {k: float(np.mean([e["mean_over_generations"][k] for e in evs if k in e["mean_over_generations"]]))
              for k in ks}
        for grp in ("fs", "av"):
            for k in (evs[0]["gaps"].get(grp) or {}):
                st[f"{grp}_{k}"] = float(np.mean([e["gaps"][grp][k] for e in evs if grp in e["gaps"]]))
        return st

    if "reference" not in res or [e["seed"] for e in res["reference"]["evaluations"]] != list(SB["verify_seeds"]):
        say("spacing_baseline reference (the baseline unchanged)")
        evs = evaluate(base, SB["verify_seeds"])
        res["reference"] = {"values": base, "evaluations": evs, "summary": summary(evs)}
        write(C, "spacing_baseline.json", res)
    for bp in SB["base_points"]:
        name = bp["name"]
        point = {k: v for k, v in bp.items() if k != "name"}
        R_ = res.setdefault(name, {"point": point, "design": []})
        done = {json.dumps(d["theta"], sort_keys=True) for d in R_["design"]}
        for th in design_points(ps):
            if json.dumps(th, sort_keys=True) in done:
                continue
            evs = evaluate(values_at(point, th), SB["seeds"])
            st = summary(evs)
            R_["design"].append({"theta": th, "summary": st, "cost": baseline_spacing_cost(C, st)})
            done.add(json.dumps(th, sort_keys=True))
            say(f"  {name} design {th}: B12 {12 * st.get('B12_median_cap10', float('nan')):.1f} mo, "
                f"B23 {12 * st.get('B23_median_cap10', float('nan')):.1f} mo, childless {st.get('childless', float('nan')):.3f}, "
                f"FS gap {st.get('fs_mean', float('nan')):.2f}; cost {baseline_spacing_cost(C, st):.2f}")
            write(C, "spacing_baseline.json", res)
        X, names = quad_features(ps, [d["theta"] for d in R_["design"]])
        surf = {}
        for k in [t for t in SB["targets"]]:
            y = np.array([d["summary"][k] for d in R_["design"]])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            surf[k] = coef.tolist()

        def predict(th):
            Xp, _ = quad_features(ps, [th])
            return {k: float(Xp[0] @ np.array(c)) for k, c in surf.items()}

        best = None
        for d in R_["design"]:
            r = minimize(lambda u: baseline_spacing_cost(C, predict({p["name"]: float(x) for p, x in zip(ps, u)})),
                         [d["theta"][p["name"]] for p in ps], bounds=[tuple(p["bounds"]) for p in ps], method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        th = {p["name"]: float(x) for p, x in zip(ps, best.x)}
        R_["surface"] = surf
        R_["minimum"] = {"theta": th, "predicted": predict(th), "predicted_cost": float(best.fun)}
        if R_.get("verified", {}).get("theta") != th:
            v = values_at(point, th)
            evs = evaluate(v, SB["verify_seeds"])
            st = summary(evs)
            R_["verified"] = {"theta": th, "values": v, "evaluations": evs, "summary": st,
                              "cost": baseline_spacing_cost(C, st)}
        write(C, "spacing_baseline.json", res)
        st = R_["verified"]["summary"]
        say(f"  {name} verified {th}: B12 {12 * st['B12_median_cap10']:.1f} mo, B23 {12 * st['B23_median_cap10']:.1f} mo; "
            f"cost {R_['verified']['cost']:.2f}")


def spacing_baseline_report(C) -> list[str]:
    if not os.path.exists(out_path(C, "spacing_baseline.json")):
        return []
    res = read(C, "spacing_baseline.json")
    SB = C["spacing_baseline"]
    L = ["## Population level: the baseline's spacing at constant size (no cohort draw)", "",
         f"Constant size, {SB['n']} per generation, {SB['generations_run']} generations; readings "
         f"averaged over adults' generations {', '.join(map(str, SB['generations']))}; gaps among the "
         f"offspring of the last of them. Targets: Ni Bhrolchain (1987) median intervals among mothers "
         "with the next birth within 10 years, B12 31 and B23 34 months (tolerance 3 months). Fitted: "
         + "; ".join(f"{p['name']} (shift on the log scale of {', '.join(p['shift'])})" for p in SB["parameters"])
         + f". Verified at seeds {SB['verify_seeds']} (the reference: the baseline unchanged, same seeds).", "",
         "| point | inputs | B12 median (mo) | B23 median (mo) | B12 / B23 mean uncapped (y) | childless / 1 / 2 / 3 / 4 / 5+ | mean (var) | "
         "age at a birth (SD) | first / last birth | FS gap mean (SD), median | FS 0-2 / 3-5 / 6-10 / 11+ | AV gap mean (SD) | AV 0-9 / 10-19 / 20+ | cost |",
         "|---" * 14 + "|",
         "| published | | 31 (1951-1966: 27.7-34.4) | 34 (32.2-34.9) | | ONS 1920 cohort: 0.21 / 0.21 / 0.27 / 0.16 / 0.15 (4+) | | | | "
         "UK Biobank FS: 4.73 (3.34), 4 | 0.290 / 0.397 / 0.242 / 0.070 | | | |"]

    def row(name, inputs, st, cost):
        f = lambda k, d=3: _f(st.get(k), d)  # noqa: E731
        return (f"| {name} | {inputs} | {_f(12 * st['B12_median_cap10'], 1)} | {_f(12 * st['B23_median_cap10'], 1)} | "
                f"{f('B12_mean', 2)} / {f('B23_mean', 2)} | {f('childless')} / {f('share_1')} / {f('share_2')} / {f('share_3')} / "
                f"{f('share_4')} / {f('share_5p')} | {f('mean', 2)} ({f('var', 2)}) | {f('age_birth_mean', 1)} ({f('age_birth_sd', 1)}) | "
                f"{f('age_first', 1)} / {f('age_last', 1)} | {f('fs_mean', 2)} ({f('fs_sd', 2)}), {f('fs_median', 1)} | "
                f"{f('fs_0_2')} / {f('fs_3_5')} / {f('fs_6_10')} / {f('fs_11p')} | {f('av_mean', 1)} ({f('av_sd', 1)}) | "
                f"{f('av_0_9')} / {f('av_10_19')} / {f('av_20p')} | {_f(cost, 2)} |")

    L.append(row("baseline (unchanged)", "-", res["reference"]["summary"], baseline_spacing_cost(C, res["reference"]["summary"])))
    for bp in SB["base_points"]:
        R_ = res.get(bp["name"])
        if not R_ or "verified" not in R_:
            continue
        th = R_["verified"]["theta"]
        L.append(row(f"fitted, {bp['name']}", f"{R_['point']}; " + ", ".join(f"{k} {v:.3f}" for k, v in th.items()),
                     R_["verified"]["summary"], R_["verified"]["cost"]))
    L.append("")
    return L


def stage_recruit(C, a):
    """Sensitivity of the cohort to how strongly participation is shared within families
    (``recruit.params``: values of the ascertainment's parameters, e.g. ``family_sd``, the SD of
    a participation effect shared by a nuclear family and center), at a point of the capped fit
    (``recruit.point``: a minimum of ``fit2.json``). Each seed's population is simulated once
    and every setting draws its cohorts from it."""
    R_ = C["recruit"]
    ctx = (read(C, "ways.json"), read(C, "anchor.json"), baseline_values(C))
    th = read(C, "fit2.json")["minima"][R_["point"]]["theta"]
    base, ov = fit2_model(C, th, ctx)
    path = out_path(C, "recruit.json")
    res = json.load(open(path)) if os.path.exists(path) else {"theta": th, "settings": {}}
    if res.get("theta") != th:
        res = {"theta": th, "settings": {}}
    for s in R_["seeds"]:
        if all(str(s) in res["settings"].get(json.dumps(p, sort_keys=True), {}).get("by_seed", {})
               for p in R_["params"]):
            continue
        say(f"recruit seed {s}")
        pop = run_uk(C, build_model(C, base, ov), C["fit2"]["scale"], s)
        for p in R_["params"]:
            key = json.dumps(p, sort_keys=True)
            ent = res["settings"].setdefault(key, {"params": p, "by_seed": {}})
            if str(s) in ent["by_seed"]:
                continue
            ent["by_seed"][str(s)] = cohort_reading(C, pop, s, R_["draws"], C["fit2"]["scale"], params=p)
            rows = [r for v in ent["by_seed"].values() for r in v]
            ent["cohort"] = mean_rows(rows)
            ent["seed_means"] = [mean_rows(v) for v in ent["by_seed"].values()]
            write(C, "recruit.json", res)
    for key, ent in res["settings"].items():
        c = ent["cohort"]
        say(f"  {ent['params']}: " + ", ".join(f"{k} {c.get(k, float('nan')):.3g}" for k in
                                               ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "yield")))


def recruit_report(C) -> list[str]:
    if not os.path.exists(out_path(C, "recruit.json")):
        return []
    R_ = read(C, "recruit.json")
    L = [f"## Participation shared within families (at {C['recruit']['point']}: {R_['theta']}; same "
         f"populations for every setting, seeds {C['recruit']['seeds']}, {C['recruit']['draws']} cohorts each)", "",
         "| ascertainment parameters | PO | FS | deg2 | deg3 | HS | AV | 1C | gap 0-9 | 10-19 | 20+ | yield |",
         "|---" * 12 + "|"]
    for ent in R_["settings"].values():
        c, sm = ent["cohort"], ent["seed_means"]
        L.append(f"| {ent['params']} | " + " | ".join(f"{_f(c.get(k))} ({_f(_seed_sd(sm, k))})"
                                                      for k in ("PO", "FS", "deg2", "deg3"))
                 + " | " + " | ".join(_f(c.get(k)) for k in ("deg2_HS", "deg2_AV", "deg3_1C"))
                 + " | " + " | ".join(_f(c.get(k), 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p"))
                 + f" | {_f(c.get('yield'), 4)} |")
    return L + [""]


def generation_yields(C, evs: list[dict], params: dict | None = None) -> dict:
    """Per-generation cohort yields of a verified point (``profiles.build`` convention:
    ``y_g`` = cohort members of generation ``g`` / its size, ``g`` = 0 for the latest generation,
    -1, -2, ...): mean over seeds of each seed's mean over its cohort draws, SE over seeds, and the
    measurement conditions."""
    per_seed = []
    for e in evs:
        sizes = e["population"]["sizes"]
        G = len(sizes) - 1
        ys = {}
        for r in e["cohorts"]:
            for g, c in r["by_generation"].items():
                ys.setdefault(int(g) - G, []).append(c / sizes[int(g)])
        per_seed.append({g: float(np.mean(v + [0.0] * (len(e["cohorts"]) - len(v)))) for g, v in ys.items()})
    gens = sorted({g for p_ in per_seed for g in p_}, reverse=True)
    vals = {g: np.array([p_.get(g, 0.0) for p_ in per_seed]) for g in gens}
    n = len(per_seed)
    return {"values": {str(g): float(v.mean()) for g, v in vals.items()},
            "se": {str(g): (float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else None) for g, v in vals.items()},
            "sum": float(sum(v.mean() for v in vals.values())),
            "conditions": {"population": "the reduced UK population (uk section of the setup: last "
                                         f"{C['uk']['generations']} generations of {C['uk']['profile']}'s "
                                         "run-in, England and Wales births tail, independent founders)",
                           "n_latest": int(evs[0]["population"]["sizes"][-1]) if evs else None,
                           "scale": evs[0].get("scale") if evs else None,
                           "seeds": [e["seed"] for e in evs], "draws_per_seed": len(evs[0]["cohorts"]) if evs else 0,
                           "ascertainment": C["uk"]["ascertainment"], "ascertainment_params": params or {},
                           "se": "over seeds (draws averaged within a seed)"}}


def variants(C) -> list[tuple]:
    """The verified variants of the delivered fit: ``(name, point, targets, note)``."""
    out = []
    for fn, r in childless_fits(C):
        if "verified" in r:
            out.append((fn.replace("childless_fit", "childless_constrained"), r["verified"],
                        {**C[C["fit3"]["targets"]], "childless": {"ons_targets": r["ons_targets"],
                                                                  "tolerance": r["tolerance"]}},
                        f"The delivered fit with the childless share of generations {', '.join(r['generations'])} "
                        "pulled toward ONS's completed childlessness (2018 bulletin, Figure 4)."))
    for fn, r in spacing_fits(C):
        if "verified" in r:
            v = {**r["verified"], "theta": {**r["verified"]["theta"], "base_point": r["verified"]["base_point"],
                                            "share_propensity": delivered_share(C)}}
            out.append((fn.replace("spacing_fit", "spacing_side_fit"), v, C[C["spacing_fit"]["targets"]],
                        "Side fit of the spacing inputs (every generation) to the counts plus UK Biobank's "
                        "full-sibling gap and Ni Bhrolchain (1987) median birth intervals."))
    return out


def stage_export2(C, a):
    """Write the capped fit as a fitted profile ``profiles/data/mating_fits/<name>.json`` beside
    the first provisional one (never over it): arm ``A`` is ``export2.arm`` (a point of
    ``verify3.json``); every verified point is kept under ``by_targets``."""
    from popstatgensim.profiles.mating_fit.fitted import FITTED_DIR, FITTED_SCHEMA

    V = read(C, "verify3.json")
    E = C["export2"]
    if C["name"] == "uk_yearly_provisional":
        raise ValueError("export2 would overwrite the first provisional fit; give the config another name")

    def arm(b):
        return {"theta": b["theta"], "values": b["values"], "overrides": b["overrides"],
                "founders_birth_year": [b["values"]["founder_birth_year.mean"],
                                        b["values"]["founder_birth_year.sd"]],
                "cohort_out_of_seed": b["cohort"], "cohort_out_of_seed_seed_means": b["seed_means"],
                "fresh_seeds": C["verify3"]["seeds"], "cohort_yield": b["cohort"].get("yield"),
                "cost_out_of_seed": b.get("cost"), "cost_out_of_seed_v2_gap": b.get("cost_gap"),
                "cost_out_of_seed_v1": b.get("cost_v1"), "cost_out_of_seed_counts": b.get("cost_counts"),
                "generation_yields": generation_yields(C, b["evaluations"],
                                                       {k: float(b["theta"][k]) for k in RECRUIT_KEYS if b["theta"].get(k)}),
                "generation_birth_years": [e["population"]["birth_year"] for e in b["evaluations"]],
                "family_by_generation": [e["population"]["family"] for e in b["evaluations"]],
                "ne_by_generation": [e["population"]["ne"] for e in b["evaluations"]]}

    fit = read(C, "fit3.json")
    doc = {"schema": FITTED_SCHEMA, "name": C["name"], "status": "provisional",
           "date": time.strftime("%Y-%m-%d"), "note": E["note"], "default_arm": "A",
           "parametrization": parametrization(C).to_dict(),
           "setup": {"uk": C["uk"], "cohort_targets": C[C["fit3"]["targets"]],
                     "driver": "validation/mating_fit_uk/run.py", "config": C},
           "anchor": read(C, "anchor.json"), "arms": {"A": arm(V[E["arm"]])},
           "by_targets": {k: arm(b) for k, b in V.items()},
           # variants beside the delivered fit (user decisions of 2026-12-16), when run
           "variants": {k: {**arm(b), "targets": t, "note": n} for k, b, t, n in variants(C)},
           "fit_surface": fit.get("surface"), "fit_minima": fit.get("minima"),
           "baseline_record": MF.MatingFitRecord.read(src_path(C, "baseline.json")).to_dict()}
    os.makedirs(FITTED_DIR, exist_ok=True)
    p = os.path.join(FITTED_DIR, f"{C['name']}.json")
    with open(p, "w") as f:
        json.dump(doc, f, indent=1, default=_json_default)
    say(f"wrote {p}")


def fit2_report(C) -> list[str]:
    L = []
    if os.path.exists(out_path(C, "fit2.json")):
        R_ = read(C, "fit2.json")
        F = C["fit2"]
        L += [f"## Capped fit: design (scale {F['scale']}, seeds {F['seeds']}, {F['draws']} cohorts each; "
              f"cost on {F.get('targets', 'cohort_targets_corrected_gap')})", "",
              "Parameters: " + "; ".join(
                  f"{p['name']} ({p.get('kind', 'way_share')}, bounds {p['bounds']}"
                  + (f", shift per unit {p['shift']}, weights by adults' generation {p['weights']}"
                     if p.get("kind") == "lever" else "") + ")" for p in F["parameters"]), "",
              "| design point | PO | FS | deg2 | deg3 | gap 0-9 | 10-19 | 20+ | cost |", "|---" * 9 + "|"]
        for d in R_["design"]:
            c = d["cohort"]
            L.append(f"| {', '.join(f'{k}={v:.2f}' for k, v in d['theta'].items())} | "
                     + " | ".join(_f(c.get(k)) for k in ("PO", "FS", "deg2", "deg3"))
                     + " | " + " | ".join(_f(c.get(k), 3) for k in ("deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p"))
                     + f" | {d['cost']:.2f} |")
        L.append("")
        for k, m in (R_.get("minima") or {}).items():
            L.append(f"- {k}: {m['theta']}; predicted cost {m['predicted_cost']:.2f}; predicted "
                     + ", ".join(f"{q} {m['predicted'][q]:.3g}" for q in
                                 ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p")))
        L += ["", "Surface (linear terms, units per half range; rmse): " + "; ".join(
            f"{k}: " + ", ".join(f"{n} {v:+.3g}" for n, v in R_["surface"][k]["coef"].items()
                                 if n != "1" and "*" not in n) + f" ({R_['surface'][k]['rmse']:.3g})"
            for k in ("PO", "FS", "deg2", "deg3", "deg2_gap_0_9", "deg2_gap_20p") if k in R_["surface"]), ""]
    if os.path.exists(out_path(C, "verify2.json")):
        V = read(C, "verify2.json")
        L += [f"## Capped fit out of seed (seeds {C['verify2']['seeds']}, {C['verify2']['draws']} cohorts each)", "",
              "| point | theta | cost (@2 + gaps) | cost @2 | cost @1 |", "|---|---|---|---|---|"]
        for n, r in V.items():
            L.append(f"| {n} | {r['theta']} | {r['cost']:.2f} | {r['cost_v2']:.2f} | {r['cost_v1']:.2f} |")
        L.append("")
        pts = [(n, r["cohort"], r["seed_means"], r["evaluations"]) for n, r in V.items()]
        if os.path.exists(src_path(C, "compare.json")):
            evs = list(read(C, "compare.json").get("rounds", {}).values())
            if evs:
                pts.insert(0, ("rounds @6 (compare stage of config.yaml, seeds 101-104)",
                               mean_rows([r for e in evs for r in e["cohorts"]]), [e["cohort"] for e in evs], evs))
        L += tables_report(pts)
        L += ["### Birth-year gaps between relatives (generation 7; mean or mean absolute, SD) and multi-mate "
              "mothers", ""]
        for n, r in V.items():
            pops = [e["population"] for e in r["evaluations"]]
            g = []
            for cls in ("full_siblings", "half_siblings", "avuncular", "first_cousins"):
                stat = "mean" if cls == "avuncular" else "mean_abs"
                g.append(f"{cls} {_f(_pop_mean(pops, ['gaps', '7', cls, stat]))} "
                         f"({_f(_pop_mean(pops, ['gaps', '7', cls, 'sd']))})")
            mm = [_pop_mean(pops, ["multi_mate_mothers", "share", str(t)]) for t in (5, 6)]
            L.append(f"- {n}: " + "; ".join(g) + f"; multi-mate mothers gens 5, 6: {_f(mm[0], 3)}, {_f(mm[1], 3)}")
        L.append("")
    return L


def famcensus_label(C, a) -> tuple[str, str]:
    """``(label, fit)`` of the famcensus stage: ``--fit`` (a fitted profile name or the path of a
    profile file; ``rounds`` for the rounds model; default ``famcensus.fit``, else the config's
    ``name``) with ``--arm`` (default ``famcensus.arm``, else ``A``)."""
    F = C.get("famcensus", {})
    fit = getattr(a, "fit", None) or F.get("fit") or C["name"]
    if fit == "rounds":
        return "rounds", fit
    arm = getattr(a, "arm", None) or F.get("arm") or "A"
    return f"{os.path.splitext(os.path.basename(fit))[0]}:{arm}", fit


def famcensus_model(C, a):
    """The model to run: a `YearlyMating` of a fit record's arm, or None for the rounds model."""
    from popstatgensim.profiles.mating_fit.fitted import fitted_model

    label, fit = famcensus_label(C, a)
    if fit == "rounds":
        return None
    arm = getattr(a, "arm", None) or C.get("famcensus", {}).get("arm") or "A"
    return fitted_model(fit, arm=arm)


def stage_famcensus(C, a):
    """Family sizes of ever-mated women against the 1946 Family Census (a check, nothing fitted;
    `famcensus.py`). Runs the whole UK population (``famcensus.scale``, ``famcensus.seeds``) with
    the fit's model (``--fit``, ``--arm``; ``--fit rounds`` for the rounds model, which has no
    mate-pair history, so only the all-women rows by generation) and keeps aggregates in
    ``famcensus_<label>.json`` (``--resume`` skips finished seeds). Population level only: whole
    generations, never a recruited cohort."""
    import famcensus as FC

    K = C["famcensus"]
    label, _ = famcensus_label(C, a)
    name = f"famcensus_{label.replace(':', '_')}.json"
    res = json.load(open(out_path(C, name))) if (a.resume and os.path.exists(out_path(C, name))) else {}
    res = {"label": label, "fit": famcensus_label(C, a)[1], "scale": K["scale"], "seeds": res.get("seeds", {}),
           "windows": [list(w) for w in K.get("windows", FC.WINDOWS)]}
    model = famcensus_model(C, a)
    windows = [tuple(w) for w in res["windows"]]
    for s in K["seeds"]:
        if str(s) in res["seeds"]:
            continue
        say(f"famcensus {label} seed {s}")
        t0 = time.time()
        pop = run_uk(C, model, K["scale"], s)
        res["seeds"][str(s)] = FC.read_population(pop, windows)
        res["seeds"][str(s)]["seconds"] = round(time.time() - t0, 1)
        write(C, name, res)
    say(f"famcensus {label}: {len(res['seeds'])} seeds -> {out_path(C, name)}")


def stage_famcensus_report(C, a):
    """Tables of every ``famcensus_*.json`` in the output directory beside the census rows
    (`famcensus.py`); writes ``famcensus_report.md``."""
    import glob

    import famcensus as FC

    fits, sds, ns = {}, {}, {}
    for path in sorted(glob.glob(out_path(C, "famcensus_*.json"))):
        r = json.load(open(path))
        seeds = list(r["seeds"].values())
        if not seeds:
            continue
        m, sd = FC.mean_readings([{k: v for k, v in x.items() if k not in ("seconds", "has_history")}
                                  for x in seeds])
        fits[r["label"]], sds[r["label"]] = m, sd
        ns[r["label"]] = (len(seeds), r["scale"])
    windows = [tuple(w) for w in C["famcensus"].get("windows", FC.WINDOWS)]
    L = ["# Family sizes of ever-mated women against the 1946 Family Census (check; nothing fitted)", "",
         "Population level, whole generations pooled by the year of the woman's first mate pair; no recruited "
         "cohort. The simulated means carry the SD over seeds in brackets. " + "; ".join(f"{k}: {n} seeds at scale {sc}" for k, (n, sc) in ns.items()) + ".", "",
         "**Caveats.** " + FC.CAVEATS, "",
         "## By year of first marriage (Tables B.1-B.37, pooled)", ""]
    L += FC.window_table(FC.census_by_window(windows), {k: v for k, v in fits.items() if v.get("windows")},
                         sds=sds)
    L += ["", "## By age at first marriage within marriage groups (Tables C)", ""]
    L += FC.age_table(FC.census_by_age(), {k: v for k, v in fits.items() if v.get("ages")})
    L += ["", "## By generation (women of each generation; the latest generation has no offspring yet)", ""]
    L += FC.generation_table(fits)
    txt = "\n".join(L) + "\n"
    with open(out_path(C, "famcensus_report.md"), "w") as f:
        f.write(txt)
    print(txt)


# -- confirmation and seed spreads of a delivered fit (held items 1 and 2, released 2026-12-16) --

def confirm_label(C, a) -> tuple[str, str, str | None]:
    """``(label, fit, arm)`` of the confirm stage: ``--fit`` (a fitted profile name or a path;
    ``rounds`` for the rounds model; default ``confirm.fit``) with ``--arm`` (default
    ``confirm.arm``, else ``A``)."""
    K = C.get("confirm", {})
    fit = getattr(a, "fit", None) or K.get("fit") or C["name"]
    if fit == "rounds":
        return "rounds", fit, None
    arm = getattr(a, "arm", None) or K.get("arm") or "A"
    return f"{os.path.splitext(os.path.basename(fit))[0]}_{arm}", fit, arm


def confirm_file(C, label: str, scale: float, seed: int) -> str:
    d = out_path(C, "confirm")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{label}_scale{float(scale):g}_seed{int(seed)}.json")


def stage_confirm(C, a):
    """One UK population per seed with a delivered fit (``--fit``, ``--arm``; ``--fit rounds``
    for the rounds model) at ``confirm.scale`` (1.0: the full 20,000-cohort size), read whole:
    cost by step (seconds per generation and stage, peak memory after the run and after each
    reading), the population-level outcomes (`pop_reading`: generation birth years, family
    sizes, childlessness, birth intervals, relatives' birth-year gaps, multi-mate share; the
    Family Census rows, `famcensus.read_population`) and the cohort readings of
    ``uk.ascertainment`` (``confirm.draws`` cohorts; provisional while the recruitment model is
    on hold, never used for tuning). One JSON per seed in ``out/confirm`` (aggregates only), so
    seeds run as separate jobs; a finished seed is skipped."""
    import famcensus as FC
    from popstatgensim.profiles.mating_fit.fitted import fitted_model

    K = C["confirm"]
    label, fit, arm = confirm_label(C, a)
    scale = float(K["scale"])
    model = None if fit == "rounds" else fitted_model(fit, arm=arm)
    windows = [tuple(w) for w in C.get("famcensus", {}).get("windows", FC.WINDOWS)]
    for s in K["seeds"]:
        path = confirm_file(C, label, scale, s)
        if os.path.exists(path):
            say(f"confirm {label} scale {scale:g} seed {s}: done already")
            continue
        say(f"confirm {label} scale {scale:g} seed {s}")
        t0 = time.time()
        pop = run_uk(C, model, scale, s)
        t1 = time.time()
        cost = {"run_s": t1 - t0, "peak_gb_run": peak_gb(), "generations": int(pop.generation),
                "sizes": [int(x) for x in pop.individuals.generation_sizes],
                "timing_by_generation": [{k: float(v) for k, v in (e.get("timing") or {}).items()
                                          if isinstance(v, (int, float))} for e in pop.log]}
        say(f"  run {cost['run_s']:.0f} s, peak {cost['peak_gb_run']:.2f} GB")
        rows = cohort_reading(C, pop, s, int(K.get("draws", 4)), scale)
        t2 = time.time()
        cost.update({"cohort_s": t2 - t1, "peak_gb_cohort": peak_gb()})
        say(f"  cohorts {cost['cohort_s']:.0f} s, peak {cost['peak_gb_cohort']:.2f} GB")
        pr = pop_reading(C, pop, kin=bool(K.get("kin", True)), gaps=bool(K.get("gaps", True)))
        t3 = time.time()
        cost.update({"population_s": t3 - t2, "peak_gb_population": peak_gb()})
        say(f"  population {cost['population_s']:.0f} s, peak {cost['peak_gb_population']:.2f} GB")
        fc = FC.read_population(pop, windows)
        t4 = time.time()
        cost.update({"famcensus_s": t4 - t3, "peak_gb": peak_gb(), "total_s": t4 - t0})
        say(f"  famcensus {cost['famcensus_s']:.0f} s, peak {cost['peak_gb']:.2f} GB")
        _atomic_json(path, {"label": label, "fit": fit, "arm": arm, "scale": scale, "seed": int(s),
                            "cost": cost, "cohorts": rows, "cohort": mean_rows(rows),
                            "population": pr, "famcensus": fc})
        del pop


#: Population-level quantities of the confirm report: (row label, path into a seed's file).
CONFIRM_POP_ROWS = (
    [(f"mean birth year, gen {g}", ("population", "birth_year", g, 0)) for g in range(1, 9)]
    + [(f"birth-year SD, gen {g}", ("population", "birth_year", g, 1)) for g in (5, 6, 7, 8)]
    + [(f"women of gen {g}: {lab}", ("population", "family", str(g), k))
       for g in (4, 5, 6, 7)
       for lab, k in (("childless", "childless"), ("mean offspring", "mean"), ("variance", "var"),
                      ("1 offspring", "share_1"), ("2", "share_2"), ("3", "share_3"), ("4", "share_4"),
                      ("5+", "share_5p"), ("mother's age at a birth", "age_birth_mean"),
                      ("age at first birth", "age_first"), ("age at last birth", "age_last"),
                      ("B12 median (years, capped 10)", "B12_median_cap10"),
                      ("B23 median (years, capped 10)", "B23_median_cap10"),
                      ("full-sibship span (2+)", "fs_span_mean"))]
    + [(f"women of gen {g}: childless, born in ONS years", ("population", "family", str(g), "childless_ons"))
       for g in (6, 7)]
    + [(f"multi-mate mothers, gen {g}", ("population", "multi_mate_mothers", "share", str(g))) for g in (5, 6, 7)]
    + [(f"birth intervals 1951-1966: {b} median (years)", ("population", "intervals", b, "median"))
       for b in ("B12", "B23")]
    + [(f"gen {g}: {cls} birth-year gap, {st}", ("population", "gaps", str(g), cls, st))
       for g in (7, 6)
       for cls, sts in (("full_siblings", ("mean_abs", "sd")), ("half_siblings", ("mean_abs", "sd")),
                        ("avuncular", ("mean", "sd")), ("first_cousins", ("mean_abs", "sd")),
                        ("mother_offspring", ("mean", "sd")), ("father_offspring", ("mean", "sd")))
       for st in sts]
    + [(f"born 1937-1970: {k} per person", ("population", "window", k))
       for k in ("FS", "HS", "AV", "deg2", "1C")]
    + [(f"born 1937-1970: degree-2 gap share {b}", ("population", "window", f"deg2_gap_{b}"))
       for b in ("0_9", "10_19", "20p")])


def _dig(x, path):
    for k in path:
        if isinstance(x, dict):
            x = x.get(k)
        elif isinstance(x, list) and isinstance(k, int) and -len(x) <= k < len(x):
            x = x[k]
        else:
            return None
        if x is None:
            return None
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _mean_sd(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else None), len(v)


def confirm_summary(C) -> dict:
    """Mean and SD over seeds of every reading of ``out/confirm``, by (label, scale)."""
    import glob

    groups: dict = {}
    for p in sorted(glob.glob(os.path.join(out_path(C, "confirm"), "*.json"))):
        r = json.load(open(p))
        groups.setdefault((r["label"], float(r["scale"])), []).append(r)
    out = {}
    for (label, scale), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        key = f"{label}@{scale:g}"
        cost = {}
        for k in ("run_s", "cohort_s", "population_s", "famcensus_s", "total_s", "peak_gb_run",
                  "peak_gb_cohort", "peak_gb_population", "peak_gb"):
            m, sd, _ = _mean_sd([r["cost"].get(k) for r in rs])
            cost[k] = {"mean": m, "sd": sd}
        G = rs[0]["cost"]["generations"]
        m, sd, _ = _mean_sd([r["cost"]["run_s"] / max(1, r["cost"]["generations"]) for r in rs])
        cost["s_per_generation"] = {"mean": m, "sd": sd}
        cost["sizes"] = rs[0]["cost"]["sizes"]
        stages = sorted({k for r in rs for e in r["cost"]["timing_by_generation"][1:] for k in e})
        cost["stage_s_by_generation"] = {
            st: [_mean_sd([(r["cost"]["timing_by_generation"][g] if g < len(r["cost"]["timing_by_generation"])
                            else {}).get(st) for r in rs])[0]
                 for g in range(1, G + 1)] for st in stages}
        pop = {lab: dict(zip(("mean", "sd", "n"), _mean_sd([_dig(r, path) for r in rs])))
               for lab, path in CONFIRM_POP_ROWS}
        seed_means = [r["cohort"] for r in rs]
        coh = {q: dict(zip(("mean", "sd", "n"), _mean_sd([m.get(q) for m in seed_means])))
               for q in COHORT_KEYS + ("yield",) if any(q in m for m in seed_means)}
        dec = np.mean([row["birth_year_deciles"] for r in rs for row in r["cohorts"]], axis=0).tolist()
        out[key] = {"label": label, "scale": scale, "seeds": [r["seed"] for r in rs], "cost": cost,
                    "population": pop, "cohort": coh, "cohort_birth_year_deciles": dec}
    return out


def _confirm_digits(lab: str) -> int:
    """Decimals of a population row: 3 for shares, 2 otherwise."""
    tail = lab.split(": ")[-1]
    if any(w in lab for w in ("share", "childless", "multi-mate")) or tail in ("1 offspring", "2", "3", "4", "5+"):
        return 3
    return 2


def stage_confirm_report(C, a):
    """Tables of the confirm stage (``out/confirm``): cost, population-level outcomes with the
    SD over seeds, the Family Census rows by generation, and the cohort readings (labeled
    provisional). Writes ``confirm_summary.json`` and ``confirm_report.md``."""
    import glob

    import famcensus as FC

    S = confirm_summary(C)
    write(C, "confirm_summary.json", S)
    keys = list(S)
    hdr = "| | " + " | ".join(f"{k} ({len(S[k]['seeds'])} seeds)" for k in keys) + " |"
    sep = "|---" * (len(keys) + 1) + "|"

    def cell(d, nd):
        if d is None or d.get("mean") is None:
            return ""
        return f"{d['mean']:.{nd}f}" + (f" ({d['sd']:.{nd}f})" if d.get("sd") is not None else "")

    L = ["# Delivered UK yearly fit beside the rounds model: confirmation, cost and seed spreads", "",
         "Each column is a model at a scale (1 = the full 20,000-cohort size, 735,294 in the latest "
         "generation); entries are means over seeds with the SD over seeds in brackets. Aggregates only.", "",
         "## Cost (one core; seconds, GB)", "", hdr, sep]
    for k, lab, nd in (("run_s", "run (s)", 0), ("s_per_generation", "run per generation (s)", 1),
                       ("cohort_s", "cohort draws (s)", 0), ("population_s", "population readings (s)", 0),
                       ("famcensus_s", "Family Census readings (s)", 0), ("total_s", "total (s)", 0),
                       ("peak_gb_run", "peak after the run (GB)", 2),
                       ("peak_gb_cohort", "peak after the cohorts (GB)", 2),
                       ("peak_gb_population", "peak after population readings (GB)", 2),
                       ("peak_gb", "peak (GB)", 2)):
        L.append(f"| {lab} | " + " | ".join(cell(S[x]["cost"][k], nd) for x in keys) + " |")
    L += ["", "Mean seconds by stage and generation (generations 1 to the latest):", ""]
    for x in keys:
        st = S[x]["cost"]["stage_s_by_generation"]
        L.append(f"- {x}: sizes {S[x]['cost']['sizes']}; " + "; ".join(
            f"{k} " + ", ".join("" if v is None else f"{v:.1f}" for v in vs) for k, vs in st.items()
            if any(v is not None and v >= 0.05 for v in vs)))
    L += ["", "## Population level (no cohort draw)", "", hdr, sep]
    for lab, _ in CONFIRM_POP_ROWS:
        cells = [cell(S[x]["population"].get(lab), _confirm_digits(lab)) for x in keys]
        if any(cells):
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "## Family Census rows by generation (`famcensus.generation_table`; seed means)", ""]
    fits = {}
    for x in keys:
        lab, sc = S[x]["label"], S[x]["scale"]
        rs = [json.load(open(p))["famcensus"] for p in
              sorted(glob.glob(os.path.join(out_path(C, "confirm"), f"{lab}_scale{sc:g}_seed*.json")))]
        fits[x] = FC.mean_readings([{k: v for k, v in r.items() if k != "has_history"} for r in rs])[0]
    L += FC.generation_table(fits)
    L += ["", "## Cohort level: provisional, current ukb_like recruitment, not used for tuning", "",
          f"`{C['uk']['ascertainment']}` as released, {C['confirm'].get('draws', 4)} cohorts per population; "
          "rates per 10,000 pairs on pedigree classes; SD over seed means. Recorded only: nothing here is "
          "tuned or refitted against UK Biobank (hold of 2026-12-16).", "", hdr, sep]
    for q in ("n", "yield", "PO", "FS", "deg2", "deg3", "related", "MZ", "deg2_HS", "deg2_AV", "deg3_1C",
              "deg2_gap_0_9", "deg2_gap_10_19", "deg2_gap_20p", "deg2_gap_mean", "fs_gap_mean",
              "fs_gap_0_2", "fs_gap_3_5", "fs_gap_6_10", "fs_gap_11p"):
        nd = 4 if q == "yield" else (3 if ("gap_" in q and "mean" not in q) else 1)
        cells = [cell(S[x]["cohort"].get(q), nd) for x in keys]
        if any(cells):
            L.append(f"| {q} | " + " | ".join(cells) + " |")
    L.append("| birth-year q10 / q50 / q90 | " + " | ".join(
        "{:.1f} / {:.1f} / {:.1f}".format(*(S[x]["cohort_birth_year_deciles"][i] for i in (1, 5, 9)))
        for x in keys) + " |")
    txt = "\n".join(L) + "\n"
    with open(out_path(C, "confirm_report.md"), "w") as f:
        f.write(txt)
    print(txt)


STAGES = {"report": stage_report, "baseline": stage_baseline, "anchor": stage_anchor, "ways": stage_ways,
          "multimate": stage_multimate, "cohort": stage_cohort, "cohort_both": stage_cohort_both, "compare": stage_compare, "export": stage_export, "costs": stage_costs, "_cost": stage_cost_one,
          "sensitivity": stage_sensitivity, "report2": stage_report2,
          "fit2": stage_fit2, "verify2": stage_verify2, "recruit": stage_recruit,
          "export2": stage_export2, "fit3": stage_fit3, "verify3": stage_verify3, "spacing": stage_spacing,
          "spacing_fit": stage_spacing_fit, "rounds_fs": stage_rounds_fs, "childless": stage_childless, "spacing_baseline": stage_spacing_baseline, "famcensus": stage_famcensus, "famcensus_report": stage_famcensus_report, "confirm": stage_confirm, "confirm_report": stage_confirm_report, "capped": lambda C, a: stage_capped(C, a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=sorted(STAGES) + ["all"])
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--fit", default=None, help="famcensus stage: fitted profile name or path of a profile "
                    "file (default famcensus.fit), or 'rounds'")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="cohort stage: evaluate only design points i with i %% N == K into "
                         "cohort_<arm>.shardKofN.json (one Slurm job each); a later run without "
                         "--shard merges them and fits")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=YAML",
                    help="override a config entry by dotted key, e.g. --set compare.scale=1.0 "
                         "--set 'compare.seeds=[101,102,103,104,105,106,107,108]' --set out=/path")
    a = ap.parse_args()
    C = load_config(a.config)
    for kv in a.set:
        key, val = kv.split("=", 1)
        *path, last = key.split(".")
        d = C
        for k in path:
            d = d.setdefault(k, {})
        d[last] = yaml.safe_load(val)
    os.makedirs(C["out"], exist_ok=True)
    t0 = time.time()
    if a.stage == "all":
        for s in ORDER:
            STAGES[s](C, a)
    else:
        STAGES[a.stage](C, a)
    say(f"{a.stage} done in {time.time() - t0:.0f} s, peak {peak_gb():.2f} GB")


def _spacing_factor_stage(name):
    def run(C, a):
        import spacing_factor as SF

        return getattr(SF, f"stage_{name}")(sys.modules[__name__], C, a)
    return run


STAGES.update({n: _spacing_factor_stage(n) for n in ("spacing_factor", "spacing_factor_export",
                                                      "spacing_factor_report")})


def _last_step_stage(name):
    def run(C, a):
        import last_step as LS

        return getattr(LS, f"stage_{name}")(sys.modules[__name__], C, a)
    return run


STAGES.update({n: _last_step_stage(n) for n in ("last_step", "last_step_report")})


def _curve_1955_stage(name):
    def run(C, a):
        import curve_1955 as CV

        return getattr(CV, f"stage_{name}")(sys.modules[__name__], C, a)
    return run


STAGES.update({n: _curve_1955_stage(n) for n in ("curve_1955", "curve_1955_report")})


def stage_capped(C, a):
    """Every stage of the capped re-mating fit (config_capped.yaml), in order."""
    for s in ("sensitivity", "fit3", "verify3", "childless", "rounds_fs", "spacing", "spacing_fit", "export2",
              "report2"):
        STAGES[s](C, a)


ORDER = ["baseline", "anchor", "ways", "multimate", "cohort_both", "compare", "costs", "export", "report"]

if __name__ == "__main__":
    main()
