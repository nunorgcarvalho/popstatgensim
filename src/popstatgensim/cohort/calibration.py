"""Calibration of cohort recipes to a biobank's family structure: targets, statistics, fit loop.

This is the one framework for fitting UK Biobank-like populations (`cohort.ukb_like`): the
targets live here (`UKB_TARGETS`, `UKB_FACTS`), the statistics a fit compares with them are
computed here (`cohort_stats` from a `FamilyStructure`, `population_stats` from the population
the cohort is drawn from), and `calibrate_design` fits a sampling design's knobs to targets on a
fixed population. Population-level parameters (mating, birth years) need a new population per
value, so they are fitted outside, over a grid of populations with the design refitted on each
(``validation/ukb_calibrate.py`` does that for the multi-partner scale of version 2).

Targets (`UKB_TARGETS`) are rates per 10,000 participants (pairs, groups, individuals) or ratios,
from UK Biobank's aggregate KING counts (`family_structure.UKB_FAMILY_COUNTS`). `UKB_FACTS` are
population facts from UK Biobank's public showcase summaries, used as checks: participants'
reported full siblings (Data-Fields 1873 and 1883, including deceased and twin siblings), the
share who are part of a multiple birth (Field 1777) and the birth-year deciles (Field 34).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from .family_structure import UKB_FAMILY_COUNTS, FamilyStructure, family_structure
from .ascertainment import require_per_person
from .sampling import SamplingDesign, sample_cohort

__all__ = ["UKB_TARGETS", "UKB_FACTS", "cohort_stats", "population_stats", "CalibrationResult",
           "calibrate_design", "target_table"]

_U = UKB_FAMILY_COUNTS
_S = 1e4 / _U["n"]


def _fam_offspring(families: Mapping, npar: int) -> int:
    return sum(k[1] * v for k, v in families.items() if k[0] == npar)


#: UK Biobank's family structure as calibration targets (per 10,000 participants unless a ratio).
UKB_TARGETS: dict[str, float] = {
    "PO": _U["pairs"]["PO"] * _S,
    "FS": _U["pairs"]["FS"] * _S,
    "deg2": _U["pairs"]["deg2"] * _S,
    "deg3": _U["pairs"]["deg3"] * _S,
    "deg2+3": (_U["pairs"]["deg2"] + _U["pairs"]["deg3"]) * _S,
    "MZ": _U["pairs"]["MZ"] * _S,
    # offspring in families with two genotyped parents per offspring with one
    "two_parent_ratio": _fam_offspring(_U["families"], 2) / _fam_offspring(_U["families"], 1),
    "fs_groups": sum(_U["fs_group_sizes"].values()) * _S,
    "fs_groups_3plus": sum(v for k, v in _U["fs_group_sizes"].items() if k >= 3) * _S,
    "fs_groups_5plus": sum(v for k, v in _U["fs_group_sizes"].items() if k >= 5) * _S,
    "related": _U["related_individuals"] * _S,
    "rdr_offspring": _U["rdr_offspring"] * _S,
}

#: Population facts from UK Biobank's showcase summaries (baseline visit, 2006-2010).
UKB_FACTS: dict = {
    # Fields 1873 + 1883, instance 0: mean full brothers 1.157 + full sisters 1.077 (including
    # deceased and twin siblings; not asked of adopted participants)
    "full_sibs_reported": 1.15728 + 1.07706,
    # Field 1777, instance 0: 11,217 of 493,686 answered yes ("twin, triplet or other")
    "multiple_birth_share": 11_217 / 493_686,
    # Field 34: deciles of year of birth (window ends 1937 and 1971 as the 0th and 10th)
    "birth_year_deciles": (1937, 1941, 1944, 1946, 1948, 1950, 1953, 1956, 1960, 1964, 1971),
}


def cohort_stats(fs: FamilyStructure) -> dict:
    """The statistics of `UKB_TARGETS` (same names and units) for one tabulated cohort, plus
    ``n`` and the true pedigree pair rates (``ped_<class>``)."""
    r = 1e4 / max(fs.n, 1)
    P, sizes, fam = fs.pairs, fs.fs_group_sizes, fs.families
    off1, off2 = _fam_offspring(fam, 1), _fam_offspring(fam, 2)
    out = {
        "n": fs.n,
        "PO": P["PO"] * r, "FS": P["FS"] * r, "deg2": P["deg2"] * r, "deg3": P["deg3"] * r,
        "deg2+3": (P["deg2"] + P["deg3"]) * r, "MZ": P["MZ"] * r,
        "two_parent_ratio": off2 / off1 if off1 else float("nan"),
        "fs_groups": sum(sizes.values()) * r,
        "fs_groups_3plus": sum(v for k, v in sizes.items() if k >= 3) * r,
        "fs_groups_5plus": sum(v for k, v in sizes.items() if k >= 5) * r,
        "related": fs.related_individuals * r,
        "rdr_offspring": fs.rdr_offspring * r,
    }
    for c, v in fs.pairs_pedigree.items():
        out[f"ped_{c}"] = v * r
    if fs.king_by_truth.get("deg2"):
        d2 = fs.king_by_truth["deg2"]
        tot = sum(d2.values())
        out["deg2_share_HS"] = d2.get("HS", 0) / tot
        out["deg2_share_AV"] = d2.get("AV", 0) / tot
    return out


def population_stats(pop, window: tuple[int, int] = (1937, 1970)) -> dict:
    """Demographic statistics of the individuals born in ``window`` (inclusive years) and their
    parents, for comparison with the literature (`UKB_FACTS` and the parameter table of
    ``docs/architecture/ukb_like_cohort.md``).

    Returns ``full_sibs`` (mean full siblings), ``half_sibs`` (mean maternal plus paternal half
    siblings, any birth year), ``share_with_half_sib``, ``fs_size_5plus`` (share in full
    sibships of five or more), ``parents_mpf`` (share of their distinct parents with offspring
    by two or more partners), ``mother_age`` and ``father_age`` (mean, SD at the birth) and
    ``spouse_gap`` (father minus mother year of birth: mean, SD).
    """
    ind = pop.individuals
    yr = np.asarray(ind.attrs["birth_year"], dtype=float)
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    n = ind.n
    child = np.flatnonzero((mo >= 0) & (fa >= 0))
    yob = np.floor(yr[child])
    sel = child[(yob >= window[0]) & (yob <= window[1])]
    # full sibship of each child (same couple) and offspring per parent and per couple
    couple = mo[child].astype(np.int64) * n + fa[child]
    ukey, inv, cnt = np.unique(couple, return_inverse=True, return_counts=True)
    size_of = np.zeros(n, dtype=np.int64)
    size_of[child] = cnt[inv]
    kids_m = np.bincount(mo[child], minlength=n)
    kids_f = np.bincount(fa[child], minlength=n)
    # distinct partners with offspring per parent
    cm, cf = ukey // n, ukey % n
    part_m = np.bincount(cm, minlength=n)
    part_f = np.bincount(cf, minlength=n)
    fs = size_of[sel] - 1
    hs = (kids_m[mo[sel]] - size_of[sel]) + (kids_f[fa[sel]] - size_of[sel])
    parents = np.unique(np.concatenate([mo[sel], fa[sel]]))
    npart = part_m[parents] + part_f[parents]
    gm, gf = yr[sel] - yr[mo[sel]], yr[sel] - yr[fa[sel]]
    gap = yr[mo[sel]] - yr[fa[sel]]
    return {
        "n_born_in_window": int(sel.size),
        "full_sibs": float(fs.mean()),
        "half_sibs": float(hs.mean()),
        "share_with_half_sib": float(np.mean(hs > 0)),
        "fs_size_5plus": float(np.mean(size_of[sel] >= 5)),
        "parents_mpf": float(np.mean(npart >= 2)),
        "mother_age": (float(gm.mean()), float(gm.std())),
        "father_age": (float(gf.mean()), float(gf.std())),
        "spouse_gap": (float(gap.mean()), float(gap.std())),
    }


@dataclass
class CalibrationResult:
    """Outcome of `calibrate_design`.

    Attributes
    ----------
    design : SamplingDesign
        The fitted design (``x`` applied to the starting design).
    x : dict
        Fitted knob values (the median of the last half of the iterates, rounded to 4
        significant digits).
    stats : dict
        Statistics at the last evaluation (`cohort_stats` pooled over its seeds).
    history : list of dict
        ``{"x": ..., "stats": ...}`` per iteration.
    """

    design: SamplingDesign
    x: dict
    stats: dict
    history: list = field(default_factory=list)


def _evaluate(pop, design: SamplingDesign, x: Mapping[str, float], seeds: Sequence[int],
              classify: str, base_generation) -> dict:
    """`cohort_stats` pooled over ``seeds`` (counts summed, then rated)."""
    d = design.replace(**x)
    tot: dict = {}
    for sd in seeds:
        sc = sample_cohort(pop, d, seed=sd)
        fs = family_structure(sc.cohort, classify=classify, base_generation=base_generation)
        st = cohort_stats(fs)
        w = st["n"]
        for k, v in st.items():
            if k == "n":
                tot["n"] = tot.get("n", 0) + w
            elif k == "two_parent_ratio":
                fam = fs.families
                tot["_off1"] = tot.get("_off1", 0) + _fam_offspring(fam, 1)
                tot["_off2"] = tot.get("_off2", 0) + _fam_offspring(fam, 2)
            elif not np.isnan(v):
                tot[k] = tot.get(k, 0.0) + v * w
    n = tot.pop("n")
    off1, off2 = tot.pop("_off1", 0), tot.pop("_off2", 0)
    out = {k: v / n for k, v in tot.items()}
    out["n"] = n / len(seeds)
    out["two_parent_ratio"] = off2 / off1 if off1 else float("nan")
    return out


def calibrate_design(pop, design: SamplingDesign, knobs: Mapping[str, str], *,
                     targets: Mapping[str, float] = UKB_TARGETS, seeds: Sequence[int] = (1, 2, 3),
                     iters: int = 10, damp: float = 0.7, jacobian_every: int = 0,
                     rel_step: float = 0.3, classify: str = "pedigree",
                     corrections: Mapping[str, float] | None = None,
                     base_generation: int | None = None,
                     bounds: Mapping[str, tuple[float, float]] | None = None,
                     max_rel_change: float = 0.5,
                     log: Callable[[str], None] | None = print) -> CalibrationResult:
    """Fit a sampling design's knobs to targets on a fixed population (damped Newton steps).

    Parameters
    ----------
    pop : Population
        With birth years; the design is drawn from it repeatedly.
    design : SamplingDesign
        Starting design; the knobs' starting values are its fields. It must use per-person
        random numbers (``design.replace(uniforms="per_person")``): under the legacy numbers a
        small change of a knob reshuffles every later draw, so the statistics are not smooth in
        the knobs (`ascertainment.require_per_person`).
    knobs : mapping
        Design field -> target name (one target per knob: a square system), e.g.
        ``{"fraction": "deg2+3", "enrich_siblings": "FS", "enrich_parent_offspring": "PO",
        "enrich_mates": "two_parent_ratio"}``.
    targets : mapping
        Target values by name (default `UKB_TARGETS`).
    seeds : sequence of int
        Sampling seeds of every evaluation (the same at every step: common random numbers make
        the finite-difference Jacobian accurate and the iterates smooth).
    iters, damp : int, float
        Newton iterations and the step's damping factor.
    jacobian_every : int
        Re-estimate the Jacobian (forward differences, one evaluation per knob, relative step
        ``rel_step``) every this many iterations; 0 (default) estimates it once, at the start.
        Re-estimating near the solution is risky when a target is a small count (the
        two-parent ratio): its noise enters the Jacobian and can throw a step far off.
    classify : {"pedigree", "king"}
        Pair classes of the evaluations (`family_structure`); "pedigree" is fast.
    corrections : mapping, optional
        Factors applied to the simulated statistics before comparison, e.g. the KING/pedigree
        ratio of ``deg2+3`` measured once on the population (``{"deg2+3": 1.04}``).
    base_generation : int, optional
        Passed to `family_structure`.
    bounds : mapping, optional
        Per-knob (low, high); default [0, 1] (fraction at least 1e-4).
    max_rel_change : float
        Trust region: a step changes each knob by at most this fraction of its value (or of
        0.01 for knobs near 0), so a noisy Jacobian cannot throw the fit off.
    log : callable or None
        Progress lines.

    Returns
    -------
    CalibrationResult
    """
    require_per_person(design, "calibrate_design")
    names = list(knobs)
    tnames = [knobs[k] for k in names]
    tvec = np.array([targets[t] for t in tnames], dtype=float)
    corr = dict(corrections or {})
    lo = np.array([(bounds or {}).get(k, (1e-4 if k == "fraction" else 0.0, 1.0))[0]
                   for k in names])
    hi = np.array([(bounds or {}).get(k, (0.0, 1.0))[1] for k in names])
    x = np.array([float(getattr(design, k) if getattr(design, k) is not None else design.enrich)
                  for k in names])

    def stats_at(xv):
        st = _evaluate(pop, design, dict(zip(names, xv.tolist())), seeds, classify,
                       base_generation)
        for k, f in corr.items():
            if k in st:
                st[k] *= f
        return st

    def vec(st):
        return np.array([st[t] for t in tnames], dtype=float)

    history = []
    J = None
    st = stats_at(x)
    for it in range(iters):
        m = vec(st)
        history.append({"x": dict(zip(names, x.tolist())), "stats": st})
        if log:
            log(f"iter {it}: x={ {k: round(v, 5) for k, v in zip(names, x)} } "
                f"rel={ {t: round(v, 3) for t, v in zip(tnames, m / tvec)} }")
        if J is None or (jacobian_every and it % jacobian_every == 0):
            J = np.zeros((len(names), len(names)))
            for j in range(len(names)):
                h = max(abs(x[j]) * rel_step, 1e-3 if names[j] != "fraction" else 1e-4)
                xh = x.copy()
                xh[j] += h
                J[:, j] = (vec(stats_at(xh)) / tvec - m / tvec) / h
        try:
            dx = np.linalg.solve(J, 1.0 - m / tvec)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(J, 1.0 - m / tvec, rcond=None)[0]
        cap = max_rel_change * np.maximum(np.abs(x), 0.01)
        x = np.clip(x + np.clip(damp * dx, -cap, cap), lo, hi)
        st = stats_at(x)
    history.append({"x": dict(zip(names, x.tolist())), "stats": st})
    tail = np.array([[h["x"][k] for k in names] for h in history[len(history) // 2:]])
    xf = {k: float(f"{v:.4g}") for k, v in zip(names, np.median(tail, axis=0))}
    final = stats_at(np.array([xf[k] for k in names]))
    if log:
        log(f"final x={xf} rel={ {t: round(final[t] / targets[t], 3) for t in tnames} }")
    return CalibrationResult(design=design.replace(**xf), x=xf, stats=final, history=history)


def target_table(stats_list: Sequence[Mapping[str, float]],
                 targets: Mapping[str, float] = UKB_TARGETS,
                 names: Sequence[str] | None = None) -> str:
    """Markdown table of simulated statistics (one column per entry, or mean +- SD when several
    replicates are given as one list) beside the targets."""
    names = list(targets) if names is None else list(names)
    lines = ["| statistic | target | simulated | ratio |", "|---|---|---|---|"]
    for k in names:
        vals = np.array([s[k] for s in stats_list if k in s], dtype=float)
        if not vals.size:
            continue
        mean = float(np.nanmean(vals))
        sd = f" +- {np.nanstd(vals, ddof=1):.2f}" if vals.size > 1 else ""
        t = targets.get(k, float("nan"))
        ratio = mean / t if t else float("nan")
        lines.append(f"| {k} | {t:.2f} | {mean:.2f}{sd} | {ratio:.2f} |")
    return "\n".join(lines)
