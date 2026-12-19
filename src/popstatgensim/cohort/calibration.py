"""Calibration of cohort recipes to a biobank's family structure: statistics and the fit loop.

The statistics a fit compares with its targets are computed here (`cohort_stats` from a
`FamilyStructure`, `geography_stats` of where relatives are recruited and born,
`population_stats` from the population a cohort is drawn from), and `calibrate_design` fits a
design's knobs to targets on a fixed population. The targets are data: named, versioned target
sets of `popstatgensim.profiles` (``targets:ukb_family_counts@1``, ``targets:ukb_geo@1``,
``targets:ukb_facts@1``), whose entries name the statistics registered below
(`profiles.register_statistic`: ``cohort_stats``, ``geography_stats``, ``population_stats``,
``cohort_composition``). Population-level parameters (mating, dispersal) need a new population
per value, so they are fitted outside, over a grid of populations with the design refitted on
each (``validation/ukb_calibrate.py``).

`cohort_stats` gives rates per 10,000 participants (pairs, groups, individuals) or ratios, under
the names of ``targets:ukb_family_counts@1``; `geography_stats` the shares of
``targets:ukb_geo@1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..profiles.targets import TargetSet, register_statistic
from .family_structure import FamilyStructure, family_structure
from .ascertainment import require_per_person
from .sampling import sample_cohort

__all__ = ["DISTANCE_BINS", "cohort_stats", "geography_stats", "population_stats",
           "cohort_composition", "target_values", "CalibrationResult", "calibrate_design",
           "target_table"]


def _fam_offspring(families: Mapping, npar: int) -> int:
    return sum(k[1] * v for k, v in families.items() if k[0] == npar)


def target_values(targets) -> dict[str, Any]:
    """Target values by name: a mapping as is, or a `profiles.TargetSet` (or its reference,
    e.g. ``"targets:ukb_family_counts@1"``), or a list of either merged."""
    if isinstance(targets, str):
        from .. import profiles

        targets = profiles.targets(targets)
    if isinstance(targets, TargetSet):
        return {t.name: t.value for t in targets}
    if isinstance(targets, (list, tuple)):
        out: dict = {}
        for t in targets:
            out.update(target_values(t))
        return out
    return dict(targets)


#: Upper ends (km) of the birthplace-distance bins of `geography_stats` (the last is open).
DISTANCE_BINS: tuple[float, ...] = (20.0, 50.0, 100.0)


def _bin_shares(d: np.ndarray, prefix: str) -> dict:
    edges = np.concatenate([[-np.inf], DISTANCE_BINS, [np.inf]])
    names = ("le20", "le50", "le100", "gt100")
    d = d[np.isfinite(d)]
    if not d.size:
        return {}
    h = np.histogram(d, bins=edges)[0] / d.size
    return {f"{prefix}_{b}": float(v) for b, v in zip(names, h)}


def geography_stats(cohort, fs: FamilyStructure, places, *, center_names=None,
                    random_pairs: int = 200_000, seed: int = 0) -> dict:
    """Statistics of a cohort's relatives by place, in the units of ``targets:ukb_geo@1``.

    Parameters
    ----------
    cohort : Cohort
        Its population must have positions (a structure with coordinates).
    fs : FamilyStructure
        The cohort's tabulation (`family_structure`; its pairs are used).
    places : Places
        The assessment centers; a member's center is the one nearest its position at
        ``places.at`` (``"residence"``: where it lives after the population's later move).
    center_names : sequence of str, optional
        Default the names of ``places.points``.
    random_pairs, seed : int
        Random pairs of members drawn for the ``random`` statistics.
    """
    pop = cohort.pop
    idx = np.asarray(cohort.idx, dtype=np.int64)
    code, _ = places.nearest(pop.positions(idx, at=places.at))
    birth = pop.positions(idx, at="birth")
    names = list(places.points) if center_names is None else list(center_names)
    pos = lambda g: np.searchsorted(idx, g)  # noqa: E731 - cohort indices are sorted
    P, C = fs.pair_index, fs.pair_class
    out: dict = {}
    rel = C != ""
    a, b = pos(P[rel, 0]), pos(P[rel, 1])
    same = code[a] == code[b]
    dist = np.sqrt(((birth[a] - birth[b]) ** 2).sum(axis=1))
    cls = C[rel]
    for c in ("MZ", "PO", "FS", "deg2", "deg3"):
        sel = cls == c
        if sel.any():
            out[f"same_center_{c}"] = float(same[sel].mean())
            if c != "MZ":
                out.update(_bin_shares(dist[sel], f"birth_dist_{c}"))
    if same.size:
        out["same_center_related"] = float(same.mean())
    n = idx.size
    cnt = np.bincount(code[np.isfinite(code)].astype(np.int64), minlength=len(names))
    out["same_center_random"] = float((cnt * (cnt - 1.0)).sum() / max(n * (n - 1.0), 1.0))
    for k, nm in enumerate(names):
        out[f"center_share_{nm}"] = float(cnt[k] / max(n, 1))
    nrel = np.bincount(np.concatenate([a, b]), minlength=n)
    out["related_per_pair"] = float((nrel > 0).sum() / max(rel.sum(), 1))
    out["relatives_0"] = float(np.mean(nrel == 0))
    out["relatives_1"] = float(np.mean(nrel == 1))
    out["relatives_2+"] = float(np.mean(nrel >= 2))
    for k, nm in enumerate(names):
        at = code == k
        if at.sum() >= 20:
            out[f"related_share_{nm}"] = float(np.mean(nrel[at] > 0))
    rng = np.random.default_rng(seed)
    if n > 1:
        i = rng.integers(0, n, random_pairs)
        j = rng.integers(0, n, random_pairs)
        ok = i != j
        out.update(_bin_shares(np.sqrt(((birth[i[ok]] - birth[j[ok]]) ** 2).sum(axis=1)),
                               "birth_dist_random"))
    return out


def cohort_stats(fs: FamilyStructure) -> dict:
    """The statistics of ``targets:ukb_family_counts@1`` (same names and units) for one tabulated
    cohort, plus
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
    parents, for comparison with the literature (``targets:ukb_facts@1`` and the parameter table of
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
    design : SamplingDesign or an ascertainment family
        The fitted design (``x`` applied to the starting design).
    x : dict
        Fitted knob values (the median of the last half of the iterates, rounded to 4
        significant digits).
    stats : dict
        Statistics at the last evaluation (`cohort_stats` pooled over its seeds).
    history : list of dict
        ``{"x": ..., "stats": ...}`` per iteration.
    """

    design: Any
    x: dict
    stats: dict
    history: list = field(default_factory=list)


def _evaluate(pop, design, x: Mapping[str, float], seeds: Sequence[int],
              classify: str, base_generation, extra_stats=None) -> dict:
    """`cohort_stats` (and ``extra_stats``) pooled over ``seeds`` (counts summed, then rated;
    extra statistics weighted by cohort size, over the seeds where they are not NaN)."""
    d = design.replace(**x)
    tot: dict = {}
    wsum: dict = {}
    for sd in seeds:
        sc = sample_cohort(pop, d, seed=sd)
        require_per_person(sc.result, "calibrate_design")
        fs = family_structure(sc.cohort, classify=classify, base_generation=base_generation)
        st = cohort_stats(fs)
        if extra_stats is not None:
            st.update(extra_stats(sc, fs))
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
                wsum[k] = wsum.get(k, 0.0) + w
    n = tot.pop("n")
    off1, off2 = tot.pop("_off1", 0), tot.pop("_off2", 0)
    # each statistic over the seeds where it is defined (audit batch 5, #24)
    out = {k: v / wsum[k] for k, v in tot.items()}
    out["n"] = n / len(seeds)
    out["two_parent_ratio"] = off2 / off1 if off1 else float("nan")
    return out


def calibrate_design(pop, design, knobs: Mapping[str, str], *,
                     targets, seeds: Sequence[int] = (1, 2, 3),
                     iters: int = 10, damp: float = 0.7, jacobian_every: int = 0,
                     rel_step: float = 0.3, classify: str = "pedigree",
                     corrections: Mapping[str, float] | None = None,
                     base_generation: int | None = None,
                     bounds: Mapping[str, tuple[float, float]] | None = None,
                     max_rel_change: float = 0.5,
                     extra_stats: Callable | None = None,
                     log: Callable[[str], None] | None = print) -> CalibrationResult:
    """Fit a sampling design's knobs to targets on a fixed population (damped Newton steps).

    Parameters
    ----------
    pop : Population
        With birth years; the design is drawn from it repeatedly.
    design : SamplingDesign or an ascertainment family
        Starting design (any spec with ``to_ascertainment``, e.g. the family of
        ``profiles.ascertainment("ukb_like@3").family``); the knobs' starting values are its
        fields. Its draws use the stage
        engine's per-person random numbers, so with fixed ``seeds`` every statistic moves
        smoothly with the knobs (`ascertainment.require_per_person` guards this).
    knobs : mapping
        Design field -> target name (one target per knob: a square system), e.g.
        ``{"fraction": "deg2+3", "enrich_siblings": "FS", "enrich_parent_offspring": "PO",
        "enrich_mates": "two_parent_ratio"}``.
    targets : mapping, TargetSet, reference or list of them
        Target values by name (`target_values`), e.g. ``"targets:ukb_family_counts@1"``.
    seeds : sequence of int
        Sampling seeds of every evaluation (the same at every step: with per-person numbers
        these are common random numbers, which make the finite-difference Jacobian accurate and
        the iterates smooth).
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
    extra_stats : callable, optional
        ``extra_stats(sampled_cohort, family_structure) -> dict`` of further statistics a knob
        may target (shares, such as `geography_stats`; pooled over the seeds weighted by cohort
        size); give their targets in ``targets``.
    log : callable or None
        Progress lines.

    Returns
    -------
    CalibrationResult
    """
    targets = target_values(targets)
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
                       base_generation, extra_stats)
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
                if x[j] + h > hi[j]:
                    h = -h          # a backward step at the upper bound (audit batch 5, #25)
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


def target_table(stats_list: Sequence[Mapping[str, float]], targets,
                 names: Sequence[str] | None = None) -> str:
    """Markdown table of simulated statistics (one column per entry, or mean +- SD when several
    replicates are given as one list) beside the targets (`target_values`; scalar targets
    only)."""
    targets = {k: v for k, v in target_values(targets).items() if isinstance(v, float)}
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


# -- registered statistics (profiles target sets) -------------------------------------------------

def _cohort_of(subject):
    """(cohort, sampled cohort or None) of a `Cohort` or a `SampledCohort`."""
    if hasattr(subject, "cohort") and hasattr(subject, "enriched"):
        return subject.cohort, subject
    return subject, None


@register_statistic("cohort_stats", "cohort")
def _stat_cohort(subject, *, classify: str | None = None, base_generation: int | None = None,
                 fs: FamilyStructure | None = None) -> dict:
    """`cohort_stats` of a cohort (tabulated with `family_structure`, or ``fs``)."""
    cohort, _ = _cohort_of(subject)
    fs = family_structure(cohort, classify=classify, base_generation=base_generation) \
        if fs is None else fs
    return cohort_stats(fs)


@register_statistic("geography_stats", "cohort")
def _stat_geography(subject, *, places=None, classify: str | None = None,
                    base_generation: int | None = None, fs: FamilyStructure | None = None,
                    **options) -> dict:
    """`geography_stats` of a cohort; ``places`` defaults to the ``center`` places of the design
    a `SampledCohort` was drawn by."""
    cohort, sc = _cohort_of(subject)
    if places is None:
        res = getattr(sc, "result", None)
        pl = getattr(getattr(res, "design", None), "places", None) or {}
        if "center" not in pl:
            raise ValueError("geography_stats needs places= (or a cohort drawn by a design with "
                             "places named 'center')")
        places = pl["center"]
    fs = family_structure(cohort, classify=classify, base_generation=base_generation) \
        if fs is None else fs
    out = geography_stats(cohort, fs, places, **options)
    # a class without pairs in a small cohort has no share: NaN, so targets can still be read
    for c in ("MZ", "PO", "FS", "deg2", "deg3"):
        out.setdefault(f"same_center_{c}", float("nan"))
        if c != "MZ":
            for b in ("le20", "le50", "le100", "gt100"):
                out.setdefault(f"birth_dist_{c}_{b}", float("nan"))
    out.setdefault("same_center_related", float("nan"))
    return out


@register_statistic("population_stats", "population")
def _stat_population(subject, *, window: tuple[int, int] = (1937, 1970)) -> dict:
    """`population_stats` of a population (or of the population a cohort is drawn from)."""
    pop = getattr(_cohort_of(subject)[0], "pop", subject)
    return population_stats(pop, tuple(window))


@register_statistic("cohort_composition", "cohort")
def cohort_composition(subject) -> dict:
    """Who is in a cohort: ``twin_share`` (members with a co-twin in the population),
    ``female_share`` and ``birth_year_deciles`` (the 0th to 10th of floor(birth year); the
    10th is one past the last year, as UK Biobank's Data-Field 34 summary writes it)."""
    cohort, _ = _cohort_of(subject)
    ind = cohort.pop.individuals
    idx = np.asarray(cohort.idx, dtype=np.int64)
    out: dict = {}
    if "co_twin" in ind.attrs:
        out["twin_share"] = float(np.mean(np.asarray(ind.attrs["co_twin"])[idx] >= 0))
    else:
        out["twin_share"] = 0.0
    sex = np.asarray(ind.sex)[idx]
    out["female_share"] = float(np.mean(sex == 0)) if idx.size else float("nan")
    if "birth_year" in ind.attrs and idx.size:
        yob = np.floor(np.asarray(ind.attrs["birth_year"], dtype=float)[idx])
        q = np.quantile(yob, np.linspace(0, 1, 11))
        q[-1] += 1.0
        out["birth_year_deciles"] = [float(v) for v in q]
    return out
