"""The judge: pure functions from measured values to verdicts (integration design, section 4).

Nothing here simulates or reads a population: every function takes numbers (per-replicate
values of the two sides of a check) and returns a verdict with the statistics behind it. The
engine (`popstatgensim.checks.engine`) evaluates expression trees on measurement records and
calls these. Standard library and numpy only, like the rest of `checks.core`.

Tolerance policy (plan ``tolerance``; decision D-0032)
------------------------------------------------------
``{"z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05}, "correlation": {"abs": 0.01}}`` are
the defaults (the compiler writes them into the plan); a plan overrides them key by key and an
entry's own ``tolerance`` overrides the policy. Which policy key applies
(:func:`default_tolerance`): ``correlation`` (the design's name for the band of quantities
predicted to be zero, correlations or not) when the right side is predicted to be zero (the
tree is the number 0), else ``approx`` for ``≈`` and ``exact`` for
``=``. A tolerance is ``{"abs": a}``, ``{"rel": r}`` (relative to ``|rhs|``) or ``{"rel": r,
"of": <expr>}`` (relative to a measured scale); with both ``abs`` and ``rel`` the band is the
wider of the two. Its half-width is :func:`band`. An unknown key in either is an error.

Rules, as implemented (each has a test that flips its verdict with a wrong right side, D-0022)
------------------------------------------------------------------------------------------------
1. **Deviation** (:func:`deviation`). ``d_r = lhs_r - rhs_r`` per replicate; ``d`` is the mean
   and ``s`` the standard deviation of the ``d_r`` (``ddof = 1``) over ``sqrt(R)``. With one
   replicate ``s`` is the within-run standard error propagated by the engine, or None.
2. **Three zones** (:func:`judge_interval`, relations ``=`` and ``≈``). With the interval
   ``d ± z s`` and the band ``[-tol, tol]``: ``holds`` when ``|d| + z s <= tol``, ``violated``
   when ``|d| - z s > tol``, else ``inconclusive``; flag ``nonzero_deviation`` when the check
   holds and ``|d| > z s``. No standard error: ``inconclusive``. An inconclusive result gives
   ``replicates_needed``, the R at which ``z s`` would be smaller than ``| tol - |d| |``
   (``s`` scaling as ``1/sqrt(R)``).
3. **Sign and inequality** (``>``, ``<``, ``!=``; ``min`` defaults to 0). ``>``: ``holds`` when
   ``d - z s > min``, ``violated`` when ``d + z s < min``. ``<`` mirrors it. ``!=``: ``holds``
   when the interval excludes ``[-min, min]``, ``violated`` when it lies inside the tolerance
   band (the difference is credibly negligible), else ``inconclusive``.
4. **Indexed sides** (:func:`judge_indexed`; ``aggregate``):
   ``each`` judges every label with ``z`` widened by Bonferroni for the number of labels; the
   overall verdict is the worst (``violated`` > ``inconclusive`` > ``holds``).
   ``mean`` and ``rms`` reduce each replicate's labels to one number first (the band is then
   relative to the same reduction of the right side).
   ``regression`` regresses, per replicate, the left side on the right side across labels and
   judges ``slope - 1`` and the intercept (:func:`judge_coefficients`).
5. **Coefficients** (:func:`judge_coefficients`; regression and conditional claims). Each named
   coefficient is a scalar with its own target and band, judged by rule 2 with ``z`` widened by
   Bonferroni for the number of coefficients; the verdict is the worst.
6. **Sweeps** (:func:`tripping_point`). Values are sorted and walked from one end;
   ``trips_between`` is the last value at which the target
   holds and the first after it at which it does not; ``trips_at`` interpolates where
   ``|d| - tol`` crosses zero (in ``log`` of the parameter when every value is positive);
   ``margin`` is the own value over ``trips_at``. The walk starts at the end that holds (at
   the end nearest the own value, in log scale, when both or neither do).
7. **Assumption status** (:func:`assumption_status`): a conclusive derived or sensitivity
   verdict (``holds`` or ``violated``; the worst if several) takes precedence over the
   structural verdict, because a structural ``violated`` only says the spec does not guarantee
   the assumption; else the structural verdict; else ``inconclusive`` if a derived check was
   inconclusive; else ``not_evaluated``.
8. **Diagnosis** (:func:`diagnose`, design section 4.5, as pathMgr's): over the assumptions the
   claim rests on that apply to it, ``holds`` with none violated is ``confirmed``, ``holds`` with
   some violated ``holds_despite``, ``violated`` with some violated ``explained`` (flag
   ``expected`` when the plan expects every one of those violations in the scenario), and
   ``violated`` with none violated ``discrepancy``. Other verdicts get no diagnosis.
   ``not_evaluated`` and ``inconclusive`` statuses do not count as violated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "DEFAULT_POLICY", "JudgeError", "Judgement", "tolerance_policy", "default_tolerance", "band",
    "bonferroni_z", "deviation", "judge_interval", "judge_indexed", "judge_coefficients",
    "regression_coefficients", "tripping_point", "assumption_status", "diagnose", "worst",
    "SEVERITY",
]

DEFAULT_POLICY: dict[str, Any] = {"z": 3.0, "exact": {"rel": 0.02}, "approx": {"rel": 0.05},
                                  "correlation": {"abs": 0.01}}
_TOL_KEYS = ("abs", "rel", "of")
_SELF_TOLERANCE = {"rel": 1e-8, "abs": 1e-10}

#: How bad a verdict is, for "the worst" of several.
SEVERITY = {"holds": 0, "by_construction": 0, "not_applicable": 1, "not_run": 1,
            "inconclusive": 2, "violated": 3, "error": 4}


class JudgeError(ValueError):
    """A tolerance, relation or input the judge cannot use."""


# ------------------------------------------------------------------------------------------
# Tolerances
# ------------------------------------------------------------------------------------------

def _check_tolerance(tol: Mapping[str, Any], where: str) -> dict[str, Any]:
    if not isinstance(tol, Mapping) or not tol:
        raise JudgeError(f"{where}: a tolerance is {{abs: a}}, {{rel: r}} or {{rel: r, of: expr}}")
    bad = set(tol) - set(_TOL_KEYS)
    if bad:
        raise JudgeError(f"{where}: unknown tolerance key(s) {sorted(bad)}; keys are {_TOL_KEYS}")
    if "abs" not in tol and "rel" not in tol:
        raise JudgeError(f"{where}: a tolerance needs abs or rel")
    if "of" in tol and "rel" not in tol:
        raise JudgeError(f"{where}: 'of' needs 'rel'")
    for k in ("abs", "rel"):
        if k in tol and not (isinstance(tol[k], (int, float)) and tol[k] >= 0):
            raise JudgeError(f"{where}: {k} must be a number >= 0, got {tol[k]!r}")
    return dict(tol)


def tolerance_policy(plan_tolerance: Mapping[str, Any] | None) -> dict[str, Any]:
    """The plan's tolerance policy over the defaults (D-0032), validated."""
    out = dict(DEFAULT_POLICY)
    for k, v in (plan_tolerance or {}).items():
        if k not in DEFAULT_POLICY:
            raise JudgeError(f"plan tolerance: unknown key {k!r}; keys are {sorted(DEFAULT_POLICY)}")
        out[k] = float(v) if k == "z" else _check_tolerance(v, f"plan tolerance.{k}")
    if not out["z"] > 0:
        raise JudgeError("plan tolerance: z must be > 0")
    return out


def default_tolerance(policy: Mapping[str, Any], relation: str, predicted_zero: bool,
                      method: str = "simulation") -> dict[str, Any]:
    """The policy entry that applies when an entry gives no tolerance of its own."""
    if method == "self":
        return dict(_SELF_TOLERANCE)
    if predicted_zero:
        return dict(policy["correlation"])
    return dict(policy["approx"] if relation == "≈" else policy["exact"])


def band(tol: Mapping[str, Any], rhs: Any, scale: Any = None) -> np.ndarray:
    """The half-width of the tolerance band: ``abs``, ``rel * |rhs|`` or ``rel * |scale|``
    (the wider of ``abs`` and ``rel`` when both are given). Vectorized over labels."""
    tol = _check_tolerance(tol, "tolerance")
    ref = scale if "of" in tol else rhs
    widths = []
    if "abs" in tol:
        widths.append(np.full(np.shape(rhs), float(tol["abs"])))
    if "rel" in tol:
        if ref is None:
            raise JudgeError("tolerance relative to a scale ('of') needs the scale's value")
        widths.append(float(tol["rel"]) * np.abs(np.asarray(ref, dtype=float)))
    out = widths[0]
    for w in widths[1:]:
        out = np.maximum(out, w)
    return np.asarray(out, dtype=float)


def bonferroni_z(z: float, n: int) -> float:
    """``z`` widened so that ``n`` two-sided tests keep the family-wise level of one."""
    if n <= 1:
        return float(z)
    alpha = 2.0 * (1.0 - NormalDist().cdf(z))
    return float(NormalDist().inv_cdf(1.0 - alpha / (2.0 * n)))


# ------------------------------------------------------------------------------------------
# Scalars
# ------------------------------------------------------------------------------------------

@dataclass
class Judgement:
    """One judged deviation: the verdict and the numbers behind it."""

    verdict: str
    deviation: float | None
    se: float | None
    tolerance: float | None
    z: float                                   # the confidence z used
    flags: list[str] = field(default_factory=list)
    replicates_needed: int | None = None
    messages: list[str] = field(default_factory=list)

    @property
    def z_score(self) -> float | None:
        if self.deviation is None or not self.se:
            return None
        return self.deviation / self.se

    @property
    def interval(self) -> tuple[float, float] | None:
        if self.deviation is None or self.se is None:
            return None
        return (self.deviation - self.z * self.se, self.deviation + self.z * self.se)

    def row(self) -> dict[str, Any]:
        iv = self.interval
        return {"verdict": self.verdict, "deviation": self.deviation, "se": self.se,
                "z_score": self.z_score, "tolerance": self.tolerance, "confidence_z": self.z,
                "interval": list(iv) if iv else None, "flags": list(self.flags),
                "replicates_needed": self.replicates_needed}


def deviation(lhs: Any, rhs: Any, within_se: float | None = None) -> tuple[float, float | None, int]:
    """``(d, s, R)`` from per-replicate values of the two sides (rule 1).

    ``lhs`` and ``rhs`` are 1-d over replicates (a scalar is one replicate). With one replicate
    ``s`` is ``within_se`` (None if not given)."""
    l = np.atleast_1d(np.asarray(lhs, dtype=float))
    r = np.atleast_1d(np.asarray(rhs, dtype=float))
    if l.shape != r.shape:
        raise JudgeError(f"the sides have {l.size} and {r.size} replicates")
    d_r = l - r
    if not np.isfinite(d_r).all():
        raise JudgeError("a replicate's deviation is not finite")
    R = d_r.size
    if R == 0:
        raise JudgeError("no replicates")
    d = float(d_r.mean())
    if R == 1:
        return d, None if within_se is None else float(within_se), 1
    return d, float(d_r.std(ddof=1) / math.sqrt(R)), R


def _needed(R: int, s: float, z: float, gap: float) -> int | None:
    if s is None or s <= 0 or gap <= 0:
        return None
    return int(math.ceil(R * (z * s / gap) ** 2)) + (1 if R == 1 else 0)


def judge_interval(d: float, s: float | None, tol: float, z: float, relation: str = "=", *,
                   minimum: float = 0.0, replicates: int = 1) -> Judgement:
    """The verdict for one deviation (rules 2 and 3)."""
    tol = float(tol)
    if s is None or not math.isfinite(s):
        return Judgement("inconclusive", d, None, tol, z,
                         messages=["no standard error: more than one replicate is needed"])
    lo, hi = d - z * s, d + z * s
    j = Judgement("inconclusive", d, s, tol, z)
    if relation in ("=", "≈"):
        if abs(d) + z * s <= tol:
            j.verdict = "holds"
            if abs(d) > z * s:
                j.flags.append("nonzero_deviation")
        elif abs(d) - z * s > tol:
            j.verdict = "violated"
        else:
            j.replicates_needed = _needed(replicates, s, z, abs(tol - abs(d)))
        return j
    if relation == ">":
        if lo > minimum:
            j.verdict = "holds"
        elif hi < minimum:
            j.verdict = "violated"
        else:
            j.replicates_needed = _needed(replicates, s, z, abs(d - minimum))
        return j
    if relation == "<":
        if hi < -minimum:
            j.verdict = "holds"
        elif lo > -minimum:
            j.verdict = "violated"
        else:
            j.replicates_needed = _needed(replicates, s, z, abs(d + minimum))
        return j
    if relation == "!=":
        if lo > minimum or hi < -minimum:
            j.verdict = "holds"
        elif abs(d) + z * s <= tol:
            j.verdict = "violated"
        else:
            j.replicates_needed = _needed(replicates, s, z, max(abs(d) - minimum, 0.0))
        return j
    raise JudgeError(f"unknown relation {relation!r}")


def worst(verdicts: Sequence[str]) -> str:
    """The worst of several verdicts (``holds`` for none)."""
    vs = [v for v in verdicts if v is not None]
    if not vs:
        return "holds"
    return max(vs, key=lambda v: SEVERITY.get(v, 1))


# ------------------------------------------------------------------------------------------
# Indexed sides
# ------------------------------------------------------------------------------------------

def regression_coefficients(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float, float]:
    """OLS of ``y`` on ``x`` (with intercept): ``(slope, intercept, se_slope, se_intercept)``."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    if n < 3:
        raise JudgeError(f"a regression needs at least 3 labels, got {n}")
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 0:
        raise JudgeError("the right side does not vary across labels; a regression is undefined")
    b = float(((x - xm) * (y - ym)).sum() / sxx)
    a = float(ym - b * xm)
    resid = y - a - b * x
    s2 = float((resid ** 2).sum() / (n - 2))
    return b, a, math.sqrt(s2 / sxx), math.sqrt(s2 * (1.0 / n + xm * xm / sxx))


def judge_coefficients(values: Mapping[str, Any], targets: Mapping[str, float],
                       tolerances: Mapping[str, float], z: float,
                       within_se: Mapping[str, float] | None = None) -> tuple[str, list[dict]]:
    """Judge named coefficients against targets (rule 5): ``values[name]`` is 1-d over
    replicates. Returns ``(verdict, rows)``."""
    zz = bonferroni_z(z, len(values))
    rows = []
    for name, v in values.items():
        v = np.atleast_1d(np.asarray(v, dtype=float))
        d, s, R = deviation(v, np.full(v.shape, float(targets[name])),
                            (within_se or {}).get(name))
        j = judge_interval(d, s, tolerances[name], zz, "=", replicates=R)
        rows.append({"coefficient": name, "value": float(v.mean()), "target": float(targets[name]),
                     **j.row(), "messages": j.messages})
    return worst([r["verdict"] for r in rows]), rows


def judge_indexed(lhs: Any, rhs: Any, labels: Sequence[Any], *, relation: str,
                  tolerance: Mapping[str, Any], z: float, aggregate: str = "each",
                  scale: Any = None, within_se: Any = None, minimum: float = 0.0,
                  excluded: Sequence[bool] | None = None) -> dict[str, Any]:
    """Judge two sides that are vectors over ``labels`` (rule 4).

    ``lhs``, ``rhs`` (and ``scale`` for a tolerance with ``of``) are arrays of shape
    ``(R, L)``; a 1-d array is one replicate. ``within_se`` is ``(L,)`` (one replicate only).
    ``excluded`` marks labels judged for information only (relations for which the assumption
    is not in force): they get a row but do not enter the overall verdict.

    Returns ``{"verdict", "flags", "rows", "deviation", "se", "lhs", "rhs", "tolerance",
    "z", "replicates_needed", "messages", "summary"}``.
    """
    L_ = np.asarray(lhs, dtype=float)
    R_ = np.asarray(rhs, dtype=float)
    if L_.ndim == 1:
        L_, R_ = L_[None, :], R_[None, :]
    if L_.shape != R_.shape:
        raise JudgeError(f"the sides have shapes {L_.shape} and {R_.shape}")
    n_rep, n_lab = L_.shape
    if n_lab != len(labels):
        raise JudgeError(f"{n_lab} values but {len(labels)} labels")
    S_ = None
    if scale is not None:
        S_ = np.asarray(scale, dtype=float)
        S_ = np.broadcast_to(S_ if S_.ndim == 2 else S_[None, :] if S_.ndim == 1 else S_, L_.shape)
    excluded = [False] * n_lab if excluded is None else list(excluded)
    out: dict[str, Any] = {"flags": [], "messages": [], "replicates_needed": None}

    if aggregate == "each":
        n_judged = max(1, sum(1 for e in excluded if not e))
        zz = bonferroni_z(z, n_judged)
        rows, verdicts, needs = [], [], []
        for k, lab in enumerate(labels):
            wse = None if within_se is None else np.asarray(within_se, dtype=float)[k]
            d, s, R = deviation(L_[:, k], R_[:, k], wse)
            tol = float(band(tolerance, R_[:, k].mean(),
                             None if S_ is None else S_[:, k].mean()))
            j = judge_interval(d, s, tol, zz, relation, minimum=minimum, replicates=R)
            row = {"label": lab, "lhs": float(L_[:, k].mean()), "rhs": float(R_[:, k].mean()),
                   **j.row(), "messages": j.messages}
            if excluded[k]:
                row["flags"] = row["flags"] + ["not_in_force"]
            else:
                verdicts.append(j.verdict)
                if j.replicates_needed:
                    needs.append(j.replicates_needed)
            rows.append(row)
        verdict = worst(verdicts) if verdicts else "not_applicable"
        out.update(verdict=verdict, rows=rows, z=zz,
                   lhs=[r["lhs"] for r in rows], rhs=[r["rhs"] for r in rows],
                   deviation=[r["deviation"] for r in rows], se=[r["se"] for r in rows],
                   tolerance=[r["tolerance"] for r in rows])
        if verdict == "holds" and any("nonzero_deviation" in r["flags"] for r in rows
                                      if "not_in_force" not in r["flags"]):
            out["flags"].append("nonzero_deviation")
        if verdict == "inconclusive" and needs:
            out["replicates_needed"] = max(needs)
        return out

    keep = np.array([not e for e in excluded], dtype=bool)
    if not keep.any():
        raise JudgeError("every label is excluded")
    Lk, Rk = L_[:, keep], R_[:, keep]
    Sk = None if S_ is None else S_[:, keep]
    if aggregate in ("mean", "rms"):
        red = (lambda a: a.mean(axis=1)) if aggregate == "mean" else \
            (lambda a: np.sqrt((a ** 2).mean(axis=1)))
        if aggregate == "rms":
            d_r = red(Lk - Rk)                       # rms of the per-label deviations
            l_r, r_r = d_r, np.zeros_like(d_r)
            ref = red(Rk)
        else:
            l_r, r_r = red(Lk), red(Rk)
            ref = r_r
        wse = None
        if within_se is not None and n_rep == 1:
            w = np.asarray(within_se, dtype=float)[keep]
            wse = float(np.sqrt((w ** 2).sum()) / w.size) if aggregate == "mean" else None
        d, s, R = deviation(l_r, r_r, wse)
        tol = float(band(tolerance, ref.mean(), None if Sk is None else red(Sk).mean()))
        j = judge_interval(d, s, tol, z, relation if aggregate == "mean" else "=",
                           minimum=minimum, replicates=R)
        out.update(verdict=j.verdict, flags=j.flags, messages=j.messages,
                   replicates_needed=j.replicates_needed, z=z, deviation=d, se=s, tolerance=tol,
                   lhs=float(l_r.mean()), rhs=float(r_r.mean()),
                   rows=[{"label": lab, "lhs": float(L_[:, k].mean()), "rhs": float(R_[:, k].mean()),
                          "flags": ["not_in_force"] if excluded[k] else []}
                         for k, lab in enumerate(labels)],
                   summary={"aggregate": aggregate, **j.row()})
        return out
    if aggregate == "regression":
        if relation not in ("=", "≈"):
            raise JudgeError(f"aggregate regression needs relation = or ≈, got {relation!r}")
        slopes, inters, se_b, se_a = [], [], [], []
        for r in range(n_rep):
            b, a, sb, sa = regression_coefficients(Lk[r], Rk[r])
            slopes.append(b), inters.append(a), se_b.append(sb), se_a.append(sa)
        tol_slope, tol_int = _regression_bands(tolerance, Rk, Sk)
        verdict, rows = judge_coefficients(
            {"slope": slopes, "intercept": inters}, {"slope": 1.0, "intercept": 0.0},
            {"slope": tol_slope, "intercept": tol_int}, z,
            {"slope": se_b[0], "intercept": se_a[0]} if n_rep == 1 else None)
        flags = ["nonzero_deviation"] if verdict == "holds" and any(
            "nonzero_deviation" in r["flags"] for r in rows) else []
        needs = [r["replicates_needed"] for r in rows if r["replicates_needed"]]
        out.update(verdict=verdict, flags=flags, rows=rows, z=bonferroni_z(z, 2),
                   deviation=rows[0]["deviation"], se=rows[0]["se"], tolerance=tol_slope,
                   lhs=float(np.mean(slopes)), rhs=1.0,
                   replicates_needed=max(needs) if verdict == "inconclusive" and needs else None,
                   summary={"aggregate": "regression", "slope": rows[0], "intercept": rows[1]})
        return out
    raise JudgeError(f"unknown aggregate {aggregate!r}; one of each, mean, rms, regression")


def _regression_bands(tolerance: Mapping[str, Any], rhs: np.ndarray,
                      scale: np.ndarray | None) -> tuple[float, float]:
    """Bands of ``slope - 1`` and of the intercept: ``{slope: tol, intercept: tol}`` if given;
    else a relative tolerance ``rel`` is ``rel`` on the slope and ``rel * mean|rhs|`` on the
    intercept, and an absolute one is used for both."""
    if "slope" in tolerance or "intercept" in tolerance:
        bad = set(tolerance) - {"slope", "intercept"}
        if bad:
            raise JudgeError(f"regression tolerance: unknown key(s) {sorted(bad)}")
        ts = _check_tolerance(tolerance.get("slope", {"abs": 0.05}), "tolerance.slope")
        ti = _check_tolerance(tolerance.get("intercept", {"abs": 0.0}), "tolerance.intercept")
        return (float(band(ts, 1.0)),
                float(band(ti, np.abs(rhs).mean(), None if scale is None else np.abs(scale).mean())))
    t = _check_tolerance(tolerance, "tolerance")
    slope = float(t["rel"]) if "rel" in t else float(t["abs"])
    intercept = float(band(t, np.abs(rhs).mean(), None if scale is None else np.abs(scale).mean()))
    return slope, intercept


# ------------------------------------------------------------------------------------------
# Sweeps
# ------------------------------------------------------------------------------------------

def tripping_point(values: Sequence[Any], points: Sequence[Mapping[str, Any]],
                   own: Any = None) -> dict[str, Any]:
    """Where a target's tolerance trips along a sweep (rule 6).

    ``points[k]`` has ``verdict``, ``deviation`` and ``tolerance`` at ``values[k]``. Returns
    ``{"trips_between", "trips_at", "margin", "range", "tripped", "message"}``."""
    if len(values) != len(points) or not values:
        raise JudgeError("a sweep needs one point per value")
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values)
    order = sorted(range(len(values)), key=lambda k: values[k]) if numeric else list(range(len(values)))
    vals = [values[k] for k in order]
    pts = [points[k] for k in order]
    holds_first, holds_last = pts[0]["verdict"] == "holds", pts[-1]["verdict"] == "holds"
    if holds_last and not holds_first:
        vals, pts = vals[::-1], pts[::-1]
    elif holds_first == holds_last and numeric and isinstance(own, (int, float)):
        log = all(v > 0 for v in vals) and own > 0
        f = (lambda v: math.log(v)) if log else (lambda v: v)
        if abs(f(own) - f(vals[-1])) < abs(f(own) - f(vals[0])):
            vals, pts = vals[::-1], pts[::-1]
    out: dict[str, Any] = {"range": [vals[0], vals[-1]], "trips_between": None, "trips_at": None,
                           "margin": None, "tripped": False}
    last_hold = None
    for k, p in enumerate(pts):
        if p["verdict"] == "holds":
            last_hold = k
            continue
        if last_hold is None:
            if p["verdict"] == "violated":
                out["tripped"] = True
                out["message"] = (f"the target does not hold at {vals[k]}, the end of the swept "
                                  f"range nearest the scenario; nothing to interpolate")
                return out
            continue
        out["tripped"] = p["verdict"] == "violated"
        a, b = vals[last_hold], vals[k]
        out["trips_between"] = [a, b]
        if numeric:
            out["trips_at"] = _interpolate(a, b, pts[last_hold], p)
            if own is not None and out["trips_at"]:
                out["margin"] = float(own) / out["trips_at"]
        out["message"] = (f"holds at {a} and is {p['verdict']} at {b}"
                          + (f"; the tolerance trips near {out['trips_at']:.4g}"
                             if out["trips_at"] is not None else ""))
        return out
    out["message"] = (f"nothing trips in the swept range {vals[0]} to {vals[-1]}"
                      if last_hold is not None else "the target is not conclusive anywhere in "
                      f"the swept range {vals[0]} to {vals[-1]}")
    return out


def _interpolate(a: float, b: float, pa: Mapping, pb: Mapping) -> float | None:
    try:
        ea = abs(float(pa["deviation"])) - float(pa["tolerance"])
        eb = abs(float(pb["deviation"])) - float(pb["tolerance"])
    except (TypeError, KeyError):
        return None
    if not (math.isfinite(ea) and math.isfinite(eb)) or ea == eb:
        return None
    t = min(max(-ea / (eb - ea), 0.0), 1.0)
    if a > 0 and b > 0:
        return float(math.exp(math.log(a) + t * (math.log(b) - math.log(a))))
    return float(a + t * (b - a))


# ------------------------------------------------------------------------------------------
# Assumptions and diagnosis
# ------------------------------------------------------------------------------------------

_HOLDING = ("holds", "by_construction", "assumed")


def assumption_status(structural: str | None = None, derived: Sequence[str] = (),
                      sensitivity: str | None = None) -> str:
    """The status of an assumption in a scenario (rule 7)."""
    measured = [v for v in [*derived, sensitivity] if v is not None]
    conclusive = [v for v in measured if v in ("holds", "violated")]
    if conclusive:
        return "violated" if "violated" in conclusive else "holds"
    if structural in _HOLDING:
        return "holds"
    if structural == "violated":
        return "violated"
    if any(v == "inconclusive" for v in measured):
        return "inconclusive"
    if any(v == "error" for v in measured):
        return "error"
    return "not_evaluated"


def diagnose(verdict: str, statuses: Mapping[str, str],
             expected: Mapping[str, str] | None = None) -> tuple[str | None, list[str]]:
    """``(diagnosis, flags)`` of a claim's verdict over the statuses of the assumptions it rests
    on (rule 8). ``expected`` maps an assumption to ``holds`` or ``violated`` in this scenario."""
    violated = sorted(a for a, s in statuses.items() if s == "violated")
    if verdict == "holds":
        return ("holds_despite" if violated else "confirmed"), []
    if verdict == "violated":
        if not violated:
            return "discrepancy", []
        exp = expected or {}
        return "explained", (["expected"] if all(exp.get(a) == "violated" for a in violated) else [])
    return None, []
