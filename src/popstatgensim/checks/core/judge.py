"""The judge: pure functions from measured values to verdicts (integration design, section 4).

Nothing here simulates or reads a population: every function takes numbers (per-replicate
values of the two sides of a check) and returns a verdict with the statistics behind it. The
engine (`popstatgensim.checks.engine`) evaluates expression trees on measurement records and
calls these. Standard library and numpy only, like the rest of `checks.core`.

Tolerance policy (plan ``tolerance``; decision D-0032)
------------------------------------------------------
``{"z": 3, "exact": {"rel": 0.02}, "approx": {"rel": 0.05}, "zero": {"abs": 0.01}}`` are the
defaults (`checks.core.plan.DEFAULT_TOLERANCE`, which the compiler writes into the plan); a plan
overrides them key by key and an entry's own ``tolerance`` overrides the policy. Which policy key
applies (:func:`resolve_tolerance`): ``zero`` when the right side is predicted to be zero (the
tree is the number 0), else ``approx`` for ``≈`` and ``exact`` for ``=``. ``zero.abs`` is a band
in the units of the left side, so it applies directly only when the left side is dimensionless
(its top-level statistic is ``corr`` or ``fraction``, or a registered function declared
dimensionless); for any other left side the entry gives a scale, ``tolerance: {of: <expr>}``, and
the band is ``zero.abs`` times that scale (without a scale the check is an ``error`` that says
so). Likewise ``tolerance: {of: <expr>}`` alone on a check not predicted to be zero takes the
policy's ``rel`` of that scale. A tolerance is ``{"abs": a}``, ``{"rel": r}`` (relative to
``|rhs|``) or ``{"rel": r, "of": <expr>}`` (relative to a measured scale); with both ``abs`` and
``rel`` the band is the wider of the two. Its half-width is :func:`band`. An unknown key in either
is an error.

Rules, as implemented (each has a test that flips its verdict with a wrong right side, D-0022)
------------------------------------------------------------------------------------------------
1. **Deviation** (:func:`deviation`). ``d_r = lhs_r - rhs_r`` per replicate; ``d`` is the mean
   and ``s`` the standard deviation of the ``d_r`` (``ddof = 1``) over ``sqrt(R)``. With one
   replicate ``s`` is the within-run standard error propagated by the engine, or None.
2. **Three zones** (:func:`judge_interval`, relations ``=`` and ``≈``). With the interval
   ``d ± q s`` and the band ``[-tol, tol]``: ``holds`` when ``|d| + q s <= tol``, ``violated``
   when ``|d| - q s > tol``, else ``inconclusive``; flag ``nonzero_deviation`` when the check
   holds and ``|d| > q s``. No standard error: ``inconclusive``. ``q`` is the Student quantile
   on ``R - 1`` degrees of freedom at the confidence the plan's ``z`` states (``z = 3`` is
   99.73% two-sided; :func:`student_quantile`), because a standard error estimated from the
   spread of ``R`` replicates is itself uncertain (design 4.3). Where the judge widens ``z`` for
   several labels or coefficients (Bonferroni), the confidence is adjusted first and the
   quantile taken after. One replicate: the within-run standard error rests on many units and
   uses ``z`` itself (``q = z``), and the result carries the flag ``single_replicate``. An
   inconclusive result gives ``replicates_needed``, the smallest R at which
   ``q(R - 1) s1 / sqrt(R) < | tol - |d| |`` (``s1`` the per-replicate SD, ``s * sqrt(R)``).
   The within-run standard error, where the engine has one beside a replicate spread, is
   reported as ``se_within``, a diagnostic that never replaces the spread.
3. **Sign and inequality** (``>``, ``<``, ``!=``; ``min`` defaults to 0). ``>``: ``holds`` when
   ``d - q s > min``, ``violated`` when ``d + q s < min``. ``<`` mirrors it. ``!=``: ``holds``
   when the interval excludes ``[-min, min]``, ``violated`` when it lies inside the tolerance
   band (the difference is credibly negligible), else ``inconclusive``. These results carry
   ``band`` None: the deviation is judged against ``min``, not as a distance from equality.
4. **Indexed sides** (:func:`judge_indexed`; ``aggregate``):
   ``each`` judges every label with the confidence widened by Bonferroni for the number of labels; the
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
   ``|d| - band`` crosses zero (in ``log`` of the parameter when every value is positive) and
   ``trips_at_driver`` is the measured driver interpolated at that crossing; ``margin`` is the
   own value over ``trips_at``. The walk starts at the end that holds (at the end nearest the own
   value, in log scale, when both or neither do).
7. **Assumption status** (:func:`assumption_status`, design 4.5). The entry's ``decided_by`` picks
   the mode. ``structural``: ``violated`` if the predicate or any measured check (a derived or
   sensitivity check with a verdict of ``holds``, ``violated`` or ``inconclusive``) is violated,
   else ``holds`` if the predicate holds (``by_construction`` and ``assumed`` count as holding),
   else ``not_evaluated``; a measured ``holds`` never clears a structural violation.
   ``measured``: ``violated`` if any measured check is, else ``holds`` if every measured check
   that ran holds (at least one) or the predicate holds, else ``inconclusive`` if any is, else
   ``not_evaluated``. When the structural verdict
   holds and a measured check is violated, :func:`structural_measured_conflict` is true and the
   engine flags it: the spec and the simulation disagree.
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
from scipy.special import betainc as _scipy_betainc

from .plan import DEFAULT_TOLERANCE

__all__ = [
    "DEFAULT_POLICY", "JudgeError", "Judgement", "tolerance_policy", "default_tolerance",
    "resolve_tolerance", "band",
    "bonferroni_z", "student_quantile", "alpha_spending", "group_sequential_z",
    "judge_sequential", "deviation", "judge_interval", "judge_indexed", "judge_coefficients",
    "regression_coefficients", "tripping_point", "assumption_status", "structural_measured_conflict",
    "diagnose", "worst",
    "SEVERITY", "INEQUALITIES",
]

#: Sign and inequality relations: judged against ``min``, not against a band (rule 3); their
#: results carry ``band`` null (design 4.6).
INEQUALITIES = (">", "<", "!=")

DEFAULT_POLICY: dict[str, Any] = {**DEFAULT_TOLERANCE, "z": float(DEFAULT_TOLERANCE["z"])}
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
        raise JudgeError(f"{where}: 'of' needs 'rel' (write {{rel: r, of: expr}}); the compiler writes "
                         f"{{of: expr}} alone as {{rel: zero.abs, of: expr}}")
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
        return dict(policy["zero"])
    return dict(policy["approx"] if relation == "≈" else policy["exact"])


def resolve_tolerance(policy: Mapping[str, Any], entry: Mapping[str, Any] | None, relation: str,
                      predicted_zero: bool, dimensionless: bool = True,
                      method: str = "simulation") -> dict[str, Any]:
    """The tolerance a check is judged with (see the module notes).

    An entry's own tolerance is used as written, except ``{"of": scale}`` alone, which takes the
    width of the policy entry that would apply (``zero.abs`` or ``rel``) times the scale. With no
    entry the policy applies; a predicted-zero check whose left side is not dimensionless then
    has no band (``zero.abs`` is in units of the left side) and raises `JudgeError` (for ``=``, ``≈``
    and ``!=``; a sign claim ``>`` or ``<`` uses no band)."""
    if method == "self":
        return _check_tolerance(entry, "tolerance") if entry else dict(_SELF_TOLERANCE)
    base = default_tolerance(policy, relation, predicted_zero)
    if entry:
        if set(entry) != {"of"}:
            return _check_tolerance(entry, "tolerance")
        width = base["rel"] if "rel" in base else base["abs"]
        return {"rel": float(width), "of": entry["of"]}
    if predicted_zero and not dimensionless and relation in ("=", "≈", "!="):   # > and < use no band
        raise JudgeError(
            f"the right side is predicted to be zero and the left side is not dimensionless (a corr "
            f"or a fraction), so the policy's zero band of {policy['zero']} has no units to apply "
            f"to; give a scale, tolerance: {{of: <expression>}}, or a tolerance of its own")
    return base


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


def alpha_spending(info_fraction: float, alpha: float, spending: str = "obf") -> float:
    """Cumulative two-sided alpha spent by information fraction ``t in [0, 1]``.

    Parameters
    ----------
    info_fraction : float
        Information fraction ``t = R / R_max`` in ``[0, 1]``.
    alpha : float
        Overall two-sided Type I error level in ``(0, 1)``.
    spending : {"obf", "pocock"}
        ``"obf"`` (default): Lan-DeMets O'Brien-Fleming spending
        ``2 * (1 - Phi(z_{alpha/2} / sqrt(t)))``.
        ``"pocock"``: Lan-DeMets Pocock spending ``alpha * ln(1 + (e - 1) * t)``.
    """
    from scipy.special import ndtr, ndtri

    t = float(info_fraction)
    a = float(alpha)
    if not (0.0 <= t <= 1.0 + 1e-12):
        raise JudgeError(f"info_fraction must lie in [0, 1], got {info_fraction}")
    if not (0.0 < a < 1.0):
        raise JudgeError(f"alpha must lie in (0, 1), got {alpha}")
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return a
    if spending == "obf":
        z_a = -float(ndtri(0.5 * a))
        return float(2.0 * ndtr(-z_a / math.sqrt(t)))
    if spending == "pocock":
        return float(a * math.log(1.0 + (math.e - 1.0) * t))
    raise JudgeError(f"unknown alpha spending function {spending!r}; use 'obf' or 'pocock'")


def group_sequential_z(z: float, look: int, n_looks: int, *,
                       info_fraction: float | None = None,
                       prev_info_fraction: float | None = None,
                       spending: str = "obf") -> float:
    """Two-sided critical z boundary for interim look ``look`` of ``n_looks``.

    Spends incremental alpha ``alpha*(t_k) - alpha*(t_{k-1})`` under ``spending``
    (``"obf"`` O'Brien-Fleming or ``"pocock"``) so that the union bound across all looks
    strictly preserves overall two-sided error ``<= erfc(z / sqrt(2))``.
    """
    from scipy.special import ndtri

    z = float(z)
    if not (math.isfinite(z) and z > 0.0):
        raise JudgeError(f"z must be positive and finite, got {z}")
    if n_looks < 1 or not (1 <= look <= n_looks):
        raise JudgeError(f"look must satisfy 1 <= look <= n_looks, got {look}/{n_looks}")
    if n_looks == 1:
        return z
    alpha = math.erfc(z / math.sqrt(2.0))
    if alpha <= 0.0:
        return z
    t_cur = float(look / n_looks) if info_fraction is None else float(info_fraction)
    t_prev = float((look - 1) / n_looks) if prev_info_fraction is None else float(prev_info_fraction)
    if t_cur <= t_prev:
        raise JudgeError(f"info_fraction must increase across looks, got {t_prev} -> {t_cur}")
    d_alpha = alpha_spending(t_cur, alpha, spending) - alpha_spending(t_prev, alpha, spending)
    d_alpha = max(d_alpha, 1e-300)
    return float(-ndtri(0.5 * d_alpha))


def judge_sequential(lhs: Any, rhs: Any, tol: float, z: float, *,
                     max_replicates: int, look: int, n_looks: int,
                     prev_replicates: int = 0, relation: str = "=",
                     minimum: float = 0.0, spending: str = "obf",
                     within_se: float | None = None) -> dict[str, Any]:
    """Judge a scalar deviation at an interim group-sequential look.

    Returns ``{"stopped": bool, "look": int, "n_looks": int, "info_fraction": float,
    "z_boundary": float, "judgement": Judgement}``. ``stopped`` is True when the verdict at
    the alpha-spent boundary is decisive (``"holds"`` or ``"violated"``) or at the final look.
    """
    d, s, R = deviation(lhs, rhs, within_se)
    if max_replicates < R:
        raise JudgeError(f"max_replicates ({max_replicates}) < current replicates ({R})")
    t_cur = R / float(max_replicates)
    t_prev = prev_replicates / float(max_replicates)
    z_k = group_sequential_z(z, look, n_looks, info_fraction=t_cur,
                             prev_info_fraction=t_prev, spending=spending)
    j = judge_interval(d, s, tol, z_k, relation, minimum=minimum, replicates=R)
    stopped = j.verdict in ("holds", "violated") or look >= n_looks
    return {
        "stopped": bool(stopped),
        "stopped_early": bool(j.verdict in ("holds", "violated") and R < max_replicates),
        "look": int(look),
        "n_looks": int(n_looks),
        "replicates": int(R),
        "max_replicates": int(max_replicates),
        "info_fraction": float(t_cur),
        "z_boundary": float(z_k),
        "spending": spending,
        "judgement": j,
    }


def _betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function ``I_x(a, b)`` (``scipy.special.betainc``; it agrees
    with the continued fraction this replaced to about 1e-12 relative, see ``tests/checks/test_judge.py``)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(_scipy_betainc(a, b, x))


def _t_two_sided_tail(x: float, df: float) -> float:
    """``P(|T| > x)`` for a Student ``T`` on ``df`` degrees of freedom (``x >= 0``)."""
    return _betainc(df / 2.0, 0.5, df / (df + x * x))


def student_quantile(z: float, df: float | None) -> float:
    """The Student quantile ``q`` on ``df`` degrees of freedom whose two-sided tail probability is
    that of the normal ``z`` (``z = 3`` is 99.73% two-sided).

    ``df`` of None, below 1 or above ``1e5`` gives ``z`` itself (the normal limit; a within-run
    standard error rests on many units). The tail is taken as ``erfc(z / sqrt 2)`` rather than a
    confidence near one, so nothing cancels at large ``z``. Degrees of freedom 1 and 2 use the
    closed forms (``tan(pi p / 2)`` and ``sqrt(2) p / sqrt(1 - p^2)``, with ``p`` the confidence);
    others invert the Student tail (regularized incomplete beta, from scipy) by bisection."""
    z = float(z)
    if df is None or not math.isfinite(z) or df < 1 or df > 1e5 or z <= 0:
        return z
    alpha = math.erfc(z / math.sqrt(2.0))             # two-sided tail probability
    if alpha <= 0.0:
        return z
    if df == 1:
        return 1.0 / math.tan(math.pi * alpha / 2.0)    # tan(pi p / 2) = cot(pi alpha / 2)
    if df == 2:
        return (1.0 - alpha) / math.sqrt(alpha * (1.0 - alpha / 2.0))
    lo, hi = 0.0, max(z, 1.0)
    while _t_two_sided_tail(hi, df) > alpha:           # the tail falls as x grows
        lo, hi = hi, hi * 2.0
        if hi > 1e300:
            return z
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_two_sided_tail(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * hi:
            break
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------------------------------
# Scalars
# ------------------------------------------------------------------------------------------

@dataclass
class Judgement:
    """One judged deviation: the verdict and the numbers behind it."""

    verdict: str
    deviation: float | None
    se: float | None
    band: float | None                         # the tolerance's half-width
    z: float                                   # the confidence z used
    flags: list[str] = field(default_factory=list)
    replicates_needed: int | None = None
    messages: list[str] = field(default_factory=list)
    q: float | None = None                     # the interval's multiplier: Student quantile at z
    df: int | None = None                      # its degrees of freedom (None: normal, q = z)
    se_within: float | None = None             # within-run SE, a diagnostic beside the spread

    @property
    def z_score(self) -> float | None:
        if self.deviation is None or not self.se:
            return None
        return self.deviation / self.se

    @property
    def interval(self) -> tuple[float, float] | None:
        if self.deviation is None or self.se is None:
            return None
        q = self.z if self.q is None else self.q
        return (self.deviation - q * self.se, self.deviation + q * self.se)

    def row(self) -> dict[str, Any]:
        iv = self.interval
        return {"verdict": self.verdict, "deviation": self.deviation, "se": self.se,
                "z_score": self.z_score, "band": self.band, "confidence_z": self.z,
                "quantile": self.q, "df": self.df, "se_within": self.se_within,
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


def _needed(R: int, s: float, z: float, gap: float, df_of=None) -> int | None:
    """The smallest R' with ``q(R' - 1) s1 / sqrt(R') < gap``, ``s1 = s sqrt(R)`` the per-replicate
    SD (rule 2); at least two. ``df_of`` maps R' to the degrees of freedom (default ``R' - 1``)."""
    if s is None or s <= 0 or gap <= 0:
        return None
    s1 = s * math.sqrt(R)
    df_of = df_of or (lambda r: r - 1)
    ok = lambda r: student_quantile(z, df_of(r)) * s1 / math.sqrt(r) < gap
    hi = max(R + 1, 2)
    while not ok(hi):
        hi *= 2
        if hi > 10_000_000:
            return None
    lo = max(R, 1)                                    # the current count does not resolve it
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return int(hi)


def judge_interval(d: float, s: float | None, tol: float, z: float, relation: str = "=", *,
                   minimum: float = 0.0, replicates: int = 1, df: int | None = None,
                   se_within: float | None = None) -> Judgement:
    """The verdict for one deviation (rules 2 and 3).

    ``z`` is the confidence (already widened for several labels, if so); the interval is
    ``d ± q s`` with ``q`` the Student quantile at ``z`` on ``df`` degrees of freedom, ``df``
    defaulting to ``replicates - 1`` (the replicates supply the spread; an ensemble claim passes
    the degrees of freedom of the unit that does). One replicate has no spread: ``s`` is then a
    within-run SE, ``q = z`` and the result is flagged ``single_replicate``. ``se_within`` is
    recorded beside the spread as a diagnostic."""
    tol = float(tol)
    if df is None and replicates >= 2:
        df = replicates - 1
    q = student_quantile(z, df)
    if s is None or not math.isfinite(s):
        return Judgement("inconclusive", d, None, None if relation in INEQUALITIES else tol, z, q=q,
                         df=df, se_within=se_within, flags=["single_replicate"] if df is None else [],
                         messages=["no standard error: more than one replicate is needed"])
    lo, hi = d - q * s, d + q * s
    j = Judgement("inconclusive", d, s, None if relation in INEQUALITIES else tol, z, q=q, df=df,
                  se_within=se_within)
    if df is None:
        j.flags.append("single_replicate")
    need = lambda gap: _needed(replicates, s, z, gap)
    if relation in ("=", "≈"):
        if abs(d) + q * s <= tol:
            j.verdict = "holds"
            if abs(d) > q * s:
                j.flags.append("nonzero_deviation")
        elif abs(d) - q * s > tol:
            j.verdict = "violated"
        else:
            j.replicates_needed = need(abs(tol - abs(d)))
        return j
    if relation == ">":
        if lo > minimum:
            j.verdict = "holds"
        elif hi < minimum:
            j.verdict = "violated"
        else:
            j.replicates_needed = need(abs(d - minimum))
        return j
    if relation == "<":
        if hi < -minimum:
            j.verdict = "holds"
        elif lo > -minimum:
            j.verdict = "violated"
        else:
            j.replicates_needed = need(abs(d + minimum))
        return j
    if relation == "!=":
        if lo > minimum or hi < -minimum:
            j.verdict = "holds"
        elif abs(d) + q * s <= tol:
            j.verdict = "violated"
        else:
            j.replicates_needed = need(max(abs(d) - minimum, 0.0))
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


def reverse_slope(y: np.ndarray, x: np.ndarray) -> float | None:
    """The slope of the reverse regression: OLS of ``x`` on ``y`` (``None`` if ``y`` is constant).
    Its product with the forward slope of ``y`` on ``x`` is the squared correlation."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    syy = float(((y - y.mean()) ** 2).sum())
    if syy <= 0:
        return None
    return float(((x - x.mean()) * (y - y.mean())).sum() / syy)


def judge_coefficients(values: Mapping[str, Any], targets: Mapping[str, float],
                       tolerances: Mapping[str, float], z: float,
                       within_se: Mapping[str, float] | None = None,
                       se_within: Mapping[str, float] | None = None) -> tuple[str, list[dict]]:
    """Judge named coefficients against targets (rule 5): ``values[name]`` is 1-d over
    replicates. ``within_se`` is the standard error used with one replicate; ``se_within`` is the
    diagnostic within-run value reported beside a replicate spread. Returns ``(verdict, rows)``."""
    zz = bonferroni_z(z, len(values))
    rows = []
    for name, v in values.items():
        v = np.atleast_1d(np.asarray(v, dtype=float))
        d, s, R = deviation(v, np.full(v.shape, float(targets[name])),
                            (within_se or {}).get(name))
        sw = (within_se or {}).get(name) if R == 1 else (se_within or {}).get(name)
        j = judge_interval(d, s, tolerances[name], zz, "=", replicates=R, se_within=sw)
        rows.append({"coefficient": name, "value": float(v.mean()), "target": float(targets[name]),
                     **j.row(), "messages": j.messages})
    return worst([r["verdict"] for r in rows]), rows


def judge_indexed(lhs: Any, rhs: Any, labels: Sequence[Any], *, relation: str,
                  tolerance: Mapping[str, Any], z: float, aggregate: str = "each",
                  scale: Any = None, within_se: Any = None, minimum: float = 0.0,
                  excluded: Sequence[bool] | None = None, se_within: Any = None,
                  noisy_sides: bool = False) -> dict[str, Any]:
    """Judge two sides that are vectors over ``labels`` (rule 4).

    ``aggregate``: ``each`` (every label, Bonferroni-widened ``z``), ``mean``, ``rms``,
    ``regression``, or ``projection`` (`_judge_projection`; needs ``scale``).

    ``noisy_sides`` (``regression`` only; design 4.3) says that both sides hold realized
    statistics with independent sampling noise (the engine decides this on the canonical requests).
    The reverse regression is then fitted too and ``reverse_slope`` and ``slope_product`` (the
    means over the replicates of the reverse slope and of the product of the two slopes) are
    returned. When the forward slope, the reverse slope and their product are all below 1, noise
    on both sides is the signature (it attenuates both slopes): the flag ``attenuation_risk`` is
    set and a ``violated`` verdict becomes ``inconclusive``, since the slope alone cannot tell a
    real departure from attenuation (the intercept is biased by it too, so it is downgraded with
    the slope).

    ``lhs``, ``rhs`` (and ``scale`` for a tolerance with ``of``) are arrays of shape
    ``(R, L)``; a 1-d array is one replicate. ``within_se`` is ``(L,)`` (one replicate only: the
    standard error used then).
    ``se_within`` is ``(L,)``, the within-run standard error reported beside a replicate spread as
    a diagnostic (for one replicate ``within_se`` is reported).
    ``excluded`` marks labels judged for information only (relations for which the assumption
    is not in force): they get a row but do not enter the overall verdict.

    Returns ``{"verdict", "flags", "rows", "deviation", "se", "lhs", "rhs", "band",
    "z", "q", "se_within", "replicates_needed", "messages", "summary"}`` (``q``: the
    Student multiplier of the intervals; ``se_within``: the diagnostic, per label for ``each``) (``band``: the half-width of the tolerance,
    one per label for ``each``).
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
    diag = within_se if n_rep == 1 and within_se is not None else se_within
    diag = None if diag is None else np.asarray(diag, dtype=float)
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
            j = judge_interval(d, s, tol, zz, relation, minimum=minimum, replicates=R,
                               se_within=None if diag is None else float(diag[k]))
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
        out.update(verdict=verdict, rows=rows, z=zz, q=student_quantile(zz, n_rep - 1 if n_rep > 1 else None),
                   se_within=None if diag is None else [float(x) for x in diag],
                   lhs=[r["lhs"] for r in rows], rhs=[r["rhs"] for r in rows],
                   deviation=[r["deviation"] for r in rows], se=[r["se"] for r in rows],
                   band=None if relation in INEQUALITIES else [r["band"] for r in rows])
        if verdict == "holds" and any("nonzero_deviation" in r["flags"] for r in rows
                                      if "not_in_force" not in r["flags"]):
            out["flags"].append("nonzero_deviation")
        if n_rep == 1:
            out["flags"].append("single_replicate")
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
        if diag is not None and aggregate == "mean":
            w = diag[keep]
            wse = float(np.sqrt((w ** 2).sum()) / w.size)
        d, s, R = deviation(l_r, r_r, wse if n_rep == 1 else None)
        tol = float(band(tolerance, ref.mean(), None if Sk is None else red(Sk).mean()))
        j = judge_interval(d, s, tol, z, relation if aggregate == "mean" else "=",
                           minimum=minimum, replicates=R, se_within=wse)
        out.update(verdict=j.verdict, flags=j.flags, messages=j.messages,
                   replicates_needed=j.replicates_needed, z=z, q=j.q, se_within=wse,
                   deviation=d, se=s, band=j.band,
                   lhs=float(l_r.mean()), rhs=float(r_r.mean()),
                   rows=[{"label": lab, "lhs": float(L_[:, k].mean()), "rhs": float(R_[:, k].mean()),
                          "flags": ["not_in_force"] if excluded[k] else []}
                         for k, lab in enumerate(labels)],
                   summary={"aggregate": aggregate, **j.row()})
        return out
    if aggregate == "projection":
        return _judge_projection(Lk, Sk, L_, labels, excluded, tolerance=tolerance, z=z,
                                 within_se=None if within_se is None or n_rep > 1 else
                                 np.asarray(within_se, dtype=float)[keep],
                                 se_within=None if diag is None else diag[keep], out=out)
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
            {"slope": se_b[0], "intercept": se_a[0]} if n_rep == 1 else None,
            None if n_rep == 1 else {"slope": _pooled_se(se_b), "intercept": _pooled_se(se_a)})
        flags = ["nonzero_deviation"] if verdict == "holds" and any(
            "nonzero_deviation" in r["flags"] for r in rows) else []
        needs = [r["replicates_needed"] for r in rows if r["replicates_needed"]]
        if n_rep == 1:
            flags.append("single_replicate")
        zz = bonferroni_z(z, 2)
        messages: list[str] = []
        if noisy_sides:
            rev = [reverse_slope(Lk[r], Rk[r]) for r in range(n_rep)]
            if all(v is not None for v in rev):
                fwd_m = float(np.mean(slopes))
                rev_m = float(np.mean(rev))
                prod_m = float(np.mean([b * v for b, v in zip(slopes, rev)]))
                out.update(reverse_slope=rev_m, slope_product=prod_m)
                if fwd_m < 1.0 and rev_m < 1.0 and prod_m < 1.0:
                    if "attenuation_risk" not in flags:
                        flags.append("attenuation_risk")
                    msg = (f"both sides are realized statistics with independent noise: the slope "
                           f"({fwd_m:.4g}) and the reverse slope ({rev_m:.4g}) are both below 1 "
                           f"(product {prod_m:.4g}), the signature of attenuation")
                    if verdict == "violated":
                        verdict = "inconclusive"
                        msg += "; the slope alone cannot show a violation, so the result is inconclusive"
                    messages.append(msg)
        out.update(verdict=verdict, flags=flags, rows=rows, z=zz, messages=messages,
                   q=student_quantile(zz, n_rep - 1 if n_rep > 1 else None),
                   se_within=rows[0]["se_within"],
                   deviation=rows[0]["deviation"], se=rows[0]["se"], band=tol_slope,
                   lhs=float(np.mean(slopes)), rhs=1.0,
                   replicates_needed=max(needs) if verdict == "inconclusive" and needs else None,
                   summary={"aggregate": "regression", "slope": rows[0], "intercept": rows[1]})
        return out
    raise JudgeError(f"unknown aggregate {aggregate!r}; one of each, mean, rms, regression, projection")


def projection_coefficient(values: np.ndarray, scale: np.ndarray,
                           within_se: np.ndarray | None = None) -> tuple[float, float | None]:
    """The least-squares coefficient through the origin of ``values`` on ``scale`` over labels,
    ``c = sum(v s) / sum(s^2)``, and its standard error. The error is the larger of the one from
    the scatter of the labels around ``c s`` (``n - 1`` degrees of freedom) and, when per-label
    standard errors are given, the one propagated from them. The scatter carries whatever moves
    each label on its own (a random walk of a per-site quantity under drift included), so the error
    does not assume that a label's values over generations are independent."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(scale, dtype=float)
    ok = np.isfinite(v) & np.isfinite(s)
    v, s = v[ok], s[ok]
    sss = float((s ** 2).sum())
    if v.size < 2 or sss <= 0:
        raise JudgeError("a projection needs at least 2 labels with a nonzero scale")
    c = float((v * s).sum() / sss)
    resid = v - c * s
    ses = [math.sqrt(float((resid ** 2).sum()) / (v.size - 1) / sss)]
    if within_se is not None:
        w = np.asarray(within_se, dtype=float)[ok]
        if np.isfinite(w).all():
            ses.append(math.sqrt(float(((w * s) ** 2).sum())) / sss)
    return c, max(ses)


def _judge_projection(L: np.ndarray, S: np.ndarray | None, L_all: np.ndarray, labels: Sequence[Any],
                      excluded: Sequence[bool], *, tolerance: Mapping[str, Any], z: float,
                      within_se: np.ndarray | None, se_within: np.ndarray | None,
                      out: dict[str, Any]) -> dict[str, Any]:
    """``aggregate: projection`` (design 4.5, the pooled no-trend check): a predicted-zero
    quantity over labels judged as one coefficient, the projection of the left side on the scale
    (``tolerance.of``), ``c = sum_k L_k S_k / sum_k S_k^2`` per replicate, against 0. A pattern
    proportional to the scale (every label moving by the same fraction of itself) gives ``c`` that
    fraction; changes of single labels that are unrelated to the scale average out. The band is
    relative: ``rel`` as it stands, and an ``abs`` divided by the root mean square of the scale.
    With one replicate the standard error is `projection_coefficient`'s; with several, the spread
    of ``c`` across replicates.

    For the no-trend check the scale is each label's window mean. Noise that is stationary over
    the window (sampling noise, or sampling LD that decays each generation) leaves ``c`` unbiased,
    while the value at the window's first generation would not (a site that starts high falls
    back). A random walk is the exception: a walk that rose has both a higher mean and a positive
    drift, so ``c`` is biased upward by about the walk's share of the spread of the means; per-site
    quantities under drift at the scenarios' sizes move far less than their values."""
    if S is None:
        raise JudgeError("aggregate projection needs the scale of the tolerance ('of')")
    n_rep = L.shape[0]
    cs, ses = [], []
    for r in range(n_rep):
        c, s = projection_coefficient(L[r], S[r], within_se if n_rep == 1 else None)
        cs.append(c), ses.append(s)
    t = _check_tolerance(tolerance, "tolerance")
    widths = []
    if "rel" in t:
        widths.append(float(t["rel"]))
    if "abs" in t:
        rms = float(np.sqrt(np.nanmean(S ** 2)))
        widths.append(float(t["abs"]) / rms if rms > 0 else math.inf)
    tol = max(widths)
    d, s, R = deviation(np.asarray(cs), np.zeros(n_rep), ses[0] if n_rep == 1 else None)
    sw = ses[0] if n_rep == 1 else _pooled_se(ses)
    j = judge_interval(d, s, tol, z, "=", replicates=R, se_within=sw)
    n_lab = int(L.shape[1])
    out.update(verdict=j.verdict, flags=j.flags, messages=[
                   f"pooled over {n_lab} labels: the projection of the left side on the scale, as a "
                   "fraction of it", *j.messages],
               replicates_needed=j.replicates_needed, z=z, q=j.q, se_within=sw,
               deviation=d, se=s, band=j.band, lhs=float(np.mean(cs)), rhs=0.0,
               rows=[{"label": lab, "lhs": float(L_all[:, k].mean()), "rhs": 0.0,
                      "flags": ["not_in_force"] if excluded[k] else []}
                     for k, lab in enumerate(labels)],
               summary={"aggregate": "projection", **j.row()})
    return out


def _pooled_se(ses: Sequence[float]) -> float:
    """The within-run standard error of a mean over replicates: ``sqrt(sum se_r^2) / R``."""
    a = np.asarray(ses, dtype=float)
    return float(np.sqrt((a ** 2).sum()) / a.size)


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

    ``points[k]`` has ``verdict``, ``deviation`` and ``band`` at ``values[k]``, and ``driver``
    (the measured quantity on the horizontal axis, or None). Returns ``{"trips_between",
    "trips_at", "trips_at_driver", "margin", "range", "tripped", "message"}``."""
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
                           "trips_at_driver": None, "margin": None, "tripped": False}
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
            t = _crossing(pts[last_hold], p)
            if t is not None:
                out["trips_at"] = _along(a, b, t)
                out["trips_at_driver"] = _along(pts[last_hold].get("driver"), p.get("driver"), t)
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


def _crossing(pa: Mapping, pb: Mapping) -> float | None:
    """The fraction of the way from point ``a`` to point ``b`` at which ``|deviation| - band``
    crosses zero (linear in between)."""
    try:
        ea = abs(float(pa["deviation"])) - float(pa["band"])
        eb = abs(float(pb["deviation"])) - float(pb["band"])
    except (TypeError, KeyError):
        return None
    if not (math.isfinite(ea) and math.isfinite(eb)) or ea == eb:
        return None
    return min(max(-ea / (eb - ea), 0.0), 1.0)


def _along(a: Any, b: Any, t: float) -> float | None:
    """The value a fraction ``t`` of the way from ``a`` to ``b``: in ``log`` when both are
    positive (a size or a rate), else linearly. None when an end is missing."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    if a > 0 and b > 0:
        return float(math.exp(math.log(a) + t * (math.log(b) - math.log(a))))
    return float(a + t * (b - a))


# ------------------------------------------------------------------------------------------
# Assumptions and diagnosis
# ------------------------------------------------------------------------------------------

_HOLDING = ("holds", "by_construction", "assumed")
_MEASURED = ("holds", "violated", "inconclusive")


def _measured(derived: Sequence[str | None], sensitivity: str | None) -> list[str]:
    """The measured verdicts that say something (not ``error``, ``not_run``, ``not_applicable``)."""
    return [v for v in [*derived, sensitivity] if v in _MEASURED]


def assumption_status(structural: str | None = None, derived: Sequence[str | None] = (),
                      sensitivity: str | None = None, decided_by: str | None = None) -> str:
    """The status of an assumption in a scenario (rule 7): ``holds``, ``violated``,
    ``inconclusive`` or ``not_evaluated``. ``decided_by`` is ``structural`` (the predicate is the
    assumption; the default when there is a structural verdict) or ``measured`` (the measured
    checks are the assumption; the default when there is none)."""
    measured = _measured(derived, sensitivity)
    has_structural = structural is not None and structural != "not_evaluated"
    if decided_by is None:
        decided_by = "structural" if has_structural else "measured"
    if decided_by not in ("structural", "measured"):
        raise JudgeError(f"decided_by must be structural or measured, got {decided_by!r}")
    if decided_by == "structural":
        if structural == "violated" or "violated" in measured:
            return "violated"          # a measured holds never clears a structural violation
        return "holds" if structural in _HOLDING else "not_evaluated"
    if "violated" in measured:
        return "violated"
    if structural in _HOLDING or (measured and all(v == "holds" for v in measured)):
        return "holds"
    return "inconclusive" if "inconclusive" in measured else "not_evaluated"


def structural_measured_conflict(structural: str | None, derived: Sequence[str | None] = (),
                                 sensitivity: str | None = None) -> bool:
    """True when the spec guarantees an assumption (the structural verdict holds) and a measured
    check of it is violated: the spec and the simulation disagree (rule 7)."""
    return structural in _HOLDING and "violated" in _measured(derived, sensitivity)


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
